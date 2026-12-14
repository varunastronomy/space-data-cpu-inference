"""Single-thread CPU replay of simulated observations and archived telemetry."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import softmax

from contracts import SCHEMA_VERSION, read_input, validate_request, write_report
from orbit import MU, estimate
from telemetry import MIN_CONTEXT, WINDOW as TELEMETRY_WINDOW, Scale
from upstream.orbit_data import channels

PRECISIONS = ("fp32", "int8")


class Bundle:
    def __init__(self, directory, family, precision=None):
        configuration = (directory / "manifest.json").read_bytes()
        self.manifest_digest = hashlib.sha256(configuration).hexdigest()
        manifest = json.loads(configuration)
        if manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported model manifest schema")
        self.family = family
        self.precision = precision or manifest["default_precision"]
        if self.precision not in PRECISIONS or family not in ("orbit", "telemetry"):
            raise ValueError("Unknown precision or model family")
        self.bundle_id = manifest["bundle_id"]
        self.options = manifest[family]
        name = f"{family}-{self.precision}.onnx"
        entry = manifest["artifacts"][name]
        self.digest = entry["sha256"]
        payload = (directory / name).read_bytes()
        if len(payload) != entry["bytes"] or hashlib.sha256(payload).hexdigest() != self.digest:
            raise ValueError(f"Model artifact failed integrity verification: {name}")
        self.artifact_bytes = len(payload)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(payload, sess_options=options, providers=["CPUExecutionProvider"])

    def run(self, inputs):
        result = self.session.run(None, inputs)[0]
        if not np.isfinite(result).all():
            raise ValueError("Model output contains non-finite values")
        return result


def orbit_scores(windows, bundle):
    cfg = bundle.options
    normalized = (windows - np.asarray(cfg["mean"], dtype=np.float32)) / np.asarray(cfg["scale"], dtype=np.float32)
    logits = bundle.run({"windows": normalized})
    probability = softmax(logits.astype(np.float64) / cfg["temperature"], axis=1)
    label = probability.argmax(axis=1)
    confidence = probability.max(axis=1)
    points = np.median(windows[:, :, 9:11], axis=1)
    center = np.array(cfg["support_center"])[label]
    scale = np.array(cfg["support_scale"])[label]
    distance = np.max(np.abs((points - center) / scale), axis=1)
    energy = np.median(windows[:, :, 11], axis=1).astype(float)
    semimajor = np.divide(-MU, 2 * energy, out=np.full_like(energy, np.nan), where=energy < 0)
    bounds = cfg["semimajor_support_km"]
    nominal = (confidence >= cfg["confidence_threshold"]) & (distance <= cfg["support_threshold"])
    bound = (semimajor >= bounds[0]) & (semimajor <= bounds[1])
    enough = np.sum((windows[:, :, 7] == 0) & (windows[:, :, 8] == 0), axis=1) >= cfg["minimum_updates"]
    return {
        "label": label, "confidence": confidence, "support_distance": distance,
        "semimajor_km": semimajor, "nominal": nominal, "within_size_support": bound,
        "enough_updates": enough, "accepted": nominal & bound & enough,
    }


def orbit_replay(rows, bundle):
    time, observations, sigma = (np.asarray(column, dtype=float) for column in rows)
    observed = np.isfinite(observations[:, 0])
    counts = {"samples": len(time), "observed": int(observed.sum()), "estimated": 0, "rejected": 0,
              "innovation_alert_rows": 0, "accepted_windows": 0}
    if int(observed.sum()) < 2:
        return {"status": "withheld", "reasons": ["insufficient_positions"], "quality": counts, "windows": []}
    fit = estimate(time, observations, sigma, "gated", bundle.options["process_noise"])
    counts["estimated"] = int(np.isfinite(fit.state[:, 0]).sum())
    counts["rejected"] = int(np.sum(fit.status == "rejected_measurement"))
    counts["innovation_alert_rows"] = int(fit.alert.sum())
    size = bundle.options["window"]
    start = bundle.options["warmup"]
    entries, eligible, flags = [], [], []
    for first in range(start, len(time) - size + 1, size):
        last = first + size
        entry = {"start_s": float(time[first]), "end_s": float(time[last - 1]),
                 "label": None, "candidate": None, "known_class_confidence": None,
                 "estimated_semimajor_km": None, "support_distance": None,
                 "reasons": [], "accepted_updates": int(np.sum(fit.status[first:last] == "updated"))}
        if not np.isfinite(fit.state[first:last]).all():
            entry["reasons"].append("estimator_warmup")
        else:
            eligible.append(channels(fit.state[first:last], fit.covariance[first:last], fit.status[first:last]))
            flags.append((entry, bool(fit.alert[first:last].any())))
        entries.append(entry)
    if eligible:
        scores = orbit_scores(np.stack(eligible), bundle)
        for i, (entry, innovation) in enumerate(flags):
            cfg = bundle.options
            candidate = cfg["labels"][scores["label"][i]]
            confidence = float(scores["confidence"][i])
            distance = float(scores["support_distance"][i])
            semimajor = float(scores["semimajor_km"][i])
            reasons = entry["reasons"]
            if confidence < cfg["confidence_threshold"]:
                reasons.append("low_confidence")
            if distance > cfg["support_threshold"]:
                reasons.append("outside_family_support")
            if not scores["within_size_support"][i]:
                reasons.append("outside_size_support")
            if not scores["enough_updates"][i]:
                reasons.append("insufficient_measurement_updates")
            if innovation:
                reasons.append("sustained_innovation")
            entry.update(candidate=candidate, known_class_confidence=confidence, support_distance=distance,
                         estimated_semimajor_km=semimajor if np.isfinite(semimajor) else None,
                         label=None if reasons else candidate)
    counts["accepted_windows"] = sum(entry["label"] is not None for entry in entries)
    status = "scored" if counts["accepted_windows"] else "withheld"
    reasons = ["insufficient_window_length"] if not entries else []
    return {"status": status, "reasons": reasons, "quality": counts, "windows": entries}


def telemetry_examples(values, scale):
    normalized = scale.apply(values)
    padded = np.pad(normalized, (TELEMETRY_WINDOW, 0), constant_values=np.nan)
    history = sliding_window_view(padded, TELEMETRY_WINDOW + 1)
    context, target = history[:, :-1], history[:, -1]
    known = np.isfinite(context)
    index = np.flatnonzero(np.isfinite(target) & (known.sum(axis=1) >= MIN_CONTEXT))
    return normalized, context, known, index


def telemetry_scores(values, channel, bundle):
    metadata = bundle.options
    if channel not in metadata["scales"]:
        raise ValueError("Channel does not have a historical calibration in this bundle")
    threshold = metadata["thresholds"][channel]["temporal_cnn"]
    normalized, context, known, index = telemetry_examples(values, Scale(**metadata["scales"][channel]))
    score = np.full(len(values), np.nan, dtype=np.float32)
    for start in range(0, len(index), 1024):
        group = index[start:start + 1024]
        past, mask = context[group], known[group]
        filled = np.where(mask, past, 0).astype(np.float32)
        latest_index = np.where(mask, np.arange(TELEMETRY_WINDOW), -1).max(axis=1)
        latest = filled[np.arange(len(group)), latest_index]
        data = np.stack((filled, mask), axis=1).astype(np.float32)
        forecast = bundle.run({"context": data, "latest": latest})
        actual = normalized[group]
        score[group] = np.maximum(np.abs(actual - forecast), 0.20 * np.abs(actual))
    exceeds = score > threshold
    alert = exceeds & np.r_[False, exceeds[:-1]]
    return score, alert, threshold


def intervals(flags):
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2).tolist()


def telemetry_replay(rows, channel, bundle):
    values = np.asarray(rows, dtype=np.float32)
    score, alert, threshold = telemetry_scores(values, channel, bundle)
    observed, scored = np.isfinite(values), np.isfinite(score)
    quality = np.select(
        [~observed, scored], ["missing_input", "scored"], default="insufficient_history",
    )
    return {
        "status": "scored" if scored.any() else "withheld",
        "reasons": [] if scored.any() else ["insufficient_history"],
        "quality": {"samples": len(rows), "observed": int(observed.sum()), "scored": int(scored.sum())},
        "channel": channel, "threshold": threshold, "scores_are_probabilities": False,
        "alert_intervals_half_open": intervals(alert),
        "samples": [{"index": i, "score": float(score[i]) if scored[i] else None,
                     "quality": str(quality[i]), "alert": bool(alert[i])} for i in range(len(rows))],
    }


def replay(request, bundle, input_digest):
    kind = "orbit_observations" if bundle.family == "orbit" else "telemetry_replay"
    rows = validate_request(request, kind)
    result = orbit_replay(rows, bundle) if bundle.family == "orbit" else telemetry_replay(rows, request["channel"], bundle)
    return {
        "schema_version": SCHEMA_VERSION, "kind": kind, "source_id": request["source_id"],
        "input_sha256": input_digest, "bundle_id": bundle.bundle_id,
        "model_sha256": bundle.digest, "manifest_sha256": bundle.manifest_digest,
        "precision": bundle.precision, **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("orbit", "telemetry"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "models")
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise FileExistsError(args.out)
        request, digest = read_input(args.input)
        bundle = Bundle(args.models, args.family, args.precision)
        write_report(args.out, replay(request, bundle, digest))
    except (KeyError, ValueError, OSError, OverflowError) as error:
        parser.exit(2, f"Replay failed: {error}\n")
    print(f"Saved {args.family} replay to {args.out}")


if __name__ == "__main__":
    main()
