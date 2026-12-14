"""Benchmark identical held-out inputs and report precision/coverage tradeoffs."""

import argparse
import csv
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from contracts import write_report
from orbit import estimate
from pipeline import Bundle, intervals, orbit_scores, telemetry_scores
from upstream.orbit_data import (
    CONDITIONS, ESTIMATOR_Q, FAMILIES, STARTS, TIME, UNFAMILIAR, WINDOW, channels, observed_sequence, positions,
)
from upstream.telemetry_data import FILES, load_nasa, sha256
from upstream.telemetry_metrics import event_counts


def original_input(family, seed, condition):
    truth = positions(family, np.random.default_rng([*seed, 0]))
    return observed_sequence(truth, condition, [*seed, 1])


def reconstruct(task):
    group, family, seed = task
    output = {}
    for condition in CONDITIONS:
        positions_seen, sigma = original_input(family, seed, condition)
        fit = estimate(TIME, positions_seen, sigma, "gated", ESTIMATOR_Q)
        for start in STARTS:
            window = slice(start, start + WINDOW)
            output[(group, condition, start)] = (
                channels(fit.state[window], fit.covariance[window], fit.status[window]),
                bool(fit.alert[window].any()),
            )
    return output


def verified_windows(dataset, workers):
    work = []
    with (dataset / "manifest.csv").open() as file:
        for row in csv.DictReader(file):
            if row["split"] in ("test", "unknown"):
                work.append((row["trajectory"], row["family"], [int(x) for x in row["seed_key"].split(".")]))
    observations = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(reconstruct, work, chunksize=4):
            observations.update(result)
    data = {}
    for split in ("test", "unknown"):
        with np.load(dataset / f"{split}.npz", allow_pickle=False) as archive:
            arrays = dict(archive)
        keys = zip(arrays["trajectory"], arrays["condition"], arrays["start"], strict=True)
        restored = [observations[key] for key in keys]
        np.testing.assert_array_equal(np.stack([row[0] for row in restored]), arrays["windows"])
        arrays["innovation"] = np.array([row[1] for row in restored])
        data[split] = arrays
    return data


def fresh_windows(workers):
    seed = 492026
    manifest = []
    for mode, group in enumerate((FAMILIES, UNFAMILIAR)):
        split = ("test", "unknown")[mode]
        for family_index, family in enumerate(group):
            for index in range(24):
                key = [seed, mode, family_index, index]
                manifest.append((split, f"fresh-{family}-{index:03d}", family, key))
    archive = {split: {key: [] for key in ("windows", "family", "condition", "trajectory", "innovation")}
               for split in ("test", "unknown")}
    tasks = [(trajectory, family, key) for _, trajectory, family, key in manifest]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for meta, result in zip(manifest, pool.map(reconstruct, tasks, chunksize=4), strict=True):
            split, trajectory, family, _ = meta
            for (_, condition, _), (window, innovation) in result.items():
                for key, value in zip(archive[split], (window, family, condition, trajectory, innovation), strict=True):
                    archive[split][key].append(value)
    return {split: {key: np.asarray(values) for key, values in data.items()} for split, data in archive.items()}, manifest


def expected_calibration_error(confidence, correct):
    bins = np.minimum((confidence * 10).astype(int), 9)
    return float(sum(
        np.abs(np.sum(correct[bins == k] - confidence[bins == k])) for k in range(10)
    ) / len(correct))


def _orbit_row(subset, prediction, bundle, split, combined):
    n = len(subset["family"])
    accepted = combined
    candidate = np.asarray(bundle.options["labels"])[prediction["label"]]
    correct = candidate == subset["family"]
    return {
        "windows": n,
        "accepted": int(accepted.sum()),
        "coverage": float(accepted.mean()),
        "false_labeled": int((accepted & ~correct).sum()),
        "accuracy_accepted": float(correct[accepted].mean()) if accepted.any() and split == "test" else None,
        "closed_set_accuracy": float(correct.mean()) if split == "test" else None,
        "ece_10": expected_calibration_error(prediction["confidence"], correct) if split == "test" else None,
    }


def orbit_eval(data, bundles):
    rows = {}
    for precision, bundle in bundles.items():
        rows[precision] = {}
        for split, subset in data.items():
            scores = orbit_scores(subset["windows"], bundle)
            size_only = scores["nominal"] & scores["within_size_support"]
            full = scores["accepted"] & ~subset["innovation"]
            filters = {
                "all": np.ones(len(full), dtype=bool),
                **{name: subset["condition"] == name for name in CONDITIONS},
            }
            if split == "unknown":
                filters.update({name: subset["family"] == name for name in np.unique(subset["family"])})
            policies = {"project3_policy": scores["nominal"], "plus_size_support": size_only,
                        "capstone_policy": full}
            rows[precision][split] = {
                key: {
                    name: _orbit_row(
                        {"family": subset["family"][mask]}, {k: v[mask] for k, v in scores.items()},
                        bundle, split, accept[mask],
                    ) for name, accept in policies.items()
                } for key, mask in filters.items()
            }
    return rows


def degrade(values, label):
    result = values.copy()
    size = max(3, min(48, round(len(result) * 0.08)))
    complete = len(result) // size
    if complete:
        rng = np.random.default_rng(zlib.crc32(f"nasa:{label}".encode(), 2026))
        count = max(1, round(0.15 * len(result) / size))
        for first in rng.choice(complete, min(complete, count), replace=False) * size:
            result[first:first + size] = np.nan
    return result


def telemetry_eval(channels, bundles):
    results = {}
    detail = []
    for precision, bundle in bundles.items():
        results[precision] = {}
        for condition in ("clean", "gaps"):
            totals = {"channels": len(channels), "samples": 0, "scored": 0, "truth_events": 0,
                      "matched_events": 0, "false_alerts": 0, "missed_events": 0}
            for channel in channels:
                values = channel.test if condition == "clean" else degrade(channel.test, channel.key)
                score, alert, threshold = telemetry_scores(values, channel.key, bundle)
                actual, raised, delays = event_counts(channel.labels, alert)
                row = {"precision": precision, "condition": condition, "channel": channel.key,
                       "mission": channel.mission, "samples": len(values), "scored": int(np.isfinite(score).sum()),
                       "fit_samples": int(0.75 * len(channel.train)),
                       "threshold_calibration_samples": len(channel.train) - int(0.75 * len(channel.train)),
                       "truth_events": actual, "matched_events": len(delays), "false_alerts": raised - len(delays),
                       "missed_events": actual - len(delays), "threshold": threshold}
                detail.append(row)
                for key in totals.keys() - {"channels"}:
                    totals[key] += row[key]
            totals["coverage"] = totals["scored"] / totals["samples"]
            totals["event_recall"] = totals["matched_events"] / totals["truth_events"]
            totals["false_alerts_per_1000_scored"] = 1000 * totals["false_alerts"] / totals["scored"]
            results[precision][condition] = totals
    return results, detail


def make_examples(dataset, nasa, directory):
    with (dataset / "manifest.csv").open() as file:
        manifest = list(csv.DictReader(file))
    directory.mkdir(parents=True, exist_ok=True)
    for filename, key, condition in (
        ("orbit-known.json", "test-high_inclination-000", "corrupted"),
        ("orbit-unfamiliar.json", "unknown-larger_orbit_overlap-000", "nominal"),
    ):
        row = next(item for item in manifest if item["trajectory"] == key)
        seed = [int(x) for x in row["seed_key"].split(".")]
        observations, sigma = original_input(row["family"], seed, condition)
        event = {
            "schema_version": 1, "kind": "orbit_observations", "source_id": f"{key}/{condition}",
            "rows": [{"time_s": float(t), "position_km": xyz.tolist() if np.isfinite(xyz).all() else None,
                      "sigma_km": float(s)} for t, xyz, s in zip(TIME, observations, sigma, strict=True)],
        }
        write_report(directory / filename, event)
    sample = next(channel for channel in nasa if channel.key == "E-13")
    first = max(0, int(np.flatnonzero(sample.labels)[0]) - 109)
    stop = first + 512
    request = {
        "schema_version": 1, "kind": "telemetry_replay", "source_id": f"NASA-JPL/SMAP/E-13/test/{first}:{stop}",
        "channel": sample.key,
        "rows": [{"sample": i, "value": float(value)} for i, value in enumerate(sample.test[first:stop])],
    }
    write_report(directory / "telemetry-smap.json", request)
    write_report(directory / "telemetry-reference.json", {
        "source_id": request["source_id"], "archive_start": first,
        "intervals_half_open": intervals(sample.labels[first:stop]),
    })


def run(args):
    nasa_file = args.nasa_root / "telemanom.zip"
    if sha256(nasa_file) != FILES["telemanom.zip"][1]:
        raise ValueError("The NASA archive does not match the published checksum")
    if args.out.exists():
        raise FileExistsError(args.out)
    nasa = load_nasa(args.nasa_root)
    data = verified_windows(args.dataset, args.workers)
    print("Reproduced the held-out orbit windows from raw observations", flush=True)
    fresh, fresh_manifest = fresh_windows(args.workers)
    print("Generated 168 fresh test trajectories with independent seeds", flush=True)
    bundles = {precision: Bundle(args.models, "orbit", precision) for precision in ("fp32", "int8")}
    orbit = orbit_eval(data, bundles)
    fresh_orbit = orbit_eval(fresh, bundles)
    telemetry, details = telemetry_eval(
        nasa, {precision: Bundle(args.models, "telemetry", precision) for precision in ("fp32", "int8")},
    )
    args.out.mkdir(parents=True)
    write_report(args.out / "audit.json", {
        "schema_version": 1, "orbit": orbit, "orbit_fresh": fresh_orbit, "telemetry": telemetry,
        "orbit_manifest_sha256": sha256(args.dataset / "manifest.csv"),
        "nasa_archive_sha256": sha256(nasa_file),
        "orbit_test_trajectories": {split: len(set(entry["trajectory"])) for split, entry in data.items()},
        "orbit_fresh_trajectories": {split: len(set(entry["trajectory"])) for split, entry in fresh.items()},
    })
    with (args.out / "telemetry_channels.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=details[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)
    with (args.out / "fresh_split_manifest.csv").open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("split", "trajectory", "family", "seed_key"))
        writer.writerows((split, key, family, ".".join(map(str, seed))) for split, key, family, seed in fresh_manifest)
    if args.examples:
        make_examples(args.dataset, nasa, args.examples)
    print(f"Wrote held-out report to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "nasa-root", "models", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--examples", type=Path)
    run(parser.parse_args())
