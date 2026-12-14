"""Build versioned FP32 and static INT8 ONNX Runtime bundles from Projects 1 and 3."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

from orbit import MU
from telemetry import Scale
from upstream.orbit_data import WINDOW
from upstream.orbit_model import LABELS, Temporal
from upstream.telemetry_data import FILES, load_nasa, sha256
from upstream.telemetry_model import Forecaster, encode, windows


class Reader(CalibrationDataReader):
    def __init__(self, inputs):
        self.inputs = inputs
        self.rewind()

    def rewind(self):
        self.chunks = iter([
            {key: value[start:start + 64] for key, value in self.inputs.items()}
            for start in range(0, len(next(iter(self.inputs.values()))), 64)
        ])

    def get_next(self):
        return next(self.chunks, None)


def export(net, inputs, target, scratch):
    names = list(inputs)
    tensors = tuple(torch.from_numpy(inputs[key][:2].copy()) for key in names)
    raw = scratch / f"{target}.onnx"
    fp32 = scratch / f"{target}-fp32.onnx"
    int8 = scratch / f"{target}-int8.onnx"
    with torch.inference_mode():
        expected = net(*tensors).numpy()
    torch.onnx.export(
        net, tensors, raw, opset_version=17, dynamo=False, input_names=names,
        output_names=["output"], dynamic_axes={key: {0: "batch"} for key in (*names, "output")},
        external_data=False,
    )
    quant_pre_process(raw, fp32, skip_optimization=True)
    quantize_static(
        fp32, int8, Reader(inputs), quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
    )
    for path in (fp32, int8):
        onnx.checker.check_model(path)
        graph = onnx.load(path).graph
        if path == int8 and not any(node.op_type == "QuantizeLinear" for node in graph.node):
            raise ValueError(f"No quantized operators in {path}")
    session = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    predicted = session.run(None, dict(zip(names, (t.numpy() for t in tensors), strict=True)))[0]
    np.testing.assert_allclose(predicted, expected, rtol=2e-5, atol=2e-5)
    peak = float(np.abs(predicted - expected).max())
    return fp32, int8, peak


def fit_support(dataset):
    fit_windows = []
    for split in ("train", "policy"):
        with np.load(dataset / f"{split}.npz", allow_pickle=False) as archive:
            fit_windows.append(np.median(archive["windows"][:, :, 11], axis=1).astype(float))
    energy = np.concatenate(fit_windows)
    semimajor = -MU / (2 * energy)
    if not np.isfinite(semimajor).all() or not np.all(energy < 0):
        raise ValueError("Known fitting splits contain an invalid bound-orbit estimate")
    lower, upper = float(semimajor.min()), float(semimajor.max())
    margin = 0.02 * (upper - lower)
    return [lower - margin, upper + margin]


def orbit_export(dataset, artifact_path, scratch):
    with np.load(artifact_path, allow_pickle=False) as archive:
        model = dict(archive)
    if model["kind"] != "temporal" or model["schema_version"] != 1 or not model["physics"]:
        raise ValueError("Expected the physics-feature CNN bundle from Project 3")
    with np.load(dataset / "train.npz", allow_pickle=False) as archive:
        values = archive["windows"]
    normalized = (values - model["mean"]) / model["scale"]
    network = Temporal(normalized.shape[-1]).eval()
    network.load_state_dict({
        name: torch.from_numpy(model[f"weight__{name}"]) for name in network.state_dict()
    })
    fp32, int8, peak = export(network, {"windows": normalized.astype(np.float32)}, "orbit", scratch)
    info = {key: model[key].tolist() for key in (
        "mean", "scale", "temperature", "confidence_threshold", "support_center",
        "support_scale", "support_threshold",
    )}
    info.update(labels=list(LABELS), window=WINDOW, warmup=8, minimum_updates=4,
                semimajor_support_km=fit_support(dataset), process_noise=0.0,
                source_sha256=sha256(artifact_path), fp32_export_parity_max_abs=peak)
    return info, (fp32, int8)


def nasa_export(bundle_path, nasa_root, scratch):
    if sha256(nasa_root / "telemanom.zip") != FILES["telemanom.zip"][1]:
        raise ValueError("NASA archive differs from Project 1's checksum-pinned data")
    metadata = json.loads(bundle_path.read_text())
    if metadata["granularity"] != "sample" or metadata["window"] != 16:
        raise ValueError("Expected the NASA sample-level bundle from Project 1")
    model = Forecaster().eval()
    state = bundle_path.with_suffix(".pt")
    model.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    inputs, latest = [], []
    for channel in load_nasa(nasa_root):
        fit = channel.train[:int(0.75 * len(channel.train))]
        scale = Scale(**metadata["scales"][channel.key])
        context, mask, valid = windows(scale.apply(fit))
        indexes = np.flatnonzero(valid)
        if len(indexes):
            sample = indexes[np.linspace(0, len(indexes) - 1, min(32, len(indexes)), dtype=int)]
            batch, last = encode(context[sample], mask[sample])
            inputs.append(batch)
            latest.append(last)
    fp32, int8, peak = export(model, {"context": np.concatenate(inputs), "latest": np.concatenate(latest)},
                             "telemetry", scratch)
    metadata.update(source_weights_sha256=sha256(state), source_metadata_sha256=sha256(bundle_path),
                    archive_sha256=FILES["telemanom.zip"][1], fp32_export_parity_max_abs=peak)
    return metadata, (fp32, int8)


def build(args):
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(prefix=".onnx-", dir=args.out.parent) as temp:
        scratch = Path(temp)
        orbit, op = orbit_export(args.dataset, args.orbit_model, scratch)
        telemetry, tp = nasa_export(args.telemetry_bundle, args.nasa_root, scratch)
        stage = scratch / "bundle"
        stage.mkdir()
        artifacts = {}
        for path in (*op, *tp):
            destination = stage / path.name
            path.rename(destination)
            artifacts[path.name] = {
                "sha256": sha256(destination),
                "bytes": destination.stat().st_size,
            }
        manifest = {
            "schema_version": 1,
            "bundle_id": "digantara-cpu-replay-v1",
            "default_precision": "fp32",
            "artifacts": artifacts,
            "orbit": orbit,
            "telemetry": telemetry,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        stage.rename(args.out)
    print(f"Exported {len(artifacts)} verified models to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "orbit-model", "telemetry-bundle", "nasa-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    build(parser.parse_args())
