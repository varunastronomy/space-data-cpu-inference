"""Measure warmed requests and ONNX calls in separate single-CPU-thread processes."""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from contracts import read_input, validate_request, write_report
from orbit import estimate
from pipeline import Bundle, replay, telemetry_examples
from telemetry import Scale
from upstream.orbit_data import channels


def measure(callback, repeats):
    elapsed = []
    for _ in range(repeats):
        start = perf_counter_ns()
        callback()
        elapsed.append((perf_counter_ns() - start) / 1e6)
    return {
        "iterations": repeats, "p50_ms": float(np.percentile(elapsed, 50)),
        "p95_ms": float(np.percentile(elapsed, 95)), "max_ms": max(elapsed),
    }


def model_input(request, family, bundle):
    if family == "orbit":
        times, positions, sigma = validate_request(request, "orbit_observations")
        result = estimate(times, positions, sigma, "gated", bundle.options["process_noise"])
        points = slice(bundle.options["warmup"], bundle.options["warmup"] + bundle.options["window"])
        inputs = channels(result.state[points], result.covariance[points], result.status[points])
        mean, scale = (np.array(bundle.options[key], dtype=np.float32) for key in ("mean", "scale"))
        return {"windows": ((inputs - mean) / scale)[None, :, :]}
    values = validate_request(request, "telemetry_replay")
    scale = Scale(**bundle.options["scales"][request["channel"]])
    _, x, seen, index = telemetry_examples(values, scale)
    choose = index[:256]
    mask = seen[choose]
    context = np.where(mask, x[choose], 0).astype(np.float32)
    last = np.where(mask, np.arange(context.shape[1]), -1).max(axis=1)
    return {
        "context": np.stack((context, mask), axis=1).astype(np.float32),
        "latest": context[np.arange(len(choose)), last],
    }


def worker(family, precision, models, example, repeats):
    initial = perf_counter_ns()
    bundle = Bundle(models, family, precision)
    load_ms = (perf_counter_ns() - initial) / 1e6
    request, _ = read_input(example)
    model_args = model_input(request, family, bundle)

    def call():
        return bundle.run(model_args)

    def end_to_end():
        request, digest = read_input(example)
        return json.dumps(replay(request, bundle, digest), separators=(",", ":"), allow_nan=False)

    for _ in range(40):
        call()
    for _ in range(6):
        end_to_end()
    graph = measure(call, 600)
    pipeline = measure(end_to_end, repeats)
    return {
        "sample_rows": len(request["rows"]),
        "model_batch": len(next(iter(model_args.values()))),
        "model_bytes": bundle.artifact_bytes,
        "session_load_ms": load_ms,
        "onnx_call": graph, "input_to_serialized_json": pipeline,
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def benchmark(args):
    cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    results = {}
    for family, example in (("orbit", args.examples / "orbit-known.json"),
                            ("telemetry", args.examples / "telemetry-smap.json")):
        results[family] = {}
        for precision in ("fp32", "int8"):
            command = [sys.executable, __file__, "--models", str(args.models), "--example", str(example),
                       "--family", family, "--precision", precision, "--repeats", str(args.repeats)]
            output = subprocess.check_output(
                command, text=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            results[family][precision] = json.loads(output)
            print(f"Measured {family} {precision}", flush=True)
    write_report(args.out, {
        "schema_version": 1, "cpu": cpu, "platform": platform.platform(),
        "python": platform.python_version(), "onnxruntime": ort.__version__,
        "intra_op_threads": 1, "inter_op_threads": 1, "profiles": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--examples", type=Path, default=Path("examples"))
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--family", choices=("orbit", "telemetry"))
    parser.add_argument("--precision", choices=("fp32", "int8"))
    parser.add_argument("--example", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.family:
        if not args.precision or not args.example:
            parser.error("Worker requires --precision and --example")
        print(json.dumps(worker(args.family, args.precision, args.models, args.example, args.repeats)))
    else:
        if not args.out:
            parser.error("--out is required")
        benchmark(args)
