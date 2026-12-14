# Reproducible CPU Inference for Space Data

![CPU inference capstone with two replay paths and measured results](assets/cover.webp)

An offline capstone that runs two workflows from validated input to a versioned JSON report. The orbit path combines a gated Kalman estimator, a temporal classifier, and an explicit abstention policy. The telemetry path replays archived NASA/JPL spacecraft measurements with a causal forecaster and alert confirmation. Both use single-thread CPU ONNX Runtime with FP32 and static INT8 artifacts.

## Results

### Orbit classification and abstention

The replay reconstructed **3,648 Project 3 test windows** from their raw simulated inputs and matched the original feature arrays exactly. It also evaluated **2,016 windows from 168 independently seeded fresh trajectories** using the same fictional orbit-family definitions. The added semi-major-axis check uses the observed bounds of the known training and policy splits, padded on both ends by 2% of their span. The full policy also withholds when a window has fewer than four accepted measurement updates or contains a sustained innovation alert.

| FP32 policy | Project 3 known windows kept | Project 3 unfamiliar windows accepted | Fresh known windows kept | Fresh unfamiliar windows accepted |
| --- | ---: | ---: | ---: | ---: |
| Project 3 confidence and family support | 1,701 / 1,728 | 466 / 1,920 | 853 / 864 | 278 / 1,152 |
| Add orbital-size support | 1,701 / 1,728 | 0 / 1,920 | 853 / 864 | 0 / 1,152 |
| Full capstone policy | **1,658 / 1,728** | **0 / 1,920** | **835 / 864** | **0 / 1,152** |

Every known window kept by the full policy was correctly classified in both replays. The size check addresses the larger-orbit failure reported in Project 3. These unfamiliar families were defined in a simulator, so changes that overlap the supported features and sizes remain an open case. Quantizing the orbit CNN raised ten-bin ECE from 0.139% to 0.212% on the original known test windows. The full policy kept the same counts in both precisions on both test sets.

### Historical telemetry replay

The NASA/JPL SMAP and MSL test archive contributes **509,555 samples, 81 channels, and 104 distinct labeled events**. The gap condition inserts synthetic missing blocks into the same held-out traces. Both precisions use the existing per-channel thresholds, a causal 16-sample history, and two consecutive threshold exceedances to confirm an alert. Events are matched one-to-one.

| Archived test condition | FP32 missed / false alerts | INT8 missed / false alerts |
| --- | ---: | ---: |
| Original telemetry | 50 / 475 | 50 / 486 |
| Added input gaps | 59 / 714 | 59 / 579 |

![A section of archived NASA/JPL SMAP E-13 telemetry with reference intervals and detected alerts](assets/historical-telemetry.webp)

Archive replay is a separate path. Its residual scores have no probability interpretation. The figure uses a 512-sample SMAP E-13 excerpt with labels held separately from the inference request. [NASA/JPL telemanom dataset and benchmark](https://github.com/khundman/telemanom)

### CPU latency, size, and memory

One ONNX Runtime compute thread on an **Intel Core i7-7500U**. Latency is p95 across 100 warmed requests per mode, including input read, JSON validation, replay, and output serialization. The request latency excludes disk writes. The JSON report records session initialization separately. RSS is the operating system's peak for each isolated benchmark process. The orbit request contains 96 observations and the telemetry request contains 512 samples.

| Workload | Precision | Model size | ONNX call p95 | Request p95 | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| Orbit | FP32 | 21.9 KiB | 0.077 ms | 82.83 ms | 77.2 MiB |
| Orbit | INT8 | 14.3 KiB | 0.135 ms | 93.98 ms | 77.7 MiB |
| Telemetry | FP32 | 8.5 KiB | 1.390 ms | 10.13 ms | 78.1 MiB |
| Telemetry | INT8 | 10.7 KiB | 1.728 ms | 11.69 ms | 79.7 MiB |

**Reference mode is FP32.** INT8 reduced the orbit model file by 34.6%, while the telemetry model grew. INT8 also changed the telemetry false-alert counts. The audit records these tradeoffs without retuning thresholds on test data. [ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

| Orbit replay and rejection | CPU model and request benchmark |
| --- | --- |
| ![Animation of accepted synthetic orbit windows and an unfamiliar orbit excluded by the size check](assets/orbit-policy.gif) | ![Animation comparing measured model sizes and p95 request latency for both ONNX precisions](assets/cpu-tradeoffs.gif) |

The [quality audit](results/audit.json), [resource report](results/performance.json), [fresh split manifest](results/fresh_split_manifest.csv), and [per-channel telemetry counts](results/telemetry_channels.csv) contain the measured evidence.

## Run both examples

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python pipeline.py orbit examples/orbit-known.json --out runs/orbit-known.json
python pipeline.py orbit examples/orbit-unfamiliar.json --out runs/orbit-unfamiliar.json
python pipeline.py telemetry examples/telemetry-smap.json --out runs/smap.json
~~~

Add `--precision int8` and use a new output path to compare. Requests and reports follow the published [input schema](schemas/request-v1.json) and [output schema](schemas/report-v1.json). The CLI additionally checks cadence, finite values, explicit missing rows, and model hashes. It publishes completed reports atomically and refuses to replace an existing result. Read the [operator guide](OPERATOR_GUIDE.md) for quality flags, drift checks, and version changes.

Saved reports are available for the [known orbit](results/orbit-known-report.json), [withheld unfamiliar orbit](results/orbit-unfamiliar-report.json), and [SMAP replay](results/telemetry-smap-report.json).

## Reproduce the evaluation and model export

Use the checked-in ONNX bundle for replay. For full evaluation, recreate the Project 3 dataset using its default seed and use Project 1's checksum-pinned `telemanom.zip`. For re-export, use the original Project 3 `model.npz` and the Project 1 NASA `nasa.json` and `nasa.pt` pair. The repository's [model manifest](models/manifest.json) records the source and artifact digests. Known training windows and the fit portion of the NASA archives provide INT8 calibration input. Neither held-out evaluation suite is used for quantization.

~~~bash
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
python -m pytest -q

python evaluate.py --dataset /path/to/project3/runs/dataset \
  --nasa-root /path/to/project1/data --models models --out runs/audit
python profile_runtime.py --out runs/performance.json

python export_models.py --dataset /path/to/project3/runs/dataset \
  --orbit-model /path/to/project3/results/model.npz \
  --telemetry-bundle /path/to/project1/runs/benchmark/nasa.json \
  --nasa-root /path/to/project1/data --out runs/rebuilt-models
~~~

The feature extractor and classifier architecture are carried over from [Project 3 at its published revision](https://github.com/varunastronomy/orbit-family-classification/tree/2dcfcb4c6edb1961450657ed2e1e5a042384f565). The estimator is the [Project 2 gated EKF](https://github.com/varunastronomy/sparse-orbit-estimation-benchmark/blob/d758f91db085b7ddfe70c27ad31a643450d71703/orbit.py). The historical replay uses the [Project 1 forecasting model and data protocol](https://github.com/varunastronomy/spacecraft-telemetry-anomaly-detection/tree/feccac899ffe0b992622db695813967dd606e01f).
