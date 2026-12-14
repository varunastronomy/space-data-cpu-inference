# CPU Replay Operator Guide

Use the checked-in FP32 models for the reference replay. Run on Linux with the pinned runtime dependencies and retain the input request alongside its report. The report records the input, model, and policy manifest SHA-256 digests, precision, bundle ID, schema version, and record-level quality.

| Situation | How to read the result |
| --- | --- |
| Orbit label is present | The window passes the known-class confidence, empirical family and size support, and measurement-quality gates. Check the estimated semi-major axis and accepted update count for context. |
| Orbit label is null | Read each window's reasons. Warmup or insufficient measurement updates call for more usable inputs. Low confidence, an unsupported state, or sustained innovation calls for review before assigning a family. |
| Telemetry alert is true | A normalized residual exceeded the archived channel's threshold on two consecutive scored samples. Use the interval as a review cue and inspect nearby samples. |
| Telemetry is unscored | Missing values and insufficient causal context produce a null score and break alert confirmation. Keep these samples in the coverage denominator. |

Compare input availability, update rejection, and accepted-window coverage by source and observation condition against the published reference. Track innovation alerts, support-distance distributions, and confidence distributions for similar windows. Where reviewed labels are available, estimate calibration and false-alert rates on whole trajectory groups or channel traces. Confidence describes the model's relative support for known labels. Telemetry residual scores have no probability interpretation.

When replacing a model or dataset, regenerate artifacts with the training and calibration versions recorded. Replay the same labeled and degraded holdouts, check the unfamiliar-window acceptance and telemetry event tradeoffs, and rerun the single-thread resource benchmark on the intended CPU. Verify all example reports and confirm schema compatibility. Preserve the prior bundle and its manifest so an earlier result can be reproduced by passing its directory with `--models`.

The orbit inputs and safety limits in this project describe fictional replay scenarios. The historical telemetry path evaluates archived samples. These interfaces are intended for reproducible benchmarking.
