"""Render the capstone media from measured CPU and held-out replay results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

BG, PANEL, TEXT, MUTED = "#081321", "#0e1d2d", "#f1f6ff", "#adbed0"
CYAN, VIOLET, AMBER, GRID = "#5eead4", "#abb1ff", "#ffc48d", "#233b51"


def figure(size):
    return plt.figure(figsize=size, dpi=100, facecolor=BG)


def caption(fig, x, y, value, size, color=TEXT, weight="normal"):
    fig.text(x, y, value, fontsize=size, color=color, weight=weight)


def frame(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB")


def loop(images, path):
    images[0].save(path, save_all=True, append_images=images[1:], loop=0, optimize=True,
                   duration=[220] * (len(images) - 1) + [1500])


def style(axis):
    axis.set_facecolor(PANEL)
    axis.set_axisbelow(True)
    axis.grid(color=GRID, alpha=0.7)
    axis.tick_params(colors=MUTED, labelsize=10)
    for spine in axis.spines.values():
        spine.set_color(GRID)


def cover_image(output, benchmark, performance):
    fig = figure((11.6, 5.8))
    caption(fig, 0.06, 0.87, "DIGANTARA PORTFOLIO CAPSTONE", 12, CYAN, "bold")
    caption(fig, 0.055, 0.69, "CPU inference\nfor space data", 34, TEXT, "bold")
    caption(fig, 0.06, 0.565, "Orbit estimation, classification, and telemetry replay", 12, MUTED)
    speed = performance["profiles"]["orbit"]["fp32"]["input_to_serialized_json"]["p95_ms"]
    repeat = benchmark["orbit_fresh"]["fp32"]["unknown"]["all"]["capstone_policy"]
    caption(fig, 0.06, 0.345, f"{speed:.1f} ms", 28, CYAN, "bold")
    caption(fig, 0.06, 0.27, "Orbit request p95 on CPU", 11, MUTED)
    caption(fig, 0.285, 0.345, f'{repeat["accepted"]:,} / {repeat["windows"]:,}', 28, VIOLET, "bold")
    caption(fig, 0.285, 0.27, "Fresh unfamiliar windows kept", 11, MUTED)
    caption(fig, 0.06, 0.105, "Single-thread ONNX Runtime   ·   FP32 and INT8", 12, MUTED)
    panel = fig.add_axes([0.57, 0.14, 0.37, 0.69])
    panel.set(xlim=(0, 1), ylim=(0, 1))
    panel.axis("off")
    boxes = [
        (0.02, "ORBIT REPLAY", "Estimate and classify\nCheck orbital support", CYAN),
        (0.53, "TELEMETRY REPLAY", "Forecast and score\nConfirm alerts", VIOLET),
    ]
    for x, label, detail, tone in boxes:
        panel.add_patch(FancyBboxPatch((x, 0.58), 0.45, 0.30,
                                      boxstyle="round,pad=0.012", fc=PANEL, ec=GRID))
        panel.text(x + 0.027, 0.786, label, color=tone, fontsize=10, weight="bold")
        panel.text(x + 0.027, 0.627, detail, color=TEXT, fontsize=10, linespacing=1.37)
    for x in (0.245, 0.755):
        panel.plot([x, x, 0.50], [0.58, 0.46, 0.46], color=MUTED, lw=1.15)
    panel.annotate("", xy=(0.50, 0.34), xytext=(0.50, 0.46),
                   arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.2})
    panel.add_patch(FancyBboxPatch((0.027, 0.08), 0.945, 0.25,
                                  boxstyle="round,pad=0.012", fc=PANEL, ec=GRID))
    panel.text(0.075, 0.232, "VERSIONED REPLAY REPORT", color=AMBER, fontsize=11, weight="bold")
    panel.text(0.075, 0.142, "Quality flags, reasons, and artifact hashes", color=TEXT, fontsize=11)
    frame(fig).save(output, "WEBP", quality=92)
    plt.close(fig)


def policy_demo(output, known, unfamiliar, config, benchmark):
    fig = figure((8.4, 4.7))
    caption(fig, 0.08, 0.90, "Withholding an unfamiliar orbit", 20, weight="bold")
    caption(fig, 0.08, 0.83, "Two simulated replays with the same top candidate", 10, MUTED)
    axis = fig.add_axes([0.11, 0.19, 0.83, 0.55])
    style(axis)
    lower, upper = config["orbit"]["semimajor_support_km"]
    axis.axhspan(lower / 1000, upper / 1000, color=CYAN, alpha=0.13)
    axis.text(2.95, (upper - 750) / 1000, "Empirical size support", ha="right", color=CYAN, size=10)
    axis.set(xlim=(-0.3, 3.3), ylim=(10, 38), xticks=np.arange(4), xticklabels=["1", "2", "3", "4"])
    axis.set_xlabel("20-sample window", color=MUTED)
    axis.set_ylabel("Estimated semi-major axis (1000 km)", color=MUTED)
    lines = [axis.plot([], [], color=color, lw=2.5, marker="o", ms=5)[0] for color in (CYAN, AMBER)]
    values = [[row["estimated_semimajor_km"] / 1000 for row in case["windows"]] for case in (known, unfamiliar)]
    k = sum(row["label"] is not None for row in known["windows"])
    u = sum(row["label"] is not None for row in unfamiliar["windows"])
    caption(fig, 0.12, 0.069, f"Known orbit  ·  {k}/4 kept", 11, CYAN, "bold")
    caption(fig, 0.51, 0.069, f"Larger unfamiliar orbit  ·  {u}/4 kept", 11, AMBER, "bold")
    old = benchmark["orbit"]["fp32"]["unknown"]["larger_orbit_overlap"]["project3_policy"]
    new = benchmark["orbit"]["fp32"]["unknown"]["larger_orbit_overlap"]["capstone_policy"]
    text = axis.text(0.0, 11.2, "", color=MUTED, size=9)
    frames = []
    for i in range(4):
        for line, series in zip(lines, values, strict=True):
            line.set_data(np.arange(i + 1), series[:i + 1])
        if i == 3:
            text.set_text(f'Larger-family regression  ·  {old["accepted"]}/{old["windows"]} → {new["accepted"]}/{new["windows"]} accepted')
        frames.append(frame(fig))
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   optimize=True, duration=[800, 800, 800, 2200])
    plt.close(fig)


def cpu_demo(output, performance):
    fig = figure((8.4, 4.7))
    caption(fig, 0.085, 0.9, "FP32 vs. INT8 on one CPU thread", 19, weight="bold")
    caption(fig, 0.085, 0.825, "Intel Core i7-7500U  ·  measured with ONNX Runtime", 10, MUTED)
    axes = fig.subplots(nrows=1, ncols=2)
    fig.subplots_adjust(left=0.115, right=0.96, bottom=0.24, top=0.70, wspace=0.38)
    paths = performance["profiles"]
    groups = ("orbit", "telemetry")
    versions = ("fp32", "int8")
    names = ("Model size (KiB)", "End-to-end p95 (ms)")
    values = [
        [[paths[group][version]["model_bytes"] / 1024 for version in versions] for group in groups],
        [[paths[group][version]["input_to_serialized_json"]["p95_ms"] for version in versions] for group in groups],
    ]
    all_bars, all_text = [], []
    for axis, title, vals in zip(axes, names, values, strict=True):
        style(axis)
        axis.set_title(title, color=TEXT, fontsize=12, pad=10)
        axis.set(ylim=(0, max(map(max, vals)) * 1.23), xticks=(0, 1), xticklabels=("Orbit", "Telemetry"))
        bars = [axis.bar(np.arange(2) + offset, [0, 0], width=0.30, color=color)
                for offset, color in ((-0.165, CYAN), (0.165, VIOLET))]
        all_bars.append(bars)
        all_text.append([[axis.text(rect.get_x() + rect.get_width() / 2, 0, "", ha="center", va="bottom",
                                   color=TEXT, size=9) for rect in bars[index]] for index in (0, 1)])
    caption(fig, 0.32, 0.115, "FP32", 11, CYAN, "bold")
    caption(fig, 0.47, 0.115, "INT8", 11, VIOLET, "bold")
    caption(fig, 0.17, 0.05, "Request timings include parsing, replay, and JSON serialization.", 9, MUTED)
    images = []
    for step in range(23):
        for axis_index, bars in enumerate(all_bars):
            for version, group in enumerate(bars):
                fraction = np.clip((step - version * 7) / 13, 0, 1)
                for path_index, box in enumerate(group):
                    value = values[axis_index][path_index][version]
                    box.set_height(value * fraction)
                    label = all_text[axis_index][version][path_index]
                    label.set_position((label.get_position()[0], value * fraction * 1.03))
                    label.set_text(f"{value:.1f}" if fraction == 1 else "")
        images.append(frame(fig))
    loop(images, output)
    plt.close(fig)


def history_chart(output, replay, truth):
    fig = figure((10.4, 4.6))
    caption(fig, 0.09, 0.90, "Archived NASA/JPL SMAP telemetry replay", 19, weight="bold")
    caption(fig, 0.09, 0.825, "Channel E-13  ·  historical labels and causal alerts on the same sample axis", 11, MUTED)
    axis = fig.add_axes([0.105, 0.17, 0.85, 0.60])
    style(axis)
    score = np.array([np.nan if row["score"] is None else row["score"] for row in replay["samples"]])
    line = score / replay["threshold"]
    for i, (start, stop) in enumerate(truth["intervals_half_open"]):
        axis.axvspan(start, stop, color=VIOLET, alpha=0.24, label="Archived anomaly label" if not i else None)
    axis.plot(line, color=CYAN, lw=1.1, label="Score / threshold")
    raised = np.array([point["alert"] for point in replay["samples"]])
    axis.scatter(np.flatnonzero(raised), line[raised], color=AMBER, s=28, zorder=5, label="Confirmed alert")
    axis.axhline(1, color=MUTED, lw=1, ls="--")
    axis.set(xlim=(0, len(line) - 1), xlabel="Sample index within archive excerpt", ylabel="Normalized score ratio")
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)
    legend = axis.legend(facecolor=PANEL, edgecolor=GRID, loc="upper right", fontsize=9)
    plt.setp(legend.get_texts(), color=TEXT)
    frame(fig).save(output, "WEBP", quality=94)
    plt.close(fig)


def read(directory, name):
    return json.loads((directory / name).read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("assets"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--examples", type=Path, default=Path("examples"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    benchmark = read(args.results, "audit.json")
    performance = read(args.results, "performance.json")
    cover_image(args.out / "cover.webp", benchmark, performance)
    policy_demo(args.out / "orbit-policy.gif", read(args.results, "orbit-known-report.json"),
                read(args.results, "orbit-unfamiliar-report.json"), read(args.models, "manifest.json"), benchmark)
    cpu_demo(args.out / "cpu-tradeoffs.gif", performance)
    history_chart(args.out / "historical-telemetry.webp", read(args.results, "telemetry-smap-report.json"),
                  read(args.examples, "telemetry-reference.json"))
