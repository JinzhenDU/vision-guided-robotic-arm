#!/usr/bin/env python3

import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/benchmarks"
FIGURES = ROOT / "figures"

FIGURES.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

BLUE = "#2563EB"
GREEN = "#059669"
ORANGE = "#D97706"
COLORS = [BLUE, ORANGE, GREEN]


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def successful(rows):
    return [r for r in rows if r["success"] == "True"]


def values(rows, key):
    return [float(r[key]) for r in rows if r.get(key)]


def save(fig, name):
    path = FIGURES / name

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Generated: {path.name}")


baseline = read_csv(
    RESULTS / "baseline/vision_benchmark.csv"
)

optimized = read_csv(
    RESULTS / "optimized/vision_benchmark.csv"
)

planner_rows = read_csv(
    RESULTS / "planner_benchmark.csv"
)

before = successful(baseline)
after = successful(optimized)

planners = ["RRTConnect", "RRTstar", "PRM"]
labels = ["RRTConnect", "RRT*", "PRM"]


# Figure 1: System reliability improvement

fig, ax = plt.subplots(figsize=(7, 4.5))

rates = [
    100 * len(before) / len(baseline),
    100 * len(after) / len(optimized)
]

bars = ax.bar(
    ["Before isolation", "After isolation"],
    rates,
    color=[ORANGE, GREEN],
    width=0.5
)

ax.bar_label(
    bars,
    labels=[f"{v:.0f}%" for v in rates],
    padding=5,
    fontweight="bold"
)

ax.set_ylim(0, 115)
ax.set_ylabel("Success rate (%)")
ax.set_title("Camera Topic Isolation Improves Reliability")

save(fig, "01_reliability_improvement.png")


# Figure 2: Cartesian positioning accuracy

fig, ax = plt.subplots(figsize=(9, 4.5))

errors = values(after, "position_error_mm")
trials = [int(r["trial"]) for r in after]

ax.bar(trials, errors, color=BLUE, width=0.65)

ax.axhline(
    10, color="#DC2626",
    linestyle="--", label="10 mm tolerance"
)

ax.axhline(
    stats.mean(errors),
    color=GREEN,
    linestyle="--",
    label=f"Mean: {stats.mean(errors):.2f} mm"
)

ax.set_xticks(trials)
ax.set_ylim(0, 12)
ax.set_xlabel("Trial")
ax.set_ylabel("Position error (mm)")
ax.set_title("Vision-Guided Positioning Accuracy")
ax.legend(loc="upper right")

save(fig, "02_positioning_accuracy.png")


# Figure 3: Planning latency comparison

fig, ax = plt.subplots(figsize=(7, 4.5))

groups = [
    successful([
        r for r in planner_rows
        if r["planner"] == planner
    ])
    for planner in planners
]

means = [
    stats.mean(values(g, "planning_time_ms"))
    for g in groups
]

stds = [
    stats.pstdev(values(g, "planning_time_ms"))
    for g in groups
]

bars = ax.bar(
    labels, means,
    yerr=stds,
    capsize=5,
    color=COLORS,
    width=0.55
)

ax.set_yscale("log")
ax.set_ylim(5, 5000)

ax.bar_label(
    bars,
    labels=[f"{v:.2f} ms" for v in means],
    padding=8
)

ax.set_ylabel("Planning time (ms, log scale)")
ax.set_title("Motion Planning Latency Comparison")

save(fig, "03_planner_latency.png")


# Figure 4: Joint-space path length

fig, ax = plt.subplots(figsize=(7, 4.5))

lengths = [
    values(g, "joint_path_length_rad")
    for g in groups
]

means = [stats.mean(v) for v in lengths]
stds = [stats.pstdev(v) for v in lengths]

bars = ax.bar(
    labels, means,
    yerr=stds,
    capsize=5,
    color=COLORS,
    width=0.55
)

ax.bar_label(
    bars,
    labels=[f"{v:.4f}" for v in means],
    padding=5
)

ax.set_ylim(0, 1.55)
ax.set_ylabel("Joint-space path length (rad)")
ax.set_title("Trajectory Path Length Comparison")

save(fig, "04_planner_path_length.png")


# Figure 5: Pipeline processing latency

fig, ax = plt.subplots(figsize=(8, 4.5))

metrics = [
    "capture_processing_ms",
    "detection_processing_ms",
    "ik_response_ms",
    "planning_time_ms"
]

names = [
    "RGB-D\nprocessing",
    "Object\nlocalization",
    "Inverse\nkinematics",
    "Motion\nplanning"
]

means = [
    stats.mean(values(after, key))
    for key in metrics
]

stds = [
    stats.pstdev(values(after, key))
    for key in metrics
]

bars = ax.bar(
    names, means,
    yerr=stds,
    capsize=5,
    color=[BLUE, GREEN, ORANGE, "#7C3AED"]
)

ax.bar_label(
    bars,
    labels=[f"{v:.2f}" for v in means],
    padding=5
)

ax.set_ylim(0, max(
    m + s for m, s in zip(means, stds)
) * 1.35)

ax.set_ylabel("Time (ms)")
ax.set_title("Selected Pipeline Stage Latencies")

save(fig, "05_pipeline_latency.png")


# Figure 6: End-to-end execution performance

fig, ax = plt.subplots(figsize=(9, 4.5))

ax.plot(
    trials,
    values(after, "end_to_end_time_s"),
    marker="o",
    linewidth=2,
    color=BLUE,
    label="End-to-end pipeline"
)

ax.plot(
    trials,
    values(after, "execution_time_s"),
    marker="s",
    linewidth=2,
    color=GREEN,
    label="Trajectory execution"
)

ax.set_xticks(trials)
ax.set_xlabel("Trial")
ax.set_ylabel("Time (s)")
ax.set_ylim(bottom=0)
ax.set_title("End-to-End Vision-Guided Control Latency")
ax.legend()

save(fig, "06_execution_latency.png")


# Figure 7: Obstacle avoidance validation

obstacle_rows = read_csv(
    RESULTS / "automatic_obstacle_search.csv"
)

fig, ax = plt.subplots(figsize=(7, 4.5))

invalid = [
    int(r["invalid_states"])
    for r in obstacle_rows
]

bars = ax.bar(
    ["Baseline", "Obstacle-aware"],
    invalid,
    color=["#DC2626", GREEN],
    width=0.5
)

ax.bar_label(bars, padding=5)
ax.set_ylim(0, max(invalid) * 1.25 + 1)

ax.set_ylabel("Invalid sampled states")
ax.set_title("Obstacle Avoidance Validation")

save(fig, "07_obstacle_avoidance.png")


# Generate machine-readable summary

summary = {
    "baseline_success_rate_percent": rates[0],
    "optimized_success_rate_percent": rates[1],
    "optimized_trials": len(optimized),
    "mean_position_error_mm": stats.mean(errors),
    "std_position_error_mm": stats.pstdev(errors),
    "maximum_position_error_mm": max(errors),
    "minimum_position_error_mm": min(errors),
    "mean_localization_error_mm": stats.mean(
        values(after, "localization_error_mm")
    ),
    "mean_end_to_end_time_s": stats.mean(
        values(after, "end_to_end_time_s")
    ),
    "mean_execution_time_s": stats.mean(
        values(after, "execution_time_s")
    ),
    "planner_results": {}
}

for name, group in zip(planners, groups):

    rows = [
        r for r in planner_rows
        if r["planner"] == name
    ]

    summary["planner_results"][name] = {
        "total_trials": len(rows),
        "successful_trials": len(group),
        "success_rate_percent":
            100 * len(group) / len(rows),
        "mean_planning_time_ms": stats.mean(
            values(group, "planning_time_ms")
        ),
        "mean_path_length_rad": stats.mean(
            values(group, "joint_path_length_rad")
        )
    }

output = RESULTS / "benchmark_summary.json"
output.write_text(json.dumps(summary, indent=2))

print("\n===== BENCHMARK SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nAll seven figures generated successfully.")
