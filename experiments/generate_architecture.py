#!/usr/bin/env python3

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]

fig, ax = plt.subplots(figsize=(15, 8))

ax.set_xlim(0, 15)
ax.set_ylim(0, 8)
ax.axis("off")

fig.patch.set_facecolor("white")

BLUE = "#2563EB"
PURPLE = "#7C3AED"
GREEN = "#059669"
ORANGE = "#D97706"
GRAY = "#475569"


def node(x, y, w, h, title, subtitle, color):

    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        facecolor=color,
        edgecolor=color,
        alpha=0.09,
        linewidth=1.5
    )

    ax.add_patch(patch)

    ax.text(
        x + w/2, y + h*0.65,
        title,
        ha="center", va="center",
        fontsize=12,
        fontweight="bold",
        color=color
    )

    ax.text(
        x + w/2, y + h*0.30,
        subtitle,
        ha="center", va="center",
        fontsize=9,
        color=GRAY,
        linespacing=1.5
    )


def arrow(x1, y1, x2, y2):

    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>",
            "color": GRAY,
            "lw": 1.6
        }
    )


ax.text(
    7.5, 7.65,
    "Vision-Guided Robotic Arm Control",
    fontsize=22,
    fontweight="bold",
    ha="center",
    color="#0F172A"
)

ax.text(
    7.5, 7.18,
    "ROS 2 | Gazebo | OpenCV | MoveIt 2 | Franka Panda",
    fontsize=12,
    ha="center",
    color=GRAY
)

node(
    0.5, 5.3, 3.5, 1.3,
    "Gazebo RGB-D Camera",
    "RGB images / Depth images\nCamera intrinsics",
    BLUE
)

node(
    5.75, 5.3, 3.5, 1.3,
    "ROS 2 + OpenCV",
    "Topic isolation / Synchronization\nHSV segmentation",
    BLUE
)

node(
    11, 5.3, 3.5, 1.3,
    "3D Localization",
    "Depth filtering / Back-projection\nCamera-to-base transformation",
    PURPLE
)

arrow(4, 5.95, 5.75, 5.95)
arrow(9.25, 5.95, 11, 5.95)

node(
    11, 3.2, 3.5, 1.3,
    "Inverse Kinematics",
    "Cartesian approach pose\nJoint configuration",
    PURPLE
)

node(
    5.75, 3.2, 3.5, 1.3,
    "MoveIt 2 + OMPL",
    "RRTConnect / RRT* / PRM\nMotion trajectory generation",
    GREEN
)

node(
    0.5, 3.2, 3.5, 1.3,
    "Planning Scene",
    "Collision objects\nSampled trajectory validation",
    GREEN
)

arrow(12.75, 5.3, 12.75, 4.5)
arrow(11, 3.85, 9.25, 3.85)
arrow(5.75, 3.85, 4, 3.85)

node(
    0.5, 1.1, 3.5, 1.3,
    "Panda Execution",
    "MoveIt ExecuteTrajectory\nMock controller / RViz2",
    ORANGE
)

node(
    5.75, 1.1, 3.5, 1.3,
    "Forward Kinematics",
    "Joint feedback\nCartesian position error",
    ORANGE
)

node(
    11, 1.1, 3.5, 1.3,
    "Quantitative Evaluation",
    "Success rate / Planning latency\nAccuracy / Joint-space path length",
    ORANGE
)

arrow(2.25, 3.2, 2.25, 2.4)
arrow(4, 1.75, 5.75, 1.75)
arrow(9.25, 1.75, 11, 1.75)

ax.text(
    7.5, 0.35,
    "Simulation-based single-shot positioning | "
    "Fixed camera calibration | Mock robot controller",
    ha="center",
    fontsize=10,
    color=GRAY
)

output = ROOT / "figures"
output.mkdir(exist_ok=True)

for extension in ["png", "svg"]:

    path = output / f"00_system_architecture.{extension}"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    print(f"Generated: {path}")

plt.close(fig)
