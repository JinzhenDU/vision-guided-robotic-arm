#!/usr/bin/env python3

import json
import time
import subprocess
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_FRAME = "panda_link7"
HEIGHT_OFFSET = 0.0

data = json.loads(
    (ROOT / "results/benchmarks/"
     "vision_obstacle_avoidance.json").read_text()
)

x, y, old_z = data["obstacle_position_m"]
size = data["obstacle_size_m"]

rclpy.init()
node = Node("adjust_obstacle_height")

buffer = Buffer()
listener = TransformListener(buffer, node)

height = None

try:
    deadline = time.monotonic() + 10

    while time.monotonic() < deadline:

        rclpy.spin_once(node, timeout_sec=0.1)

        if buffer.can_transform(
            "panda_link0",
            REFERENCE_FRAME,
            Time()
        ):

            transform = buffer.lookup_transform(
                "panda_link0",
                REFERENCE_FRAME,
                Time()
            )

            p = transform.transform.translation

            print("\n===== CURRENT LINK 7 POSITION =====")
            print(f"X: {p.x:.4f} m")
            print(f"Y: {p.y:.4f} m")
            print(f"Z: {p.z:.4f} m")

            height = p.z + HEIGHT_OFFSET
            break

finally:
    node.destroy_node()
    rclpy.shutdown()

if height is None:
    raise RuntimeError("Link 7 transformation unavailable")

if not 0.05 <= height <= 1.2:
    raise RuntimeError("Invalid obstacle height")

subprocess.run([
    "/usr/bin/python3",
    str(ROOT / "scripts/obstacle_manager.py"),
    "add",
    "--id", "vision_demo_obstacle",
    "--x", str(x),
    "--y", str(y),
    "--z", str(height / 2),
    "--sx", str(size),
    "--sy", str(size),
    "--sz", str(height)
], check=True)

color_script = ROOT / "scripts/set_scene_colors.py"

if color_script.exists():
    subprocess.run([
        "/usr/bin/python3",
        str(color_script)
    ], check=True)
else:
    print("Color script missing; geometry updated only.")

print("\n===== OBSTACLE UPDATED =====")
print(f"Reference: {REFERENCE_FRAME}")
print(f"Obstacle height: {height:.4f} m")
print(f"Obstacle center Z: {height/2:.4f} m")
print("Bottom: Ground level")
print("Top: Link 7 height")
