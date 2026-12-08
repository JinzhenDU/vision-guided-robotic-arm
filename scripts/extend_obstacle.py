#!/usr/bin/env python3

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

data = json.loads(
    (
        ROOT /
        "results/benchmarks/vision_obstacle_avoidance.json"
    ).read_text()
)

if not data.get("success"):
    raise RuntimeError("No successful obstacle search result")

x, y, old_z = data["obstacle_position_m"]
size = data["obstacle_size_m"]

height = old_z + size / 2
new_z = height / 2

if height <= 0:
    raise RuntimeError("Invalid obstacle height")

subprocess.run([
    "/usr/bin/python3",
    str(ROOT / "scripts/obstacle_manager.py"),
    "add",
    "--id", "vision_demo_obstacle",
    "--x", str(x),
    "--y", str(y),
    "--z", str(new_z),
    "--sx", str(size),
    "--sy", str(size),
    "--sz", str(height)
], check=True)

subprocess.run([
    "/usr/bin/python3",
    str(ROOT / "scripts/set_scene_colors.py")
], check=True)

print("\n===== GROUNDED OBSTACLE =====")
print(f"Original center Z: {old_z:.3f} m")
print(f"Original height: {size:.3f} m")
print(f"New center Z: {new_z:.3f} m")
print(f"New height: {height:.3f} m")
print("Bottom surface: Z = 0")
print("Obstacle color: RED")
print("Target color: GREEN")
