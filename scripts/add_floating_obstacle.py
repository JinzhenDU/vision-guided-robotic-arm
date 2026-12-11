#!/usr/bin/env python3

import argparse
import subprocess
from pathlib import Path

import rclpy
from rclpy.node import Node

from moveit_msgs.srv import (
    GetPlanningScene,
    ApplyPlanningScene
)

from moveit_msgs.msg import (
    PlanningSceneComponents,
    ObjectColor
)

from shape_msgs.msg import SolidPrimitive

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument("--gap", type=float, default=0.25)
parser.add_argument("--height", type=float, default=0.12)
parser.add_argument("--dx", type=float, default=0.06)
parser.add_argument("--dy", type=float, default=0.06)

args = parser.parse_args()

if args.gap <= 0 or args.height <= 0:
    raise ValueError("Gap and height must be positive")

rclpy.init()
node = Node("add_floating_obstacle")


def call(service_type, name, request):

    client = node.create_client(service_type, name)

    if not client.wait_for_service(timeout_sec=10):
        raise RuntimeError(f"Service unavailable: {name}")

    future = client.call_async(request)

    rclpy.spin_until_future_complete(
        node, future, timeout_sec=10
    )

    if not future.done() or future.result() is None:
        raise RuntimeError(f"Service failed: {name}")

    return future.result()


try:

    request = GetPlanningScene.Request()

    request.components.components = (
        PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
    )

    response = call(
        GetPlanningScene,
        "/get_planning_scene",
        request
    )

    lower = next(
        (
            obj for obj in
            response.scene.world.collision_objects
            if obj.id == "vision_demo_obstacle"
        ),
        None
    )

    if lower is None:
        raise RuntimeError("Lower obstacle not found")

    if len(lower.primitives) != 1:
        raise RuntimeError("Expected one box primitive")

    if lower.primitives[0].type != SolidPrimitive.BOX:
        raise RuntimeError("Expected box geometry")

    if lower.header.frame_id not in ("panda_link0", "world"):
        raise RuntimeError("Unexpected reference frame")

    for q in [
        lower.pose.orientation,
        lower.primitive_poses[0].orientation
    ]:
        if max(abs(q.x), abs(q.y), abs(q.z)) > 1e-6:
            raise RuntimeError("Expected axis-aligned box")

    p = lower.primitive_poses[0].position
    origin = lower.pose.position

    x = origin.x + p.x
    y = origin.y + p.y
    z = origin.z + p.z

    sx, sy, sz = lower.primitives[0].dimensions

    lower_top = z + sz / 2

    upper_x = x + args.dx
    upper_y = y + args.dy
    upper_z = lower_top + args.gap + args.height / 2

    overlap_x = max(0.0, sx - abs(args.dx))
    overlap_y = max(0.0, sy - abs(args.dy))

    overlap = overlap_x * overlap_y / (sx * sy) * 100

    if not 0 < overlap < 100:
        raise RuntimeError(
            "Adjust offsets to obtain partial overlap"
        )

    subprocess.run([
        "/usr/bin/python3",
        str(ROOT / "scripts/obstacle_manager.py"),
        "add",
        "--id", "vision_floating_obstacle",
        "--x", str(upper_x),
        "--y", str(upper_y),
        "--z", str(upper_z),
        "--sx", str(sx),
        "--sy", str(sy),
        "--sz", str(args.height)
    ], check=True)

    request = ApplyPlanningScene.Request()
    request.scene.is_diff = True
    request.scene.robot_state.is_diff = True

    colors = {
        "red_target": (0.0, 0.85, 0.1),
        "vision_demo_obstacle": (1.0, 0.0, 0.0),
        "vision_floating_obstacle": (1.0, 0.0, 0.0),
        "workspace_ground": (0.75, 0.77, 0.80)
    }

    for name, rgb in colors.items():

        color = ObjectColor()
        color.id = name

        color.color.r = rgb[0]
        color.color.g = rgb[1]
        color.color.b = rgb[2]
        color.color.a = 1.0

        request.scene.object_colors.append(color)

    response = call(
        ApplyPlanningScene,
        "/apply_planning_scene",
        request
    )

    if not response.success:
        raise RuntimeError("Color update failed")

    print("\n===== TWO-OBSTACLE WORKSPACE =====")

    print(f"Lower center: {[x, y, z]}")
    print(f"Upper center: {[upper_x, upper_y, upper_z]}")
    print(f"Lower obstacle top: {lower_top:.4f} m")
    print(f"Vertical gap: {args.gap:.4f} m")
    print(f"X offset: {args.dx:.4f} m")
    print(f"Y offset: {args.dy:.4f} m")
    print(f"Horizontal overlap: {overlap:.1f}%")
    print("Floating obstacle added successfully.")

finally:
    node.destroy_node()
    rclpy.shutdown()
