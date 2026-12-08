#!/usr/bin/env python3

import rclpy

from rclpy.node import Node
from moveit_msgs.srv import ApplyPlanningScene
from moveit_msgs.msg import ObjectColor


def main():

    rclpy.init()
    node = Node("set_scene_colors")

    try:

        client = node.create_client(
            ApplyPlanningScene,
            "/apply_planning_scene"
        )

        if not client.wait_for_service(timeout_sec=10):
            raise RuntimeError("Planning scene unavailable")

        request = ApplyPlanningScene.Request()

        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True

        colors = {
            "red_target": (0.0, 0.85, 0.1, 1.0),
            "vision_demo_obstacle": (1.0, 0.05, 0.05, 1.0),
            "workspace_ground": (0.75, 0.77, 0.80, 1.0)
        }

        for name, rgba in colors.items():

            obj = ObjectColor()
            obj.id = name

            obj.color.r = rgba[0]
            obj.color.g = rgba[1]
            obj.color.b = rgba[2]
            obj.color.a = rgba[3]

            request.scene.object_colors.append(obj)

        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=10
        )

        if not future.done():
            raise RuntimeError("Color update timed out")

        if not future.result().success:
            raise RuntimeError("Color update failed")

        print("===== SCENE COLORS UPDATED =====")
        print("Target: GREEN")
        print("Obstacle: RED")
        print("Ground: LIGHT GRAY")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
