#!/usr/bin/env python3

import argparse

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene
from moveit_msgs.srv import GetPlanningScene


class ObstacleManager(Node):

    def __init__(self):
        super().__init__("obstacle_manager")

        self.client = self.create_client(
            ApplyPlanningScene, "/apply_planning_scene"
        )

        self.scene_client = self.create_client(
            GetPlanningScene, "/get_planning_scene"
        )

    def call_service(self, client, request):

        if not client.wait_for_service(timeout_sec=10):
            raise RuntimeError("Service unavailable")

        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self, future, timeout_sec=10
        )

        if not future.done():
            raise RuntimeError("Service timeout")

        return future.result()

    def update_obstacle(self, args):

        obj = CollisionObject()
        obj.header.frame_id = "panda_link0"
        obj.id = args.id

        if args.command == "add":

            primitive = SolidPrimitive()
            primitive.type = SolidPrimitive.BOX
            primitive.dimensions = [
                args.sx, args.sy, args.sz
            ]

            pose = Pose()
            pose.position.x = args.x
            pose.position.y = args.y
            pose.position.z = args.z
            pose.orientation.w = 1.0

            obj.pose.orientation.w = 1.0
            obj.primitives = [primitive]
            obj.primitive_poses = [pose]
            obj.operation = CollisionObject.ADD

        else:
            obj.operation = CollisionObject.REMOVE

        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True
        request.scene.world.collision_objects = [obj]

        result = self.call_service(
            self.client, request
        )

        if not result.success:
            raise RuntimeError("Scene update failed")

        print(f"Obstacle {args.command}: SUCCESS")
        print(f"Object ID: {args.id}")

    def list_obstacles(self):

        request = GetPlanningScene.Request()

        request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        )

        result = self.call_service(
            self.scene_client, request
        )

        objects = result.scene.world.collision_objects

        print("\n===== PLANNING SCENE =====")
        print(f"Number of obstacles: {len(objects)}")

        for obj in objects:
            print(f"Object ID: {obj.id}")
            for primitive in obj.primitives:
                print(f"Dimensions: {primitive.dimensions}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command", choices=["add", "remove", "list"]
    )

    parser.add_argument("--id", default="obstacle_1")

    parser.add_argument("--x", type=float, default=0.45)
    parser.add_argument("--y", type=float, default=0.0)
    parser.add_argument("--z", type=float, default=0.35)

    parser.add_argument("--sx", type=float, default=0.15)
    parser.add_argument("--sy", type=float, default=0.15)
    parser.add_argument("--sz", type=float, default=0.30)

    args = parser.parse_args()

    rclpy.init()
    node = ObstacleManager()

    try:
        if args.command != "list":
            node.update_obstacle(args)

        node.list_obstacles()

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
