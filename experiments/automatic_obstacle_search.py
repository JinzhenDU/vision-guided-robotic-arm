#!/usr/bin/env python3

import csv
import math
import itertools

import rclpy

from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene
from moveit_msgs.srv import GetPlanningScene
from moveit_msgs.srv import GetStateValidity

from obstacle_validation import Experiment, ROOT, JOINTS, obstacle


OBJECT_ID = "search_obstacle"


class ObstacleSearch(Experiment):

    def __init__(self):
        super().__init__()

        self.scene_update = self.create_client(
            ApplyPlanningScene, "/apply_planning_scene"
        )

        self.scene_query = self.create_client(
            GetPlanningScene, "/get_planning_scene"
        )

        for client in [self.scene_update, self.scene_query]:
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError("Scene service unavailable")

    def objects(self):
        req = GetPlanningScene.Request()
        req.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_NAMES
        )

        result = self.wait(
            self.scene_query.call_async(req)
        )

        return [
            obj.id
            for obj in result.scene.world.collision_objects
        ]

    def set_box(self, center=None, size=0.12):

        obj = CollisionObject()
        obj.header.frame_id = "panda_link0"
        obj.id = OBJECT_ID
        obj.pose.orientation.w = 1.0

        if center is None:
            if OBJECT_ID not in self.objects():
                return

            obj.operation = CollisionObject.REMOVE

        else:
            primitive = SolidPrimitive()
            primitive.type = SolidPrimitive.BOX
            primitive.dimensions = [size, size, size]

            pose = Pose()
            pose.position.x = float(center[0])
            pose.position.y = float(center[1])
            pose.position.z = float(center[2])
            pose.orientation.w = 1.0

            obj.primitives = [primitive]
            obj.primitive_poses = [pose]
            obj.operation = CollisionObject.ADD

        req = ApplyPlanningScene.Request()
        req.scene.is_diff = True
        req.scene.robot_state.is_diff = True
        req.scene.world.collision_objects = [obj]

        result = self.wait(
            self.scene_update.call_async(req)
        )

        if not result.success:
            raise RuntimeError("Obstacle update failed")

    def valid_state(self, names, positions):

        req = GetStateValidity.Request()
        req.group_name = "panda_arm"
        req.robot_state.is_diff = True
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = list(positions)

        return self.wait(
            self.validity.call_async(req)
        ).valid


def main():

    rclpy.init()
    node = ObstacleSearch()

    output = (
        ROOT / "results/benchmarks/automatic_obstacle_search.csv"
    )

    found = False

    try:
        obstacle("remove", "obstacle_1")
        obstacle("remove", "obstacle_2")
        node.set_box()

        if node.objects():
            raise RuntimeError(
                f"Unexpected obstacles: {node.objects()}"
            )

        target = [
            1.0, -0.5, 0.2, -2.0, 0.0, 1.8, 0.8
        ]

        baseline = node.plan(target)

        if baseline.error_code.val != 1:
            raise RuntimeError("Baseline planning failed")

        traj = baseline.planned_trajectory.joint_trajectory
        points = traj.points

        if len(points) < 3:
            raise RuntimeError("Baseline trajectory too short")

        names = list(traj.joint_names)
        start = list(points[0].positions)
        end = list(points[-1].positions)

        baseline_samples, baseline_invalid, baseline_length = (
            node.validate(baseline)
        )

        if baseline_invalid != 0:
            raise RuntimeError("Original baseline is invalid")

        print("\n===== BASELINE CREATED =====")
        print(f"Planning time: {baseline.planning_time:.6f} s")
        print(f"Path length: {baseline_length:.6f} rad")

        candidates = list(itertools.product(
            [0.25, 0.35, 0.45, 0.55, 0.65],
            [-0.25, -0.1, 0.05, 0.2, 0.35],
            [0.25, 0.40, 0.55, 0.70]
        ))

        print(f"Candidate obstacle positions: {len(candidates)}")

        with output.open("w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "condition", "obstacle_x", "obstacle_y",
                "obstacle_z", "obstacle_size_m",
                "error_code", "planning_time_s",
                "sampled_states", "invalid_states",
                "joint_path_length_rad"
            ])

            for index, center in enumerate(candidates, 1):

                node.set_box(center)

                if index % 10 == 0:
                    print(
                        f"Checking candidate {index}/{len(candidates)}",
                        flush=True
                    )

                if not node.valid_state(names, start):
                    continue

                if not node.valid_state(names, end):
                    continue

                if not node.valid_state(JOINTS, target):
                    continue

                total, invalid, length = node.validate(baseline)

                if not invalid:
                    continue

                print(f"\nBlocking obstacle found: {center}")
                print(f"Baseline invalid states: {invalid}")

                alternative = node.plan(target)

                if alternative.error_code.val != 1:
                    print("Replanning failed; trying next position")
                    continue

                new_total, new_invalid, new_length = (
                    node.validate(alternative)
                )

                if new_total == 0 or new_invalid != 0:
                    print("Alternative validation failed")
                    continue

                writer.writerow([
                    "baseline", *center, 0.12,
                    baseline.error_code.val,
                    baseline.planning_time,
                    total, invalid, length
                ])

                writer.writerow([
                    "obstacle_aware", *center, 0.12,
                    alternative.error_code.val,
                    alternative.planning_time,
                    new_total, new_invalid, new_length
                ])

                file.flush()

                print("\n===== OBSTACLE AVOIDANCE SUCCESS =====")
                print(f"Obstacle center: {center}")
                print(f"Baseline invalid states: {invalid}")
                print(f"Alternative invalid states: {new_invalid}")
                print(f"Baseline length: {length:.6f} rad")
                print(f"Alternative length: {new_length:.6f} rad")
                print(f"Results saved to: {output}")

                found = True
                break

        if not found:
            print("No suitable obstacle found in candidate grid.")

    finally:
        if not found:
            node.set_box()

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
