#!/usr/bin/env python3

import argparse
import csv
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from action_msgs.msg import GoalStatus


class PandaController(Node):

    def __init__(self):
        super().__init__("panda_joint_controller")
        self.client = ActionClient(
            self, MoveGroup, "/move_action"
        )

    def move_to_joints(self, positions, execute=False):

        if not self.client.wait_for_server(timeout_sec=10):
            raise RuntimeError("MoveGroup action unavailable")

        goal = MoveGroup.Goal()
        request = goal.request

        request.group_name = "panda_arm"
        request.pipeline_id = "ompl"
        request.allowed_planning_time = 5.0
        request.num_planning_attempts = 3
        request.max_velocity_scaling_factor = 0.1
        request.max_acceleration_scaling_factor = 0.1
        request.start_state.is_diff = True

        constraints = Constraints()

        for i, position in enumerate(positions):
            joint = JointConstraint()
            joint.joint_name = f"panda_joint{i + 1}"
            joint.position = float(position)
            joint.tolerance_above = 0.01
            joint.tolerance_below = 0.01
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)

        request.goal_constraints = [constraints]

        goal.planning_options.plan_only = not execute
        goal.planning_options.replan = False
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        start = time.perf_counter()

        future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(
            self, future, timeout_sec=10
        )

        if not future.done():
            raise RuntimeError("Goal response timeout")

        handle = future.result()

        if not handle.accepted:
            raise RuntimeError("Motion request rejected")

        future = handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, future, timeout_sec=120
        )

        if not future.done():
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(
                self, cancel, timeout_sec=5
            )
            raise RuntimeError("Motion result timeout")

        response = future.result()
        result = response.result
        elapsed = time.perf_counter() - start

        success = (
            result.error_code.val == 1
            and response.status == GoalStatus.STATUS_SUCCEEDED
        )

        points = result.planned_trajectory.joint_trajectory.points

        path_length = sum(
            math.dist(a.positions, b.positions)
            for a, b in zip(points, points[1:])
        )

        print("\n========== MOTION RESULT ==========")
        print(f"Mode: {'EXECUTE' if execute else 'PLAN ONLY'}")
        print(f"Success: {success}")
        print(f"Error code: {result.error_code.val}")
        print(f"Planning time: {result.planning_time:.6f} s")
        print(f"Total response time: {elapsed:.6f} s")
        print(f"Trajectory points: {len(points)}")
        print(f"Joint path length: {path_length:.6f} rad")
        print("===================================")

        output = Path(__file__).resolve().parents[1]
        output = output / "results/benchmarks/joint_control.csv"
        output.parent.mkdir(parents=True, exist_ok=True)

        new_file = not output.exists()

        with output.open("a", newline="") as file:
            writer = csv.writer(file)

            if new_file:
                writer.writerow([
                    "mode", "success", "error_code",
                    "planning_time_s", "response_time_s",
                    "trajectory_points", "joint_path_length_rad"
                ])

            writer.writerow([
                "execute" if execute else "plan_only",
                success,
                result.error_code.val,
                result.planning_time,
                elapsed,
                len(points),
                path_length
            ])

        print(f"Results saved to: {output}")

        return success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    targets = [
        [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        [0.3, -0.5, 0.2, -2.0, 0.0, 1.8, 0.8],
        [-0.3, -0.6, -0.2, -2.1, 0.1, 1.7, 0.5]
    ]

    rclpy.init()
    node = PandaController()

    try:
        for i, target in enumerate(targets):
            print(f"\nTarget {i + 1}: {target}")

            if not node.move_to_joints(target, args.execute):
                print("Motion failed. Stopping.")
                return 1

            time.sleep(1)

        return 0

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
