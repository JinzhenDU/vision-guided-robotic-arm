#!/usr/bin/env python3

import csv
import math
import subprocess
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetStateValidity

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [f"panda_joint{i}" for i in range(1, 8)]

TARGETS = [
    [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
    [0.3, -0.5, 0.2, -2.0, 0.0, 1.8, 0.8],
]


def obstacle(command, object_id="obstacle_1"):
    manager = str(ROOT / "scripts/obstacle_manager.py")

    if command == "remove":
        result = subprocess.run(
            ["/usr/bin/python3", manager, "list"],
            capture_output=True,
            text=True,
            check=True
        )

        existing_ids = [
            line.split(":", 1)[1].strip()
            for line in result.stdout.splitlines()
            if line.startswith("Object ID:")
        ]

        if object_id not in existing_ids:
            print(f"Obstacle {object_id} absent: skipping removal")
            return

    subprocess.run([
        "/usr/bin/python3",
        manager,
        command,
        "--id", object_id
    ], check=True)


class Experiment(Node):

    def __init__(self):
        super().__init__("obstacle_validation")

        self.action = ActionClient(
            self, MoveGroup, "/move_action"
        )

        self.validity = self.create_client(
            GetStateValidity, "/check_state_validity"
        )

        if not self.action.wait_for_server(timeout_sec=10):
            raise RuntimeError("MoveGroup unavailable")

        if not self.validity.wait_for_service(timeout_sec=10):
            raise RuntimeError("State validity service unavailable")

    def wait(self, future, timeout=30):
        rclpy.spin_until_future_complete(
            self, future, timeout_sec=timeout
        )
        if not future.done():
            raise RuntimeError("Request timed out")
        return future.result()

    def plan(
        self, target, planner_id="",
        start_joints=None,
        allowed_time=10.0,
        attempts=3
    ):
        goal = MoveGroup.Goal()
        req = goal.request

        req.group_name = "panda_arm"
        req.pipeline_id = "ompl"
        req.planner_id = planner_id
        req.allowed_planning_time = float(allowed_time)
        req.num_planning_attempts = int(attempts)
        req.max_velocity_scaling_factor = 0.1
        req.max_acceleration_scaling_factor = 0.1
        req.start_state.is_diff = True

        if start_joints is not None:
            req.start_state.joint_state.name = list(JOINTS)
            req.start_state.joint_state.position = [
                float(v) for v in start_joints
            ]

        constraints = Constraints()

        for name, value in zip(JOINTS, target):
            joint = JointConstraint()
            joint.joint_name = name
            joint.position = float(value)
            joint.tolerance_above = 0.01
            joint.tolerance_below = 0.01
            joint.weight = 1.0
            constraints.joint_constraints.append(joint)

        req.goal_constraints = [constraints]

        goal.planning_options.plan_only = True
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        handle = self.wait(self.action.send_goal_async(goal))

        if not handle.accepted:
            raise RuntimeError("Goal rejected")

        return self.wait(handle.get_result_async()).result

    def validate(self, result):
        trajectory = result.planned_trajectory.joint_trajectory
        points = trajectory.points

        if not points:
            return 0, None, None

        samples = [list(points[0].positions)]

        for a, b in zip(points, points[1:]):
            distance = max(
                abs(x-y)
                for x, y in zip(a.positions, b.positions)
            )

            steps = max(1, math.ceil(distance / 0.02))

            for k in range(1, steps + 1):
                ratio = k / steps
                samples.append([
                    x + ratio * (y-x)
                    for x, y in zip(a.positions, b.positions)
                ])

        invalid = 0

        for positions in samples:
            req = GetStateValidity.Request()
            req.group_name = "panda_arm"
            req.robot_state.is_diff = True
            req.robot_state.joint_state.name = list(
                trajectory.joint_names
            )
            req.robot_state.joint_state.position = positions

            response = self.wait(
                self.validity.call_async(req)
            )

            if not response.valid:
                invalid += 1

        length = sum(
            math.dist(a.positions, b.positions)
            for a, b in zip(points, points[1:])
        )

        return len(samples), invalid, length


def main():
    rclpy.init()
    node = Experiment()
    rows = []

    try:
        obstacle("remove", "obstacle_2")

        for index, target in enumerate(TARGETS, 1):

            print(f"\n===== TARGET {index} =====")

            obstacle("remove")
            baseline = node.plan(target)

            if baseline.error_code.val != 1:
                print("Baseline planning failed")
                rows.append([
                    index, "baseline",
                    baseline.error_code.val,
                    baseline.planning_time,
                    0, None, None
                ])
                continue

            obstacle("add")

            for condition in ["baseline", "obstacle_aware"]:

                result = (
                    baseline if condition == "baseline"
                    else node.plan(target)
                )

                if result.error_code.val == 1:
                    total, invalid, length = node.validate(result)
                else:
                    total, invalid, length = 0, None, None

                print(f"\nCondition: {condition}")
                print(f"Error code: {result.error_code.val}")
                print(f"Planning time: {result.planning_time:.6f} s")
                print(f"Sampled states: {total}")
                print(f"Invalid states: {invalid}")
                print(f"Joint path length: {length}")

                rows.append([
                    index, condition,
                    result.error_code.val,
                    result.planning_time,
                    total, invalid, length
                ])

    finally:
        output = ROOT / "results/benchmarks/obstacle_validation.csv"

        with output.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "target", "condition", "error_code",
                "planning_time_s", "sampled_states",
                "invalid_states", "joint_path_length_rad"
            ])
            writer.writerows(rows)

        print(f"\nResults saved to: {output}")

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
