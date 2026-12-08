#!/usr/bin/env python3

import json
import math
import sys
import subprocess
import itertools
from pathlib import Path

import rclpy

from moveit_msgs.srv import (
    GetStateValidity,
    GetPositionFK
)

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "experiments"))

from obstacle_validation import Experiment, JOINTS

OBSTACLE_ID = "vision_demo_obstacle"

OUTPUT = ROOT / "results/benchmarks/vision_obstacle_avoidance.json"


def manage_obstacle(command, position=None, size=0.12):

    args = [
        "/usr/bin/python3",
        str(ROOT / "scripts/obstacle_manager.py"),
        command
    ]

    if command != "list":
        args += ["--id", OBSTACLE_ID]

    if position is not None:
        args += [
            "--x", str(position[0]),
            "--y", str(position[1]),
            "--z", str(position[2]),
            "--sx", str(size),
            "--sy", str(size),
            "--sz", str(size)
        ]

    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=True
    ).stdout


def remove_obstacle():

    scene = manage_obstacle("list")

    if OBSTACLE_ID in scene:
        manage_obstacle("remove")


class VisionObstacleExperiment(Experiment):

    def valid(self, names, positions):

        req = GetStateValidity.Request()
        req.group_name = "panda_arm"
        req.robot_state.is_diff = True
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = [
            float(v) for v in positions
        ]

        response = self.wait(
            self.validity.call_async(req)
        )

        return response.valid

    def search_positions(self, trajectory):

        client = self.create_client(
            GetPositionFK,
            "/compute_fk"
        )

        if not client.wait_for_service(timeout_sec=10):
            raise RuntimeError("FK service unavailable")

        points = trajectory.points

        indices = sorted(set(
            int((len(points)-1) * ratio)
            for ratio in [0.2, 0.35, 0.5, 0.65, 0.8]
        ))

        candidates = []

        for index in indices:

            req = GetPositionFK.Request()

            req.header.frame_id = "panda_link0"

            req.fk_link_names = [
                "panda_link4",
                "panda_link5",
                "panda_link6",
                "panda_link7",
                "panda_link8"
            ]

            req.robot_state.is_diff = True

            req.robot_state.joint_state.name = list(
                trajectory.joint_names
            )

            req.robot_state.joint_state.position = list(
                points[index].positions
            )

            response = self.wait(
                client.call_async(req)
            )

            if response.error_code.val != 1:
                continue

            for pose in response.pose_stamped:

                p = pose.pose.position

                for dx, dy, dz in [
                    (0, 0, 0),
                    (0.07, 0, 0),
                    (-0.07, 0, 0),
                    (0, 0.07, 0),
                    (0, -0.07, 0),
                    (0, 0, 0.07),
                    (0, 0, -0.07)
                ]:

                    xyz = (
                        round(p.x + dx, 3),
                        round(p.y + dy, 3),
                        round(p.z + dz, 3)
                    )

                    if xyz[2] > 0.15:
                        candidates.append(xyz)

        return list(dict.fromkeys(candidates))


def main():

    source = (
        ROOT /
        "results/perception/vision_guided_plan.json"
    )

    data = json.loads(source.read_text())

    if data["planning_error_code"] != 1:
        raise RuntimeError("Vision-guided plan unavailable")

    target = data["joint_target_rad"]

    OUTPUT.unlink(missing_ok=True)

    remove_obstacle()

    rclpy.init()
    node = VisionObstacleExperiment()

    found = False

    try:

        print("\n===== BASELINE TRAJECTORY =====")

        baseline = node.plan(
            target,
            planner_id="RRTConnectkConfigDefault"
        )

        if baseline.error_code.val != 1:
            raise RuntimeError("Baseline planning failed")

        trajectory = (
            baseline.planned_trajectory.joint_trajectory
        )

        if len(trajectory.points) < 2:
            raise RuntimeError("Baseline trajectory too short")

        names = trajectory.joint_names

        start = trajectory.points[0].positions
        end = trajectory.points[-1].positions

        samples, invalid, length = node.validate(
            baseline
        )

        if samples == 0 or invalid != 0:
            raise RuntimeError("Baseline trajectory invalid")

        print(f"Baseline path length: {length:.4f} rad")

        candidates = node.search_positions(trajectory)

        print(
            f"Generated {len(candidates)} "
            "candidate obstacle positions"
        )

        print("\n===== AUTOMATIC OBSTACLE SEARCH =====")

        for index, position in enumerate(candidates, 1):

            manage_obstacle(
                "add", position=position, size=0.12
            )

            # Start and goal must remain collision-free.

            if not node.valid(names, start):
                continue

            if not node.valid(names, end):
                continue

            if not node.valid(JOINTS, target):
                continue

            # Check whether the original trajectory
            # intersects the newly added obstacle.

            b_samples, b_invalid, b_length = (
                node.validate(baseline)
            )

            if not b_invalid:
                continue

            print(
                f"\nCandidate {index}: {position}"
            )

            print(
                f"Baseline invalid states: "
                f"{b_invalid}/{b_samples}"
            )

            # Replan with obstacle present.

            result = node.plan(
                target,
                planner_id="RRTConnectkConfigDefault",
                allowed_time=5.0,
                attempts=3
            )

            if result.error_code.val != 1:
                continue

            a_samples, a_invalid, a_length = (
                node.validate(result)
            )

            if a_samples == 0 or a_invalid != 0:
                continue

            report = {
                "success": True,
                "obstacle_id": OBSTACLE_ID,
                "obstacle_position_m": list(position),
                "obstacle_size_m": 0.12,
                "approach_position_m":
                    data["approach_position_base_m"],
                "baseline": {
                    "sampled_states": b_samples,
                    "invalid_states": b_invalid,
                    "joint_path_length_rad": b_length,
                    "planning_time_ms":
                        baseline.planning_time * 1000
                },
                "obstacle_aware": {
                    "sampled_states": a_samples,
                    "invalid_states": a_invalid,
                    "joint_path_length_rad": a_length,
                    "planning_time_ms":
                        result.planning_time * 1000
                },
                "execution_performed": False
            }

            OUTPUT.parent.mkdir(
                parents=True, exist_ok=True
            )

            OUTPUT.write_text(
                json.dumps(report, indent=2)
            )

            found = True

            print("\n===== SUCCESS =====")
            print(json.dumps(report, indent=2))

            break

        if not found:
            raise RuntimeError(
                "No suitable obstacle found. "
                "A different starting configuration "
                "may be necessary."
            )

    finally:

        node.destroy_node()
        rclpy.shutdown()

        if not found:
            remove_obstacle()


if __name__ == "__main__":
    main()
