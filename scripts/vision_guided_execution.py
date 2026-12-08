#!/usr/bin/env python3

import json
import math
import sys
import time
from pathlib import Path

import rclpy

from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetPositionFK, GetPlanningScene
from moveit_msgs.msg import PlanningSceneComponents

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "experiments"))

from obstacle_validation import Experiment, JOINTS


def main():

    source = ROOT / "results/perception/vision_guided_plan.json"
    data = json.loads(source.read_text())

    target = data["approach_position_base_m"]
    joints = data["joint_target_rad"]
    link = data["controlled_link"]

    rclpy.init()
    node = Experiment()

    try:
        execution = ActionClient(
            node,
            ExecuteTrajectory,
            "/execute_trajectory"
        )

        fk = node.create_client(
            GetPositionFK, "/compute_fk"
        )

        scene = node.create_client(
            GetPlanningScene, "/get_planning_scene"
        )

        if not execution.wait_for_server(timeout_sec=10):
            raise RuntimeError("Execution server unavailable")

        for client in [fk, scene]:
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError("Required service unavailable")

        def current_state():
            request = GetPlanningScene.Request()
            request.components.components = (
                PlanningSceneComponents.ROBOT_STATE
            )
            response = node.wait(scene.call_async(request))
            return response.scene.robot_state

        print("\n===== GENERATING TRAJECTORY =====")

        found = False

        for attempt in range(1, 11):

            print(f"Planning attempt {attempt}/10")

            result = node.plan(
                joints,
                planner_id="RRTConnectkConfigDefault",
                allowed_time=5.0,
                attempts=3
            )

            print(f"Planning error code: {result.error_code.val}")

            if result.error_code.val != 1:
                print(result.error_code)
                continue

            samples, invalid, length = node.validate(result)

            print(f"Sampled states: {samples}")
            print(f"Invalid states: {invalid}")
            print(f"Path length: {length:.4f} rad")

            if samples > 0 and invalid == 0:
                found = True
                print("Valid obstacle-aware trajectory found.")
                break

        if not found:
            raise RuntimeError(
                "No valid trajectory after 10 attempts"
            )

        trajectory = result.planned_trajectory
        jt = trajectory.joint_trajectory

        state = current_state()
        mapping = dict(zip(
            state.joint_state.name,
            state.joint_state.position
        ))

        start_error = max(
            abs(mapping[name] - position)
            for name, position in zip(
                jt.joint_names,
                jt.points[0].positions
            )
        )

        if start_error > 0.02:
            raise RuntimeError("Robot start state has changed")

        print("\n===== EXECUTING TRAJECTORY =====")

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory

        start = time.perf_counter()

        handle = node.wait(
            execution.send_goal_async(goal)
        )

        if not handle.accepted:
            raise RuntimeError("Execution goal rejected")

        future = handle.get_result_async()

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=120
        )

        if not future.done():
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(
                node, cancel, timeout_sec=5
            )
            raise RuntimeError("Execution timed out")

        response = future.result()

        execution_time = time.perf_counter() - start

        success = (
            response.status == GoalStatus.STATUS_SUCCEEDED
            and response.result.error_code.val == 1
        )

        if not success:
            raise RuntimeError(
                f"Execution failed: {response.result.error_code.val}"
            )

        time.sleep(0.5)

        print("\n===== MEASURING FINAL POSITION =====")

        state = current_state()

        request = GetPositionFK.Request()
        request.header.frame_id = "panda_link0"
        request.fk_link_names = [link]
        request.robot_state = state

        response_fk = node.wait(
            fk.call_async(request)
        )

        if response_fk.error_code.val != 1:
            raise RuntimeError("Forward kinematics failed")

        position = response_fk.pose_stamped[0].pose.position

        actual = [
            position.x,
            position.y,
            position.z
        ]

        position_error = math.dist(
            actual, target
        ) * 1000

        mapping = dict(zip(
            state.joint_state.name,
            state.joint_state.position
        ))

        actual_joints = [
            mapping[name] for name in JOINTS
        ]

        joint_error = [
            abs(a-b)
            for a, b in zip(actual_joints, joints)
        ]

        report = {
            "execution_success": success,
            "controlled_link": link,
            "desired_position_m": target,
            "actual_position_m": actual,
            "position_error_mm": position_error,
            "surface_localization_error_mm":
                data["surface_localization_error_mm"],
            "execution_response_time_s": execution_time,
            "planning_time_ms":
                result.planning_time * 1000,
            "sampled_states": samples,
            "invalid_states": invalid,
            "joint_path_length_rad": length,
            "maximum_joint_error_rad": max(joint_error),
            "mean_joint_error_rad":
                sum(joint_error) / len(joint_error)
        }

        output = (
            ROOT /
            "results/perception/vision_guided_execution.json"
        )

        output.write_text(json.dumps(report, indent=2))

        print("\n===== VISION-GUIDED EXECUTION RESULT =====")
        print(json.dumps(report, indent=2))

        print(f"\nResults saved to: {output}")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
