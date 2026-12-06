#!/usr/bin/env python3

import json
import math
import sys
import time
from pathlib import Path

import rclpy

from moveit_msgs.srv import GetPositionIK
from moveit_msgs.srv import GetPlanningScene
from moveit_msgs.msg import PlanningSceneComponents

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "experiments"))

from obstacle_validation import Experiment, JOINTS


def main():

    source = ROOT / "results/perception/localization_red.json"

    data = json.loads(source.read_text())

    if data["detection_count"] != 1:
        raise RuntimeError("Expected exactly one red target")

    x, y, z = data["detections"][0][
        "position_camera_optical_m"
    ]

    if not all(math.isfinite(v) for v in [x, y, z]):
        raise RuntimeError("Invalid target coordinates")

    # Fixed camera extrinsic calibration.
    # Optical frame: x right, y down, z forward.
    # Robot base: x forward, y left, z up.

    surface = [
        -0.15 + z,
        -x,
        0.40 - y
    ]

    reference = [0.52, 0.10, 0.40]

    error_mm = math.dist(surface, reference) * 1000

    # Estimate the cube center using its known geometry.

    center = [
        surface[0] + 0.03,
        surface[1],
        surface[2]
    ]

    # Select a pre-approach pose above the target.

    target = [
        center[0],
        center[1],
        center[2] + 0.15
    ]

    print("\n===== VISION-GUIDED TARGET =====")
    print(f"Surface position: {surface}")
    print(f"Estimated center: {center}")
    print(f"Localization error: {error_mm:.3f} mm")
    print(f"Approach position: {target}")

    if not (
        0.20 < target[0] < 0.70
        and abs(target[1]) < 0.35
        and 0.20 < target[2] < 0.80
    ):
        raise RuntimeError("Target outside test workspace")

    rclpy.init()
    node = Experiment()

    try:
        ik = node.create_client(
            GetPositionIK, "/compute_ik"
        )

        scene = node.create_client(
            GetPlanningScene, "/get_planning_scene"
        )

        for client in [ik, scene]:
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError("Required service unavailable")

        scene_req = GetPlanningScene.Request()
        scene_req.components.components = (
            PlanningSceneComponents.ROBOT_STATE
        )

        current = node.wait(
            scene.call_async(scene_req)
        ).scene.robot_state

        request = GetPositionIK.Request()

        req = request.ik_request

        req.group_name = "panda_arm"
        req.ik_link_name = "panda_link8"
        req.avoid_collisions = True
        req.timeout.sec = 3
        req.robot_state = current

        req.pose_stamped.header.frame_id = "panda_link0"

        pose = req.pose_stamped.pose

        pose.position.x = target[0]
        pose.position.y = target[1]
        pose.position.z = target[2]

        # Provisional downward-facing orientation.

        pose.orientation.x = 1.0
        pose.orientation.y = 0.0
        pose.orientation.z = 0.0
        pose.orientation.w = 0.0

        start = time.perf_counter()

        max_attempts = 10
        selected = False

        for attempt in range(1, max_attempts + 1):

            print(f"\\n===== ATTEMPT {attempt}/{max_attempts} =====")

            start = time.perf_counter()

            response = node.wait(ik.call_async(request))

            ik_ms = (time.perf_counter() - start) * 1000

            print(f"IK error code: {response.error_code.val}")
            print(f"IK response time: {ik_ms:.3f} ms")

            if response.error_code.val != 1:
                continue

            joints = response.solution.joint_state
            mapping = dict(zip(joints.name, joints.position))
            positions = [mapping[name] for name in JOINTS]

            result = node.plan(positions)

            print(f"Planning error code: {result.error_code.val}")
            print(f"Error details: {result.error_code}")

            if result.error_code.val != 1:
                print("Planning failed. Trying again.")
                continue

            samples, invalid, length = node.validate(result)

            print(f"Sampled states: {samples}")
            print(f"Invalid states: {invalid}")

            if samples > 0 and invalid == 0:
                selected = True
                print("Valid trajectory found.")
                break

        if not selected:
            raise RuntimeError(
                "No valid trajectory found after 10 attempts"
            )

        report = {
            "surface_position_base_m": surface,
            "estimated_object_center_m": center,
            "surface_localization_error_mm": error_mm,
            "approach_position_base_m": target,
            "controlled_link": "panda_link8",
            "ik_response_time_ms": ik_ms,
            "ik_error_code": response.error_code.val,
            "joint_target_rad": positions,
            "planning_error_code": result.error_code.val,
            "planning_time_ms": result.planning_time * 1000,
            "sampled_states": samples,
            "invalid_states": invalid,
            "joint_path_length_rad": length,
            "execution_performed": False
        }

        output = ROOT / "results/perception/vision_guided_plan.json"

        output.write_text(json.dumps(report, indent=2))

        print("\n===== VISION-GUIDED PLANNING RESULT =====")
        print(json.dumps(report, indent=2))

        success = (
            result.error_code.val == 1
            and samples > 0
            and invalid == 0
        )

        print(f"\nVision-guided planning success: {success}")

        return 0 if success else 1

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
