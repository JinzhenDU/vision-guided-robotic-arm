#!/usr/bin/env python3

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import rclpy

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/benchmarks"
TRIALS = OUTPUT / "vision_trials"
PERCEPTION = ROOT / "results/perception"

sys.path.insert(0, str(ROOT / "scripts"))

from joint_control import PandaController

N_TRIALS = 10

START_JOINTS = [
    -0.3, -0.6, -0.2, -2.1,
    0.1, 1.7, 0.5
]

STAGES = [
    ("capture", ["camera_capture.py"]),
    ("localization", ["target_localization.py",
                      "--color", "red"]),
    ("planning", ["vision_guided_control.py"]),
    ("execution", ["vision_guided_execution.py"])
]

FIELDS = [
    "trial",
    "success",
    "failed_stage",
    "localization_error_mm",
    "position_error_mm",
    "capture_processing_ms",
    "detection_processing_ms",
    "ik_response_ms",
    "planning_time_ms",
    "execution_time_s",
    "end_to_end_time_s",
    "sampled_states",
    "invalid_states",
    "joint_path_length_rad",
    "maximum_joint_error_rad"
]


def reset_robot():

    rclpy.init()
    node = PandaController()

    try:
        return node.move_to_joints(
            START_JOINTS, execute=True
        )

    finally:
        node.destroy_node()
        rclpy.shutdown()


def read_json(name):
    return json.loads(
        (PERCEPTION / name).read_text()
    )


def main():

    TRIALS.mkdir(parents=True, exist_ok=True)

    original = OUTPUT / "joint_control.csv"
    backup = OUTPUT / "joint_control_initial.csv"

    if original.exists() and not backup.exists():
        shutil.copy2(original, backup)

    with (OUTPUT / "vision_benchmark.csv").open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()

        for trial in range(1, N_TRIALS + 1):

            print(f"\n===== TRIAL {trial}/{N_TRIALS} =====",
                  flush=True)

            folder = TRIALS / f"trial_{trial:02d}"
            folder.mkdir(exist_ok=True)

            row = {
                "trial": trial,
                "success": False,
                "failed_stage": ""
            }

            try:
                if not reset_robot():
                    raise RuntimeError("Reset failed")

            except Exception as e:
                row["failed_stage"] = "reset"
                writer.writerow(row)
                file.flush()
                print(e)
                print("Benchmark stopped: reset failed.")
                break

            time.sleep(0.5)

            start = time.perf_counter()
            abort = False

            for stage, arguments in STAGES:

                command = [
                    "/usr/bin/python3",
                    str(ROOT / "scripts" / arguments[0]),
                    *arguments[1:]
                ]

                try:
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=180
                    )

                    (folder / f"{stage}.log").write_text(
                        result.stdout + "\n" + result.stderr
                    )

                    if result.returncode != 0:
                        row["failed_stage"] = stage
                        print(f"{stage}: FAILED")

                        if stage == "execution":
                            abort = True

                        break

                    print(f"{stage}: OK", flush=True)

                except subprocess.TimeoutExpired:
                    row["failed_stage"] = stage + "_timeout"
                    abort = True
                    break

            row["end_to_end_time_s"] = (
                time.perf_counter() - start
            )

            if not row["failed_stage"]:

                camera = read_json("camera_metadata.json")
                detection = read_json("localization_red.json")
                plan = read_json("vision_guided_plan.json")
                execution = read_json(
                    "vision_guided_execution.json"
                )

                row.update({
                    "success": execution["execution_success"],
                    "localization_error_mm":
                        execution["surface_localization_error_mm"],
                    "position_error_mm":
                        execution["position_error_mm"],
                    "capture_processing_ms":
                        camera["processing_time_ms"],
                    "detection_processing_ms":
                        detection["processing_time_ms"],
                    "ik_response_ms":
                        plan["ik_response_time_ms"],
                    "planning_time_ms":
                        execution["planning_time_ms"],
                    "execution_time_s":
                        execution["execution_response_time_s"],
                    "sampled_states":
                        execution["sampled_states"],
                    "invalid_states":
                        execution["invalid_states"],
                    "joint_path_length_rad":
                        execution["joint_path_length_rad"],
                    "maximum_joint_error_rad":
                        execution["maximum_joint_error_rad"]
                })

                for name in [
                    "camera_metadata.json",
                    "localization_red.json",
                    "vision_guided_plan.json",
                    "vision_guided_execution.json",
                    "detection_red.png"
                ]:
                    shutil.copy2(
                        PERCEPTION / name, folder / name
                    )

                print(
                    f"Position error: "
                    f"{row['position_error_mm']:.3f} mm"
                )

            writer.writerow(row)
            file.flush()

            if abort:
                print("Benchmark stopped for inspection.")
                break

    print("\n===== BENCHMARK FINISHED =====")
    print(OUTPUT / "vision_benchmark.csv")


if __name__ == "__main__":
    main()
