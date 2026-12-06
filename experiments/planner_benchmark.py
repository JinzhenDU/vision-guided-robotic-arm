#!/usr/bin/env python3

import csv
import random
import time
from pathlib import Path

import rclpy

from obstacle_validation import Experiment

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "results/benchmarks/planner_benchmark.csv"
)

PLANNERS = {
    "RRTConnect": "RRTConnectkConfigDefault",
    "RRTstar": "RRTstarkConfigDefault",
    "PRM": "PRMkConfigDefault"
}

START = [
    -0.3, -0.6, -0.2, -2.1,
    0.1, 1.7, 0.5
]

TARGETS = {
    "scenario_A": [
        0.0, -0.785, 0.0, -2.356,
        0.0, 1.571, 0.785
    ],

    "scenario_B": [
        0.3, -0.5, 0.2, -2.0,
        0.0, 1.8, 0.8
    ],

    "scenario_C": [
        1.0, -0.5, 0.2, -2.0,
        0.0, 1.8, 0.8
    ]
}

REPETITIONS = 10
TIME_LIMIT = 2.0

FIELDS = [
    "planner",
    "scenario",
    "trial",
    "success",
    "error_code",
    "planning_time_ms",
    "response_time_ms",
    "sampled_states",
    "invalid_states",
    "joint_path_length_rad",
    "error_message"
]


def main():

    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    tasks = [
        (planner, scenario, trial)
        for planner in PLANNERS
        for scenario in TARGETS
        for trial in range(1, REPETITIONS + 1)
    ]

    random.Random(42).shuffle(tasks)

    rclpy.init()
    node = Experiment()

    try:

        with OUTPUT.open("w", newline="") as file:

            writer = csv.DictWriter(
                file, fieldnames=FIELDS
            )

            writer.writeheader()

            for index, task in enumerate(tasks, 1):

                planner, scenario, trial = task

                row = {
                    "planner": planner,
                    "scenario": scenario,
                    "trial": trial,
                    "success": False
                }

                print(
                    f"\n[{index}/{len(tasks)}] "
                    f"{planner} | {scenario} | "
                    f"trial {trial}",
                    flush=True
                )

                start = time.perf_counter()

                try:

                    result = node.plan(
                        TARGETS[scenario],
                        planner_id=PLANNERS[planner],
                        start_joints=START,
                        allowed_time=TIME_LIMIT,
                        attempts=1
                    )

                    row["response_time_ms"] = (
                        time.perf_counter() - start
                    ) * 1000

                    row["error_code"] = (
                        result.error_code.val
                    )

                    row["planning_time_ms"] = (
                        result.planning_time * 1000
                    )

                    if result.error_code.val == 1:

                        samples, invalid, length = (
                            node.validate(result)
                        )

                        row.update({
                            "success":
                                samples > 0 and invalid == 0,
                            "sampled_states": samples,
                            "invalid_states": invalid,
                            "joint_path_length_rad": length
                        })

                    else:
                        row["error_message"] = str(
                            result.error_code
                        )

                except Exception as error:
                    row["error_message"] = str(error)

                writer.writerow(row)
                file.flush()

                print(
                    f"Success: {row['success']} | "
                    f"Planning time: "
                    f"{row.get('planning_time_ms', 'N/A')}",
                    flush=True
                )

    finally:
        node.destroy_node()
        rclpy.shutdown()

    print(f"\nBenchmark saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
