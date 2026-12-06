#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/perception"

COLOR_RANGES = {
    "red": [
        ([0, 100, 70], [10, 255, 255]),
        ([170, 100, 70], [179, 255, 255])
    ],
    "green": [
        ([35, 80, 50], [85, 255, 255])
    ],
    "blue": [
        ([90, 80, 50], [135, 255, 255])
    ]
}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--color",
        choices=COLOR_RANGES.keys(),
        default="red"
    )
    args = parser.parse_args()

    rgb = cv2.imread(str(OUTPUT / "rgb.png"))
    depth = np.load(OUTPUT / "depth_meters.npy")

    metadata = json.loads(
        (OUTPUT / "camera_metadata.json").read_text()
    )

    if rgb is None:
        raise RuntimeError("RGB image unavailable")

    if rgb.shape[:2] != depth.shape:
        raise RuntimeError("RGB and depth dimensions differ")

    start = time.perf_counter()

    K = np.array(
        metadata["camera_matrix"]
    ).reshape(3, 3)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)

    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)

    for lower, upper in COLOR_RANGES[args.color]:

        partial = cv2.inRange(
            hsv,
            np.array(lower),
            np.array(upper)
        )

        mask = cv2.bitwise_or(mask, partial)

    kernel = np.ones((3, 3), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    preview = rgb.copy()
    detections = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 40:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        object_mask = np.zeros(
            mask.shape, dtype=np.uint8
        )

        cv2.drawContours(
            object_mask, [contour], -1, 255, -1
        )

        object_mask = cv2.erode(
            object_mask, kernel, iterations=1
        )

        valid = (
            (object_mask > 0)
            & np.isfinite(depth)
            & (depth > 0)
        )

        if valid.sum() < 10:
            continue

        v, u = np.where(valid)

        z = depth[valid]

        X = (u - cx) * z / fx
        Y = (v - cy) * z / fy

        position = [
            float(np.median(X)),
            float(np.median(Y)),
            float(np.median(z))
        ]

        pixel_u = int(np.median(u))
        pixel_v = int(np.median(v))

        detection = {
            "color": args.color,
            "bounding_box": [x, y, w, h],
            "pixel_center": [pixel_u, pixel_v],
            "area_px": float(area),
            "valid_depth_pixels": int(valid.sum()),
            "position_camera_optical_m": position,
            "depth_std_m": float(np.std(z))
        }

        detections.append(detection)

        cv2.rectangle(
            preview,
            (x, y),
            (x+w, y+h),
            (0, 255, 0), 2
        )

        cv2.drawMarker(
            preview,
            (pixel_u, pixel_v),
            (255, 255, 255),
            cv2.MARKER_CROSS, 12, 1
        )

        cv2.putText(
            preview,
            f"{args.color}: {position[2]:.2f}m",
            (x, max(12, y-5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (0, 255, 0), 1
        )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    result = {
        "target_color": args.color,
        "detection_count": len(detections),
        "processing_time_ms": elapsed_ms,
        "source_rgb_frame": metadata["rgb_frame"],
        "source_rgb_timestamp_s": metadata["rgb_timestamp_s"],
        "source_depth_timestamp_s": metadata["depth_timestamp_s"],
        "coordinate_convention": "optical: x right, y down, z forward",
        "detections": detections
    }

    cv2.imwrite(
        str(OUTPUT / f"detection_{args.color}.png"),
        preview
    )

    cv2.imwrite(
        str(OUTPUT / f"mask_{args.color}.png"),
        mask
    )

    (OUTPUT / f"localization_{args.color}.json").write_text(
        json.dumps(result, indent=2)
    )

    print("\n===== TARGET LOCALIZATION =====")
    print(json.dumps(result, indent=2))

    if not detections:
        print("No suitable target detected.")
        return 1

    print("\nTarget localization: SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
