#!/usr/bin/env python3

import json
import time
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/perception"
OUTPUT.mkdir(parents=True, exist_ok=True)


def timestamp(msg):
    return (
        msg.header.stamp.sec
        + msg.header.stamp.nanosec * 1e-9
    )


class CameraCapture(Node):

    def __init__(self):
        super().__init__("rgbd_camera_capture")

        self.bridge = CvBridge()
        self.rgb = deque(maxlen=30)
        self.depth = deque(maxlen=30)
        self.info = None

        self.create_subscription(
            Image,
            "/vision_workspace/rgbd_camera/image",
            self.rgb.append,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Image,
            "/vision_workspace/rgbd_camera/depth_image",
            self.depth.append,
            qos_profile_sensor_data
        )

        self.create_subscription(
            CameraInfo,
            "/vision_workspace/rgbd_camera/camera_info",
            self.info_callback,
            qos_profile_sensor_data
        )

    def info_callback(self, msg):
        self.info = msg

    def capture(self):

        if not self.rgb or not self.depth or self.info is None:
            return False

        rgb_msg = self.rgb[-1]

        depth_msg = min(
            self.depth,
            key=lambda msg: abs(
                timestamp(msg) - timestamp(rgb_msg)
            )
        )

        sync_error = abs(
            timestamp(rgb_msg) - timestamp(depth_msg)
        )

        if sync_error > 0.005:
            return False

        start = time.perf_counter()

        rgb = self.bridge.imgmsg_to_cv2(
            rgb_msg, desired_encoding="bgr8"
        )

        depth = self.bridge.imgmsg_to_cv2(
            depth_msg, desired_encoding="passthrough"
        )

        depth = np.asarray(depth, dtype=np.float32)

        if depth_msg.encoding == "16UC1":
            depth /= 1000.0
        elif depth_msg.encoding != "32FC1":
            raise RuntimeError(
                f"Unsupported encoding: {depth_msg.encoding}"
            )

        if rgb.shape[:2] != depth.shape:
            raise RuntimeError("RGB and depth size mismatch")

        if depth.shape != (self.info.height, self.info.width):
            raise RuntimeError("Camera calibration size mismatch")

        valid = np.isfinite(depth) & (depth > 0)

        if not np.any(valid):
            raise RuntimeError("No valid depth pixels")

        lower, upper = np.percentile(
            depth[valid], [2, 98]
        )

        preview = np.zeros(depth.shape, dtype=np.uint8)

        preview[valid] = (
            np.clip(
                (depth[valid] - lower)
                / max(upper - lower, 1e-6),
                0, 1
            ) * 255
        ).astype(np.uint8)

        depth_color = cv2.applyColorMap(
            255 - preview, cv2.COLORMAP_TURBO
        )

        depth_color[~valid] = 0

        processing_ms = (
            time.perf_counter() - start
        ) * 1000

        cv2.imwrite(str(OUTPUT / "rgb.png"), rgb)

        cv2.imwrite(
            str(OUTPUT / "depth_colormap.png"),
            depth_color
        )

        comparison = np.hstack([rgb, depth_color])

        comparison = cv2.copyMakeBorder(
            comparison, 30, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(25, 25, 25)
        )

        width = rgb.shape[1]

        for x, label in [
            (10, "RGB Image"),
            (width + 10, "Depth Image")
        ]:
            cv2.putText(
                comparison, label, (x, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1,
                cv2.LINE_AA
            )

        cv2.imwrite(
            str(OUTPUT / "rgbd_comparison.png"),
            comparison
        )

        np.save(OUTPUT / "depth_meters.npy", depth)

        metadata = {
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "rgb_frame": rgb_msg.header.frame_id,
            "depth_frame": depth_msg.header.frame_id,
            "camera_info_frame": self.info.header.frame_id,
            "depth_encoding": depth_msg.encoding,
            "depth_unit": "m",
            "camera_matrix": list(self.info.k),
            "distortion": list(self.info.d),
            "rgb_timestamp_s": timestamp(rgb_msg),
            "depth_timestamp_s": timestamp(depth_msg),
            "sync_error_ms": sync_error * 1000,
            "valid_depth_percentage": float(
                valid.mean() * 100
            ),
            "minimum_depth_m": float(depth[valid].min()),
            "maximum_depth_m": float(depth[valid].max()),
            "median_depth_m": float(
                np.median(depth[valid])
            ),
            "processing_time_ms": processing_ms
        }

        (OUTPUT / "camera_metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

        print("\n===== RGB-D CAPTURE SUCCESS =====")
        print(json.dumps(metadata, indent=2))
        print(f"\nResults saved to: {OUTPUT}")

        return True


def main():
    rclpy.init()
    node = CameraCapture()

    try:
        deadline = time.monotonic() + 20

        print("Waiting for synchronized camera frames...")

        while rclpy.ok() and time.monotonic() < deadline:

            rclpy.spin_once(node, timeout_sec=0.1)

            if node.capture():
                return 0

        print("Capture failed: synchronized frames unavailable")
        return 1

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
