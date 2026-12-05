from __future__ import annotations

import sys
import os
from perception.demonstration_capture import DemonstrationCapture
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict

import yaml

from communication.pose_publisher import PosePublisher
from communication.udp_sender import UdpSender
from communication.gazebo_stream_receiver import GazeboStreamReceiver

from perception.camera import create_camera
from perception.landmark_inference import LandmarkInference
from perception.dashboard import Dashboard
from perception.pose_3d_renderer import Pose3DRenderer

from pose_module.coordinate_transform import CoordinateTransformer
from pose_module.depth_fusion import DepthFusion
from pose_module.hand_processor import HandProcessor
from pose_module.pose_augmentation import PoseAugmenter
from pose_module.pose_packet import PacketBuilder
from pose_module.pose_recorder import PoseRecorder
from pose_module.skeleton_builder import SkeletonBuilder
from pose_module.skeleton_filter import SkeletonFilter


class FpsCounter:
    def __init__(self, window_size: int) -> None:
        if window_size < 2:
            raise ValueError("runtime.fps_window_size must be >= 2.")

        self.timestamps = deque(maxlen=window_size)

    def update(self) -> float:
        now = time.perf_counter()
        self.timestamps.append(now)

        if len(self.timestamps) < 2:
            return 0.0

        elapsed = self.timestamps[-1] - self.timestamps[0]

        if elapsed <= 0.0:
            return 0.0

        return (len(self.timestamps) - 1) / elapsed


def load_perception_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Perception configuration file does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Perception configuration must contain a YAML mapping.")

    required = [
        "configs",
        "inference",
        "depth_fusion",
        "skeleton_filter",
        "coordinate_transform",
        "hand_processing",
        "controller_pose",
        "publishing",
        "recording",
        "visualization",
        "runtime",
        "debug",
    ]

    for key in required:
        if key not in config:
            raise KeyError(f"Missing required perception configuration section: {key}")

    return config


def build_status(skeleton: Dict[str, Any] | None, controller_enabled: bool, published: bool, source: str) -> str:
    if skeleton is None:
        return f"{source} | No pose"

    if not controller_enabled:
        return f"{source} | Pose | Controller disabled"

    if published:
        return f"{source} | Pose | Controller sent"

    return f"{source} | Pose | Controller rate limited"


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m perception.run_perception config/perception.yaml")

    perception_config_path = Path(sys.argv[1])
    config = load_perception_config(perception_config_path)

    paths = config["configs"]

    camera_config_path = Path(paths["camera"])
    mediapipe_config_path = Path(paths["mediapipe"])
    network_config_path = Path(paths["network"])
    controller_network_config_path = Path(paths["controller_network"])

    demo = DemonstrationCapture(os.environ["CLANKA_DEMO_DIR"]) if os.getenv("CLANKA_DEMO_DIR") else None
    controller_enabled = demo is None and bool(config["publishing"]["controller"]["enabled"])
    generic_udp_enabled = demo is None and bool(config["publishing"]["generic"]["enabled"])
    debug_enabled = bool(config["debug"]["enabled"])
    debug_interval = float(config["debug"]["interval_seconds"])

    camera = create_camera(camera_config_path)

    inference = LandmarkInference(
        perception_config_path=perception_config_path,
        mediapipe_config_path=mediapipe_config_path,
    )

    skeleton_builder = SkeletonBuilder()
    depth_fusion = DepthFusion(perception_config_path)
    skeleton_filter = SkeletonFilter(perception_config_path)
    coordinate_transformer = CoordinateTransformer(perception_config_path)
    hand_processor = HandProcessor(perception_config_path)
    pose_augmenter = PoseAugmenter(perception_config_path)

    packet_builder = PacketBuilder()
    recorder = PoseRecorder(perception_config_path)

    dashboard = Dashboard(perception_config_path)
    pose_3d_renderer = Pose3DRenderer(perception_config_path)
    gazebo_receiver = GazeboStreamReceiver(perception_config_path)

    gazebo_receiver.start()

    pose_publisher = PosePublisher(controller_network_config_path) if controller_enabled else None
    udp_sender = UdpSender(network_config_path) if generic_udp_enabled else None

    fps_counter = FpsCounter(int(config["runtime"]["fps_window_size"]))

    start_time = time.monotonic()
    last_debug_time = 0.0

    camera.start()

    try:
        while True:
            frame = camera.read()

            # Internal timestamps remain relative for MediaPipe and temporal filters.
            timestamp = time.monotonic() - start_time
            # Controller UDP packets need an epoch capture timestamp so the
            # receiver can reject frames delayed by expensive OCRA solves.
            capture_wall_timestamp = time.time()
            color = frame["color"]

            inference_result = inference.process(color, timestamp)

            skeleton = skeleton_builder.build(
                pose_result=inference_result["pose_result"],
                timestamp=timestamp,
            )

            published = False

            if skeleton is not None:
                skeleton = depth_fusion.apply(
                    skeleton=skeleton,
                    depth_image=frame["depth"],
                    intrinsics=frame["intrinsics"],
                    depth_scale=frame["depth_scale"],
                )

                skeleton = skeleton_filter.process(skeleton)

            if skeleton is not None:
                skeleton = coordinate_transformer.transform(skeleton)

                skeleton["hands"] = hand_processor.process(
                    hand_result=inference_result["hand_result"],
                    skeleton=skeleton,
                )

                if pose_publisher is not None:
                    controller_skeleton = pose_augmenter.apply(skeleton)
                    published = pose_publisher.publish(
                        controller_skeleton, capture_wall_timestamp
                    )

                recorder.record(skeleton)

                if udp_sender is not None:
                    packet = packet_builder.build(skeleton)
                    udp_sender.send(packet_builder.to_json(packet))

            if demo is not None:
                demo.capture(color, skeleton, capture_wall_timestamp)

            fps = fps_counter.update()
            status = build_status(skeleton, controller_enabled, published, frame["source"])

            if debug_enabled and skeleton is not None:
                now = time.monotonic()

                if now - last_debug_time >= debug_interval:
                    last_debug_time = now
                    print(
                        f"[Perception] FPS={fps:.1f} "
                        f"source={skeleton['source_coordinate_frame']} "
                        f"frame={skeleton['body_frame_mode']} "
                        f"realsense={skeleton['realsense_active']}"
                    )

            pose_3d_frame = pose_3d_renderer.render(skeleton)
            gazebo_frame = gazebo_receiver.get_frame()

            controller_status = "disabled"

            if pose_publisher is not None:
                controller_status = "sent" if published else "rate limited"

            dashboard_frame = dashboard.compose(
                human_frame=color,
                gazebo_frame=gazebo_frame,
                pose_3d_frame=pose_3d_frame,
                skeleton=skeleton,
                fps=fps,
                camera_source=frame["source"],
                controller_status=controller_status,
            )

            key = dashboard.show(dashboard_frame)

            if dashboard.should_exit(key):
                break

    except KeyboardInterrupt:
        print("\nStopping perception pipeline.")

    finally:
        recorder.close()

        if udp_sender is not None:
            udp_sender.close()

        if pose_publisher is not None:
            pose_publisher.close()

        inference.close()
        camera.stop()
        gazebo_receiver.close()
        dashboard.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())