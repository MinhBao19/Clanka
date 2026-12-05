"""Regression tests for RealSense optical -> canonical human coordinates."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from communication.pose_publisher import PosePublisher
from pose_module.coordinate_transform import CoordinateTransformer


CONFIG = Path(__file__).resolve().parents[1] / "config" / "perception.yaml"


class RealSenseCoordinateFrameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.transformer = CoordinateTransformer(CONFIG)

    def test_optical_to_canonical_axes(self) -> None:
        # Camera optical +Z is away from the camera, whereas canonical +X
        # points toward the camera for a front-facing demonstrator.
        axes = np.eye(3, dtype=np.float32)
        result = self.transformer._map_realsense(axes)
        np.testing.assert_allclose(result[0], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(result[1], [0.0, 0.0, -1.0])
        np.testing.assert_allclose(result[2], [-1.0, 0.0, 0.0])

    def test_realsense_rotation_is_proper_and_matches_mapping(self) -> None:
        rotation = self.transformer._realsense_rotation()
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=6)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        sample = np.array([[0.2, -0.1, 1.5], [-0.2, 0.1, 2.0]], dtype=np.float32)
        np.testing.assert_allclose(sample @ rotation, self.transformer._map_realsense(sample))

    def test_upper_body_left_shoulder_is_positive_y(self) -> None:
        positions = np.zeros((33, 3), dtype=np.float32)
        positions[11] = [0.20, 0.40, 1.20]  # anatomical left, image right
        positions[12] = [-0.20, 0.40, 1.20]
        result, origin, rotation = self.transformer._upper_body_transform(positions, "realsense_camera")
        self.assertGreater(float(result[11, 1]), float(result[12, 1]))
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=6)

    def test_full_body_noisy_nose_cannot_flip_anatomical_left(self) -> None:
        positions = np.zeros((33, 3), dtype=np.float32)
        positions[11] = [0.20, 0.40, 1.20]
        positions[12] = [-0.20, 0.40, 1.20]
        positions[23] = [0.18, 0.85, 1.20]
        positions[24] = [-0.18, 0.85, 1.20]
        # An incorrect nose depth measurement appears BEHIND the shoulders.
        positions[0] = [0.0, 0.35, 1.60]
        valid = np.zeros(33, dtype=bool)
        valid[[0, 11, 12, 23, 24]] = True
        result, origin, rotation = self.transformer._full_body_transform(positions, valid)
        self.assertGreater(float(result[11, 1]), float(result[12, 1]))
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=6)
        self.assertLess(self.transformer._last_nose_forward_alignment, 0.0)

    def test_source_switch_does_not_reverse_anatomical_left(self) -> None:
        positions = np.zeros((33, 3), dtype=np.float32)
        positions[11] = [0.20, 0.40, 1.20]
        positions[12] = [-0.20, 0.40, 1.20]
        positions[13] = [0.40, 0.65, 1.10]
        positions[14] = [-0.40, 0.65, 1.10]
        positions[15] = [0.50, 0.85, 1.05]
        positions[16] = [-0.50, 0.85, 1.05]
        valid = np.zeros(33, dtype=bool)
        valid[[11, 12, 13, 14, 15, 16]] = True
        confidence = np.where(valid, 0.99, 0.0).astype(np.float32)
        # Force a switch from MediaPipe to RealSense and back again.
        for frame in range(30):
            camera_valid = valid if 4 <= frame < 16 else np.zeros(33, dtype=bool)
            skeleton = {
                "timestamp": float(frame) / 30.0,
                "world_positions": positions,
                "camera_positions": positions,
                "camera_position_valid": camera_valid,
                "confidence": confidence,
                "valid": valid,
            }
            output = self.transformer.transform(skeleton)
            self.assertGreater(
                float(output["body_positions"][11, 1]),
                float(output["body_positions"][12, 1]),
                f"Frame {frame} source {output['source_coordinate_frame']}",
            )

    def test_pose_packet_records_source_diagnostics(self) -> None:
        publisher = PosePublisher.__new__(PosePublisher)
        publisher.sequence_id = 0
        skeleton = {
            "body_positions": np.zeros((33, 3), dtype=np.float32),
            "body_velocities": np.zeros((33, 3), dtype=np.float32),
            "confidence": np.ones(33, dtype=np.float32),
            "valid": np.ones(33, dtype=bool),
            "coordinate_system": {"units": "metres", "x_axis": "forward", "y_axis": "anatomical_left", "z_axis": "up"},
            "source_coordinate_frame": "realsense_camera",
            "body_frame_mode": "upper_body",
            "realsense_active": True,
            "source_transition_active": False,
            "nose_forward_alignment": -0.8,
        }
        packet = publisher._build_packet(skeleton, 123.0)
        self.assertEqual(packet["perception_metadata"]["coordinate_source"], "realsense_camera")
        self.assertEqual(packet["perception_metadata"]["nose_forward_alignment"], -0.8)
        json.dumps(packet, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
