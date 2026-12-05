from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml


POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


class Pose3DRenderer:
    """Render the canonical 3D human pose into a BGR image."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.update_rate_hz = float(self.config["update_rate_hz"])
        self.position_key = str(self.config["position_key"])
        self.minimum_confidence = float(self.config["minimum_confidence"])
        self.show_pose_landmarks = bool(self.config["show_pose_landmarks"])
        self.show_hand_landmarks = bool(self.config["show_hand_landmarks"])
        self.show_landmark_ids = bool(self.config["show_landmark_ids"])

        self.width = int(self.config["width"])
        self.height = int(self.config["height"])

        self.elevation = float(self.config["view"]["elevation_degrees"])
        self.azimuth = float(self.config["view"]["azimuth_degrees"])

        self.minimum_interval = 1.0 / self.update_rate_hz
        self.last_render_time = 0.0
        self.last_frame: Optional[np.ndarray] = None

        self._validate_config()

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        visualization = config.get("visualization")

        if not isinstance(visualization, dict):
            raise KeyError("Missing required configuration section: visualization")

        dashboard = visualization.get("dashboard")

        if not isinstance(dashboard, dict):
            raise KeyError("Missing required configuration section: visualization.dashboard")

        section = dashboard.get("pose_3d")

        if not isinstance(section, dict):
            raise KeyError("Missing required configuration section: visualization.dashboard.pose_3d")

        required = [
            "enabled",
            "update_rate_hz",
            "position_key",
            "minimum_confidence",
            "show_pose_landmarks",
            "show_hand_landmarks",
            "show_landmark_ids",
            "width",
            "height",
            "view",
        ]

        for key in required:
            if key not in section:
                raise KeyError(f"Missing required configuration setting: visualization.dashboard.pose_3d.{key}")

        return section

    def _validate_config(self) -> None:
        if self.update_rate_hz <= 0.0:
            raise ValueError("visualization.dashboard.pose_3d.update_rate_hz must be > 0.")

        if self.width <= 0 or self.height <= 0:
            raise ValueError("visualization.dashboard.pose_3d width and height must be > 0.")

        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("visualization.dashboard.pose_3d.minimum_confidence must be between 0 and 1.")

    def render(self, skeleton: Optional[Dict[str, Any]]) -> np.ndarray:
        if not self.enabled:
            return self._blank_frame("3D pose disabled")

        now = time.monotonic()

        if self.last_frame is not None and now - self.last_render_time < self.minimum_interval:
            return self.last_frame

        self.last_render_time = now

        if skeleton is None:
            self.last_frame = self._blank_frame("No pose detected")
            return self.last_frame

        if self.position_key not in skeleton:
            self.last_frame = self._blank_frame(f"Missing {self.position_key}")
            return self.last_frame

        positions = np.asarray(skeleton[self.position_key], dtype=np.float32)
        confidence = np.asarray(skeleton["confidence"], dtype=np.float32)
        valid = np.asarray(skeleton["valid"], dtype=bool)

        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"{self.position_key} must have shape (N, 3).")

        usable = valid & np.all(np.isfinite(positions), axis=1) & (confidence >= self.minimum_confidence)

        if not np.any(usable):
            self.last_frame = self._blank_frame("No valid 3D landmarks")
            return self.last_frame

        display_positions = self._convert_for_display(positions)

        dpi = 100

        figure = plt.figure(figsize=(self.width / dpi, self.height / dpi), dpi=dpi)
        axis = figure.add_subplot(111, projection="3d")

        if self.show_pose_landmarks:
            self._draw_pose(axis, display_positions, usable)

        if self.show_hand_landmarks:
            self._draw_hands(axis, skeleton)

        self._configure_axes(axis, display_positions[usable], skeleton)

        figure.canvas.draw()

        rgba = np.asarray(figure.canvas.buffer_rgba())
        rgb = rgba[:, :, :3]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        plt.close(figure)

        self.last_frame = bgr

        return bgr

    def _draw_pose(self, axis, positions: np.ndarray, usable: np.ndarray) -> None:
        for start, end in POSE_CONNECTIONS:
            if start >= len(positions) or end >= len(positions):
                continue

            if not usable[start] or not usable[end]:
                continue

            axis.plot(
                [positions[start, 0], positions[end, 0]],
                [positions[start, 1], positions[end, 1]],
                [positions[start, 2], positions[end, 2]],
                linewidth=1.8,
            )

        points = positions[usable]

        axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=18, depthshade=True)

        if self.show_landmark_ids:
            for index in np.flatnonzero(usable):
                axis.text(
                    positions[index, 0],
                    positions[index, 1],
                    positions[index, 2],
                    str(index),
                    fontsize=7,
                )

    def _draw_hands(self, axis, skeleton: Dict[str, Any]) -> None:
        hands = skeleton.get("hands")

        if not isinstance(hands, dict):
            return

        for side in ("left", "right"):
            hand = hands.get(side)

            if not isinstance(hand, dict) or not hand.get("valid", False):
                continue

            positions = hand.get("body_positions")

            if positions is None:
                continue

            positions = np.asarray(positions, dtype=np.float32)

            if positions.shape != (21, 3):
                continue

            display = self._convert_for_display(positions)

            for start, end in HAND_CONNECTIONS:
                axis.plot(
                    [display[start, 0], display[end, 0]],
                    [display[start, 1], display[end, 1]],
                    [display[start, 2], display[end, 2]],
                    linewidth=1.0,
                )

            axis.scatter(display[:, 0], display[:, 1], display[:, 2], s=8, depthshade=True)

    def _configure_axes(self, axis, valid_positions: np.ndarray, skeleton: Dict[str, Any]) -> None:
        minimum = np.min(valid_positions, axis=0)
        maximum = np.max(valid_positions, axis=0)

        centre = (minimum + maximum) * 0.5
        span = float(np.max(maximum - minimum))
        half = max(span * 0.60, 0.25)

        axis.set_xlim(centre[0] - half, centre[0] + half)
        axis.set_ylim(centre[1] - half, centre[1] + half)
        axis.set_zlim(centre[2] - half, centre[2] + half)

        axis.set_xlabel("Right (+)")
        axis.set_ylabel("Forward (+)")
        axis.set_zlabel("Up (+)")

        source = skeleton.get("source_coordinate_frame", "unknown")
        mode = skeleton.get("body_frame_mode", "unknown")

        axis.set_title(f"3D Human Pose | {source} | {mode}")
        axis.set_box_aspect((1.0, 1.0, 1.0))
        axis.view_init(elev=self.elevation, azim=self.azimuth)
        axis.grid(True)

    @staticmethod
    def _convert_for_display(positions: np.ndarray) -> np.ndarray:
        output = np.empty_like(positions, dtype=np.float32)

        output[:, 0] = -positions[:, 1]
        output[:, 1] = positions[:, 0]
        output[:, 2] = positions[:, 2]

        return output

    def _blank_frame(self, text: str) -> np.ndarray:
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        cv2.putText(
            frame,
            text,
            (30, self.height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return frame