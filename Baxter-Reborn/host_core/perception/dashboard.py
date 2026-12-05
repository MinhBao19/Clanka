from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import cv2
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
]


class Dashboard:
    """Single OpenCV dashboard for human RGB, Gazebo, and 3D human pose."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.window_name = str(self.config["window_name"])
        self.width = int(self.config["width"])
        self.height = int(self.config["height"])

        human = self.config["human"]
        self.show_pose_landmarks = bool(human["show_pose_landmarks"])
        self.show_hand_landmarks = bool(human["show_hand_landmarks"])
        self.minimum_confidence = float(human["minimum_confidence"])

        status = self.config["status"]
        self.show_fps = bool(status["show_fps"])
        self.show_camera_source = bool(status["show_camera_source"])
        self.show_pose_source = bool(status["show_pose_source"])
        self.show_controller_status = bool(status["show_controller_status"])

        self.stop_requested = False

        self.stop_button_width = 110
        self.stop_button_height = 30
        self.stop_button_margin = 6

        self.window_created = False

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

        required = ["enabled", "window_name", "width", "height", "human", "gazebo", "pose_3d", "status"]

        for key in required:
            if key not in dashboard:
                raise KeyError(f"Missing required configuration setting: visualization.dashboard.{key}")

        return dashboard

    def compose(
        self,
        human_frame: np.ndarray,
        gazebo_frame: Optional[np.ndarray],
        pose_3d_frame: np.ndarray,
        skeleton: Optional[Dict[str, Any]],
        fps: float,
        camera_source: str,
        controller_status: str,
    ) -> np.ndarray:
        if not self.enabled:
            return human_frame

        top_height = self.height // 2
        bottom_height = self.height - top_height
        half_width = self.width // 2

        human_panel = human_frame.copy()

        if skeleton is not None:
            if self.show_pose_landmarks:
                self._draw_pose(human_panel, skeleton)

            if self.show_hand_landmarks:
                self._draw_hands(human_panel, skeleton)

        human_panel = self._fit_panel(human_panel, half_width, top_height)

        if gazebo_frame is None:
            gazebo_panel = self._blank_panel(half_width, top_height, "Gazebo stream unavailable")
        else:
            gazebo_panel = self._fit_panel(gazebo_frame, half_width, top_height)

        pose_panel = self._fit_panel(pose_3d_frame, self.width, bottom_height)

        top = cv2.hconcat([human_panel, gazebo_panel])
        dashboard = cv2.vconcat([top, pose_panel])

        self._draw_status(dashboard, skeleton, fps, camera_source, controller_status)
        self._draw_stop_button(dashboard)

        return dashboard

    def show(self, dashboard: np.ndarray) -> int:
        if not self.enabled:
            return -1

        if not self.window_created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.width, self.height)
            cv2.setMouseCallback(self.window_name, self._mouse_callback)
            self.window_created = True

        cv2.imshow(self.window_name, dashboard)

        return cv2.waitKey(1) & 0xFF

    def should_exit(self, key: int) -> bool:
        if self.stop_requested:
            return True

        return key in (ord("q"), 27)

    def _mouse_callback(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        x1, y1, x2, y2 = self._stop_button_bounds()

        if x1 <= x <= x2 and y1 <= y <= y2:
            self.stop_requested = True

    def _stop_button_bounds(self) -> tuple[int, int, int, int]:
        x2 = self.width - self.stop_button_margin
        x1 = x2 - self.stop_button_width

        y1 = self.stop_button_margin
        y2 = y1 + self.stop_button_height

        return x1, y1, x2, y2

    def _draw_stop_button(self, frame: np.ndarray) -> None:
        x1, y1, x2, y2 = self._stop_button_bounds()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 220), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

        text = "STOP"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.60
        thickness = 2

        text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)

        text_x = x1 + (self.stop_button_width - text_size[0]) // 2
        text_y = y1 + (self.stop_button_height + text_size[1]) // 2

        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def _draw_pose(self, frame: np.ndarray, skeleton: Dict[str, Any]) -> None:
        positions = np.asarray(skeleton["image_positions"], dtype=np.float32)
        confidence = np.asarray(skeleton["confidence"], dtype=np.float32)
        valid = np.asarray(skeleton["valid"], dtype=bool)

        height, width = frame.shape[:2]
        points = self._to_pixels(positions, width, height)

        for start, end in POSE_CONNECTIONS:
            if valid[start] and valid[end] and confidence[start] >= self.minimum_confidence and confidence[end] >= self.minimum_confidence:
                cv2.line(frame, points[start], points[end], (0, 255, 0), 2, cv2.LINE_AA)

        for index, point in enumerate(points):
            if valid[index] and confidence[index] >= self.minimum_confidence:
                cv2.circle(frame, point, 3, (0, 0, 255), -1, cv2.LINE_AA)

    def _draw_hands(self, frame: np.ndarray, skeleton: Dict[str, Any]) -> None:
        hands = skeleton.get("hands")

        if not isinstance(hands, dict):
            return

        height, width = frame.shape[:2]

        for side in ("left", "right"):
            hand = hands.get(side)

            if not isinstance(hand, dict) or not hand.get("valid", False):
                continue

            positions = hand.get("image_positions")

            if positions is None:
                continue

            positions = np.asarray(positions, dtype=np.float32)

            if positions.shape != (21, 3):
                continue

            points = self._to_pixels(positions, width, height)

            for start, end in HAND_CONNECTIONS:
                cv2.line(frame, points[start], points[end], (255, 255, 0), 2, cv2.LINE_AA)

            for point in points:
                cv2.circle(frame, point, 3, (255, 0, 255), -1, cv2.LINE_AA)

            cv2.putText(
                frame,
                side.upper(),
                (points[0][0] + 8, points[0][1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    def _draw_status(
        self,
        frame: np.ndarray,
        skeleton: Optional[Dict[str, Any]],
        fps: float,
        camera_source: str,
        controller_status: str,
    ) -> None:
        items = []

        if self.show_fps:
            items.append(f"FPS {fps:.1f}")

        if self.show_camera_source:
            items.append(f"Camera {camera_source}")

        if self.show_pose_source and skeleton is not None:
            items.append(f"Pose {skeleton.get('source_coordinate_frame', 'unknown')}")

        if self.show_controller_status:
            items.append(f"Controller {controller_status}")

        text = " | ".join(items)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (0, 0, 0), -1)
        cv2.putText(frame, text, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _to_pixels(positions: np.ndarray, width: int, height: int) -> list[tuple[int, int]]:
        x = np.clip(positions[:, 0], 0.0, 1.0) * (width - 1)
        y = np.clip(positions[:, 1], 0.0, 1.0) * (height - 1)

        return list(zip(x.astype(np.int32), y.astype(np.int32)))

    @staticmethod
    def _fit_panel(frame: np.ndarray, width: int, height: int) -> np.ndarray:
        source_height, source_width = frame.shape[:2]

        scale = min(width / source_width, height / source_height)

        resized_width = max(1, int(source_width * scale))
        resized_height = max(1, int(source_height * scale))

        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        x = (width - resized_width) // 2
        y = (height - resized_height) // 2

        canvas[y:y + resized_height, x:x + resized_width] = resized

        return canvas

    @staticmethod
    def _blank_panel(width: int, height: int, text: str) -> np.ndarray:
        panel = np.zeros((height, width, 3), dtype=np.uint8)

        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

        x = max(20, (width - text_size[0]) // 2)
        y = height // 2

        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        return panel

    def close(self) -> None:
        if self.window_created:
            cv2.destroyWindow(self.window_name)
            self.window_created = False

        self.stop_requested = False