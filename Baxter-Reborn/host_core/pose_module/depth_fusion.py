from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml


class DepthFusion:
    """Fuse aligned RealSense depth with MediaPipe image landmarks."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.patch_radius = int(self.config["patch_radius"])
        self.minimum_depth_metres = float(self.config["minimum_depth_metres"])
        self.maximum_depth_metres = float(self.config["maximum_depth_metres"])
        self.minimum_valid_pixels = int(self.config["minimum_valid_pixels"])
        self.maximum_local_spread_metres = float(self.config["maximum_local_spread_metres"])

        self._validate_config()

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Perception configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        if "depth_fusion" not in config:
            raise KeyError("Missing required configuration section: depth_fusion")

        depth_config = config["depth_fusion"]

        if not isinstance(depth_config, dict):
            raise ValueError("depth_fusion must be a YAML mapping.")

        required = [
            "enabled",
            "patch_radius",
            "minimum_depth_metres",
            "maximum_depth_metres",
            "minimum_valid_pixels",
            "maximum_local_spread_metres",
        ]

        for key in required:
            if key not in depth_config:
                raise KeyError(f"Missing required configuration setting: depth_fusion.{key}")

        return depth_config

    def _validate_config(self) -> None:
        if self.patch_radius < 0:
            raise ValueError("depth_fusion.patch_radius must be >= 0.")

        if self.minimum_depth_metres <= 0.0:
            raise ValueError("depth_fusion.minimum_depth_metres must be > 0.")

        if self.maximum_depth_metres <= self.minimum_depth_metres:
            raise ValueError("depth_fusion.maximum_depth_metres must be greater than minimum_depth_metres.")

        if self.minimum_valid_pixels < 1:
            raise ValueError("depth_fusion.minimum_valid_pixels must be >= 1.")

        if self.maximum_local_spread_metres <= 0.0:
            raise ValueError("depth_fusion.maximum_local_spread_metres must be > 0.")

    def apply(
        self,
        skeleton: Dict[str, Any],
        depth_image: Optional[np.ndarray],
        intrinsics: Any,
        depth_scale: Optional[float],
    ) -> Dict[str, Any]:
        landmark_count = len(skeleton["image_positions"])

        camera_positions = np.zeros((landmark_count, 3), dtype=np.float32)
        camera_valid = np.zeros(landmark_count, dtype=bool)
        depth_metres = np.zeros(landmark_count, dtype=np.float32)
        depth_quality = np.zeros(landmark_count, dtype=np.float32)

        result = dict(skeleton)

        if not self.enabled:
            return self._attach_result(result, camera_positions, camera_valid, depth_metres, depth_quality)

        if depth_image is None or intrinsics is None or depth_scale is None:
            return self._attach_result(result, camera_positions, camera_valid, depth_metres, depth_quality)

        image_positions = np.asarray(skeleton["image_positions"], dtype=np.float32)

        if image_positions.shape != (landmark_count, 3):
            raise ValueError(f"image_positions must have shape ({landmark_count}, 3), received {image_positions.shape}.")

        height, width = depth_image.shape[:2]

        for index in range(landmark_count):
            x = float(image_positions[index, 0])
            y = float(image_positions[index, 1])

            if not np.isfinite(x) or not np.isfinite(y):
                continue

            if x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0:
                continue

            pixel_x = int(round(x * (width - 1)))
            pixel_y = int(round(y * (height - 1)))

            selected_depth, quality = self._sample_depth(depth_image, pixel_x, pixel_y, float(depth_scale))

            if selected_depth is None:
                continue

            camera_positions[index] = self._deproject(intrinsics, pixel_x, pixel_y, selected_depth)
            camera_valid[index] = True
            depth_metres[index] = selected_depth
            depth_quality[index] = quality

        return self._attach_result(result, camera_positions, camera_valid, depth_metres, depth_quality)

    @staticmethod
    def _attach_result(
        result: Dict[str, Any],
        camera_positions: np.ndarray,
        camera_valid: np.ndarray,
        depth_metres: np.ndarray,
        depth_quality: np.ndarray,
    ) -> Dict[str, Any]:
        result["camera_positions"] = camera_positions
        result["camera_position_valid"] = camera_valid
        result["landmark_depth_metres"] = depth_metres
        result["depth_quality"] = depth_quality
        result["metric_3d_available"] = bool(np.any(camera_valid))

        return result

    def _sample_depth(self, depth_image: np.ndarray, pixel_x: int, pixel_y: int, depth_scale: float) -> Tuple[Optional[float], float]:
        height, width = depth_image.shape[:2]

        x0 = max(0, pixel_x - self.patch_radius)
        x1 = min(width, pixel_x + self.patch_radius + 1)
        y0 = max(0, pixel_y - self.patch_radius)
        y1 = min(height, pixel_y + self.patch_radius + 1)

        patch = depth_image[y0:y1, x0:x1]

        if patch.size == 0:
            return None, 0.0

        depths = patch.reshape(-1).astype(np.float32) * depth_scale
        depths = depths[np.isfinite(depths)]
        depths = depths[(depths >= self.minimum_depth_metres) & (depths <= self.maximum_depth_metres)]

        if len(depths) < self.minimum_valid_pixels:
            return None, 0.0

        median = float(np.median(depths))
        deviation = np.abs(depths - median)
        mad = float(np.median(deviation))

        inlier_threshold = max(3.0 * mad, 0.02)
        inliers = depths[deviation <= inlier_threshold]

        if len(inliers) < self.minimum_valid_pixels:
            return None, 0.0

        spread = float(np.max(inliers) - np.min(inliers))

        if spread > self.maximum_local_spread_metres:
            return None, 0.0

        selected_depth = float(np.median(inliers))
        valid_ratio = float(len(inliers) / patch.size)
        spread_quality = max(0.0, 1.0 - spread / self.maximum_local_spread_metres)
        quality = float(np.clip(valid_ratio * spread_quality, 0.0, 1.0))

        return selected_depth, quality

    @staticmethod
    def _deproject(intrinsics: Any, pixel_x: int, pixel_y: int, depth_metres: float) -> np.ndarray:
        try:
            import pyrealsense2 as rs
        except ImportError as error:
            raise RuntimeError("pyrealsense2 is required for RealSense depth deprojection.") from error

        point = rs.rs2_deproject_pixel_to_point(intrinsics, [float(pixel_x), float(pixel_y)], float(depth_metres))

        return np.asarray(point, dtype=np.float32)