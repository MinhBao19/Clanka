from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from shared.constants import LANDMARK_NAMES, NUM_LANDMARKS


class SkeletonBuilder:
    """Convert a MediaPipe pose result into the common skeleton structure."""

    def build(self, pose_result: Any, timestamp: float) -> Optional[Dict[str, Any]]:
        if pose_result is None or not pose_result.pose_landmarks or not pose_result.pose_world_landmarks:
            return None

        image_landmarks = pose_result.pose_landmarks[0]
        world_landmarks = pose_result.pose_world_landmarks[0]

        if len(image_landmarks) != NUM_LANDMARKS:
            raise ValueError(f"Expected {NUM_LANDMARKS} image landmarks, received {len(image_landmarks)}.")

        if len(world_landmarks) != NUM_LANDMARKS:
            raise ValueError(f"Expected {NUM_LANDMARKS} world landmarks, received {len(world_landmarks)}.")

        image_positions = np.asarray([[float(p.x), float(p.y), float(p.z)] for p in image_landmarks], dtype=np.float32)
        world_positions = np.asarray([[float(p.x), float(p.y), float(p.z)] for p in world_landmarks], dtype=np.float32)

        visibility = np.asarray([float(p.visibility) for p in world_landmarks], dtype=np.float32)
        presence = np.asarray([float(p.presence) for p in world_landmarks], dtype=np.float32)

        confidence = np.minimum(visibility, presence)

        finite = np.all(np.isfinite(image_positions), axis=1) & np.all(np.isfinite(world_positions), axis=1)
        confidence = np.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0)

        return {
            "timestamp": float(timestamp),
            "joint_names": LANDMARK_NAMES.copy(),
            "image_positions": image_positions,
            "world_positions": world_positions,
            "visibility": visibility,
            "presence": presence,
            "confidence": confidence,
            "measured_finite": finite,
        }