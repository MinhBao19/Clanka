"""Per-side hand orientation continuity filter (SO(3), not Euler angles)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class HandOrientationStabilizer:
    """Suppress isolated 180-degree hand flips and bridge brief dropouts.

    This is a conservative perception filter, NOT a substitute for a robot
    joint velocity/acceleration limiter. Only accepts proper rotation matrices.
    """

    def __init__(self, config: Dict[str, Any]):
        self.alpha = float(config['smoothing_alpha'])
        self.max_speed = math.radians(float(config['maximum_angular_speed_deg_s']))
        self.jump_threshold = math.radians(float(config['jump_threshold_degrees']))
        self.jump_wrist_motion = float(config['jump_wrist_motion_metres'])
        self.confirm_frames = int(config['jump_confirmation_frames'])
        self.confirm_tolerance = math.radians(float(config['confirmation_tolerance_degrees']))
        self.dropout_hold = float(config['dropout_hold_seconds'])
        self.reset_after = float(config['reset_after_seconds'])
        if not (0 < self.alpha <= 1 and self.max_speed > 0 and 0 < self.jump_threshold < math.pi
                and self.jump_wrist_motion >= 0 and self.confirm_frames >= 2
                and 0 < self.confirm_tolerance < math.pi and 0 <= self.dropout_hold < self.reset_after):
            raise ValueError('Invalid hand_processing.orientation_filter configuration')
        self.reset()

    def reset(self):
        self._state = {side: None for side in ('left', 'right')}

    @staticmethod
    def _angle(a: Rotation, b: Rotation) -> float:
        return float((a.inv() * b).magnitude())

    @staticmethod
    def _interpolate(a: Rotation, b: Rotation, fraction: float) -> Rotation:
        # scipy Slerp handles quaternion antipodes without Euler wrapping.
        fraction = float(np.clip(fraction, 0.0, 1.0))
        return Slerp([0.0, 1.0], Rotation.from_quat([a.as_quat(), b.as_quat()]))([fraction])[0]

    @staticmethod
    def _output(rotation: Rotation, status: str, raw=None) -> Dict[str, Any]:
        matrix = rotation.as_matrix().astype(np.float32)
        return {
            'valid': True, 'forward': matrix[:, 0].copy(),
            'across': matrix[:, 1].copy(), 'palm_normal': matrix[:, 2].copy(),
            'rotation_matrix': matrix,
            'quaternion': rotation.as_quat().astype(np.float32),
            'filter_status': status,
            'raw_rotation_matrix': None if raw is None else np.asarray(raw, dtype=np.float32).copy(),
        }

    def update(self, side: str, orientation: Optional[Dict[str, Any]],
               timestamp: float, wrist_position=None) -> Optional[Dict[str, Any]]:
        timestamp = float(timestamp)
        state = self._state[side]
        wrist = None if wrist_position is None else np.asarray(wrist_position, dtype=float)
        if wrist is not None and (wrist.shape != (3,) or not np.all(np.isfinite(wrist))):
            wrist = None

        valid = isinstance(orientation, dict) and orientation.get('valid', False)
        candidate = None
        raw = None
        if valid:
            raw = np.asarray(orientation['rotation_matrix'], dtype=float)
            if raw.shape == (3, 3) and np.all(np.isfinite(raw)):
                try:
                    if np.allclose(raw.T @ raw, np.eye(3), atol=2e-3) and np.linalg.det(raw) > 0.99:
                        candidate = Rotation.from_matrix(raw)
                except ValueError:
                    pass

        if state is not None and (timestamp < state['time'] or timestamp - state['time'] > self.reset_after):
            state = None
            self._state[side] = None

        if candidate is None:
            if state is not None and timestamp - state['last_observed'] <= self.dropout_hold:
                return self._output(state['rotation'], 'brief_dropout_hold')
            return None

        if state is None:
            self._state[side] = {
                'rotation': candidate, 'time': timestamp,
                'last_observed': timestamp, 'wrist': wrist,
                'jump_candidate': None, 'jump_count': 0,
            }
            return self._output(candidate, 'initial', raw)

        previous = state['rotation']
        angle = self._angle(previous, candidate)
        dt = max(0.0, timestamp - state['time'])
        wrist_motion = (float(np.linalg.norm(wrist - state['wrist']))
                        if wrist is not None and state['wrist'] is not None else float('inf'))
        is_jump = angle > self.jump_threshold and wrist_motion < self.jump_wrist_motion
        if is_jump:
            jump = state['jump_candidate']
            if jump is not None and self._angle(jump, candidate) < self.confirm_tolerance:
                state['jump_count'] += 1
            else:
                state['jump_candidate'] = candidate
                state['jump_count'] = 1
            if state['jump_count'] < self.confirm_frames:
                state['time'] = timestamp
                state['last_observed'] = timestamp
                state['wrist'] = wrist
                return self._output(previous, 'jump_suppressed', raw)
            # Sustained change: accept it gradually, respecting speed cap.
        else:
            state['jump_candidate'] = None
            state['jump_count'] = 0

        # The output angular step is bounded by BOTH the EMA coefficient and
        # a real-time angular rate. A repeated held orientation cannot jump.
        max_fraction = (self.max_speed * dt / angle) if angle > 1e-9 else 1.0
        fraction = min(self.alpha, max_fraction)
        filtered = self._interpolate(previous, candidate, fraction)
        state['rotation'] = filtered
        state['time'] = timestamp
        state['last_observed'] = timestamp
        state['wrist'] = wrist
        return self._output(filtered, 'smoothed', raw)
