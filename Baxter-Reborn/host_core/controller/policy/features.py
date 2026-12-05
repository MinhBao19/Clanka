"""Shared, causal P1+P4 observation encoding for independent pose-to-action policies.

The target is the *processed shoulder-relative human arm*, not Baxter FK.
No OCRA label, future P4 state, or current P3 command is an input.
"""
from __future__ import annotations

import numpy as np

FEATURE_SIZE = 30  # elbow/wrist 6 + rotation 9 + mask 1 + q 7 + qdot 7
ACTION_SIZE = 7


def observation(target, rotation, q, qdot, lower, upper):
    target = np.asarray(target, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    qdot = np.asarray(qdot, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if target.shape != (3, 3) or any(a.shape != (7,) for a in (q, qdot, lower, upper)):
        raise ValueError('Expected target (3,3), q/qdot/limits (7,)')
    if rotation is None:
        rot = np.zeros((3, 3), dtype=np.float64)
        mask = 0.0
    else:
        rot = np.asarray(rotation, dtype=np.float64)
        if rot.shape != (3, 3) or not np.allclose(rot.T @ rot, np.eye(3), atol=2e-2) or np.linalg.det(rot) < 0.95:
            raise ValueError('Invalid hand SO(3) rotation')
        mask = 1.0
    if not all(np.isfinite(a).all() for a in (target, q, qdot, lower, upper, rot)):
        raise ValueError('Non-finite policy observation')
    if np.any(upper <= lower) or np.any(q < lower - 1e-3) or np.any(q > upper + 1e-3):
        raise ValueError('Invalid joint bounds or robot state')
    # Keep angular velocities bounded to avoid noisy Gazebo timestamp spikes.
    velocity = np.clip(qdot, -5.0, 5.0)
    q_scaled = 2.0 * (q - lower) / (upper - lower) - 1.0
    result = np.concatenate(((target[1:3] - target[0]).reshape(-1),
                             rot.reshape(-1), [mask], q_scaled, velocity))
    if result.shape != (FEATURE_SIZE,):
        raise AssertionError('Policy feature schema changed')
    return result.astype(np.float32)


def estimated_velocity(previous_q, previous_time, q, current_time, *, min_dt=0.01, max_dt=0.5):
    if previous_q is None or previous_time is None:
        return np.zeros(7, dtype=np.float64)
    dt = float(current_time) - float(previous_time)
    if not np.isfinite(dt) or not (min_dt <= dt <= max_dt):
        return np.zeros(7, dtype=np.float64)
    return np.clip((np.asarray(q, dtype=np.float64) - previous_q) / dt, -5.0, 5.0)
