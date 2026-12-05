"""Synthetic-FK neural inverse kinematics, separate from historical V2 model.

Inputs: shoulder-relative target elbow/wrist, desired hand SO(3), measured
reference joint state. Output: seven joint residuals, normalised by joint span.
A prediction is a proposal, never a command. Always evaluate with the same
retargeting objective and pass through the original acceptance/safety gates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def model_fingerprint(model):
    """Reject checkpoints trained against different DH / base / calibration."""
    data = {
        'limb': model.limb,
        'base_transform': model.base_transform.tolist(),
        'dh': [vars(row) for row in model.dh_parameters],
        'lower': model.lower_bounds.tolist(),
        'upper': model.upper_bounds.tolist(),
        'indices': list(model.reduced_skeleton_indices),
        'calibration_rotation': model.calibration_rotation.tolist(),
        'calibration_translation': model.calibration_translation.tolist(),
    }
    raw = json.dumps(data, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def encode_features(model, target, rotation, reference_q):
    chain = np.asarray(target, dtype=np.float64)
    if chain.ndim != 2 or chain.shape[0] < 3 or chain.shape[1] != 3:
        raise ValueError('target must contain shoulder, elbow, wrist (N,3)')
    if not np.isfinite(chain).all():
        raise ValueError('target skeleton must be finite')
    if rotation is None:
        raise ValueError('Neural IK requires a valid desired hand rotation')
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-3) or np.linalg.det(r) < 0.99:
        raise ValueError('Neural IK requires a proper SO(3) rotation')
    q = model.as_joint_vector(reference_q)
    if not np.isfinite(q).all():
        raise ValueError('reference joints must be finite')
    lower, upper = model.lower_bounds, model.upper_bounds
    q_scaled = 2.0 * (q - lower) / (upper - lower) - 1.0
    return np.concatenate(((chain[1:3] - chain[0]).reshape(-1),
                           r.reshape(-1), q_scaled)).astype(np.float32)


def make_network(hidden=(128, 128)):
    import torch
    from torch import nn
    layers = []
    previous = 22  # elbow/wrist (6), rotation (9), q_reference (7)
    for width in hidden:
        width = int(width)
        if width < 1:
            raise ValueError('Hidden layers must be positive')
        layers.extend((nn.Linear(previous, width), nn.GELU()))
        previous = width
    layers.append(nn.Linear(previous, 7))
    return nn.Sequential(*layers)


class NeuralIK:
    def __init__(self, model, checkpoint):
        import torch
        self.robot_model = model
        self.checkpoint_path = Path(checkpoint)
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
        if checkpoint.get('schema') != 'synthetic_fk_ik_v1':
            raise ValueError('Incompatible neural IK checkpoint schema')
        if checkpoint.get('fingerprint') != model_fingerprint(model):
            raise ValueError('Checkpoint FK model/limb differs from current controller model')
        self.fingerprint = checkpoint['fingerprint']
        self.network = make_network(checkpoint['hidden'])
        self.network.load_state_dict(checkpoint['state_dict'])
        self.network.eval()
        self.x_mean = np.asarray(checkpoint['x_mean'], dtype=np.float32)
        self.x_std = np.asarray(checkpoint['x_std'], dtype=np.float32)
        if self.x_mean.shape != (22,) or self.x_std.shape != (22,) or np.any(self.x_std <= 0):
            raise ValueError('Malformed checkpoint feature normalisation')

    def predict(self, target, rotation, reference_q):
        import torch
        x = encode_features(self.robot_model, target, rotation, reference_q)
        x = (x - self.x_mean) / self.x_std
        with torch.inference_mode():
            residual = self.network(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
        if not np.isfinite(residual).all():
            raise ValueError('Neural IK produced non-finite joints')
        reference = self.robot_model.as_joint_vector(reference_q)
        q = reference + residual * self.robot_model.joint_ranges
        return self.robot_model.clamp_joint_values(q)
