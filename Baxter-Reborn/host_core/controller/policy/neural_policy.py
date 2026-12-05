"""Neural closed-loop action policy. A checkpoint is never an IK checkpoint."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from controller.policy.features import FEATURE_SIZE, ACTION_SIZE
from learning.experimental_ik_nn import model_fingerprint


def network(hidden=(128, 128)):
    from torch import nn
    layers = []
    last = FEATURE_SIZE
    for width in hidden:
        if not (1 <= int(width) <= 1024):
            raise ValueError('Invalid policy hidden layer')
        layers.extend((nn.Linear(last, int(width)), nn.GELU()))
        last = int(width)
    layers.extend((nn.Linear(last, ACTION_SIZE), nn.Tanh()))
    return nn.Sequential(*layers)


class NeuralPolicy:
    def __init__(self, model, checkpoint, maximum_action_rad):
        import torch
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError('Missing policy checkpoint: ' + str(checkpoint))
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state.get('schema') != 'pose_to_action_bc_v1':
            raise ValueError('Expected pose_to_action_bc_v1 checkpoint, not IK model')
        if state.get('limb') != model.limb or state.get('fingerprint') != model_fingerprint(model):
            raise ValueError('Policy checkpoint limb/robot model fingerprint mismatch')
        if not np.isclose(float(state.get('maximum_action_rad')), maximum_action_rad, atol=1e-9):
            raise ValueError('Policy checkpoint and runtime maximum_action_rad mismatch')
        self.net = network(state['hidden'])
        self.net.load_state_dict(state['state_dict'])
        self.net.eval()
        self.mean = np.asarray(state['x_mean'], dtype=np.float32)
        self.std = np.asarray(state['x_std'], dtype=np.float32)
        if self.mean.shape != (FEATURE_SIZE,) or self.std.shape != (FEATURE_SIZE,) or np.any(self.std <= 0):
            raise ValueError('Invalid checkpoint normalisation')
        self.maximum_action_rad = float(maximum_action_rad)

    def act(self, observation):
        import torch
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (FEATURE_SIZE,) or not np.isfinite(x).all():
            raise ValueError('Invalid neural policy observation')
        with torch.inference_mode():
            action = self.net(torch.from_numpy((x - self.mean) / self.std)).numpy()
        if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError('Neural policy produced invalid action')
        return np.asarray(action, dtype=np.float64) * self.maximum_action_rad, {'inference': 'neural'}
