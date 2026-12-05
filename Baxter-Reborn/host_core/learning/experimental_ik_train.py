"""Train neural inverse kinematics on synthetic FK examples only.

From host_core:
  python -m learning.experimental_ik_train --dataset data/learning/synthetic_ik_left.npz \\
      --output data/learning/ik_left.pt --epochs 40

This model predicts a joint proposal. It is NOT a robot dynamics controller.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np

from learning.experimental_ik_nn import make_network


def train(dataset, output, epochs=40, batch_size=256, lr=1e-3, seed=42,
          hidden=(128, 128)):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    if epochs < 1 or batch_size < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid training hyperparameters')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    with np.load(dataset, allow_pickle=False) as archive:
        x = np.asarray(archive['x'], dtype=np.float32)
        q_goal = np.asarray(archive['q_goal'], dtype=np.float32)
        q_ref = np.asarray(archive['q_reference'], dtype=np.float32)
        fingerprint = str(archive['fingerprint'].item())
        limb = str(archive['limb'].item())
    if x.ndim != 2 or x.shape[1] != 22 or q_goal.shape != (len(x), 7) or q_ref.shape != q_goal.shape:
        raise ValueError('Dataset shape mismatch')
    if len(x) < 30 or not np.isfinite(x).all() or not np.isfinite(q_goal).all():
        raise ValueError('Dataset must contain >=30 finite examples')
    # Training targets are normalised by the same span used to encode q_ref.
    # q_ref is scaled to [-1,1] in the last seven feature dimensions.
    # Dataset also includes joint bounds only through that encoding; derive
    # exact span from an explicit supplied controller model instead of guessing.
    # q_ref = lower + (x[-7:] + 1)/2 * span. A direct linear regression
    # estimates the span, but is unnecessarily fragile. Store spans in dataset.
    with np.load(dataset, allow_pickle=False) as archive:
        if 'joint_span' not in archive:
            raise ValueError('Dataset predates joint_span metadata; regenerate with current dataset generator')
        span = np.asarray(archive['joint_span'], dtype=np.float32)
    if span.shape != (7,) or np.any(span <= 0):
        raise ValueError('Invalid joint span')
    y = (q_goal - q_ref) / span
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    ntrain = int(0.8 * len(x))
    nval = int(0.1 * len(x))
    tr, va, te = perm[:ntrain], perm[ntrain:ntrain + nval], perm[ntrain + nval:]
    mean = x[tr].mean(axis=0)
    std = np.maximum(x[tr].std(axis=0), 1e-4)
    normal = (x - mean) / std
    network = make_network(hidden)
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.SmoothL1Loss()
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(normal[tr]), torch.from_numpy(y[tr])),
                           batch_size=batch_size, shuffle=True)
    def error(indices):
        network.eval()
        with torch.inference_mode():
            pred = network(torch.from_numpy(normal[indices])).numpy()
        return float(np.sqrt(np.mean(((pred - y[indices]) * span) ** 2)))
    best, best_epoch, best_state = float('inf'), 0, None
    patience = 0
    for epoch in range(1, epochs + 1):
        network.train()
        for xb, yb in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(network(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
        validation = error(va)
        if validation < best - 1e-6:
            best, best_epoch = validation, epoch
            best_state = copy.deepcopy(network.state_dict())
            patience = 0
        else:
            patience += 1
        if epoch == 1 or epoch % 5 == 0:
            print('epoch={} validation_joint_rmse_rad={:.5f}'.format(epoch, validation), flush=True)
        if patience >= 12:
            break
    network.load_state_dict(best_state)
    test_rmse = error(te)
    checkpoint = {
        'schema': 'synthetic_fk_ik_v1', 'fingerprint': fingerprint, 'limb': limb,
        'hidden': list(hidden), 'state_dict': network.state_dict(),
        'x_mean': mean.tolist(), 'x_std': std.tolist(),
        'best_epoch': best_epoch, 'validation_joint_rmse_rad': best,
        'test_joint_rmse_rad': test_rmse,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    report = {'checkpoint': str(output), 'limb': limb, 'samples': len(x),
              'best_epoch': best_epoch, 'validation_joint_rmse_rad': best,
              'test_joint_rmse_rad': test_rmse,
              'caution': 'Synthetic FK only; collision and Gazebo semantic alignment not validated'}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    print(json.dumps(train(args.dataset, args.output, args.epochs,
                           args.batch_size, args.learning_rate, args.seed), indent=2))


if __name__ == '__main__':
    main()
