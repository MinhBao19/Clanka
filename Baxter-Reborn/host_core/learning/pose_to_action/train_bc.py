"""Train independent P1/P4 -> delta_q neural policy by behaviour cloning.

Chronological split with 2s purge for one experiment; with >=3 experiments,
split by entire experiments to prevent temporally adjacent train/test leakage.
"""
from __future__ import annotations
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
from controller.policy.neural_policy import network
from controller.policy.features import FEATURE_SIZE


def split_indices(timestamp, group, purge_seconds=2.0):
    groups = np.unique(group)
    if len(groups) >= 3:
        train_groups = groups[:-2]
        return (np.flatnonzero(np.isin(group, train_groups)),
                np.flatnonzero(group == groups[-2]), np.flatnonzero(group == groups[-1]))
    # Each experiment has its own local timestamp origin. Partition within
    # each experiment chronologically and purge around the boundaries.
    train, val, test = [], [], []
    for g in groups:
        indices = np.flatnonzero(group == g)
        indices = indices[np.argsort(timestamp[indices])]
        n = len(indices)
        if n < 30:
            raise ValueError('Need >=30 samples per experiment for time-purged splits')
        t = timestamp[indices]
        cut1, cut2 = int(n * 0.70), int(n * 0.85)
        left, right = t[cut1], t[cut2]
        train.extend(indices[t < left - purge_seconds])
        val.extend(indices[(t > left + purge_seconds) & (t < right - purge_seconds)])
        test.extend(indices[t > right + purge_seconds])
    result = tuple(np.asarray(a, dtype=int) for a in (train, val, test))
    if min(map(len, result)) < 5:
        raise ValueError('Not enough data after time purge; use longer experiments or reduce purge')
    return result


def train(dataset, output, *, epochs=80, batch_size=128, learning_rate=1e-3,
          seed=42, hidden=(128, 128), purge_seconds=2.0):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    with np.load(dataset, allow_pickle=False) as z:
        x = np.asarray(z['x'], dtype=np.float32)
        y = np.asarray(z['y'], dtype=np.float32)
        t = np.asarray(z['timestamp'], dtype=np.float64)
        group = np.asarray(z['group'], dtype=np.int32)
        limb = str(z['limb'].item())
        fingerprint = str(z['fingerprint'].item())
        max_action = float(z['maximum_action_rad'].item())
        teacher = str(z['teacher'].item()) if 'teacher' in z.files else 'historical_p3'
        source = str(z['source'].item()) if 'source' in z.files else 'historical_p1_p3_p4'
        recorded_split = str(z['recorded_split'].item()) if 'recorded_split' in z.files else None
    if x.ndim != 2 or x.shape[1] != FEATURE_SIZE or y.shape != (len(x), 7):
        raise ValueError('Invalid policy dataset schema')
    if len(x) < 30 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Need >=30 finite samples')
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError('Invalid training hyperparameters')
    tr, va, te = split_indices(t, group, purge_seconds=purge_seconds)
    mean = x[tr].mean(axis=0)
    std = np.maximum(x[tr].std(axis=0), 1e-3)
    xn = (x - mean) / std
    yn = np.clip(y / max_action, -1.0, 1.0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = network(hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(xn[tr]), torch.from_numpy(yn[tr])),
                        batch_size=batch_size, shuffle=True)

    def rmse(ids):
        net.eval()
        with torch.inference_mode():
            pred = net(torch.from_numpy(xn[ids])).numpy() * max_action
        return float(np.sqrt(np.mean((pred - y[ids]) ** 2)))

    best, best_epoch, best_state, patience = float('inf'), 0, None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.smooth_l1_loss(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        val = rmse(va)
        if val < best - 1e-6:
            best, best_epoch, best_state, patience = val, epoch, copy.deepcopy(net.state_dict()), 0
        else:
            patience += 1
        if epoch == 1 or epoch % 10 == 0:
            print('epoch={} val_action_rmse_rad={:.6f}'.format(epoch, val), flush=True)
        if patience >= 15:
            break
    net.load_state_dict(best_state)
    test = rmse(te)
    zero_action_test_rmse = float(np.sqrt(np.mean(y[te] ** 2)))
    mean_action_test_rmse = float(np.sqrt(np.mean((y[te] - y[tr].mean(axis=0)) ** 2)))
    checkpoint = {'schema': 'pose_to_action_bc_v1', 'limb': limb, 'fingerprint': fingerprint,
                  'maximum_action_rad': max_action, 'hidden': list(hidden),
                  'state_dict': net.state_dict(), 'x_mean': mean.tolist(), 'x_std': std.tolist(),
                  'best_epoch': best_epoch, 'val_action_rmse_rad': best,
                  'test_action_rmse_rad': test, 'teacher': teacher,
                  'training_source': source, 'recorded_split': recorded_split}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    report = {'checkpoint': str(output), 'samples': len(x), 'train': len(tr), 'val': len(va),
              'test': len(te), 'best_epoch': best_epoch, 'val_action_rmse_rad': best,
              'test_action_rmse_rad': test, 'zero_action_test_rmse_rad': zero_action_test_rmse,
              'mean_action_test_rmse_rad': mean_action_test_rmse,
              'teacher': teacher, 'training_source': source, 'recorded_split': recorded_split,
              'note': 'Offline BC; NOT Gazebo RL or task-success evaluation'}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--purge-seconds', type=float, default=2.0)
    args = p.parse_args()
    print(json.dumps(train(args.dataset, args.output, epochs=args.epochs,
                           batch_size=args.batch_size, learning_rate=args.learning_rate,
                           purge_seconds=args.purge_seconds), indent=2))


if __name__ == '__main__':
    main()
