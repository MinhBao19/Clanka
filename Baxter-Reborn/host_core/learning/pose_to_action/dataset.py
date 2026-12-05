"""Causal behaviour-cloning dataset: processed P1 + measured P4 -> requested P3 increment.

Source streams: controller_input.jsonl, commands.jsonl, robot_state.jsonl.
Join P1 by exact controller_input_sequence_id; take only robot state recorded
BEFORE the command. This learns the *requested, safety-limited* command, not P2
IK labels. Trajectory-follow P3 steps are included, holds are excluded.

Run from host_core:
  python -m learning.pose_to_action.dataset --config config/controller.yaml \\
    --experiment data/experiments/<id> --limb left \\
    --output data/learning/policies/left_bc_data.npz
"""
from __future__ import annotations
import argparse
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers
from controller.policy.features import observation, estimated_velocity
from learning.experimental_ik_nn import model_fingerprint


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def collect(experiment, model, *, maximum_action_rad=0.06,
            max_p1_age=0.8, max_p4_age=0.2, minimum_confidence=0.2,
            drop_clipped_actions=False):
    directory = Path(experiment)
    if not 0 < maximum_action_rad <= 0.1:
        raise ValueError('Invalid maximum action')
    limb = model.limb
    poses = {}
    for row in read_jsonl(directory / 'controller_input.jsonl'):
        if row.get('limb') == limb and row.get('valid') is True:
            key = row['sequence_id']
            if key in poses:
                raise ValueError('Duplicate controller input ID')
            poses[key] = row
    states = []
    for row in read_jsonl(directory / 'robot_state.jsonl'):
        packet = row.get('packet') or {}
        if packet.get('limb') != limb:
            continue
        try:
            if tuple(packet['joint_names']) != tuple(model.joint_names):
                continue
            q = np.asarray(packet['joint_positions'], dtype=np.float64)
            if q.shape != (7,) or not np.isfinite(q).all():
                continue
            states.append((float(row['timestamp']), q, str(packet.get('session_id', ''))))
        except (KeyError, TypeError, ValueError):
            continue
    states.sort(key=lambda x: x[0])
    state_times = [x[0] for x in states]
    x, y, timestamps = [], [], []
    counts = Counter()
    for command in read_jsonl(directory / 'commands.jsonl'):
        if command.get('limb') != limb or command.get('hold') or command.get('valid') is not True:
            continue
        counts['candidate_commands'] += 1
        key = command.get('controller_input_sequence_id')
        pose = poses.get(key)
        if pose is None or float(pose.get('confidence', 0)) < minimum_confidence:
            counts['missing_or_low_confidence_p1'] += 1
            continue
        t = float(command['timestamp'])
        t_pose = float(pose['timestamp'])
        if not 0 <= t - t_pose <= max_p1_age:
            counts['expired_p1'] += 1
            continue
        if (command.get('source_sequence_id') != pose.get('source_sequence_id') or
                abs(float(command['source_timestamp']) - float(pose['source_timestamp'])) > 1e-3):
            counts['source_mismatch'] += 1
            continue
        index = bisect_right(state_times, t) - 1
        if index < 0 or not 0 <= t - state_times[index] <= max_p4_age:
            counts['stale_p4'] += 1
            continue
        state_time, q, session = states[index]
        previous_index = index - 1
        while previous_index >= 0 and states[previous_index][2] == session and state_time - states[previous_index][0] < 0.01:
            previous_index -= 1
        previous_q, previous_t = None, None
        if previous_index >= 0 and states[previous_index][2] == session:
            previous_t, previous_q, _ = states[previous_index]
        qdot = estimated_velocity(previous_q, previous_t, q, state_time)
        try:
            target = pose['target']
            chain = np.stack([target[name] for name in ('shoulder', 'elbow', 'wrist')])
            rotation = target.get('hand_orientation')
            obs = observation(chain, rotation, q, qdot, model.lower_bounds, model.upper_bounds)
            sent = command['sent_joint_positions']
            sent_q = np.asarray([sent[name] for name in model.joint_names], dtype=np.float64)
            if not np.isfinite(sent_q).all() or np.any(sent_q < model.lower_bounds - 1e-4) or np.any(sent_q > model.upper_bounds + 1e-4):
                raise ValueError('invalid P3 joints')
            delta = sent_q - q
            if np.any(np.abs(delta) > maximum_action_rad + 1e-8):
                counts['action_clipped'] += 1
                if drop_clipped_actions:
                    counts['dropped_clipped_action'] += 1
                    continue
            delta = np.clip(delta, -maximum_action_rad, maximum_action_rad)
        except (ValueError, KeyError, TypeError):
            counts['malformed_sample'] += 1
            continue
        x.append(obs)
        y.append(delta.astype(np.float32))
        timestamps.append(t)
        counts['accepted'] += 1
    if not x:
        raise ValueError('No valid P1/P3/P4 samples in ' + str(directory))
    return (np.stack(x).astype(np.float32), np.stack(y).astype(np.float32),
            np.asarray(timestamps, dtype=np.float64), dict(counts))


def create_dataset(config_path, experiments, limb, output, *, maximum_action_rad=0.06,
                   drop_clipped_actions=True):
    cfg = load_controller_config(config_path)
    if limb not in cfg.controlled_limbs:
        raise ValueError('Limb not enabled in controller config')
    _, optimizers = build_limb_controllers(cfg)
    model = optimizers[limb].robot_model
    arrays, counts = [], {}
    for index, directory in enumerate(experiments):
        a, b, times, stats = collect(directory, model, maximum_action_rad=maximum_action_rad,
                                    drop_clipped_actions=drop_clipped_actions)
        arrays.append((a, b, times, np.full(len(a), index, dtype=np.int32)))
        counts[str(directory)] = stats
    x, y, timestamps, groups = [np.concatenate([a[i] for a in arrays]) for i in range(4)]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, x=x, y=y, timestamp=timestamps, group=groups,
                        limb=np.array(limb), fingerprint=np.array(model_fingerprint(model)),
                        maximum_action_rad=np.array(maximum_action_rad))
    return {'file': str(output), 'limb': limb, 'samples': len(x), 'experiments': counts,
            'fingerprint': model_fingerprint(model), 'drop_clipped_actions': drop_clipped_actions,
            'note': 'BC on requested P3 minus earlier measured P4; no robot rollout learning'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--experiment', action='append', required=True,
                   help='Repeat to combine multiple experiment directories')
    p.add_argument('--limb', choices=('left', 'right'), required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--maximum-action-rad', type=float, default=0.06)
    p.add_argument('--keep-clipped-actions', action='store_true',
                   help='Reproduce V9 training with clipped labels; not recommended')
    args = p.parse_args()
    print(json.dumps(create_dataset(args.config, args.experiment, args.limb,
                                    args.output, maximum_action_rad=args.maximum_action_rad,
                                    drop_clipped_actions=not args.keep_clipped_actions), indent=2))


if __name__ == '__main__':
    main()
