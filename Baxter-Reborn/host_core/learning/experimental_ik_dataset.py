"""Create independent, collision-UNCHECKED synthetic FK examples for neural IK.

From host_core:
  python -m learning.experimental_ik_dataset --config config/controller.yaml \\
    --limb left --samples 12000 --output data/learning/synthetic_ik_left.npz

Every target is generated from a joint-limit-feasible Baxter configuration;
this does not certify collision freedom or agreement with Gazebo TF semantics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers
from learning.experimental_ik_nn import encode_features, model_fingerprint


def generate(model, samples=12000, seed=42, perturbation=0.35):
    if samples < 10 or perturbation <= 0:
        raise ValueError('samples >= 10 and perturbation > 0 required')
    rng = np.random.default_rng(seed)
    lower, upper = model.lower_bounds, model.upper_bounds
    x = np.empty((samples, 22), dtype=np.float32)
    goal = np.empty((samples, 7), dtype=np.float32)
    reference = np.empty((samples, 7), dtype=np.float32)
    for i in range(samples):
        q = rng.uniform(lower, upper)
        # Most examples are local, but some have a distant current state.
        if i % 5 == 0:
            q_ref = rng.uniform(lower, upper)
        else:
            q_ref = np.clip(q + rng.normal(0, perturbation, size=7), lower, upper)
        fk = model.forward_kinematics(q)
        x[i] = encode_features(model, fk.reduced_skeleton[:3],
                               fk.end_effector_rotation, q_ref)
        goal[i] = q
        reference[i] = q_ref
    return {'x': x, 'q_goal': goal, 'q_reference': reference,
            'fingerprint': np.array(model_fingerprint(model)),
            'limb': np.array(model.limb), 'seed': np.array(seed),
            'joint_span': model.joint_ranges.astype(np.float32)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--limb', choices=('left', 'right'), required=True)
    p.add_argument('--samples', type=int, default=12000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--perturbation', type=float, default=0.35)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg = load_controller_config(args.config)
    if args.limb not in cfg.controlled_limbs:
        raise ValueError('Selected limb not enabled in controller config')
    _, optimizers = build_limb_controllers(cfg)
    model = optimizers[args.limb].robot_model
    data = generate(model, args.samples, args.seed, args.perturbation)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    print(json.dumps({'file': str(output), 'limb': args.limb,
                      'samples': args.samples, 'model_fingerprint': str(data['fingerprint'])}, indent=2))


if __name__ == '__main__':
    main()
