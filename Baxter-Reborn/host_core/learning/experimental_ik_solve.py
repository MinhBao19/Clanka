"""Solve one user-supplied arm target OFFLINE; does not command the robot.

Example target JSON:
{
  "shoulder": [0, 0, 0], "elbow": [0.2, -0.2, 0.2],
  "wrist": [0.3, -0.3, 0.4],
  "hand_orientation": [[1,0,0],[0,1,0],[0,0,1]],
  "current_joints": [0,-0.75,0,1.3,0,0.7,0]
}

Run from host_core:
  python -m learning.experimental_ik_solve --config config/controller.yaml \\
    --settings config/experimental_ik.yaml --limb left --target-json pose.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers
from controller.retargeting.experimental_optimizer import (
    ExperimentalIKOptimizer, load_experimental_settings,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--settings', default='config/experimental_ik.yaml')
    p.add_argument('--limb', choices=('left', 'right'), required=True)
    p.add_argument('--method', choices=('ocra', 'cma_es', 'de', 'nn', 'hybrid'), default='cma_es')
    p.add_argument('--target-json', required=True)
    p.add_argument('--output', default=None)
    args = p.parse_args()
    config = load_controller_config(args.config)
    settings = load_experimental_settings(args.settings)
    _, base = build_limb_controllers(config)
    baseline = base[args.limb]
    data = json.loads(Path(args.target_json).read_text(encoding='utf-8'))
    target = np.asarray([data['shoulder'], data['elbow'], data['wrist']], dtype=float)
    rotation = np.asarray(data['hand_orientation'], dtype=float)
    q_ref = np.asarray(data.get('current_joints', config.limb_profile(args.limb).initial_joint_values), dtype=float)
    if args.method == 'ocra':
        optimizer = baseline
    else:
        optimizer = ExperimentalIKOptimizer(
            config, baseline.robot_model, baseline.cost_function,
            replace(settings, backend=args.method))
        optimizer.set_measured_joint_state(q_ref)
    optimizer.reset(q_ref)
    if args.method != 'ocra':
        optimizer.set_measured_joint_state(q_ref)
    result = optimizer.solve_skeleton(target, rotation)
    report = result.as_dict()
    report['warning'] = 'Offline joint proposal only; no collision checking, TF validation or robot commands'
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
