"""Compare model semantic points to Gazebo TF points at identical measured q.

This is a DIAGNOSTIC ONLY. It never changes joint commands or applies an
unverified geometric offset. Requires robot_state.jsonl from an experiment.

Run: python -m evaluation.diagnose_fk_semantics \\
  --states data/experiments/<run>/robot_state.jsonl --config config/controller.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from controller.controller_config import load_controller_config
from controller.retargeting.baxter_arm_model import BaxterArmModel, DHParameter, JointLimit


POINT_NAMES = ('shoulder', 'elbow', 'wrist', 'hand')


def model_for_limb(config, limb):
    profile = config.limb_profile(limb)
    return BaxterArmModel(
        limb=limb, base_transform=profile.base_transform,
        dh_parameters=tuple(
            DHParameter(row.a, row.alpha, row.d, row.theta_offset)
            for row in config.robot_model.dh_parameters
        ),
        joint_limits={
            '{}_{}'.format(limb, suffix): JointLimit(
                config.robot_model.joint_limits[suffix].minimum,
                config.robot_model.joint_limits[suffix].maximum,
            ) for suffix in config.robot_model.joint_suffixes
        },
        reduced_skeleton_indices=tuple(
            config.robot_model.reduced_skeleton_indices[name]
            for name in POINT_NAMES
        ),
        calibration_rotation=config.robot_model.calibration_rotation,
        calibration_translation=config.robot_model.calibration_translation,
    )


def diagnose(states_path, config_path):
    config = load_controller_config(str(config_path))
    models = {limb: model_for_limb(config, limb) for limb in config.controlled_limbs}
    errors = {limb: [] for limb in models}
    with Path(states_path).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            state = row.get('packet', row)
            limb = state.get('limb')
            if limb not in models:
                continue
            points = state.get('semantic_points')
            q = state.get('joint_positions')
            if points is None or q is None:
                continue
            measured = np.asarray(points, dtype=float)
            if measured.shape != (4, 3) or not np.all(np.isfinite(measured)):
                continue
            try:
                predicted = models[limb].forward_kinematics(q).reduced_skeleton
            except (ValueError, TypeError):
                continue
            # Both chains are shoulder-relative; ignore absolute torso offset.
            measured -= measured[0]
            errors[limb].append(np.linalg.norm(predicted - measured, axis=1))
    summary = {}
    for limb, rows in errors.items():
        if not rows:
            summary[limb] = {'samples': 0, 'error': 'No usable semantic TF points'}
            continue
        values = np.asarray(rows)
        summary[limb] = {
            'samples': len(rows),
            'median_error_metres': dict(zip(POINT_NAMES, np.median(values, axis=0).tolist())),
            'p95_error_metres': dict(zip(POINT_NAMES, np.percentile(values, 95, axis=0).tolist())),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--states', required=True, type=Path)
    parser.add_argument('--config', default='config/controller.yaml', type=Path)
    args = parser.parse_args()
    result = diagnose(args.states, args.config)
    print(json.dumps(result, indent=2))
    for limb, info in result.items():
        median = info.get('median_error_metres')
        if median and median['elbow'] < 0.002 and median['wrist'] > 0.05:
            print('WARNING {}: elbow matches (<2mm), wrist differs (>5cm).'.format(limb))
            print('Check TF wrist/hand frame names against reduced_skeleton_indices.')
            print('Gazebo candidate: wrist_suffix=lower_forearm, hand_suffix=hand.')
            print('Verify both TF frames exist BEFORE switching ROS config.')


if __name__ == '__main__':
    main()
