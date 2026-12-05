"""V9.1 offline integrity audit for P1/P3/P4 labels and Baxter FK vs measured TF.

No ROS, UDP, command publication, model fitting or calibration changes.
Recorded P3 is a requested command, NOT evidence of executed motion.
FK/P3 cost deltas are one-step kinematic *counterfactuals*, NOT Gazebo outcomes.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers
from learning.pose_to_action.dataset import collect, read_jsonl
from learning.pose_to_action.recorded_cases import load_recorded_cases


def _summary(values):
    a = np.asarray(values, dtype=np.float64)
    if not len(a):
        return None
    return {'mean': float(a.mean()), 'median': float(np.median(a)),
            'p95': float(np.percentile(a, 95)), 'maximum': float(a.max())}


def audit_fk(experiment, model, *, stride=20):
    if stride < 1:
        raise ValueError('stride must be positive')
    counts = Counter()
    positions = {key: [] for key in ('elbow', 'wrist', 'hand')}
    orientation_degrees = []
    joint_limit_excess_rad = []
    expected_frame = None
    for row in read_jsonl(Path(experiment) / 'robot_state.jsonl'):
        packet = row.get('packet') or {}
        if packet.get('limb') != model.limb:
            continue
        counts['p4_total'] += 1
        try:
            if tuple(packet['joint_names']) != tuple(model.joint_names):
                counts['joint_name_mismatch'] += 1
                continue
            q = np.asarray(packet['joint_positions'], dtype=float)
            if q.shape != (7,) or not np.isfinite(q).all():
                counts['invalid_joint_values'] += 1
                continue
            if np.any(q < model.lower_bounds) or np.any(q > model.upper_bounds):
                counts['joint_out_of_configured_limits'] += 1
                joint_limit_excess_rad.append(float(np.max(np.maximum(
                    np.maximum(model.lower_bounds - q, q - model.upper_bounds), 0))))
                continue
            frame = str(packet.get('frame_id'))
            if expected_frame is None:
                expected_frame = frame
            if frame != expected_frame:
                counts['mixed_tf_frame'] += 1
                continue
            if counts['p4_total'] % stride:
                continue
            measured = np.asarray(packet['semantic_points'], dtype=float)
            if measured.shape != (4, 3) or not np.isfinite(measured).all():
                counts['missing_semantic_points'] += 1
                continue
            measured = measured - measured[0]
            fk = model.forward_kinematics(q)
            for j, key in enumerate(('elbow', 'wrist', 'hand'), 1):
                positions[key].append(float(np.linalg.norm(fk.reduced_skeleton[j] - measured[j])))
            rot = np.asarray(packet.get('end_effector_rotation'), dtype=float)
            if rot.shape == (3, 3) and np.isfinite(rot).all():
                cosine = np.clip((np.trace(fk.end_effector_rotation.T @ rot) - 1) / 2, -1, 1)
                orientation_degrees.append(float(np.rad2deg(np.arccos(cosine))))
            counts['fk_comparisons'] += 1
        except (KeyError, ValueError, TypeError, IndexError):
            counts['malformed_p4'] += 1
    return {'counts': dict(counts), 'tf_frame': expected_frame,
            'fk_calibration_enabled': bool(model.calibration_enabled),
            'joint_limit_excess_rad': _summary(joint_limit_excess_rad),
            'position_error_m': {k: _summary(v) for k, v in positions.items()},
            'end_effector_orientation_error_degrees': _summary(orientation_degrees),
            'interpretation': 'Shoulder-relative FK vs measured semantic TF; same configured model, not independent Gazebo dynamics validation'}


def audit_labels(experiment, model, cost_function, *, maximum_action_rad=0.06):
    x, y, timestamps, counts = collect(experiment, model, maximum_action_rad=maximum_action_rad)
    lower, upper = model.lower_bounds, model.upper_bounds
    improvements, magnitudes, wrist_changes = [], [], []
    confidence_unchecked = 'P1 validity/confidence and causal P4 join are enforced by dataset.collect'
    for features, delta in zip(x, y):
        target = np.vstack((np.zeros(3), features[:3], features[3:6])).astype(float)
        rotation = features[6:15].reshape(3, 3).astype(float) if features[15] > 0.5 else None
        q = np.clip(lower + 0.5 * (features[16:23].astype(float) + 1) * (upper - lower), lower, upper)
        candidate = np.clip(q + delta, lower, upper)
        try:
            baseline = cost_function.objective(q, target, q, rotation)
            proposed = cost_function.objective(candidate, target, q, rotation)
            fk0 = model.forward_kinematics(q).reduced_skeleton
            fk1 = model.forward_kinematics(candidate).reduced_skeleton
        except (ValueError, TypeError):
            counts['cost_evaluation_error'] = counts.get('cost_evaluation_error', 0) + 1
            continue
        improvements.append(float(baseline - proposed))
        magnitudes.append(float(np.linalg.norm(candidate - q)))
        wrist_target = target[2] - target[0]
        wrist_changes.append(float(np.linalg.norm(fk0[2] - fk0[0] - wrist_target) -
                                   np.linalg.norm(fk1[2] - fk1[0] - wrist_target)))
    imp = np.asarray(improvements)
    return {'counts': counts, 'samples_evaluated': len(imp),
            'model_cost_reduction': _summary(imp),
            'fraction_model_cost_improved': float(np.mean(imp > 1e-7)) if len(imp) else None,
            'fraction_model_cost_worsened': float(np.mean(imp < -1e-7)) if len(imp) else None,
            'wrist_error_reduction_m': _summary(wrist_changes),
            'fraction_wrist_error_improved': float(np.mean(np.asarray(wrist_changes) > 1e-7)) if len(imp) else None,
            'action_l2_norm_rad': _summary(magnitudes),
            'causal_join': confidence_unchecked,
            'interpretation': 'P3 command minus earlier P4; clipped at maximum_action_rad. Counterfactual model improvement, not measured execution.'}




def audit_human_mapping(experiment, model):
    """Plausibility/axis audit; NOT an independent mapping ground-truth test."""
    cases, counts = load_recorded_cases(experiment, model, stride=1)
    upper_lengths, forearm_lengths, wrist_errors = [], [], []
    upper_cosines, forearm_cosines, wrist_coords = [], [], []
    for case in cases:
        target = case['target'] - case['target'][0]
        fk = model.forward_kinematics(case['q']).reduced_skeleton
        upper, forearm = target[1], target[2] - target[1]
        robot_upper, robot_forearm = fk[1] - fk[0], fk[2] - fk[1]
        upper_lengths.append(float(np.linalg.norm(upper)))
        forearm_lengths.append(float(np.linalg.norm(forearm)))
        wrist_errors.append(float(np.linalg.norm(target[2] - (fk[2] - fk[0]))))
        upper_cosines.append(float(np.dot(upper, robot_upper) /
                                   (np.linalg.norm(upper) * np.linalg.norm(robot_upper))))
        forearm_cosines.append(float(np.dot(forearm, robot_forearm) /
                                     (np.linalg.norm(forearm) * np.linalg.norm(robot_forearm))))
        wrist_coords.append(target[2])
    wrist_coords = np.asarray(wrist_coords)
    return {'counts': counts, 'human_upper_arm_length_m': _summary(upper_lengths),
            'human_forearm_length_m': _summary(forearm_lengths),
            'p1_target_to_p4_model_wrist_error_m': _summary(wrist_errors),
            'upper_arm_direction_cosine': _summary(upper_cosines),
            'forearm_direction_cosine': _summary(forearm_cosines),
            'target_wrist_xyz_median_m': np.median(wrist_coords, axis=0).tolist() if len(wrist_coords) else None,
            'interpretation': 'Observed shoulder-relative P1/P4 consistency and canonical-axis plausibility; not independent verification of human coordinate mapping'}


def audit_experiment(experiment, model, cost_function, *, stride=20, maximum_action_rad=0.06):
    directory = Path(experiment)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return {'experiment': str(directory), 'limb': model.limb,
            'fk': audit_fk(directory, model, stride=stride),
            'human_mapping': audit_human_mapping(directory, model),
            'labels': audit_labels(directory, model, cost_function, maximum_action_rad=maximum_action_rad)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--experiment', action='append', required=True)
    p.add_argument('--limb', choices=('left', 'right', 'both'), default='both')
    p.add_argument('--stride', type=int, default=20)
    p.add_argument('--maximum-action-rad', type=float, default=0.06)
    p.add_argument('--output')
    args = p.parse_args()
    config = load_controller_config(args.config)
    _, optimizers = build_limb_controllers(config)
    limbs = ('left', 'right') if args.limb == 'both' else (args.limb,)
    results = [audit_experiment(path, optimizers[limb].robot_model,
                                optimizers[limb].cost_function, stride=args.stride,
                                maximum_action_rad=args.maximum_action_rad)
               for path in args.experiment for limb in limbs]
    report = {'schema': 'pose_to_action_audit_v1', 'results': results,
              'caveats': ['P3 is commanded, not executed P4 movement',
                          'Model-space improvement is not Gazebo or real robot task success',
                          'No collision data is inferred when collision.available is false']}
    print(json.dumps(report, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
