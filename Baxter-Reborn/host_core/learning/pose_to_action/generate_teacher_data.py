"""Generate independently verified CEM-teacher actions from recorded human P1.

Training inputs: recorded P1 human geometry and P4 measured start state.
Labels: CEM proposals that reduce BOTH configured model cost and wrist error.
Optional --student-checkpoint visits neural-policy states and relabels them
with the teacher (DAgger-like, offline kinematic surrogate only).
No Gazebo or ROS commands; no changes to OCRA.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers
from controller.policy.settings import load_policy_settings
from controller.policy.evolutionary_policy import EvolutionaryPolicy
from controller.policy.neural_policy import NeuralPolicy
from controller.policy.features import observation
from learning.experimental_ik_nn import model_fingerprint
from learning.pose_to_action.recorded_cases import load_recorded_cases, split_recorded_cases
from learning.pose_to_action.rollout import KinematicEpisode


def _wrist_error(model, q, target):
    fk = model.forward_kinematics(q).reduced_skeleton
    return float(np.linalg.norm((fk[2] - fk[0]) - (target[2] - target[0])))


def generate(config_path, policy_path, experiments, limb, output, *, stride=3,
             max_cases=250, rollout_steps=3, seed=42, perturbation_rad=0.15, augmentations_per_case=2,
             student_checkpoint=None, min_improvement=1e-6, recorded_split="train",
             offline_ungated_student=False):
    if max_cases < 1 or rollout_steps < 1 or augmentations_per_case < 1 or perturbation_rad < 0 or min_improvement < 0:
        raise ValueError('Invalid teacher-generation parameters')
    cfg = load_controller_config(config_path)
    settings = load_policy_settings(policy_path)
    _, optimizers = build_limb_controllers(cfg)
    model, cost = optimizers[limb].robot_model, optimizers[limb].cost_function
    teacher = EvolutionaryPolicy(cost, model, settings)
    student = (NeuralPolicy(model, student_checkpoint, settings.maximum_action_rad)
               if student_checkpoint else None)
    rng = np.random.default_rng(seed)
    all_cases, source_counts = [], {}
    for group, directory in enumerate(experiments):
        cases, counts = load_recorded_cases(directory, model, stride=stride)
        cases = split_recorded_cases(cases, recorded_split)
        source_counts[str(directory)] = dict(counts, selected_after_split=len(cases))
        for case in cases:
            case['group'] = group
        all_cases.extend(cases)
    if not all_cases:
        raise ValueError('No valid recorded P1/P4 cases for teacher generation')
    # Preserve recording order and per-experiment group for time-purged split.
    # Evenly sample across recordings when max_cases is smaller than available.
    if len(all_cases) > max_cases:
        indices = np.linspace(0, len(all_cases) - 1, max_cases, dtype=int)
        all_cases = [all_cases[i] for i in indices]
    x, y, timestamps, groups = [], [], [], []
    stats = Counter()
    for case in all_cases:
        for augmentation in range(augmentations_per_case):
            teacher.reset()
            start_q = case['q'].copy()
            if perturbation_rad > 0:
                start_q = np.clip(start_q + rng.uniform(-perturbation_rad, perturbation_rad, 7),
                                  model.lower_bounds, model.upper_bounds)
            episode = KinematicEpisode(model, cost, case['target'], case['rotation'], start_q,
                                       maximum_action_rad=settings.maximum_action_rad)
            for step in range(rollout_steps):
                features = episode.observe()
                q = episode.q.copy()
                before_cost = episode.cost()
                before_wrist = _wrist_error(model, q, case['target'])
                action, meta = teacher.act(features, case['target'], case['rotation'], q)
                stats['teacher_queries'] += 1
                next_q = np.clip(q + action, model.lower_bounds, model.upper_bounds)
                after_cost = float(cost.objective(next_q, case['target'], q, case['rotation']))
                after_wrist = _wrist_error(model, next_q, case['target'])
                if (np.linalg.norm(next_q - q) < 1e-7 or
                        before_cost - after_cost <= min_improvement or
                        before_wrist - after_wrist <= min_improvement):
                    stats['rejected_teacher_label'] += 1
                    break
                x.append(features)
                y.append((next_q - q).astype(np.float32))
                timestamps.append(case['timestamp'] + step * 1e-5)
                groups.append(case['group'])
                stats['accepted_labels'] += 1
                if student is None:
                    episode.step(next_q - q)
                else:
                    proposed, _ = student.act(features)
                    student_q = np.clip(q + proposed, model.lower_bounds, model.upper_bounds)
                    student_cost = float(cost.objective(student_q, case['target'], q, case['rotation']))
                    # Apply the same model-space acceptance gate as live V9.
                    if (student_cost > before_cost + settings.maximum_cost_increase or
                            (settings.require_improvement and student_cost >= before_cost - 1e-7)):
                        stats['student_actions_rejected_by_runtime_gate'] += 1
                        if not offline_ungated_student:
                            break
                        stats['offline_student_worsening_actions_executed_in_surrogate'] += 1
                    episode.step(student_q - q)
    if not x:
        raise ValueError('Teacher generated no improving actions; inspect model objective/recordings')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, x=np.stack(x).astype(np.float32),
                        y=np.stack(y).astype(np.float32),
                        timestamp=np.asarray(timestamps, dtype=np.float64),
                        group=np.asarray(groups, dtype=np.int32),
                        limb=np.array(limb), fingerprint=np.array(model_fingerprint(model)),
                        maximum_action_rad=np.array(settings.maximum_action_rad),
                        teacher=np.array('cem_kinematic_mpc_v91'),
                        source=np.array('recorded_p1_p4_offline_surrogate'),
                        student_rollout=np.array(bool(student is not None)),
                        recorded_split=np.array(recorded_split),
                        experiment_ids=np.asarray([str(p) for p in experiments]),
                        offline_ungated_student=np.array(bool(offline_ungated_student)))
    report = {'dataset': str(output), 'limb': limb, 'cases': len(all_cases),
              'samples': len(x), 'augmentations_per_case': augmentations_per_case,
              'perturbation_rad': perturbation_rad, 'source_counts': source_counts, 'counts': dict(stats),
              'teacher': 'cem_kinematic_mpc', 'student_rollout': bool(student),
              'recorded_split': recorded_split,
              'offline_ungated_student': bool(offline_ungated_student),
              'note': 'Human targets from P1; teacher actions evaluated on same FK surrogate; NOT Gazebo RL or collision safe'}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--policy-config', default='config/policy_controller.yaml')
    p.add_argument('--experiment', action='append', required=True)
    p.add_argument('--limb', choices=('left', 'right'), required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--stride', type=int, default=3)
    p.add_argument('--max-cases', type=int, default=250)
    p.add_argument('--rollout-steps', type=int, default=3)
    p.add_argument('--perturbation-rad', type=float, default=0.15)
    p.add_argument('--augmentations-per-case', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--student-checkpoint')
    p.add_argument('--offline-ungated-student', action='store_true',
                   help='Offline ONLY: let student visit worsening states in surrogate for recovery labels')
    p.add_argument('--recorded-split', choices=('train', 'val', 'test', 'all'), default='train')
    args = p.parse_args()
    print(json.dumps(generate(args.config, args.policy_config, args.experiment,
                              args.limb, args.output, stride=args.stride,
                              max_cases=args.max_cases, rollout_steps=args.rollout_steps,
                              perturbation_rad=args.perturbation_rad, seed=args.seed,
                              augmentations_per_case=args.augmentations_per_case,
                              student_checkpoint=args.student_checkpoint,
                              recorded_split=args.recorded_split,
                              offline_ungated_student=args.offline_ungated_student), indent=2))


if __name__ == '__main__':
    main()
