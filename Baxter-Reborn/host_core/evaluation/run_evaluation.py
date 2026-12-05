"""Offline Baxter experiment evaluation. Run from host_core with python -m evaluation.run_evaluation."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import yaml
from evaluation.data.loader import load_experiment
from evaluation.metrics.execution import execution_metrics
from evaluation.metrics.pose import pose_metrics, elbow_angle_deg
from evaluation.alignment import make_arm_skeleton, align_arm_pair
from evaluation.metrics.smoothness import smoothness_metrics


def _joint_series(samples, names, field):
    valid = [s for s in samples if all(n in s.joint_names for n in names)]
    if not valid:
        return np.empty(0), np.empty((0, len(names)))
    times = np.array([s.timestamp for s in valid], dtype=float)
    data = np.array([[getattr(s, field)[s.joint_names.index(n)] for n in names] for s in valid])
    unique, idx = np.unique(times, return_index=True)
    return unique, data[idx]


def _interpolate(times, values, targets):
    return np.column_stack([np.interp(targets, times, values[:, j]) for j in range(values.shape[1])])


def _elbow(shoulder, elbow, wrist):
    return elbow_angle_deg(make_arm_skeleton(shoulder, elbow, wrist))


def evaluate(directory: Path, config: dict):
    run_started_ns = time.time_ns()
    experiment = load_experiment(directory)
    output = directory / config.get('output_directory', 'evaluation')
    output.mkdir(parents=True, exist_ok=True)
    result = {'experiment_id': experiment.metadata.experiment_id, 'environment': experiment.metadata.environment,
              'controller': experiment.metadata.controller_name, 'limbs': {}, 'warnings': []}
    streams = {'perception': [r['timestamp'] for r in experiment.perception]}
    for limb in experiment.metadata.controlled_limbs:
        cmds = [r for r in experiment.commands if r.limb == limb]
        states = [r for r in experiment.robot_states if r.limb == limb]
        refs = [r for r in experiment.references if r.limb == limb and r.valid]
        limb_result = {'counts': {'commands': len(cmds), 'robot_states': len(states), 'valid_controller_inputs': len(refs),
                                  'hold_commands': sum(r.hold for r in cmds)}}
        result['limbs'][limb] = limb_result
        streams[f'{limb} commands'] = [r.timestamp for r in cmds]
        streams[f'{limb} state'] = [r.timestamp for r in states]
        if cmds and len(states) >= 2:
            names = cmds[0].joint_names
            consistent = [c for c in cmds if set(c.joint_names) == set(names)]
            cmd_t, sent = _joint_series(consistent, names, 'sent_joint_positions')
            _, desired = _joint_series(consistent, names, 'desired_joint_positions')
            state_t, measured = _joint_series(states, names, 'joint_positions')
            mask = (cmd_t >= state_t[0]) & (cmd_t <= state_t[-1]) if len(state_t) >= 2 else np.zeros(len(cmd_t), dtype=bool)
            if mask.sum() >= 2:
                t = cmd_t[mask]
                measured_at_commands = _interpolate(state_t, measured, t)
                desired, sent = desired[mask], sent[mask]
                limb_result['execution_sent_vs_measured'] = execution_metrics(sent, measured_at_commands).as_dict()
                limb_result['processing_desired_vs_sent'] = execution_metrics(desired, sent).as_dict()
                limb_result['tracking_note'] = 'Measured joint positions interpolated at command timestamps; no lag correction.'
            if len(state_t) >= 4:
                try:
                    limb_result['measured_joint_smoothness'] = smoothness_metrics(state_t, measured).as_dict()
                except ValueError as exc:
                    result['warnings'].append(f'{limb} smoothness: {exc}')
        # Pose evaluation: pair human reference with the nearest measured robot state
        # in time. Avoid pairing if temporal distance exceeds the configured tolerance.
        state_pose = [s for s in states if all(p is not None for p in (s.shoulder, s.elbow, s.wrist))]
        if refs and state_pose:
            pose_t = np.array([s.timestamp for s in state_pose])
            max_gap = float(config.get('maximum_pose_pair_gap_seconds', 0.15))
            human_angles, robot_angles, matched_t, pose_errors = [], [], [], []
            for ref in refs:
                index = int(np.argmin(abs(pose_t - ref.timestamp)))
                if abs(pose_t[index] - ref.timestamp) > max_gap:
                    continue
                state = state_pose[index]
                try:
                    human = make_arm_skeleton(ref.shoulder, ref.elbow, ref.wrist)
                    robot = make_arm_skeleton(state.shoulder, state.elbow, state.wrist)
                    metrics = pose_metrics(align_arm_pair(human, robot))
                    human_angles.append(metrics.human_elbow_angle_deg)
                    robot_angles.append(metrics.robot_elbow_angle_deg)
                    matched_t.append(ref.timestamp)
                    pose_errors.append(metrics)
                except ValueError:
                    continue
            if pose_errors:
                from evaluation.metrics.report import build_pose_report
                limb_result['pose'] = build_pose_report(pose_errors).as_dict()
                limb_result['pose_sample_count'] = len(pose_errors)
            else:
                result['warnings'].append(f'{limb}: no valid temporally matched pose pairs')
    with (output / 'metrics.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=True)
    from evaluation.pipeline_report import build_pipeline_report
    pipeline_report = build_pipeline_report(experiment, directory, output, config)
    if pipeline_report:
        print(f'Stage-labelled plots: {output / "plots"}')
        print(f'Stage-labelled metrics: {output / "pipeline_metrics.json"}')
        for warning in pipeline_report.get('warnings', []):
            print(f'  Model warning: {warning}')
    # Only report files written during this invocation, not leftovers from earlier runs.
    saved_metrics = sorted(
        p for p in output.glob('*.json')
        if p.is_file() and p.stat().st_mtime_ns >= run_started_ns
    )
    saved_plots = sorted(
        p for p in (output / 'plots').rglob('*.png')
        if p.is_file() and p.stat().st_mtime_ns >= run_started_ns
    ) if (output / 'plots').exists() else []
    print('\n' + '=' * 60)
    print('EVALUATION OUTPUT SUMMARY')
    print(f'Experiment: {directory.name}')
    print(f'Output:     {output.resolve()}')
    print(f'Metrics:    {len(saved_metrics)} file(s)')
    for path in saved_metrics:
        print(f'  [JSON] {path.relative_to(output)}')
    print(f'Plots:      {len(saved_plots)} file(s)')
    by_category = {}
    for path in saved_plots:
        category = path.parent.relative_to(output / 'plots')
        by_category.setdefault(str(category), []).append(path.name)
    for category, filenames in sorted(by_category.items()):
        print(f'  [{len(filenames):2d}] {category}/')
        for filename in filenames:
            print(f'       {filename}')
    if not saved_plots:
        print('  (No new plots were written during this run.)')
    print('=' * 60)
    print(f'Evaluation written to {output}')
    for limb, stats in result['limbs'].items():
        print(f'{limb}: {stats["counts"]}')
        if 'execution_sent_vs_measured' in stats:
            print(f'  sent→measured RMSE: {stats["execution_sent_vs_measured"]["rmse_rad"]:.5f} rad')
    return result


def main():
    parser = argparse.ArgumentParser(description='Evaluate a recorded Baxter experiment')
    parser.add_argument('--experiment', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=Path('config/evaluation.yaml'))
    args = parser.parse_args()
    with args.config.open(encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}
    evaluate(args.experiment, config)


if __name__ == '__main__':
    main()
