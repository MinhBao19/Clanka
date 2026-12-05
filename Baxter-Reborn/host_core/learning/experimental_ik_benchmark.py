"""Compare OCRA, CMA-ES, differential evolution, neural IK and hybrid offline.

Examples (from host_core):
  python -m learning.experimental_ik_benchmark --config config/controller.yaml \\
    --settings config/experimental_ik.yaml --limb left --cases 10 \\
    --methods ocra,cma_es,de --output data/learning/benchmark_left.json

For nn/hybrid, first train limb-specific checkpoints. Each solver receives the
same FK-derived target and current joint reference; P3/P4 and collisions are
NOT simulated. Per-case solve time and pose/fitness errors are reported.
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers
from controller.retargeting.experimental_optimizer import (
    ExperimentalIKOptimizer, load_experimental_settings,
)
from learning.experimental_ik_dataset import generate
from learning.experimental_ik_nn import model_fingerprint


def load_recorded_targets(experiment, limb, cases):
    """Sample recorded P1 and match each with the latest preceding measured P4."""
    root = Path(experiment)
    inputs, states = [], []
    for line in (root / 'controller_input.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        if row.get('limb') != limb or not row.get('valid', False):
            continue
        target = row.get('target') or {}
        if not all(key in target for key in ('shoulder', 'elbow', 'wrist', 'hand_orientation')):
            continue
        chain = np.asarray([target['shoulder'], target['elbow'], target['wrist']], dtype=float)
        rotation = np.asarray(target['hand_orientation'], dtype=float)
        if chain.shape == (3, 3) and rotation.shape == (3, 3) and np.isfinite(chain).all() and np.isfinite(rotation).all():
            inputs.append((float(row['timestamp']), chain, rotation))
    for line in (root / 'robot_state.jsonl').open(encoding='utf-8'):
        row = json.loads(line)
        packet = row.get('packet') or {}
        if packet.get('limb') != limb:
            continue
        q = np.asarray(packet.get('joint_positions'), dtype=float)
        if q.shape == (7,) and np.isfinite(q).all():
            states.append((float(row['timestamp']), q))
    if not inputs or not states:
        raise ValueError('No valid recorded controller inputs / robot states for {}'.format(limb))
    states.sort(key=lambda item: item[0])
    times = [t for t, _ in states]
    # Evenly spaced over the demonstration, not adjacent highly correlated frames.
    selection = np.unique(np.linspace(0, len(inputs) - 1, min(cases, len(inputs)), dtype=int))
    samples = []
    for index in selection:
        timestamp, target, rotation = inputs[index]
        state_index = bisect.bisect_right(times, timestamp) - 1
        if state_index < 0 or timestamp - times[state_index] > 0.5:
            continue  # no sufficiently recent P4
        samples.append((target, rotation, states[state_index][1]))
    if not samples:
        raise ValueError('No P1 inputs have a P4 state within 0.5 seconds')
    return samples


def benchmark(config, settings, limb, cases=10, methods=('ocra', 'cma_es', 'de'),
              seed=101, experiment=None):
    if cases < 1:
        raise ValueError('cases must be positive')
    _, base = build_limb_controllers(config)
    baseline = base[limb]
    model = baseline.robot_model
    cost = baseline.cost_function
    data = None if experiment else generate(model, samples=max(cases, 10), seed=seed)
    if experiment:
        samples = [(target, rotation, q_ref, None) for target, rotation, q_ref
                   in load_recorded_targets(experiment, limb, cases)]
    else:
        samples = []
        for i in range(cases):
            q_goal = data['q_goal'][i].astype(np.float64)
            fk_goal = model.forward_kinematics(q_goal)
            samples.append((fk_goal.reduced_skeleton[:3], fk_goal.end_effector_rotation,
                            data['q_reference'][i].astype(np.float64), q_goal))
    rows = []
    for index, (target, rotation, q_ref, q_goal) in enumerate(samples):
        for method in methods:
            if method == 'ocra':
                solver = baseline
            else:
                from dataclasses import replace
                solver = ExperimentalIKOptimizer(
                    config, model, cost, replace(settings, backend=method))
                solver.set_measured_joint_state(q_ref)
            solver.reset(q_ref)
            if method != 'ocra':
                solver.set_measured_joint_state(q_ref)
            start = perf_counter()
            result = solver.solve_skeleton(
                target, rotation, source_sequence_id=index, source_timestamp=float(index))
            duration = perf_counter() - start
            fk_result = model.forward_kinematics(result.joint_values)
            wrist_error = float(np.linalg.norm(
                fk_result.reduced_skeleton[2] - (target[2] - target[0])))
            r = rotation @ fk_result.end_effector_rotation.T
            angular = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
            rows.append({
                'case': index, 'limb': limb, 'method': method,
                'accepted': bool(result.accepted), 'used_fallback': bool(result.used_fallback),
                'total_cost': float(result.final_cost),
                'skeleton_error': float(result.skeleton_error),
                'wrist_error_m_model': wrist_error,
                'orientation_error_deg_model': angular,
                'joint_rmse_to_generator_rad': (
                    None if q_goal is None else float(np.sqrt(np.mean((result.joint_values - q_goal) ** 2)))
                ),
                'solve_seconds': duration, 'evaluations': int(result.function_evaluations),
            })
    summary = {}
    for method in methods:
        selected = [row for row in rows if row['method'] == method]
        summary[method] = {
            'cases': len(selected),
            'accepted_fraction': sum(r['accepted'] for r in selected) / len(selected),
            'mean_cost': float(np.mean([r['total_cost'] for r in selected])),
            'mean_model_wrist_error_m': float(np.mean([r['wrist_error_m_model'] for r in selected])),
            'mean_model_orientation_error_deg': float(np.mean([r['orientation_error_deg_model'] for r in selected])),
            'median_solve_seconds': float(np.median([r['solve_seconds'] for r in selected])),
        }
    return {'schema': 'experimental_ik_benchmark_v1', 'limb': limb, 'seed': seed,
            'source': str(experiment) if experiment else 'synthetic_fk',
            'model_fingerprint': model_fingerprint(model), 'summary': summary,
            'rows': rows,
            'limitations': ['Synthetic FK only; no collisions, real-world task success or P3/P4 dynamics',
                            'Joint RMSE to generator is not a unique-IK accuracy measure',
                            'Custom FK wrist semantic mismatch vs Gazebo TF remains unresolved']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--settings', default='config/experimental_ik.yaml')
    p.add_argument('--limb', choices=('left', 'right'), required=True)
    p.add_argument('--cases', type=int, default=10)
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--methods', default='ocra,cma_es,de')
    p.add_argument('--output', required=True)
    p.add_argument('--experiment', default=None,
                   help='Optional existing experiment directory for recorded P1/P4 replay.')
    args = p.parse_args()
    config = load_controller_config(args.config)
    settings = load_experimental_settings(args.settings)
    methods = tuple(s.strip() for s in args.methods.split(',') if s.strip())
    if not methods or any(m not in ('ocra', 'cma_es', 'de', 'nn', 'hybrid') for m in methods):
        raise ValueError('Unknown benchmark method')
    report = benchmark(config, settings, args.limb, args.cases, methods, args.seed,
                       experiment=args.experiment)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary'], indent=2))
    print('Saved {}'.format(output))


if __name__ == '__main__':
    main()
