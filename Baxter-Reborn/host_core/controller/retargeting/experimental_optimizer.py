"""Optional experimental backend with the same result/safety interface as OCRA.

Worker-only P1->P2 solving. No direct robot commands, and no modification of
P3/P4 logic. Opt-in only, and intended for Gazebo until FK and collision
semantics are validated.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Mapping, Optional

import numpy as np
import yaml
from scipy.optimize import OptimizeResult

from controller.retargeting.ocra_optimizer import OCRAOptimizer
from controller.retargeting.optimization_result import build_optimization_result
from learning.experimental_ik import search
from learning.experimental_ik_nn import NeuralIK, model_fingerprint


@dataclass(frozen=True)
class ExperimentalSettings:
    backend: str
    max_evaluations: int
    max_seconds: float
    population: int
    sigma: float
    random_seed: int
    checkpoint_by_limb: Mapping[str, str]
    hybrid_refine_threshold_cost: float


def load_experimental_settings(path):
    path = Path(path).resolve()
    with path.open('r', encoding='utf-8') as stream:
        root = yaml.safe_load(stream)
    if not isinstance(root, dict) or root.get('schema_version') != '1.0':
        raise ValueError('Experimental config requires schema_version: "1.0"')
    allowed = {'cma_es', 'de', 'nn', 'hybrid'}
    backend = str(root.get('backend'))
    if backend not in allowed:
        raise ValueError('Experimental backend must be one of {}'.format(sorted(allowed)))
    e = root.get('evolution')
    n = root.get('neural')
    if not isinstance(e, dict) or not isinstance(n, dict):
        raise ValueError('Missing evolution/neural settings')
    checkpoints = n.get('checkpoints')
    if not isinstance(checkpoints, dict):
        raise ValueError('neural.checkpoints must be a limb -> path mapping')
    resolved = {limb: str((path.parent / filename).resolve())
                for limb, filename in checkpoints.items() if filename}
    settings = ExperimentalSettings(
        backend=backend, max_evaluations=int(e['max_evaluations']),
        max_seconds=float(e['max_seconds']), population=int(e['population']),
        sigma=float(e['sigma']), random_seed=int(e['random_seed']),
        checkpoint_by_limb=resolved,
        hybrid_refine_threshold_cost=float(n['hybrid_refine_threshold_cost']),
    )
    if settings.max_evaluations < settings.population + 1 or settings.population < 5:
        raise ValueError('Evolution budget must exceed population >= 5')
    if not (0 < settings.max_seconds <= 30 and 0 < settings.sigma <= 2):
        raise ValueError('Invalid evolution time budget or sigma')
    if not np.isfinite(settings.hybrid_refine_threshold_cost) or settings.hybrid_refine_threshold_cost < 0:
        raise ValueError('Invalid hybrid refinement threshold')
    if backend in ('nn', 'hybrid'):
        for limb in ('left', 'right'):
            if limb in checkpoints and not Path(resolved[limb]).is_file():
                raise FileNotFoundError(resolved[limb])
    return settings


class ExperimentalIKOptimizer(OCRAOptimizer):
    """Implements OCRAOptimizer's state/result contract with new search engines."""

    def __init__(self, config, robot_model, cost_function, settings):
        super().__init__(config, robot_model, cost_function)
        self.settings = settings
        self._measured_q = None
        self._neural = None
        if settings.backend in ('nn', 'hybrid'):
            checkpoint = settings.checkpoint_by_limb.get(self.limb)
            if checkpoint is None:
                raise ValueError('Missing neural checkpoint for {}'.format(self.limb))
            self._neural = NeuralIK(self.robot_model, checkpoint)

    def reset(self, joint_values=None):
        super().reset(joint_values)
        self._measured_q = None if joint_values is None else self.robot_model.clamp_joint_values(
            self.robot_model.as_joint_vector(joint_values))

    def set_measured_joint_state(self, joint_values):
        """Worker-only P4 seed; clear it if measured state is no longer fresh."""
        self._measured_q = (
            None if joint_values is None else self.robot_model.clamp_joint_values(
                self.robot_model.as_joint_vector(joint_values))
        )

    def solve_skeleton(self, human_skeleton, desired_hand_rotation=None,
                       source_timestamp=None, source_sequence_id=None):
        target = self._as_skeleton(human_skeleton)
        q_ref = (self._measured_q.copy() if self._measured_q is not None else
                 self._select_initial_guess())
        # For experimental search, measured P4 is the motion penalty reference.
        initial_breakdown = self.cost_function.evaluate(
            q_ref, target, q_ref, desired_hand_rotation)
        start = perf_counter()
        method = self.settings.backend
        candidate_q = q_ref.copy()
        nfev, generations = 0, 0
        status, message = 0, 'Experimental candidate generated'
        extra = {}
        try:
            if self._neural is not None:
                if model_fingerprint(self.robot_model) != self._neural.fingerprint:
                    raise ValueError('FK model changed after checkpoint validation')
                candidate_q = self._neural.predict(target, desired_hand_rotation, q_ref)
                nfev += 1
                nn_cost = self.cost_function.objective(candidate_q, target, q_ref, desired_hand_rotation)
                extra['nn_candidate_cost'] = float(nn_cost)
            if method in ('cma_es', 'de') or (
                method == 'hybrid' and extra['nn_candidate_cost'] > self.settings.hybrid_refine_threshold_cost
            ):
                seed_q = candidate_q if method == 'hybrid' else q_ref
                elapsed = perf_counter() - start
                remaining = self.settings.max_seconds - elapsed
                if remaining <= 0:
                    raise ValueError('Neural inference exhausted experimental time budget')
                result = search('cma_es' if method == 'hybrid' else method,
                                self.cost_function, target, seed_q,
                                desired_hand_rotation,
                                max_evaluations=self.settings.max_evaluations,
                                max_seconds=remaining, population=self.settings.population,
                                sigma=self.settings.sigma,
                                seed=self.settings.random_seed + int(source_sequence_id or 0))
                candidate_q = result.joint_values
                nfev += result.evaluations
                generations = result.generations
                extra['search_termination'] = result.termination
                extra['search_initial_cost'] = result.initial_cost
            # A search candidate must be no worse than the current measured state.
            # This is also an explicit no-motion fallback for poor NN proposals.
            candidate_cost = self.cost_function.objective(
                candidate_q, target, q_ref, desired_hand_rotation)
            if candidate_cost > initial_breakdown.total_cost:
                candidate_q = q_ref.copy()
                extra['reverted_to_measured_seed'] = True
            else:
                extra['reverted_to_measured_seed'] = False
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            candidate_q = q_ref.copy()
            status, message = -1, 'Experimental solve failed: {}'.format(exc)
        elapsed = perf_counter() - start
        # A completed budget-limited search still yields a usable best-so-far
        # candidate. Allow small Python evaluation overhead, but never bypass
        # the controller's independent wall-time acceptance threshold.
        candidate_valid = (status == 0 and
                           elapsed <= self.settings.max_seconds + 0.05)
        candidate_breakdown = self.cost_function.evaluate(
            candidate_q, target, q_ref, desired_hand_rotation)
        scipy_result = OptimizeResult(
            x=candidate_q, success=candidate_valid, status=status,
            message=message, nit=generations, nfev=nfev, njev=0,
        )
        accepted, reasons = self._accept_solution(
            scipy_result=scipy_result, elapsed_seconds=elapsed,
            initial_breakdown=initial_breakdown,
            candidate_breakdown=candidate_breakdown,
            candidate_q=candidate_q, previous_q=q_ref,
            candidate_valid=candidate_valid,
        )
        if accepted:
            output_q = candidate_q.copy()
            output_breakdown = candidate_breakdown
            self._previous_solution = output_q.copy()
            self._successful_solutions += 1
            self._consecutive_failures = 0
        else:
            output_q = self._fallback_joint_values()
            output_breakdown = self.cost_function.evaluate(
                output_q, target, q_ref, desired_hand_rotation)
            self._rejected_solutions += 1
            self._consecutive_failures += 1
            self._apply_failure_reset_if_required()
        metadata = self._build_metadata(
            scipy_result, reasons, candidate_q, output_q,
            candidate_breakdown, output_breakdown,
        )
        metadata.update(extra)
        metadata['backend'] = method
        metadata['measured_seed_used'] = self._measured_q is not None
        result = build_optimization_result(
            robot_joint_names=self.robot_model.joint_names,
            joint_values=output_q, success=candidate_valid,
            accepted=accepted, used_fallback=not accepted,
            status=status, message=self._build_result_message(scipy_result, reasons),
            iterations=generations, function_evaluations=nfev,
            gradient_evaluations=0, elapsed_seconds=elapsed,
            initial_cost=initial_breakdown.total_cost,
            breakdown=output_breakdown, source_timestamp=source_timestamp,
            source_sequence_id=source_sequence_id, optimizer_name=method,
            raw_metadata=metadata,
        )
        self._last_result = result
        return result
