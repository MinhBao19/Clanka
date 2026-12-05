"""Per-limb measured-state trajectory limiting.

This initial refactor preserves the existing fixed-per-update limit. It is NOT
an acceleration limiter or a time-based velocity limiter. Those can be added
and tested independently after establishing baseline equivalence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class TrajectoryDecision:
    command: Optional[Dict[str, float]]
    status: str  # passed, clamped, rejected, missing_state, unbounded
    maximum_requested_step: Optional[float]


class MeasuredStateTrajectoryGenerator:
    """Owns command-limiting state independently for each Baxter limb."""

    def __init__(self, maximum_step, clamp: bool, require_state: bool):
        self.maximum_step = np.asarray(maximum_step, dtype=np.float64).copy()
        if self.maximum_step.ndim != 1 or not np.all(np.isfinite(self.maximum_step)) or np.any(self.maximum_step <= 0):
            raise ValueError('maximum_step must be a finite positive joint vector')
        self.clamp = bool(clamp)
        self.require_state = bool(require_state)
        self.last_decision: Dict[str, TrajectoryDecision] = {}
        self.last_command: Dict[str, Dict[str, float]] = {}
        # Desired P2 targets. Never overwrite these with a limited P3 command.
        self._targets: Dict[str, Dict[str, float]] = {}

    def reset(self, limb: Optional[str] = None):
        if limb is None:
            self.last_decision.clear()
            self.last_command.clear()
            self._targets.clear()
        else:
            self.last_decision.pop(limb, None)
            self.last_command.pop(limb, None)
            self._targets.pop(limb, None)

    def set_target(self, limb: str, joint_positions: Mapping[str, float], robot_model) -> None:
        """Retain an accepted OCRA P2 without modifying it to match P3."""
        target = np.asarray(robot_model.joint_dict_to_vector(joint_positions), dtype=np.float64)
        if target.shape != self.maximum_step.shape or not np.all(np.isfinite(target)):
            raise ValueError(f'{limb} P2 target must be a finite joint vector')
        bounded = np.asarray(robot_model.clamp_joint_values(target), dtype=np.float64)
        if not np.allclose(bounded, target, atol=1e-8, rtol=0.0):
            raise ValueError(f'{limb} P2 target violates joint position limits')
        self._targets[limb] = robot_model.joint_vector_to_dict(target)

    def clear_target(self, limb: str) -> None:
        self._targets.pop(limb, None)

    def target(self, limb: str) -> Optional[Dict[str, float]]:
        target = self._targets.get(limb)
        return None if target is None else dict(target)

    def has_target(self, limb: str) -> bool:
        return limb in self._targets

    def generate(self, limb: str, joint_positions: Mapping[str, float], measured_state, robot_model, joint_names) -> TrajectoryDecision:
        if measured_state is None:
            if self.require_state:
                decision = TrajectoryDecision(None, 'missing_state', None)
            else:
                command = {name: float(joint_positions[name]) for name in joint_names}
                decision = TrajectoryDecision(command, 'unbounded', None)
            return self._save(limb, decision)

        target = np.asarray(robot_model.joint_dict_to_vector(joint_positions), dtype=np.float64)
        measured = np.asarray(measured_state.joint_positions, dtype=np.float64)
        if target.shape != measured.shape or target.shape != self.maximum_step.shape:
            raise ValueError(f'{limb} measured/target/limit joint vector shape mismatch')
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(measured)):
            return self._save(limb, TrajectoryDecision(None, 'rejected', None))

        delta = target - measured
        max_delta = float(np.max(np.abs(delta)))
        if not np.any(np.abs(delta) > self.maximum_step):
            decision = TrajectoryDecision(robot_model.joint_vector_to_dict(target), 'passed', max_delta)
        elif not self.clamp:
            decision = TrajectoryDecision(None, 'rejected', max_delta)
        else:
            limited = measured + np.clip(delta, -self.maximum_step, self.maximum_step)
            limited = robot_model.clamp_joint_values(limited)
            decision = TrajectoryDecision(robot_model.joint_vector_to_dict(limited), 'clamped', max_delta)
        return self._save(limb, decision)

    def _save(self, limb: str, decision: TrajectoryDecision) -> TrajectoryDecision:
        self.last_decision[limb] = decision
        if decision.command is not None:
            self.last_command[limb] = dict(decision.command)
        return decision
