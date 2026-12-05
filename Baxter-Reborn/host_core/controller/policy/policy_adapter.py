"""Independent pose-to-action policy plugged into the existing safe P2/P3 executor.

No OCRA solve, fallback, or optimisation state is accessed. This adapter
implements only the small result interface expected by ControllerPipeline.
It returns q_measured + bounded_delta as a *target*, never publishes UDP.
"""
from __future__ import annotations
from time import perf_counter
import numpy as np

from controller.policy.features import observation, estimated_velocity
from controller.policy.neural_policy import NeuralPolicy
from controller.policy.evolutionary_policy import EvolutionaryPolicy
from controller.retargeting.optimization_result import build_optimization_result


class PoseToActionAdapter:
    def __init__(self, config, robot_model, cost_function, settings):
        self.config = config
        self.robot_model = robot_model
        self.cost_function = cost_function
        self.settings = settings
        self.limb = robot_model.limb
        self._state_q = None
        self._state_velocity = np.zeros(7, dtype=np.float64)
        self._previous_timestamp = None
        self._previous_sequence = None
        self._previous_q = None
        self._last_result = None
        if settings.backend == 'neural':
            checkpoint = settings.checkpoints.get(self.limb)
            if not checkpoint:
                raise ValueError('Missing neural checkpoint for ' + self.limb)
            self.policy = NeuralPolicy(robot_model, checkpoint, settings.maximum_action_rad)
        elif settings.backend == 'evolutionary':
            self.policy = EvolutionaryPolicy(cost_function, robot_model, settings)
        else:
            raise ValueError('Unsupported independent policy: ' + str(settings.backend))

    def reset(self, joint_values=None):
        self._state_q = None
        self._previous_q = None
        self._previous_timestamp = None
        self._previous_sequence = None
        self._state_velocity = np.zeros(7, dtype=np.float64)
        self._last_result = None
        if hasattr(self.policy, 'reset'):
            self.policy.reset()
        if joint_values is not None:
            self.set_measured_joint_state(joint_values)

    def set_previous_solution(self, joint_values):
        # Compatibility with the measured-state synchronisation interface.
        # This does not substitute P2 for P4 and does not invoke OCRA.
        self.set_measured_joint_state(joint_values)

    def set_measured_joint_state(self, joint_values):
        self._state_q = self.robot_model.as_joint_vector(joint_values).copy()

    def set_measured_robot_state(self, state):
        if state is None:
            self._state_q = None
            return
        q = self.robot_model.as_joint_vector(state.joint_positions)
        if not np.isfinite(q).all():
            raise ValueError('Non-finite measured robot state')
        stamp = float(state.receive_timestamp)
        identity = (state.session_id, state.sequence_id)
        if identity != self._previous_sequence:
            if self._previous_sequence is not None and state.session_id != self._previous_sequence[0]:
                self._previous_q = None
                self._previous_timestamp = None
            self._state_velocity = estimated_velocity(self._previous_q, self._previous_timestamp, q, stamp)
            self._previous_q = q.copy()
            self._previous_timestamp = stamp
            self._previous_sequence = identity
        self._state_q = q.copy()

    def solve(self, human_arm, desired_hand_rotation=None):
        if human_arm.limb != self.limb:
            raise ValueError('Human target limb mismatch')
        if self._state_q is None:
            raise RuntimeError('Fresh measured P4 is required for independent policy')
        start = perf_counter()
        q = self._state_q.copy()
        target = np.asarray(human_arm.points[:3], dtype=np.float64)
        x = observation(target, desired_hand_rotation, q, self._state_velocity,
                        self.robot_model.lower_bounds, self.robot_model.upper_bounds)
        if self.settings.backend == 'neural':
            delta, meta = self.policy.act(x)
        else:
            delta, meta = self.policy.act(x, target, desired_hand_rotation, q)
        delta = np.asarray(delta, dtype=np.float64)
        if delta.shape != (7,) or not np.isfinite(delta).all():
            raise ValueError('Policy returned invalid joint action')
        if np.any(np.abs(delta) > self.settings.maximum_action_rad + 1e-6):
            raise ValueError('Policy action exceeds configured per-step limit')
        candidate = np.clip(q + delta, self.robot_model.lower_bounds, self.robot_model.upper_bounds)
        # Model-space validation is supplementary to the P3 measured-state
        # limiter. It does not establish collision freedom or Gazebo TF match.
        baseline = self.cost_function.evaluate(q, target, q, desired_hand_rotation)
        result = self.cost_function.evaluate(candidate, target, q, desired_hand_rotation)
        improvement = float(baseline.total_cost - result.total_cost)
        accepted = (result.total_cost <= baseline.total_cost + self.settings.maximum_cost_increase
                    and (not self.settings.require_improvement or improvement > 1e-7))
        self._last_result = build_optimization_result(
            robot_joint_names=tuple(self.config.joint_names(self.limb)),
            joint_values=candidate, success=accepted, accepted=accepted,
            used_fallback=False, status=0 if accepted else 1,
            message='policy_action_accepted' if accepted else 'policy_action_rejected_hold',
            iterations=1, function_evaluations=int(meta.get('objective_calls', meta.get('evaluations', 1))) + 2,
            gradient_evaluations=None, elapsed_seconds=perf_counter() - start,
            initial_cost=float(baseline.total_cost), breakdown=result,
            source_timestamp=human_arm.timestamp, source_sequence_id=human_arm.sequence_id,
            optimizer_name='pose_to_action_' + self.settings.backend,
            raw_metadata={'requested_delta_rad': delta.tolist(),
                          'applied_delta_rad': (candidate - q).tolist(),
                          'measured_q': q.tolist(),
                          'measured_velocity': self._state_velocity.tolist(),
                          'model_cost_improvement': improvement,
                          'policy': meta},
        )
        return self._last_result

    @property
    def last_result(self):
        return self._last_result
