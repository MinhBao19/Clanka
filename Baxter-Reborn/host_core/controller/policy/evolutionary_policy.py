"""Bounded CEM action-sequence MPC on a kinematic, collision-unchecked surrogate.

The first action is checked for immediate model-space improvement, matching
V9's live adapter safety gate. This is not a Gazebo dynamics rollout.
"""
from __future__ import annotations
from time import perf_counter
import numpy as np


def cem_action(cost_function, target, rotation, q, *, lower, upper,
               maximum_action_rad, horizon=3, population=24, iterations=5,
               sigma=0.035, action_penalty=0.02, seed=42, max_seconds=0.04,
               initial_sequence=None, require_first_step_improvement=True,
               maximum_cost_increase=0.0):
    q = np.asarray(q, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if q.shape != (7,) or target.shape != (3, 3) or not np.isfinite(q).all():
        raise ValueError('Invalid CEM initial state/target')
    if (not 0 < maximum_action_rad <= 0.1 or max_seconds <= 0 or population < 4 or
            horizon < 1 or iterations < 1 or sigma <= 0 or action_penalty < 0 or
            maximum_cost_increase < 0):
        raise ValueError('Invalid CEM budget/action bounds')
    start = perf_counter()
    rng = np.random.default_rng(seed)
    mu = np.zeros((horizon, 7), dtype=np.float64)
    if initial_sequence is not None:
        warm = np.asarray(initial_sequence, dtype=np.float64)
        if warm.shape != mu.shape or not np.isfinite(warm).all():
            raise ValueError('Invalid warm-start sequence')
        mu[:] = np.clip(warm, -maximum_action_rad, maximum_action_rad)
    std = np.full_like(mu, float(sigma))
    best = np.zeros_like(mu)
    # Holding still for H steps has exactly this cost. Previous V9 compared
    # a single-step baseline to multi-step candidate costs; this makes the
    # comparison explicit and consistent.
    baseline = float(cost_function.objective(q, target, q, rotation))
    best_cost = baseline
    evaluations, objective_calls, rejected_first = 0, 1, 0
    for _ in range(iterations):
        if perf_counter() - start >= max_seconds:
            break
        candidates = rng.normal(mu, std, size=(population, horizon, 7))
        candidates[0] = mu  # incumbent / shifted warm start
        candidates[1] = 0.0  # guaranteed hold baseline
        candidates = np.clip(candidates, -maximum_action_rad, maximum_action_rad)
        scored = []
        for sequence in candidates:
            if perf_counter() - start >= max_seconds:
                break
            state = q.copy()
            energy, total_cost = 0.0, 0.0
            feasible = True
            for index, step in enumerate(sequence):
                previous = state
                state = np.clip(previous + step, lower, upper)
                applied = state - previous
                step_cost = float(cost_function.objective(state, target, previous, rotation))
                objective_calls += 1
                if index == 0:
                    if require_first_step_improvement and step_cost >= baseline - 1e-7:
                        rejected_first += 1
                        feasible = False
                        break
                    if step_cost > baseline + maximum_cost_increase:
                        rejected_first += 1
                        feasible = False
                        break
                energy += float(np.dot(applied, applied))
                total_cost += step_cost
            evaluations += 1
            if not feasible:
                continue
            score = total_cost / horizon + action_penalty * energy
            scored.append((score, sequence.copy()))
            if score < best_cost:
                best_cost = score
                best = sequence.copy()
        if len(scored) < 2:
            break
        scored.sort(key=lambda row: row[0])
        elite = np.stack([seq for _, seq in scored[:max(2, population // 4)]])
        mu = elite.mean(axis=0)
        std = np.maximum(elite.std(axis=0), 0.003)
    return best[0].copy(), {
        'method': 'cem_kinematic_mpc', 'evaluations': evaluations,
        'objective_calls': objective_calls, 'rejected_first_actions': rejected_first,
        'rollout_cost': best_cost, 'initial_rollout_cost': baseline,
        'elapsed_seconds': perf_counter() - start,
        'warm_start_used': initial_sequence is not None,
        # Expose sequence to the stateful wrapper; it is never transmitted.
        'best_sequence': best.copy(),
    }


class EvolutionaryPolicy:
    def __init__(self, cost_function, model, settings):
        self.cost_function = cost_function
        self.model = model
        self.settings = settings
        self._counter = 0
        self.reset()

    def reset(self):
        self._previous_sequence = None
        self._previous_target = None
        self._previous_q = None
        self._previous_rotation = None

    def act(self, observation, target, rotation, q):
        del observation
        self._counter += 1
        s = self.settings
        target = np.asarray(target, dtype=float)
        q = np.asarray(q, dtype=float)
        warm = None
        if (s.evolutionary_warm_start and self._previous_sequence is not None and
                np.linalg.norm(target[2] - self._previous_target[2]) < 0.15 and
                np.linalg.norm(q - self._previous_q) < 0.3 and
                ((rotation is None and self._previous_rotation is None) or
                 (rotation is not None and self._previous_rotation is not None and
                  np.linalg.norm(np.asarray(rotation) - self._previous_rotation) < 0.6))):
            warm = np.vstack((self._previous_sequence[1:], np.zeros((1, 7))))
        action, meta = cem_action(
            self.cost_function, target, rotation, q,
            lower=self.model.lower_bounds, upper=self.model.upper_bounds,
            maximum_action_rad=s.maximum_action_rad,
            horizon=s.evolutionary_horizon, population=s.evolutionary_population,
            iterations=s.evolutionary_iterations, sigma=s.evolutionary_sigma,
            action_penalty=s.evolutionary_action_penalty,
            seed=s.evolutionary_seed + self._counter,
            max_seconds=s.maximum_policy_seconds,
            initial_sequence=warm,
            require_first_step_improvement=s.require_improvement,
            maximum_cost_increase=s.maximum_cost_increase)
        self._previous_sequence = meta.pop('best_sequence')
        self._previous_target = target.copy()
        self._previous_q = q.copy()
        self._previous_rotation = None if rotation is None else np.asarray(rotation).copy()
        return action, meta
