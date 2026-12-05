"""Experimental bounded evolutionary IK and learned retargeting (host-side).

No candidate is ever transmitted to Baxter.  All searches evaluate the same
RetargetingCost used by OCRA against BaxterArmModel FK.  Only a *completed*
accepted solution can pass into the existing P2 -> P3 safety pipeline.

IMPORTANT: joint bounds do not imply collision freedom, and the custom FK wrist
semantic point has a known ~0.116 m mismatch with the measured Gazebo TF point.
Use in offline experiments / Gazebo only until those issues are resolved.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import numpy as np
from scipy.optimize import differential_evolution


@dataclass(frozen=True)
class SearchResult:
    joint_values: np.ndarray
    cost: float
    initial_cost: float
    evaluations: int
    generations: int
    elapsed_seconds: float
    method: str
    termination: str


class _BudgetExhausted(Exception):
    pass


class BoundedFitness:
    """Strict evaluation and wall-time budget; always retain the best seed."""

    def __init__(self, cost_function, target, previous_q, rotation, lower, upper,
                 seed, max_evaluations: int, max_seconds: float):
        self.cost_function = cost_function
        self.target = np.asarray(target, dtype=np.float64)
        self.previous_q = np.asarray(previous_q, dtype=np.float64)
        self.rotation = rotation
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.max_evaluations = int(max_evaluations)
        self.max_seconds = float(max_seconds)
        if self.max_evaluations < 1 or not np.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError('Search requires positive evaluation and time budgets')
        self.start = perf_counter()
        self.evaluations = 0
        self.best_q = np.clip(np.asarray(seed, dtype=np.float64), self.lower, self.upper)
        self.best_cost = float('inf')
        self.initial_cost = self.evaluate(self.best_q)

    def evaluate(self, q):
        if self.evaluations >= self.max_evaluations or perf_counter() - self.start >= self.max_seconds:
            raise _BudgetExhausted()
        q = np.asarray(q, dtype=np.float64)
        if q.shape != self.lower.shape or not np.isfinite(q).all():
            return 1e12
        q = np.clip(q, self.lower, self.upper)
        self.evaluations += 1
        try:
            value = float(self.cost_function.objective(
                q, self.target, self.previous_q, self.rotation))
        except (ValueError, FloatingPointError):
            value = 1e12
        if not np.isfinite(value):
            value = 1e12
        if value < self.best_cost:
            self.best_cost = value
            self.best_q = q.copy()
        return value

    def result(self, method, generations, termination):
        return SearchResult(self.best_q.copy(), self.best_cost, self.initial_cost,
                            self.evaluations, generations, perf_counter() - self.start,
                            method, termination)


def _validate_search(model, initial_q, max_evaluations, max_seconds):
    q = model.clamp_joint_values(model.as_joint_vector(initial_q))
    if int(max_evaluations) < 2 or not np.isfinite(float(max_seconds)) or float(max_seconds) <= 0:
        raise ValueError('max_evaluations >= 2 and max_seconds > 0 are required')
    return q


def cma_es(cost_function, target, initial_q, rotation=None, *, max_evaluations=180,
           max_seconds=1.0, population=12, sigma=0.22, seed=42):
    """Full-covariance CMA-ES with box projection and strict best-so-far budget.

    Coordinates are normalised by joint ranges.  The covariance and evolution
    paths follow standard CMA-ES rank-one/rank-mu adaptation.  Clipping samples
    at joint bounds is an approximation, appropriate for this baseline only.
    """
    model = cost_function.robot_model
    q0 = _validate_search(model, initial_q, max_evaluations, max_seconds)
    lower, upper = model.lower_bounds, model.upper_bounds
    fitness = BoundedFitness(cost_function, target, q0, rotation, lower, upper,
                             q0, max_evaluations, max_seconds)
    n = q0.size
    lam = int(population)
    if lam < 4 or sigma <= 0 or not np.isfinite(sigma):
        raise ValueError('CMA-ES requires population >= 4 and positive sigma')
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mueff = 1.0 / np.sum(weights ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    rng = np.random.default_rng(seed)
    span = upper - lower
    mean = (q0 - lower) / span
    cov = np.eye(n)
    pc, ps = np.zeros(n), np.zeros(n)
    generations, termination = 0, 'budget'
    try:
        while True:
            # Symmetric positive covariance decomposition.
            eig, basis = np.linalg.eigh(0.5 * (cov + cov.T))
            eig = np.maximum(eig, 1e-12)
            sqrt_c = (basis * np.sqrt(eig)) @ basis.T
            inv_sqrt_c = (basis * (1 / np.sqrt(eig))) @ basis.T
            samples = []
            for _ in range(lam):
                z = rng.standard_normal(n)
                x = np.clip(mean + sigma * (sqrt_c @ z), 0.0, 1.0)
                value = fitness.evaluate(lower + span * x)
                samples.append((value, x))
            samples.sort(key=lambda item: item[0])
            old_mean = mean.copy()
            mean = np.sum([weights[i] * samples[i][1] for i in range(mu)], axis=0)
            y = (mean - old_mean) / max(sigma, 1e-12)
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (inv_sqrt_c @ y)
            norm_ps = np.linalg.norm(ps)
            hsig = norm_ps / np.sqrt(1 - (1 - cs) ** (2 * (generations + 1))) / chi < (1.4 + 2 / (n + 1))
            pc = (1 - cc) * pc + (np.sqrt(cc * (2 - cc) * mueff) * y if hsig else 0.0)
            rank_mu = np.zeros((n, n))
            for i in range(mu):
                yi = (samples[i][1] - old_mean) / max(sigma, 1e-12)
                rank_mu += weights[i] * np.outer(yi, yi)
            cov = ((1 - c1 - cmu) * cov +
                   c1 * (np.outer(pc, pc) + (0 if hsig else cc * (2 - cc) * cov)) +
                   cmu * rank_mu)
            sigma = float(np.clip(sigma * np.exp((cs / damps) * (norm_ps / chi - 1)), 1e-5, 2.0))
            generations += 1
    except _BudgetExhausted:
        pass
    return fitness.result('cma_es', generations, termination)


def differential_evolution_ik(cost_function, target, initial_q, rotation=None, *,
                              max_evaluations=180, max_seconds=1.0,
                              population=12, sigma=0.22, seed=42):
    """Bounded SciPy differential evolution; partial generations are retained."""
    model = cost_function.robot_model
    q0 = _validate_search(model, initial_q, max_evaluations, max_seconds)
    lower, upper = model.lower_bounds, model.upper_bounds
    fitness = BoundedFitness(cost_function, target, q0, rotation, lower, upper,
                             q0, max_evaluations, max_seconds)
    n = q0.size
    lam = max(5, int(population))
    if max_evaluations < lam + 1:
        raise ValueError('DE evaluation budget must exceed population size')
    rng = np.random.default_rng(seed)
    # Keep the initial state as an actual member of the first generation.
    initial_pop = rng.uniform(lower, upper, size=(lam, n))
    initial_pop[0] = q0
    generations = 0

    def callback(_x, convergence=None):
        nonlocal generations
        generations += 1
        return False

    try:
        differential_evolution(
            fitness.evaluate, list(zip(lower, upper)), init=initial_pop,
            maxiter=max(1, int(max_evaluations // lam)),
            popsize=1, polish=False, seed=seed, callback=callback,
            updating='immediate', workers=1, atol=0, tol=0,
        )
    except _BudgetExhausted:
        pass
    return fitness.result('de', generations, 'budget_or_convergence')


def search(method, cost_function, target, initial_q, rotation=None, **kwargs):
    if method == 'cma_es':
        return cma_es(cost_function, target, initial_q, rotation, **kwargs)
    if method == 'de':
        return differential_evolution_ik(cost_function, target, initial_q, rotation, **kwargs)
    raise ValueError('Unsupported evolutionary method: {}'.format(method))
