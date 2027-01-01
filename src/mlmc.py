"""Coupled multilevel Monte Carlo estimators for arithmetic Asian options."""
from math import exp, log, sqrt
from typing import NamedTuple

import numpy as np


class MLMCResult(NamedTuple):
    price: float
    stderr: float
    level_counts: tuple[int, ...]
    steps_evaluated: int
    finest_steps: int
    pilot_samples_per_level: int
    finest_correction_mean: float


def _level_correction(S, K, T, r, q, sigma, fine_steps, samples, rng, level):
    dt = T / fine_steps
    z = rng.standard_normal((samples, fine_steps))
    fine_log_spot = log(S) + np.cumsum(
        (r - q - 0.5 * sigma**2) * dt + sigma * sqrt(dt) * z, axis=1
    )
    discount = exp(-r * T)
    fine_payoff = discount * np.maximum(np.exp(fine_log_spot).mean(axis=1) - K, 0.0)
    if level == 0:
        return fine_payoff

    coarse_increments = z.reshape(samples, fine_steps // 2, 2).sum(axis=2)
    coarse_log_spot = log(S) + np.cumsum(
        (r - q - 0.5 * sigma**2) * (2.0 * dt)
        + sigma * sqrt(dt) * coarse_increments,
        axis=1,
    )
    coarse_payoff = discount * np.maximum(np.exp(coarse_log_spot).mean(axis=1) - K, 0.0)
    return fine_payoff - coarse_payoff


def mlmc_asian_call(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    *,
    base_steps: int = 2,
    levels: int = 5,
    n0: int = 16_384,
    seed: int = 0,
) -> MLMCResult:
    """Estimate a discretely monitored Asian call with coupled MLMC levels.

    A small pilot estimates each correction variance. Production samples are
    allocated approximately in proportion to ``sqrt(V_l / C_l)`` to minimize
    variance for a fixed path-step budget corresponding to ``n0`` level-zero
    paths at every refinement scale. Fine and coarse payoffs share Brownian
    increments. ``level_counts`` reports production counts; the pilot count is
    reported separately. The standard error combines independent level-
    correction variances. ``finest_correction_mean`` is a pilot bias diagnostic,
    not added to the price estimate.
    """
    if not all(np.isfinite(x) for x in (S, K, T, r, q, sigma)):
        raise ValueError("model parameters must be finite")
    if S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("Require S > 0, K > 0, T > 0, and sigma > 0")
    if not isinstance(base_steps, (int, np.integer)) or base_steps < 1:
        raise ValueError("base_steps must be a positive integer")
    if not isinstance(levels, (int, np.integer)) or not 1 <= levels <= 12:
        raise ValueError("levels must be an integer from 1 through 12")
    if not isinstance(n0, (int, np.integer)) or n0 < 2:
        raise ValueError("n0 must be an integer >= 2")

    rng = np.random.default_rng(seed)
    fine_steps_by_level = [base_steps * (2**level) for level in range(levels)]
    costs = np.array([
        steps + (steps // 2 if level > 0 else 0)
        for level, steps in enumerate(fine_steps_by_level)
    ], dtype=float)
    pilot_samples = min(256, max(32, int(n0 // (4 * levels))))
    pilot = [
        _level_correction(S, K, T, r, q, sigma, fine_steps, pilot_samples, rng, level)
        for level, fine_steps in enumerate(fine_steps_by_level)
    ]
    pilot_variance = np.array([
        max(float(values.var(ddof=1)), 1e-16) for values in pilot
    ])

    baseline_counts = np.array([
        max(2, int(np.ceil(n0 / (2**level)))) for level in range(levels)
    ], dtype=int)
    target_work = float(np.dot(baseline_counts, costs))
    pilot_work = float(pilot_samples * np.sum(costs))
    minimum_production_work = float(2.0 * np.sum(costs))
    production_budget = max(target_work - pilot_work, minimum_production_work)
    allocation_weight = np.sqrt(pilot_variance / costs)
    denominator = float(np.sum(allocation_weight * costs))
    counts = np.maximum(
        2,
        np.floor(production_budget * allocation_weight / denominator).astype(int),
    )

    production = [
        _level_correction(S, K, T, r, q, sigma, fine_steps, int(samples), rng, level)
        for level, (fine_steps, samples) in enumerate(zip(fine_steps_by_level, counts))
    ]
    estimates = [float(values.mean()) for values in production]
    variances = [float(values.var(ddof=1) / values.size) for values in production]
    work = int(round(pilot_work + np.dot(counts, costs)))
    return MLMCResult(
        price=float(np.sum(estimates)),
        stderr=float(sqrt(np.sum(variances))),
        level_counts=tuple(int(count) for count in counts),
        steps_evaluated=work,
        finest_steps=fine_steps_by_level[-1],
        pilot_samples_per_level=pilot_samples,
        finest_correction_mean=float(pilot[-1].mean()),
    )
