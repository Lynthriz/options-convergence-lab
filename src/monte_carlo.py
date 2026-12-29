"""Risk-neutral GBM Monte Carlo: European and arithmetic Asian calls."""
from math import exp, log, sqrt
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

SOBOL_REPLICATES = 16


class MCResult(NamedTuple):
    price: float
    stderr: float


def _summary(samples: np.ndarray) -> MCResult:
    return MCResult(float(samples.mean()),
                    float(samples.std(ddof=1) / sqrt(len(samples))))


def _control_variate(y, x, x_mean) -> np.ndarray:
    """y - beta (x - E[x]), with beta estimated from the same sample."""
    cov = np.cov(y, x)
    return y - cov[0, 1] / cov[1, 1] * (x - x_mean)


def sobol_normals(n: int, seed: int) -> np.ndarray:
    """n scrambled Sobol points mapped to standard normals (n a power of 2)."""
    if n < 2 or n & (n - 1):
        raise ValueError("Sobol sample size must be a power of 2")
    sampler = qmc.Sobol(d=1, scramble=True, seed=np.random.default_rng(seed))
    u = sampler.random_base2(n.bit_length() - 1)[:, 0]
    return ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def european_call(S, K, T, r, sigma, q=0.0, n=2**16, method="naive",
                  seed=0) -> MCResult:
    """n is the total number of payoff evaluations for every method."""
    def terminal(z):
        return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * sqrt(T) * z)

    def payoff(z):
        return exp(-r * T) * np.maximum(terminal(z) - K, 0.0)

    rng = np.random.default_rng(seed)
    if method == "naive":
        return _summary(payoff(rng.standard_normal(n)))
    if method == "antithetic":
        z = rng.standard_normal(n // 2)
        return _summary(0.5 * (payoff(z) + payoff(-z)))
    if method == "control":  # control: the discounted stock price
        z = rng.standard_normal(n)
        stock = exp(-r * T) * terminal(z)
        return _summary(_control_variate(payoff(z), stock, S * exp(-q * T)))
    if method == "sobol":  # error bar from independent scrambles
        means = np.array([
            payoff(sobol_normals(n // SOBOL_REPLICATES, s)).mean()
            for s in rng.integers(0, 2**31, SOBOL_REPLICATES)])
        return _summary(means)
    raise ValueError(f"unknown method: {method}")


def geometric_asian_call(S, K, T, r, sigma, q=0.0, steps=50) -> float:
    """Closed form for a geometric average over dates iT/steps, i = 1..steps."""
    mean = log(S) + (r - q - 0.5 * sigma**2) * T * (steps + 1) / (2 * steps)
    var = sigma**2 * T * (steps + 1) * (2 * steps + 1) / (6 * steps**2)
    d1 = (mean - log(K) + var) / sqrt(var)
    forward = exp(mean + 0.5 * var)
    return float(exp(-r * T) * (forward * ndtr(d1) - K * ndtr(d1 - sqrt(var))))


def asian_call(S, K, T, r, sigma, q=0.0, steps=50, n=100_000,
               method="control", seed=0) -> MCResult:
    """Arithmetic-average Asian call: "naive" or geometric control variate."""
    if method not in ("naive", "control"):
        raise ValueError(f"unknown method: {method}")
    rng = np.random.default_rng(seed)
    dt = T / steps
    increments = ((r - q - 0.5 * sigma**2) * dt
                  + sigma * sqrt(dt) * rng.standard_normal((n, steps)))
    logs = log(S) + np.cumsum(increments, axis=1)
    disc = exp(-r * T)
    arithmetic = disc * np.maximum(np.exp(logs).mean(axis=1) - K, 0.0)
    if method == "naive":
        return _summary(arithmetic)
    geometric = disc * np.maximum(np.exp(logs.mean(axis=1)) - K, 0.0)
    exact = geometric_asian_call(S, K, T, r, sigma, q, steps)
    return _summary(_control_variate(arithmetic, geometric, exact))
