"""Risk-neutral GBM Monte Carlo: European, Asian, barrier, and LRM Greeks."""
from math import exp, log, pi, sqrt
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

SOBOL_REPLICATES = 16


class MCResult(NamedTuple):
    price: float
    stderr: float


def _summary(samples: np.ndarray) -> MCResult:
    if samples.ndim != 1 or len(samples) < 2:
        raise ValueError("at least two one-dimensional samples are required")
    return MCResult(float(samples.mean()),
                    float(samples.std(ddof=1) / sqrt(len(samples))))


def _control_variate(y, x, x_mean) -> np.ndarray:
    """y - beta (x - E[x]), with beta estimated from the same sample."""
    variance = np.var(x, ddof=1)
    if not np.isfinite(variance) or variance <= 0.0:
        return np.asarray(y, dtype=float)
    beta = np.cov(y, x, ddof=1)[0, 1] / variance
    return y - beta * (x - x_mean)


def _validate_gbm_inputs(S, K, T, r, sigma, q) -> None:
    if not all(np.isfinite(x) for x in (S, K, T, r, sigma, q)):
        raise ValueError("model parameters must be finite")
    if S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("Require S > 0, K > 0, T > 0, and sigma > 0")


def _validate_count(value, name: str, minimum: int = 1) -> None:
    if not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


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
    _validate_gbm_inputs(S, K, T, r, sigma, q)
    _validate_count(n, "n", 2)
    if method not in ("naive", "antithetic", "control", "sobol"):
        raise ValueError(f"unknown method: {method}")
    if method == "antithetic" and n % 2:
        raise ValueError("antithetic method requires an even n")
    if method == "sobol":
        replicate_size = n // SOBOL_REPLICATES
        if (n % SOBOL_REPLICATES or replicate_size < 2
                or replicate_size & (replicate_size - 1)):
            raise ValueError(f"Sobol n must be a multiple of {SOBOL_REPLICATES} with a power-of-two replicate size")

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
    raise AssertionError("validated method was not handled")


def geometric_asian_call(S, K, T, r, sigma, q=0.0, steps=50) -> float:
    """Closed form for a geometric average over dates iT/steps, i = 1..steps."""
    _validate_gbm_inputs(S, K, T, r, sigma, q)
    _validate_count(steps, "steps")
    mean = log(S) + (r - q - 0.5 * sigma**2) * T * (steps + 1) / (2 * steps)
    var = sigma**2 * T * (steps + 1) * (2 * steps + 1) / (6 * steps**2)
    d1 = (mean - log(K) + var) / sqrt(var)
    forward = exp(mean + 0.5 * var)
    return float(exp(-r * T) * (forward * ndtr(d1) - K * ndtr(d1 - sqrt(var))))


def asian_call(S, K, T, r, sigma, q=0.0, steps=50, n=100_000,
               method="control", seed=0) -> MCResult:
    """Arithmetic-average Asian call: "naive" or geometric control variate."""
    _validate_gbm_inputs(S, K, T, r, sigma, q)
    _validate_count(steps, "steps")
    _validate_count(n, "n", 2)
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


def down_and_out_call_exact(S: float, K: float, B: float, T: float, r: float,
                            sigma: float, q: float = 0.0) -> float:
    """Continuous Down-and-Out Call via the reflection principle (0 < B < S)."""
    _validate_gbm_inputs(S, K, T, r, sigma, q)
    if not (0.0 < B < S):
        raise ValueError("Require 0 < B < S")
    if not np.isfinite(B):
        raise ValueError("B must be finite")
    from .bsm import price as bsm_price
    gamma = 2.0 * (r - q) / (sigma**2) - 1.0
    if B <= K:
        return (bsm_price(S, K, T, r, sigma, q, "call")
                - (B / S) ** gamma * bsm_price(B**2 / S, K, T, r, sigma, q, "call"))
    vol = sigma * sqrt(T)
    x1 = (log(S / B) + (r - q + 0.5 * sigma**2) * T) / vol
    y1 = (log(B / S) + (r - q + 0.5 * sigma**2) * T) / vol
    barrier_ratio = B / S
    reflected_asset_scale = barrier_ratio ** (gamma + 2.0)
    reflected_strike_scale = barrier_ratio**gamma
    asset_leg = S * exp(-q * T) * (ndtr(x1) - reflected_asset_scale * ndtr(y1))
    strike_leg = K * exp(-r * T) * (ndtr(x1 - vol) - reflected_strike_scale * ndtr(y1 - vol))
    return float(asset_leg - strike_leg)


def down_and_out_call_mc(S: float, K: float, B: float, T: float, r: float,
                         sigma: float, q: float = 0.0, steps: int = 64,
                         n: int = 100_000, bridge: bool = False,
                         seed: int = 0) -> MCResult:
    """Discrete MC vs. Rao-Blackwellized Brownian Bridge survival probability."""
    _validate_gbm_inputs(S, K, T, r, sigma, q)
    _validate_count(steps, "steps")
    _validate_count(n, "n", 2)
    if not (0.0 < B < S):
        raise ValueError("Require 0 < B < S")
    if not np.isfinite(B):
        raise ValueError("B must be finite")
    rng = np.random.default_rng(seed)
    dt = T / steps
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * sqrt(dt)
    b = log(B)
    logS = np.full(n, log(S))
    surv = np.ones(n)
    denom = sigma**2 * dt
    for _ in range(steps):
        z = rng.standard_normal(n)
        logS_next = logS + drift + vol * z
        alive = logS_next > b
        if bridge:
            arg = (-2.0 * np.maximum(logS - b, 0.0)
                   * np.maximum(logS_next - b, 0.0) / denom)
            surv = np.where(alive, surv * (1.0 - np.exp(arg)), 0.0)
        else:
            surv = np.where(alive, surv, 0.0)
        logS = logS_next
    payoff = exp(-r * T) * np.maximum(np.exp(logS) - K, 0.0) * surv
    return _summary(payoff)


def digital_call_delta_exact(S: float, K: float, T: float, r: float,
                             sigma: float, q: float = 0.0) -> float:
    """Exact delta of a cash-or-nothing call paying 1 if S_T > K."""
    _validate_gbm_inputs(S, K, T, r, sigma, q)
    vol = sigma * sqrt(T)
    d2 = (log(S / K) + (r - q - 0.5 * sigma**2) * T) / vol
    pdf = exp(-0.5 * d2**2) / sqrt(2.0 * pi)
    return float(exp(-r * T) * pdf / (S * vol))


def digital_call_delta_mc(S: float, K: float, T: float, r: float, sigma: float,
                          q: float = 0.0, h: float = 0.5, n: int = 200_000,
                          seed: int = 0) -> dict[str, MCResult]:
    """Compare pathwise (biased 0), central bump-and-reprice, and LRM deltas."""
    _validate_gbm_inputs(S, K, T, r, sigma, q)
    _validate_count(n, "n", 2)
    if not np.isfinite(h) or h <= 0.0 or h >= S:
        raise ValueError("h must be finite and satisfy 0 < h < S")
    rng = np.random.default_rng(seed)
    vol = sigma * sqrt(T)
    z = rng.standard_normal(n)
    growth = np.exp((r - q - 0.5 * sigma**2) * T + vol * z)
    disc = exp(-r * T)
    ind = (S * growth > K).astype(float)
    ind_up = ((S + h) * growth > K).astype(float)
    ind_dn = ((S - h) * growth > K).astype(float)
    return {
        "pathwise": _summary(np.zeros(n)),
        "bump_central": _summary(disc * (ind_up - ind_dn) / (2.0 * h)),
        "lrm": _summary(disc * ind * z / (S * vol)),
    }
