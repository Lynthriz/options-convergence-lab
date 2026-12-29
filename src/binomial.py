"""Cox-Ross-Rubinstein and Leisen-Reimer binomial trees."""
from math import exp, log, sqrt
from typing import NamedTuple

import numpy as np


class TreeResult(NamedTuple):
    price: float
    times: np.ndarray     # t_i for i = 0..N-1
    boundary: np.ndarray  # American put S*(t_i); NaN if no node exercises


def _validate_tree_inputs(S, K, T, r, sigma, N, q, *, allow_zero_spot: bool) -> None:
    if not all(np.isfinite(x) for x in (S, K, T, r, sigma, q)):
        raise ValueError("tree parameters must be finite")
    spot_invalid = S < 0.0 if allow_zero_spot else S <= 0.0
    if spot_invalid or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        relation = "S >= 0" if allow_zero_spot else "S > 0"
        raise ValueError(f"Require {relation}, K > 0, T > 0, and sigma > 0")
    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N must be a positive integer")


def crr(S: float, K: float, T: float, r: float, sigma: float, N: int,
        q: float = 0.0, kind: str = "put", american: bool = False) -> TreeResult:
    """Price by backward induction on an N-step recombining tree."""
    _validate_tree_inputs(S, K, T, r, sigma, N, q, allow_zero_spot=True)
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    dt = T / N
    u = exp(sigma * sqrt(dt))
    d = 1 / u
    p = (exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("risk-neutral probability outside (0, 1); increase N")
    disc = exp(-r * dt)
    w = 1 if kind == "call" else -1

    def stock(i: int) -> np.ndarray:
        return S * u ** (2.0 * np.arange(i + 1) - i)

    value = np.maximum(w * (stock(N) - K), 0.0)
    boundary = np.full(N, np.nan)
    for i in range(N - 1, -1, -1):
        value = disc * (p * value[1:] + (1 - p) * value[:-1])
        if american:
            nodes = stock(i)
            payoff = np.maximum(w * (nodes - K), 0.0)
            exercise = payoff > value
            if kind == "put" and exercise.any():
                boundary[i] = nodes[exercise].max()
            value = np.maximum(value, payoff)
    return TreeResult(float(value[0]), dt * np.arange(N), boundary)


def crr_averaged(S: float, K: float, T: float, r: float, sigma: float, N: int,
                 q: float = 0.0, kind: str = "call", american: bool = False) -> float:
    """Average N- and (N+1)-step CRR trees to damp odd/even oscillations."""
    p1 = crr(S, K, T, r, sigma, N, q, kind, american).price
    p2 = crr(S, K, T, r, sigma, N + 1, q, kind, american).price
    return 0.5 * (p1 + p2)


def _peizer_pratt(z: float, n: int) -> float:
    s = 1.0 if z > 0 else (-1.0 if z < 0 else 0.0)
    term = (z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))) ** 2 * (n + 1.0 / 6.0)
    return 0.5 + 0.5 * s * sqrt(max(1.0 - exp(-term), 0.0))


def leisen_reimer(S: float, K: float, T: float, r: float, sigma: float, N: int,
                  q: float = 0.0, kind: str = "call", american: bool = False) -> float:
    """Leisen-Reimer binomial tree (forces odd N) with Peizer-Pratt method 2."""
    _validate_tree_inputs(S, K, T, r, sigma, N, q, allow_zero_spot=False)
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    n = N if N % 2 == 1 else N + 1
    dt = T / n
    d1 = (log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    p = _peizer_pratt(d2, n)
    p_prime = _peizer_pratt(d1, n)
    if not (0.0 < p < 1.0 and 0.0 < p_prime < 1.0):
        raise ValueError("Peizer-Pratt probability outside (0, 1)")
    growth = exp((r - q) * dt)
    u = growth * p_prime / p
    d = (growth - p * u) / (1.0 - p)
    disc = exp(-r * dt)
    w = 1 if kind == "call" else -1
    nodes = S * (u ** np.arange(n + 1)) * (d ** np.arange(n, -1, -1))
    value = np.maximum(w * (nodes - K), 0.0)
    for i in range(n - 1, -1, -1):
        value = disc * (p * value[1:] + (1.0 - p) * value[:-1])
        if american:
            cur = S * (u ** np.arange(i + 1)) * (d ** np.arange(i, -1, -1))
            value = np.maximum(value, np.maximum(w * (cur - K), 0.0))
    return float(value[0])
