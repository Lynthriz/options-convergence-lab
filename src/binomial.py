"""Cox-Ross-Rubinstein binomial tree."""
from math import exp, sqrt
from typing import NamedTuple

import numpy as np


class TreeResult(NamedTuple):
    price: float
    times: np.ndarray     # t_i for i = 0..N-1
    boundary: np.ndarray  # American put S*(t_i); NaN if no node exercises


def crr(S: float, K: float, T: float, r: float, sigma: float, N: int,
        q: float = 0.0, kind: str = "put", american: bool = False) -> TreeResult:
    """Price by backward induction on an N-step recombining tree."""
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
