"""Black-Scholes-Merton prices and Greeks with continuous dividend yield q."""
from math import exp, log, pi, sqrt
from typing import NamedTuple

from scipy.special import ndtr  # standard normal CDF


class Greeks(NamedTuple):
    delta: float
    gamma: float
    vega: float    # per 1.00 change in sigma
    theta: float   # per year, calendar time (dV/dt)
    rho: float     # per 1.00 change in r


def _sign(kind: str) -> int:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return 1 if kind == "call" else -1


def _d1_d2(S, K, T, r, sigma, q):
    vol = sigma * sqrt(T)
    d1 = (log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol
    return d1, d1 - vol


def price(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0, kind: str = "call") -> float:
    """European option price; T=0 or sigma=0 returns the deterministic limit."""
    w = _sign(kind)
    Sd, Kd = S * exp(-q * T), K * exp(-r * T)
    if T <= 0 or sigma <= 0:
        return max(w * (Sd - Kd), 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    return float(w * (Sd * ndtr(w * d1) - Kd * ndtr(w * d2)))


def greeks(S: float, K: float, T: float, r: float, sigma: float,
           q: float = 0.0, kind: str = "call") -> Greeks:
    """Analytical Greeks. Requires T > 0 and sigma > 0."""
    if T <= 0 or sigma <= 0:
        raise ValueError("Greeks require T > 0 and sigma > 0")
    w = _sign(kind)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    Sd, Kd = S * exp(-q * T), K * exp(-r * T)
    pdf = exp(-0.5 * d1**2) / sqrt(2 * pi)
    Nd1, Nd2 = float(ndtr(w * d1)), float(ndtr(w * d2))
    return Greeks(
        delta=w * exp(-q * T) * Nd1,
        gamma=exp(-q * T) * pdf / (S * sigma * sqrt(T)),
        vega=Sd * pdf * sqrt(T),
        theta=-Sd * pdf * sigma / (2 * sqrt(T)) + w * (q * Sd * Nd1 - r * Kd * Nd2),
        rho=w * T * Kd * Nd2,
    )


def parity_error(S, K, T, r, sigma, q=0.0) -> float:
    """(C - P) - (S e^{-qT} - K e^{-rT}); zero in exact arithmetic."""
    c = price(S, K, T, r, sigma, q, "call")
    p = price(S, K, T, r, sigma, q, "put")
    return (c - p) - (S * exp(-q * T) - K * exp(-r * T))


def pde_residual(S, K, T, r, sigma, q=0.0, kind="call") -> float:
    """theta + 0.5 sigma^2 S^2 gamma + (r-q) S delta - r V."""
    g = greeks(S, K, T, r, sigma, q, kind)
    V = price(S, K, T, r, sigma, q, kind)
    return g.theta + 0.5 * sigma**2 * S**2 * g.gamma + (r - q) * S * g.delta - r * V
