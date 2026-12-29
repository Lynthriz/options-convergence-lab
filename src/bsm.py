"""Black-Scholes-Merton prices and Greeks (real and complex-step safe)."""
import cmath
from math import exp, log, pi, sqrt
from typing import NamedTuple

import numpy as np
from scipy.special import erf, ndtr


class Greeks(NamedTuple):
    delta: float | complex
    gamma: float | complex
    vega: float | complex
    theta: float | complex
    rho: float | complex


def _sign(kind: str) -> int:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return 1 if kind == "call" else -1


def _is_complex(*args) -> bool:
    return any(isinstance(x, (complex, np.complexfloating)) for x in args)


def _validate_inputs(S, K, T, r, sigma, q, *, require_greeks: bool = False) -> None:
    values = (S, K, T, r, sigma, q)
    if not all(np.isfinite(x) for x in values):
        raise ValueError("model parameters must be finite")
    s, k, maturity, vol = (float(np.real(x)) for x in (S, K, T, sigma))
    if s <= 0.0 or k <= 0.0 or maturity < 0.0 or vol < 0.0:
        raise ValueError("Require S > 0, K > 0, T >= 0, and sigma >= 0")
    if require_greeks and (maturity == 0.0 or vol == 0.0):
        raise ValueError("Greeks require T > 0 and sigma > 0")


def _norm_cdf(z):
    if isinstance(z, (complex, np.complexfloating)):
        return 0.5 * (1.0 + erf(z / sqrt(2.0)))
    return float(ndtr(z))


def _d1_d2(S, K, T, r, sigma, q, use_complex: bool):
    _log, _sqrt = (cmath.log, cmath.sqrt) if use_complex else (log, sqrt)
    vol = sigma * _sqrt(T)
    d1 = (_log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol
    return d1, d1 - vol


def price(S, K, T, r, sigma, q=0.0, kind: str = "call"):
    """European option price; accepts complex args for complex-step Greeks."""
    w = _sign(kind)
    _validate_inputs(S, K, T, r, sigma, q)
    use_complex = _is_complex(S, K, T, r, sigma, q)
    if not use_complex:
        Sd, Kd = S * exp(-q * T), K * exp(-r * T)
        if T == 0 or sigma == 0:
            return max(w * (Sd - Kd), 0.0)
        d1, d2 = _d1_d2(S, K, T, r, sigma, q, False)
        return float(w * (Sd * ndtr(w * d1) - Kd * ndtr(w * d2)))

    Sd, Kd = S * cmath.exp(-q * T), K * cmath.exp(-r * T)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q, True)
    return complex(w * (Sd * _norm_cdf(w * d1) - Kd * _norm_cdf(w * d2)))


def greeks(S, K, T, r, sigma, q=0.0, kind: str = "call") -> Greeks:
    """Analytical Greeks; accepts complex args so Im(delta(S+ih))/h gives gamma."""
    _validate_inputs(S, K, T, r, sigma, q, require_greeks=True)
    use_complex = _is_complex(S, K, T, r, sigma, q)
    w = _sign(kind)
    _exp, _sqrt = (cmath.exp, cmath.sqrt) if use_complex else (exp, sqrt)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q, use_complex)
    Sd, Kd = S * _exp(-q * T), K * _exp(-r * T)
    pdf = _exp(-0.5 * d1**2) / sqrt(2 * pi)
    Nd1, Nd2 = _norm_cdf(w * d1), _norm_cdf(w * d2)
    return Greeks(
        delta=w * _exp(-q * T) * Nd1,
        gamma=_exp(-q * T) * pdf / (S * sigma * _sqrt(T)),
        vega=Sd * pdf * _sqrt(T),
        theta=-Sd * pdf * sigma / (2 * _sqrt(T)) + w * (q * Sd * Nd1 - r * Kd * Nd2),
        rho=w * T * Kd * Nd2,
    )


def parity_error(S, K, T, r, sigma, q=0.0) -> float:
    c = price(S, K, T, r, sigma, q, "call")
    p = price(S, K, T, r, sigma, q, "put")
    return (c - p) - (S * exp(-q * T) - K * exp(-r * T))


def pde_residual(S, K, T, r, sigma, q=0.0, kind="call") -> float:
    g = greeks(S, K, T, r, sigma, q, kind)
    V = price(S, K, T, r, sigma, q, kind)
    return g.theta + 0.5 * sigma**2 * S**2 * g.gamma + (r - q) * S * g.delta - r * V
