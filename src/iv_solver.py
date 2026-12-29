"""Implied volatility: safeguarded Newton-Raphson with Brent fallback."""
from math import exp, log, nan, sqrt
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq

from .bsm import greeks, price

LOW, HIGH = 1e-8, 10.0  # search range for sigma


class IVResult(NamedTuple):
    sigma: float
    method: str   # "newton", "brent" or "none"
    status: str   # "ok", "ill_conditioned", "no_time_value", "out_of_bounds", "no_root"


def implied_vol(target: float, S: float, K: float, T: float, r: float,
                q: float = 0.0, kind: str = "call") -> IVResult:
    """Solve price(sigma) = target. Only status "ok" should be trusted."""
    if T <= 0:
        raise ValueError("implied volatility requires T > 0")
    Sd, Kd = S * exp(-q * T), K * exp(-r * T)
    lower = max((Sd - Kd) if kind == "call" else (Kd - Sd), 0.0)
    upper = Sd if kind == "call" else Kd
    noise = 8 * np.finfo(float).eps * max(Sd, Kd)  # rounding error in a price

    if not lower - noise <= target <= upper + noise:
        return IVResult(nan, "none", "out_of_bounds")
    if target - lower <= noise or upper - target <= noise:
        return IVResult(nan, "none", "no_time_value")

    def error(s: float) -> float:
        return price(S, K, T, r, s, q, kind) - target

    # Start at the inflection point of price(sigma) (Manaster-Koehler).
    sigma = max(sqrt(2 * abs(log(Sd / Kd)) / T), 0.1)
    method = "brent"
    for _ in range(50):
        vega = greeks(S, K, T, r, sigma, q, kind).vega
        if vega < 1e-8:
            break
        step = error(sigma) / vega
        sigma -= step
        if not LOW < sigma < HIGH:
            break
        if abs(step) < 1e-10:
            method = "newton"
            break

    if method == "brent":
        if error(LOW) * error(HIGH) > 0:
            return IVResult(nan, "none", "no_root")
        sigma = brentq(error, LOW, HIGH, xtol=1e-12)

    # Rounding noise in the price moves sigma by about noise / vega.
    vega = greeks(S, K, T, r, sigma, q, kind).vega
    status = "ok" if vega > 0 and noise / vega < 1e-7 else "ill_conditioned"
    return IVResult(float(sigma), method, status)
