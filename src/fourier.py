"""Carr-Madan FFT pricing for models with a log-return characteristic function."""
from collections.abc import Callable
from math import exp, pi

import numpy as np
from scipy.interpolate import PchipInterpolator


def carr_madan_fft(
    S: float,
    T: float,
    r: float,
    q: float,
    strikes,
    log_return_cf: Callable[[np.ndarray], np.ndarray],
    *,
    alpha: float = 1.5,
    eta: float = 0.05,
    n: int = 4096,
    kind: str = "call",
):
    """Price European calls or puts with the damped Carr-Madan FFT.

    ``log_return_cf(u)`` must return the characteristic function of
    ``log(S_T / S_0)`` and support complex frequencies. The FFT computes prices
    on a uniform log-strike grid; PCHIP interpolation returns prices at the
    requested strikes without overshooting between grid points.
    """
    if not all(np.isfinite(x) for x in (S, T, r, q, alpha, eta)):
        raise ValueError("contract and FFT parameters must be finite")
    if S <= 0.0 or T <= 0.0 or alpha <= 0.0 or eta <= 0.0:
        raise ValueError("Require S > 0, T > 0, alpha > 0, and eta > 0")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not isinstance(n, (int, np.integer)) or n < 64 or n & (n - 1):
        raise ValueError("n must be a power of two and at least 64")
    strikes_in = np.asarray(strikes, dtype=float)
    scalar = strikes_in.ndim == 0
    strikes_arr = np.atleast_1d(strikes_in)
    if (strikes_arr.ndim != 1 or strikes_arr.size == 0
            or not np.all(np.isfinite(strikes_arr)) or np.any(strikes_arr <= 0.0)):
        raise ValueError("strikes must be a non-empty finite array of positive values")

    # Carr-Madan damping requires the (alpha+1)-st stock moment to exist.
    damped_moment = np.asarray(log_return_cf(-1j * (alpha + 1.0)))
    if (damped_moment.size != 1 or not np.isfinite(damped_moment).all()
            or damped_moment.real.item() <= 0.0
            or abs(damped_moment.imag.item()) > 1e-8 * max(1.0, abs(damped_moment.real.item()))):
        raise ValueError("the characteristic function must have a finite damped stock moment")

    v = eta * np.arange(n, dtype=float)
    u = v - 1j * (alpha + 1.0)
    cf_values = np.asarray(log_return_cf(u), dtype=complex)
    if cf_values.shape != u.shape or not np.all(np.isfinite(cf_values)):
        raise ValueError("log_return_cf must return finite values matching the input shape")
    denominator = alpha**2 + alpha - v**2 + 1j * (2.0 * alpha + 1.0) * v
    transformed = exp(-r * T) * cf_values / denominator

    # Simpson-style Carr-Madan weights, including the zero-frequency weight.
    weights = np.full(n, 2.0)
    weights[1::2] = 4.0
    weights[0] = 1.0
    weights *= eta / 3.0
    b = pi / eta
    log_strike_spacing = 2.0 * pi / (n * eta)
    log_strike_grid = -b + log_strike_spacing * np.arange(n)
    fft_input = transformed * np.exp(1j * b * v) * weights
    # The transform prices the normalized payoff (S_T/S - K/S)+.
    call_grid = (S * np.exp(-alpha * log_strike_grid) / pi
                 * np.fft.fft(fft_input).real)

    log_strikes = np.log(strikes_arr / S)
    if np.any(log_strikes < log_strike_grid[0]) or np.any(log_strikes > log_strike_grid[-1]):
        raise ValueError("a requested strike is outside the FFT log-strike grid; adjust eta or n")
    calls = PchipInterpolator(log_strike_grid, call_grid, extrapolate=False)(log_strikes)
    if kind == "put":
        calls = calls - S * exp(-q * T) + strikes_arr * exp(-r * T)
    if scalar:
        return float(calls[0])
    return np.asarray(calls, dtype=float)
