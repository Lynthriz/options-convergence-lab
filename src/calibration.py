"""Inverse problem: calibrate Merton jump-diffusion and map non-identifiability."""
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

from .reality_breaks import JUMPS, merton_price


class CalibResult(NamedTuple):
    params: dict[str, float]
    rmse: float
    success: bool


def generate_quotes(S: float = 100.0, r: float = 0.05, sigma: float = 0.2,
                    jumps: dict | None = None, noise_std: float = 0.015,
                    seed: int = 7, q: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not all(np.isfinite(x) for x in (S, r, q, sigma, noise_std)):
        raise ValueError("quote-generation parameters must be finite")
    if S <= 0.0 or sigma < 0.0 or noise_std < 0.0:
        raise ValueError("Require S > 0, sigma >= 0, and noise_std >= 0")
    jumps = JUMPS if jumps is None else jumps
    if not {"lam", "mu_j", "sig_j"} <= set(jumps):
        raise ValueError("jumps must contain lam, mu_j, and sig_j")
    rng = np.random.default_rng(seed)
    Ks, Ts, prices = [], [], []
    for T in (0.25, 0.5, 1.0):
        for K in np.arange(75.0, 136.0, 5.0):
            kind = "put" if K < S * np.exp((r - q) * T) else "call"
            val = merton_price(S, float(K), T, r, sigma, **jumps, kind=kind, q=q)
            Ks.append(K)
            Ts.append(T)
            prices.append(max(val + rng.normal(0.0, noise_std), 1e-4))
    return np.array(Ks), np.array(Ts), np.array(prices)


def calibrate_merton(S: float, r: float, strikes: np.ndarray,
                     maturities: np.ndarray, quotes: np.ndarray,
                     x0=(0.15, 0.4, -0.05, 0.10), q: float = 0.0,
                     n_starts: int = 5) -> CalibResult:
    """Fit Merton parameters using scaled, deterministic multi-start least squares.

    The optimizer minimizes price residuals. Multiple bounded starting points
    help expose and reduce sensitivity to the starting guess; they do not remove
    parameter non-identifiability in sparse or noisy quotes.
    """
    if not np.isfinite(S) or not np.isfinite(r) or not np.isfinite(q) or S <= 0.0:
        raise ValueError("S must be positive; S, r, and q must be finite")
    strikes = np.asarray(strikes, dtype=float)
    maturities = np.asarray(maturities, dtype=float)
    quotes = np.asarray(quotes, dtype=float)
    if (strikes.ndim != 1 or maturities.ndim != 1 or quotes.ndim != 1
            or len(strikes) == 0 or not (len(strikes) == len(maturities) == len(quotes))):
        raise ValueError("strikes, maturities, and quotes must be non-empty 1D arrays of equal length")
    if (not np.all(np.isfinite(strikes)) or not np.all(np.isfinite(maturities))
            or not np.all(np.isfinite(quotes)) or np.any(strikes <= 0.0)
            or np.any(maturities <= 0.0) or np.any(quotes < 0.0)):
        raise ValueError("strikes and maturities must be positive; quotes must be non-negative and all data finite")
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != (4,) or not np.all(np.isfinite(x0)):
        raise ValueError("x0 must contain four finite values (sigma, lam, mu_j, sig_j)")
    lower_bounds = np.array([0.01, 0.0, -0.8, 0.01])
    upper_bounds = np.array([1.5, 5.0, 0.5, 0.8])
    if np.any(x0 < lower_bounds) or np.any(x0 > upper_bounds):
        raise ValueError("x0 must lie within the calibration parameter bounds")
    if not isinstance(n_starts, (int, np.integer)) or not 1 <= n_starts <= 32:
        raise ValueError("n_starts must be an integer from 1 through 32")
    kinds = ["put" if K < S * np.exp((r - q) * T) else "call"
             for K, T in zip(strikes, maturities)]

    def residuals(x):
        sig, lam, mu_j, sig_j = x
        model = np.array([
            merton_price(S, float(K), float(T), r, sig, lam, mu_j, sig_j, kind=k, q=q)
            for K, T, k in zip(strikes, maturities, kinds)
        ])
        return model - quotes

    rng = np.random.default_rng(0)
    starts = [np.asarray(x0, dtype=float)]
    if n_starts > 1:
        starts.extend(rng.uniform(lower_bounds, upper_bounds, size=(n_starts - 1, 4)))
    results = [least_squares(
        residuals,
        x0=start,
        bounds=(lower_bounds, upper_bounds),
        x_scale="jac",
        max_nfev=2_000,
    ) for start in starts]
    res = min(results, key=lambda result: float(np.dot(result.fun, result.fun)))
    sig, lam, mu_j, sig_j = res.x
    rmse = float(np.sqrt(np.mean(res.fun**2)))
    return CalibResult(
        params=dict(sigma=float(sig), lam=float(lam), mu_j=float(mu_j), sig_j=float(sig_j)),
        rmse=rmse,
        success=bool(res.success),
    )


def loss_surface(S: float, r: float, strikes: np.ndarray, maturities: np.ndarray,
                 quotes: np.ndarray, sigma: float, sig_j: float,
                 lams: np.ndarray, mu_js: np.ndarray, q: float = 0.0) -> np.ndarray:
    """2D RMSE grid over (lam, mu_j) revealing the flat non-identifiability valley."""
    strikes = np.asarray(strikes, dtype=float)
    maturities = np.asarray(maturities, dtype=float)
    quotes = np.asarray(quotes, dtype=float)
    lams = np.asarray(lams, dtype=float)
    mu_js = np.asarray(mu_js, dtype=float)
    if (strikes.ndim != 1 or maturities.ndim != 1 or quotes.ndim != 1
            or len(strikes) == 0 or not (len(strikes) == len(maturities) == len(quotes))):
        raise ValueError("strikes, maturities, and quotes must be non-empty 1D arrays of equal length")
    if (not np.all(np.isfinite(strikes)) or not np.all(np.isfinite(maturities))
            or not np.all(np.isfinite(quotes)) or np.any(strikes <= 0.0)
            or np.any(maturities <= 0.0) or np.any(quotes < 0.0)):
        raise ValueError("strikes and maturities must be positive; quotes must be non-negative and all data finite")
    if (lams.ndim != 1 or mu_js.ndim != 1 or lams.size == 0 or mu_js.size == 0
            or not np.all(np.isfinite(lams)) or not np.all(np.isfinite(mu_js))):
        raise ValueError("lambda and mu grids must be non-empty finite 1D arrays")
    if (not all(np.isfinite(x) for x in (S, r, q, sigma, sig_j))
            or S <= 0.0 or sigma < 0.0 or sig_j < 0.0):
        raise ValueError("Require finite S > 0, finite r and q, and sigma, sig_j >= 0")
    if np.any(lams < 0.0):
        raise ValueError("lambda grid must be non-negative")
    kinds = ["put" if K < S * np.exp((r - q) * T) else "call"
             for K, T in zip(strikes, maturities)]
    Z = np.empty((len(lams), len(mu_js)))
    for i, lam in enumerate(lams):
        for j, mu_j in enumerate(mu_js):
            model = np.array([
                merton_price(S, float(K), float(T), r, sigma, float(lam), float(mu_j),
                             sig_j, kind=k, q=q)
                for K, T, k in zip(strikes, maturities, kinds)
            ])
            Z[i, j] = np.sqrt(np.mean((model - quotes) ** 2))
    return Z
