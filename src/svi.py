"""Per-expiry SVI implied-variance fits with static-arbitrage diagnostics."""
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares


class SVIDiagnostics(NamedTuple):
    calendar_arbitrage_free: bool
    butterfly_arbitrage_free: bool
    minimum_calendar_increment: float
    minimum_butterfly_g: float
    wing_slopes_ok: bool


class SVISurface(NamedTuple):
    maturities: np.ndarray
    parameters: np.ndarray  # columns: w_min, b, rho, m, sigma
    rmse: np.ndarray
    diagnostics: SVIDiagnostics


def _raw_parameters(parameters: np.ndarray) -> tuple[float, float, float, float, float]:
    w_min, b, rho, m, sigma = parameters
    a = w_min - b * sigma * np.sqrt(max(1.0 - rho**2, 0.0))
    return float(a), float(b), float(rho), float(m), float(sigma)


def svi_total_variance(k, parameters) -> np.ndarray:
    """Evaluate raw-SVI total variance in log-forward moneyness ``k``."""
    k = np.asarray(k, dtype=float)
    p = np.asarray(parameters, dtype=float)
    if p.shape != (5,) or not np.all(np.isfinite(p)):
        raise ValueError("parameters must be five finite SVI values")
    if not np.all(np.isfinite(k)):
        raise ValueError("log-forward moneyness must be finite")
    a, b, rho, m, sigma = _raw_parameters(p)
    return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))


def _svi_derivatives(k: np.ndarray, p: np.ndarray):
    a, b, rho, m, sigma = _raw_parameters(p)
    x = k - m
    root = np.sqrt(x * x + sigma * sigma)
    w = a + b * (rho * x + root)
    wk = b * (rho + x / root)
    wkk = b * sigma * sigma / root**3
    return w, wk, wkk


def _butterfly_g(k: np.ndarray, p: np.ndarray) -> np.ndarray:
    w, wk, wkk = _svi_derivatives(k, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((1.0 - k * wk / (2.0 * w))**2
                - 0.25 * wk**2 * (1.0 / w + 0.25) + 0.5 * wkk)


def fit_svi_surface(
    S: float,
    r: float,
    q: float,
    strikes,
    maturities,
    implied_vols,
    *,
    diagnostic_points: int = 1001,
) -> SVISurface:
    """Fit one raw-SVI slice per expiry and report calendar/butterfly checks.

    ``strikes`` and ``implied_vols`` must be matching 2-D arrays with one row
    per maturity. Fits minimize total-variance residuals with a parameterization
    that keeps each slice's minimum variance positive. Calendar diagnostics use
    the observed moneyness span; butterfly diagnostics also inspect wider wings.
    They are numerical checks, not a proof over all strikes.
    """
    if not all(np.isfinite(x) for x in (S, r, q)) or S <= 0.0:
        raise ValueError("S must be positive and S, r, q must be finite")
    t = np.asarray(maturities, dtype=float)
    k_strikes = np.asarray(strikes, dtype=float)
    iv = np.asarray(implied_vols, dtype=float)
    if (t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t))
            or np.any(t <= 0.0) or np.any(np.diff(t) <= 0.0)):
        raise ValueError("maturities must be finite, positive, and strictly increasing")
    if k_strikes.ndim != 2 or iv.shape != k_strikes.shape or k_strikes.shape[0] != t.size:
        raise ValueError("strikes and implied_vols must be matching 2-D arrays, one row per maturity")
    if (k_strikes.shape[1] < 5 or not np.all(np.isfinite(k_strikes))
            or not np.all(np.isfinite(iv)) or np.any(k_strikes <= 0.0) or np.any(iv <= 0.0)):
        raise ValueError("each expiry needs at least five finite positive strikes and implied vols")
    if any(np.unique(row).size < 5 for row in k_strikes):
        raise ValueError("each expiry needs at least five distinct strikes")
    if not isinstance(diagnostic_points, (int, np.integer)) or diagnostic_points < 101:
        raise ValueError("diagnostic_points must be an integer >= 101")

    forward = S * np.exp((r - q) * t)
    log_moneyness = np.log(k_strikes / forward[:, None])
    market_w = iv**2 * t[:, None]
    lower = np.array([1e-8, 1e-8, -0.999, -5.0, 1e-4])
    upper = np.array([10.0, 5.0, 0.999, 5.0, 3.0])
    params = []
    rmses = []
    rng = np.random.default_rng(0)

    for row_k, row_w in zip(log_moneyness, market_w):
        span = max(float(np.ptp(row_k)), 0.1)
        w_guess = max(float(np.min(row_w)), 1e-5)
        b_guess = min(max(float(np.ptp(row_w)) / span, 0.02), 1.0)
        center = float(np.median(row_k))
        base = np.array([w_guess, b_guess, -0.2, center, 0.25])
        starts = [base]
        for _ in range(2):
            starts.append(np.array([
                max(w_guess * rng.uniform(0.7, 1.3), 1e-5),
                np.clip(b_guess * rng.uniform(0.5, 1.5), 0.01, 2.0),
                rng.uniform(-0.75, 0.75),
                center + rng.uniform(-0.4, 0.4),
                rng.uniform(0.08, 0.7),
            ]))

        fit_results = [least_squares(
            lambda p: svi_total_variance(row_k, p) - row_w,
            x0=np.clip(start, lower + 1e-9, upper - 1e-9),
            bounds=(lower, upper),
            x_scale="jac",
            max_nfev=5_000,
        ) for start in starts]
        best = min(fit_results, key=lambda result: float(np.dot(result.fun, result.fun)))
        if not best.success:
            raise RuntimeError("an SVI slice optimizer did not converge")
        params.append(best.x)
        rmses.append(float(np.sqrt(np.mean(best.fun**2))))

    parameters = np.asarray(params)
    observed_min = float(np.min(log_moneyness))
    observed_max = float(np.max(log_moneyness))
    calendar_grid = np.linspace(observed_min, observed_max, int(diagnostic_points))
    wing_grid = np.linspace(observed_min - 5.0, observed_max + 5.0,
                            int(diagnostic_points))
    w_grid = np.asarray([svi_total_variance(calendar_grid, p) for p in parameters])
    calendar_diffs = np.diff(w_grid, axis=0)
    min_calendar = float(np.min(calendar_diffs))
    all_g = np.concatenate([_butterfly_g(wing_grid, p) for p in parameters])
    min_g = float(np.min(all_g))
    wing_ok = all(p[1] * (1.0 + abs(p[2])) <= 2.0 + 1e-8 for p in parameters)
    diagnostics = SVIDiagnostics(
        calendar_arbitrage_free=min_calendar >= -1e-8,
        butterfly_arbitrage_free=min_g >= -1e-8 and wing_ok,
        minimum_calendar_increment=min_calendar,
        minimum_butterfly_g=min_g,
        wing_slopes_ok=wing_ok,
    )
    return SVISurface(t.copy(), parameters, np.asarray(rmses), diagnostics)


def dupire_local_vol(
    surface: SVISurface,
    log_moneyness=None,
    *,
    points: int = 301,
    allow_sampled_arbitrage: bool = False,
):
    """Return ``(k_grid, local_vol[T, k])`` from an SVI total-variance surface.

    The Dupire denominator is checked explicitly. Cells with non-positive
    calendar variance slope or butterfly density are returned as NaN rather than
    silently producing complex or misleading local volatilities.
    """
    if (not allow_sampled_arbitrage
            and (not surface.diagnostics.calendar_arbitrage_free
                 or not surface.diagnostics.butterfly_arbitrage_free)):
        raise ValueError(
            "sampled SVI arbitrage diagnostics failed; inspect the surface or "
            "set allow_sampled_arbitrage=True for exploration"
        )
    t = np.asarray(surface.maturities, dtype=float)
    p = np.asarray(surface.parameters, dtype=float)
    if t.ndim != 1 or t.size < 2 or p.shape != (t.size, 5):
        raise ValueError("surface must contain at least two valid maturity slices")
    if log_moneyness is None:
        k_grid = np.linspace(-1.0, 1.0, points)
    else:
        k_grid = np.asarray(log_moneyness, dtype=float)
    if (k_grid.ndim != 1 or k_grid.size < 3 or not np.all(np.isfinite(k_grid))
            or np.any(np.diff(k_grid) <= 0.0)):
        raise ValueError("log_moneyness must be a finite strictly increasing 1-D grid")

    values = np.asarray([_svi_derivatives(k_grid, row) for row in p])
    w = values[:, 0, :]
    wk = values[:, 1, :]
    wkk = values[:, 2, :]
    wt = np.gradient(w, t, axis=0, edge_order=2 if t.size >= 3 else 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = ((1.0 - k_grid[None, :] * wk / (2.0 * w))**2
             - 0.25 * wk**2 * (1.0 / w + 0.25) + 0.5 * wkk)
        local_variance = wt / g
    valid = np.isfinite(local_variance) & (w > 0.0) & (g > 0.0) & (wt > 0.0)
    local_vol = np.full_like(local_variance, np.nan)
    local_vol[valid] = np.sqrt(local_variance[valid])
    return k_grid, local_vol
