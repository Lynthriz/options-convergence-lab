"""Finite-difference Black-Scholes PDE solvers: Explicit, CN-Rannacher, PSOR."""
from math import exp
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded


class PDEResult(NamedTuple):
    price: float
    S_grid: np.ndarray
    values: np.ndarray
    dt: float
    dt_crit: float
    stable: bool


class PSORResult(NamedTuple):
    price: float
    S_grid: np.ndarray
    values: np.ndarray
    times: np.ndarray     # time to maturity, from 0 (expiry) to T (today)
    boundary: np.ndarray  # S*(t); exact K at expiry, NaN if no node exercises


def _validate_inputs(S: float, K: float, T: float, r: float, sigma: float,
                     q: float, kind: str, S_max: float, M: int, N_t: int) -> None:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not all(np.isfinite(x) for x in (S, K, T, r, sigma, q, S_max)):
        raise ValueError("model and grid parameters must be finite")
    if S < 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("Require S >= 0, K > 0, T > 0, and sigma > 0")
    if (not isinstance(M, (int, np.integer)) or not isinstance(N_t, (int, np.integer))
            or S_max <= S or M < 4 or N_t < 1):
        raise ValueError("Require integer M >= 4, integer N_t >= 1, and S_max > S")


def _tridiag_coeffs(M: int, r: float, q: float, sigma: float):
    i = np.arange(1, M, dtype=float)
    a = 0.5 * sigma**2 * i**2 - 0.5 * (r - q) * i
    b = -sigma**2 * i**2 - r
    c = 0.5 * sigma**2 * i**2 + 0.5 * (r - q) * i
    return a, b, c


def _apply_A(v: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    out = b * v
    out[1:] += a[1:] * v[:-1]
    out[:-1] += c[:-1] * v[1:]
    return out


def _boundaries(S_max: float, K: float, r: float, q: float, tau: float,
                kind: str, american: bool = False) -> tuple[float, float]:
    if kind == "call":
        return 0.0, max(S_max * exp(-q * tau) - K * exp(-r * tau), 0.0)
    v0 = K if american else K * exp(-r * tau)
    return v0, 0.0


def explicit_euler(S: float, K: float, T: float, r: float, sigma: float,
                   q: float = 0.0, kind: str = "call", S_max: float = 400.0,
                   M: int = 100, N_t: int = 500) -> PDEResult:
    """Explicit Euler PDE march; becomes unstable when dt > dt_crit."""
    _validate_inputs(S, K, T, r, sigma, q, kind, S_max, M, N_t)
    S_grid = np.linspace(0.0, S_max, M + 1)
    dt = T / N_t
    dt_crit = 1.0 / (sigma**2 * M**2 + abs(r))
    a, b, c = _tridiag_coeffs(M, r, q, sigma)
    w = 1.0 if kind == "call" else -1.0
    v = np.maximum(w * (S_grid[1:-1] - K), 0.0)

    tau = 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(N_t):
            v0, vM = _boundaries(S_max, K, r, q, tau, kind)
            g = np.zeros_like(v)
            g[0] = a[0] * v0
            g[-1] = c[-1] * vM
            v = v + dt * (_apply_A(v, a, b, c) + g)
            tau += dt
            if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > 1e6 * max(S_max, K):
                break

    v0, vM = _boundaries(S_max, K, r, q, T, kind)
    full = np.concatenate(([v0], v, [vM]))
    is_finite = bool(np.all(np.isfinite(full)) and np.max(np.abs(full)) < 1e4 * max(S_max, K))
    val = float(np.interp(S, S_grid, full)) if is_finite else float("nan")
    return PDEResult(val, S_grid, full, dt, dt_crit, is_finite and dt <= dt_crit)


def _banded_lhs(a, b, c, theta: float, step_dt: float) -> np.ndarray:
    m = len(b)
    ab = np.zeros((3, m))
    ab[0, 1:] = -theta * step_dt * c[:-1]
    ab[1, :] = 1.0 - theta * step_dt * b
    ab[2, :-1] = -theta * step_dt * a[1:]
    return ab


def crank_nicolson(S: float, K: float, T: float, r: float, sigma: float,
                   q: float = 0.0, kind: str = "call", S_max: float = 400.0,
                   M: int = 200, N_t: int = 200, rannacher: bool = True,
                   rannacher_steps: int = 4) -> PDEResult:
    """Crank-Nicolson PDE solver with optional Rannacher implicit smoothing."""
    _validate_inputs(S, K, T, r, sigma, q, kind, S_max, M, N_t)
    if not isinstance(rannacher_steps, (int, np.integer)) or rannacher_steps < 1:
        raise ValueError("rannacher_steps must be a positive integer")
    S_grid = np.linspace(0.0, S_max, M + 1)
    dt = T / N_t
    dt_crit = 1.0 / (sigma**2 * M**2 + abs(r))
    a, b, c = _tridiag_coeffs(M, r, q, sigma)
    w = 1.0 if kind == "call" else -1.0
    v = np.maximum(w * (S_grid[1:-1] - K), 0.0)

    if rannacher:
        # Startup implicit half-steps must be paired so the CN steps still
        # cover the remaining time through maturity.
        r_steps = min(max(rannacher_steps, 1), 2 * N_t)
        if r_steps % 2:
            r_steps = min(r_steps + 1, 2 * N_t)
        schedule = [(0.5 * dt, 1.0)] * r_steps + [
            (dt, 0.5)
        ] * (N_t - r_steps // 2)
    else:
        schedule = [(dt, 0.5)] * N_t

    ab_half = _banded_lhs(a, b, c, 1.0, 0.5 * dt)
    ab_cn = _banded_lhs(a, b, c, 0.5, dt)

    tau = 0.0
    for step_dt, theta in schedule:
        v0_old, vM_old = _boundaries(S_max, K, r, q, tau, kind)
        tau += step_dt
        v0_new, vM_new = _boundaries(S_max, K, r, q, tau, kind)
        g_old = np.zeros_like(v)
        g_new = np.zeros_like(v)
        g_old[0], g_old[-1] = a[0] * v0_old, c[-1] * vM_old
        g_new[0], g_new[-1] = a[0] * v0_new, c[-1] * vM_new
        rhs = (v
               + (1.0 - theta) * step_dt * (_apply_A(v, a, b, c) + g_old)
               + theta * step_dt * g_new)
        ab = ab_half if theta == 1.0 else ab_cn
        v = solve_banded((1, 1), ab, rhs)

    v0, vM = _boundaries(S_max, K, r, q, T, kind)
    full = np.concatenate(([v0], v, [vM]))
    val = float(CubicSpline(S_grid, full)(S))
    return PDEResult(val, S_grid, full, dt, dt_crit, True)


def american_put_psor(S: float, K: float, T: float, r: float, sigma: float,
                      q: float = 0.0, S_max: float = 400.0, M: int = 200,
                      N_t: int = 200, omega: float = 1.2, tol: float = 1e-8,
                      max_iter: int = 500) -> PSORResult:
    """American put free-boundary solver using Crank-Nicolson + PSOR."""
    _validate_inputs(S, K, T, r, sigma, q, "put", S_max, M, N_t)
    if not (0.0 < omega < 2.0):
        raise ValueError("PSOR relaxation parameter omega must be in (0, 2)")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("PSOR tolerance must be finite and positive")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")

    S_grid = np.linspace(0.0, S_max, M + 1)
    interior = S_grid[1:-1]
    payoff = np.maximum(K - interior, 0.0)
    v = payoff.copy()
    dt = T / N_t
    a, b, c = _tridiag_coeffs(M, r, q, sigma)
    m = len(v)

    # Four implicit half-steps smooth the first two time steps. Count the
    # remaining Crank-Nicolson steps in full dt units so the schedule totals T.
    r_steps = min(4, 2 * N_t)
    if r_steps % 2:
        r_steps -= 1
    schedule = [(0.5 * dt, 1.0)] * r_steps + [(dt, 0.5)] * (N_t - r_steps // 2)
    times = []
    boundary = []
    tau = 0.0

    for step_dt, theta in schedule:
        tau += step_dt
        g = np.zeros(m)
        g[0] = a[0] * K
        rhs = v + (1.0 - theta) * step_dt * (_apply_A(v, a, b, c) + g) + theta * step_dt * g
        diag = 1.0 - theta * step_dt * b
        sub = -theta * step_dt * a
        sup = -theta * step_dt * c

        converged = False
        for _ in range(max_iter):
            max_err = 0.0
            for j in range(m):
                num = rhs[j]
                if j > 0:
                    num -= sub[j] * v[j - 1]
                if j < m - 1:
                    num -= sup[j] * v[j + 1]
                gs = num / diag[j]
                new_vj = max(payoff[j], v[j] + omega * (gs - v[j]))
                diff = abs(new_vj - v[j])
                if diff > max_err:
                    max_err = diff
                v[j] = new_vj
            if max_err < tol:
                converged = True
                break
        if not converged:
            raise RuntimeError(
                f"PSOR did not converge within max_iter={max_iter} at time-to-maturity {T - tau:.6g}"
            )

        ex = (v <= payoff + 1e-7) & (payoff > 0.0)
        times.append(min(tau, T))
        boundary.append(float(interior[ex].max()) if ex.any() else float("nan"))

    full = np.concatenate(([K], v, [0.0]))
    val = float(CubicSpline(S_grid, full)(S))
    # The backward solve starts from the expiry payoff. Include that exact
    # terminal boundary, then return times in increasing time-to-maturity order.
    times = np.concatenate(([0.0], np.asarray(times)))
    boundary = np.concatenate(([K], np.asarray(boundary)))
    return PSORResult(val, S_grid, full, times, boundary)


def american_option_psor(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: str = "put",
    cash_dividends=(),
    S_max: float = 400.0,
    M: int = 200,
    N_t: int = 200,
    omega: float = 1.2,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> PSORResult:
    """American call or put PSOR solver with scheduled cash dividends.

    Each ``(time, amount)`` dividend is paid at its time measured from today.
    At an ex-dividend date the backward solve maps the post-dividend value at
    ``max(S - amount, 0)`` onto the pre-dividend stock grid, then applies the
    American exercise obstacle. The time grid is split at every dividend date.
    """
    _validate_inputs(S, K, T, r, sigma, q, kind, S_max, M, N_t)
    if not (0.0 < omega < 2.0):
        raise ValueError("PSOR relaxation parameter omega must be in (0, 2)")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("PSOR tolerance must be finite and positive")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")

    dividends = np.asarray(cash_dividends, dtype=float)
    if dividends.size == 0:
        dividends = np.empty((0, 2), dtype=float)
    if (dividends.ndim != 2 or dividends.shape[1] != 2
            or not np.all(np.isfinite(dividends))):
        raise ValueError("cash_dividends must contain finite (time, amount) pairs")
    if (np.any(dividends[:, 0] <= 0.0) or np.any(dividends[:, 0] >= T)
            or np.any(dividends[:, 1] < 0.0)):
        raise ValueError("dividend times must lie in (0, T) and amounts must be non-negative")
    if dividends.shape[0]:
        dividends = dividends[np.argsort(dividends[:, 0])]
        if np.any(np.diff(dividends[:, 0]) <= 0.0):
            raise ValueError("cash dividend times must be unique")

    S_grid = np.linspace(0.0, S_max, M + 1)
    interior = S_grid[1:-1]
    payoff = np.maximum((1.0 if kind == "call" else -1.0) * (interior - K), 0.0)
    v = payoff.copy()
    a, b, c = _tridiag_coeffs(M, r, q, sigma)
    m = len(v)
    base_tau = np.linspace(0.0, T, N_t + 1)
    event_tau = T - dividends[:, 0] if dividends.shape[0] else np.empty(0)
    for i, event in enumerate(event_tau):
        nearest = int(np.argmin(np.abs(base_tau - event)))
        if abs(base_tau[nearest] - event) <= 1e-12 * max(1.0, T):
            event_tau[i] = base_tau[nearest]
    tau_nodes = np.unique(np.concatenate((base_tau, event_tau)))
    event_map = {float(tau): float(amount) for tau, amount in zip(event_tau, dividends[:, 1])}

    def boundaries(tau: float) -> tuple[float, float]:
        if kind == "put":
            return K, 0.0
        future_dividend_pv = sum(
            amount * exp(-r * (tau - tau_event)) * exp(-q * tau_event)
            for tau_event, amount in zip(event_tau, dividends[:, 1])
            if tau_event < tau - 1e-12
        )
        continuation = max(S_max * exp(-q * tau) - future_dividend_pv
                           - K * exp(-r * tau), 0.0)
        return 0.0, max(continuation, S_max - K, 0.0)

    times = [0.0]
    boundary = [float(K)]
    tau = 0.0
    implicit_remaining = 4

    for target_tau in tau_nodes[1:]:
        interval = float(target_tau - tau)
        if interval <= 0.0:
            continue
        if implicit_remaining > 0:
            substeps = min(2, implicit_remaining)
            step_schedule = [(interval / substeps, 1.0)] * substeps
        else:
            step_schedule = [(interval, 0.5)]

        for step_dt, theta in step_schedule:
            step_start = tau
            step_end = tau + step_dt
            v0_old, vM_old = boundaries(step_start)
            v0_new, vM_new = boundaries(step_end)
            g_old = np.zeros(m)
            g_new = np.zeros(m)
            g_old[0], g_old[-1] = a[0] * v0_old, c[-1] * vM_old
            g_new[0], g_new[-1] = a[0] * v0_new, c[-1] * vM_new
            rhs = (v + (1.0 - theta) * step_dt * (_apply_A(v, a, b, c) + g_old)
                   + theta * step_dt * g_new)
            diag = 1.0 - theta * step_dt * b
            sub = -theta * step_dt * a
            sup = -theta * step_dt * c

            converged = False
            for _ in range(max_iter):
                max_error = 0.0
                for j in range(m):
                    numerator = rhs[j]
                    if j > 0:
                        numerator -= sub[j] * v[j - 1]
                    if j < m - 1:
                        numerator -= sup[j] * v[j + 1]
                    gs = numerator / diag[j]
                    updated = max(payoff[j], v[j] + omega * (gs - v[j]))
                    max_error = max(max_error, abs(updated - v[j]))
                    v[j] = updated
                if max_error < tol:
                    converged = True
                    break
            if not converged:
                raise RuntimeError(
                    f"PSOR did not converge within max_iter={max_iter} "
                    f"at time-to-maturity {T - step_end:.6g}"
                )
            tau = step_end
            if implicit_remaining > 0:
                implicit_remaining -= 1

        amount = event_map.get(float(target_tau))
        if amount is not None:
            full_post = np.concatenate(([boundaries(tau)[0]], v, [boundaries(tau)[1]]))
            pre_div_spots = np.maximum(interior - amount, 0.0)
            v = np.maximum(np.interp(pre_div_spots, S_grid, full_post), payoff)
            implicit_remaining = 4

        exercise = (v <= payoff + 1e-7) & (payoff > 0.0)
        if np.any(exercise):
            bnd = (float(interior[exercise].max()) if kind == "put"
                   else float(interior[exercise].min()))
        else:
            bnd = float("nan")
        times.append(float(target_tau))
        boundary.append(bnd)

    v0, vM = boundaries(T)
    full = np.concatenate(([v0], v, [vM]))
    value = float(CubicSpline(S_grid, full)(S))
    return PSORResult(value, S_grid, full, np.asarray(times), np.asarray(boundary))


def convergence_study(S: float, K: float, T: float, r: float, sigma: float,
                      q: float = 0.0, kind: str = "call", S_max: float = 400.0,
                      grid_sizes=(40, 80, 160, 320), rannacher: bool = True):
    """Evaluate CN errors across refined (M, N_t) grids and estimate log-log slope."""
    from .bsm import price as bsm_price
    exact = bsm_price(S, K, T, r, sigma, q, kind)
    ms = np.asarray(grid_sizes, dtype=int)
    if ms.ndim != 1 or len(ms) < 2 or np.any(ms < 4) or np.any(np.diff(ms) <= 0):
        raise ValueError("grid_sizes must contain at least two strictly increasing integers >= 4")
    errors = np.array([
        abs(crank_nicolson(S, K, T, r, sigma, q, kind, S_max, int(m), int(m),
                           rannacher=rannacher).price - exact)
        for m in ms
    ])
    usable = np.isfinite(errors) & (errors > 0.0)
    slope = (float(np.polyfit(np.log(ms[usable]), np.log(errors[usable]), 1)[0])
             if np.count_nonzero(usable) >= 2 else float("nan"))
    return ms, errors, slope
