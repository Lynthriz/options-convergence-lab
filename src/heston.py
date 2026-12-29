"""Heston stochastic volatility: COS Fourier pricer and MC path schemes."""
from math import exp, log, pi, sqrt
from typing import NamedTuple

import numpy as np


class HestonParams(NamedTuple):
    v0: float     # initial variance
    kappa: float  # mean-reversion speed
    theta: float  # long-run variance
    xi: float     # vol of vol
    rho: float    # spot-vol correlation


def _validate_params(params: HestonParams) -> None:
    if not all(np.isfinite(x) for x in params):
        raise ValueError("Heston parameters must be finite")
    v0, kappa, theta, xi, rho = params
    if v0 < 0.0 or theta < 0.0 or kappa <= 0.0 or xi < 0.0 or not -1.0 <= rho <= 1.0:
        raise ValueError("Require v0, theta, xi >= 0, kappa > 0, and -1 <= rho <= 1")


def _validate_contract(S: float, K: float, T: float, r: float, q: float,
                       params: HestonParams) -> None:
    _validate_params(params)
    if not all(np.isfinite(x) for x in (S, K, T, r, q)):
        raise ValueError("contract parameters must be finite")
    if S <= 0.0 or K <= 0.0 or T <= 0.0:
        raise ValueError("Require S > 0, K > 0, and T > 0")


def characteristic_function(u: np.ndarray, T: float, r: float, q: float,
                            params: HestonParams) -> np.ndarray:
    """Albrecher (2007) stable Heston CF for log(S_T / S_0)."""
    _validate_params(params)
    if not np.isfinite(T) or T < 0.0 or not np.isfinite(r) or not np.isfinite(q):
        raise ValueError("T must be finite and non-negative; rates must be finite")
    u = np.asarray(u)
    if not np.all(np.isfinite(u)):
        raise ValueError("frequencies u must be finite")
    if T == 0.0:
        return np.ones_like(u, dtype=complex)
    v0, kappa, theta, xi, rho = params
    iu = 1j * u
    if xi == 0.0:
        integrated_variance = theta * T + (v0 - theta) * (-np.expm1(-kappa * T)) / kappa
        return np.exp(iu * ((r - q) * T - 0.5 * integrated_variance)
                      - 0.5 * u**2 * integrated_variance)
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + (xi * xi) * (iu + u * u))
    g = (b - d) / (b + d)
    exp_dt = np.exp(-d * T)
    C = iu * (r - q) * T + (kappa * theta / (xi * xi)) * (
        (b - d) * T - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))
    )
    D = ((b - d) / (xi * xi)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
    return np.exp(C + D * v0)


def _cumulants(T: float, r: float, q: float, params: HestonParams) -> tuple[float, float]:
    v0, kappa, theta, xi, rho = params
    ekt = exp(-kappa * T)
    c1 = (r - q) * T + (1.0 - ekt) * (theta - v0) / (2.0 * kappa) - 0.5 * theta * T
    c2 = (
        xi * T * kappa * ekt * (v0 - theta) * (8.0 * kappa * rho - 4.0 * xi)
        + kappa * rho * xi * (1.0 - ekt) * (16.0 * theta - 8.0 * v0)
        + 2.0 * theta * kappa * T * (-4.0 * kappa * rho * xi + xi**2 + 4.0 * kappa**2)
        + xi**2 * ((theta - 2.0 * v0) * ekt**2 + theta * (6.0 * ekt - 7.0) + 2.0 * v0)
        + 8.0 * kappa**2 * (v0 - theta) * (1.0 - ekt)
    ) / (8.0 * kappa**3)
    return c1, max(c2, 1e-12)


def cos_price(S: float, K: float, T: float, r: float, q: float,
              params: HestonParams, N: int = 128, L: float = 12.0,
              kind: str = "call") -> float:
    """Fang-Oosterlee (2008) COS method; prices put directly, call via parity."""
    _validate_contract(S, K, T, r, q, params)
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError("N must be an integer >= 2")
    if not np.isfinite(L) or L <= 0.0:
        raise ValueError("L must be finite and positive")
    x = log(S / K)
    c1, c2 = _cumulants(T, r, q, params)
    width = L * sqrt(c2)
    a = min(x + c1 - width, -1e-4)
    b = max(x + c1 + width, 1e-4)

    k = np.arange(N, dtype=float)
    omega = k * pi / (b - a)
    cf = characteristic_function(omega, T, r, q, params)

    # chi_k(a, 0) and psi_k(a, 0) for the put payoff on [a, 0]
    chi = (np.cos(omega * a) - exp(a) - omega * np.sin(omega * a)) / (1.0 + omega**2)
    psi = np.empty(N)
    psi[0] = -a
    psi[1:] = -np.sin(omega[1:] * a) / omega[1:]
    u_put = (2.0 / (b - a)) * (psi - chi)

    weights = np.ones(N)
    weights[0] = 0.5
    put = float(K * exp(-r * T) * np.sum(weights * np.real(cf * np.exp(1j * omega * (x - a))) * u_put))
    if kind == "put":
        return put
    return float(put + S * exp(-q * T) - K * exp(-r * T))


def mc_heston(S: float, K: float, T: float, r: float, q: float,
              params: HestonParams, steps: int = 100, n: int = 50_000,
              scheme: str = "full_truncation", kind: str = "call",
              seed: int = 0) -> tuple[float, float, float]:
    """Return (price, stderr, negative_variance_hit_rate)."""
    _validate_contract(S, K, T, r, q, params)
    if scheme not in ("euler", "full_truncation"):
        raise ValueError("scheme must be 'euler' or 'full_truncation'")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2")
    v0, kappa, theta, xi, rho = params
    rng = np.random.default_rng(seed)
    dt = T / steps
    sdt = sqrt(dt)
    rho_perp = sqrt(1.0 - rho**2)

    logS = np.full(n, log(S))
    v = np.full(n, float(v0))
    neg_hits = 0
    for _ in range(steps):
        z1 = rng.standard_normal(n)
        z2 = rho * z1 + rho_perp * rng.standard_normal(n)
        vp = np.maximum(v, 0.0)
        logS += (r - q - 0.5 * vp) * dt + np.sqrt(vp) * sdt * z1
        v_next = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp) * sdt * z2
        neg_hits += int(np.count_nonzero(v_next < 0.0))
        v = v_next if scheme == "full_truncation" else np.maximum(v_next, 0.0)

    ST = np.exp(logS)
    w = 1.0 if kind == "call" else -1.0
    payoff = exp(-r * T) * np.maximum(w * (ST - K), 0.0)
    price_est = float(payoff.mean())
    stderr = float(payoff.std(ddof=1) / sqrt(n))
    return price_est, stderr, neg_hits / (n * steps)
