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
    """Return (price, stderr, negative_variance_hit_rate).

    ``scheme='qe'`` uses Andersen's quadratic-exponential variance transition
    and the martingale-corrected QE-M log-stock step. Its variance transitions
    are non-negative by construction, so its negative-hit rate is zero.
    """
    _validate_contract(S, K, T, r, q, params)
    if scheme not in ("euler", "full_truncation", "qe"):
        raise ValueError("scheme must be 'euler', 'full_truncation', or 'qe'")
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
    if scheme == "qe" and xi > 0.0:
        gamma1 = gamma2 = 0.5
        rho_over_xi = rho / xi
        k1 = gamma1 * dt * (kappa * rho_over_xi - 0.5) - rho_over_xi
        k2 = gamma2 * dt * (kappa * rho_over_xi - 0.5) + rho_over_xi
        k3 = gamma1 * dt * (1.0 - rho**2)
        k4 = gamma2 * dt * (1.0 - rho**2)
        mgf_argument = k2 + 0.5 * k4

    for _ in range(steps):
        if scheme == "qe" and xi == 0.0:
            decay = exp(-kappa * dt)
            integrated_v = theta * dt + (v - theta) * (1.0 - decay) / kappa
            integrated_v = np.maximum(integrated_v, 0.0)
            logS += ((r - q) * dt - 0.5 * integrated_v
                     + np.sqrt(integrated_v) * rng.standard_normal(n))
            v = theta + (v - theta) * decay
            continue

        if scheme == "qe":
            decay = exp(-kappa * dt)
            mean = theta + (v - theta) * decay
            variance = (v * xi**2 * decay * (1.0 - decay) / kappa
                        + theta * xi**2 * (1.0 - decay)**2 / (2.0 * kappa))
            mean = np.maximum(mean, 0.0)
            variance = np.maximum(variance, 0.0)
            psi = np.divide(variance, mean**2, out=np.zeros_like(mean), where=mean > 0.0)
            quadratic = psi <= 1.5
            v_next = np.zeros(n)
            log_mgf = np.zeros(n)
            deterministic = quadratic & (psi <= np.finfo(float).eps)
            v_next[deterministic] = mean[deterministic]
            log_mgf[deterministic] = mgf_argument * mean[deterministic]

            stochastic_quadratic = quadratic & ~deterministic
            if np.any(stochastic_quadratic):
                psi_q = psi[stochastic_quadratic]
                two_over_psi = 2.0 / psi_q
                b2 = two_over_psi - 1.0 + np.sqrt(two_over_psi) * np.sqrt(two_over_psi - 1.0)
                a = mean[stochastic_quadratic] / (1.0 + b2)
                z_v = rng.standard_normal(np.count_nonzero(stochastic_quadratic))
                v_next[stochastic_quadratic] = a * (np.sqrt(b2) + z_v)**2
                denom = 1.0 - 2.0 * a * mgf_argument
                if np.any(denom <= 0.0):
                    raise ValueError("QE-M moment correction is not finite; increase steps")
                log_mgf[stochastic_quadratic] = (-0.5 * np.log(denom)
                                                 + mgf_argument * a * b2 / denom)

            exponential = ~quadratic
            if np.any(exponential):
                psi_e = psi[exponential]
                p = (psi_e - 1.0) / (psi_e + 1.0)
                beta = (1.0 - p) / mean[exponential]
                denominator = beta - mgf_argument
                if np.any(denominator <= 0.0):
                    raise ValueError("QE-M moment correction is not finite; increase steps")
                u_v = rng.random(np.count_nonzero(exponential))
                exp_v = np.zeros_like(u_v)
                positive = u_v > p
                exp_v[positive] = np.log((1.0 - p[positive])
                                         / (1.0 - u_v[positive])) / beta[positive]
                v_next[exponential] = exp_v
                mgf = p + (1.0 - p) * beta / denominator
                log_mgf[exponential] = np.log(mgf)

            k0 = -(k1 + 0.5 * k3) * v - log_mgf
            stock_variance = np.maximum(k3 * v + k4 * v_next, 0.0)
            logS += ((r - q) * dt + k0 + k1 * v + k2 * v_next
                     + np.sqrt(stock_variance) * rng.standard_normal(n))
            v = v_next
            continue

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
