"""Where constant-volatility theory breaks: jumps, fat tails and discrete hedging."""
from math import exp, factorial, log, sqrt

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .bsm import price

# lam: jumps per year; each jump adds N(mu_j, sig_j^2) to the log price.
JUMPS = dict(lam=0.75, mu_j=-0.10, sig_j=0.15)


def _kappa(mu_j, sig_j) -> float:
    return exp(mu_j + 0.5 * sig_j**2) - 1  # mean relative jump size


def merton_terminal(S, T, r, sigma, lam, mu_j, sig_j, n=1_000_000, seed=0):
    """Risk-neutral terminal prices under Merton jump-diffusion."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(lam * T, n)
    jumps = mu_j * counts + sig_j * np.sqrt(counts) * rng.standard_normal(n)
    drift = (r - lam * _kappa(mu_j, sig_j) - 0.5 * sigma**2) * T
    return S * np.exp(drift + sigma * sqrt(T) * rng.standard_normal(n) + jumps)


def merton_price(S, K, T, r, sigma, lam, mu_j, sig_j, kind="call",
                 terms=40) -> float:
    """Merton's series: a Poisson-weighted sum of Black-Scholes prices."""
    k = _kappa(mu_j, sig_j)
    lam2 = lam * (1 + k)
    total = 0.0
    for n in range(terms):
        weight = exp(-lam2 * T) * (lam2 * T) ** n / factorial(n)
        r_n = r - lam * k + n * log(1 + k) / T
        sigma_n = sqrt(sigma**2 + n * sig_j**2 / T)
        total += weight * price(S, K, T, r_n, sigma_n, kind=kind)
    return total


def simulated_prices(terminal, strikes, T, r, kind="call") -> np.ndarray:
    """Discounted average payoff at each strike."""
    w = 1 if kind == "call" else -1
    return np.array([exp(-r * T) * np.maximum(w * (terminal - K), 0).mean()
                     for K in strikes])


def breeden_litzenberger(strikes, calls, T, r):
    """Density f(K) = e^{rT} d2C/dK2 on an evenly spaced strike grid."""
    strikes, calls = np.asarray(strikes), np.asarray(calls)
    h = strikes[1] - strikes[0]
    if not np.allclose(np.diff(strikes), h):
        raise ValueError("strikes must be evenly spaced")
    return strikes[1:-1], exp(r * T) * np.diff(calls, 2) / h**2


def lognormal_pdf(x, S, T, r, sigma) -> np.ndarray:
    mean = log(S) + (r - 0.5 * sigma**2) * T
    sd = sigma * sqrt(T)
    return np.exp(-0.5 * ((np.log(x) - mean) / sd) ** 2) / (x * sd * np.sqrt(2 * np.pi))


def hedge_pnl(S=100.0, K=100.0, T=0.5, r=0.05, sigma=0.2, days=126, every=1,
              fee=0.0, jumps=None, n=20_000, seed=0) -> np.ndarray:
    """Terminal P&L of selling one call and delta-hedging it every `every` days.

    fee is a fraction of the value traded. With jumps, the premium is the fair
    Merton price but the hedger still uses the Black-Scholes delta.
    """
    rng = np.random.default_rng(seed)
    dt = T / days
    drift = (r - 0.5 * sigma**2) * dt
    if jumps:
        drift -= jumps["lam"] * _kappa(jumps["mu_j"], jumps["sig_j"]) * dt
        premium = merton_price(S, K, T, r, sigma, **jumps)
    else:
        premium = price(S, K, T, r, sigma)

    stock = np.full(n, float(S))
    shares = np.zeros(n)
    cash = np.full(n, premium)
    for day in range(days):
        if day % every == 0:
            tau = T - day * dt
            d1 = (np.log(stock / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt(tau))
            trade = ndtr(d1) - shares
            cash -= trade * stock + fee * np.abs(trade) * stock
            shares += trade
        move = drift + sigma * sqrt(dt) * rng.standard_normal(n)
        if jumps:
            counts = rng.poisson(jumps["lam"] * dt, n)
            move += (jumps["mu_j"] * counts
                     + jumps["sig_j"] * np.sqrt(counts) * rng.standard_normal(n))
        stock = stock * np.exp(move)
        cash *= exp(r * dt)
    liquidation = shares * stock * (1 - fee)
    return cash + liquidation - np.maximum(stock - K, 0.0)


def load_prices(path) -> pd.Series:
    """Daily closes from a local CSV with columns "date" and "close"."""
    frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    return frame.set_index("date")["close"]


def rolling_volatility(prices: pd.Series, window: int = 21) -> pd.Series:
    """Annualised rolling volatility of daily log returns (252 trading days)."""
    returns = np.log(prices).diff()
    return (returns.rolling(window).std() * sqrt(252)).dropna()
