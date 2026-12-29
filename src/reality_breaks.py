"""Where constant-volatility theory breaks: jumps, fat tails and discrete hedging."""
from math import exp, log, sqrt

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
    if not all(np.isfinite(x) for x in (S, T, r, sigma, lam, mu_j, sig_j)):
        raise ValueError("Merton parameters must be finite")
    if S <= 0.0 or T <= 0.0 or sigma < 0.0 or lam < 0.0 or sig_j < 0.0:
        raise ValueError("Require S > 0, T > 0, sigma >= 0, lam >= 0, and sig_j >= 0")
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2")
    rng = np.random.default_rng(seed)
    counts = rng.poisson(lam * T, n)
    jumps = mu_j * counts + sig_j * np.sqrt(counts) * rng.standard_normal(n)
    drift = (r - lam * _kappa(mu_j, sig_j) - 0.5 * sigma**2) * T
    return S * np.exp(drift + sigma * sqrt(T) * rng.standard_normal(n) + jumps)


def merton_price(S, K, T, r, sigma, lam, mu_j, sig_j, kind="call",
                 terms=40) -> float:
    """Merton's series: a Poisson-weighted sum of Black-Scholes prices."""
    if not all(np.isfinite(x) for x in (S, K, T, r, sigma, lam, mu_j, sig_j)):
        raise ValueError("Merton parameters must be finite")
    if S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma < 0.0 or lam < 0.0 or sig_j < 0.0:
        raise ValueError("Require S, K, T > 0 and sigma, lam, sig_j >= 0")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not isinstance(terms, (int, np.integer)) or terms < 1:
        raise ValueError("terms must be a positive integer")
    k = _kappa(mu_j, sig_j)
    lam2 = lam * (1 + k)
    total = 0.0
    weight = exp(-lam2 * T)
    for n in range(terms):
        r_n = r - lam * k + n * log(1 + k) / T
        sigma_n = sqrt(sigma**2 + n * sig_j**2 / T)
        total += weight * price(S, K, T, r_n, sigma_n, kind=kind)
        weight *= lam2 * T / (n + 1)
    return total


def simulated_prices(terminal, strikes, T, r, kind="call") -> np.ndarray:
    """Discounted average payoff at each strike."""
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not np.isfinite(T) or T <= 0.0 or not np.isfinite(r):
        raise ValueError("T must be positive and r must be finite")
    terminal = np.asarray(terminal, dtype=float)
    strikes = np.asarray(strikes, dtype=float)
    if terminal.ndim != 1 or terminal.size == 0 or not np.all(np.isfinite(terminal)):
        raise ValueError("terminal must be a non-empty finite one-dimensional array")
    if strikes.ndim != 1 or not np.all(np.isfinite(strikes)) or np.any(strikes <= 0.0):
        raise ValueError("strikes must be a finite one-dimensional array of positive values")
    w = 1 if kind == "call" else -1
    return np.array([exp(-r * T) * np.maximum(w * (terminal - K), 0).mean()
                     for K in strikes])


def breeden_litzenberger(strikes, calls, T, r):
    """Density f(K) = e^{rT} d2C/dK2 on an evenly spaced strike grid."""
    strikes, calls = np.asarray(strikes, dtype=float), np.asarray(calls, dtype=float)
    if (strikes.ndim != 1 or calls.ndim != 1 or len(strikes) < 3
            or len(strikes) != len(calls)):
        raise ValueError("strikes and calls must be one-dimensional, equally sized, and length >= 3")
    if not np.all(np.isfinite(strikes)) or not np.all(np.isfinite(calls)):
        raise ValueError("strikes and calls must be finite")
    h = strikes[1] - strikes[0]
    if h <= 0.0 or not np.allclose(np.diff(strikes), h, rtol=1e-10, atol=1e-12):
        raise ValueError("strikes must be strictly increasing and evenly spaced")
    if not np.isfinite(T) or T <= 0.0 or not np.isfinite(r):
        raise ValueError("T must be positive and r must be finite")
    return strikes[1:-1], exp(r * T) * np.diff(calls, 2) / h**2


def lognormal_pdf(x, S, T, r, sigma) -> np.ndarray:
    if not all(np.isfinite(v) for v in (S, T, r, sigma)) or S <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("Require finite S > 0, T > 0, sigma > 0, and finite r")
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0.0) or not np.all(np.isfinite(x)):
        raise ValueError("x must contain finite positive values")
    mean = log(S) + (r - 0.5 * sigma**2) * T
    sd = sigma * sqrt(T)
    return np.exp(-0.5 * ((np.log(x) - mean) / sd) ** 2) / (x * sd * np.sqrt(2 * np.pi))


def hedge_pnl(S=100.0, K=100.0, T=0.5, r=0.05, sigma=0.2, days=126, every=1,
              fee=0.0, jumps=None, n=20_000, seed=0) -> np.ndarray:
    """Terminal P&L of selling one call and delta-hedging it every `every` days.

    fee is a fraction of the value traded. With jumps, the premium is the fair
    Merton price but the hedger still uses the Black-Scholes delta.
    """
    if not all(np.isfinite(x) for x in (S, K, T, r, sigma, fee)):
        raise ValueError("hedge parameters must be finite")
    if S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0 or not 0.0 <= fee < 1.0:
        raise ValueError("Require S, K, T, sigma > 0 and fee in [0, 1)")
    if (not isinstance(days, (int, np.integer)) or days < 1
            or not isinstance(every, (int, np.integer)) or every < 1
            or not isinstance(n, (int, np.integer)) or n < 2):
        raise ValueError("days and every must be positive integers; n must be an integer >= 2")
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
    frame = pd.read_csv(path)
    missing = {"date", "close"} - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["close"] = pd.to_numeric(frame["close"], errors="raise")
    frame = frame.sort_values("date")
    closes = frame["close"].to_numpy(dtype=float)
    if (frame.empty or frame["date"].isna().any() or frame["date"].duplicated().any()
            or not np.all(np.isfinite(closes)) or np.any(closes <= 0.0)):
        raise ValueError("CSV must contain unique dates and finite positive closing prices")
    return frame.set_index("date")["close"]


def rolling_volatility(prices: pd.Series, window: int = 21) -> pd.Series:
    """Annualised rolling volatility of daily log returns (252 trading days)."""
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer >= 2")
    if prices.empty or (prices <= 0.0).any() or not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise ValueError("prices must be non-empty, finite, and positive")
    returns = np.log(prices).diff()
    return (returns.rolling(window).std() * sqrt(252)).dropna()
