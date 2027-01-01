"""Jumps, density recovery, hedging and the CSV loader."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.bsm import price
from src.iv_solver import implied_vol
from src.reality_breaks import (JUMPS, breeden_litzenberger, hedge_pnl, load_prices,
                                lognormal_pdf, merton_price, merton_terminal,
                                rolling_volatility, simulated_prices)

M = dict(S=100, T=0.5, r=0.05, sigma=0.2)


def test_merton_without_jumps_is_bsm():
    value = merton_price(K=105, **M, lam=0, mu_j=-0.1, sig_j=0.15)
    assert abs(value - price(K=105, **M)) < 1e-12


def test_merton_continuous_yield_parity_and_zero_jump_limit():
    q = 0.025
    call = merton_price(K=105, **M, lam=0.75, mu_j=-0.1, sig_j=0.15,
                        q=q, kind="call")
    put = merton_price(K=105, **M, lam=0.75, mu_j=-0.1, sig_j=0.15,
                       q=q, kind="put")
    assert abs(call - put - (M["S"] * np.exp(-q * M["T"])
                             - 105 * np.exp(-M["r"] * M["T"]))) < 1e-10
    no_jumps = merton_price(K=105, **M, lam=0.0, mu_j=-0.1, sig_j=0.15, q=q)
    assert abs(no_jumps - price(K=105, **M, q=q)) < 1e-12


def test_merton_adaptive_series_controls_poisson_tail():
    params = dict(S=100, K=100, T=1.5, r=0.03, sigma=0.2,
                  lam=30.0, mu_j=-0.1, sig_j=0.3)
    adaptive = merton_price(**params)
    long_series = merton_price(**params, terms=120)
    short_series = merton_price(**params, terms=40)
    assert abs(adaptive - long_series) < 1e-9
    assert abs(short_series - long_series) > 1e-5


def test_merton_terminal_respects_dividend_yield_martingale():
    q = 0.02
    terminal = merton_terminal(**M, **JUMPS, q=q, n=200_000, seed=12)
    expected = M["S"] * np.exp((M["r"] - q) * M["T"])
    se = terminal.std(ddof=1) / np.sqrt(terminal.size)
    assert abs(terminal.mean() - expected) < 4 * se


def test_simulator_matches_series():
    strikes = [80, 100, 120]
    terminal = merton_terminal(**M, **JUMPS)
    simulated = simulated_prices(terminal, strikes, M["T"], M["r"])
    exact = [merton_price(K=K, **M, **JUMPS) for K in strikes]
    assert np.allclose(simulated, exact, atol=0.06)


def test_jumps_create_a_skew():
    vols = [implied_vol(merton_price(K=K, **M, **JUMPS), M["S"], K, M["T"], M["r"]).sigma
            for K in (80, 100)]
    assert vols[0] > vols[1] > M["sigma"]


def test_density_recovery():
    q = 0.015
    strikes = np.arange(40.0, 220.0, 0.5)
    calls = [price(K=K, **M, q=q) for K in strikes]
    x, density = breeden_litzenberger(strikes, calls, M["T"], M["r"])
    assert np.max(np.abs(density - lognormal_pdf(x, **M, q=q))) < 1e-5
    assert abs(density.sum() * 0.5 - 1) < 1e-4


def test_hedging_behaviour():
    daily = hedge_pnl()
    weekly = hedge_pnl(every=5)
    assert abs(daily.mean()) < 0.02
    assert weekly.std() > 1.5 * daily.std()
    assert hedge_pnl(fee=0.001).mean() < daily.mean() - 0.1
    jumps = hedge_pnl(jumps=JUMPS)
    assert np.quantile(jumps, 0.01) < np.quantile(daily, 0.01) - 2


def test_dividend_yield_hedge_credits_dividends():
    pnl = hedge_pnl(q=0.02, n=30_000, seed=8)
    assert abs(pnl.mean()) < 0.12


def test_csv_loader_and_rolling_volatility():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.2 / np.sqrt(252), 2000)))
    frame = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=2000),
                          "close": close})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "prices.csv"
        frame.to_csv(path, index=False)
        vol = rolling_volatility(load_prices(path))
    assert abs(vol.mean() - 0.2) < 0.01
