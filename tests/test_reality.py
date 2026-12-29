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
    strikes = np.arange(40.0, 220.0, 0.5)
    calls = [price(K=K, **M) for K in strikes]
    x, density = breeden_litzenberger(strikes, calls, M["T"], M["r"])
    assert np.max(np.abs(density - lognormal_pdf(x, **M))) < 1e-5
    assert abs(density.sum() * 0.5 - 1) < 1e-4


def test_hedging_behaviour():
    daily = hedge_pnl()
    weekly = hedge_pnl(every=5)
    assert abs(daily.mean()) < 0.02
    assert weekly.std() > 1.5 * daily.std()
    assert hedge_pnl(fee=0.001).mean() < daily.mean() - 0.1
    jumps = hedge_pnl(jumps=JUMPS)
    assert np.quantile(jumps, 0.01) < np.quantile(daily, 0.01) - 2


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
