"""Theory checks: each test is a property the math says must hold."""
from math import exp

import numpy as np

from src.binomial import crr
from src.bsm import greeks, parity_error, pde_residual, price
from src.iv_solver import implied_vol


def random_params(n=500, seed=42):
    rng = np.random.default_rng(seed)
    low = [50, 50, 0.05, -0.01, 0.05, 0.0]    # S, K, T, r, sigma, q
    high = [150, 150, 3.0, 0.10, 0.80, 0.08]
    return [tuple(map(float, row)) for row in rng.uniform(low, high, (n, 6))]


def test_put_call_parity():
    assert max(abs(parity_error(*p)) for p in random_params()) < 1e-10


def test_no_arbitrage_bounds():
    for S, K, T, r, sigma, q in random_params():
        C = price(S, K, T, r, sigma, q)
        Sd, Kd = S * exp(-q * T), K * exp(-r * T)
        assert max(Sd - Kd, 0) - 1e-10 <= C <= Sd + 1e-10


def test_strike_monotonicity_and_convexity():
    C = np.array([price(100, K, 1, 0.05, 0.2, 0.02) for K in range(40, 201, 2)])
    assert np.all(np.diff(C) <= 1e-12)
    assert np.all(np.diff(C, 2) >= -1e-12)


def test_pde_residual():
    for p in random_params():
        for kind in ("call", "put"):
            assert abs(pde_residual(*p, kind=kind)) < 1e-9


def test_greeks_match_finite_differences():
    base = dict(S=100, K=105, T=0.7, r=0.04, sigma=0.25, q=0.02)
    h = 1e-5
    for kind in ("call", "put"):
        def diff(name):
            up = {**base, name: base[name] + h}
            down = {**base, name: base[name] - h}
            return (price(**up, kind=kind) - price(**down, kind=kind)) / (2 * h)
        g = greeks(**base, kind=kind)
        assert abs(g.delta - diff("S")) < 1e-6
        assert abs(g.vega - diff("sigma")) < 1e-5
        assert abs(g.rho - diff("r")) < 1e-5
        assert abs(g.theta + diff("T")) < 1e-5  # theta = -dV/dT


def test_limits():
    for K in (80, 120):
        assert abs(price(100, K, 1e-10, 0.05, 0.2) - max(100 - K, 0)) < 1e-6
        expected = max(100 - K * exp(-0.05), 0)
        assert abs(price(100, K, 1, 0.05, 1e-8) - expected) < 1e-6


def test_tree_converges_to_bsm():
    for kind in ("call", "put"):
        tree = crr(100, 105, 1, 0.05, 0.2, 2000, 0.02, kind).price
        assert abs(tree - price(100, 105, 1, 0.05, 0.2, 0.02, kind)) < 0.005


def test_american_put_at_least_european():
    for K in (70, 100, 130):
        for T in (0.1, 1.0, 3.0):
            american = crr(100, K, T, 0.05, 0.2, 300, american=True).price
            european = crr(100, K, T, 0.05, 0.2, 300).price
            assert american >= european - 1e-12


def test_exercise_boundary():
    result = crr(100, 100, 1, 0.05, 0.2, 1000, american=True)
    b = result.boundary[~np.isnan(result.boundary)]
    assert np.all(b < 100)
    assert b[-1] > b[0]  # frontier rises towards the strike near expiry


def test_iv_recovers_or_flags():
    for kind in ("call", "put"):
        for K in (20, 50, 80, 100, 120, 200, 500):
            for sigma in (0.1, 0.3, 0.9):
                target = price(100, K, 1, 0.03, sigma, 0.01, kind)
                result = implied_vol(target, 100, K, 1, 0.03, 0.01, kind)
                if result.status == "ok":
                    assert abs(result.sigma - sigma) < 1e-6
                else:
                    assert result.status in ("ill_conditioned", "no_time_value")
                if 80 <= K <= 120:
                    assert result.status == "ok"


def test_iv_rejects_arbitrage_price():
    assert implied_vol(101.0, 100, 100, 1, 0.03).status == "out_of_bounds"


def test_iv_brackets_volatility_above_initial_search_limit():
    target = price(100.0, 100.0, 1.0, 0.0, 10.5)
    result = implied_vol(target, 100.0, 100.0, 1.0, 0.0)
    assert result.status == "ok"
    assert abs(result.sigma - 10.5) < 1e-6
