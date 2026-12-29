"""Numerical behaviour: variance reduction, convergence and finite differences."""
import numpy as np

from src.bsm import greeks, price
from src.greeks_num import error_sweep, fd_greek
from src.monte_carlo import asian_call, european_call, geometric_asian_call

P = dict(S=100, K=105, T=1.0, r=0.05, sigma=0.2)


def test_variance_reduction():
    for seed in range(5):
        naive = european_call(**P, method="naive", seed=seed).stderr
        for method in ("antithetic", "control", "sobol"):
            assert european_call(**P, method=method, seed=seed).stderr < naive


def test_monte_carlo_converges():
    exact = price(**P)
    for method in ("naive", "antithetic", "control", "sobol"):
        result = european_call(**P, n=2**18, method=method, seed=1)
        assert abs(result.price - exact) < 4 * result.stderr
        assert abs(result.price - exact) < 0.15


def test_geometric_asian_one_step_is_european():
    assert abs(geometric_asian_call(**P, steps=1) - price(**P)) < 1e-10


def test_asian_control_variate():
    naive = asian_call(**P, method="naive", seed=2)
    control = asian_call(**P, method="control", seed=2)
    assert control.stderr * 10 < naive.stderr
    assert abs(control.price - naive.price) < 4 * naive.stderr
    assert geometric_asian_call(**P) <= control.price <= price(**P)


def test_finite_difference_greeks():
    exact = greeks(**P)
    steps = dict(delta=1e-3, gamma=1e-2, vega=1e-5, theta=1e-5, rho=1e-5)
    for name, h in steps.items():
        assert abs(fd_greek(name, h, **P) - getattr(exact, name)) < 1e-4


def test_error_is_u_shaped():
    tiny, good, large = error_sweep("delta", [1e-11, 1e-3, 1.0], **P)
    assert good < tiny and good < large


def test_central_beats_forward():
    hs = np.logspace(-10, -1, 50)
    central = np.nanmin(error_sweep("delta", hs, "central", **P))
    forward = np.nanmin(error_sweep("delta", hs, "forward", **P))
    assert central < forward
