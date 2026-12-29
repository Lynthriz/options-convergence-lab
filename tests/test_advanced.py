"""Tests for complex-step, Leisen-Reimer, barriers, LRM, PDE, Heston, and calibration."""
from math import exp

import numpy as np

from src.binomial import crr, crr_averaged, leisen_reimer
from src.bsm import greeks, price
from src.calibration import calibrate_merton, generate_quotes, loss_surface
from src.greeks_num import fd_greek
from src.heston import HestonParams, characteristic_function, cos_price, mc_heston
from src.monte_carlo import (digital_call_delta_exact, digital_call_delta_mc,
                             down_and_out_call_exact, down_and_out_call_mc)
from src.pde import american_put_psor, crank_nicolson, explicit_euler
from src.reality_breaks import JUMPS

P = dict(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2)


def test_complex_step_hits_machine_precision():
    exact = greeks(**P)
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        est = fd_greek(name, 1e-20, scheme="complex", **P)
        assert abs(est - getattr(exact, name)) < 1e-12


def test_leisen_reimer_and_crr_averaged_beat_raw_crr():
    exact = price(**P)
    raw = abs(crr(**P, N=101, kind="call").price - exact)
    avg = abs(crr_averaged(**P, N=100, kind="call") - exact)
    lr = abs(leisen_reimer(**P, N=101, kind="call") - exact)
    assert lr < 1e-4 and lr < raw
    assert avg < raw


def test_barrier_brownian_bridge_unbiased_at_one_step():
    for B in (102.0, 108.0):
        exact = down_and_out_call_exact(S=115.0, K=105.0, B=B, T=1.0, r=0.05, sigma=0.2, q=0.01)
        naive = down_and_out_call_mc(S=115.0, K=105.0, B=B, T=1.0, r=0.05, sigma=0.2, q=0.01,
                                     steps=8, n=120_000, bridge=False, seed=3)
        bb = down_and_out_call_mc(S=115.0, K=105.0, B=B, T=1.0, r=0.05, sigma=0.2, q=0.01,
                                  steps=1, n=120_000, bridge=True, seed=3)
        assert abs(bb.price - exact) < 4 * bb.stderr
        assert abs(naive.price - exact) > 0.10  # discrete monitoring overprices


def test_digital_lrm_beats_pathwise_and_bump():
    exact = digital_call_delta_exact(**P)
    res = digital_call_delta_mc(**P, h=0.05, n=250_000, seed=4)
    assert res["pathwise"].price == 0.0
    assert abs(res["lrm"].price - exact) < 4 * res["lrm"].stderr
    assert res["lrm"].stderr < res["bump_central"].stderr


def test_pde_explicit_blowup_cn_and_psor_three_way():
    exact = price(**P)
    bad = explicit_euler(**P, S_max=420.0, M=120, N_t=300)   # crosses stability limit
    good = explicit_euler(**P, S_max=420.0, M=120, N_t=700)
    cn = crank_nicolson(**P, S_max=420.0, M=400, N_t=400, rannacher=True)
    assert not bad.stable
    assert good.stable and abs(good.price - exact) < 0.05
    assert abs(cn.price - exact) < 0.05

    tree_am = crr(**P, N=800, kind="put", american=True).price
    pde_result = american_put_psor(**P, S_max=420.0, M=200, N_t=160)
    pde_am = pde_result.price
    assert abs(pde_result.times[0]) < 1e-12  # exact expiry is included
    assert pde_result.boundary[0] == P["K"]
    assert abs(pde_result.times[-1] - P["T"]) < 1e-12
    eu_put = price(**P, kind="put")
    assert pde_am >= eu_put - 1e-4
    assert abs(pde_am - tree_am) < 0.05


def test_heston_cf_martingale_cos_and_full_truncation():
    hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
    cf_m = characteristic_function(np.array([-1j]), 1.0, 0.05, 0.0, hp)[0]
    assert abs(cf_m - exp(0.05)) < 1e-10

    # Constant-vol limit (xi -> 0) recovers BSM
    flat = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=-0.5)
    assert abs(cos_price(100, 105, 1.0, 0.05, 0.0, flat, N=160) - price(**P)) < 5e-5
    zero_xi = HestonParams(v0=0.04, kappa=2.0, theta=0.09, xi=0.0, rho=-0.5)
    integrated_variance = (zero_xi.theta * P["T"]
                           + (zero_xi.v0 - zero_xi.theta)
                           * (1.0 - exp(-zero_xi.kappa * P["T"])) / zero_xi.kappa)
    deterministic_vol = (integrated_variance / P["T"]) ** 0.5
    assert abs(cos_price(100, 105, 1.0, 0.05, 0.0, zero_xi, N=256)
               - price(**{**P, "sigma": deterministic_vol})) < 1e-8

    # Full truncation MC matches COS; raw Euler hits negative variance (Feller violated)
    feller_violated = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=0.6, rho=-0.7)
    ref = cos_price(100, 105, 1.0, 0.05, 0.0, feller_violated, N=160)
    mc_ft, se_ft, _ = mc_heston(100, 105, 1.0, 0.05, 0.0, feller_violated,
                                steps=120, n=60_000, scheme="full_truncation", seed=1)
    _, _, neg_rate = mc_heston(100, 105, 1.0, 0.05, 0.0, feller_violated,
                               steps=120, n=10_000, scheme="euler", seed=1)
    assert abs(mc_ft - ref) < 4 * se_ft
    assert neg_rate > 0.01


def test_merton_calibration_recovers_quotes():
    Ks, Ts, quotes = generate_quotes(noise_std=0.0)
    fit = calibrate_merton(100.0, 0.05, Ks, Ts, quotes)
    assert fit.success and fit.rmse < 1e-3
    Z = loss_surface(100.0, 0.05, Ks, Ts, quotes, 0.2, JUMPS["sig_j"],
                     np.array([0.5, 0.75, 1.0]), np.array([-0.15, -0.10, -0.07]))
    assert Z.shape == (3, 3) and Z[1, 1] < 1e-3
