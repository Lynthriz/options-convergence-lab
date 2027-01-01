"""Tests for complex-step, Leisen-Reimer, barriers, LRM, PDE, Heston, and calibration."""
from math import exp

import numpy as np

from src.binomial import crr, crr_averaged, leisen_reimer
from src.bsm import greeks, price
from src.calibration import calibrate_merton, generate_quotes, loss_surface
from src.fourier import carr_madan_fft
from src.greeks_num import fd_greek
from src.heston import HestonParams, characteristic_function, cos_price, mc_heston
from src.monte_carlo import (digital_call_delta_exact, digital_call_delta_mc,
                             down_and_out_call_exact, down_and_out_call_mc,
                             european_call)
from src.mlmc import mlmc_asian_call
from src.pde import (american_option_psor, american_put_psor, crank_nicolson,
                     explicit_euler)
from src.reality_breaks import JUMPS, merton_characteristic_function, merton_price
from src.svi import dupire_local_vol, fit_svi_surface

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


def test_merton_calibration_and_loss_surface_use_dividend_yield():
    q = 0.02
    Ks, Ts, quotes = generate_quotes(noise_std=0.0, q=q)
    fit = calibrate_merton(100.0, 0.05, Ks, Ts, quotes, q=q, n_starts=3)
    assert fit.success and fit.rmse < 1e-3
    Z = loss_surface(100.0, 0.05, Ks, Ts, quotes, 0.2, JUMPS["sig_j"],
                     np.array([0.5, 0.75, 1.0]),
                     np.array([-0.15, -0.10, -0.07]), q=q)
    assert Z.shape == (3, 3) and Z[1, 1] < 1e-3


def test_dividend_yield_consistency_across_pricers():
    q = 0.025
    exact = price(**P, q=q)
    mc = european_call(**P, q=q, n=2**17, seed=5)
    cn = crank_nicolson(**P, q=q, S_max=420.0, M=240, N_t=240)
    flat_heston = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.0, rho=-0.5)
    cos = cos_price(P["S"], P["K"], P["T"], P["r"], q, flat_heston, N=256)
    assert abs(mc.price - exact) < 4 * mc.stderr
    assert abs(cn.price - exact) < 0.06
    assert abs(cos - exact) < 1e-8


def test_carr_madan_fft_matches_bsm_heston_and_merton():
    q = 0.02
    def bsm_cf(u):
        return np.exp(1j * u * (P["r"] - q - 0.5 * P["sigma"]**2) * P["T"]
                      - 0.5 * P["sigma"]**2 * u**2 * P["T"])

    strikes = np.array([85.0, 100.0, 115.0])
    fft_bsm = carr_madan_fft(P["S"], P["T"], P["r"], q, strikes, bsm_cf, n=8192)
    fft_bsm_put = carr_madan_fft(P["S"], P["T"], P["r"], q, strikes,
                                 bsm_cf, n=8192, kind="put")
    exact_bsm = np.array([price(P["S"], K, P["T"], P["r"], P["sigma"], q)
                          for K in strikes])
    assert np.max(np.abs(fft_bsm - exact_bsm)) < 2e-3
    exact_put = np.array([price(P["S"], K, P["T"], P["r"], P["sigma"], q, "put")
                          for K in strikes])
    assert np.max(np.abs(fft_bsm_put - exact_put)) < 2e-3

    hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
    heston_cf = lambda u: characteristic_function(u, P["T"], P["r"], q, hp)
    fft_heston = carr_madan_fft(P["S"], P["T"], P["r"], q, strikes,
                                heston_cf, n=8192)
    exact_heston = np.array([cos_price(P["S"], K, P["T"], P["r"], q, hp, N=512)
                             for K in strikes])
    assert np.max(np.abs(fft_heston - exact_heston)) < 3e-3

    merton_cf = lambda u: merton_characteristic_function(
        u, P["T"], P["r"], q, P["sigma"], **JUMPS
    )
    assert abs(merton_cf(np.array([-1j]))[0] - np.exp((P["r"] - q) * P["T"])) < 1e-10
    fft_merton = carr_madan_fft(P["S"], P["T"], P["r"], q, strikes,
                                merton_cf, n=8192)
    exact_merton = np.array([merton_price(P["S"], K, P["T"], P["r"],
                                          P["sigma"], **JUMPS, q=q)
                             for K in strikes])
    assert np.max(np.abs(fft_merton - exact_merton)) < 3e-3


def test_heston_qe_m_is_nonnegative_and_prices_well():
    hp = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=0.6, rho=-0.7)
    reference = cos_price(P["S"], P["K"], P["T"], P["r"], 0.015, hp, N=256)
    estimate, stderr, negative_rate = mc_heston(
        P["S"], P["K"], P["T"], P["r"], 0.015, hp,
        steps=100, n=60_000, scheme="qe", seed=11,
    )
    assert negative_rate == 0.0
    assert abs(estimate - reference) < 4.5 * stderr


def test_discrete_dividend_psor_handles_american_calls_and_puts():
    base_put = american_put_psor(**P, S_max=420.0, M=100, N_t=80)
    generic_put = american_option_psor(**P, S_max=420.0, M=100, N_t=80)
    assert abs(base_put.price - generic_put.price) < 1e-8

    call = american_option_psor(
        S=100.0, K=90.0, T=1.0, r=0.05, sigma=0.2, kind="call",
        cash_dividends=((0.25, 12.0),), S_max=420.0, M=120, N_t=100,
    )
    assert call.price >= max(100.0 - 90.0, 0.0) - 1e-8
    assert np.any(np.isfinite(call.boundary))
    assert call.boundary[0] == 90.0
    no_dividend_call = american_option_psor(
        S=100.0, K=90.0, T=1.0, r=0.05, sigma=0.2, kind="call",
        S_max=420.0, M=120, N_t=100,
    )
    assert call.price <= no_dividend_call.price + 0.03
    put = american_option_psor(
        S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2, kind="put",
        cash_dividends=((0.25, 5.0), (0.7, 3.0)),
        S_max=420.0, M=120, N_t=100,
    )
    assert put.price >= max(105.0 - 100.0, 0.0) - 1e-8
    no_dividend_put = american_option_psor(
        S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2, kind="put",
        S_max=420.0, M=120, N_t=100,
    )
    assert put.price >= no_dividend_put.price


def test_svi_checks_and_dupire_recover_flat_volatility():
    maturities = np.array([0.25, 0.5, 1.0, 1.5])
    strike_grid = np.array([70, 80, 90, 100, 110, 120, 140], dtype=float)
    strikes = np.tile(strike_grid, (len(maturities), 1))
    vols = np.full_like(strikes, 0.2)
    surface = fit_svi_surface(100.0, 0.03, 0.01, strikes, maturities, vols)
    assert np.max(surface.rmse) < 1e-6
    assert surface.diagnostics.calendar_arbitrage_free
    assert surface.diagnostics.butterfly_arbitrage_free
    k_grid, local_vol = dupire_local_vol(surface, np.linspace(-0.5, 0.5, 51))
    assert k_grid.shape == (51,)
    assert np.all(np.isfinite(local_vol))
    assert np.max(np.abs(local_vol - 0.2)) < 2e-3


def test_mlmc_asian_matches_finest_level_monte_carlo():
    from src.monte_carlo import asian_call

    mlmc = mlmc_asian_call(**P, base_steps=8, levels=3, n0=4096, seed=9)
    reference = asian_call(**P, steps=32, n=30_000, method="naive", seed=10)
    combined_error = np.hypot(mlmc.stderr, reference.stderr)
    assert abs(mlmc.price - reference.price) < 4.0 * combined_error
    assert mlmc.finest_steps == 32
    assert mlmc.steps_evaluated < 30_000 * mlmc.finest_steps

    plain = asian_call(**P, steps=32, n=mlmc.steps_evaluated // 32,
                       method="naive", seed=90)
    assert mlmc.stderr < plain.stderr
