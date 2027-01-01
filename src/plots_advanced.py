"""Reproducible charts for numerical methods, stochastic models, and calibration.

Run this file from the project root, where the ``src`` package is importable:

    python advanced_charts.py --out-dir assets
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable

# The deliverable may live outside the model project. Add the project root when
# either the current directory or a parent of this file contains ``src``.
_SCRIPT_DIR = Path(__file__).resolve().parent
for _candidate in (_SCRIPT_DIR, Path.cwd(), *_SCRIPT_DIR.parents):
    if (_candidate / "src").is_dir():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.calibration import calibrate_merton, generate_quotes, loss_surface
from src.fourier import carr_madan_fft
from src.greeks_num import error_sweep
from src.heston import HestonParams, characteristic_function, cos_price, mc_heston
from src.iv_solver import implied_vol
from src.mlmc import mlmc_asian_call
from src.monte_carlo import asian_call, down_and_out_call_exact, down_and_out_call_mc
from src.pde import american_option_psor, american_put_psor, convergence_study
from src.reality_breaks import (JUMPS, merton_characteristic_function,
                                merton_price)
from src.svi import dupire_local_vol, fit_svi_surface, svi_total_variance


DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "assets"
BASE_PARAMS = {"S": 100.0, "K": 105.0, "T": 1.0, "r": 0.05, "sigma": 0.2}


def _make_output_dir(out_dir: Path) -> Path:
    path = Path(out_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    """Save a figure and always release its Matplotlib resources."""
    path = out_dir / filename
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def _plot_positive_log_series(
    ax: plt.Axes,
    x: Iterable[float],
    y: Iterable[float],
    *,
    label: str,
    marker: str = "o",
    linestyle: str = "-",
) -> None:
    """Plot finite positive values on log axes without passing invalid data through."""
    x_values = np.asarray(tuple(x), dtype=float)
    y_values = np.asarray(tuple(y), dtype=float)
    valid = np.isfinite(x_values) & np.isfinite(y_values) & (x_values > 0) & (y_values > 0)
    if np.any(valid):
        ax.loglog(x_values[valid], y_values[valid], marker=marker, linestyle=linestyle,
                  markersize=4, label=label)


def plot_complex_step_error(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    out_dir = _make_output_dir(out_dir)
    hs_fd = np.logspace(-12, -1, 24)
    hs_cs = np.logspace(-20, -1, 20)

    err_fwd = error_sweep("delta", hs_fd, scheme="forward", **BASE_PARAMS)
    err_cen = error_sweep("delta", hs_fd, scheme="central", **BASE_PARAMS)
    err_cs = error_sweep("delta", hs_cs, scheme="complex", **BASE_PARAMS)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    _plot_positive_log_series(ax, hs_fd, err_fwd, label="Forward finite difference", marker="o", linestyle="--")
    _plot_positive_log_series(ax, hs_fd, err_cen, label="Central finite difference", marker="s")
    _plot_positive_log_series(ax, hs_cs, err_cs, label="Complex-step", marker="^")
    ax.set_title("Delta Error vs. Step Size")
    ax.set_xlabel("Step size, h")
    ax.set_ylabel("Absolute error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return _save_figure(fig, out_dir, "complex_step_error.png")


def plot_pde_convergence_and_psor(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    out_dir = _make_output_dir(out_dir)
    ms, errs, slope = convergence_study(
        **BASE_PARAMS, S_max=400.0, grid_sizes=(40, 80, 160, 320), rannacher=True
    )
    psor = american_put_psor(**BASE_PARAMS, S_max=400.0, M=160, N_t=120)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    _plot_positive_log_series(
        ax1, ms, errs, label=f"CN with Rannacher startup (slope={slope:.2f})", marker="o"
    )
    ax1.set_title("Crank–Nicolson Convergence")
    ax1.set_xlabel("Grid divisions, M = Nₜ")
    ax1.set_ylabel("Absolute error vs. BSM")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    times = np.asarray(psor.times, dtype=float)
    boundary = np.asarray(psor.boundary, dtype=float)
    valid = np.isfinite(times) & np.isfinite(boundary)
    if np.any(valid):
        order = np.argsort(times[valid])
        ax2.plot(times[valid][order], boundary[valid][order], "o-", markersize=4,
                 label="PSOR exercise boundary S*(t)")
    else:
        ax2.text(0.5, 0.5, "No finite exercise-boundary values", ha="center", va="center",
                 transform=ax2.transAxes)
    ax2.axhline(BASE_PARAMS["K"], color="gray", linestyle="--", label="Strike K")
    ax2.set_title("American Put Early-Exercise Boundary")
    ax2.set_xlabel("Time to maturity, t")
    ax2.set_ylabel("Spot price, S*(t)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    return _save_figure(fig, out_dir, "pde_convergence_psor.png")


def plot_barrier_brownian_bridge(
    out_dir: Path = DEFAULT_OUT_DIR, *, n_paths: int = 40_000
) -> Path:
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 2:
        raise ValueError("n_paths must be an integer >= 2")
    out_dir = _make_output_dir(out_dir)
    S, K, B, T, r, sigma = 115.0, 105.0, 102.0, 1.0, 0.05, 0.2
    exact = down_and_out_call_exact(S, K, B, T, r, sigma)
    step_counts = (4, 8, 16, 32, 64)
    naive_results = [
        down_and_out_call_mc(
            S, K, B, T, r, sigma, steps=m, n=n_paths, bridge=False, seed=3
        )
        for m in step_counts
    ]
    bridge = down_and_out_call_mc(
        S, K, B, T, r, sigma, steps=1, n=n_paths, bridge=True, seed=3
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(step_counts, [result.price for result in naive_results],
                yerr=[2.0 * result.stderr for result in naive_results], fmt="o-",
                capsize=3, label="Discrete monitoring, no bridge (±2 SE)")
    ax.axhline(exact, color="black", linestyle="-", label=f"Exact continuous barrier ({exact:.3f})")
    ax.errorbar([1], [bridge.price], yerr=[2.0 * bridge.stderr], fmt="s",
                color="tab:green", capsize=3,
                label=f"One-step Brownian bridge ({bridge.price:.3f} ± 2 SE)")
    ax.set_title("Down-and-Out Call: Monitoring Bias and Brownian Bridge")
    ax.set_xlabel("Discrete monitoring steps")
    ax.set_ylabel("Option price")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return _save_figure(fig, out_dir, "barrier_brownian_bridge.png")


def plot_heston_cos_error(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    out_dir = _make_output_dir(out_dir)
    hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
    ns = np.array([32, 64, 96, 128, 192, 256])
    # A larger expansion gives a more useful reference than using one plotted point.
    reference_n = 2048
    ref = cos_price(100.0, 105.0, 1.0, 0.05, 0.0, hp, N=reference_n)
    errs = np.array([
        abs(cos_price(100.0, 105.0, 1.0, 0.05, 0.0, hp, N=int(n)) - ref)
        for n in ns
    ])

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    # A zero difference is plotted at the smallest positive float so the log axis remains valid.
    ax.semilogy(ns, np.maximum(errs, np.finfo(float).tiny), "o-",
                label=f"Absolute price error vs. N={reference_n}")
    ax.set_title("Heston COS Series Convergence")
    ax.set_xlabel("COS expansion terms, N")
    ax.set_ylabel("Absolute price difference")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return _save_figure(fig, out_dir, "heston_cos_convergence.png")


def plot_merton_loss_contour(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    out_dir = _make_output_dir(out_dir)
    Ks, Ts, quotes = generate_quotes(noise_std=0.0)
    fit = calibrate_merton(100.0, 0.05, Ks, Ts, quotes)
    if not fit.success:
        raise RuntimeError("Merton calibration failed; refusing to mark an unsuccessful fit")

    lam_grid = np.linspace(0.2, 1.5, 25)
    mu_grid = np.linspace(-0.20, -0.02, 25)
    loss = np.asarray(
        loss_surface(100.0, 0.05, Ks, Ts, quotes, 0.2, JUMPS["sig_j"], lam_grid, mu_grid),
        dtype=float,
    )
    expected_shape = (len(lam_grid), len(mu_grid))
    if loss.shape != expected_shape:
        raise ValueError(
            f"loss_surface returned shape {loss.shape}; expected {expected_shape} "
            "(lambda grid, mu grid)"
        )

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    contours = ax.contourf(lam_grid, mu_grid, loss.T, levels=20)
    fig.colorbar(contours, ax=ax, label="RMSE")
    fit_lam = fit.params["lam"]
    fit_mu_j = fit.params["mu_j"]
    ax.plot(fit_lam, fit_mu_j, "r*", markersize=12,
            label=f"Fit (λ={fit_lam:.2f}, μⱼ={fit_mu_j:.2f}, RMSE={fit.rmse:.3g})")
    ax.set_title("Merton Jump-Diffusion Calibration Loss Surface")
    ax.set_xlabel("Jump intensity, λ")
    ax.set_ylabel("Mean jump log-size, μⱼ")
    ax.legend()
    return _save_figure(fig, out_dir, "merton_loss_contour.png")


def plot_fourier_pricer_comparison(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Compare Carr-Madan FFT against independent COS and Merton references."""
    out_dir = _make_output_dir(out_dir)
    strikes = np.linspace(75.0, 135.0, 25)
    hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
    heston_cf = lambda u: characteristic_function(u, 1.0, 0.05, 0.0, hp)
    fft_heston = carr_madan_fft(100.0, 1.0, 0.05, 0.0, strikes, heston_cf, n=8192)
    cos_heston = np.array([
        cos_price(100.0, K, 1.0, 0.05, 0.0, hp, N=2048) for K in strikes
    ])
    merton_cf = lambda u: merton_characteristic_function(
        u, 1.0, 0.05, 0.0, 0.2, **JUMPS
    )
    fft_merton = carr_madan_fft(100.0, 1.0, 0.05, 0.0, strikes, merton_cf, n=8192)
    series_merton = np.array([
        merton_price(100.0, K, 1.0, 0.05, 0.2, **JUMPS) for K in strikes
    ])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(strikes, cos_heston, label="Heston COS reference", linewidth=2)
    axes[0].plot(strikes, fft_heston, "o", markersize=3, label="Carr–Madan FFT")
    axes[0].set(title="Heston prices", xlabel="Strike", ylabel="Call price")
    axes[1].plot(strikes, series_merton, label="Merton Poisson series", linewidth=2)
    axes[1].plot(strikes, fft_merton, "o", markersize=3, label="Carr–Madan FFT")
    axes[1].set(title="Merton prices", xlabel="Strike", ylabel="Call price")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    return _save_figure(fig, out_dir, "fourier_pricer_comparison.png")


def plot_heston_qe_convergence(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Compare QE-M and full-truncation Heston estimates across time steps."""
    out_dir = _make_output_dir(out_dir)
    hp = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=0.6, rho=-0.7)
    ref = cos_price(100.0, 105.0, 1.0, 0.05, 0.0, hp, N=512)
    steps_list = (25, 50, 100, 200)
    results = {}
    for scheme in ("full_truncation", "qe"):
        results[scheme] = [
            mc_heston(100.0, 105.0, 1.0, 0.05, 0.0, hp,
                      steps=steps, n=30_000, scheme=scheme, seed=14)
            for steps in steps_list
        ]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for scheme, marker in (("full_truncation", "o"), ("qe", "s")):
        estimates = [result[0] for result in results[scheme]]
        errors = [2.0 * result[1] for result in results[scheme]]
        label = "QE-M" if scheme == "qe" else "Full truncation"
        ax.errorbar(steps_list, estimates, yerr=errors, marker=marker, capsize=3,
                    label=f"{label} (±2 SE)")
    ax.axhline(ref, color="black", linestyle="--", label=f"COS reference ({ref:.4f})")
    ax.set(xlabel="Variance time steps", ylabel="Call price",
           title="Heston Monte Carlo: QE-M and Full Truncation")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return _save_figure(fig, out_dir, "heston_qe_convergence.png")


def plot_svi_surface_and_local_vol(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Fit SVI slices to synthetic Merton implied vols and display Dupire vol."""
    out_dir = _make_output_dir(out_dir)
    S, r, q = 100.0, 0.05, 0.0
    maturities = np.array([0.25, 0.5, 1.0, 1.5])
    strike_grid = np.linspace(65.0, 145.0, 21)
    strikes = np.tile(strike_grid, (maturities.size, 1))
    implied = np.empty_like(strikes)
    for i, T in enumerate(maturities):
        forward = S * np.exp((r - q) * T)
        for j, K in enumerate(strike_grid):
            kind = "put" if K < forward else "call"
            quote = merton_price(S, K, T, r, 0.2, **JUMPS, kind=kind, q=q)
            result = implied_vol(quote, S, K, T, r, q=q, kind=kind)
            if result.status != "ok":
                raise RuntimeError(f"synthetic quote at T={T:g}, K={K:g} has no usable IV")
            implied[i, j] = result.sigma

    surface = fit_svi_surface(S, r, q, strikes, maturities, implied)
    k_grid = np.linspace(-0.7, 0.7, 181)
    local_k, local_vol = dupire_local_vol(surface, k_grid)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, T in enumerate(maturities):
        forward = S * np.exp((r - q) * T)
        ax1.scatter(np.log(strike_grid / forward), implied[i], s=14)
        ax1.plot(k_grid, np.sqrt(svi_total_variance(k_grid, surface.parameters[i]) / T),
                 label=f"T={T:g}")
    ax1.set(title="Merton synthetic IVs and SVI fits", xlabel="Log-forward moneyness",
            ylabel="Implied volatility")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    image = ax2.pcolormesh(local_k, maturities, local_vol, shading="auto", cmap="viridis")
    fig.colorbar(image, ax=ax2, label="Local volatility")
    diag = surface.diagnostics
    ax2.set(title=("Dupire local volatility\n"
                   f"calendar check: {diag.calendar_arbitrage_free}, "
                   f"butterfly check: {diag.butterfly_arbitrage_free}"),
            xlabel="Log-forward moneyness", ylabel="Maturity (years)")
    return _save_figure(fig, out_dir, "svi_local_volatility.png")


def plot_discrete_dividend_exercise(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Show the early-exercise boundary of an American call around dividends."""
    out_dir = _make_output_dir(out_dir)
    T = 1.0
    dividend_schedule = ((0.25, 12.0), (0.70, 4.0))
    result = american_option_psor(
        100.0, 90.0, T, 0.05, 0.2, kind="call",
        cash_dividends=dividend_schedule, S_max=420.0, M=200, N_t=200,
    )
    calendar_time = T - result.times
    finite = np.isfinite(result.boundary)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if np.any(finite):
        order = np.argsort(calendar_time[finite])
        ax.scatter(calendar_time[finite][order], result.boundary[finite][order],
                   s=24, label="PSOR exercise boundary")
    else:
        ax.text(0.5, 0.5, "No exercise boundary on this grid", ha="center", va="center",
                transform=ax.transAxes)
    for index, (time, amount) in enumerate(dividend_schedule):
        ax.axvline(time, color=f"C{index + 1}", linestyle="--",
                   label=f"Cash dividend {amount:g}")
    ax.axhline(90.0, color="gray", linestyle=":", label="Strike")
    ax.set(xlabel="Calendar time from valuation (years)", ylabel="Spot boundary",
           title="American Call Exercise Around Cash Dividends")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return _save_figure(fig, out_dir, "american_cash_dividend_boundary.png")


def plot_mlmc_efficiency(out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Compare estimated sampling error against simulated path-step work."""
    out_dir = _make_output_dir(out_dir)
    params = dict(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2)
    n0_values = (2_048, 4_096, 8_192, 16_384)
    mlmc_results = [
        mlmc_asian_call(**params, base_steps=8, levels=3, n0=n0, seed=77)
        for n0 in n0_values
    ]
    mc_work = [result.steps_evaluated for result in mlmc_results]
    mc_counts = [max(2, work // 32) for work in mc_work]
    mc_results = [
        asian_call(**params, steps=32, n=count, method="naive", seed=90 + i)
        for i, count in enumerate(mc_counts)
    ]
    mc_work_actual = [count * 32 for count in mc_counts]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.loglog([result.steps_evaluated for result in mlmc_results],
              [result.stderr for result in mlmc_results],
              "o-", label="MLMC, finest grid = 32 steps")
    ax.loglog(mc_work_actual,
              [result.stderr for result in mc_results],
              "s-", label="Ordinary MC, 32 steps")
    ax.set(xlabel="Path-step work", ylabel="Estimated sampling standard error",
           title="Asian Option: Multilevel Monte Carlo Efficiency")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return _save_figure(fig, out_dir, "mlmc_asian_efficiency.png")


def generate_all_advanced_plots(
    out_dir: Path = DEFAULT_OUT_DIR, *, barrier_paths: int = 40_000
) -> list[Path]:
    """Generate every chart and return the saved paths in display order."""
    out_dir = _make_output_dir(out_dir)
    return [
        plot_complex_step_error(out_dir),
        plot_pde_convergence_and_psor(out_dir),
        plot_barrier_brownian_bridge(out_dir, n_paths=barrier_paths),
        plot_heston_cos_error(out_dir),
        plot_merton_loss_contour(out_dir),
        plot_fourier_pricer_comparison(out_dir),
        plot_heston_qe_convergence(out_dir),
        plot_svi_surface_and_local_vol(out_dir),
        plot_discrete_dividend_exercise(out_dir),
        plot_mlmc_efficiency(out_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="directory for generated PNG files (default: assets)")
    parser.add_argument("--barrier-paths", type=int, default=40_000,
                        help="Monte Carlo paths per barrier estimate (default: 40000)")
    args = parser.parse_args()
    for path in generate_all_advanced_plots(args.out_dir, barrier_paths=args.barrier_paths):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
