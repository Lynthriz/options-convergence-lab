"""Save the charts to assets/. Run from the repository root: python -m src.plots"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt
import numpy as np

from .binomial import crr
from .bsm import price
from .greeks_num import error_sweep
from .iv_solver import implied_vol
from .monte_carlo import european_call
from .reality_breaks import (JUMPS, breeden_litzenberger, hedge_pnl, lognormal_pdf,
                             merton_price, merton_terminal, simulated_prices)

ASSETS = Path(__file__).resolve().parents[1] / "assets"
PARAMS = dict(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2)


def _save(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=150)
    plt.close(fig)


def convergence(seeds=50):
    exact = price(**PARAMS)
    ns = 2 ** np.arange(8, 17)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, label in [("naive", "Naive MC"), ("antithetic", "Antithetic"),
                          ("control", "Control variate"), ("sobol", "Sobol QMC")]:
        rmse = [np.sqrt(np.mean([
            (european_call(**PARAMS, n=int(n), method=method, seed=s).price
             - exact) ** 2 for s in range(seeds)])) for n in ns]
        slope = np.polyfit(np.log(ns), np.log(rmse), 1)[0]
        ax.loglog(ns, rmse, "o-", label=f"{label} (slope {slope:.2f})")
        print(f"{label:16s} slope {slope:6.2f}  RMSE at N={ns[-1]}: {rmse[-1]:.2e}")
    steps = np.unique(np.geomspace(16, 4096, 60).astype(int))
    error = [abs(crr(**PARAMS, N=int(N), kind="call").price - exact) for N in steps]
    ax.loglog(steps, error, ".", color="black", label="CRR tree")
    # Theoretical reference slopes
    ax.loglog(ns, 6.0 * ns**-0.5, "--", color="gray", alpha=0.6, label=r"$O(N^{-1/2})$")
    ax.loglog(ns, 20.0 * ns**-1.0, ":", color="gray", alpha=0.6, label=r"$O(N^{-1})$")
    ax.set(xlabel="N (samples for MC, steps for tree)",
           ylabel="pricing error (RMSE for MC)", title="Convergence to Black-Scholes")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "convergence_loglog.png")


def greek_error():
    hs = np.logspace(-20, 0, 201)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, scheme in [("delta", "forward"), ("delta", "central"),
                         ("delta", "complex"), ("gamma", "central"),
                         ("gamma", "complex"), ("vega", "central")]:
        error = error_sweep(name, hs, scheme, **PARAMS)
        # Floor exact zeros slightly below axis minimum so loglog shows them cleanly
        plot_err = np.where(error == 0.0, 1e-17, error)
        best = np.nanargmin(error)
        label = f"{name} {scheme}, h*={hs[best]:.0e}"
        line, = ax.loglog(hs, plot_err, label=label)
        ax.plot(hs[best], plot_err[best], "o", color=line.get_color())
        print(f"{name:6s} {scheme:8s} best h={hs[best]:.1e}  error={error[best]:.1e}")
    ax.set_ylim(1e-18, 1e1)
    ax.set(xlabel="bump size h", ylabel="absolute error",
           title="Finite differences (U-curve) vs. complex-step (no cancellation)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "greek_error_ucurve.png")


def exercise_boundary():
    params = {**PARAMS, "K": 100.0}
    result = crr(**params, N=2000, kind="put", american=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    # Odd and even steps use different price nodes; keep the higher of each pair.
    boundary = np.fmax(result.boundary[:-1], result.boundary[1:])
    time_to_maturity = params["T"] - result.times[:-1]
    order = np.argsort(time_to_maturity)
    ax.plot(time_to_maturity[order], boundary[order], lw=1.2, label="S*(t)")
    ax.axhline(params["K"], ls="--", color="gray", label="strike")
    ax.set(xlabel="time to maturity (years)", ylabel="stock price",
           title="American put: exercise when the stock is below S*")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "american_exercise_boundary.png")


def smile_and_density():
    S, T, r, sigma = 100.0, 0.5, 0.05, 0.2
    terminal = merton_terminal(S, T, r, sigma, **JUMPS)
    forward = S * np.exp(r * T)

    def iv(value, K, kind):
        result = implied_vol(value, S, K, T, r, kind=kind)
        return result.sigma if result.status == "ok" else np.nan

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    fine, coarse = np.arange(70, 141), np.arange(70, 141, 5)
    for strikes, simulated in [(fine, False), (coarse, True)]:
        vols = []
        for K in strikes:
            kind = "put" if K < forward else "call"  # out-of-the-money side
            value = (simulated_prices(terminal, [K], T, r, kind)[0] if simulated
                     else merton_price(S, K, T, r, sigma, **JUMPS, kind=kind))
            vols.append(iv(value, K, kind))
        if simulated:
            left.plot(strikes, vols, "o", label="simulated prices")
        else:
            left.plot(strikes, vols, label="Merton series")
    left.axhline(sigma, ls="--", color="gray", label="diffusion sigma")
    left.set(xlabel="strike", ylabel="implied volatility", title="Jumps create a skew")

    strikes = np.arange(50.0, 161.0, 2.0)
    x, density = breeden_litzenberger(
        strikes, simulated_prices(terminal, strikes, T, r), T, r)
    atm = iv(merton_price(S, S, T, r, sigma, **JUMPS), S, "call")
    right.plot(x, density, label="recovered (jumps)")
    right.plot(x, lognormal_pdf(x, S, T, r, atm), "--", label="log-normal, ATM vol")
    right.set(xlabel="terminal price", ylabel="density",
              title="Breeden-Litzenberger density")
    for ax in (left, right):
        ax.legend()
        ax.grid(alpha=0.3)
    _save(fig, "vol_smile_and_pdf.png")


HEDGES = {
    "daily": dict(every=1),
    "weekly": dict(every=5),
    "daily, 0.1% fee": dict(every=1, fee=0.001),
    "weekly, 0.1% fee": dict(every=5, fee=0.001),
    "daily, jumps": dict(every=1, jumps=JUMPS),
}


def delta_hedging():
    results = {name: hedge_pnl(**setup) for name, setup in HEDGES.items()}
    print(f"{'hedge':18s}{'mean':>8s}{'std':>8s}{'1% quantile':>13s}")
    for name, pnl in results.items():
        print(f"{name:18s}{pnl.mean():8.3f}{pnl.std():8.3f}{np.quantile(pnl, 0.01):13.3f}")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    panels = [("Rebalancing", ["daily", "weekly"]),
              ("Transaction costs", ["daily, 0.1% fee", "weekly, 0.1% fee"]),
              ("Jumps", ["daily", "daily, jumps"])]
    bins = np.linspace(-8, 5, 90)
    for ax, (title, names) in zip(axes, panels):
        for name in names:  # clip so that tail losses stay visible in the end bin
            ax.hist(np.clip(results[name], bins[0], bins[-1]), bins=bins,
                    density=True, alpha=0.6, label=name)
        ax.set(title=title, xlabel="hedging P&L (end bins include outliers)", yscale="log")
        ax.legend(fontsize=8)
    _save(fig, "delta_hedge_pnl.png")


def main():
    convergence()
    greek_error()
    smile_and_density()
    delta_hedging()
    exercise_boundary()
    print(f"Charts saved to {ASSETS}")


if __name__ == "__main__":
    main()
