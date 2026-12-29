"""Save the charts to assets/. Run from the repository root: python -m src.plots"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt
import numpy as np

from .binomial import crr
from .bsm import price
from .greeks_num import error_sweep
from .monte_carlo import european_call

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
    ax.set(xlabel="N (samples for MC, steps for tree)",
           ylabel="pricing error (RMSE for MC)", title="Convergence to Black-Scholes")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "convergence_loglog.png")


def greek_error():
    hs = np.logspace(-12, 0, 121)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, scheme in [("delta", "forward"), ("delta", "central"),
                         ("gamma", "central"), ("vega", "central")]:
        error = error_sweep(name, hs, scheme, **PARAMS)
        best = np.nanargmin(error)
        line, = ax.loglog(hs, error, label=f"{name} {scheme}, h*={hs[best]:.0e}")
        ax.plot(hs[best], error[best], "o", color=line.get_color())
        print(f"{name:6s} {scheme:8s} best h={hs[best]:.1e}  error={error[best]:.1e}")
    ax.set(xlabel="bump size h", ylabel="absolute error",
           title="Finite differences: rounding (left) vs truncation (right)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "greek_error_ucurve.png")


def exercise_boundary():
    params = {**PARAMS, "K": 100.0}
    result = crr(**params, N=2000, kind="put", american=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    # Odd and even steps use different price nodes; keep the higher of each pair.
    boundary = np.fmax(result.boundary[:-1], result.boundary[1:])
    ax.plot(params["T"] - result.times[:-1], boundary, lw=1.2, label="S*(t)")
    ax.axhline(params["K"], ls="--", color="gray", label="strike")
    ax.set(xlabel="time to maturity (years)", ylabel="stock price",
           title="American put: exercise when the stock is below S*")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "american_exercise_boundary.png")


if __name__ == "__main__":
    convergence()
    greek_error()
    exercise_boundary()
    print(f"Charts saved to {ASSETS}")
