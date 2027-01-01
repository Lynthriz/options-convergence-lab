# options-convergence-lab

![CI](https://github.com/Lynthriz/options-convergence-lab/actions/workflows/ci.yml/badge.svg)

A personal coding lab I put together to test option pricing theory numerically and see how different methods behave in practice. Everything uses synthetic data. This is for learning and experimentation, not financial advice or a trading setup.

## What's Inside

- **Foundations & implied vol:** Black-Scholes-Merton prices and analytical Greeks, plus an implied volatility solver with Newton-Raphson and a Brent fallback.
- **Lattice models:** CRR, averaged CRR, and Leisen-Reimer binomial trees for European and American options, with continuous dividend-yield support.
- **Monte Carlo:** Variance reduction techniques, arithmetic Asian calls, barrier options, digital-call Greeks, Heston QE-M simulation, and a coupled multilevel Asian estimator.
- **PDE solvers:** Explicit and Crank-Nicolson finite-difference solvers, PSOR for American puts and calls, and event-driven cash dividends in the American-option solver.
- **Stochastic volatility & jumps:** Heston COS and Carr-Madan FFT pricing, Euler/full-truncation/QE-M simulation, Merton jump-diffusion pricing, calibration, and loss-surface exploration.
- **Volatility surfaces:** Per-expiry SVI fits, sampled calendar and butterfly arbitrage diagnostics, and Dupire local volatility.
- **Greeks & checks:** Finite-difference and complex-step Greeks, implied-volatility skews, Breeden-Litzenberger densities, cross-pricer benchmarks, and convergence checks.
- **Hedging & sanity checks:** Discrete delta hedging with transaction costs, dividends, and jumps, backed by tests for put-call parity, no-arbitrage bounds, PDE consistency, and convergence.

Continuous dividend yield is available as `q` (default `0`) across the pricing
models, including Merton jump pricing and calibration. The Merton series chooses
its default number of terms to keep the omitted Poisson tail below `1e-12`;
pass `terms=` to request a fixed truncation for convergence experiments.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

## Run the demos

Run the summary and generate the standard charts:

```bash
python -m src.run_demo
```

Pass a CSV with `date,close` columns to also print rolling historical volatility:

```bash
python -m src.run_demo prices.csv
```

Generate the advanced comparison charts:

```bash
python -m src.plots_advanced --out-dir assets --barrier-paths 40000
```

## Charts

![Convergence](assets/convergence_loglog.png)
![Finite-difference error](assets/greek_error_ucurve.png)
![Exercise boundary](assets/american_exercise_boundary.png)
![Volatility skew and density](assets/vol_smile_and_pdf.png)
![Delta hedging P&L](assets/delta_hedge_pnl.png)

![Barrier monitoring and Brownian bridge](assets/barrier_brownian_bridge.png)
![Complex-step error](assets/complex_step_error.png)
![PDE convergence and PSOR boundary](assets/pde_convergence_psor.png)
![Heston COS convergence](assets/heston_cos_convergence.png)
![Merton calibration loss surface](assets/merton_loss_contour.png)
![Fourier pricer comparison](assets/fourier_pricer_comparison.png)
![Heston QE-M convergence](assets/heston_qe_convergence.png)
![SVI fits and Dupire local volatility](assets/svi_local_volatility.png)
![American call boundary with cash dividends](assets/american_cash_dividend_boundary.png)
![Asian MLMC efficiency](assets/mlmc_asian_efficiency.png)

See [docs/MATH_NOTES.md](docs/MATH_NOTES.md) for the model assumptions and numerical details.
