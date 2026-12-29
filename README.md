# options-convergence-lab

![CI](https://github.com/Lynthriz/options-convergence-lab/actions/workflows/ci.yml/badge.svg)

A personal coding lab I put together to test option pricing theory numerically and see how different methods behave in practice. Everything uses synthetic data. This is for learning and experimentation, not financial advice or a trading setup.

## What's Inside

- **Foundations & implied vol:** Black-Scholes-Merton prices and analytical Greeks, plus an implied volatility solver with Newton-Raphson and a Brent fallback.
- **Lattice models:** CRR, averaged CRR, and Leisen-Reimer binomial trees for European and American options.
- **Monte Carlo:** Variance reduction techniques, arithmetic Asian calls, barrier options, and digital-call Greeks.
- **PDE solvers:** Explicit and Crank-Nicolson finite-difference solvers, along with PSOR for American puts.
- **Stochastic volatility & jumps:** Heston pricing using a COS Fourier expansion and two variance simulation schemes; Merton jump-diffusion pricing, calibration, and loss-surface exploration.
- **Greeks & surfaces:** Finite-difference and complex-step Greeks with step-size error sweeps, implied-volatility skews, and Breeden-Litzenberger densities.
- **Hedging & sanity checks:** Discrete delta hedging with transaction costs and jumps, backed by tests for put-call parity, no-arbitrage bounds, PDE consistency, and convergence.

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

See [docs/MATH_NOTES.md](docs/MATH_NOTES.md) for the model assumptions and numerical details.
