# options-convergence-lab

![CI](https://github.com/Lynthriz/options-convergence-lab/actions/workflows/ci.yml/badge.svg)

Educational lab that numerically checks option pricing theory. Synthetic data only;
not financial advice or a trading system.

## Features
- Black-Scholes-Merton prices and analytical Greeks
- Implied volatility solver (Newton-Raphson with Brent fallback)
- CRR binomial tree for European and American options
- Monte Carlo: antithetic, control variate and Sobol; arithmetic Asian call
- Finite-difference Greeks with a step-size error sweep
- Merton jump-diffusion, implied volatility skew and Breeden-Litzenberger density
- Delta hedging with discrete rebalancing, transaction costs and jumps
- Tests for parity, no-arbitrage bounds, the pricing PDE and convergence

## Run
    python -m venv .venv
    source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    pytest

## Charts
Regenerate with `python -m src.run_demo`. Add a CSV path (columns `date,close`)
to also print rolling historical volatility.

![Convergence](assets/convergence_loglog.png)
![Finite-difference error](assets/greek_error_ucurve.png)
![Exercise boundary](assets/american_exercise_boundary.png)
![Volatility skew and density](assets/vol_smile_and_pdf.png)
![Delta hedging P&L](assets/delta_hedge_pnl.png)

See [docs/MATH_NOTES.md](docs/MATH_NOTES.md).
