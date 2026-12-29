# options-convergence-lab

Educational lab that numerically checks option pricing theory. Synthetic data only;
not financial advice or a trading system.

## Features
- Black-Scholes-Merton prices and analytical Greeks
- Implied volatility solver (Newton-Raphson with Brent fallback)
- CRR binomial tree for European and American options
- Monte Carlo: antithetic, control variate and Sobol; arithmetic Asian call
- Finite-difference Greeks with a step-size error sweep
- Tests for parity, no-arbitrage bounds, the pricing PDE and convergence

## Run
    python -m venv .venv
    source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    pytest

## Charts
Regenerate with `python -m src.plots`.

![Convergence](assets/convergence_loglog.png)
![Finite-difference error](assets/greek_error_ucurve.png)
![Exercise boundary](assets/american_exercise_boundary.png)

See [docs/MATH_NOTES.md](docs/MATH_NOTES.md).
