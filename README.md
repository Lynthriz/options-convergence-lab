# options-convergence-lab

Educational lab that numerically checks option pricing theory. Synthetic data only;
not financial advice or a trading system.

## Features
- Black-Scholes-Merton prices and analytical Greeks
- Implied volatility solver (Newton-Raphson with Brent fallback)
- CRR binomial tree for European and American options
- Tests for parity, no-arbitrage bounds, the pricing PDE and convergence

## Run
    python -m venv .venv
    source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    pytest

See [docs/MATH_NOTES.md](docs/MATH_NOTES.md).
