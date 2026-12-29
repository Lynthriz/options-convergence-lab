# options-convergence-lab

![CI](https://github.com/Lynthriz/options-convergence-lab/actions/workflows/ci.yml/badge.svg)

Educational lab that numerically checks option pricing theory. Synthetic data only;
not financial advice or a trading system.

## Features
- Black-Scholes-Merton prices and analytical Greeks
- Implied volatility solver (Newton-Raphson with Brent fallback)
- CRR, averaged CRR, and Leisen-Reimer binomial trees for European and American options
- Monte Carlo variance reduction, arithmetic Asian calls, barrier options, and digital-call Greeks
- Explicit and Crank-Nicolson PDE solvers, plus PSOR for American puts
- Heston pricing with a COS Fourier expansion and two variance simulation schemes
- Merton jump-diffusion pricing, calibration, and a calibration loss surface
- Finite-difference and complex-step Greeks with step-size error sweeps
- Implied-volatility skew and Breeden-Litzenberger density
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

Generate the advanced method comparison charts with:

    python -m src.plots_advanced --out-dir assets --barrier-paths 40000

![Convergence](assets/convergence_loglog.png)
![Finite-difference error](assets/greek_error_ucurve.png)
![Exercise boundary](assets/american_exercise_boundary.png)
![Volatility skew and density](assets/vol_smile_and_pdf.png)
![Delta hedging P&L](assets/delta_hedge_pnl.png)

The advanced charts include barrier monitoring bias, PDE convergence and the
American exercise boundary, Heston COS convergence, complex-step accuracy, and
the Merton calibration loss surface.

![Barrier monitoring and Brownian bridge](assets/barrier_brownian_bridge.png)
![Complex-step error](assets/complex_step_error.png)
![PDE convergence and PSOR boundary](assets/pde_convergence_psor.png)
![Heston COS convergence](assets/heston_cos_convergence.png)
![Merton calibration loss surface](assets/merton_loss_contour.png)

See [docs/MATH_NOTES.md](docs/MATH_NOTES.md).
