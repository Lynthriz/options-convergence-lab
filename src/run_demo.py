"""Print summary tables and save all five charts.

Usage: python -m src.run_demo [prices.csv]
"""
import sys

from .bsm import greeks, price
from .binomial import crr
from .monte_carlo import asian_call
from .plots import main as make_charts
from .reality_breaks import load_prices, rolling_volatility


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = dict(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2)
    print("European call")
    print(f"  Black-Scholes {price(**p):.4f}   CRR (1000 steps) "
          f"{crr(**p, N=1000, kind='call').price:.4f}")
    print("  " + "  ".join(f"{k}={v:.4f}" for k, v in greeks(**p)._asdict().items()))
    for method in ("naive", "control"):
        result = asian_call(**p, method=method)
        print(f"Asian call, {method:7s} {result.price:.4f} +/- {result.stderr:.4f}")
    make_charts()
    if argv:
        vol = rolling_volatility(load_prices(argv[0]))
        if vol.empty:
            print("Not enough prices to calculate 21-day volatility")
        else:
            print(f"21-day volatility: latest {vol.iloc[-1]:.3f}, "
                  f"min {vol.min():.3f}, max {vol.max():.3f}")


if __name__ == "__main__":
    main()
