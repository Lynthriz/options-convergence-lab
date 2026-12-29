"""Finite-difference Greeks and the truncation vs. rounding error trade-off."""
import numpy as np

from .bsm import greeks, price

# greek -> (bumped argument, order of derivative, sign)
SPEC = {"delta": ("S", 1, 1), "gamma": ("S", 2, 1), "vega": ("sigma", 1, 1),
        "theta": ("T", 1, -1), "rho": ("r", 1, 1)}


def fd_greek(name: str, h: float, scheme: str = "central", *, S, K, T, r,
             sigma, q=0.0, kind="call") -> float:
    """Bump-and-reprice estimate; NaN if the bump leaves the valid domain."""
    arg, order, sign = SPEC[name]
    base = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind)
    offsets = {"central": (-1, 0, 1), "forward": (0, 1, 2)}[scheme]
    if arg != "r" and base[arg] + offsets[0] * h <= 0:
        return float("nan")

    def V(k):
        return price(**{**base, arg: base[arg] + k * h})

    a, b, c = offsets
    if order == 2:
        value = (V(c) - 2 * V(b) + V(a)) / h**2
    elif scheme == "central":
        value = (V(1) - V(-1)) / (2 * h)
    else:
        value = (V(1) - V(0)) / h
    return sign * value


def error_sweep(name: str, hs, scheme: str = "central", **params) -> np.ndarray:
    """Absolute error against the analytical Greek for each bump size."""
    exact = getattr(greeks(**params), name)
    return np.array([abs(fd_greek(name, float(h), scheme, **params) - exact)
                     for h in hs])
