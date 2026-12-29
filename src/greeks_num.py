"""Finite-difference and complex-step Greeks."""
import numpy as np

from .bsm import greeks, price

SPEC = {"delta": ("S", 1, 1), "gamma": ("S", 2, 1), "vega": ("sigma", 1, 1),
        "theta": ("T", 1, -1), "rho": ("r", 1, 1)}


def fd_greek(name: str, h: float, scheme: str = "central", *, S, K, T, r,
             sigma, q=0.0, kind="call") -> float:
    """Estimate a Greek via forward FD, central FD, or complex-step."""
    if name not in SPEC:
        raise ValueError(f"unknown Greek: {name}")
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("h must be finite and positive")
    if scheme not in ("central", "forward", "complex"):
        raise ValueError("scheme must be 'central', 'forward', or 'complex'")
    arg, order, sign = SPEC[name]
    base = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q, kind=kind)
    if scheme == "complex":
        bumped = {**base, arg: base[arg] + 1j * h}
        if order == 2:  # gamma = Im[delta(S + ih)] / h
            return float(np.imag(greeks(**bumped).delta) / h)
        return float(sign * np.imag(price(**bumped)) / h)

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
    exact = getattr(greeks(**params), name)
    return np.array([abs(fd_greek(name, float(h), scheme, **params) - exact)
                     for h in hs])
