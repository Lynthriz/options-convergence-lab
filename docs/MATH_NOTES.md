# Math notes

## 1. Black-Scholes-Merton
Under the risk-neutral measure, S_T = S exp((r - q - sigma^2/2)T + sigma sqrt(T) Z), Z ~ N(0,1).
The option price is the discounted expected payoff, e^{-rT} E[payoff(S_T)]. Evaluating that integral gives

    C = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    d1 = [ln(S/K) + (r - q + sigma^2/2)T] / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T)

N(d2) is the risk-neutral probability that the call finishes in the money.

The price also solves the PDE  Theta + 1/2 sigma^2 S^2 Gamma + (r - q) S Delta - rV = 0.
The residual test checks that the analytical Greeks are consistent with this.

## 2. Put-call parity
max(S_T - K, 0) - max(K - S_T, 0) = S_T - K. Taking discounted expectations:

    C - P = S e^{-qT} - K e^{-rT}

It needs no volatility model, only no-arbitrage, so it is a strong check on code.

## 3. CRR binomial tree
Each step of length dt moves S to Su or Sd, with u = e^{sigma sqrt(dt)}, d = 1/u and
p = (e^{(r-q)dt} - d) / (u - d). Work backwards from the payoff. An American option
takes max(continue, exercise) at every node.

Observation (call, S=100, K=105, T=1, r=0.05, sigma=0.2): the error against BSM is
+0.0049 at N=100, +0.0091 at N=101, +0.0046 at N=200, +0.0028 at N=201 and -0.0003
at N=1000. It shrinks roughly like 1/N but oscillates, because the position of the
strike between tree nodes changes with N.

## 4. Implied volatility
Price increases with sigma (vega > 0), so there is at most one solution. Newton's method
divides by vega, which is nearly zero far from the money or near expiry. Brent's method
is the fallback. A rounding error e in the price moves sigma by about e / vega, so a
small vega means the answer is flagged rather than trusted.
