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

## 5. Monte Carlo
The price is an average of discounted payoffs, so its standard error is s / sqrt(N):
100 times more samples buy one more digit.

- Antithetic: average the payoffs at Z and -Z. It helps when the two are negatively correlated.
- Control variate: subtract beta (X - E[X]) for a correlated X whose mean is known.
- Sobol: evenly spread points instead of random ones. Error bars come from independent scrambles.

Observed for a call (S=100, K=105, 50 seeds): fitted RMSE slopes were -0.54 (naive),
-0.49 (antithetic), -0.46 (control variate) and -1.02 (Sobol). The first three share the
1/sqrt(N) rate and differ mainly in the constant.

## 6. Arithmetic Asian call
A sum of lognormals has no closed-form distribution, but their geometric mean is lognormal.
The geometric Asian call is therefore exact, and it is highly correlated with the arithmetic
one. As a control variate it cut the standard error about 30 times (0.0207 to 0.00068).

## 7. Finite-difference Greeks
Forward difference error is O(h), central is O(h^2). Making h smaller also amplifies
rounding error, about eps/h for first derivatives and eps/h^2 for gamma, so the log-log
error curve is U-shaped. Observed best h: 1e-6 (delta, forward), 8e-5 (delta, central),
6e-3 (gamma). Sharp dips on the far left of gamma are where the computed second
difference is exactly zero. Complex-step differentiation reads the imaginary part
of a complex-valued analytic price function and avoids subtracting nearly equal
prices, so it remains accurate for much smaller h. It requires a complex-safe
implementation and does not apply directly across non-analytic operations such as
payoff `max` functions.

## 8. American put exercise boundary
S*(t) is the stock price below which exercising beats holding. It rises to the strike as
expiry approaches. The steps in the chart come from the tree's discrete price nodes.

## 9. Merton jump-diffusion
The log price gets Poisson-many normal jumps on top of Brownian motion, and the drift is
reduced by lambda * kappa so that the expected price still grows at r. Conditional on n
jumps the price is lognormal, so the option price is a Poisson-weighted sum of
Black-Scholes prices. Downward jumps fatten the left tail, and implied volatility becomes
higher for low strikes: a skew.

## 10. Breeden-Litzenberger
Differentiating C = e^{-rT} E[max(S_T - K, 0)] twice in K gives e^{-rT} f(K). A second
difference across strikes therefore recovers the density. Dividing by h^2 amplifies price
noise, so strike spacing is a trade-off, as with numerical Greeks.

## 11. Delta hedging
Setup: sell one call (S=K=100, T=0.5, r=0.05, sigma=0.2) and hedge 20,000 paths.

| Hedge            |  Mean | Std  | 1% quantile |
|------------------|-------|------|-------------|
| daily            |  0.01 | 0.44 |       -1.17 |
| weekly           |  0.00 | 0.94 |       -2.60 |
| daily, 0.1% fee  | -0.47 | 0.47 |       -1.85 |
| weekly, 0.1% fee | -0.28 | 0.95 |       -2.97 |
| daily, jumps     |  0.07 | 3.15 |      -14.26 |

Hedging less often roughly doubles the spread but saves on fees. Jumps cannot be hedged
with the stock alone: the hedge usually makes a small gain and occasionally a large loss.
These paths are simulated under the risk-neutral measure.

## 12. Barrier options and Brownian bridges
For a continuously monitored down-and-out call, a path is removed as soon as the
stock touches the lower barrier. Monitoring only at time-step endpoints misses
some crossings and therefore gives an upward-biased price. Conditional on two
log-price endpoints above the barrier, a Brownian bridge gives the probability
that the segment stayed above it. Multiplying each path's payoff by the product
of these conditional survival probabilities removes the time-discretization
bias under the constant-volatility GBM model. The remaining error is Monte Carlo
sampling error.

## 13. Finite-difference PDE methods
The explicit method is inexpensive but its time step must satisfy a stability
restriction from the discrete diffusion operator. Crank-Nicolson is implicit and
second-order in time for smooth data. The option payoff has a kink at the strike;
several initial implicit half-steps (Rannacher smoothing) damp the resulting
high-frequency error before Crank-Nicolson steps begin. For an American put,
PSOR solves the value-versus-exercise constraint at each time step. The reported
exercise boundary is a grid estimate and converges as the stock and time grids
are refined.

## 14. Heston stochastic volatility
The variance follows a mean-reverting square-root process and is correlated with
the stock return. The COS method prices from the characteristic function of the
log return; its truncation interval and number of cosine terms control numerical
error. Euler variance steps can go negative, so the simulation compares plain
Euler clipping with full truncation. Full truncation uses non-negative variance
in the stock update and drift/diffusion coefficients while retaining the raw
variance state for the next update. A zero vol-of-vol value reduces the model to
a lognormal stock with deterministic integrated variance.

## 15. Digital-call delta
A cash-or-nothing call has a discontinuous payoff, so the pathwise derivative is
zero almost surely and misses the payoff's jump. The likelihood-ratio estimator
uses the derivative of the lognormal path density instead; it remains valid for
the discontinuous payoff. Central bump-and-reprice is also shown, with common
random numbers used for the up and down bumps to reduce variance.

## 16. Calibration and identifiability
The Merton calibration fits diffusion volatility, jump intensity, mean log jump,
and jump volatility to synthetic option quotes using bounded least squares. A
small RMSE shows the quotes can be matched; it does not by itself mean each
parameter is uniquely identified. The plotted two-parameter surface fixes the
diffusion and jump volatilities and shows how jump intensity and mean jump size
can compensate for each other.
