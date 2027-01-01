# Math notes

These notes describe the models and numerical approximations implemented in this
repository. They are intended to make the examples auditable; numerical agreement
with a reference formula is a check on the implementation, not a proof that every
model assumption describes a real market.

## Notation and conventions

`S` is the current stock price, `K` the strike, `T` time to expiry in years, `r`
the continuously compounded risk-free rate, `q` the continuous dividend yield,
and `σ` annualized volatility. `Φ` and `φ` denote the standard normal CDF and PDF.
Rates and volatilities are decimals: `0.20` means 20% per year. Prices are per
share, and the code's vega and rho are derivatives per unit change in volatility
and rate, respectively (not per percentage point).

## 1. Black-Scholes-Merton

Under the risk-neutral measure, the stock follows geometric Brownian motion:

$$
dS_t=(r-q)S_t\,dt+\sigma S_t\,dW_t,
\qquad
S_T=S\exp\left((r-q-\tfrac12\sigma^2)T+\sigma\sqrt{T}Z\right),
\quad Z\sim N(0,1).
$$

For a payoff `g`, its arbitrage-free value in this model is
`V=e^{-rT} E^Q[g(S_T)]`.

For `σ > 0` and `T > 0`, define

$$
d_1=\frac{\ln(S/K)+(r-q+\tfrac12\sigma^2)T}{\sigma\sqrt{T}},
\qquad d_2=d_1-\sigma\sqrt{T}.
$$

The European call and put prices are

$$
C=Se^{-qT}\Phi(d_1)-Ke^{-rT}\Phi(d_2),
\qquad
P=Ke^{-rT}\Phi(-d_2)-Se^{-qT}\Phi(-d_1).
$$

Under this model, `Φ(d₂)` is the risk-neutral probability that the call expires
in the money. The analytical Greeks implemented by `src.bsm.greeks` use
`ω = +1` for a call and `ω = -1` for a put:

$$
\Delta=\omega e^{-qT}\Phi(\omega d_1),\qquad
\Gamma=\frac{e^{-qT}\phi(d_1)}{S\sigma\sqrt{T}},\qquad
\text{Vega}=Se^{-qT}\phi(d_1)\sqrt{T},
$$

$$
\rho=\omega KTe^{-rT}\Phi(\omega d_2),\qquad
\Theta=-\frac{Se^{-qT}\phi(d_1)\sigma}{2\sqrt{T}}
+\omega qSe^{-qT}\Phi(\omega d_1)-\omega rKe^{-rT}\Phi(\omega d_2).
$$

Here theta is calendar-time theta, `∂V/∂t`; it is the negative of the derivative
with respect to time-to-expiry `T`. The same price solves the Black-Scholes PDE:

$$
V_t+\tfrac12\sigma^2S^2V_{SS}+(r-q)SV_S-rV=0.
$$

`pde_residual` substitutes the analytical price and Greeks into this equation.
At zero volatility the code returns the discounted deterministic payoff; Greeks
are undefined at `T = 0` or `σ = 0` and are rejected there.

## 2. Put-call parity and bounds

The payoff identity `(S_T-K)^+-(K-S_T)^+=S_T-K` gives

$$
C-P=Se^{-qT}-Ke^{-rT}.
$$

For European options this also implies the no-arbitrage bounds

$$
\max(Se^{-qT}-Ke^{-rT},0)\le C\le Se^{-qT},
\qquad
\max(Ke^{-rT}-Se^{-qT},0)\le P\le Ke^{-rT}.
$$

These identities do not depend on volatility and make useful independent checks
of pricing code.

## 3. Binomial trees

The Cox-Ross-Rubinstein (CRR) tree uses `N` steps of size `Δt=T/N`:

$$
u=e^{\sigma\sqrt{\Delta t}},\qquad d=u^{-1},\qquad
p=\frac{e^{(r-q)\Delta t}-d}{u-d}.
$$

The one-step no-arbitrage condition is `0 < p < 1`. At node `(i,j)`,
`S_{i,j}=S u^j d^{i-j}`. Starting from the terminal payoff, values are rolled
back by

$$
V_{i,j}=e^{-r\Delta t}\big(pV_{i+1,j+1}+(1-p)V_{i+1,j}\big).
$$

For an American option, replace the continuation value at each node by the
maximum of continuation and immediate exercise. `crr_averaged` averages the
prices from `N` and `N+1` steps to reduce the familiar odd/even oscillation.
`leisen_reimer` uses the Peizer-Pratt method 2 probability mapping and forces an
odd number of steps. Neither the averaged tree nor the Leisen-Reimer tree removes
all discretization error; the strike's position relative to terminal nodes still
matters, and a convergence rate should be measured for the payoff and grid in use.
The American-put boundary reported by CRR is the largest exercised stock node at
each time, so it is also a grid estimate. The tree supports American calls too,
but the PDE solver below is for American puts.

For the call benchmark `S=100, K=105, T=1, r=0.05, σ=0.2, q=0`, the CRR errors
`tree price − BSM price` are `+0.00488` at `N=100`, `+0.00914` at `N=101`,
`+0.00465` at `N=200`, `+0.00284` at `N=201`, and `−0.00029` at `N=1000`.
The alternating values show why one coarse grid is not enough to assess
convergence.

## 4. Implied volatility

Implied volatility solves `V_BSM(σ)=V_market`. For positive time and strike, the
European price is increasing in volatility because vega is positive, so an
interior target has at most one solution. Before solving, the code checks the
no-arbitrage price bounds above. A target at intrinsic value or at the upper
bound has no finite, well-conditioned volatility solution.

The solver starts with Newton-Raphson, whose update is
`σ_new = σ_old - (V_BSM(σ_old)-V_market)/Vega(σ_old)`. It falls back to Brent's
bracketed method if Newton does not settle inside the search interval. The upper
bracket is expanded when needed. `IVResult.status` distinguishes a usable result
(`ok`) from a price with no time value, an out-of-bounds quote, a missing root, or
an ill-conditioned estimate. Locally, a price error `ε_V` produces approximately
`ε_σ ≈ ε_V/Vega`; this explains why deep in/out-of-the-money and short-dated
options can have unstable implied volatilities even when price error is tiny.

## 5. Numerical Greeks

For a scalar price function `f(x)`, forward and central differences are

$$
f'(x)\approx\frac{f(x+h)-f(x)}h,
\qquad
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}.
$$

The central second difference for gamma is
`[V(S+h)-2V(S)+V(S-h)]/h²`. Forward truncation error is `O(h)` and central
truncation error is `O(h²)`. Floating-point cancellation grows as `h` gets too
small (roughly `ε_machine/h` for a first derivative and
`ε_machine/h²` for a second derivative), producing the finite-difference U-curve.
The numerical theta uses a bump in `T` and changes sign to report calendar-time
theta.

For an analytic complex-valued implementation,

$$
f'(x)\approx\frac{\operatorname{Im}f(x+ih)}h
$$

avoids subtracting nearly equal real prices and has no first-order truncation
error. The gamma implementation applies this to the analytic delta. Complex-step
is not directly valid across non-analytic operations such as `max` in a simulated
payoff; this repository uses it for the smooth BSM formula. Results still depend
on floating-point precision and on the complex implementation being analytic in
the bumped argument.

For the benchmark in `src.plots.greek_error`, the sampled best steps are about
`1e-6` for forward delta, `7.9e-5` for central delta, and `6.3e-3` for central
gamma. These are grid-specific observations, not universal optimal steps.

## 6. Monte Carlo and variance reduction

For discounted payoff samples `Y_i=e^{-rT}g(S_T^{(i)})`, the Monte Carlo estimate
and its standard error are

$$
\hat V=\frac1N\sum_{i=1}^NY_i,
\qquad
\widehat{SE}(\hat V)=\frac{s_Y}{\sqrt N}.
$$

Under ordinary independent sampling, multiplying the sample count by 100 reduces
standard error by about 10, not 100.

- **Antithetic sampling** averages payoffs from `Z` and `−Z`. The independent
  observations for the reported standard error are the pair averages; the method
  helps when the two payoffs are negatively correlated.
- **Control variate** uses a correlated variable `X` with known mean and returns
  `Y − β(X−E[X])`. The code estimates `β` from the sample. For a European call,
  the discounted stock is the control.
- **Scrambled Sobol** uses 16 independently scrambled low-discrepancy replicates.
  Its error estimate is the standard error across the 16 replicate means; it is
  not the ordinary IID payoff formula applied to all points.

For the call benchmark `S=100, K=105, T=1, r=0.05, σ=0.2`, a 50-seed RMSE
regression in `src.plots.convergence` measured slopes near `−0.54` (naive),
`−0.49` (antithetic), `−0.46` (control variate), and `−1.02` (scrambled Sobol).
These are finite-range empirical fits, not guaranteed asymptotic rates. The first
three are consistent with the IID `N^{-1/2}` rate; the Sobol result is particular
to this one-dimensional smooth payoff and setup.

## 7. Arithmetic Asian call

The arithmetic-average payoff is
`(A−K)^+`, where `A=(1/m)Σ_{i=1}^m S_{iT/m}`. A sum of lognormal variables is not
lognormal, so this arithmetic option has no simple Black-Scholes-style closed
form. The geometric average
`G=exp((1/m)Σ ln S_{iT/m})` is lognormal. For the equally spaced observation
dates used by the code, `ln G ~ N(m_G,v_G)`, with

$$
m_G=\ln S+(r-q-\tfrac12\sigma^2)T\frac{m+1}{2m},
\qquad
v_G=\sigma^2T\frac{(m+1)(2m+1)}{6m^2}.
$$

Its call price is exact for those discrete dates:

$$
C_G=e^{-rT}\left[e^{m_G+v_G/2}\Phi(d_1^G)-K\Phi(d_2^G)\right],
\quad d_1^G=\frac{m_G-\ln K+v_G}{\sqrt{v_G}},\quad
d_2^G=d_1^G-\sqrt{v_G}.
$$

The arithmetic Asian Monte Carlo uses this geometric price as a control variate.
For the demo's 100,000 paths and seed 0, the naive and controlled standard errors
are about `0.0206` and `0.0007`, respectively. The exact values depend on the
path count, seed, and averaging dates.

## 8. Merton jump-diffusion

Let jump log-sizes be `Y ~ N(μ_J, δ_J²)` and jump arrivals have Poisson intensity
`λ`. Define

$$
\kappa=\mathbb E[e^Y-1]=e^{\mu_J+\delta_J^2/2}-1.
$$

For continuous yield `q`, the risk-neutral stock dynamics are

$$
\frac{dS_t}{S_{t-}}=(r-q-\lambda\kappa)dt+\sigma dW_t
+(e^Y-1)dN_t.
$$

The drift correction `−λκ` makes the expected stock growth `r−q` after accounting
for jumps. Conditional on `n` jumps in `[0,T]`, the log return is normal. Set
`λ' = λ(1+κ)`. The code's `merton_price` uses the Poisson-weighted series,
with the same continuous yield `q` passed into each BSM component:

$$
V=\sum_{n=0}^{\infty}e^{-\lambda'T}\frac{(\lambda'T)^n}{n!}
  V_{BSM}(S,K,T,r_n,\sigma_n,q),
$$

$$
r_n=r-\lambda\kappa+\frac{n\ln(1+\kappa)}T,
\qquad
\sigma_n=\sqrt{\sigma^2+\frac{n\delta_J^2}T}.
$$

The default implementation chooses enough terms that both relevant omitted
Poisson tails are at most `10⁻¹²`: the mixture tail with mean `λ'T` for calls,
and the equivalent tail with mean `λT` for the put-component bound. Thus the
absolute truncation error is at most `10⁻¹² max(Se^{-qT}, Ke^{-rT})`. Passing
`terms` explicitly requests a fixed truncation, which is useful for convergence
checks. `max_terms` limits the automatic expansion and raises an error if the
requested tolerance cannot be met. Negative `μ_J` shifts probability toward
downside jumps and can produce a left-skewed implied-volatility curve; the
direction and size depend on the parameters.

## 9. Breeden-Litzenberger density

For a European call,

$$
C(K)=e^{-rT}\mathbb E[(S_T-K)^+],\qquad
\frac{\partial C}{\partial K}=-e^{-rT}\Pr(S_T>K),\qquad
\frac{\partial^2C}{\partial K^2}=e^{-rT}f_{S_T}(K).
$$

Thus `f_{S_T}(K)=e^{rT} C_{KK}(K)`. On the equally spaced strike grid required
by `breeden_litzenberger`, the code estimates `C_KK` with a centered second
difference. Differencing amplifies quote or Monte Carlo noise by about `1/h²`,
so a very fine strike grid can make the recovered density noisier. The method
recovers a density only when the call-price curve is sufficiently smooth and
consistent with arbitrage-free prices.

## 10. Discrete delta hedging

The demo sells one call, receives its premium, and holds the BSM delta in shares.
The dividend yield `q` affects the stock drift, option premium, and delta. Cash
receives an approximation to the continuous dividends on held shares, using the
average of the interval's starting and ending stock prices. At each rebalancing
date, cash pays for the share trade and earns the risk-free rate. At expiry, the
shares are liquidated and the call payoff is paid. Under the same GBM model,
continuous frictionless hedging replicates the call; finite rebalancing and the
interval approximation to dividend cashflows leave discretization error. Fees
are charged on traded notional. In the jump experiment, paths use the
risk-neutral Merton drift and jumps, while the hedge continues to use a BSM
delta, so the hedge is misspecified.

For the fixed seed and 20,000 paths in `hedge_pnl`, representative rounded results
are:

| Hedge | Mean P&L | Std. dev. | 1% quantile |
|---|---:|---:|---:|
| Daily | 0.01 | 0.44 | −1.17 |
| Weekly | 0.00 | 0.94 | −2.60 |
| Daily, 0.1% fee | −0.47 | 0.47 | −1.85 |
| Weekly, 0.1% fee | −0.28 | 0.95 | −2.97 |
| Daily, jumps | 0.07 | 3.15 | −14.26 |

These are one simulated sample, not universal expected P&L values. Less frequent
rebalancing and jumps widen the distribution in this setup; transaction costs
lower the seller's average P&L.

## 11. Barrier options and Brownian bridges

A down-and-out call pays `(S_T−K)^+` only if the stock has never touched the lower
barrier `B`. Discrete endpoint monitoring can miss a crossing between time steps,
so it overprices the continuously monitored option. The analytic reflection
formula in `down_and_out_call_exact` is valid for constant-volatility GBM and
`0 < B < S`. Its cases depend on whether the strike lies above or below the
barrier.

The Monte Carlo bridge correction works in log-price coordinates. Write
`X=ln S`, `b=ln B`, and let `x_0,x_1>b` be the two ends of a time interval `Δt`.
Conditional on those endpoints, the probability that the Brownian bridge stayed
above the barrier is

$$
p_{\mathrm{survive}}=1-\exp\left(-\frac{2(x_0-b)(x_1-b)}{\sigma^2\Delta t}\right).
$$

If either endpoint is at or below `b`, survival probability is zero. The code
multiplies the interval survival probabilities and weights the discounted
terminal payoff by that product. This removes endpoint-monitoring bias for GBM;
the estimate still has Monte Carlo sampling error. Error bars in the chart show
two estimated standard errors.
The chart uses `S=115, K=105, B=102, T=1, r=0.05, σ=0.2`, 40,000 paths per
estimate, and endpoint-monitoring step counts `4, 8, 16, 32, 64`.

## 12. Finite-difference PDEs and American puts

Using time-to-maturity `τ=T−t`, the European pricing PDE is

$$
V_\tau=\tfrac12\sigma^2S^2V_{SS}+(r-q)SV_S-rV,
\qquad V(S,0)=(S-K)^+\ \text{or}\ (K-S)^+.
$$

On a uniform grid `S_i=i S_{max}/M`, the code approximates the spatial operator
with centered differences. The boundary values are `V(0,τ)=0` and
`V(S_max,τ)≈max(S_max e^{-qτ}−K e^{-rτ},0)` for a call;
`V(0,τ)=K e^{-rτ}` and `V(S_max,τ)=0` for a European put. For the American put,
the code uses `V(0,τ)=K` and `V(S_max,τ)=0`. `explicit_euler` advances directly
and can become unstable for a time step that is too large. Its reported
`dt_crit=1/(σ²M²+|r|)` is the implementation's practical stability diagnostic,
not a universal sharp bound for every drift, yield, or grid. Stability also
depends on the discrete operator's coefficients.

Crank-Nicolson averages the spatial operator at the old and new time levels and
is second-order in time for smooth solutions. The payoff kink can create
high-frequency errors at the start, so `rannacher=True` first takes four
implicit half-steps (two full time-step lengths) before continuing with
Crank-Nicolson. Grid refinement is needed to assess error; coarse-grid errors
need not decrease monotonically when the strike's alignment with the grid
changes.

For an American put, the value must satisfy

$$
V(S,\tau)\ge (K-S)^+.
$$

PSOR iterates the finite-difference linear system while projecting each update
onto this constraint. At each time level the reported exercise boundary is the
largest stock-grid node in the exercise region; it is therefore a grid estimate.
At expiry the exact boundary is `K`. The returned PSOR times are ordered from
`τ=0` (expiry) to `τ=T` (today).
The convergence chart uses `S=100, K=105, T=1, r=0.05, σ=0.2`, `S_max=400`,
and `M=N_t` in `{40, 80, 160, 320}`. Its PSOR boundary uses `M=160, N_t=120`.

## 13. Heston stochastic volatility

The Heston model replaces constant variance by a mean-reverting square-root
process:

$$
\frac{dS_t}{S_t}=(r-q)dt+\sqrt{v_t}\,dW_t^S,
\qquad
dv_t=\kappa(\theta-v_t)dt+\xi\sqrt{v_t}\,dW_t^v,
\qquad dW_t^S dW_t^v=\rho\,dt.
$$

Here `v₀` is initial variance, `κ` mean-reversion speed, `θ` long-run variance,
`ξ` volatility of variance, and `ρ` correlation. The Feller condition
`2κθ ≥ ξ²` is sufficient for the continuous-time variance process to stay
strictly positive; the model itself can still be defined when the condition
fails. A naive Euler variance step may become negative, so simulation compares
Euler clipping with full truncation. Full truncation uses `max(v,0)` in the
variance drift, variance diffusion, and stock step, but keeps the unprojected
variance state for the next step.

For `ξ>0`, the characteristic function of `ln(S_T/S)` has affine form
`φ(u)=exp(C(u,T)+D(u,T)v₀)`. The implementation evaluates it with

$$
b=\kappa-\rho\xi i u,\qquad
d=\sqrt{b^2+\xi^2(iu+u^2)},\qquad
g=\frac{b-d}{b+d},
$$

$$
C=iu(r-q)T+\frac{\kappa\theta}{\xi^2}
\left[(b-d)T-2\ln\left(\frac{1-ge^{-dT}}{1-g}\right)\right],
\qquad
D=\frac{b-d}{\xi^2}\frac{1-e^{-dT}}{1-ge^{-dT}}.
$$

For COS pricing, let `x=ln(S/K)` and `Y=ln(S_T/K)`. The code uses the first two
cumulants of `ln(S_T/S)`,

$$
c_1=(r-q)T+\frac{(1-e^{-\kappa T})(\theta-v_0)}{2\kappa}-\frac12\theta T,
$$

$$
\begin{aligned}
c_2=\frac{1}{8\kappa^3}\big[&\xi T\kappa e^{-\kappa T}(v_0-\theta)(8\kappa\rho-4\xi)\\
&+\kappa\rho\xi(1-e^{-\kappa T})(16\theta-8v_0)\\
&+2\theta\kappa T(-4\kappa\rho\xi+\xi^2+4\kappa^2)\\
&+\xi^2((\theta-2v_0)e^{-2\kappa T}+\theta(6e^{-\kappa T}-7)+2v_0)\\
&+8\kappa^2(v_0-\theta)(1-e^{-\kappa T})\big].
\end{aligned}
$$

It chooses `a=min(x+c₁−L√c₂,−10⁻⁴)` and
`b=max(x+c₁+L√c₂,10⁻⁴)`, so the interval includes the payoff kink at zero.
The implementation floors `c₂` at `10⁻¹²` to keep the interval width positive.
With
`u_k=kπ/(b−a)`, the put coefficient in the code is

$$
V_k=\frac{2}{b-a}(\psi_k-\chi_k),\quad
\psi_0=-a,\quad \psi_k=-\frac{\sin(u_ka)}{u_k}\ (k>0),
$$

$$
\chi_k=\frac{\cos(u_ka)-e^a-u_k\sin(u_ka)}{1+u_k^2}.
$$

Then `P ≈ K e^{-rT} Σ'_k Re[φ(u_k)e^{iu_k(x−a)}] V_k`, where the prime gives
the zero-frequency term half weight. The implementation obtains a call from
put-call parity. Increasing `N` and checking interval sensitivity are practical
convergence checks. At `ξ=0`, variance is deterministic with integrated value

$$
I_T=\theta T+(v_0-\theta)\frac{1-e^{-\kappa T}}\kappa,
$$

and the stock is lognormal with equivalent volatility `sqrt(I_T/T)`. The
characteristic-function implementation handles this limiting case separately.
The convergence chart uses `v₀=θ=0.04, κ=2, ξ=0.5, ρ=−0.7` and compares
term counts through `N=256` with an `N=2048` reference.

## 14. Digital-call delta and likelihood ratios

A cash-or-nothing call pays one unit when `S_T>K`; its value and exact delta are

$$
V=e^{-rT}\Phi(d_2),\qquad
\Delta=\frac{e^{-rT}\phi(d_2)}{S\sigma\sqrt{T}}.
$$

The pathwise derivative of the indicator payoff is zero almost surely and misses
the contribution at the discontinuity. The likelihood-ratio method instead
differentiates the lognormal path density. With `Z~N(0,1)`, its sample is

$$
e^{-rT}\mathbf 1_{\{S_T>K\}}\frac{Z}{S\sigma\sqrt{T}}.
$$

The central bump estimator uses common `Z` values for `S+h` and `S-h`, reducing
variance relative to independent bumps. It remains a finite-difference estimate
and can be noisy for a discontinuous payoff.

## 15. Calibration and identifiability

`generate_quotes` creates 39 synthetic Merton prices over 13 strikes and three
maturities; it uses puts below the forward and calls at or above the forward.
`calibrate_merton` fits `(σ, λ, μ_J, δ_J)` by bounded nonlinear least squares
with bounds `[0.01, 1.5]`, `[0, 5]`, `[-0.8, 0.5]`, and `[0.01, 0.8]`, respectively.
It scales the optimizer using its local Jacobian and, by default, compares five
deterministic starting points. The continuous yield `q` is used both when
choosing put or call quotes relative to the forward and when pricing each quote.
The fit reports the root mean squared price residual. A small residual means
the model matches those quotes; it does not establish that every fitted
parameter is uniquely identified. Different jump intensities and average jump
sizes can offset one another.

The loss-surface chart varies only `(λ, μ_J)` while fixing diffusion volatility
at `0.2` and jump volatility at `0.15`, over `λ∈[0.2,1.5]` and
`μ_J∈[−0.20,−0.02]`. It is a two-dimensional slice through the four-parameter
objective, not the full calibration problem. The plotted fitted point comes from
the four-parameter optimizer, so it need not be the exact minimum of that fixed-
parameter slice.

## 16. Carr-Madan FFT pricing

Let `X=ln(S_T/S)` and let `φ_X(u)=E[e^{iuX}]`. For log-forward strike
`k=ln(K/S)`, define the normalized call value
`c(k)=e^{-rT}E[(e^X-e^k)^+]`. Carr-Madan damps this function by `e^{αk}` and
evaluates its Fourier transform:

$$
c(k)=\frac{e^{-\alpha k}}{\pi}\int_0^\infty
\operatorname{Re}\left[
e^{-ivk}\frac{e^{-rT}\phi_X(v-(\alpha+1)i)}
{\alpha^2+\alpha-v^2+i(2\alpha+1)v}
\right]dv.
$$

The damping requires a finite `(α+1)`-st moment of the stock return. The code
samples the integral on a uniform frequency grid, applies an FFT to obtain a
uniform log-strike grid, and uses shape-preserving interpolation for requested
strikes. Put prices follow from dividend-adjusted put-call parity. The default
settings are numerical controls, not an error guarantee; compare frequency
spacing and truncation when tighter accuracy is needed.

The Merton log-return characteristic function used for this comparison is

$$
\phi_X(u)=\exp\left(iu(r-q-\lambda\kappa-\tfrac12\sigma^2)T
-\tfrac12\sigma^2u^2T
+\lambda T\left(e^{iu\mu_J-\tfrac12\delta_J^2u^2}-1\right)\right).
$$

## 17. Heston quadratic-exponential simulation

For a step `Δt`, the CIR variance process has conditional mean and variance

$$
m=\theta+(v_t-\theta)e^{-\kappa\Delta t},\qquad
s^2=\frac{v_t\xi^2e^{-\kappa\Delta t}(1-e^{-\kappa\Delta t})}{\kappa}
+\frac{\theta\xi^2(1-e^{-\kappa\Delta t})^2}{2\kappa}.
$$

The QE scheme matches these moments with a non-negative quadratic-normal
transition when `ψ=s²/m²` is small and a point-mass/exponential mixture when `ψ`
is large. The code uses the threshold `ψ=1.5`. Its QE-M stock step applies a
conditional moment correction so the discounted stock remains a martingale at
the time-step level. This reduces the variance-transition and drift bias of
Euler methods, while finite time steps still leave discretization error. When
`ξ=0`, variance is deterministic and the implementation uses the exact
integrated variance over each interval.

With `γ₁=γ₂=1/2`, the QE-M coefficients are

$$
K_1=γ_1Δt(κρ/ξ-1/2)-ρ/ξ,\quad
K_2=γ_2Δt(κρ/ξ-1/2)+ρ/ξ,\quad
K_3=γ_1Δt(1-ρ^2),\quad K_4=γ_2Δt(1-ρ^2).
$$

Writing `M=E[exp((K₂+K₄/2)v_{t+Δt}) | v_t]`, the correction and log-stock step
are

$$
K_0=-(K_1+K_3/2)v_t-\ln M,\qquad
\Delta\ln S=(r-q)Δt+K_0+K_1v_t+K_2v_{t+Δt}
+\sqrt{K_3v_t+K_4v_{t+Δt}}Z,
$$

where `Z` is independent standard normal. The moment `M` is evaluated from the
selected quadratic-normal or exponential-mixture variance transition.

## 18. SVI surfaces and Dupire local volatility

For log-forward moneyness `k` and maturity `T`, raw SVI models total implied
variance as

$$
w(k,T)=a+b\left[\rho(k-m)+\sqrt{(k-m)^2+\sigma_{SVI}^2}\right].
$$

The fitter works in total variance and parameterizes the minimum of each slice
as positive. It reports root-mean-square fit errors. Its calendar check samples
whether `w(k,T)` is nondecreasing in maturity over the observed log-moneyness
span; its butterfly check samples the
normalized density factor

$$
g(k)=\left(1-\frac{k w_k}{2w}\right)^2
-\frac{w_k^2}{4}\left(\frac1w+\frac14\right)+\frac12 w_{kk},
$$

and also checks the asymptotic wing slopes `b(1±ρ)≤2`. These are sampled
diagnostics over a finite moneyness range, so they can find violations but do
not certify the whole continuum. The implementation keeps that distinction
visible in its result flags.

Given a sufficiently smooth total-variance surface, the Dupire local variance
in forward log-moneyness is `σ_loc²=w_T/g`, with the time derivative taken at
fixed `k`. The code refuses to derive local volatility if either sampled
arbitrage check fails unless the caller explicitly enables exploration. It
returns `NaN` where sampled `w_T` or `g` is non-positive, rather than masking an
arbitrage or unstable denominator.

## 19. American options with discrete cash dividends

The event-driven PSOR solver accepts dividends `(t_i,D_i)` measured from today.
Between dates it solves the Black-Scholes PDE. At an ex-dividend date, the
backward value map is

$$
V(t_i^-,S)=\max\left((S-K)^+,\;V(t_i^+,\max(S-D_i,0))\right)
$$

for calls, with `(K-S)^+` substituted for puts. The maximum is the American
exercise choice immediately before the stock price drops by the cash dividend.
The time grid includes each event, and the mapped value is interpolated back to
the stock grid. Results depend on both grids and the interpolation at dividend
dates; refine `M` and `N_t` to measure this error. The solver also allows
continuous yield `q` between cash dividend dates.

## 20. Multilevel Monte Carlo for arithmetic Asians

For level `ℓ`, let `P_ℓ` be the discounted arithmetic-average payoff sampled on
`base_steps·2^ℓ` fixing dates. The telescoping identity

$$
E[P_L]=E[P_0]+\sum_{\ell=1}^{L}E[P_\ell-P_{\ell-1}]
$$

lets the estimator use many cheap coarse paths and fewer fine paths. The fine
and coarse paths share Brownian increments: each coarse increment is the sum of
its paired fine increments. A pilot estimates level variances, then production
paths are allocated approximately in proportion to `sqrt(V_l/C_l)` for the
path-step budget derived from `n0`. The reported standard error combines the
independent level variances; `steps_evaluated` includes pilot and production
work. The finest pilot correction mean is returned as a discretization-bias
diagnostic. This estimates the finest level's discretely monitored Asian price;
the standard error does not include remaining time-discretization bias versus a
continuous-average contract.

## Reproducing the figures

From the repository root, the standard figures and numerical summaries are
generated by `python -m src.run_demo`. The advanced figures are generated by
`python -m src.plots_advanced --out-dir assets --barrier-paths 40000`. Results
that use Monte Carlo depend on the fixed seeds and sample sizes in the scripts;
all reported empirical slopes and P&L statistics are specific to those settings.
