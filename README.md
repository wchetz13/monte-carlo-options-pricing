# Monte Carlo Option Pricing with Variance Reduction

[![CI](https://github.com/wchetz13/monte-carlo-options-pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/wchetz13/monte-carlo-options-pricing/actions/workflows/ci.yml)

Monte Carlo pricer for European calls and puts under geometric Brownian motion, validated against the closed-form Black-Scholes price, with antithetic variates and a control variate.

## Model

Under the risk-neutral measure,

$$dS_t = r S_t\,dt + \sigma S_t\,dW_t, \qquad S_T = S_0\exp\!\big((r-\tfrac12\sigma^2)T + \sigma\sqrt{T}\,Z\big),$$

$$\text{Price} = e^{-rT}\,\mathbb{E}[\text{payoff}], \qquad \text{Call: } (S_T-K)^+, \quad \text{Put: } (K-S_T)^+ .$$

## Variance reduction

- **Antithetic variates.** Shocks $(Z,-Z)$ are simulated in pairs. The two members of a pair are negatively correlated, so the estimator averages each pair and the standard error is computed over the independent *pair means*. Treating all draws as i.i.d. would overstate the error.
- **Control variate.** $X=e^{-rT}S_T$ has known mean $\mathbb{E}[X]=S_0$. The estimator is $Y-\beta(X-S_0)$ with $\beta=\mathrm{Cov}(Y,X)/\mathrm{Var}(X)$ estimated from the sample.

## Results

Call, $S_0=100$, $K=105$, $T=1$, $r=5\%$, $\sigma=20\%$. Each scheme uses 10,000 simulations and is repeated 300 times with independent seeds (`python -m src.variance_study`). The empirical std is the true sampling error of the estimator; the reported SE is the average of the estimator's own error estimate.

| Scheme | Empirical std | Mean reported SE | Variance reduction |
|---|---|---|---|
| Plain MC | 0.13418 | 0.13186 | 1.0x |
| Antithetic | 0.10561 | 0.10471 | 1.6x |
| Control variate | 0.06122 | 0.05992 | 4.8x |
| Antithetic + CV | 0.02975 | 0.02848 | 20.3x |

The reported SE tracks the empirical std, which is checked by a test.

![Standard error vs paths](images/error_vs_paths.png)

Validation against Black-Scholes (200,000 simulations, antithetic + control variate, `python -m src.monte_carlo`):

| Option | MC price | MC SE | BS price | Abs error |
|---|---|---|---|---|
| Call | 8.008442 | 0.006457 | 8.021352 | 0.012910 |
| Put | 7.887532 | 0.006457 | 7.900442 | 0.012910 |

![Monte Carlo convergence](images/convergence_call.png)

## Quasi-Monte Carlo (scrambled Sobol' + Brownian bridge)

Plain MC error decays like $N^{-1/2}$. Owen-scrambled Sobol' points are randomised low-discrepancy sequences: each scramble is an unbiased estimator, and the spread across independent scrambles gives a valid standard error, while smooth integrands converge close to $N^{-1}$ (`src/quasi_monte_carlo.py`).

For a discretely monitored arithmetic Asian call with $m=32$ dates the integral has dimension 32, where Sobol' loses much of its edge. Building the path with a **Brownian bridge** (first $W_T$, then successive midpoints, using $W_{t_i}\mid W_{t_a},W_{t_b}\sim\mathcal N\!\big(\tfrac{(t_b-t_i)W_{t_a}+(t_i-t_a)W_{t_b}}{t_b-t_a},\tfrac{(t_i-t_a)(t_b-t_i)}{t_b-t_a}\big)$) puts most of the variance on the first coordinates and lowers the effective dimension. The path has the same distribution; only the mapping from uniforms changes.

RMSE over 40 independent replications (`python -m src.qmc_study`; $S_0=K=100$, $T=1$, $r=5\%$, $\sigma=20\%$). The European reference is Black-Scholes (10.450584); the Asian has no closed form, so its reference is 5.910548 ± 0.000031 from 32 scrambled Sobol' runs of $2^{18}$ paths.

| Case | Method | $N=2^{6}$ | $2^{10}$ | $2^{14}$ | $2^{16}$ |
|---|---|---|---|---|---|
| European call (d=1) | Plain MC | 2.21e+00 | 4.46e-01 | 1.19e-01 | 4.83e-02 |
| European call (d=1) | Sobol' | 1.49e-01 | 8.48e-03 | 6.22e-04 | 1.62e-04 |
| Asian call (d=32) | Plain MC | 9.98e-01 | 2.57e-01 | 6.03e-02 | 2.93e-02 |
| Asian call (d=32) | Sobol' (incremental) | 3.99e-01 | 4.92e-02 | 7.65e-03 | 3.24e-03 |
| Asian call (d=32) | Sobol' + Brownian bridge | 1.50e-01 | 9.75e-03 | 1.54e-03 | 5.27e-04 |

At $2^{16}$ paths, Sobol' cuts the European RMSE by about 300x versus plain MC. For the Asian option, incremental construction gains about 9x and the Brownian bridge about 56x, so the construction order matters as much as the sequence itself.

![QMC RMSE](images/qmc_rmse.png)

## Usage

```python
from src.monte_carlo import monte_carlo_option_price

price, se = monte_carlo_option_price(
    S0=100, K=105, T=1.0, r=0.05, sigma=0.2, n_sims=200_000, option_type="call"
)
```

## Tests

```bash
pip install -r requirements.txt pytest
pytest -q
```

The suite checks Black-Scholes reference values and put-call parity, that every scheme and option type lands within 4 standard errors of the analytic price, seed reproducibility, that variance reduction lowers the standard error, and that the reported SE matches the empirical spread. CI runs it on Python 3.11-3.13.
