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

## Barrier options and monitoring bias

`src/barrier.py` prices a down-and-out call by Monte Carlo and compares it with the continuously monitored Reiner-Rubinstein closed form (in-out parity: $C = C_{\text{down-in}} + C_{\text{down-out}}$, valid for $H \le K$).

Monitoring on a discrete grid misses crossings between dates, so naive Monte Carlo overprices a knock-out option. The **Brownian-bridge correction** weights each path by the probability that no bridge segment touched $H$,

$$p_i = 1-\exp\!\Big(-\frac{2\ln(S_i/H)\,\ln(S_{i+1}/H)}{\sigma^2\,\Delta t}\Big), \qquad \text{payoff} \times \prod_i p_i ,$$

which removes the bias even with a coarse grid. Down-and-out call, $S_0=K=100$, $H=90$, $T=1$, $r=5\%$, $\sigma=25\%$, 200,000 paths (`python -m src.barrier_study`); closed form = 9.1112:

| Dates | Naive | Bridge |
|---|---|---|
| 4 | 11.4291 | 9.1224 |
| 16 | 10.5553 | 9.1647 |
| 64 | 9.8706 | 9.0957 |
| 256 | 9.6136 | 9.1985 |

Standard errors are about 0.04 throughout. Naive pricing is still 0.5 above the exact value at 256 dates (bias shrinks like $1/\sqrt{n}$); the bridge estimator is within sampling error at every grid size.

![Barrier monitoring bias](images/barrier_monitoring_bias.png)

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
