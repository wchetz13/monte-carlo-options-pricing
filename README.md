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

## American options: Longstaff-Schwartz

`src/lsm.py` prices American options by least-squares Monte Carlo. At each exercise date $t_k$ (backwards from maturity) the continuation value $\mathbb{E}[e^{-r\Delta t}V_{t_{k+1}}\mid S_{t_k}]$ is estimated by regressing the discounted realised cash flows of the in-the-money paths on $1, S/K, (S/K)^2, (S/K)^3$. The regression only decides *whether* to exercise; the cash flow booked is the realised one, which avoids upward bias. Antithetic pairs are used, and the discounted European payoff (known mean from Black-Scholes) serves as a control variate, since it is highly correlated with the American payoff. Exercise at a finite set of dates and a suboptimal policy both bias the estimate *low*.

American put, $K=40$, $r=6\%$, $\sigma=20\%$, 100,000 paths, $50T$ exercise dates, reference is a 2000-step CRR tree (`python -m src.lsm_study`):

| $S_0$ | $T$ | CRR tree | LSM | SE | LSM + CV | SE |
|---|---|---|---|---|---|---|
| 36 | 1 | 4.4867 | 4.4751 | 0.0060 | 4.4768 | 0.0057 |
| 36 | 2 | 4.8483 | 4.8289 | 0.0069 | 4.8303 | 0.0067 |
| 40 | 1 | 2.3194 | 2.3051 | 0.0053 | 2.3029 | 0.0046 |
| 40 | 2 | 2.8897 | 2.8863 | 0.0066 | 2.8835 | 0.0060 |
| 44 | 1 | 1.1132 | 1.1118 | 0.0055 | 1.1073 | 0.0037 |
| 44 | 2 | 1.6936 | 1.6891 | 0.0068 | 1.6853 | 0.0053 |

LSM sits slightly below the tree throughout, as expected. The control variate helps where the option is mostly European-like (e.g. $S_0=44$, SE 0.0055 to 0.0037) and little where early exercise dominates. With a non-dividend stock the American call equals the European call (LSM 4.3965 vs Black-Scholes 4.3958), a sanity check in the test suite.

The Bermudan price rises monotonically toward the American value as exercise dates are added (at-the-money, $T=1$, 200,000 paths; American reference 2.3194): 2 dates 2.1967, 4: 2.2523, 8: 2.2841, 16: 2.3019, 32: 2.3117, 64: 2.3127.

![LSM exercise-date convergence](images/lsm_exercise_dates.png)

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
