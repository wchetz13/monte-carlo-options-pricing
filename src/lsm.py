"""American option pricing by Longstaff-Schwartz least-squares Monte Carlo.

The holder of a Bermudan/American option compares the immediate exercise value
with the *continuation value* ``E[e^{-r dt} V_{t+dt} | S_t]``. Longstaff and
Schwartz (2001) estimate this conditional expectation by regressing the
discounted realised cash flows of the in-the-money paths on a polynomial basis
in ``S_t``. The fitted value is used only to decide *whether* to exercise; the
cash flow actually booked is the realised one, which avoids the upward bias of
using the regression value itself.
"""
from __future__ import annotations

import math

import numpy as np

from src.black_scholes import bs_call_price, bs_put_price


def crr_american_price(
    S0: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "put", steps: int = 2000,
) -> float:
    """Cox-Ross-Rubinstein binomial price of an American option (reference)."""
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp(r * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    S = S0 * u ** (steps - j) * d ** j
    sign = 1.0 if option_type == "call" else -1.0
    V = np.maximum(sign * (S - K), 0.0)
    for n in range(steps - 1, -1, -1):
        S = S0 * u ** (n - np.arange(n + 1)) * d ** np.arange(n + 1)
        V = np.maximum(disc * (p * V[:-1] + (1 - p) * V[1:]),
                       np.maximum(sign * (S - K), 0.0))
    return float(V[0])


def _basis(x: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial basis ``1, x, ..., x^degree`` in the scaled price ``x = S/K``."""
    return np.vander(x, degree + 1, increasing=True)


def lsm_american_price(
    S0: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "put", n_sims: int = 100_000, n_steps: int = 50,
    degree: int = 3, antithetic: bool = True, control_variate: bool = True,
    seed: int | None = None,
) -> tuple[float, float]:
    """Price an American option by Longstaff-Schwartz; return ``(price, std_err)``.

    Parameters
    ----------
    n_steps : number of exercise dates (the Bermudan approximation of American).
    degree : degree of the polynomial regression basis in ``S/K``.
    antithetic : simulate shocks in ``(Z, -Z)`` pairs; the standard error is
        computed over pair means.
    control_variate : subtract the discounted European payoff on the same paths
        minus its Black-Scholes price (``beta`` estimated from the sample). The
        American and European payoffs are highly correlated, so this removes
        most of the sampling noise.

    The estimator is a *lower* bound in expectation (suboptimal exercise policy)
    up to discretisation: exercise only at ``n_steps`` dates also biases low.
    """
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if n_steps < 1 or degree < 0 or n_sims < 4:
        raise ValueError("need n_steps >= 1, degree >= 0, n_sims >= 4")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    n_base = n_sims // 2 if antithetic else n_sims
    Z = rng.standard_normal((n_base, n_steps))
    if antithetic:
        Z = np.concatenate([Z, -Z])
    log_inc = (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Z
    S = S0 * np.exp(np.cumsum(log_inc, axis=1))  # S at t_1..t_n

    sign = 1.0 if option_type == "call" else -1.0
    intrinsic = np.maximum(sign * (S - K), 0.0)
    disc = math.exp(-r * dt)

    cash = intrinsic[:, -1].copy()  # cash flow, valued at the current step
    for t in range(n_steps - 2, -1, -1):
        cash *= disc
        itm = intrinsic[:, t] > 0
        if itm.sum() > degree + 1:
            X = _basis(S[itm, t] / K, degree)
            coef, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
            exercise = intrinsic[itm, t] > X @ coef
            idx = np.flatnonzero(itm)[exercise]
            cash[idx] = intrinsic[idx, t]
    pv = cash * disc  # discount from t_1 to 0
    # An American option can also be exercised at t=0.
    pv = np.maximum(pv, 0.0)

    if control_variate:
        euro_pv = math.exp(-r * T) * intrinsic[:, -1]
        euro_mean = (bs_call_price if option_type == "call" else bs_put_price)(
            S0, K, r, sigma, T)
        if antithetic:
            pv = pv.reshape(2, -1).mean(axis=0)
            euro_pv = euro_pv.reshape(2, -1).mean(axis=0)
        c = np.cov(pv, euro_pv)
        beta = c[0, 1] / c[1, 1] if c[1, 1] > 0 else 0.0
        est = pv - beta * (euro_pv - euro_mean)
    else:
        est = pv.reshape(2, -1).mean(axis=0) if antithetic else pv
    price = float(est.mean())
    se = float(est.std(ddof=1) / math.sqrt(len(est)))
    # Immediate exercise at t=0 is always available.
    return max(price, max(sign * (S0 - K), 0.0)), se
