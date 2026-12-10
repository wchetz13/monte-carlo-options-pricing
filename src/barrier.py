"""Down-barrier options under GBM: closed form and Monte Carlo.

The closed form is the continuously monitored Reiner-Rubinstein (1991) price.
The Monte Carlo pricer monitors on a discrete grid and optionally applies a
Brownian-bridge correction, which restores the continuous-monitoring price
without refining the time grid.
"""
from __future__ import annotations

import math

import numpy as np

from src.black_scholes import _norm_cdf, bs_call_price


def down_and_in_call(S0: float, K: float, H: float, T: float, r: float, sigma: float) -> float:
    """Continuously monitored down-and-in call for ``H <= K`` and ``H < S0``."""
    _check(S0, K, H)
    sig_rt = sigma * math.sqrt(T)
    lam = (r + 0.5 * sigma**2) / sigma**2
    y = math.log(H**2 / (S0 * K)) / sig_rt + lam * sig_rt
    return (
        S0 * (H / S0) ** (2 * lam) * _norm_cdf(y)
        - K * math.exp(-r * T) * (H / S0) ** (2 * lam - 2) * _norm_cdf(y - sig_rt)
    )


def down_and_out_call(S0: float, K: float, H: float, T: float, r: float, sigma: float) -> float:
    """Continuously monitored down-and-out call (``H <= K``, ``H < S0``).

    Uses in-out parity: ``C = C_down-in + C_down-out``.
    """
    return bs_call_price(S0, K, r, sigma, T) - down_and_in_call(S0, K, H, T, r, sigma)


def _check(S0: float, K: float, H: float) -> None:
    if not (0 < H < S0):
        raise ValueError("barrier must satisfy 0 < H < S0")
    if H > K:
        raise ValueError("closed form implemented for H <= K only")


def mc_down_and_out_call(
    S0: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    n_steps: int,
    n_paths: int = 100_000,
    bridge: bool = True,
    seed: int | None = 42,
) -> tuple[float, float]:
    """Monte Carlo price of a down-and-out call monitored at ``n_steps`` dates.

    Without ``bridge`` a path is killed only if a monitoring date is at or
    below ``H`` (biased high: it misses crossings between dates). With
    ``bridge`` each path's payoff is multiplied by the probability that the
    Brownian bridge between consecutive log-prices never touches ``H``,

    ``p = 1 - exp(-2 ln(S_i/H) ln(S_{i+1}/H) / (sigma^2 dt))``,

    a conditional-Monte-Carlo estimator that is exact for continuous monitoring.

    Returns:
        ``(price, standard_error)``.
    """
    _check(S0, K, H)
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    incr = (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Z
    logS = math.log(S0) + np.concatenate([np.zeros((n_paths, 1)), np.cumsum(incr, axis=1)], axis=1)
    below = np.log(H)
    alive = (logS > below).all(axis=1)
    if bridge:
        a = np.clip(logS[:, :-1] - below, 0.0, None)
        b = np.clip(logS[:, 1:] - below, 0.0, None)
        surv = (1.0 - np.exp(-2.0 * a * b / (sigma**2 * dt))).prod(axis=1)
        weight = np.where(alive, surv, 0.0)
    else:
        weight = alive.astype(float)
    payoff = math.exp(-r * T) * np.maximum(np.exp(logS[:, -1]) - K, 0.0) * weight
    return float(payoff.mean()), float(payoff.std(ddof=1) / math.sqrt(n_paths))
