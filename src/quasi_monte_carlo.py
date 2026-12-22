"""Randomised quasi-Monte Carlo (scrambled Sobol') for option pricing.

Plain Monte Carlo converges like ``O(N^{-1/2})``. Low-discrepancy sequences
achieve close to ``O(N^{-1})`` for smooth, low effective-dimension integrands.
Owen-scrambled Sobol' points keep that rate while being unbiased and
randomised, so independent scrambles give a valid standard error.

For path-dependent payoffs the dimension equals the number of monitoring dates,
and Sobol' quality degrades in high dimensions. Building the Brownian path with
a Brownian bridge (terminal value first, then successive midpoints) moves most
of the variance onto the first coordinates, lowering the *effective* dimension.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, qmc


def sobol_normals(n_log2: int, dim: int, seed: int | None = None) -> np.ndarray:
    """Return ``2**n_log2`` scrambled Sobol' points in ``dim`` dimensions mapped to N(0, 1)."""
    u = qmc.Sobol(d=dim, scramble=True, seed=seed).random_base2(n_log2)
    return norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))


def bridge_order(n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Brownian-bridge construction order for ``n_steps`` equally spaced dates.

    Returns ``(index, left, right, order)`` arrays of length ``n_steps`` where the
    ``k``-th normal fills time index ``index[k]`` (1-based) by interpolating between
    already-built indices ``left[k]`` and ``right[k]`` (0 means ``W_0 = 0``, and
    ``right = -1`` marks the terminal point, which has no right neighbour).
    """
    index = np.zeros(n_steps, dtype=int)
    left = np.zeros(n_steps, dtype=int)
    right = np.full(n_steps, -1, dtype=int)
    index[0] = n_steps  # terminal value is built first
    k = 1
    queue = [(0, n_steps)]
    while queue and k < n_steps:
        nxt = []
        for lo, hi in queue:
            mid = (lo + hi) // 2
            if mid in (lo, hi) or mid == 0:
                continue
            index[k], left[k], right[k] = mid, lo, hi
            k += 1
            nxt += [(lo, mid), (mid, hi)]
        queue = nxt
    return index, left, right, np.arange(n_steps)


def brownian_paths(Z: np.ndarray, T: float, bridge: bool) -> np.ndarray:
    """Turn standard normals ``Z`` of shape ``(n, m)`` into Brownian paths ``W_{t_1..t_m}``.

    With ``bridge=False`` the usual incremental construction is used (``Z[:, j]`` is
    the ``j``-th increment). With ``bridge=True`` ``Z[:, 0]`` fixes ``W_T`` and later
    columns refine midpoints, so early Sobol' coordinates carry the most variance.
    """
    n, m = Z.shape
    dt = T / m
    if not bridge:
        return np.cumsum(np.sqrt(dt) * Z, axis=1)
    index, left, right, _ = bridge_order(m)
    W = np.zeros((n, m + 1))
    for k in range(m):
        i, a, b = index[k], left[k], right[k]
        if b < 0:
            W[:, i] = np.sqrt(T) * Z[:, k]
        else:
            ta, tb, ti = a * dt, b * dt, i * dt
            mean = ((tb - ti) * W[:, a] + (ti - ta) * W[:, b]) / (tb - ta)
            std = np.sqrt((ti - ta) * (tb - ti) / (tb - ta))
            W[:, i] = mean + std * Z[:, k]
    return W[:, 1:]


def asian_call_payoffs(
    Z: np.ndarray, S0: float, K: float, T: float, r: float, sigma: float, bridge: bool
) -> np.ndarray:
    """Discounted payoffs of a discretely monitored arithmetic-average Asian call."""
    m = Z.shape[1]
    t = np.arange(1, m + 1) * (T / m)
    W = brownian_paths(Z, T, bridge)
    S = S0 * np.exp((r - 0.5 * sigma**2) * t + sigma * W)
    return np.exp(-r * T) * np.maximum(S.mean(axis=1) - K, 0.0)


def european_call_payoffs(Z: np.ndarray, S0: float, K: float, T: float, r: float, sigma: float) -> np.ndarray:
    """Discounted European call payoffs from one normal per path (``Z`` has shape ``(n, 1)``)."""
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z[:, 0])
    return np.exp(-r * T) * np.maximum(ST - K, 0.0)


def qmc_price(
    payoff_fn, dim: int, n_log2: int, n_scrambles: int = 16, seed: int = 0
) -> tuple[float, float]:
    """Randomised QMC estimate: mean and standard error over independent scrambles.

    ``payoff_fn`` maps an ``(n, dim)`` array of normals to discounted payoffs. Each
    scramble yields an unbiased estimate; the SE is the std of the scramble means
    divided by ``sqrt(n_scrambles)``.
    """
    if n_scrambles < 2:
        raise ValueError("n_scrambles must be at least 2")
    seeds = np.random.SeedSequence(seed).generate_state(n_scrambles)
    est = np.array([payoff_fn(sobol_normals(n_log2, dim, int(s))).mean() for s in seeds])
    return float(est.mean()), float(est.std(ddof=1) / np.sqrt(n_scrambles))
