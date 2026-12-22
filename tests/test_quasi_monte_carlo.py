import numpy as np
import pytest

from src.black_scholes import bs_call_price
from src.quasi_monte_carlo import (
    asian_call_payoffs, brownian_paths, bridge_order, european_call_payoffs, qmc_price, sobol_normals,
)

P = dict(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


@pytest.mark.parametrize("m", [1, 2, 8, 32])
def test_bridge_order_is_a_permutation_with_built_neighbours(m):
    index, left, right, _ = bridge_order(m)
    assert sorted(index) == list(range(1, m + 1))
    built = {0}
    for i, a, b in zip(index, left, right):
        assert a in built and (b < 0 or b in built)
        built.add(int(i))


def test_bridge_paths_have_brownian_covariance():
    m, n = 8, 2**15
    Z = np.random.default_rng(0).standard_normal((n, m))
    W = brownian_paths(Z, 1.0, bridge=True)
    t = np.arange(1, m + 1) / m
    cov = np.cov(W.T)
    assert np.allclose(cov, np.minimum.outer(t, t), atol=0.02)


def test_bridge_and_incremental_give_same_asian_price_in_distribution():
    kw = dict(dim=16, n_log2=12, n_scrambles=16)
    a, sa = qmc_price(lambda Z: asian_call_payoffs(Z, **P, bridge=False), seed=1, **kw)
    b, sb = qmc_price(lambda Z: asian_call_payoffs(Z, **P, bridge=True), seed=2, **kw)
    assert abs(a - b) < 4 * np.hypot(sa, sb)


def test_qmc_european_matches_black_scholes():
    price, se = qmc_price(lambda Z: european_call_payoffs(Z, **P), 1, 12, seed=3)
    assert abs(price - bs_call_price(P["S0"], P["K"], P["r"], P["sigma"], P["T"])) < 4 * se + 1e-6


def test_qmc_beats_plain_mc_for_european_call():
    ref = bs_call_price(P["S0"], P["K"], P["r"], P["sigma"], P["T"])
    n_log2 = 12
    q = [abs(european_call_payoffs(sobol_normals(n_log2, 1, s), **P).mean() - ref) for s in range(20)]
    mc = [abs(european_call_payoffs(np.random.default_rng(s).standard_normal((2**n_log2, 1)), **P).mean() - ref)
          for s in range(20)]
    assert np.sqrt(np.mean(np.square(q))) < 0.2 * np.sqrt(np.mean(np.square(mc)))


def test_scrambles_are_reproducible_and_validated():
    assert np.array_equal(sobol_normals(5, 3, seed=7), sobol_normals(5, 3, seed=7))
    with pytest.raises(ValueError):
        qmc_price(lambda Z: Z[:, 0], 1, 4, n_scrambles=1)
