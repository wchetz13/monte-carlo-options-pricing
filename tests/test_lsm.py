import math

import pytest

from src.black_scholes import bs_call_price, bs_put_price
from src.lsm import crr_american_price, lsm_american_price

P = dict(S0=40.0, K=40.0, T=1.0, r=0.06, sigma=0.2)


def test_crr_matches_black_scholes_for_european_limit():
    # American call without dividends equals the European call.
    am = crr_american_price(**P, option_type="call", steps=1500)
    assert am == pytest.approx(bs_call_price(40, 40, 0.06, 0.2, 1.0), abs=5e-3)


def test_crr_american_put_has_early_exercise_premium():
    am = crr_american_price(**P, option_type="put", steps=1500)
    assert am > bs_put_price(40, 40, 0.06, 0.2, 1.0) + 0.1


@pytest.mark.parametrize("cv", [False, True])
def test_lsm_put_close_to_tree(cv):
    ref = crr_american_price(**P, option_type="put", steps=1500)
    price, se = lsm_american_price(**P, n_sims=60_000, n_steps=50, seed=1,
                                   control_variate=cv)
    # Low-biased by suboptimal policy / discrete dates, but within ~1%.
    assert price == pytest.approx(ref, rel=0.015)
    assert price < ref + 4 * se


def test_lsm_beats_european_put():
    price, _ = lsm_american_price(**P, n_sims=40_000, n_steps=50, seed=2)
    assert price > bs_put_price(40, 40, 0.06, 0.2, 1.0)


def test_lsm_call_equals_european():
    price, se = lsm_american_price(**P, option_type="call", n_sims=60_000,
                                   n_steps=25, seed=3)
    assert abs(price - bs_call_price(40, 40, 0.06, 0.2, 1.0)) < 4 * se + 0.01


def test_control_variate_reduces_standard_error():
    kw = dict(P, n_sims=40_000, n_steps=25, seed=5)
    _, s_plain = lsm_american_price(**kw, control_variate=False)
    _, s_cv = lsm_american_price(**kw, control_variate=True)
    assert s_cv < s_plain


def test_deep_itm_put_floor_is_intrinsic():
    price, _ = lsm_american_price(S0=10, K=40, T=1, r=0.06, sigma=0.2,
                                  n_sims=10_000, n_steps=10, seed=0)
    assert price >= 30.0 - 1e-9


def test_seed_reproducible_and_validation():
    a = lsm_american_price(**P, n_sims=4000, n_steps=10, seed=9)
    assert a == lsm_american_price(**P, n_sims=4000, n_steps=10, seed=9)
    with pytest.raises(ValueError):
        lsm_american_price(**P, option_type="straddle")
