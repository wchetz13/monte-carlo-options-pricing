import pytest

from src.barrier import down_and_in_call, down_and_out_call, mc_down_and_out_call
from src.black_scholes import bs_call_price

P = dict(S0=100.0, K=100.0, H=90.0, T=1.0, r=0.05, sigma=0.25)


def test_in_out_parity():
    total = down_and_in_call(**P) + down_and_out_call(**P)
    assert total == pytest.approx(bs_call_price(100, 100, 0.05, 0.25, 1.0))


def test_barrier_far_away_recovers_vanilla():
    p = {**P, "H": 1.0}
    assert down_and_out_call(**p) == pytest.approx(bs_call_price(100, 100, 0.05, 0.25, 1.0), abs=1e-6)


def test_out_price_below_vanilla_and_decreasing_in_barrier():
    lo = down_and_out_call(**{**P, "H": 80.0})
    hi = down_and_out_call(**{**P, "H": 95.0})
    assert 0 < hi < lo < bs_call_price(100, 100, 0.05, 0.25, 1.0)


def test_bridge_matches_closed_form_with_few_steps():
    exact = down_and_out_call(**P)
    price, se = mc_down_and_out_call(**P, n_steps=8, n_paths=200_000, bridge=True)
    assert abs(price - exact) < 4 * se


def test_naive_is_biased_high_with_few_steps():
    exact = down_and_out_call(**P)
    price, se = mc_down_and_out_call(**P, n_steps=8, n_paths=200_000, bridge=False)
    assert price - exact > 4 * se


def test_invalid_barrier():
    with pytest.raises(ValueError):
        down_and_out_call(100, 100, 110, 1, 0.05, 0.2)
    with pytest.raises(ValueError):
        down_and_out_call(100, 90, 95, 1, 0.05, 0.2)
