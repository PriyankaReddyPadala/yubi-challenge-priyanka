"""Invariants of the deterministic pricing layer."""
import numpy as np
import pytest

from illiquid_valuation.bond_math import price_from_yield, yield_from_price


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("maturity", [0.5, 1, 7, 30])
@pytest.mark.parametrize("rate", [0.0, 0.03, 0.08])
def test_par_bond_prices_at_100(freq, maturity, rate):
    # When coupon equals yield, a bond is worth exactly its face value.
    assert price_from_yield(rate, rate, maturity, freq) == pytest.approx(100.0, abs=1e-9)


def test_hand_computed_example():
    # 5% coupon, 6% yield, 2 years, semi-annual: 4 payments of 2.5, discount 3%/period.
    expected = sum(2.5 / 1.03 ** k for k in range(1, 5)) + 100 / 1.03 ** 4
    assert price_from_yield(0.05, 0.06, 2.0) == pytest.approx(expected, abs=1e-12)


def test_zero_coupon_bond():
    assert price_from_yield(0.0, 0.04, 10, freq=2) == pytest.approx(100 / 1.02 ** 20, rel=1e-12)


def test_zero_yield_is_sum_of_cash_flows():
    assert price_from_yield(0.06, 0.0, 5, freq=2) == pytest.approx(100 + 6 * 5, abs=1e-9)


def test_price_strictly_decreasing_in_yield():
    y = np.linspace(-0.01, 0.30, 500)
    p = price_from_yield(0.05, y, 10)
    assert np.all(np.diff(p) < 0)


def test_premium_and_discount():
    assert price_from_yield(0.07, 0.05, 10) > 100   # coupon above yield -> premium
    assert price_from_yield(0.03, 0.05, 10) < 100   # coupon below yield -> discount


def test_yield_price_round_trip():
    rng = np.random.default_rng(0)
    c, y, m = rng.uniform(0, .1, 200), rng.uniform(0, .2, 200), rng.uniform(.5, 30, 200)
    p = price_from_yield(c, y, m)
    assert np.allclose(yield_from_price(p, c, m), y, atol=1e-9)


@pytest.mark.parametrize("kwargs", [
    dict(coupon_rate=0.05, yield_rate=0.05, maturity_years=0),
    dict(coupon_rate=0.05, yield_rate=0.05, maturity_years=-3),
    dict(coupon_rate=0.05, yield_rate=0.05, maturity_years=np.nan),
    dict(coupon_rate=-0.01, yield_rate=0.05, maturity_years=5),
    dict(coupon_rate=0.05, yield_rate=-3.0, maturity_years=5),
])
def test_invalid_inputs_rejected(kwargs):
    with pytest.raises(ValueError):
        price_from_yield(**kwargs)


def test_invalid_frequency_rejected():
    with pytest.raises(ValueError):
        price_from_yield(0.05, 0.05, 5, freq=3)
