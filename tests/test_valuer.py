"""Invariants of the valuation model and its uncertainty intervals.

Coverage tests use fresh data from seeds never used in fitting or calibration.
Tolerance is 3 standard errors of a binomial proportion, so a correct method
fails by chance well under 1% of the time.
"""
import numpy as np
import pytest

from illiquid_valuation.data import FEATURES, generate
from illiquid_valuation.model import (IlliquidBondValuer, conformal_quantile,
                                      liquidity_group)


@pytest.fixture(scope="module")
def model():
    return IlliquidBondValuer(seed=7).fit(generate(6000, seed=1)).calibrate(generate(4000, seed=2))


@pytest.fixture(scope="module")
def test_set():
    return generate(5000, seed=3)


def _tol(alpha, n):
    return 3 * np.sqrt(alpha * (1 - alpha) / n)


# ---------------------------------------------------------------- coverage
@pytest.mark.parametrize("alpha", [0.5, 0.2, 0.1, 0.05])
def test_marginal_coverage(model, test_set, alpha):
    v = model.predict(test_set.X, alpha)
    cov = np.mean((test_set.price >= v.price_low) & (test_set.price <= v.price_high))
    assert cov >= 1 - alpha - _tol(alpha, len(test_set))


def test_coverage_within_every_liquidity_group(model, test_set):
    alpha = 0.1
    v = model.predict(test_set.X, alpha)
    inside = (test_set.price >= v.price_low) & (test_set.price <= v.price_high)
    g = liquidity_group(test_set.X)
    for k in np.unique(g):
        mask = g == k
        assert inside[mask].mean() >= 1 - alpha - _tol(alpha, mask.sum()), f"group {k}"


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_coverage_holds_on_other_unseen_samples(model, seed):
    bonds = generate(3000, seed=seed)
    v = model.predict(bonds.X, 0.1)
    cov = np.mean((bonds.price >= v.price_low) & (bonds.price <= v.price_high))
    assert cov >= 0.9 - _tol(0.1, 3000)


def test_spread_and_price_coverage_identical(model, test_set):
    # Price is monotone in spread, so both intervals contain the truth for the same bonds.
    v = model.predict(test_set.X, 0.1)
    in_px = (test_set.price >= v.price_low) & (test_set.price <= v.price_high)
    in_sp = (test_set.spread_bps >= v.spread_low_bps) & (test_set.spread_bps <= v.spread_high_bps)
    assert np.mean(in_px != in_sp) < 0.001   # only float ties at the boundary may differ


# --------------------------------------------------------- interval shape
def test_intervals_ordered(model, test_set):
    v = model.predict(test_set.X, 0.1)
    assert np.all(v.price_low <= v.price) and np.all(v.price <= v.price_high)
    assert np.all(v.spread_low_bps <= v.spread_bps) and np.all(v.spread_bps <= v.spread_high_bps)
    assert np.all(v.spread_low_bps > 0) and np.all(v.price_low > 0)


def test_intervals_nested_as_confidence_rises(model, test_set):
    v90, v95 = model.predict(test_set.X, 0.10), model.predict(test_set.X, 0.05)
    assert np.all(v95.price_low <= v90.price_low + 1e-12)
    assert np.all(v95.price_high >= v90.price_high - 1e-12)


def test_illiquid_bonds_get_wider_intervals(model, test_set):
    v = model.predict(test_set.X, 0.1)
    width = v.spread_high_bps - v.spread_low_bps
    stale = test_set.X[:, FEATURES.index("years_since_trade")]
    assert np.median(width[stale > 1.5]) > 1.5 * np.median(width[stale < 0.25])


def test_beats_naive_comparable_pricing(model, test_set):
    from illiquid_valuation.bond_math import price_from_yield
    v = model.predict(test_set.X, 0.1)
    comp = test_set.X[:, FEATURES.index("comparable_spread_bps")]
    naive = price_from_yield(test_set.X[:, 3], test_set.rf + comp / 1e4, test_set.X[:, 2])
    assert np.abs(v.price - test_set.price).mean() < 0.5 * np.abs(naive - test_set.price).mean()


# ------------------------------------------------------ robustness / edges
def test_deterministic(test_set):
    a = IlliquidBondValuer(seed=3).fit(generate(2000, seed=1)).calibrate(generate(1000, seed=2))
    b = IlliquidBondValuer(seed=3).fit(generate(2000, seed=1)).calibrate(generate(1000, seed=2))
    va, vb = a.predict(test_set.X[:200]), b.predict(test_set.X[:200])
    assert np.array_equal(va.price, vb.price) and np.array_equal(va.price_low, vb.price_low)


def test_predict_before_fit_or_calibrate_fails(test_set):
    m = IlliquidBondValuer()
    with pytest.raises(RuntimeError):
        m.predict(test_set.X)
    m.fit(generate(500, seed=1))
    with pytest.raises(RuntimeError):
        m.predict(test_set.X)


@pytest.mark.parametrize("col,value", [("maturity", 0.0), ("maturity", -2.0),
                                       ("comparable_spread_bps", 0.0), ("coupon", -0.01),
                                       ("years_since_trade", -1.0), ("coupon", np.nan),
                                       ("maturity", np.inf)])
def test_bad_inputs_rejected(model, test_set, col, value):
    X = test_set.X[:5].copy()
    X[0, FEATURES.index(col)] = value
    with pytest.raises(ValueError):
        model.predict(X)


def test_wrong_shape_rejected(model, test_set):
    with pytest.raises(ValueError):
        model.predict(test_set.X[:, :5])


def test_out_of_range_input_is_flagged(model, test_set):
    X = test_set.X[:3].copy()
    X[0, FEATURES.index("maturity")] = 60.0          # longer than anything seen in training
    v = model.predict(X)
    assert v.extrapolating[0] and np.isfinite(v.price[0])


def test_conformal_quantile_math():
    scores = np.arange(1, 10, dtype=float)            # n = 9
    assert conformal_quantile(scores, 0.2) == 8.0     # ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(scores, 0.05) == float("inf")  # needs 10 > n points
    with pytest.raises(ValueError):
        conformal_quantile(scores, 1.5)


def test_tiny_calibration_set_never_overconfident(test_set):
    m = IlliquidBondValuer().fit(generate(1000, seed=1)).calibrate(generate(20, seed=2))
    v = m.predict(test_set.X[:50], alpha=0.01)
    # With too little evidence the interval must be unbounded rather than falsely tight.
    assert np.all(v.price_low <= test_set.price[:50]) and np.all(v.price_high >= test_set.price[:50])
