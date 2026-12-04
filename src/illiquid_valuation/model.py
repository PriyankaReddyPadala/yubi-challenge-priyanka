"""Point estimate + calibrated interval for illiquid bond prices.

Pipeline
--------
1. Target  z = log(spread / comparable_spread).
   We learn how a bond deviates from its liquid comparable, not the raw spread.
   This keeps the model anchored to observable market levels, so when the whole
   market widens the prediction moves with it.
2. Mean model  m(x)   ~ E[z | x]           (gradient-boosted trees)
3. Scale model s(x)   ~ E[|z - m(x)| | x]  (trained on out-of-fold residuals,
   so it sees honest errors rather than the training fit)
4. Split conformal calibration on a held-out set:
       score_i = |z_i - m(x_i)| / s(x_i)
       q       = the ceil((n+1)(1-alpha))-th smallest score
   Interval for z: m(x) +/- q * s(x).
   Guarantee: for new bonds exchangeable with the calibration set,
   P(true z inside interval) >= 1 - alpha, with no distributional assumptions.
   We compute q separately per liquidity group ("Mondrian" conformal), so the
   guarantee also holds for stale bonds specifically, where errors are largest.
5. Map to price. Price is strictly decreasing in spread and spread is strictly
   increasing in z, so the z-interval maps to a price interval with the same
   coverage: upper price uses the lowest spread and vice versa.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from .bond_math import price_from_yield
from .data import CATEGORICAL, FEATURES, BondSet, risk_free_curve

SCALE_FLOOR = 1e-3
# Liquidity groups (years since last trade). Each group gets its own conformal
# quantile, so the coverage guarantee holds inside every group, not just on average.
LIQUIDITY_EDGES = np.array([0.25, 0.75, 1.5])


def liquidity_group(X: np.ndarray) -> np.ndarray:
    return np.searchsorted(LIQUIDITY_EDGES, X[:, FEATURES.index("years_since_trade")], side="right")


def _gbm(seed: int, loss: str = "squared_error") -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss, max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        categorical_features=CATEGORICAL, random_state=seed)


def to_target(spread_bps: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.log(spread_bps / X[:, FEATURES.index("comparable_spread_bps")])


def from_target(z: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.exp(z) * X[:, FEATURES.index("comparable_spread_bps")]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-valid split-conformal quantile."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:              # too few calibration points: refuse to be overconfident
        return float("inf")
    return float(np.sort(scores)[k - 1])


@dataclass
class Valuation:
    price: np.ndarray
    price_low: np.ndarray
    price_high: np.ndarray
    spread_bps: np.ndarray
    spread_low_bps: np.ndarray
    spread_high_bps: np.ndarray
    extrapolating: np.ndarray   # True if inputs fall outside the training range


class IlliquidBondValuer:
    def __init__(self, seed: int = 0, n_folds: int = 5):
        self.seed = seed
        self.n_folds = n_folds
        self._fitted = False
        self._calibrated = False

    # ---------------------------------------------------------------- fit
    def fit(self, train: BondSet) -> "IlliquidBondValuer":
        X, z = train.X, to_target(train.spread_bps, train.X)
        # Out-of-fold residuals: each bond's error comes from a model that never saw it.
        oof = np.empty_like(z)
        for tr, va in KFold(self.n_folds, shuffle=True, random_state=self.seed).split(X):
            oof[va] = _gbm(self.seed).fit(X[tr], z[tr]).predict(X[va])
        self.mean_ = _gbm(self.seed).fit(X, z)
        # Scale model predicts typical absolute error (L1 loss -> conditional median of |r|).
        self.scale_ = _gbm(self.seed + 1, loss="absolute_error").fit(X, np.abs(z - oof))
        self.lo_, self.hi_ = X.min(axis=0), X.max(axis=0)
        self._fitted = True
        return self

    def calibrate(self, cal: BondSet) -> "IlliquidBondValuer":
        self._check(fitted=True)
        z = to_target(cal.spread_bps, cal.X)
        scores = np.abs(z - self.mean_.predict(cal.X)) / self._scale(cal.X)
        groups = liquidity_group(cal.X)
        self.cal_scores_ = {g: scores[groups == g] for g in range(len(LIQUIDITY_EDGES) + 1)}
        self._calibrated = True
        return self

    # ------------------------------------------------------------ predict
    def _scale(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(self.scale_.predict(X), SCALE_FLOOR)

    def _check(self, fitted=False, calibrated=False):
        if fitted and not self._fitted:
            raise RuntimeError("call fit() first")
        if calibrated and not self._calibrated:
            raise RuntimeError("call calibrate() first")

    def validate_inputs(self, X: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(FEATURES):
            raise ValueError(f"expected shape (n, {len(FEATURES)}) with columns {FEATURES}")
        if not np.all(np.isfinite(X)):
            raise ValueError("inputs contain NaN or infinite values")
        col = {f: X[:, i] for i, f in enumerate(FEATURES)}
        if np.any(col["maturity"] <= 0):
            raise ValueError("maturity must be positive")
        if np.any(col["comparable_spread_bps"] <= 0):
            raise ValueError("comparable spread must be positive")
        if np.any(col["years_since_trade"] < 0) or np.any(col["coupon"] < 0):
            raise ValueError("coupon and years_since_trade cannot be negative")

    def predict(self, X: np.ndarray, alpha: float = 0.1) -> Valuation:
        self._check(fitted=True, calibrated=True)
        X = np.asarray(X, dtype=float)
        self.validate_inputs(X)
        q_by_group = np.array([conformal_quantile(self.cal_scores_[g], alpha)
                               for g in range(len(LIQUIDITY_EDGES) + 1)])
        q = q_by_group[liquidity_group(X)]
        m, s = self.mean_.predict(X), self._scale(X)

        spread = from_target(m, X)
        s_lo, s_hi = from_target(m - q * s, X), from_target(m + q * s, X)

        maturity = X[:, FEATURES.index("maturity")]
        coupon = X[:, FEATURES.index("coupon")]
        rf = risk_free_curve(maturity)

        def px(sp):
            return price_from_yield(coupon, rf + sp / 1e4, maturity)

        cont = np.delete(np.arange(X.shape[1]), CATEGORICAL)
        extrap = np.any((X[:, cont] < self.lo_[cont]) | (X[:, cont] > self.hi_[cont]), axis=1)
        return Valuation(price=px(spread), price_low=px(s_hi), price_high=px(s_lo),
                         spread_bps=spread, spread_low_bps=s_lo, spread_high_bps=s_hi,
                         extrapolating=extrap)
