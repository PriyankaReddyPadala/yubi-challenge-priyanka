"""Synthetic bond market.

Real illiquid-bond data is proprietary, so we simulate a market whose structure
mirrors how practitioners think about credit:

    yield  = risk-free rate(maturity) + credit spread
    spread = comparable liquid spread (same rating & sector)
             + bond-specific adjustment (maturity, size, coupon, staleness)
             + noise that grows when the bond is illiquid

The model only sees what a desk would see: bond terms, rating, sector, how long
since it last traded, and the spread of a liquid comparable. The "true" spread
is hidden and used only to score the model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bond_math import price_from_yield

RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
SECTORS = ["Financials", "Industrials", "Utilities", "Energy", "Tech", "Consumer"]

# Base credit spread in basis points for each rating (roughly market-shaped).
RATING_BASE_BPS = np.array([40, 60, 95, 160, 300, 480, 900], dtype=float)
SECTOR_MULT = np.array([1.05, 1.00, 0.85, 1.25, 1.10, 0.95])

FEATURES = ["rating", "sector", "maturity", "coupon", "log_issue_size",
            "years_since_trade", "comparable_spread_bps"]
CATEGORICAL = [0, 1]  # column indices of rating and sector


@dataclass
class BondSet:
    X: np.ndarray            # (n, 7) features, column order = FEATURES
    spread_bps: np.ndarray   # true spread (hidden in real life)
    rf: np.ndarray           # risk-free yield (decimal)
    price: np.ndarray        # true clean price per 100

    def __len__(self) -> int:
        return len(self.spread_bps)


def risk_free_curve(maturity, level=0.040, slope=-0.012, curve=0.010, tau=2.5):
    """Nelson-Siegel zero curve, decimal yield for each maturity in years."""
    t = np.asarray(maturity, dtype=float) / tau
    f1 = (1 - np.exp(-t)) / t
    return level + slope * f1 + curve * (f1 - np.exp(-t))


def generate(n: int, seed: int, market_stress: float = 1.0,
             max_maturity: float = 30.0) -> BondSet:
    """Simulate `n` bonds. `market_stress` > 1 widens every spread and the noise
    (used for out-of-sample stress testing)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if market_stress <= 0:
        raise ValueError("market_stress must be positive")
    rng = np.random.default_rng(seed)

    rating = rng.choice(len(RATINGS), size=n, p=[.05, .12, .25, .30, .14, .10, .04])
    sector = rng.integers(0, len(SECTORS), size=n)
    maturity = np.round(rng.uniform(0.5, max_maturity, size=n) * 2) / 2  # whole half-years
    log_size = rng.normal(6.0, 0.8, size=n)          # log of issue size (millions)
    staleness = rng.exponential(0.6, size=n)          # years since last trade
    staleness = np.minimum(staleness, 5.0)

    base = RATING_BASE_BPS[rating] * SECTOR_MULT[sector] * market_stress

    # Liquid comparable: same rating & sector, observed with small quote noise.
    comparable = base * np.exp(rng.normal(0, 0.05, size=n))

    # Bond-specific adjustment (nonlinear, so a model has to learn it).
    term = 1.0 + 0.25 * np.log1p(maturity / 5.0)                 # longer = wider
    size_premium = 18.0 * np.clip(6.5 - log_size, 0, None)        # small issues wider
    stale_premium = 25.0 * np.sqrt(staleness) * (1 + rating / 3)  # illiquidity premium
    true_mean = base * term + size_premium + stale_premium

    # Noise: illiquid & risky bonds are much harder to price (heteroskedastic).
    noise_sd = (0.04 + 0.10 * np.sqrt(staleness)) * true_mean
    spread = np.maximum(true_mean + rng.normal(0, 1, size=n) * noise_sd, 1.0)

    rf = risk_free_curve(maturity)
    # Coupons set near issue yield, then market moved: realistic premium/discount.
    coupon = np.round((rf + base / 1e4 + rng.normal(0, 0.01, size=n)) * 800) / 800
    coupon = np.clip(coupon, 0.0, None)

    price = price_from_yield(coupon, rf + spread / 1e4, maturity)
    X = np.column_stack([rating, sector, maturity, coupon, log_size, staleness, comparable])
    return BondSet(X=X, spread_bps=spread, rf=rf, price=price)
