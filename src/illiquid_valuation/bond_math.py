"""Deterministic fixed-rate bond math.

A bond pays a coupon `freq` times a year and returns the face value at maturity.
Its price is the sum of every future payment discounted at the bond's yield:

    P = sum_{k=1..n} (C/f) / (1 + y/f)^k  +  F / (1 + y/f)^n

where C = annual coupon amount, f = payments per year, y = annual yield,
n = number of remaining payments, F = face value (100).

All prices are "clean" prices per 100 face value. Maturities are rounded to
whole coupon periods, so there is no accrued interest to handle.
"""
from __future__ import annotations

import numpy as np

FACE = 100.0


def n_periods(maturity_years, freq: int = 2) -> np.ndarray:
    """Number of remaining coupon payments (at least 1)."""
    m = np.asarray(maturity_years, dtype=float)
    if np.any(~np.isfinite(m)) or np.any(m <= 0):
        raise ValueError("maturity must be a positive, finite number of years")
    return np.maximum(1, np.rint(m * freq)).astype(int)


def price_from_yield(coupon_rate, yield_rate, maturity_years, freq: int = 2) -> np.ndarray:
    """Clean price per 100 face. Vectorised over all three inputs.

    coupon_rate and yield_rate are decimals (0.05 = 5%).
    """
    if freq not in (1, 2, 4, 12):
        raise ValueError("freq must be 1, 2, 4 or 12")
    c = np.asarray(coupon_rate, dtype=float)
    y = np.asarray(yield_rate, dtype=float)
    if np.any(c < 0):
        raise ValueError("coupon rate cannot be negative")
    if np.any(y <= -freq):
        raise ValueError("yield too negative: discount factor undefined")
    n = n_periods(maturity_years, freq)
    c, y, n = np.broadcast_arrays(c, y, n)

    r = y / freq                      # yield per period
    coupon = FACE * c / freq          # cash paid each period
    disc_n = (1.0 + r) ** (-n)        # discount factor of the last payment
    # Annuity factor sum_{k=1..n} (1+r)^-k ; when r == 0 it is simply n.
    with np.errstate(divide="ignore", invalid="ignore"):
        annuity = np.where(np.abs(r) < 1e-12, n, (1.0 - disc_n) / r)
    return coupon * annuity + FACE * disc_n


def yield_from_price(price, coupon_rate, maturity_years, freq: int = 2,
                     tol: float = 1e-12, max_iter: int = 200) -> np.ndarray:
    """Inverse of price_from_yield, by bisection.

    Price falls strictly as yield rises, so bisection always converges.
    """
    p = np.asarray(price, dtype=float)
    if np.any(p <= 0):
        raise ValueError("price must be positive")
    lo = np.full(np.broadcast(p, coupon_rate, maturity_years).shape, -0.99)
    hi = np.full_like(lo, 5.0)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        too_cheap = price_from_yield(coupon_rate, mid, maturity_years, freq) > p
        lo = np.where(too_cheap, mid, lo)   # model price too high -> yield must rise
        hi = np.where(too_cheap, hi, mid)
        if np.max(hi - lo) < tol:
            break
    return 0.5 * (lo + hi)
