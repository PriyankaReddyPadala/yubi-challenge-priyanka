"""End-to-end run: generate data, fit, calibrate, evaluate, write a report.

Train, calibration and test sets come from *different random seeds*, so test
bonds were never seen during fitting or calibration. A separate stress set
(spreads x1.8) checks behaviour under a market regime the model never saw.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .bond_math import price_from_yield
from .data import RATINGS, BondSet, generate
from .model import IlliquidBondValuer, conformal_quantile, from_target, to_target

ALPHAS = [0.5, 0.2, 0.1, 0.05]


def evaluate(model: IlliquidBondValuer, bonds: BondSet, alpha: float) -> dict:
    v = model.predict(bonds.X, alpha)
    inside = (bonds.price >= v.price_low) & (bonds.price <= v.price_high)
    by_rating = {}
    for r, name in enumerate(RATINGS):
        mask = bonds.X[:, 0] == r
        if mask.sum() >= 30:
            by_rating[name] = round(float(inside[mask].mean()), 4)
    return {
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "coverage": round(float(inside.mean()), 4),
        "mean_width_price": round(float((v.price_high - v.price_low).mean()), 4),
        "median_width_bps": round(float(np.median(v.spread_high_bps - v.spread_low_bps)), 2),
        "price_mae": round(float(np.abs(v.price - bonds.price).mean()), 4),
        "coverage_by_rating": by_rating,
    }


def constant_width_baseline(model: IlliquidBondValuer, cal: BondSet, test: BondSet,
                            alpha: float) -> dict:
    """Same mean model, but one fixed interval width for every bond (no scale model)."""
    r_cal = np.abs(to_target(cal.spread_bps, cal.X) - model.mean_.predict(cal.X))
    q = conformal_quantile(r_cal, alpha)
    m = model.mean_.predict(test.X)
    lo, hi = from_target(m - q, test.X), from_target(m + q, test.X)
    inside_const = (test.spread_bps >= lo) & (test.spread_bps <= hi)

    v = model.predict(test.X, alpha)
    inside_adapt = (test.spread_bps >= v.spread_low_bps) & (test.spread_bps <= v.spread_high_bps)

    # Coverage split by liquidity: a good interval is honest for liquid AND illiquid bonds.
    stale = test.X[:, 5]
    buckets = {"liquid (<3 months since trade)": stale < 0.25,
               "illiquid (>1.5 years since trade)": stale > 1.5}
    split = {name: {"adaptive": round(float(inside_adapt[m_].mean()), 4),
                    "constant_width": round(float(inside_const[m_].mean()), 4)}
             for name, m_ in buckets.items()}
    return {"coverage": round(float(inside_const.mean()), 4),
            "median_width_bps": round(float(np.median(hi - lo)), 2),
            "coverage_by_liquidity": split}


def run(n_train: int, n_cal: int, n_test: int, seed: int, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    train = generate(n_train, seed=seed)
    cal = generate(n_cal, seed=seed + 1)
    test = generate(n_test, seed=seed + 2)
    stress = generate(n_test, seed=seed + 3, market_stress=1.8)

    model = IlliquidBondValuer(seed=seed).fit(train).calibrate(cal)
    t_fit = time.perf_counter() - t0

    # Naive desk baseline: price every bond at its comparable's spread.
    naive = from_target(np.zeros(len(test)), test.X)

    naive_px = price_from_yield(test.X[:, 3], test.rf + naive / 1e4, test.X[:, 2])

    t1 = time.perf_counter()
    model.predict(test.X, 0.1)
    latency = time.perf_counter() - t1

    report = {
        "environment": {"n_train": n_train, "n_cal": n_cal, "n_test": n_test, "seed": seed},
        "calibration_curve": [evaluate(model, test, a) for a in ALPHAS],
        "stress_test_spreads_x1.8": evaluate(model, stress, 0.1),
        "baselines_alpha_0.1": {
            "naive_comparable_price_mae": round(float(np.abs(naive_px - test.price).mean()), 4),
            "constant_width_conformal": constant_width_baseline(model, cal, test, 0.1),
        },
        "timing": {"fit_and_calibrate_s": round(t_fit, 2),
                   "predict_s": round(latency, 4),
                   "bonds_per_second": int(n_test / latency)},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def print_summary(r: dict) -> None:
    print("\n=== Illiquid bond valuation: results on unseen test bonds ===")
    print(f"{'target':>8} {'actual':>8} {'width(price)':>13} {'width(bps)':>11}")
    for row in r["calibration_curve"]:
        print(f"{row['target_coverage']:>8.0%} {row['coverage']:>8.1%} "
              f"{row['mean_width_price']:>13.3f} {row['median_width_bps']:>11.1f}")
    a = r["calibration_curve"][2]
    b = r["baselines_alpha_0.1"]
    s = r["stress_test_spreads_x1.8"]
    print(f"\nPrice MAE: model {a['price_mae']:.3f}  vs  naive comparable "
          f"{b['naive_comparable_price_mae']:.3f}  (per 100 face)")
    print(f"90% intervals: adaptive median width {a['median_width_bps']} bps vs "
          f"constant-width {b['constant_width_conformal']['median_width_bps']} bps")
    for name, c in b["constant_width_conformal"]["coverage_by_liquidity"].items():
        print(f"  {name:<36} adaptive {c['adaptive']:.1%} | constant-width {c['constant_width']:.1%}")
    print(f"Stress regime (spreads x1.8): coverage {s['coverage']:.1%} at 90% target")
    t = r["timing"]
    print(f"Fit+calibrate {t['fit_and_calibrate_s']} s | {t['bonds_per_second']:,} bonds/s\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Illiquid bond valuation with conformal intervals")
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-cal", type=int, default=5000)
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args(argv)
    print_summary(run(a.n_train, a.n_cal, a.n_test, a.seed, a.out))


if __name__ == "__main__":
    main()
