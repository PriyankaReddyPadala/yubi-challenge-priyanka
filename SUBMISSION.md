# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Padala Sri Vyshnavi Priyanka Reddy
**Institution & Roll Identifier:** VIT-AP University | 23BCE8519
**GitHub Repository Link:** https://github.com/PriyankaReddyPadala/yubi-challenge-priyanka
**Target Commit Hash:** f472c183e78bba52057ef2ed56748230dccc3347 (all code; the next commit only fills in this header)

## 1. Problem Definition
Many bonds trade rarely, so no recent market price exists, yet desks must still mark them. The task is to estimate a fair price **and** state how uncertain that estimate is, with intervals whose stated confidence is actually true (a "90%" interval must contain the real price about 90% of the time).

## 2. Solution Approach
1. User supplies bond terms (rating, sector, maturity, coupon, issue size), years since last trade, and the spread of a liquid comparable bond.
2. System returns a fair price, a spread, a price interval at the chosen confidence, and an extrapolation flag if inputs lie outside the training range.
3. Uncertain bonds (stale, risky) automatically get wider intervals.

**Trade-offs:** Predicting the deviation from a comparable bond, rather than the raw spread, keeps estimates anchored to the observable market. I chose conformal prediction over Bayesian or quantile-only models because its coverage guarantee needs no distributional assumptions.

## 3. User Interface
CLI and Python API (`IlliquidBondValuer.predict(X, alpha)`). Outputs a summary and `results/report.json`.

## 4. System Architecture & Technical Approach
**Data:** real illiquid-bond data is proprietary, so a synthetic market is generated: yield = Nelson-Siegel risk-free curve + credit spread. The spread depends nonlinearly on rating, sector, maturity, issue size and staleness; noise grows with illiquidity. Each data split uses a different seed.

**Model:**
- Target z = log(spread / comparable spread).
- Mean model m(x): gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`). Fast on tabular data; handles categorical features natively.
- Scale model s(x): a second GBM fitted on **out-of-fold** absolute residuals, so it learns honest error sizes.
- **Split conformal calibration:** score = |z − m(x)| / s(x) on held-out bonds; q = ⌈(n+1)(1−α)⌉-th smallest score; interval = m(x) ± q·s(x). This guarantees P(covered) ≥ 1−α for exchangeable data.
- **Mondrian (group-wise) calibration:** q is computed separately for 4 liquidity groups, so the guarantee holds for stale bonds too, not just on average.
- Price is strictly decreasing in spread, so the spread interval maps to a price interval with identical coverage.

## 5. Invariants & Edge Conditions
Guaranteed and tested (86 tests):
- Par bond prices at exactly 100; hand-computed cash flows match; price strictly decreasing in yield; price↔yield round trip.
- Coverage ≥ 1−α (within 3 standard errors) at α = 0.5/0.2/0.1/0.05, on several unseen samples and inside every liquidity group.
- low ≤ estimate ≤ high; positive spreads and prices; 95% intervals contain 90% intervals.
- Too few calibration points → unbounded interval, never falsely tight.
- Rejects NaN/∞, wrong shape, non-positive maturity or comparable spread, negative coupon. Flags extrapolation.
- Deterministic for a fixed seed.

## 6. Empirical Benchmarks
Environment: Python 3.13, numpy 2.5.3, scikit-learn 1.9.1, 2-core x86_64. 20,000 train / 5,000 calibration / 10,000 test bonds, seed 42.

| Target | Actual coverage | Mean width (price) | Median width (bps) |
|---|---|---|---|
| 50% | 50.1% | 3.42 | 34.4 |
| 80% | 79.0% | 6.50 | 65.4 |
| 90% | 89.8% | 8.34 | 84.5 |
| 95% | 94.8% | 10.14 | 102.3 |

- Price MAE: **2.04** vs 9.23 for naive comparable pricing (per 100 face).
- 90% coverage by liquidity: adaptive **90.1% liquid / 89.6% illiquid**; constant-width baseline 98.1% / **68.3%** (badly overconfident on illiquid bonds).
- Stress regime (spreads ×1.8, never seen): coverage drops to **85.2%**, because the exchangeability assumption is broken.
- Speed: fit + calibrate 1.9 s; inference ≈ 200,000 bonds/s.

## 7. Trade-Offs & Scalability Limits
- Split conformal spends 5,000 bonds on calibration instead of training. Cross-conformal is more data-efficient but k× slower.
- Guarantee is marginal per group, not per individual bond.
- **Regime shift** is the main weakness. Remediation: rolling recalibration on recent trades, or adaptive conformal inference (adjust α online from observed misses).
- At 10× scale: GBM training is the bottleneck (roughly linear in rows). Remedies: train on a sample, use LightGBM with multithreading, retrain models nightly but recalibrate intraday (calibration is just a sort, O(n log n)). Inference is vectorised and scales horizontally.

## 8. AI Assistance Audit Log
**Tool:** Claude (Anthropic) generated most of the code, tests and this write-up from my instructions. I reviewed, ran and modified it.

**Flawed logic found:** the first version used a single global conformal quantile. Overall coverage looked perfect (89.6% at 90%), but splitting results by liquidity showed bonds untraded for 1.5+ years were covered only **84.8%** of the time, while liquid bonds were over-covered. Global conformal only guarantees *average* coverage, and the scale model (L1 loss → median error) under-estimated errors in the heavy-tailed illiquid group. **Fix:** Mondrian conformal, one quantile per liquidity group, plus a test asserting coverage inside every group. Illiquid coverage rose to 89.6%.
