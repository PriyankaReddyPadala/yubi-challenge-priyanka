# Illiquid Bond Valuation with Calibrated Uncertainty

**Yubi Engineering Campus Challenge, Problem 2.** Prices bonds that rarely trade
and gives every price a confidence interval with a mathematical coverage
guarantee (e.g. "₹97.40, 90% interval ₹95.10 to ₹99.20").

## Run it (one command)

```bash
make run          # = docker build -t yubi-illiquid . && docker run --rm yubi-illiquid
```

This runs the 86 automated tests, then the full evaluation on unseen data.
Total time is about 20 seconds (well under the 3-minute limit).

Without Docker (Python 3.12 or 3.13):

```bash
make local        # installs pinned deps, runs tests, runs evaluation
```

## Execution flow

```
data.py        generate synthetic market (train / calibration / test / stress use different seeds)
   │
model.py       fit()       mean model: predicts log(spread / comparable spread)      [gradient boosting]
   │                       scale model: predicts how big the error usually is     [gradient boosting]
   │           calibrate() conformal quantile per liquidity group on held-out bonds
   │           predict()   point spread ± q · scale  →  convert to price interval
   │
bond_math.py   spread + risk-free curve → yield → clean price (exact formula, tested)
   │
pipeline.py    coverage at 50/80/90/95%, baselines, stress test, timing → results/report.json
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/illiquid_valuation/bond_math.py` | Deterministic price ↔ yield math |
| `src/illiquid_valuation/data.py` | Synthetic bond market generator |
| `src/illiquid_valuation/model.py` | Model, conformal calibration, input validation |
| `src/illiquid_valuation/pipeline.py` | Evaluation, baselines, report |
| `tests/` | 86 unit, edge-case and invariant tests |
| `requirements.lock` | Every dependency pinned to an exact version |
| `SUBMISSION.md` | Technical write-up |

## Options

```bash
PYTHONPATH=src python -m illiquid_valuation --n-train 50000 --n-test 20000 --seed 7
```
