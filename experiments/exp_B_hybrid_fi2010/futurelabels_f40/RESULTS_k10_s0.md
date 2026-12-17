# Experiment B — Full Q-SPINN Hybrid on FI-2010 (k=10, Seed=0)

**Run date:** 2026-12-18T00:53:38  
**Device:** NVIDIA GeForce RTX 3060 Laptop GPU  
**Source code:** [`train.py`](./train.py)

---

## Dataset

| Property | Value |
|---|---|
| Source | FI-2010 NoAuction Z-Score, **Setup 2** (`data/reference/fi2010/fi2010_setup2_future_labels.parquet`; train days 1-7, test days 8-10; windows never cross stock/day segments) |
| Features | 40 of the 144 FI-2010 features (the first 40 are the raw order book: 10 levels × price and volume × bid and ask) |
| Label | `label_k10` (3-class mid-price direction, 10-tick horizon) |
| Seed | 0 |
| Train | Setup 2 days 1-6 |
| Val | Setup 2 day 7 |
| Test | Setup 2 days 8, 9, 10 |
| Normalization | Pre-normalized by FI-2010 authors (Z-score, no leakage) |
| Regime proxy | realized_vol > μ + 2.0σ (rolling 200-tick window) |

## Ablation Results

| Model | Accuracy | Macro-F1 | Gate Rate | Hermiticity ‖H−H†‖ | $\omega(A_t)$ (latent-flow diagnostic) | $\omega>0$ rate (unvalidated, not a crash probability) |
|---|---|---|---|---|---|---|
| LSTM baseline | 0.517 | 0.376 | n/a | nan | n/a | n/a |
| DeepLOB (re-implemented, same split) | 0.526 | 0.395 | n/a | nan | n/a | n/a |
| SNN only | 0.598 | 0.408 | 0.000 | 0.00e+00 | 0.0000 | 0.0% |
| PINN only (always awake) | 0.578 | 0.405 | 1.000 | 0.00e+00 | -0.0276 | 0.4% |
| Q-SPINN (full hybrid) | 0.604 | 0.409 | 0.043 | 0.00e+00 | -0.0276 | 0.4% |
| **Majority baseline** | **0.819** | — | — | — | — | — |

## Training Protocol

Three-stage training was used:

1. **Stage A (100 epochs):** SNN gate cheap head only (heavy path frozen)
2. **Stage B (100 epochs):** Heavy path only + concurrent-regime alignment of ω (SNN frozen)
3. **Stage C (100 epochs):** Gate head only with sparsity calibration (everything else frozen)

## Notes on interpretation

- `‖H − H†‖` is zero because H is *constructed* Hermitian; it checks the code path, it is not an empirical result.
- The gate rate is the **global** share of test windows routed to the heavy expert. It is a budget statistic, not a
  compute saving: measured latency is reported separately by `routing_study.py`.
- $\omega(A_t)=\lambda_{\max}(S)$ is a latent-flow diagnostic. Whether it forecasts instability is decided only by
  `early_warning_study.py` against a rolling-volatility baseline.
- Nothing in this file is a claim about trading performance.

_Rebuilt from the training log by scripts/recover_results_from_log.py._
