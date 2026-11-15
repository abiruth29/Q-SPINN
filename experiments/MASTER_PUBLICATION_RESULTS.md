# Q-SPINN — Master Publication Experimental Results

**Last Updated:** 2026-10-22T05:55:39.546388  
**Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU  
**Execution Mode:** Unattended Automated Experimental Suite  

---

## 1. Multi-Horizon Benchmarking on FI-2010 (Section 25)

Benchmark results across standard FI-2010 prediction horizons (Setup 2) ($k=10, 20, 50$ ticks).

| Horizon (mean ± std over seeds) | Accuracy | Macro-F1 | Gate Rate | $\omega(A_t)$ (latent-flow diagnostic) | Majority acc | Majority macro-F1 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| k=10 | Pending | — | — | — | — | — |
| k=20 | Pending | — | — | — | — | — |
| k=50 | Pending | — | — | — | — | — |


*Baselines (LSTM, re-implemented DeepLOB) are trained on the same Setup 2 split and epoch budget inside each run; see the per-run RESULTS_k*_s*.md. Literature numbers are not comparable (different split) and are not quoted.*

---

## 2. Multi-Seed Statistical Validation (SWAP-12, k=10)

Statistical significance across 5 random seeds (Seeds 0, 1, 2, 3, 4):

| Run | Accuracy | Macro-F1 | Gate Rate | $\omega(A_t)$ | ω>0 rate (unvalidated) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Seed 0 | Pending | — | — | — | — |
| Seed 1 | Pending | — | — | — | — |
| Seed 2 | Pending | — | — | — | — |
| Seed 3 | Pending | — | — | — | — |
| Seed 4 | Pending | — | — | — | — |


---

## 3. Multi-Asset Crypto Basket (Experiment C — BTC, ETH, SOL)

Validates cross-asset Magnetic Graph Laplacian coupling on Binance microstructure data.

| Architecture | Accuracy | Macro-F1 | Gate Rate | Status |
|:---|:---:|:---:|:---:|:---:|
| **Q-SPINN Multi-Asset** | 0.539 | 0.528 | 0.037 | ✅ Trained |


### Phase-matrix diagnostic (no lead-lag claim)
- **BTC-ETH-SOL loop flux (gauge-invariant):** `-1.0577` rad
- Individual edge phases are gauge-dependent and are not reported. A lead-lag statement requires an out-of-sample predictive
  increment over directional temporal baselines, which this run does not test.

---

## 4. How to read these tables

1. The gate rate is a routing-budget statistic, not a compute saving; use the measured latency in `routing_study_k*_s*.json`.
2. $\omega(A_t)$ is a latent-flow diagnostic; whether it forecasts instability is decided only by `early_warning_k*_s*.json`.
3. $\|H-H^\dagger\|=0$ because $H$ is constructed Hermitian; it is a code check, not a result.
4. Every number here was produced under protocol `v3.1.1-setup2-commonclock`; results from other protocols are ignored.
