# Experiment C — Multi-Asset Q-SPINN on Binance Crypto Basket

**Date:** 2026-11-21T03:12:44.887479  
**Assets:** BTCUSDT, ETHUSDT, SOLUSDT (18 features total)  
**Prediction Horizon:** 5 seconds  
**Clock:** common 1 s grid (v3.1 protocol)  

## Ablation Results

| Model | Accuracy | Macro-F1 | Gate Rate | Hermiticity ‖H−H†‖ | $\omega(A_t)$ (latent-flow diagnostic) | ω>0 rate (unvalidated) |
|---|---|---|---|---|---|---|
| LSTM baseline | 0.584 | 0.549 | n/a | n/a | n/a | n/a |
| Past-return lookup (naive) | 0.594 | 0.530 | n/a | n/a | n/a | n/a |
| SNN only (cheap) | 0.574 | 0.528 | 0.000 | 0.00e+00 | 0.0000 | 0.0% |
| PINN only (always awake) | 0.588 | 0.544 | 1.000 | 0.00e+00 | -0.0216 | 0.2% |
| Q-SPINN Multi-Asset Hybrid | 0.577 | 0.531 | 0.070 | 0.00e+00 | -0.0216 | 0.2% |
| **Majority baseline** | **0.564** | — | — | — | — | — |

## Magnetic Graph Laplacian - antisymmetric phase matrix (diagnostic only)

The learned antisymmetric phase matrix $\Phi_{ij}$ is **gauge-dependent**: individual edge phases can be
shifted by a node gauge transform without changing the physics. Only gauge-invariant loop quantities
are meaningful, and even those are *not* evidence of causal lead-lag between assets.
- BTC-ETH edge phase (gauge-dependent, do not interpret): `-0.8783` rad
- BTC-SOL edge phase (gauge-dependent, do not interpret): `+0.3109` rad
- BTC-ETH-SOL loop flux (gauge-invariant): `-1.3949` rad

No lead-lag claim is made from these numbers. A lead-lag statement requires an out-of-sample predictive
increment over directional temporal baselines (see docs/RUNBOOK_TEAMMATE.md, item 20).
