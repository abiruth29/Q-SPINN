# Where the framework PDF and the code differ

Compared: `Q_SPINN_Mathematical_Framework_v3_Validated.pdf` (kept in the main checkout, not tracked in git) against
`experiments/exp_B_hybrid_fi2010/train.py` and `experiments/qspinn_core.py`, as used for the FI-2010 runs (one stock
stream, `N_ASSETS = 1`, default flags). `paper_draft.md` follows the code throughout. Neither the model nor the PDF was
edited. Equation numbers are the PDF's.

## A. Differences that need a decision before submission

| # | Topic | PDF | Code | Consequence |
|---|---|---|---|---|
| A1 | Local Hamiltonian | `H_local = iK` with `K` real skew-symmetric, so H is purely imaginary (Eqs. 9.2, 14.2, 27.1, 36.1) | `H = Herm(M_re + i·M_im)`: the real symmetric part is learned too (`hermitian_from_raw`, `train.py` `_assemble`) | With a real part, `−iH` has an imaginary component. The dynamics are then complex even for one asset, and the PDF's statement that the local form is only a relabelling of real skew dynamics (Secs. 9, 32) no longer holds. **Settled 2026-12-16: the code stays, the PDF must be updated** (see below). |
| A2 | Origin of the generator | Estimated from data by maximum likelihood (EM, Kalman filter, RTS smoother) as the Jacobian of a drift model, then split into `S + K` (Secs. 4–7, 23) | `S` and `H` are free outputs of a small network fed feature differences, trained mostly by the classification loss | The code has no separately estimated market generator. "Decomposition of an estimated generator" cannot be claimed. |
| A3 | Cross-fitting | Generator fitted and frozen on one subset, predictor trained on a disjoint subset (Sec. 26) | Generator, encoder and head trained jointly on the same samples | The residual is a self-consistency penalty and carries the circularity that the PDF warns about. The `train.py` log line "EM Cross-Fitted Training" is inaccurate. |
| A4 | Role of the spiking network | Sets an operational clock `dτ = (1 + γŜ)dt` that speeds up the market dynamics (Eqs. 16.1–16.3) | Independent classifier plus a binary router. The heavy path uses a fixed step of 1 and receives nothing from the SNN | The main coupling in the PDF is not implemented. Conversely, the paper's central mechanism, confidence routing, is not in the PDF. |
| A5 | Stochastic forcing | Latent Ornstein–Uhlenbeck forcing `η`, drift input `U` (Eqs. 17.2, 18.3) | None. The transition is the deterministic `exp(S − iH)` | Do not describe the model as an open stochastic system. |
| A6 | Covariance | Exact Van Loan covariance, pseudo-covariance and a covariance residual (Secs. 20–22, 24, 26.2) | Van Loan and covariance modules exist but are switched off (`QSPINN_USE_COV=0`) and are not in any optimiser | No uncertainty propagation in any reported result. |

**A1 decision.** The user decided to keep the code's general complex Hermitian `H`, with its learned real part. The PDF is
what needs updating; it has not been edited. Places to change:

- Sec. 9 and Eq. 9.2: `H_local = iK` becomes a special case (zero real part), not the definition.
- Sec. 9.1: the forced zero eigenvalue holds only for a purely imaginary `H` of odd dimension.
- Secs. 11, 32 and 33 (item 3): these say the local form adds no new dynamics and that complex structure comes only from the
  cross-asset graph. With a real part, the local dynamics are complex even for one asset.
- Eqs. 14.2, 27.1 and 36.1, Sec. 31.4 and the checklist in Sec. 34.3: replace `iK` by a general Hermitian block.

A2–A6 are still open.

## B. Differences that the method section must describe correctly

| # | Topic | PDF | Code |
|---|---|---|---|
| B1 | State vector | Five engineered quantities per asset: imbalance, momentum, liquidity, volatility, concentration (Eq. 3.6) | All 144 FI-2010 features, mapped by a learned network to a complex vector of dimension 8 |
| B2 | Observed vs latent state | The generator acts on the standardised market state | The generator acts on the learned latent `ψ`. Its eigenvalues do not describe market variables directly |
| B3 | Forced zero eigenvalue | Follows from the odd dimension `n_x = 5` (Sec. 9.1) | Does not apply: dimension 8, and H has a real part |
| B4 | Graph coupling | Magnetic Laplacian with a coordinate coupling matrix `L ⊗ Θ` (Eqs. 13.3, 14.2) | Absent for FI-2010 (one stream). The multi-asset branch uses the plainer `L ⊗ I` |
| B5 | Generator coefficients | Constant inside a window, from the likelihood | Recursive smoothing of per-step network outputs with a Kalman-*style* gain that does not depend on the data; Gaussian noise added in training only |
| B6 | Bounds and scale | None | `S` and `H` multiplied by a learned scale and clipped to Frobenius norms 1 and 2 |
| B7 | Mean residual | Continuous form `ż − A z − b` at collocation points (Eqs. 26.2, 26.3) | One-step discrete form on the last pair of the window, relative to the state norms, with the generator built only from earlier steps |
| B8 | Norm balance | Differential form with forcing terms (Sec. 26.3) | Finite-step relative growth against `U†U − I`, without forcing |
| B9 | Scale anchor | "No global unit-norm loss is used" (Sec. 30) | A window-level penalty `(log mean‖ψ‖²)²`. It is weaker than a per-step unit norm, but it does pull the mean norm to 1 |
| B10 | Input to the SNN | Membrane driven by a standardised event-energy feature (Eqs. 15.3, 15.5) | Signed change spikes on all 144 features, with thresholds of 1.5 × the training mean absolute change |
| B11 | Membrane leak | `exp(−Δt/τ)` with irregular intervals (Eq. 15.2) | Same formula, but `Δt = 1` for every FI-2010 step, so the leak is constant in time. The layer name `IrregularLIFLayer` overstates this |
| B12 | Reset | `−S·v_reset` (Eq. 15.3) | Subtracts the threshold (1). The code comment says "Hard reset", but it is a subtractive reset |
| B13 | Surrogate spike | Sigmoid surrogate (Eq. 15.7) | Hard spike forward, arctan-type derivative backward, fixed slope `softplus(2)` |
| B14 | Loss | Prediction, mean, covariance, norm, noise, early-warning and regularisation terms in one objective (Eq. 30.1) | Three separate stages. The covariance and noise terms are zero or absent |
| B15 | Early-warning | Multi-indicator risk head with forward-looking labels (Sec. 28) | Only `ω = λ_max(S)`, aligned with a *trailing* volatility flag. The paper makes no early-warning claim |
| B16 | Gate target | Not specified; warns against training the residual only on gated samples (Sec. 16.1) | Gate head trained on routed cross-entropy plus the trailing-volatility flag. The heavy path is trained on all windows, which agrees with the PDF's warning |
| B17 | Validation | Model selection by likelihood, AIC/BIC and innovation tests (Secs. 17.1, 34) | Validation macro-F1 only |

## C. Points where PDF and code agree

- `A = S − iH` with `S` real symmetric, `H` Hermitian and `S` independent of `H` (Eqs. 10.3, 18.2).
- The matrix exponential is used for the frozen-window transition (Eq. 22.2).
- The norm changes only through `S`, so `S = 0` gives a unitary transition (Eqs. 10.9, 32.4).
- "Quantum-inspired" refers to the mathematics only, with no physical quantum claim (Sec. 1).

## D. Related wording problems elsewhere in the repository

- `Q_SPINN_COMPLETE_REFERENCE_DOCUMENT.md` is marked superseded. It also says `ψ` is unit-normalised at every step, has a
  dissipative `Γ ≥ 0`, and fuses the paths softly. None of these holds in v3.1.
- `results_fi2010_draft.md` Section 5.1 calls the gate "trained end-to-end in stage C". Only the gate's linear head (65
  weights) and two loss weights are trained there; everything else is frozen. The draft uses "trained gate head".
- `results_fi2010_draft.md` calls each input step an event. The dataset paper states that a record summarises 10 events, so
  a 20-step window is 20 records and the label "k = 10" looks one record ahead. The draft states this.
