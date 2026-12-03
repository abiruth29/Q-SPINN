# Results: FI-2010 (draft v0.3, 2026-12-03)

> Draft for the paper's FI-2010 results section. k = 10, 20 and 50 numbers are final (5 seeds each, v3.1 protocol).
> DeepLOB replication: 3 seeds with the authors' TF-notebook recipe under our protocol (`deeplob_check_tfnb_s*.json`)
> and one seed of an exact-protocol port of that notebook (`deeplob_exact_tfnb_s0.json`). Accuracies of the hybrid:
> `HYBRID_ACC.json`; op counts at every horizon and seed: `op_counts_k*_s*.json`, `OP_COUNTS_SUMMARY.json`.
> DeepLOB with the TF-notebook recipe at k = 20 and k = 50: `deeplob_check_tfnb_k{20,50}_s*.json` (3 seeds each). No
> placeholders remain.
> Sources: `experiments/exp_B_hybrid_fi2010/SEEDS_k{10,20,50}.{md,json}`, `seed_study_k*_s*.json`,
> `RESULTS_k*_s*.md`, `op_counts_k10_s0.json`, `deeplob_check_*.json`. Figures: `scripts/make_fi2010_figures.py`.

## 5.1 Setup

**Data and split.** We use FI-2010 (Ntakaris et al., 2018), no-auction, z-score normalised by the dataset authors,
in the Setup 2 split: days 1–6 for training, day 7 for validation (early stopping and all router thresholds), and days
8–10 for test. Windows never cross a stock/day boundary, and the last *k* events of each segment are purged so no
label looks past the end of its segment. Labels are the dataset's three-class mid-price direction at horizon *k*.
"No change" is the majority class (70.7% of test windows at k=10), so we report **macro-F1** as the primary metric,
and accuracy and support-weighted F1 alongside it so our numbers can be compared with published results.

**Models.** The *cheap path* is a two-layer leaky integrate-and-fire spiking network on spike-encoded inputs. The
*heavy path* is the physics-informed latent-dynamics model. The *hybrid* runs the cheap path on every window and calls
the heavy path only on windows selected by a router. Baselines are an LSTM and DeepLOB (Zhang et al., 2019),
reimplemented and trained on the same split.

**Statistics.** Every configuration is trained with 5 seeds (0–4). Across seeds we report the mean and a 95% Student-t
interval (t₀.₉₇₅,₄ · s/√5). Within a seed, differences between two predictors on the same test windows use a paired
moving-block bootstrap (block length 200 events, 1,000 resamples, blocks within a stock/day segment); a difference is
called significant when its 95% interval excludes zero.

**Routing protocol.** Each router produces a score per window, and the top-scoring windows go to the heavy path. To
avoid tuning on the windows we report, the validation day is split in two: half A fits any trainable router (the
benefit head), half B sets the score threshold that routes a target fraction of windows, and that threshold is then
applied unchanged to the test days. Because the threshold is fixed on validation data, the routed share on test
differs slightly from the target (for example 18.1% at a 20% target). Each router is compared against *random*
routing at the same realised fraction, and against the always-on heavy path. Routers:

- **Learned gate:** the architecture's own spiking gate head, trained end-to-end in stage C.
- **Confidence cascade:** score = 1 − max softmax probability of the cheap path (route when the SNN is unsure).
- **Rolling volatility:** 20-event realised volatility of the mid-price (a hand-crafted regime proxy).
- **Benefit head:** ridge regression on cheap-path features predicting where the heavy path helps.
- **Oracle:** routes exactly the windows where only the heavy path is correct (an upper bound, uses test labels).

## 5.2 Predictive performance (k=10)

**Table 5.1.** FI-2010 Setup 2, k=10, test set. Mean over 5 seeds, with the 95% interval across seeds in brackets.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| LSTM | 0.730 [0.725, 0.735] | 0.816 |
| DeepLOB (20-event windows, our training) | 0.713 [0.708, 0.719] | 0.801 |
| SNN cheap path alone | 0.787 [0.784, 0.790] | 0.857 |
| Heavy path alone (always on) | **0.802** [0.800, 0.803] | 0.866 |
| Hybrid, learned gate (2.7% routed) | 0.787 [0.784, 0.790] | 0.858 |
| Hybrid, confidence cascade (18.1% routed) | **0.806** [0.805, 0.807] | **0.870** [0.868, 0.871] |

Both of our paths beat both baselines by a wide margin: the heavy path beats the LSTM by +0.072 [+0.066, +0.078], and
even the spiking cheap path alone beats DeepLOB by +0.073 [+0.068, +0.079]. The heavy path beats the cheap path by
+0.015 [+0.012, +0.018], and the paired bootstrap finds this gap significant in all five seeds.

**DeepLOB comparability.** Our DeepLOB macro-F1 (0.713) is far below the 83.40% F1 reported by Zhang et al. (2019,
Table II, Setup 2, k=10). The metric explains most of the gap, training settings most of the rest; window length, the
suspected cause, does not:

1. *Metric.* The original table reports recall equal to accuracy for every model row (84.47 / 84.47), which holds only
   under support-weighted averaging. Its F1 is therefore weighted, not macro. On a 71%-majority test set the two
   differ by about 0.09.
2. *Not window length.* Our shared 20-event window leaves only 2 time steps for DeepLOB's LSTM after its six unpadded
   (4×1) convolutions; the paper uses 100-event windows (82 LSTM steps in our unpadded build). Over 3 seeds at 100 events (our training
   settings) DeepLOB reaches macro-F1 0.715 [0.700, 0.731], weighted F1 0.808 [0.795, 0.821] and accuracy 0.803
   [0.788, 0.818]: +0.002 macro-F1 over 20 events. The paper reports weighted F1 0.834 and accuracy 0.845.

3. *Training settings close most of the rest.* With the paper's settings (Adam with lr 0.01 and ε = 1, batch 32, no
   gradient clipping or class weights, early stopping on validation accuracy with patience 20; 100-event windows),
   one seed reaches accuracy 0.829, weighted F1 0.819 and weighted precision 0.820 (stopped at epoch 36, best epoch
   16). Against the same seed under our settings that is +0.033 accuracy and +0.016 weighted F1; macro-F1 does not
   move (0.712). Table II reports 0.845, 0.834 and 0.840, so we come within 0.015–0.020 of the published numbers.

**Table 5.1b.** DeepLOB at k = 10, 100-event windows, FI-2010 test set.

| | Macro-F1 | Weighted F1 | Accuracy (= weighted recall) | Weighted precision |
|---|---|---|---|---|
| Our training settings, 3 seeds | 0.715 [0.700, 0.731] | 0.808 [0.795, 0.821] | 0.803 [0.788, 0.818] | 0.816 |
| Paper's training settings, seed 0 | 0.712 | 0.819 | 0.829 | 0.820 |
| Paper's text architecture and settings, seed 0 (seed 1 stopped after 8 identical epochs) | 0.276 (majority class only) | 0.587 | 0.708 | 0.501 |
| Authors' TF-notebook recipe, our protocol, 3 seeds | 0.722 [0.712, 0.733] | 0.823 [0.817, 0.829] | 0.833 [0.827, 0.840] | 0.825 [0.816, 0.834] |
| Zhang et al. (2019), Table II, Setup 2 | – | 0.834 | 0.845 | 0.840 |

4. *Architecture and recipe.* The build above follows the authors' PyTorch notebook: unpadded (4×1) convolutions
   (82 LSTM steps) and BatchNorm after every layer, neither of which the paper describes. Built as the paper's text
   describes it (zero-padded convolutions, 100 LSTM steps, no BatchNorm) and trained with the paper's settings, the
   network collapsed to predicting the majority class from the first epoch in both seeds we ran (validation accuracy
   fixed at 0.631), so the published settings do not train the published architecture for us. The authors' TF notebook
   uses the padded, BatchNorm-free network with channel dropout 0.2 before the LSTM (kept on at inference), Adam at
   lr 1e-4, batch 128, and keeps the weights with the lowest validation loss. Ported to PyTorch and run under our
   protocol (z-score data, day 7 validation, k = 10, early stop after 20 epochs without a validation-loss gain), it
   reaches accuracy 0.833, weighted F1 0.823 and weighted precision 0.825 over 3 seeds (best epochs 52–77).

We treat this as a replication within about 1–1.5 points of Table II on every metric the paper reports (accuracy
−0.012, weighted F1 −0.011, weighted precision −0.015), now over 3 seeds. The split does not explain the remainder
(the authors' code also validates on the last 20% of days 1–7, close to our day 7); data normalisation (the notebook
uses decimal-precision data, we use z-score) and our segment purge may. To check the implementation itself, we also ported the TF notebook's
full protocol (its decimal-precision data files, 80/20 split of the training file, windows across stock/day
boundaries, its label row (the fifth, i.e. the 100-event horizon, which this section does not otherwise report), Keras initialisation and optimiser, 200 epochs, best-validation-loss weights). It produces
the notebook's exact window counts (203,701 / 50,851 / 139,488) and, on one seed, test accuracy 0.753, macro-F1 0.753
and weighted F1 0.754 (best epoch 26), against 0.736, 0.737 and 0.737 in the notebook's saved output. Our DeepLOB
code therefore reproduces the authors' own code (a check of the implementation, not of any horizon in our tables), and the remaining gap to Table II comes from protocol and recipe
differences, not from the implementation. The comparison does
not change our conclusions: the macro-F1 used throughout this section is unaffected by the training settings, DeepLOB
stays 0.065–0.07 macro-F1 below our SNN cheap path and 0.08–0.09 below the heavy path, and both our paths' accuracies
(0.857 and 0.866) exceed even the published DeepLOB accuracy. Test windows differ slightly from the original because
of our segment purge, so the accuracy comparison with Table II is indicative only.

## 5.3 Does routing help? (k=10)

**The learned gate does not beat random routing.** At its own operating point the gate routes 2.7% of windows, and
the hybrid's F1 is indistinguishable from random routing at the same rate: +0.0000 [−0.0004, +0.0004] across seeds,
not significant in any seed. Thresholded at 5, 10 and 20% targets it again matches random routing (differences
≤ 0.0002 in magnitude, none significant), and it stays 0.012–0.014 below the always-on heavy path. Rolling volatility
behaves the same way. We report the learned gate as a negative ablation: in its current training objective it does not
learn which windows the heavy path helps.

**The headroom is real.** The two paths are complementary: on 5.4% of test windows only the heavy path is correct, and
on 4.6% only the cheap path is. An oracle that routes 15% of windows would reach 0.868 [0.863, 0.872] macro-F1, 0.066
above the always-on heavy path. Routing is therefore worth doing; the question is only which signal finds those
windows.

**SNN confidence finds them.** Routing the windows where the spiking cheap path is least confident:

**Table 5.2.** Confidence-cascade routing, k=10. Mean over 5 seeds, with the 95% interval across seeds in brackets.

| Target fraction | Realised routed share | Hybrid macro-F1 | vs random at same share | vs always-on heavy |
|---|---|---|---|---|
| 5% | – | – | +0.0074 [+0.0062, +0.0085] | – |
| 10% | 9.0% | 0.801 [0.799, 0.802] | +0.0127 [+0.0108, +0.0146] | −0.0009 [−0.0022, +0.0003] |
| 20% | 18.1% | 0.806 [0.805, 0.807] | +0.0164 [+0.0147, +0.0182] | **+0.0045** [+0.0040, +0.0051] |
| 30% | 27.7% | 0.807 [0.806, 0.808] | – | **+0.0053** [+0.0048, +0.0058] |

Against random routing the cascade is significant at every fraction in every seed. At about 9% routed it is
statistically level with the always-on heavy path. From about 18% routed it **beats the always-on heavy path**, by
+0.0045 at 18% and +0.0053 at 28%, and the paired bootstrap finds this significant in all five seeds at both fractions.
The hybrid can beat its own heavy expert because the experts are complementary: on the windows the SNN is sure about,
keeping its prediction is more often right than replacing it with the heavy path's.

The benefit head also beats random (+0.007 to +0.009) but is less stable across seeds (per-seed gains 0.002–0.014) and
does not beat the always-on heavy path, so the simplest signal, the SNN's own confidence, is also the best one.

## 5.4 Compute cost

**Table 5.3.** Per-window inference cost, FI-2010 k=10 (seed 0, measured test spike rates). Energy uses the 45 nm fp32
figures of Horowitz (2014): 4.6 pJ per multiply-accumulate, 0.9 pJ per accumulate.

| | Dense MACs | Energy, dense execution | Energy, event-driven SNN |
|---|---|---|---|
| SNN cheap path | 0.46 M | 2.10 µJ | 0.041 µJ |
| Heavy path | 0.84 M | 3.85 µJ | – |
| Confidence hybrid at 20% target (event-driven SNN) | – | – | 0.81 µJ (0.21 × heavy) |

Run as ordinary dense computation, the heavy path costs only 1.8× the cheap path's multiply-accumulates, so on a GPU
or CPU the saving from skipping it is modest. Under event-driven (neuromorphic) execution the cheap path's sparse
spikes (6–18% firing rates) make it 94× cheaper than the heavy path, and the confidence hybrid at an 18–20% routed
share uses about a fifth of the always-on heavy path's energy while being more accurate. These are operation-count
estimates under stated hardware assumptions, not measurements on neuromorphic hardware. Wall-clock latency was measured
on the crypto-market experiment, reported separately; there, on the CPU, the fast-path hybrid ran 2.5–3× faster than the heavy
path, while on the GPU the cost of selecting the routed windows cancelled the saving.

**Table 5.3b.** Event-driven energy across horizons: mean over 5 seeds, each seed's own test spike rates, and the
confidence hybrid at its realised routed share (95% interval across seeds).

| | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| SNN spike rates (input / layer 1 / layer 2) | 0.063 / 0.108 / 0.190 | 0.063 / 0.121 / 0.179 | 0.062 / 0.156 / 0.242 |
| SNN energy per window, event-driven | 41 nJ | 42 nJ | 45 nJ |
| Hybrid ÷ always-on heavy, 10% target | 0.101 [0.096, 0.106] | 0.110 [0.108, 0.112] | 0.098 [0.094, 0.102] |
| Hybrid ÷ always-on heavy, 20% target | 0.192 [0.183, 0.200] | 0.208 [0.204, 0.212] | 0.192 [0.184, 0.199] |
| Hybrid ÷ always-on heavy, 30% target | 0.287 [0.276, 0.299] | 0.308 [0.305, 0.311] | 0.291 [0.283, 0.298] |

The heavy path costs 3.85 µJ per window at every horizon (its operation count does not depend on the data). Spike
rates rise slightly with the horizon, but the SNN stays at about 1% of the heavy path's energy, so the hybrid's cost is
set almost entirely by the routed share: about 0.19–0.21 of the heavy path at a 20% target, at every horizon.

## 5.5 Robustness across horizons

**Table 5.4.** FI-2010 Setup 2, test set, macro-F1. Mean over 5 seeds, with the 95% interval across seeds in brackets.
"Sig." counts the seeds in which the paired bootstrap finds the difference significant, with its sign.

| | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| LSTM | 0.730 [0.725, 0.735] | 0.678 [0.670, 0.686] | 0.709 [0.699, 0.720] |
| DeepLOB (20-event windows) | 0.713 [0.708, 0.719] | 0.637 [0.629, 0.645] | 0.762 [0.756, 0.768] |
| DeepLOB (100-event windows, authors' TF recipe, 3 seeds) | 0.722 [0.712, 0.732] | 0.645 [0.642, 0.648] | 0.757 [0.751, 0.764] |
| SNN cheap path alone | 0.787 [0.784, 0.790] | 0.714 [0.711, 0.717] | **0.833** [0.831, 0.834] |
| Heavy path alone (always on) | 0.802 [0.800, 0.803] | **0.804** [0.795, 0.814] | 0.823 [0.820, 0.826] |
| Heavy − SNN | +0.015 [+0.012, +0.018] | +0.091 [+0.082, +0.100] | −0.010 [−0.013, −0.007] |
| Confidence hybrid, 20% target (realised share) | **0.806** (18.1%) | 0.765 [0.760, 0.770] (19.7%) | **0.842** [0.841, 0.844] (18.0%) |
| Confidence − always-on heavy, 20% | +0.0045 [+0.0040, +0.0051]; sig. +5/5 | −0.040 [−0.045, −0.035]; sig. −5/5 | +0.020 [+0.017, +0.022]; sig. +5/5 |
| Confidence − random, 20% | +0.016 [+0.015, +0.018]; sig. +5/5 | +0.033 [+0.031, +0.035]; sig. +5/5 | +0.012 [+0.010, +0.013]; sig. +5/5 |
| Learned gate − random, 20% | +0.000; sig. 0/5 | +0.003 [+0.002, +0.004]; sig. +5/5 | −0.004 [−0.004, −0.003]; sig. −5/5 |
| Learned gate − random, own operating point | +0.000 (2.7%); sig. 0/5 | +0.000 (4.4%); sig. 0/5 | −0.001 (2.7%); sig. −5/5 |
| Oracle at 15% | 0.868 [0.863, 0.872] | 0.868 [0.861, 0.875] | 0.897 [0.894, 0.900] |

**Table 5.4b.** Test accuracy for the same predictors (mean over 5 seeds, 95% interval across seeds).

| | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| DeepLOB (100-event windows, authors' TF recipe, 3 seeds) | 0.833 [0.826, 0.840] | 0.745 [0.736, 0.754] | 0.777 [0.768, 0.786] |
| SNN cheap path alone | 0.857 [0.854, 0.861] | 0.778 [0.776, 0.781] | 0.846 [0.844, 0.848] |
| Heavy path alone (always on) | 0.866 [0.864, 0.868] | **0.847** [0.840, 0.855] | 0.841 [0.838, 0.843] |
| Confidence hybrid, 20% target | **0.870** [0.868, 0.871] | 0.818 [0.814, 0.823] | **0.856** [0.854, 0.858] |

Accuracy tells the same story as macro-F1: the hybrid is the most accurate predictor at k = 10 and k = 50 and sits
between its two experts at k = 20.

![Routing curves](figures/fig_routing_curves.png)

**Figure 5.1.** Test macro-F1 against the realised share of windows routed to the heavy path, mean over 5 seeds. Each
router's threshold is set on validation half B; the dashed line is random routing and the dash-dot line the always-on
heavy path. Generated by `scripts/make_fi2010_figures.py`.

![Hybrid vs heavy](figures/fig_hybrid_vs_heavy.png)

**Figure 5.2.** Confidence hybrid minus the always-on heavy path at 10, 20 and 30% targets, with 95% intervals across
5 seeds.

**Confidence routing beats random routing at every horizon; whether the hybrid beats its heavy expert depends on how
far apart the two experts are.** The confidence cascade beats random routing at all three horizons, at every target
fraction, in every seed (45 of 45 seed × fraction × horizon tests). Against the always-on heavy path the result follows
the heavy − SNN gap:

- *k = 10 (gap +0.015):* the experts are close and complementary, and the hybrid beats always-on heavy from about 18%
  routed (Section 5.3).
- *k = 20 (gap +0.091):* the heavy path is much stronger. On 11.9% of test windows only the heavy path is correct
  (5.0% only the SNN), so at a 20% budget the hybrid recovers about half the gap (0.714 → 0.765) but stays 0.040 below
  always-on heavy, significant in 5 of 5 seeds; at 30% it is still 0.025 below. At this horizon the hybrid is a
  compute–accuracy trade-off, not a free gain.
- *k = 50 (gap −0.010):* the SNN alone beats the heavy path in 5 of 5 seeds. The hybrid still gains by sending its
  least-confident windows to the heavy path: +0.020 over always-on heavy and +0.010 over the SNN alone at 18% routed,
  significant in all seeds at 10, 20 and 30% targets.

The oracle headroom is large at every horizon (0.868–0.897 at 15% routed), so the k = 20 shortfall is a limit of the
routing signal, not of the complementarity.

**The learned gate never learns to route.** At k = 10 it matches random routing. At k = 20 it is slightly above random
at a 20% target (+0.003, one tenth of the confidence cascade's +0.033) but level with random at its own operating
point. At k = 50 it is significantly *below* random (−0.004 at 20%, 5 of 5 seeds), as is rolling volatility: both send
the heavy path windows on which it does worse than the SNN. We keep the learned gate as a negative ablation at all
horizons.

**The benefit head** beats random at every horizon and fraction (5 of 5 seeds, except 4 of 5 at k = 50, 5%). It
over-routes on test, though (at k = 20 a 10% target routes 24% of windows), so its per-target numbers are not directly
comparable with the cascade's. Compared at equal realised share (Figure 5.1), SNN confidence is higher at every share
at k = 10 and k = 20, and at k = 50 up to about 35% routed. The conclusion of Section 5.3 therefore holds across
horizons: the SNN's own confidence is the best routing signal we found.

**Baselines.** Both of our paths beat both reimplemented baselines at every horizon, including DeepLOB with
100-event windows and the authors' own TF-notebook recipe (3 seeds per horizon), which sees five times the history
our paths do. That DeepLOB is within 0.01 macro-F1 of the 20-event build at every horizon (0.722, 0.645, 0.757 against
0.713, 0.637, 0.762), so the baseline's ranking does not depend on how it is trained. The SNN cheap path alone leads
it by 0.065 at k = 10, 0.069 at k = 20 and 0.076 at k = 50; the better of our two paths leads by 0.080, 0.159 and
0.076. On accuracy (Table 5.4b) the gap is similar: 0.833, 0.745 and 0.777 for DeepLOB against 0.866, 0.847 and
0.846 for our better path.

## 5.6 Summary of claims supported so far

All claims are on FI-2010 Setup 2, 5 seeds per horizon, macro-F1.

1. Both paths outperform reimplemented LSTM and DeepLOB baselines at k = 10, 20 and 50, by at least 0.07 macro-F1
   for the better of the two paths. This includes DeepLOB with 100-event windows and the authors' TF-notebook recipe
   (3 seeds per horizon), which the SNN cheap path alone beats by 0.065–0.076.
2. Routing by the spiking network's own confidence beats random routing at every horizon, target fraction and seed.
3. The confidence hybrid beats the always-on heavy path at k = 10 (+0.0045 at 18% routed) and k = 50 (+0.020 at 18%),
   significant in 5 of 5 seeds. At k = 20 it does not: it stays 0.040 below at 20% routed, a compute–accuracy
   trade-off.
4. At k = 50 the SNN cheap path alone beats the heavy path (+0.010, 5 of 5 seeds).
5. The end-to-end learned gate does not learn to route: level with random at k = 10, marginal at k = 20, below random
   at k = 50. We report it as a negative result.
6. Under event-driven cost assumptions the confidence hybrid at a 20% target uses 0.19–0.21 of the heavy path's
   energy at every horizon (op counts for all 15 seeds); under dense execution the saving is small.

7. Our DeepLOB reimplementation, trained with the authors' own TF-notebook recipe, comes within 0.011–0.015 of the
   published accuracy, weighted F1 and weighted precision (3 seeds), and an exact-protocol port of the authors'
   notebook matches its saved test result (accuracy 0.753 vs 0.736, one seed, at the notebook's 100-event horizon), so
   the baseline is sound. The paper's stated
   lr 0.01 with its stated architecture does not train (2 of 2 seeds collapse).

Not yet supported: any crypto-market claim beyond the robustness section (the mean-price label artefact removed about 70%
of the crypto advantage).

## 5.7 Limitations

- **One dataset, one split.** All FI-2010 results use Setup 2 (train days 1–6, validate day 7, test days 8–10); five
  Finnish stocks from 2010. We do not claim the horizon pattern transfers to other markets; the crypto experiment is
  reported separately as a robustness check with different labels.
- **Seeds, not data resamples.** The across-seed intervals capture training randomness on a fixed test period; the
  within-seed block bootstrap captures test-sample noise. Neither captures a shift between periods.
- **Compute is estimated, not measured.** Energy figures are operation counts under 45 nm Horowitz (2014) costs and
  assume event-driven execution of the SNN. We have no neuromorphic hardware measurement; on a GPU, dense execution
  makes the saving small, and wall-clock gains were only seen on CPU (crypto experiment).
- **Baselines are reimplementations.** LSTM and DeepLOB use our split, windows and (for the main table) our training
  settings. Section 5.2 explains why our DeepLOB numbers sit below the published ones; macro-F1 is not the metric the
  original paper reports.
- **Thresholds come from one validation day.** Router thresholds are set on half of day 7, so the realised routed share
  on test drifts from the target (18.0–19.7% at a 20% target). A deployment would need online recalibration.
- **The learned gate result is about this objective.** The gate was trained end-to-end in stage C; a gate trained
  directly on where the heavy path helps (the benefit head is a simple version) may do better, and we have not
  explored that space fully.
