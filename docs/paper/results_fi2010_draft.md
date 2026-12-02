# Results: FI-2010 (draft v0.1, 2026-12-02)

> Draft for the paper's FI-2010 results section. The k=10 numbers are final (5 seeds, v3.1 protocol). The k=20 / k=50
> rows and the paper-settings DeepLOB result are placeholders marked **[TBD: …]**, filled from the q13 queue
> (`release_logs/q13_queue.log`). Sources: `experiments/exp_B_hybrid_fi2010/SEEDS_k10.{md,json}`,
> `seed_study_k10_s*.json`, `RESULTS_k10_s*.md`, `op_counts_k10_s0.json`, `deeplob_check_*.json`.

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
| Heavy path alone (always on) | **0.802** [0.800, 0.803] | **0.866** |
| Hybrid, learned gate (2.7% routed) | 0.787 [0.784, 0.790] | 0.858 |
| Hybrid, confidence cascade (18.1% routed) | **0.806** [0.805, 0.807] | [TBD: add accuracy to seed study] |

Both of our paths beat both baselines by a wide margin: the heavy path beats the LSTM by +0.072 [+0.066, +0.078], and
even the spiking cheap path alone beats DeepLOB by +0.073 [+0.068, +0.079]. The heavy path beats the cheap path by
+0.015 [+0.012, +0.018], and the paired bootstrap finds this gap significant in all five seeds.

**DeepLOB comparability.** Our DeepLOB macro-F1 (0.713) is far below the 83.40% F1 reported by Zhang et al. (2019,
Table II, Setup 2, k=10). The metric explains most of the gap; window length, the suspected cause, does not:

1. *Metric.* The original table reports recall equal to accuracy for every model row (84.47 / 84.47), which holds only
   under support-weighted averaging. Its F1 is therefore weighted, not macro. On a 71%-majority test set the two
   differ by about 0.09.
2. *Not window length.* Our shared 20-event window leaves only 2 time steps for DeepLOB's LSTM after its six unpadded
   (4×1) convolutions; the paper uses 100-event windows (82 LSTM steps). Over 3 seeds at 100 events (our training
   settings) DeepLOB reaches macro-F1 0.715 [0.700, 0.731], weighted F1 0.808 [0.795, 0.821] and accuracy 0.803
   [0.788, 0.818]: +0.002 macro-F1 over 20 events. The paper reports weighted F1 0.834 and accuracy 0.845.

Even the 100-event DeepLOB stays about 0.07 macro-F1 below our SNN cheap path and 0.09 below the heavy path. The
remaining gap to the paper is in training settings (Adam with lr 0.01 and ε = 1, batch 32, early stopping on validation
accuracy with patience 20). [TBD: paper-settings run `deeplob_check_paper_s0.json`. Report weighted precision, recall,
F1 and accuracy against Table II, and state whether the original number is reproduced.] Test days also differ slightly
because of our segment purge, so the accuracy comparison is indicative only.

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
on the crypto experiment (Section [TBD]); there, on the CPU, the fast-path hybrid ran 2.5–3× faster than the heavy
path, while on the GPU the cost of selecting the routed windows cancelled the saving.

## 5.5 Robustness across horizons

**Table 5.4.** Mean over seeds, with the 95% interval across seeds in brackets. [TBD: filled from `SEEDS_k20.md` and
`SEEDS_k50.md`.]

| k | Seeds | SNN | Heavy | Learned gate − random | Confidence hybrid (~18%) | Confidence − always-on heavy |
|---|---|---|---|---|---|---|
| 10 | 5 | 0.787 | 0.802 | +0.0000 | 0.806 | +0.0045 [+0.0040, +0.0051] |
| 20 | [TBD] | | | | | |
| 50 | [TBD] | | | | | |

[TBD: one paragraph. Does the confidence cascade still beat always-on heavy at longer horizons? Does the gate stay at
random? How does the heavy-minus-cheap gap change with k?]

## 5.6 Summary of claims supported so far

1. Both paths outperform reimplemented LSTM and DeepLOB baselines on FI-2010 k=10 by ≥ 0.06 macro-F1 (5 seeds).
2. Routing by the spiking network's own confidence beats random routing and, from about 18% routed, beats the
   always-on heavy path (+0.0045, significant in 5 of 5 seeds).
3. The end-to-end learned gate does not beat random routing (5 of 5 seeds); we report it as a negative result.
4. Under event-driven cost assumptions the confidence hybrid uses about 1/5 of the heavy path's energy; under dense
   execution the saving is small.

Not yet supported: claims at k=20/50, the DeepLOB replication, and any crypto-market claim beyond the robustness
section (the mean-price label artefact removed about 70% of the crypto advantage).
