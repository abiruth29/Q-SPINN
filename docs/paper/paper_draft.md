# Q-SPINN paper: first full draft

> Draft v0.1, 2026-12-16. Journal-neutral Markdown. Results follow `results_fi2010_draft.md` (v0.3), which keeps the full
> detail. Differences between the framework PDF and the code are in `theory_code_gaps.md`; this text follows the code.
> **All FI-2010 model numbers are provisional.** The runs behind them used a training/validation split that differs from
> the protocol in Section 4 (see the note there). They stay in place until the models and baselines are rerun.
> Markers: `[PENDING: ...]` waits for a check or measurement, `[CITE?]` marks a source not fully verified.

## Title options

1. Confidence Routing Between a Spiking Network and a Physics-Informed Model for Limit-Order-Book Prediction
2. When Should the Expensive Model Run? Spiking-Network Confidence as a Routing Signal for Limit Order Books
3. Q-SPINN: A Two-Path Spiking and Quantum-Inspired Model for Mid-Price Direction, with a Study of Routing

Title 2 describes the main finding most directly.

**Authors:** [to be completed]

---

## Abstract

Models that predict short-term price moves from limit order books are usually run at full cost on every input, although
many inputs are easy. We study a two-path model, Q-SPINN, in which a small spiking neural network processes every input
window and a heavier physics-informed model, with a quantum-inspired parameterisation, is called only on selected
windows. The question is which signal should select them. On the public FI-2010 benchmark, with five training seeds at
each of three prediction horizons, routing the windows on which the spiking network is least confident beats random
routing at the same rate at every horizon, routing fraction and seed tested. With about 18% of windows routed, the
hybrid also beats the heavy model run on every window at k = 10 (macro-F1 0.806, a gain of 0.0045 with 95% interval
0.0040 to 0.0051) and at k = 50 (0.842, a gain of 0.020, interval 0.017 to 0.022). At k = 20 it does not: the heavy
model is much stronger there, and the hybrid stays 0.040 below it. A gate head trained inside the architecture does not
learn to route and is reported as a negative result. Both paths beat our LSTM and DeepLOB reimplementations at all
horizons `[PENDING: 40-feature test]`. All model results are provisional `[PENDING: corrected-split rerun]`. Operation counts under an assumed event-driven cost
model put the hybrid at 0.19–0.21 of the heavy model's energy; under dense execution the saving is small. On a
laptop, the hybrid's mean latency was about 1.4 times lower than the heavy model's when windows arrived one at a time on the
CPU, but the hybrid was slower in batches, and the LSTM was faster than all our models. We have not measured energy on
hardware.

**Keywords:** limit order book; mid-price prediction; spiking neural networks; model cascades; selective prediction;
physics-informed learning; quantum-inspired models

---

## 1. Introduction

A limit order book lists the outstanding buy and sell orders for an asset at each price. Its changes carry information
about short-term price moves: over short intervals, price changes are mainly driven by the imbalance between supply and
demand at the best quotes (Cont et al., 2014). Deep networks that read the book directly have become the standard tool
for predicting the direction of the next mid-price move (Zhang et al., 2019; Prata et al., 2024).

These models spend the same computation on every input. Order books update quickly and many updates are uninformative, so
a fixed cost per input is a poor match to the data. A natural alternative is a cascade: a cheap model handles every
input, and an expensive model is called only when needed. This design is well studied in computer vision (Wang et al.,
2017; Wang et al., 2020) but, in our literature search, we found no study of it for order-book prediction. Its value
depends on one question: **which signal tells the system that the expensive model will help?**

We study this question with a two-path model. The *cheap path* is a spiking neural network that reads changes in the
book as sparse binary events. Spiking networks suit this role because their cost on event-driven hardware falls with the
number of spikes. The *heavy path* maps the book to a complex latent state and advances it with a learned linear
generator, under penalties that keep the state consistent with that generator. We call its parameterisation
quantum-inspired because it borrows the algebra of Hermitian operators and density matrices. It runs on ordinary
hardware, and we claim no quantum effect or advantage.

We originally expected a gate trained inside the network to learn when to call the heavy path. It did not. The signal
that works is simpler: the spiking network's own confidence. This paper reports both findings.

**Contributions.**

1. **A controlled study of routing for order-book prediction.** We compare a trained gate, cheap-path confidence, rolling
   volatility, a fitted benefit model, random routing and a label-aware oracle. All use thresholds fixed on validation
   data, five seeds and three horizons.
2. **A simple signal that works.** Routing by spiking-network confidence beats random routing in all 45 combinations of
   seed, fraction and horizon. With about 18% of windows routed it beats the always-on heavy path at k = 10 and k = 50
   `[PENDING: corrected-split rerun]`.
3. **Two negative results.** The trained gate does not learn to route. At k = 20, where the heavy path is much stronger
   than the cheap one, the hybrid stays below the always-on heavy path at every budget we compared (10, 20 and 30%)
   `[PENDING: corrected-split rerun]`.
4. **A two-path model.** We describe a spiking path and a heavy path whose symmetric and Hermitian parts are learned
   separately and share one matrix-exponential propagator.
5. **An audited baseline.** We trace why a DeepLOB reimplementation can fall well below its published scores, and
   separate the effects of metric, window length and training recipe.

Section 2 reviews related work. Section 3 describes the model and Section 4 the experimental protocol. Section 5 gives
results, Section 6 discusses them, Section 7 lists limitations and Section 8 concludes.

---

## 2. Related work

### 2.1 Limit-order-book prediction

Ntakaris et al. (2018) released FI-2010, the first public benchmark for mid-price prediction: five stocks on the Nasdaq
Nordic market over ten consecutive trading days. Convolutional networks were applied to order books by Tsantekidis et al.
(2017) `[CITE?]`. Tran et al. (2019) combined bilinear projection with temporal attention and stressed low computation. DeepLOB
(Zhang et al., 2019) combined convolutions over book levels, an inception module and an LSTM (Hochreiter and Schmidhuber,
1997), and remains the usual reference. Transformer models followed (Wallbridge, 2020; Berti and Kasneci, 2025). Sirignano
and Cont (2019) found relations between order flow and price moves that held across many US stocks, including stocks not
seen in training.

Two benchmark studies temper these results. Prata et al. (2024) re-evaluated fifteen deep models and found large drops on
data other than FI-2010. Briola et al. (2025) showed that predictability depends on each stock's microstructure, and that
high forecasting scores need not give usable trading signals. We therefore limit our claims to FI-2010, and make no
claim about trading.

Some later models report higher F1 on FI-2010 than ours does, notably those of Berti and Kasneci (2025). We have not rerun
them under our protocol, and we do not claim state-of-the-art accuracy. Our subject is routing between two given models.

### 2.2 Spiking neural networks

Spiking networks communicate through binary events in time (Maass, 1997). Surrogate gradients made them trainable with
standard optimisers by replacing the derivative of the spike function in the backward pass (Neftci et al., 2019), and
learnable membrane time constants improve training (Fang et al., 2021). We use both ideas.

Their use in finance is limited. Reid et al. (2014) predicted stock, currency and oil series with a polychronous spiking
network. Gao et al. (2021) used unsupervised spike-timing rules to predict price spikes in futures, and Ezinwoke and
Rhodes (2025) tuned spiking networks for price-spike forecasting in high-frequency stock data. These studies use price
or trade series. We found no earlier work that uses a spiking network on the FI-2010 order-book task, or that uses one as
the first stage of a cascade in this setting.

The energy advantage of spiking networks is often overstated. Yan et al. (2024) show that counting only arithmetic, and
ignoring data movement and memory access, can mislead. Our energy figures are estimates of exactly this limited kind, and
Section 5.4 labels them so.

### 2.3 Physics-informed and quantum-inspired networks

Physics-informed neural networks add the residual of a known differential equation to the training loss (Raissi et al.,
2017). Hamiltonian neural networks build conservation laws into the model (Greydanus et al., 2019). Our heavy path
borrows the residual idea with an important difference: there is no known equation for an order book, so the generator is
itself learned. The residual therefore tests whether the latent state agrees with the model's own dynamics, not with a
physical law.

Complex-valued networks provide the second ingredient. Arjovsky et al. (2016) used unitary transitions to stabilise
recurrent networks, and Trabelsi et al. (2018) developed general building blocks for complex networks. Li et al. (2019)
represented language with quantum-probability objects such as complex states and mixtures. Non-Hermitian operators are an
established topic in physics (Bender, 2007); we use only their linear algebra. All of this runs on classical hardware.

### 2.4 Cascades, early exit and selective prediction

A classifier with a reject option declines uncertain inputs. The optimal trade-off between error and rejection was
analysed by Chow (1970) `[CITE?]` and extended to deep networks by Geifman and El-Yaniv (2017). Chalkidis and Savani
(2021) applied selective classification to trading, where the model takes no position when unsure. A cascade does not
decline; it passes the input to a stronger model. Wang et al. (2017) built cascades from pre-trained networks, and Wang et
al. (2020) showed that simple cascades can match larger models at lower cost. Early-exit networks apply the same idea
inside one model (Teerapittayanon et al., 2016; Huang et al., 2018). Han et al. (2022) survey this family.

Most cascades defer on the first model's maximum softmax probability, although such probabilities are often poorly
calibrated (Guo et al., 2017). Jitkrittum et al. (2023) analysed when this rule is enough. It can fail when the second
model is a specialist, when labels are noisy or when the test distribution shifts. Learning to defer trains the
rejection rule together with the predictor (Mozannar and Sontag, 2020). Our results add a financial case: confidence
finds useful windows at every horizon, while a gate trained on a different target does not.

---

## 3. Method

### 3.1 Overview

The input is a window $x = (x_1, \dots, x_T)$ of $T = 20$ consecutive order-book records with $F = 144$ features each. The
output is one of three classes: the mid-price goes down, stays, or goes up. The model has three parts:

- a cheap path $f_c(x)$, a spiking network that runs on every window;
- a heavy path $f_h(x)$, a latent-dynamics model;
- a router with score $r(x)$ and threshold $\theta$, which picks one path's output:

$$
f(x) = \begin{cases} f_h(x) & \text{if } r(x) \ge \theta, \\ f_c(x) & \text{otherwise.} \end{cases}
$$

The outputs are never mixed. At inference the heavy path is computed only for routed windows.

### 3.2 Cheap path: spiking network

**Spike encoding.** Each feature $j$ gives two binary channels, for upward and downward changes:

$$
e^{+}_{t,j} = \mathbb{1}[x_{t,j} - x_{t-1,j} > \vartheta_j], \qquad
e^{-}_{t,j} = \mathbb{1}[x_{t,j} - x_{t-1,j} < -\vartheta_j], \qquad
\vartheta_j = 1.5\;\overline{|\Delta x_j|}_{\text{train}} .
$$

The thresholds are fitted once on the training rows, leaving out jumps between stock/day segments. The first step of a
window has no predecessor and emits no spikes.

**Spiking layers.** Two fully connected layers of 64 leaky integrate-and-fire neurons follow. For layer input $s_t$:

$$
u_t = \beta\, u_{t-1} + W s_t + b, \qquad
z_t = \mathbb{1}[u_t > 1], \qquad
u_t \leftarrow u_t - z_t, \qquad
\beta = e^{-\Delta t/\tau}.
$$

Each layer learns one time constant $\tau > 0$. The code supports irregular steps, but records are treated as equally
spaced here ($\Delta t = 1$). The backward pass replaces the derivative of the step function by
$\tfrac{\alpha}{2}\big/\big(1 + (\tfrac{\pi}{2}\alpha (u_t - 1))^2\big)$ with a fixed slope $\alpha$.

**Readout.** A non-spiking leaky integrator produces the three class scores: $v_t = 0.9\,v_{t-1} + W_o z_t + b_o$, and
$f_c(x) = v_T$. A second readout of the same kind, with one output, forms the gate head (Section 3.4).

### 3.3 Heavy path: latent linear dynamics

**Latent state.** Two small networks with one tanh layer of 64 units give the real and imaginary parts of a complex state
of dimension $d = 8$:

$$
\psi_t = g_{\mathrm{re}}(x_t) + i\, g_{\mathrm{im}}(x_t) \in \mathbb{C}^{8}.
$$

The state is not normalised, because its norm is meant to grow or shrink.

**Generator.** A third network reads the feature differences $\Delta x_t$. At each step it outputs three real
$8 \times 8$ matrices, collected in a coefficient array $c_t$. A recursive smoother combines them over the window:

$$
\bar c_t = \tilde c_t + K_t\,(c_t - \tilde c_t), \qquad \tilde c_t = \bar c_{t-1} + \lambda\,(c_t - \bar c_{t-1}).
$$

Here $\lambda$ is learned, and $K_t$ follows a Kalman-style recursion with two learned scalars. $K_t$ does not depend on the
data, so this is a learned smoother and not a state-space filter. During training, Gaussian noise with the recursion's
variance is added to the final coefficients; at inference it is off. Writing the smoothed matrices as $M_0, M_1, M_2$, the
generator is

$$
S = \tfrac12 (M_0 + M_0^{\top}), \qquad
H = \tfrac12 \big[(M_1 + iM_2) + (M_1 + iM_2)^{\dagger}\big], \qquad
A = S - iH .
$$

Both parts are multiplied by a learned scale and rescaled so that $\|S\|_F \le 1$ and $\|H\|_F \le 2$. The Hermitian part
$H$ rotates the state and preserves its norm. The real symmetric part $S$ changes the norm and so represents local growth
or decay. The two are learned independently. $H$ is a general complex
Hermitian matrix: its real part is symmetric, its imaginary part is skew-symmetric, and both are learned. With a zero real
part, the propagator would be a real matrix that acts on the real and imaginary parts of $\psi$ separately; the learned real part
couples them. This is a modelling choice, not a claim about the physics of markets.

**Propagation and readout.** The state is advanced one step beyond the window with $U = \exp(A)$. Three vectors are
normalised to unit length: the last state $\psi_T$, the window mean of $\psi_t$ and the forecast $U\psi_T$. For each, we
take the diagonal and the real and imaginary upper-triangular entries of the outer product $\rho = \psi\psi^{\dagger}$,
which do not change with the global phase of $\psi$. The resulting 192 numbers go to a classifier with one hidden layer of
64 ReLU units, which gives $f_h(x)$.

**Consistency penalties.** Three terms regularise the dynamics. The *residual* compares the last state with its one-step
forecast:

$$
\mathcal{L}_{\mathrm{res}} = \mathbb{E}\,
\frac{\|\psi_T - U'\psi_{T-1}\|^2}{\tfrac12\left(\|\psi_{T-1}\|^2 + \|\psi_T\|^2\right)} .
$$

$U'$ is built from a generator that uses information only up to step $T-1$, so the target cannot influence the operator it
is tested against. The *norm balance* $\mathcal{L}_{\mathrm{norm}}$ is the squared difference between the observed relative
growth of $\|\psi\|^2$ and the growth implied by $U'^{\dagger}U'$. The *scale anchor*
$\mathcal{L}_{\mathrm{scale}} = \mathbb{E}\,(\log \tfrac1T\sum_t \|\psi_t\|^2)^2$ stops the state from collapsing to zero.

A fourth term, $\mathcal{L}_{\omega}$, aligns the largest eigenvalue $\omega = \lambda_{\max}(S)$ with recent volatility.
It pushes $\omega$ above 0.02 when a trailing volatility flag $q$ is on, and below −0.02 when it is off. The flag is on if,
at any record in the window, the 20-record volatility of the mid-price exceeds its 200-record rolling mean by two
standard deviations. It uses past data only. We therefore treat $\omega$ as a description of the current state and make no
forecasting claim for it.

### 3.4 Routers

Each router assigns a score to a window, and a higher score means "send to the heavy path".

- **Cheap-path confidence** (the proposed router): $r(x) = 1 - \max_c \operatorname{softmax}(f_c(x))_c$. It needs no training
  and no extra computation beyond the cheap path.
- **Trained gate:** $r(x) = \tanh(v^{g}_T/4)$, where $v^{g}_T$ is the output of the gate head. Its own operating point
  routes when $r(x) > 0$.
- **Rolling volatility:** the 20-record volatility of the mid-price.
- **Benefit head:** ridge regression from six cheap-path quantities (three class probabilities, the top-two margin, the
  entropy and the input spike rate) to the difference in cross-entropy between the two paths.
- **Random:** windows chosen at random, at the same realised fraction as the router it is compared with.
- **Oracle:** windows where only the heavy path is correct are chosen first. It uses test labels and serves only as an
  upper reference.

### 3.5 Training

Training has three stages, each with the Adam optimiser (Kingma and Ba, 2015), batches of 2,048 windows, 100 epochs and
gradient clipping at norm 1. Each stage keeps the epoch that scores best on validation data.

- **Stage A** trains the cheap path, without the gate head, using class-weighted cross-entropy and a very small spike-rate
  penalty ($10^{-4}$). The learning rate is 0.002.
- **Stage B** trains the heavy path on all training windows, at the same learning rate, with

$$
\mathcal{L}_B = \mathcal{L}_{\mathrm{CE}} + 0.1\,\mathcal{L}_{\mathrm{res}}
 + 0.1\,(\mathcal{L}_{\mathrm{norm}} + \mathcal{L}_{\mathrm{scale}}) + 0.1\,\mathcal{L}_{\omega}.
$$

- **Stage C** freezes both paths and trains only the linear gate head, at learning rate 0.005. The loss combines three
  terms: cross-entropy of the routed output, with a straight-through gradient; binary cross-entropy between the gate score
  and the trailing volatility flag $q$, with a positive-class weight of 15; and a penalty on the mean gate rate that
  becomes steep above 10%. The first two are weighted by learned uncertainties (Kendall et al., 2018).

The trained gate is thus asked, in part, to detect recent volatility. It is never told directly where the heavy path
helps. This matters for reading its result in Section 5.2.

---

## 4. Experimental protocol

**Data.** FI-2010 (Ntakaris et al., 2018) covers five Finnish stocks over ten trading days in 2010. We use the version
without auction periods, z-score normalised by the dataset authors. Each record summarises ten order-book events and has 144
features: prices and volumes at ten levels on both sides, plus features derived from them. Labels give the direction of the
mean future mid-price relative to the current one, with a fixed threshold. The horizons k = 10, 20 and 50 are counted in
raw events, which corresponds to the next one, two and five records.

**Split.** We follow Setup 2 of Zhang et al. (2019), with test days 8–10. For all five stocks, days 1–6 are used for
training and day 7 for validation `[PENDING: corrected-split rerun]`. The seven-day training file is ordered by stock
and then by day, and does not mark where one segment ends and the next begins. We recover the boundaries by matching the
file against the dataset's one-day files. Windows do not cross a boundary, and the last k records of each segment are
dropped so that no label looks past its end. Window counts: `[PENDING: corrected-split rerun]`; the test set has 139,152 windows at k = 10.

> **Note on the current numbers (remove after the rerun).** The existing runs assumed that the training file was ordered by
> day. They validated on its last 46,565 rows, which all belong to stock 5 (part of day 4, then days 5–7), and trained on
> the rest, including day 7 of stocks 1–4. Early stopping and all routing thresholds therefore came from one stock. The
> two router halves were cut by file position, not within each stock; this rule was changed before any new result was seen. The test
> boundaries were correct, and no test day was used for training.

**Metrics.** The "no change" class holds 70.7% of test windows at k = 10, so accuracy alone is misleading. Our main metric
is macro-F1, the unweighted mean of the three class F1 scores. We also report accuracy.

**Baselines.** We reimplemented an LSTM with 64 units and DeepLOB (Zhang et al., 2019). Both use the same split and
20-record windows. Their budget is up to 300 epochs, equal to our three stages combined, with early stopping on validation
macro-F1. We also trained DeepLOB with 100-record windows and the recipe in the authors' TensorFlow notebook, with three
seeds per horizon. The LSTM and both our paths receive all 144 features. DeepLOB receives the 40 raw price and volume
features it was designed for. To separate the effect of the inputs from that of the models, we also train our models and the LSTM on those 40
features, at all three horizons with five seeds each `[PENDING: 40-feature test]`. No model, ours or a baseline, received a systematic
hyper-parameter search.

**Routing thresholds.** Each stock's validation day is split in time. The earlier halves together fit the benefit head. The
later halves set the threshold that routes a target share of windows `[PENDING: corrected-split rerun]`, and this threshold is applied unchanged to the test
days. The realised share on test therefore differs from the target, and we report both.

**Statistics.** Our models, the LSTM and the 20-record DeepLOB are trained with five seeds. We report means with 95%
Student-t intervals across seeds. Within a seed, two predictors are compared on the same test windows by a paired
moving-block bootstrap (Künsch, 1989) with blocks of 200 records inside segments and 1,000 resamples. "Significant" means
that the 95% bootstrap interval excludes zero. We do not correct for multiple comparisons, and instead report how many
seeds agree.

---

## 5. Results

**All model numbers, tables and figures in this section are provisional** `[PENDING: corrected-split rerun]`. They come from the
earlier split described in the note in Section 4.

### 5.1 Predictive performance

**Table 1.** `[PENDING: corrected-split rerun]` Test macro-F1 on FI-2010. Means with 95% intervals across five seeds (three seeds for the second DeepLOB row).

| | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| LSTM | 0.730 [0.725, 0.735] | 0.678 [0.670, 0.686] | 0.709 [0.699, 0.720] |
| DeepLOB, 20-record windows | 0.713 [0.708, 0.719] | 0.637 [0.629, 0.645] | 0.762 [0.756, 0.768] |
| DeepLOB, 100-record windows, authors' recipe | 0.722 [0.712, 0.732] | 0.645 [0.642, 0.648] | 0.757 [0.751, 0.764] |
| Cheap path (spiking network) | 0.787 [0.784, 0.790] | 0.714 [0.711, 0.717] | 0.833 [0.831, 0.834] |
| Heavy path, always on | 0.802 [0.800, 0.803] | **0.804** [0.795, 0.814] | 0.823 [0.820, 0.826] |
| Confidence hybrid, 20% target | **0.806** [0.805, 0.807] | 0.765 [0.760, 0.770] | **0.842** [0.841, 0.844] |
| Realised routed share | 18.1% | 19.7% | 18.0% |

Both paths beat both baselines at every horizon `[PENDING: 40-feature test]`. The better of our two paths leads the 100-record
DeepLOB by 0.080, 0.159 and 0.076. The spiking network alone leads it by 0.065, 0.069 and 0.076
`[PENDING: 40-feature test]`.

**Table 1b.** `[PENDING: 40-feature test]` Test macro-F1 when every model receives the same 40 raw order-book features. Means
with 95% intervals across five seeds.

| 40 raw features | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| LSTM | [PENDING] | [PENDING] | [PENDING] |
| DeepLOB, 20-record windows | [PENDING] | [PENDING] | [PENDING] |
| Cheap path | [PENDING] | [PENDING] | [PENDING] |
| Heavy path, always on | [PENDING] | [PENDING] | [PENDING] |
| Confidence hybrid, 20% target | [PENDING] | [PENDING] | [PENDING] |

The relation between our two paths changes with the horizon. The heavy path leads by 0.015 [0.012, 0.018] at k = 10 and by
0.091 [0.082, 0.100] at k = 20. At k = 50 the order reverses, and the cheap path leads by 0.010 [0.007, 0.013].

**Table 2.** `[PENDING: corrected-split rerun]` Test accuracy for the same predictors.

| | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| DeepLOB, 100-record windows, authors' recipe | 0.833 [0.826, 0.840] | 0.745 [0.736, 0.754] | 0.777 [0.768, 0.786] |
| Cheap path | 0.857 [0.854, 0.861] | 0.778 [0.776, 0.781] | 0.846 [0.844, 0.848] |
| Heavy path, always on | 0.866 [0.864, 0.868] | **0.847** [0.840, 0.855] | 0.841 [0.838, 0.843] |
| Confidence hybrid, 20% target | **0.870** [0.868, 0.871] | 0.818 [0.814, 0.823] | **0.856** [0.854, 0.858] |

**Is the DeepLOB baseline sound?** Our DeepLOB macro-F1 at k = 10 is well below the F1 of 83.40% reported by Zhang et al.
(2019). Most of the gap is the metric. Their recall equals their accuracy in every row, which holds only for
support-weighted averages, so their F1 is weighted. With the authors' notebook recipe, our weighted F1 is 0.823 against
their 0.834, and our accuracy is 0.833 against 0.845. Lengthening the window from 20 to 100 records changed macro-F1 by only
0.002. As a check of the implementation, a port of the authors' full notebook protocol reached accuracy 0.753 on one seed,
against 0.736 in the notebook's saved output; that run uses the 100-event horizon, which we do not report elsewhere. The
learning rate stated in the original paper, applied to the architecture as its text describes it, did not train in either
of our two attempts. The full audit is in `results_fi2010_draft.md`, Section 5.2.

### 5.2 Which signal should route?

**There is something to route for.** At k = 10, only the heavy path is correct on 5.4% of test windows, and only the cheap
path on 4.6%. An oracle that routes 15% of windows would reach a macro-F1 of 0.868, 0.868 and 0.897 at k = 10, 20 and 50.
That is well above either path alone.

**The trained gate does not find these windows.** At its own operating point it routes 2.7%, 4.4% and 2.7% of windows. Its
difference from random routing at the same rate is +0.000, +0.000 and −0.001. With its threshold set for a 20% target, it
matches random routing at k = 10, is slightly better at k = 20 (+0.003 [+0.002, +0.004]) and is significantly *worse* at
k = 50 in all five seeds (−0.004 [−0.004, −0.003]). We conclude that the gate, as trained here, does not learn to route.
Rolling volatility also matches random routing at k = 10 and falls below it at k = 50.

**The spiking network's confidence does.** It beats random routing at every horizon, for every target fraction (5, 10 and
20%) and in every seed: 45 of 45 comparisons are significant. The benefit head also beats random routing (in every seed,
except 4 of 5 at k = 50 with a 5% target). It is less stable across seeds at k = 10, though, and routes many more windows
than intended. At equal realised share, confidence is better at every share for k = 10 and k = 20, and up to about 35% routed
for k = 50 (Figure 1). The simplest signal is the best one we tested.

**Table 3.** `[PENDING: corrected-split rerun]` Differences in test macro-F1 at a 20% target. "Seeds" counts the seeds with a significant difference, and its
sign.

| | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| Confidence − random | +0.016 [+0.015, +0.018] | +0.033 [+0.031, +0.035] | +0.012 [+0.010, +0.013] |
| Seeds | +5/5 | +5/5 | +5/5 |
| Trained gate − random | +0.000 | +0.003 [+0.002, +0.004] | −0.004 [−0.004, −0.003] |
| Seeds | 0/5 | +5/5 | −5/5 |
| Confidence − always-on heavy | +0.0045 [+0.0040, +0.0051] | −0.040 [−0.045, −0.035] | +0.020 [+0.017, +0.022] |
| Seeds | +5/5 | −5/5 | +5/5 |

![Routing curves](figures/fig_routing_curves.png)

**Figure 1.** `[PENDING: corrected-split rerun]` Test macro-F1 against the realised share of windows routed to the heavy path, mean over five seeds. Thresholds
are set on the second validation half (cut by file position in the current runs). The dashed line is random routing; the dash-dot line is the always-on heavy path.

### 5.3 Does the hybrid beat its own heavy path?

The answer depends on the horizon `[PENDING: corrected-split rerun]`.

- **k = 10: yes, by a small margin.** With 9.0% of windows routed the hybrid is level with the always-on heavy path (−0.0009
  [−0.0022, +0.0003]). With 18.1% routed it is ahead by 0.0045, and with 27.7% by 0.0053 [0.0048, 0.0058]. Both gains are
  significant in all five seeds.
- **k = 20: no.** The heavy path is much stronger: only it is correct on 11.9% of windows, against 5.0% for the cheap path.
  At a 20% target the hybrid recovers about half of the gap between the paths and stays 0.040 below the heavy path. At 30% it
  is still 0.025 below. At this horizon routing trades accuracy for computation.
- **k = 50: yes.** The hybrid is 0.020 above the heavy path and 0.010 above the cheap path, which is the stronger single path
  here. The gain over the heavy path is significant in all seeds at 10,
  20 and 30% targets.

![Hybrid against heavy path](figures/fig_hybrid_vs_heavy.png)

**Figure 2.** `[PENDING: corrected-split rerun]` Confidence hybrid minus the always-on heavy path at targets of 10, 20 and 30%, with 95% intervals across five
seeds.

### 5.4 Computational cost

**Table 4.** `[PENDING: corrected-split rerun]` Estimated energy per window from operation counts. Event-driven figures use each seed's measured spike rates and
realised routed share (five seeds).

| | k = 10 | k = 20 | k = 50 |
|---|---|---|---|
| Cheap path, event-driven | 41 nJ | 42 nJ | 45 nJ |
| Heavy path | 3.85 µJ | 3.85 µJ | 3.85 µJ |
| Hybrid ÷ heavy path, 10% target | 0.101 [0.096, 0.106] | 0.110 [0.108, 0.112] | 0.098 [0.094, 0.102] |
| Hybrid ÷ heavy path, 20% target | 0.192 [0.183, 0.200] | 0.208 [0.204, 0.212] | 0.192 [0.184, 0.199] |
| Hybrid ÷ heavy path, 30% target | 0.287 [0.276, 0.299] | 0.308 [0.305, 0.311] | 0.291 [0.283, 0.298] |

These are **estimates, not measurements**. They assume 45 nm energy costs (Horowitz, 2014) of 4.6 pJ per multiply-accumulate
and 0.9 pJ per accumulate, and they ignore memory traffic. They also assume that the cheap path runs on event-driven
hardware, where most computation is triggered by spikes.

That assumption drives the result. Executed densely, the heavy path needs 0.84 M multiply-accumulates and the cheap path
0.46 M, a ratio of only 1.8. Skipping the heavy path then saves little, because the cheap path still runs on every window.

**Measured latency.** We timed all models on one laptop (14 CPU threads, RTX 3060 Laptop GPU) with the k = 10 weights of one
seed (the baselines use untrained weights, which do not affect timing), in two separate runs. Times include copying the window to the device, spike encoding and the routing decision. The
hybrid's threshold was set to route 18% of the 20,000 timed windows; in the one-at-a-time test 18.7% were routed.

**Table 5.** Wall-clock time, run 1 / run 2. One at a time: mean over 2,000 windows. Batched: median over 20 repetitions of
processing 20,000 windows in batches of 1,024.

| | CPU, one at a time (ms) | CPU, batched (s) | GPU, one at a time (ms) | GPU, batched (s) |
|---|---|---|---|---|
| LSTM | 1.15 / 0.44 | 0.190 / 0.197 | 0.76 / 0.62 | 0.054 / 0.062 |
| DeepLOB, 20-record windows | 6.76 / 1.71 | 1.520 / 1.622 | 4.29 / 3.18 | 0.205 / 0.227 |
| Cheap path | 2.28 / 2.01 | 0.370 / 0.431 | 11.57 / 8.53 | 0.212 / 0.239 |
| Heavy path, always on | 4.24 / 3.57 | 0.348 / 0.451 | 15.99 / 11.13 | 0.253 / 0.311 |
| Confidence hybrid, 18% routed | 3.10 / 2.63 | 0.487 / 0.581 | 14.96 / 10.95 | 0.458 / 0.548 |

Routing reduces latency in only one of the four settings. When windows arrive one at a time on the CPU, the hybrid's mean
latency is about 1.4 times lower than the heavy path's (1.37 and 1.36 in the two runs). On the GPU the two are roughly level
(1.07 and 1.02). In batches the hybrid is *slower* than the heavy path, by about 1.5 times on the CPU and 1.8 times on the GPU
(median of the ratios within each repetition). The reason is that the spiking network is not cheap on these processors: in CPU
batches it takes about as long as the heavy path, and the hybrid always pays for it.

Tail latency does not improve either. The hybrid's 99th percentile on the CPU, one window at a time, was 13.25 ms against 14.63
ms for the heavy path in run 1, and 7.01 ms against 6.01 ms in run 2.

**The LSTM has lower mean and median times than all of our models in every setting.** Our models are more accurate than it
(Table 1), but not faster. DeepLOB is the slowest model in CPU batches and faster than our paths on the GPU. Its CPU mean in
run 1 is inflated by outliers. Absolute times vary between runs, so ratios within a run are more reliable.

---

## 6. Discussion

This section interprets the provisional results and must be rechecked after the rerun `[PENDING: corrected-split rerun]`.

**Why can a hybrid beat its better path?** The two paths make different errors. At k = 10 and k = 50, where the cheap path is confident, keeping its
answer is more often right than replacing it. Where it is unsure, the heavy path is more often right. Confidence separates
these cases well enough to gain from both. At k = 50 the heavy path is the weaker model overall, yet it still helps on the
windows where the cheap path is unsure. Deferral therefore does not need a second model that is better everywhere, only
one that is better where it is called.

**Why does it fail at k = 20?** The gap between the paths is six times larger there than at k = 10, and the heavy path is often
right even where the cheap path is confident. A small routing budget cannot recover all of these windows. The oracle shows
that enough complementary windows exist, so what is missing is a better signal. A practical rule follows: compare the two
paths on validation data first. If the expensive model wins by a wide margin, a confidence cascade reduces cost but will not
match it.

**Why does the trained gate fail?** We can describe the likely cause but have not isolated it. The gate's training target is
partly a volatility flag, and rolling volatility is itself a poor router in our tests. The only other signal about the heavy
path's value reaches the gate through a straight-through gradient. The gate also has few trainable weights, because the
spiking layers are frozen. The benefit head, which is fitted to where the heavy path helps, does better than random. This
suggests that the target matters more than the idea of training a router. The result concerns this training objective, and
is not evidence against learned routing in general. Jitkrittum et al. (2023) describe settings in which confidence falls
short and learned deferral helps.

**What do the model's components contribute?** The experiments support the two-path design and its routing. They do not show
which part of either path produces its accuracy. We ran no ablation of the consistency penalties, the complex state or the
generator's structure, and did not compare the spiking network with a non-spiking network of equal size. We therefore credit
no gain to the physics-informed or quantum-inspired parts, or to spiking as such. The same caution applies to the lead over
DeepLOB, since our paths read 144 features and DeepLOB reads 40 `[PENDING: 40-feature test]`.

**What is the practical meaning?** On event-driven hardware, under the stated cost model, the hybrid would need about a fifth
of the heavy path's energy. At two of three horizons it would also be more accurate. On
ordinary processors the case for routing rests mainly on the accuracy gain at k = 10 and k = 50. The only latency benefit we
measured is a modest one, for single windows on a CPU, and an LSTM is faster still. These are classification results. They ignore
transaction costs, latency and execution, and say nothing about profit.

---

## 7. Limitations

- **One dataset and one split.** FI-2010 covers five stocks over ten days in 2010. Prata et al. (2024) found that models tuned
  on it lose much of their performance elsewhere. We do not claim that the pattern across horizons transfers.
- **Reconstructed segment boundaries.** The public training file does not mark stocks or days. Our split relies on boundaries
  recovered by matching it to the dataset's one-day files.
- **Unequal inputs.** Our paths and the LSTM use 144 features, while DeepLOB uses 40 `[PENDING: 40-feature test]`.
- **Few baselines.** We compare against an LSTM and DeepLOB only. Newer models report higher scores on FI-2010, and we have not
  run them.
- **No component ablations.** See Section 6. A further missing comparison is an ensemble that always runs both paths and
  averages them. It would show how much of the hybrid's gain comes from routing and how much from combining two models.
- **What the intervals cover.** Intervals across seeds reflect training randomness on one fixed test period. The bootstrap
  reflects sampling noise within that period. Neither covers a change of market conditions.
- **Validation data used repeatedly.** The same validation set selects the training epoch in every stage and sets the routing
  thresholds. Realised routed shares drift from their targets (18.0–19.7% at a 20% target), so a deployed system would need
  recalibration.
- **Earlier exposure to the dataset.** Previous versions of this model were evaluated on FI-2010 under a different protocol, and
  those results were discarded. The test days were therefore not unseen during the whole development of the architecture.
- **Estimated cost.** Energy figures are operation counts under an assumed cost model. We have no measurement on neuromorphic
  hardware.
- **Narrow latency test.** Latency was measured on one laptop, with one set of weights, and other programs were active during
  part of the timing. Absolute times differed between the two runs by up to about 30% for our models, and by more for the
  baselines.
- **One gate objective.** The negative result for the trained gate covers one objective and one gate design.

---

## 8. Conclusion

We asked when an expensive order-book model should run, given a cheap spiking network that always does. On FI-2010 the best
signal we tested was the spiking network's own confidence. It beat random routing at every horizon, routing fraction and
seed. With about 18% of windows routed, the hybrid was more accurate than the heavy model alone at k = 10 and k = 50. At
k = 20, where the heavy model was much stronger, the hybrid fell short of it. A gate trained inside the architecture did not
learn to route `[PENDING: corrected-split rerun]`.

Two conclusions follow. First, a simple confidence rule should be the baseline for any learned router in this setting. Second,
the gap between the two models on validation data indicates whether a cascade can match the stronger one. Whether these
findings hold on other markets, and whether the estimated energy saving survives measurement, remain open.

---

## Data and code availability

FI-2010 is public (Ntakaris et al., 2018). Code, per-seed results and the scripts that produce the tables and figures are in
the project repository [link to be added].

## References

Each entry was looked up in December 2026. arXiv identifiers are given where that version was the one read.

- Arjovsky, M., Shah, A., & Bengio, Y. (2016). Unitary evolution recurrent neural networks. *Proceedings of the 33rd
  International Conference on Machine Learning*, PMLR 48, 1120–1128. arXiv:1511.06464.
- Bender, C. M. (2007). Making sense of non-Hermitian Hamiltonians. *Reports on Progress in Physics*, 70(6), 947–1018.
  doi:10.1088/0034-4885/70/6/R03. arXiv:hep-th/0703096.
- Berti, L., & Kasneci, G. (2025). TLOB: A novel transformer model with dual attention for price trend prediction with limit
  order book data. arXiv:2502.15757.
- Briola, A., Bartolucci, S., & Aste, T. (2025). Deep limit order book forecasting: a microstructural guide. *Quantitative
  Finance*, 25(7), 1101–1131. doi:10.1080/14697688.2025.2522911. arXiv:2403.09267.
- Chalkidis, N., & Savani, R. (2021). Trading via selective classification. arXiv:2110.14914.
- Chow, C. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory*, 16(1), 41–46.
  doi:10.1109/TIT.1970.1054406. `[CITE?]` (record confirmed; text not opened)
- Cont, R., Kukanov, A., & Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*,
  12(1), 47–88. doi:10.1093/jjfinec/nbt003. arXiv:1011.6402.
- Ezinwoke, B., & Rhodes, O. (2025). Predicting price movements in high-frequency financial data with spiking neural networks.
  arXiv:2512.05868.
- Fang, W., Yu, Z., Chen, Y., Masquelier, T., Huang, T., & Tian, Y. (2021). Incorporating learnable membrane time constant to
  enhance learning of spiking neural networks. *IEEE/CVF International Conference on Computer Vision*, 2641–2651.
  doi:10.1109/ICCV48922.2021.00266. arXiv:2007.05785.
- Gao, K., Luk, W., & Weston, S. (2021). High-frequency trading and financial time-series prediction with spiking neural
  networks. *Wilmott*, 2021(113), 18–33. doi:10.1002/wilm.10927.
- Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *Advances in Neural Information
  Processing Systems*, 30. arXiv:1705.08500.
- Greydanus, S., Dzamba, M., & Yosinski, J. (2019). Hamiltonian neural networks. *Advances in Neural Information Processing
  Systems*, 32. arXiv:1906.01563.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th
  International Conference on Machine Learning*, PMLR 70, 1321–1330. arXiv:1706.04599.
- Han, Y., Huang, G., Song, S., Yang, L., Wang, H., & Wang, Y. (2022). Dynamic neural networks: A survey. *IEEE Transactions on
  Pattern Analysis and Machine Intelligence*, 44(11), 7436–7456. doi:10.1109/TPAMI.2021.3117837. arXiv:2102.04906.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
  doi:10.1162/neco.1997.9.8.1735.
- Horowitz, M. (2014). Computing's energy problem (and what we can do about it). *IEEE International Solid-State Circuits
  Conference Digest of Technical Papers*, 10–14. doi:10.1109/ISSCC.2014.6757323.
- Huang, G., Chen, D., Li, T., Wu, F., van der Maaten, L., & Weinberger, K. Q. (2018). Multi-scale dense networks for resource
  efficient image classification. arXiv:1703.09844.
- Jitkrittum, W., Gupta, N., Menon, A. K., Narasimhan, H., Rawat, A. S., & Kumar, S. (2023). When does confidence-based cascade
  deferral suffice? *Advances in Neural Information Processing Systems*, 36, 9891–9906. arXiv:2307.02764.
- Kendall, A., Gal, Y., & Cipolla, R. (2018). Multi-task learning using uncertainty to weigh losses for scene geometry and
  semantics. *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 7482–7491. doi:10.1109/CVPR.2018.00781.
  arXiv:1705.07115.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. arXiv:1412.6980.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3),
  1217–1241. doi:10.1214/aos/1176347265.
- Li, Q., Wang, B., & Melucci, M. (2019). CNM: An interpretable complex-valued network for matching. *Proceedings of NAACL-HLT
  2019*, 4139–4148. doi:10.18653/v1/N19-1420.
- Maass, W. (1997). Networks of spiking neurons: The third generation of neural network models. *Neural Networks*, 10(9),
  1659–1671. doi:10.1016/S0893-6080(97)00011-7.
- Mozannar, H., & Sontag, D. (2020). Consistent estimators for learning to defer to an expert. *Proceedings of the 37th
  International Conference on Machine Learning*, PMLR 119, 7076–7087. arXiv:2006.01862.
- Neftci, E. O., Mostafa, H., & Zenke, F. (2019). Surrogate gradient learning in spiking neural networks. *IEEE Signal
  Processing Magazine*, 36(6), 51–63. doi:10.1109/MSP.2019.2931595. arXiv:1901.09948.
- Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M., & Iosifidis, A. (2018). Benchmark dataset for mid-price forecasting of
  limit order book data with machine learning methods. *Journal of Forecasting*, 37(8), 852–866. doi:10.1002/for.2543.
  arXiv:1705.03233.
- Prata, M., Masi, G., Berti, L., Arrigoni, V., Coletta, A., Cannistraci, I., Vyetrenko, S., Velardi, P., & Bartolini, N.
  (2024). LOB-based deep learning models for stock price trend prediction: a benchmark study. *Artificial Intelligence Review*,
  57(5). doi:10.1007/s10462-024-10715-4. arXiv:2308.01915.
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2017). Physics informed deep learning (part I): Data-driven solutions of
  nonlinear partial differential equations. arXiv:1711.10561.
- Reid, D., Hussain, A. J., & Tawfik, H. (2014). Financial time series prediction using spiking neural networks. *PLoS ONE*,
  9(8), e103656. doi:10.1371/journal.pone.0103656.
- Sirignano, J., & Cont, R. (2019). Universal features of price formation in financial markets: perspectives from deep learning.
  *Quantitative Finance*, 19(9), 1449–1459. doi:10.1080/14697688.2019.1622295. arXiv:1803.06917.
- Teerapittayanon, S., McDanel, B., & Kung, H. T. (2016). BranchyNet: Fast inference via early exiting from deep neural networks.
  *23rd International Conference on Pattern Recognition*, 2464–2469. doi:10.1109/ICPR.2016.7900006. arXiv:1709.01686.
- Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., &
  Pal, C. J. (2018). Deep complex networks. arXiv:1705.09792.
- Tran, D. T., Iosifidis, A., Kanniainen, J., & Gabbouj, M. (2019). Temporal attention-augmented bilinear network for financial
  time-series data analysis. *IEEE Transactions on Neural Networks and Learning Systems*, 30(5), 1407–1418.
  doi:10.1109/TNNLS.2018.2869225. arXiv:1712.00975.
- Tsantekidis, A., Passalis, N., Tefas, A., Kanniainen, J., Gabbouj, M., & Iosifidis, A. (2017). Forecasting stock prices from the
  limit order book using convolutional neural networks. *IEEE 19th Conference on Business Informatics*, 7–12.
  doi:10.1109/CBI.2017.23. `[CITE?]` (record confirmed; text not opened)
- Wallbridge, J. (2020). Transformers for limit order books. arXiv:2003.00130.
- Wang, X., Kondratyuk, D., Christiansen, E., Kitani, K. M., Alon, Y., & Eban, E. (2020). Wisdom of committees: An overlooked
  approach to faster and more accurate models. arXiv:2012.01988.
- Wang, X., Luo, Y., Crankshaw, D., Tumanov, A., Yu, F., & Gonzalez, J. E. (2017). IDK cascades: Fast deep learning by learning
  not to overthink. arXiv:1706.00885.
- Yan, Z., Bai, Z., Tang, K., & Wong, W.-F. (2024). Reconsidering the energy efficiency of spiking neural networks inference
  from analytical perspectives.
  arXiv:2409.08290.
- Zhang, Z., Zohren, S., & Roberts, S. (2019). DeepLOB: Deep convolutional neural networks for limit order books. *IEEE
  Transactions on Signal Processing*, 67(11), 3001–3012. doi:10.1109/TSP.2019.2907260. arXiv:1808.03668.
