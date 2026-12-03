"""
Exact-protocol DeepLOB baseline: a PyTorch port of the authors' TF notebook
(zcakhaa/DeepLOB-..., jupyter_tensorflow/run_train_tensorflow-version2.ipynb), so our DeepLOB code can be checked
against the notebook's own saved test result (k=4: acc 0.7361, macro-F1 0.7365, weighted-F1 0.7373).

Followed exactly:
  data    NoAuction DecPre files; train/val = first/last 20% of the columns of Train_Dst_..._CF_7 (time order);
          test = hstack of Test_Dst_..._CF_7, _CF_8, _CF_9; features = rows 0-39; label = row -5+k with k=4, minus 1;
          stride-1 windows of T=100 over the whole array (across stock/day boundaries, as the notebook does),
          label at the window's last row.  Expected window counts 203701 / 50851 / 139488.
  model   DeepLOB(arch="tf_nb"): 'same'-padded convs, LeakyReLU 0.01, no BatchNorm, 32/64 filters, channel dropout 0.2
          shared over time and active at inference (training=True), LSTM(64), dense softmax.
  init    Keras defaults: glorot_uniform kernels, zero biases, orthogonal LSTM recurrent kernel, forget-gate bias 1
          (unit_forget_bias); PyTorch's second LSTM bias set to 0.
  train   Keras Adam(lr=1e-4, beta 0.9/0.999, epsilon 1e-7 applied Keras-style, i.e. to sqrt(v) before bias
          correction); categorical cross-entropy with Keras' 1e-7 probability clip; batch 128, reshuffled each epoch,
          200 epochs, no early stopping; keep the weights with the lowest val loss (dropout on, as in Keras).
  test    best-val-loss weights, dropout still on; accuracy, macro and weighted F1.
Unavoidable differences: framework kernels/RNG, PyTorch 'same' padding (identical split for even kernels: 1 before,
2 after, as TF), float32 throughout.

    python experiments/exp_B_hybrid_fi2010/deeplob_exact_tf_nb.py --seed 0
Needs data/reference/fi2010/decpre/*.npy  (python scripts/extract_fi2010_decpre.py).
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from baselines import DeepLOB, count_params               # noqa: E402
from logger import ExperimentLogger                       # noqa: E402

DEC = ROOT / "data" / "reference" / "fi2010" / "decpre"
NOTEBOOK_RESULT = dict(accuracy=0.7361063317274604, macro_f1=0.7365, weighted_f1=0.7373, test_windows=139488)


def keras_init(m: DeepLOB):
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(mod.weight); nn.init.zeros_(mod.bias)
    L, H = m.lstm, m.lstm.hidden_size
    nn.init.xavier_uniform_(L.weight_ih_l0)                     # Keras kernel (in, 4H): same fans as (4H, in)
    nn.init.orthogonal_(L.weight_hh_l0.data.T)                  # Keras recurrent kernel (H, 4H), orthogonal
    nn.init.zeros_(L.bias_ih_l0); nn.init.zeros_(L.bias_hh_l0)
    with torch.no_grad():
        L.bias_ih_l0[H:2 * H] = 1.0                             # gate order i, f, g, o in both frameworks


class KerasAdam(torch.optim.Optimizer):
    """tf.keras Adam: theta -= lr*sqrt(1-b2^t)/(1-b1^t) * m / (sqrt(v) + eps)."""
    def __init__(self, params, lr=1e-4, b1=0.9, b2=0.999, eps=1e-7):
        super().__init__(params, dict(lr=lr, b1=b1, b2=b2, eps=eps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                s = self.state[p]
                if not s: s["t"] = 0; s["m"] = torch.zeros_like(p); s["v"] = torch.zeros_like(p)
                s["t"] += 1; t = s["t"]
                s["m"].mul_(g["b1"]).add_(p.grad, alpha=1 - g["b1"])
                s["v"].mul_(g["b2"]).addcmul_(p.grad, p.grad, value=1 - g["b2"])
                lr_t = g["lr"] * math.sqrt(1 - g["b2"] ** t) / (1 - g["b1"] ** t)
                p.addcdiv_(s["m"], s["v"].sqrt().add_(g["eps"]), value=-lr_t)


def keras_cce(logits, y):
    p = torch.softmax(logits, 1).clamp(1e-7, 1 - 1e-7)
    return -torch.log(p.gather(1, y[:, None])).mean()


def metrics(pred, y, n=3):
    per, sup, P = [], [], []
    for c in range(n):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum()); d = 2 * tp + fp + fn
        per.append(0.0 if d == 0 else 2 * tp / d); sup.append(int((y == c).sum())); P.append(tp / max(tp + fp, 1))
    w = np.array(sup, float) / sum(sup)
    return dict(accuracy=float((pred == y).mean()), macro_f1=float(np.mean(per)), weighted_f1=float(np.dot(per, w)),
                weighted_precision=float(np.dot(P, w)), per_class_f1=per, support=sup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = a.tag or f"s{a.seed}"
    out = HERE / f"deeplob_exact_tfnb_{tag}.json"
    log = ExperimentLogger(out.with_suffix(".log"), experiment_name=f"DeepLOB exact TF-notebook protocol {tag}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    tr_file = np.load(DEC / "Train_Dst_NoAuction_DecPre_CF_7.npy")
    cut = int(np.floor(tr_file.shape[1] * 0.8))
    parts = dict(train=tr_file[:, :cut], val=tr_file[:, cut:],
                 test=np.hstack([np.load(DEC / f"Test_Dst_NoAuction_DecPre_CF_{c}.npy") for c in (7, 8, 9)]))
    T = 100; S = {}
    for k, arr in parts.items():
        X = torch.tensor(arr[:40, :].T, dtype=torch.float32, device=dev)
        y = torch.tensor(arr[-5:, :].T[:, a.k] - 1, dtype=torch.long)[T - 1:]
        st = torch.arange(len(X) - T + 1, device=dev)
        S[k] = (X, st, y.to(dev)); log.metric(f"{k} windows", len(st))
    ar = torch.arange(T, device=dev)
    gather = lambda X, st: X[st[:, None] + ar[None]]

    model = DeepLOB(arch="tf_nb").to(dev); keras_init(model)
    log.metric("params (Keras 142435 + 256 for PyTorch's 2nd LSTM bias)", count_params(model))
    opt = KerasAdam(model.parameters())

    @torch.no_grad()
    def logits(k):
        model.eval(); X, st, _ = S[k]                           # dropout stays on (training=True in the notebook)
        return torch.cat([model(gather(X, st[i:i + 2048])) for i in range(0, len(st), 2048)])

    g = torch.Generator().manual_seed(a.seed); t0 = time.time(); best, snap, best_ep, hist = math.inf, None, 0, []
    Xtr, sttr, ytr = S["train"]
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(sttr), generator=g).to(dev); tl = 0.0
        for i in range(0, len(perm), 128):
            j = perm[i:i + 128]
            loss = keras_cce(model(gather(Xtr, sttr[j])), ytr[j])
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * len(j)
        lv = logits("val"); vl = float(keras_cce(lv, S["val"][2]))
        m = metrics(lv.argmax(1).cpu().numpy(), S["val"][2].cpu().numpy())
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(perm), val_loss=vl, val_acc=m["accuracy"],
                         val_macro_f1=m["macro_f1"], minutes=(time.time() - t0) / 60))
        if vl < best:
            best, best_ep, snap = vl, ep + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}
        log.info(f"epoch {ep + 1}: train loss {tl / len(perm):.4f} val loss {vl:.4f} acc {m['accuracy']:.4f} "
                 f"macro-F1 {m['macro_f1']:.4f}  (best epoch {best_ep}, {(time.time() - t0) / 60:.1f} min)")
    model.load_state_dict(snap)
    yt = S["test"][2].cpu().numpy()
    test = metrics(logits("test").argmax(1).cpu().numpy(), yt)
    p, model.drop_p = model.drop_p, 0.0
    test_nodrop = metrics(logits("test").argmax(1).cpu().numpy(), yt); model.drop_p = p
    torch.save(snap, HERE / f"deeplob_exact_tfnb_{tag}.pt")
    rep = dict(config=vars(a), best_epoch=best_ep, best_val_loss=best, test=test, test_dropout_off=test_nodrop,
               notebook_saved_result=NOTEBOOK_RESULT, history=hist)
    log.info(f"TEST (dropout on, as notebook) acc {test['accuracy']:.4f} macro-F1 {test['macro_f1']:.4f} "
             f"weighted-F1 {test['weighted_f1']:.4f} | notebook: 0.7361 / 0.7365 / 0.7373")
    log.info(f"TEST (dropout off) acc {test_nodrop['accuracy']:.4f} macro-F1 {test_nodrop['macro_f1']:.4f}")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
