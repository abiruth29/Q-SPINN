"""
DeepLOB baseline audit (review 12, "untuned baselines").  Our DeepLOB scores ~0.71 macro-F1 on FI-2010 k=10 while
Zhang et al. (2019) report ~0.83 F1.  Suspected cause: with SEQ_LEN = 20 the six unpadded (4,1) time convolutions
leave only 20 - 6*3 = 2 time steps for the LSTM; the paper uses 100-event windows.

    python experiments/exp_B_hybrid_fi2010/deeplob_check.py --seq 100 --lr 1e-3 --bs 256 --minutes 12

Windows are gathered lazily per batch from the row array (a materialised T=100 window tensor would not fit in RAM).
Same Setup 2 split, segment-respecting windows and horizon purge as train.py. Reports test accuracy, macro-F1 and
support-weighted F1 (the paper's F1 is closer to the weighted form), with the best-validation-macro-F1 snapshot.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import importlib.util                                     # noqa: E402
_spec = importlib.util.spec_from_file_location("expB_train", HERE / "train.py")
T = importlib.util.module_from_spec(_spec); sys.modules["expB_train"] = T; _spec.loader.exec_module(T)
from baselines import DeepLOB, count_params               # noqa: E402
from qspinn_core import window_starts                     # noqa: E402
from logger import ExperimentLogger                       # noqa: E402


def f1s(pred, y, n=3):
    per, sup = [], []
    for c in range(n):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum()); d = 2 * tp + fp + fn
        per.append(0.0 if d == 0 else 2 * tp / d); sup.append(int((y == c).sum()))
    sup = np.array(sup, float)
    return float(np.mean(per)), float(np.dot(per, sup / sup.sum()))


def weighted_pr(pred, y, n=3):
    """Support-weighted precision and recall (weighted recall equals accuracy)."""
    sup = np.array([(y == c).sum() for c in range(n)], float); P, R = [], []
    for c in range(n):
        tp = ((pred == c) & (y == c)).sum(); P.append(tp / max((pred == c).sum(), 1)); R.append(tp / max(sup[c], 1))
    w = sup / sup.sum()
    return float(np.dot(P, w)), float(np.dot(R, w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10); ap.add_argument("--seq", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--max_epochs", type=int, default=100); ap.add_argument("--class_weight", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    # paper-replication options (defaults keep the original audit behaviour)
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without val improvement (0 = off)")
    ap.add_argument("--select", default="macro_f1", choices=["macro_f1", "acc", "loss"],
                    help="validation metric for snapshot/early stopping (paper: val accuracy; TF notebook: val loss)")
    ap.add_argument("--clip", type=float, default=1.0, help="grad-norm clip (0 = off; the paper's Keras setup has none)")
    ap.add_argument("--arch", default="pytorch_nb", choices=["pytorch_nb", "paper", "tf_nb"],
                    help="pytorch_nb: authors' PyTorch notebook (82 LSTM steps, BatchNorm); paper: zero-padded, no BN; "
                         "tf_nb: authors' TF version2 notebook (paper + always-on channel dropout 0.2)")
    a = ap.parse_args()
    tag = a.tag or f"seq{a.seq}_lr{a.lr:g}_bs{a.bs}_cw{a.class_weight}"
    out = HERE / f"deeplob_check_{tag}.json"
    log = ExperimentLogger(out.with_suffix(".log"), experiment_name=f"DeepLOB audit {tag}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(a.seed)
    d = T.load_fi2010_setup2(log, f"label_k{a.horizon}")
    S = {}
    for k in ("train", "val", "test"):
        X = torch.from_numpy(np.ascontiguousarray(d[k]["X"][:, :40], dtype=np.float32))
        st = torch.from_numpy(window_starts(len(X), a.seq, d[k]["seg"], a.horizon))
        y = torch.from_numpy(np.asarray(d[k]["y"]))[st + a.seq - 1].long()
        S[k] = (X.to(dev), st.to(dev), y)
        log.metric(f"{k} windows (T={a.seq})", len(st))
    ar = torch.arange(a.seq, device=dev)
    gather = lambda X, st: X[st[:, None] + ar[None]]           # [B, T, 40]

    model = DeepLOB(arch=a.arch).to(dev)
    log.metric("params", count_params(model))
    with torch.no_grad():
        tsteps = model.conv3(model.conv2(model.conv1(torch.zeros(1, 1, a.seq, 40, device=dev)))).shape[2]
    log.metric("time steps reaching the LSTM", int(tsteps))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=a.eps)
    ytr = S["train"][2]
    if a.class_weight:
        cw = 1.0 / torch.bincount(ytr, minlength=3).float().clamp(min=1); w = (cw / cw.sum() * 3).to(dev)
    else:
        w = None
    ce = nn.CrossEntropyLoss(weight=w)

    @torch.no_grad()
    def logits(k):
        model.eval(); X, st, _ = S[k]
        return torch.cat([model(gather(X, st[i:i + 2048])).cpu() for i in range(0, len(st), 2048)])

    def predict(k):
        return logits(k).argmax(1)

    g = torch.Generator().manual_seed(a.seed); t0 = time.time(); best, snap, hist, best_ep = -float("inf"), None, [], 0   # -1 never beat -val_loss once val loss > 1
    Xtr, sttr, _ = S["train"]; ytr_d = ytr.to(dev)
    for ep in range(a.max_epochs):
        model.train(); perm = torch.randperm(len(sttr), generator=g).to(dev)
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]
            loss = ce(model(gather(Xtr, sttr[j])), ytr_d[j])
            opt.zero_grad(); loss.backward()
            if a.clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
        lv = logits("val"); vl = float(nn.functional.cross_entropy(lv, S["val"][2]))
        pv = lv.argmax(1).numpy(); yv = S["val"][2].numpy(); mf, wf = f1s(pv, yv); va = float((pv == yv).mean())
        hist.append(dict(epoch=ep + 1, val_macro_f1=mf, val_weighted_f1=wf, val_acc=va, val_loss=vl,
                         minutes=(time.time() - t0) / 60))
        log.info(f"epoch {ep + 1}: val loss {vl:.4f} macro-F1 {mf:.4f} weighted {wf:.4f} acc {va:.4f} "
                 f"({(time.time() - t0) / 60:.1f} min)")
        score = {"acc": va, "macro_f1": mf, "loss": -vl}[a.select]
        if score > best:
            best, snap, best_ep = score, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1
        if a.patience and ep + 1 - best_ep >= a.patience:
            log.info(f"early stop: no val {a.select} gain for {a.patience} epochs (best epoch {best_ep})")
            break
        if (time.time() - t0) / 60 > a.minutes:
            break
    model.load_state_dict(snap)
    pt = predict("test").numpy(); yt = S["test"][2].numpy()
    mf, wf = f1s(pt, yt); wp, wr = weighted_pr(pt, yt)
    rep = dict(config=vars(a), lstm_time_steps=int(tsteps), epochs_run=len(hist), best_epoch=best_ep,
               best_val_macro_f1=best if a.select == "macro_f1" else None, best_val_score=best,
               test_weighted_precision=wp, test_weighted_recall=wr,
               test_accuracy=float((pt == yt).mean()), test_macro_f1=mf, test_weighted_f1=wf,
               test_majority_share=float(np.bincount(yt, minlength=3).max() / len(yt)), history=hist)
    log.info(f"TEST acc {rep['test_accuracy']:.4f} macro-F1 {mf:.4f} weighted-F1 {wf:.4f} "
             f"weighted P/R {wp:.4f}/{wr:.4f}")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
