"""Price-history decision tree on the models' own split and test windows, for published vs future-only labels.
Inputs: mid-price at rows <= t only. Also prints which row-to-row moves each label correlates with (l >= 1 is future)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "experiments"))
from fi2010_setup2 import load_setup2
from qspinn_core import window_starts
SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 20; D = R / "data/reference/fi2010"; out = {}
for tag in ("fi2010_setup2", "fi2010_setup2_future_labels"):
    for k in (10, 20, 50):
        d = load_setup2(D / f"{tag}.parquet", f"label_k{k}"); Z = {}
        for s in ("train", "test"):
            X, g = d[s]["X"], d[s]["seg"]; t = window_starts(len(X), SEQ, g, k) + SEQ - 1; mid = X[:, 50].astype(float)
            P = np.stack([mid[t - j] for j in range(min(SEQ, 12))], 1)
            F = np.c_[P[:, :1] - P[:, 1:], np.stack([P[:, :j].mean(1) - P[:, j] for j in range(1, P.shape[1])], 1)]
            Z[s] = (F, d[s]["y"][t], t, mid)
        m = DecisionTreeClassifier(max_depth=10, min_samples_leaf=100, class_weight="balanced", random_state=0).fit(*Z["train"][:2])
        F, y, t, mid = Z["test"]; p = m.predict(F)
        c = {l: round(float(np.corrcoef(1 - y, np.sign(np.round(mid[t + l] - mid[t + l - 1], 7)))[0, 1]), 3) for l in range(-4, 8) if (t + l).max() < len(mid)}
        out[f"{tag}_k{k}"] = dict(macro_f1=round(f1_score(y, p, average="macro"), 4), acc=round(accuracy_score(y, p), 4), majority_acc=round(np.bincount(y).max() / len(y), 4), n_test=len(y), label_vs_move=c)
        print(tag, k, out[f"{tag}_k{k}"], flush=True)
(R / "experiments/exp_B_hybrid_fi2010/PRICE_HISTORY_BASELINE.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
