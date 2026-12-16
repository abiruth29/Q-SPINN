"""
Accuracy (and support-weighted F1) of the cheap path, the always-on heavy path and the confidence-cascade hybrid at
the 10/20/30% targets, from the saved seed weights, with exactly the seed study's windows and thresholds
(confidence score thresholds fixed on validation half B). seed_study.py only saved macro-F1; this fills Table 5.1's
accuracy column without rewriting the seed-study files. Macro-F1 is recomputed as a check against seed_study_*.json.

    python experiments/exp_B_hybrid_fi2010/hybrid_accuracy.py --horizons 10 20 50 --seeds 0 1 2 3 4
Writes HYBRID_ACC.json (per horizon/seed, plus mean and 95% t-interval across seeds).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import seed_study as SS                                       # noqa: E402  (loads train.py as expB_train)
T, R = SS.T, SS.R
from qspinn_core import window_starts                         # noqa: E402
from logger import ExperimentLogger                           # noqa: E402
from device import get_device                                 # noqa: E402

TARGETS = (0.10, 0.20, 0.30)


def scores(pred, y, n=3):
    per, sup = [], []
    for c in range(n):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum()); d = 2 * tp + fp + fn
        per.append(0.0 if d == 0 else 2 * tp / d); sup.append(int((y == c).sum()))
    w = np.array(sup, float) / sum(sup)
    return dict(accuracy=float((pred == y).mean()), macro_f1=float(np.mean(per)), weighted_f1=float(np.dot(per, w)))


def ci(v):
    v = np.asarray(v, float); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h), values=v.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[10, 20, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--dir", default=str(HERE), help="run directory holding weights and seed_study files")
    a = ap.parse_args(); RUN = Path(a.dir)
    out = RUN / "HYBRID_ACC.json"
    log = ExperimentLogger(out.with_suffix(".log"), experiment_name="Hybrid accuracy from saved seeds")
    device = get_device(verbose=True)
    rep = json.loads(out.read_text()) if out.exists() else {}
    for h in a.horizons:
        d = T.load_fi2010_setup2(log, f"label_k{h}")
        per = {}
        for s in a.seeds:
            model = T.QSPINN().to(device); model.encoder.fit(d["train"]["X"])
            T.load_state_compat(model, torch.load(RUN / f"qspinn_fi2010_k{h}_s{s}.pt", map_location=device))
            model.eval(); data = {}
            for k in ("val", "test"):
                Xr, sg = d[k]["X"], d[k]["seg"]
                X, y, _, dt = T.make_windows_from_array(Xr, d[k]["y"], np.zeros(len(Xr), np.float32), sg, h)
                r = SS.collect(model, X, dt, device); r["y"] = y.numpy(); r.pop("rates"); r["seg"] = np.asarray(sg)[window_starts(len(Xr), T.SEQ_LEN, sg, h) + T.SEQ_LEN - 1]; data[k] = r; del X, dt
            va, te = data["val"], data["test"]; _, vB = SS.split_half(va)
            sB, sT = R.confidence_score(vB["c"]).numpy(), R.confidence_score(te["c"]).numpy()
            row = dict(cheap=scores(te["cp"], te["y"]), heavy=scores(te["hp"], te["y"]))
            for f in TARGETS:
                p, sel = R.routed_predictions(sT, te["cp"], te["hp"], R.select_threshold(sB, f))
                row[f"confidence_{int(f * 100)}pct"] = dict(routed=float(sel.mean()), **scores(p, te["y"]))
            ref = json.loads((RUN / f"seed_study_k{h}_s{s}.json").read_text())
            ref20 = [c for c in ref["routers"]["confidence_cascade"]["test_curve"] if abs(c["target_fraction"] - 0.2) < 1e-9][0]
            row["check"] = dict(cheap_macro_f1_seed_study=ref["test_cheap_f1"]["point"],
                                confidence_20pct_macro_f1_seed_study=ref20["macro_f1"])
            log.info(f"k={h} s={s}: cheap acc {row['cheap']['accuracy']:.4f} heavy acc {row['heavy']['accuracy']:.4f} "
                     f"conf20 acc {row['confidence_20pct']['accuracy']:.4f} macro {row['confidence_20pct']['macro_f1']:.4f} "
                     f"(seed study {ref20['macro_f1']:.4f})")
            per[str(s)] = row; del model; torch.cuda.empty_cache()
        keys = [k for k in per[str(a.seeds[0])] if k != "check"]
        summ = {k: {m: ci([per[str(s)][k][m] for s in a.seeds])
                    for m in per[str(a.seeds[0])][k]} for k in keys}
        rep[f"k{h}"] = dict(seeds=a.seeds, per_seed=per, summary=summ)
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        for k in keys:
            log.info(f"k={h} {k:18s} acc {summ[k]['accuracy']['mean']:.4f} [{summ[k]['accuracy']['lo']:.4f}, "
                     f"{summ[k]['accuracy']['hi']:.4f}]  macro {summ[k]['macro_f1']['mean']:.4f}")
        del d


if __name__ == "__main__":
    main()
