"""
Exp B (FI-2010 Setup 2) - per-seed routing headroom study, same protocol as Exp C's routing_study.py analysis phase
(review 12: "no evidence the gate helps", "single seed"). Test labels are used only for reporting.

    python experiments/exp_B_hybrid_fi2010/seed_study.py --horizon 10 --seed 1 \
        --weights experiments/exp_B_hybrid_fi2010/qspinn_fi2010_k10_s1.pt

Writes seed_study_k{H}_s{S}.json:
  * cheap / dense-heavy test macro-F1 with segment-respecting block-bootstrap CIs, paired heavy-minus-cheap
  * complementarity of the experts and the oracle routing curve (the most any router could gain)
  * routers (learned gate, confidence cascade, rolling vol, benefit head fit on val half A, random):
    thresholds from val half B; test F1 at fixed fractions; paired difference vs random at the matched fraction
  * the learned gate at its own operating point (g > 0.5) vs random at the same rate
Aggregate seeds with experiments/exp_B_hybrid_fi2010/aggregate_seeds.py.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import importlib.util                                         # noqa: E402
if "expB_train" in sys.modules:
    T = sys.modules["expB_train"]
else:
    _spec = importlib.util.spec_from_file_location("expB_train", HERE / "train.py")
    T = importlib.util.module_from_spec(_spec); sys.modules["expB_train"] = T; _spec.loader.exec_module(T)
import routing as R                                           # noqa: E402
from stats import block_bootstrap_f1, paired_bootstrap_diff   # noqa: E402
from qspinn_core import window_starts                         # noqa: E402
from logger import ExperimentLogger                           # noqa: E402
from device import get_device                                 # noqa: E402

FRACTIONS = [float(f) for f in np.round(np.linspace(0, 1, 21), 4)]
COMPARE_AT = (0.05, 0.10, 0.20)
VS_DENSE_AT = (0.10, 0.20, 0.30)       # routed hybrid minus dense heavy (can a router beat always-on?)


@torch.no_grad()
def collect(model, X, dt, device, bs=2048):
    model.eval(); C, Hh, G, D, Fe = [], [], [], [], []; rate_sum = torch.zeros(3, dtype=torch.float64)
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device).contiguous(); db = dt[i:i + bs].to(device).contiguous()
        sp = model.encode(xb)
        cheap, g, _, gl = model.gate(sp, db)
        s1, _ = model.gate.lif1(sp, db); s2, _ = model.gate.lif2(s1, db)      # per-layer spike rates (op counts)
        rate_sum += torch.tensor([sp.float().mean().item(), s1.float().mean().item(), s2.float().mean().item()],
                                 dtype=torch.float64) * len(xb)
        heavy = model.heavy_infer(xb)
        p = torch.softmax(cheap, 1); top2 = p.topk(2, 1).values
        ent = -(p.clamp_min(1e-12).log() * p).sum(1)
        Fe.append(torch.stack([p[:, 0], p[:, 1], p[:, 2], top2[:, 0] - top2[:, 1], ent,
                               sp.float().mean((1, 2))], 1).cpu())
        C.append(cheap.cpu()); Hh.append(heavy.cpu()); G.append(gl.reshape(len(xb), -1)[:, 0].cpu())
        D.append((g.reshape(len(xb), -1)[:, 0] > 0.5).cpu())
    c, h = torch.cat(C), torch.cat(Hh)
    return dict(c=c, h=h, cp=c.argmax(1).numpy(), hp=h.argmax(1).numpy(), g=torch.cat(G).numpy(),
                gate_on=torch.cat(D).numpy(), f=torch.cat(Fe).numpy().astype(np.float64),
                rates=(rate_sum / len(X)).tolist())


def split_half(d):
    """A = first half, B = second half (in time) of EVERY stock/day segment, so both halves contain all stocks.
    (A positional split of the stock-ordered validation day would calibrate thresholds on stocks 4-5 only.)"""
    seg = np.asarray(d["seg"]); A = np.zeros(len(seg), dtype=bool)
    for s in np.unique(seg):
        i = np.flatnonzero(seg == s); A[i[: len(i) // 2]] = True
    take = lambda m: {k: v[torch.from_numpy(m)] if torch.is_tensor(v) else v[m] for k, v in d.items()}
    return take(A), take(~A)


def random_selection(n, frac, rng):
    k = int(round(frac * n)); sel = np.zeros(n, dtype=bool)
    sel[rng.choice(n, size=k, replace=False)] = True
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--block", type=int, default=200, help="bootstrap block length in event rows")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--dir", default=str(HERE), help="where the seed_study JSON is written")
    a = ap.parse_args()
    out = Path(a.dir) / f"seed_study_k{a.horizon}_s{a.seed}.json"
    log = ExperimentLogger(out.with_suffix(".log"), experiment_name="Exp B seed / routing study")
    device = get_device(verbose=True)
    d = T.load_fi2010_setup2(log, f"label_k{a.horizon}")

    model = T.QSPINN().to(device)
    model.encoder.fit(d["train"]["X"])                     # same as routing_study.py (train rows only)
    T.load_state_compat(model, torch.load(a.weights, map_location=device)); model.eval()

    data = {}
    for k in ("val", "test"):
        Xr, sg = d[k]["X"], d[k]["seg"]
        X, y, _, dt = T.make_windows_from_array(Xr, d[k]["y"], np.zeros(len(Xr), np.float32), sg, a.horizon)
        last = window_starts(len(Xr), T.SEQ_LEN, sg, a.horizon) + T.SEQ_LEN - 1
        r = collect(model, X, dt, device)
        r["y"] = y.numpy(); r["seg"] = np.asarray(sg)[last]
        r["rv"] = R.segmented_rolling_vol((Xr[:, 0] + Xr[:, 2]) / 2.0, sg)[last]
        data[k] = r; del X, dt
    va, te = data["val"], data["test"]; seg = te["seg"]
    spike_rates = dict(zip(("encoder_input", "lif1", "lif2"), te.pop("rates"))); va.pop("rates")
    B = dict(block=a.block, n_boot=a.n_boot, seed=a.seed, seg=seg)
    rep = dict(config=dict(weights=a.weights, horizon=a.horizon, seed=a.seed, block=a.block, n_boot=a.n_boot,
                           generated=time.strftime("%Y-%m-%dT%H:%M:%S")),
               n_val=int(len(va["y"])), n_test=int(len(te["y"])), test_spike_rates=spike_rates)
    for name, pred in (("cheap", te["cp"]), ("dense_heavy", te["hp"])):
        pt, lo, hi = block_bootstrap_f1(pred, te["y"], **B)
        rep[f"test_{name}_f1"] = dict(point=pt, lo=lo, hi=hi)
    rep["test_heavy_minus_cheap"] = dict(zip(("mean", "lo", "hi"), paired_bootstrap_diff(te["hp"], te["cp"], te["y"], **B)))
    rep["complementarity"] = {"val": R.complementarity(va["cp"], va["hp"], va["y"]),
                              "test": R.complementarity(te["cp"], te["hp"], te["y"])}
    rep["oracle_test_curve"] = R.f1_vs_fraction(R.oracle_scores(te["cp"], te["hp"], te["y"], a.seed),
                                                te["cp"], te["hp"], te["y"], FRACTIONS)

    vA, vB = split_half(va)
    head = R.fit_benefit_head(vA["f"], R.benefit_targets(vA["c"], vA["h"], torch.as_tensor(vA["y"])).numpy())
    rng = np.random.default_rng(a.seed)
    scores = {"learned_gate": lambda x: x["g"],
              "confidence_cascade": lambda x: R.confidence_score(x["c"]).numpy(),
              "rolling_vol": lambda x: x["rv"],
              "benefit_head_valfit": lambda x: R.apply_benefit_head(x["f"], head),
              "random": lambda x: rng.random(len(x["y"]))}
    rep["routers"] = {}
    for name, fn in scores.items():
        sB, sT = fn(vB), fn(te)
        cv = R.f1_vs_fraction(sB, vB["cp"], vB["hp"], vB["y"], FRACTIONS)
        budget = R.choose_budget(cv, 0.99); thr = R.select_threshold(sB, budget)
        pred, sel = R.routed_predictions(sT, te["cp"], te["hp"], thr)
        curve, vs, vd = [], [], []
        for f in FRACTIONS:
            p_f, s_f = R.routed_predictions(sT, te["cp"], te["hp"], R.select_threshold(sB, f))
            curve.append(dict(target_fraction=f, routed=float(s_f.mean()), macro_f1=R._macro_f1(p_f, te["y"])))
            if any(abs(f - c) < 1e-9 for c in COMPARE_AT) and name != "random":
                p_r = np.where(random_selection(len(te["y"]), float(s_f.mean()), np.random.default_rng(a.seed + 1)),
                               te["hp"], te["cp"])
                m, lo, hi = paired_bootstrap_diff(p_f, p_r, te["y"], **B)
                vs.append(dict(target_fraction=f, routed=float(s_f.mean()), diff_mean=m, lo=lo, hi=hi,
                               significant=bool(lo > 0 or hi < 0)))
            if any(abs(f - c) < 1e-9 for c in VS_DENSE_AT) and name != "random":
                m, lo, hi = paired_bootstrap_diff(p_f, te["hp"], te["y"], **B)
                vd.append(dict(target_fraction=f, routed=float(s_f.mean()), diff_mean=m, lo=lo, hi=hi,
                               significant=bool(lo > 0 or hi < 0)))
        rep["routers"][name] = dict(chosen_fraction=budget, test_routed=float(sel.mean()),
                                    test_macro_f1=R._macro_f1(pred, te["y"]), test_curve=curve,
                                    vs_random_at_matched_fraction=vs, vs_dense_heavy=vd)
        log.info(f"{name:22s} chosen={budget:.2f} test_routed={sel.mean():.3f} test_F1={R._macro_f1(pred, te['y']):.4f}")

    sel_g = te["gate_on"]; rate = float(sel_g.mean())
    p_g = np.where(sel_g, te["hp"], te["cp"])
    p_r = np.where(random_selection(len(te["y"]), rate, np.random.default_rng(a.seed + 2)), te["hp"], te["cp"])
    m, lo, hi = paired_bootstrap_diff(p_g, p_r, te["y"], **B)
    rep["learned_gate_operating_point"] = dict(rate=rate, macro_f1=R._macro_f1(p_g, te["y"]),
                                               random_same_rate_f1=R._macro_f1(p_r, te["y"]),
                                               diff_vs_random=dict(mean=m, lo=lo, hi=hi, significant=bool(lo > 0 or hi < 0)))
    log.info(f"cheap={rep['test_cheap_f1']} heavy={rep['test_dense_heavy_f1']} diff={rep['test_heavy_minus_cheap']}")
    log.info(f"complementarity={rep['complementarity']['test']} gate_op={rep['learned_gate_operating_point']}")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8"); log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
