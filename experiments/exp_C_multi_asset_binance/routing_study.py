"""
Exp C — routing headroom, router comparison and latency study (review 12: "no evidence the gate helps",
"no latency measurement").  Run AFTER training, on the same data/price mode the weights were trained with:

    python experiments/exp_C_multi_asset_binance/routing_study.py --weights experiments/exp_C_multi_asset_binance/qspinn_binance_multi_asset.pt --phase analysis
    python experiments/exp_C_multi_asset_binance/routing_study.py --weights ... --phase latency      # on an otherwise idle machine

analysis phase (test labels are used ONLY for reporting, never to choose anything):
  * complementarity of the two experts and the ORACLE routing curve = the most any router could gain
  * routers: learned gate, confidence cascade, BTC rolling-vol, benefit head (ridge, fit on validation half A), random
    - every threshold is chosen on validation half B; budget rule = smallest fraction within 99% of dense val F1
    - test F1 at fixed routed fractions, and a paired block-bootstrap difference vs RANDOM routing at the same
      realised fraction (the direct test of "does the gate pick useful windows?")
  * the learned gate at its own operating point (g > 0.5) vs random at the same rate
latency phase:
  * batched throughput (median + IQR over reps) and streaming one-window-at-a-time latency (median/p90/p99),
    on CPU and (if present) CUDA, for cheap-only, dense heavy, learned hybrid and forced routing fractions.
    All pipelines start from the same raw CPU windows (host->device copy, spike encoding and gate included).
"""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import importlib.util                               # noqa: E402
# Load Exp C's train.py by PATH: a bare `import train` can silently resolve to Exp B's module when both are on sys.path.
if "expC_train" in sys.modules:
    T = sys.modules["expC_train"]
else:
    _spec = importlib.util.spec_from_file_location("expC_train", HERE / "train.py")
    T = importlib.util.module_from_spec(_spec); sys.modules["expC_train"] = T; _spec.loader.exec_module(T)
import routing as R                                # noqa: E402
from stats import block_bootstrap_f1, paired_bootstrap_diff   # noqa: E402
from qspinn_core import load_state_compat           # noqa: E402
from logger import ExperimentLogger                 # noqa: E402
from device import get_device                       # noqa: E402

FRACTIONS = [float(f) for f in np.round(np.linspace(0, 1, 21), 4)]
COMPARE_AT = (0.05, 0.10, 0.20)


@torch.no_grad()
def collect(model, X, dt, device, bs=4096):
    """Cheap logits, dense heavy logits, raw gate logit, binary gate decision, cheap-side router features."""
    model.eval(); C, Hh, G, D, Fe = [], [], [], [], []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device).contiguous(); db = dt[i:i + bs].to(device).contiguous()
        sp = model.encode(xb)
        cheap, g, _, gl = model.gate(sp, db)
        heavy = model.heavy_infer(xb)
        p = torch.softmax(cheap, 1); top2 = p.topk(2, 1).values
        ent = -(p.clamp_min(1e-12).log() * p).sum(1)
        feats = torch.stack([p[:, 0], p[:, 1], p[:, 2], top2[:, 0] - top2[:, 1], ent,
                             sp.float().mean((1, 2)), xb[:, -1, 2], xb[:, -1, 0].abs()], 1)   # BTC vol, |BTC return|
        C.append(cheap.cpu()); Hh.append(heavy.cpu()); G.append(gl.reshape(len(xb), -1)[:, 0].cpu())
        D.append((g.reshape(len(xb), -1)[:, 0] > 0.5).cpu()); Fe.append(feats.cpu())
    cat = lambda L: torch.cat(L)
    return dict(c=cat(C), h=cat(Hh), g=cat(G).numpy(), gate_on=cat(D).numpy(), f=cat(Fe).numpy().astype(np.float64))


def finish(d, y):
    d["y"] = y.numpy(); d["cp"] = d["c"].argmax(1).numpy(); d["hp"] = d["h"].argmax(1).numpy()
    return d


def split_half(d):
    n = len(d["y"]); m = n // 2
    cut = lambda a, s: a[s] if not torch.is_tensor(a) else a[s]
    return ({k: cut(v, slice(0, m)) for k, v in d.items()}, {k: cut(v, slice(m, n)) for k, v in d.items()})


def random_selection(n, frac, rng):
    k = int(round(frac * n)); sel = np.zeros(n, dtype=bool)
    sel[rng.choice(n, size=k, replace=False)] = True
    return sel


def analysis(a, log, device, W):
    model = load_model(a.weights, device)
    va = finish(collect(model, W["Xva"], W["dt_va"], device), W["yva"])
    te = finish(collect(model, W["Xte"], W["dt_te"], device), W["yte"])
    vA, vB = split_half(va)
    rep = {"n_val": int(len(va["y"])), "n_test": int(len(te["y"]))}

    # 1) expert quality with within-run block-bootstrap intervals (block = a.block windows = seconds)
    for name, pred in (("cheap", te["cp"]), ("dense_heavy", te["hp"])):
        pt, lo, hi = block_bootstrap_f1(pred, te["y"], block=a.block, n_boot=a.n_boot, seed=a.seed)
        rep[f"test_{name}_f1"] = dict(point=pt, lo=lo, hi=hi)
    rep["test_heavy_minus_cheap"] = dict(zip(("mean", "lo", "hi"),
                                             paired_bootstrap_diff(te["hp"], te["cp"], te["y"], a.block, a.n_boot, a.seed)))

    # 2) headroom: how complementary are the experts, and what would a perfect router achieve?
    rep["complementarity"] = {"val": R.complementarity(va["cp"], va["hp"], va["y"]),
                              "test": R.complementarity(te["cp"], te["hp"], te["y"])}
    rep["oracle_test_curve"] = R.f1_vs_fraction(R.oracle_scores(te["cp"], te["hp"], te["y"], a.seed),
                                                te["cp"], te["hp"], te["y"], FRACTIONS)
    log.info(f"Complementarity (test): {rep['complementarity']['test']}")

    # 3) routers. Scores: higher => route to heavy. Benefit head fit on val half A; ALL thresholds from val half B.
    head = R.fit_benefit_head(vA["f"], R.benefit_targets(vA["c"], vA["h"], torch.as_tensor(vA["y"])).numpy())
    rng = np.random.default_rng(a.seed)
    scores = {
        "learned_gate":       lambda d: d["g"],
        "confidence_cascade": lambda d: R.confidence_score(d["c"]).numpy(),
        "btc_rolling_vol":    lambda d: d["f"][:, 6],
        "benefit_head_valfit": lambda d: R.apply_benefit_head(d["f"], head),
        "random":             lambda d: rng.random(len(d["y"])),
    }
    rep["routers"] = {}
    for name, fn in scores.items():
        sB, sT = fn(vB), fn(te)
        cv = R.f1_vs_fraction(sB, vB["cp"], vB["hp"], vB["y"], FRACTIONS)
        budget = R.choose_budget(cv, 0.99)
        thr = R.select_threshold(sB, budget)
        pred, sel = R.routed_predictions(sT, te["cp"], te["hp"], thr)
        test_curve, vs_random = [], []
        for f in FRACTIONS:
            p_f, s_f = R.routed_predictions(sT, te["cp"], te["hp"], R.select_threshold(sB, f))
            test_curve.append(dict(target_fraction=f, routed=float(s_f.mean()), macro_f1=R._macro_f1(p_f, te["y"])))
            if any(abs(f - c) < 1e-9 for c in COMPARE_AT) and name != "random":
                rs = random_selection(len(te["y"]), float(s_f.mean()), np.random.default_rng(a.seed + 1))
                p_r = np.where(rs, te["hp"], te["cp"])
                m, lo, hi = paired_bootstrap_diff(p_f, p_r, te["y"], a.block, a.n_boot, a.seed)
                vs_random.append(dict(target_fraction=f, routed=float(s_f.mean()), diff_mean=m, lo=lo, hi=hi,
                                      significant=bool(lo > 0 or hi < 0)))
        rep["routers"][name] = dict(val_curve=cv, chosen_fraction=budget, val_threshold=thr,
                                    test_routed=float(sel.mean()), test_macro_f1=R._macro_f1(pred, te["y"]),
                                    test_curve=test_curve, vs_random_at_matched_fraction=vs_random)
        log.info(f"{name:22s} chosen={budget:.2f} test_routed={sel.mean():.3f} test_F1={R._macro_f1(pred, te['y']):.4f}")

    # 4) the trained gate at its own operating point (g > 0.5) vs random routing at the same realised rate
    sel_g = te["gate_on"]; rate = float(sel_g.mean())
    p_g = np.where(sel_g, te["hp"], te["cp"])
    p_r = np.where(random_selection(len(te["y"]), rate, np.random.default_rng(a.seed + 2)), te["hp"], te["cp"])
    m, lo, hi = paired_bootstrap_diff(p_g, p_r, te["y"], a.block, a.n_boot, a.seed)
    rep["learned_gate_operating_point"] = dict(
        rate=rate, macro_f1=R._macro_f1(p_g, te["y"]), random_same_rate_f1=R._macro_f1(p_r, te["y"]),
        expected_random_f1_linear=float(R._macro_f1(te["cp"], te["y"]) + rate *
                                        (R._macro_f1(te["hp"], te["y"]) - R._macro_f1(te["cp"], te["y"]))),
        diff_vs_random=dict(mean=m, lo=lo, hi=hi, significant=bool(lo > 0 or hi < 0)),
        share_of_routed_rows_where_only_heavy_right=float(np.mean((te["hp"][sel_g] == te["y"][sel_g]) &
                                                                  (te["cp"][sel_g] != te["y"][sel_g]))) if sel_g.any() else None,
        share_of_all_rows_where_only_heavy_right=rep["complementarity"]["test"]["only_heavy"])
    log.info(f"Learned gate operating point: {rep['learned_gate_operating_point']}")
    return rep


def load_model(weights, device):
    model = T.MultiAssetQSPINN(n_in=T.N_FEATURES, d=T.PSI_DIM, n_assets=T.N_ASSETS).to(device)
    load_state_compat(model, torch.load(weights, map_location=device))
    if not bool(model.encoder.fitted):
        raise RuntimeError("weights carry no fitted SpikeEncoder thresholds; refusing to refit silently")
    return model.eval()


def latency(a, log, W):
    devs = [torch.device("cpu")] + ([torch.device("cuda:0")] if torch.cuda.is_available() and not a.cpu_only else [])
    Xte, dte = W["Xte"], W["dt_te"]
    N = min(a.lat_windows, len(Xte)); Xraw = Xte[:N].contiguous(); DT = dte[:N].contiguous()
    out = {"env": dict(torch=torch.__version__, python=platform.python_version(), platform=platform.platform(),
                       cpu=platform.processor(), cpu_threads=torch.get_num_threads(),
                       cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       snn_path="original per-step loop" if a.slow_snn else "fast inference path (batched projection, scripted LIF, closed-form readout)",
                       note="eval + no_grad; every pipeline starts from raw CPU windows (copy, encode, gate included)")}
    for dev in devs:
        model = load_model(a.weights, dev); BS = a.batch
        for m in model.modules():                 # --slow_snn: original per-step SNN loop, for A/B timing
            if hasattr(m, "fast_infer"):
                m.fast_infer = not a.slow_snn
        def run(kind, frac=None):
            with torch.no_grad():
                for i in range(0, N, BS):
                    xb = Xraw[i:i + BS].to(dev); db = DT[i:i + BS].to(dev)
                    if kind == "dense_heavy":
                        model.heavy_infer(xb); continue
                    sp = model.encode(xb)
                    if kind == "cheap_only":
                        model.gate(sp, db)
                    else:
                        force = None if frac is None else (torch.arange(len(xb), device=dev) < int(round(frac * len(xb))))
                        model.infer(sp, xb, db, chunk=BS, sel=force)
        res = {"batched": {"n_windows": N, "batch": BS}}
        res["batched"]["cheap_only"] = R.timed_reps(lambda: run("cheap_only"), dev, reps=a.reps)
        res["batched"]["dense_heavy"] = R.timed_reps(lambda: run("dense_heavy"), dev, reps=a.reps)
        res["batched"]["hybrid_learned_gate"] = R.timed_reps(lambda: run("hybrid"), dev, reps=a.reps)
        res["batched"]["hybrid_forced"] = {str(f): R.timed_reps(lambda f=f: run("hybrid", f), dev, reps=a.reps)
                                           for f in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)}

        # streaming: one window per call, as a live system would see it
        M = min(a.stream_windows, N)
        def one(kind):
            def f(i):
                with torch.no_grad():
                    xb = Xraw[i:i + 1].to(dev); db = DT[i:i + 1].to(dev)
                    if kind == "dense_heavy":
                        model.heavy_infer(xb); return
                    sp = model.encode(xb)
                    if kind == "cheap_only":
                        model.gate(sp, db)
                    elif kind == "hybrid_learned_gate":
                        model.infer(sp, xb, db, chunk=1)
                    else:
                        model.infer(sp, xb, db, chunk=1, sel=torch.full((1,), kind == "hybrid_always_route",
                                                                        dtype=torch.bool, device=dev))
            return f
        res["streaming"] = {k: R.latency_samples(one(k), M, dev)
                            for k in ("cheap_only", "dense_heavy", "hybrid_learned_gate",
                                      "hybrid_never_route", "hybrid_always_route")}
        out[str(dev)] = res
        log.info(f"[{dev}] batched medians (s): cheap={res['batched']['cheap_only']['median_s']:.3f} "
                 f"dense={res['batched']['dense_heavy']['median_s']:.3f} "
                 f"hybrid={res['batched']['hybrid_learned_gate']['median_s']:.3f}; streaming medians (ms): "
                 + ", ".join(f"{k}={v['median_ms']:.2f}" for k, v in res["streaming"].items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--phase", choices=["analysis", "latency", "all"], default="all")
    ap.add_argument("--price_mode", choices=["mean", "last"], default="mean", help="MUST match the training run")
    ap.add_argument("--max_ticks", type=int, default=T.SAMPLE_TICKS, help="MUST match the training run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=300, help="bootstrap block length in windows (1 window = 1 s)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--lat_windows", type=int, default=20000)
    ap.add_argument("--stream_windows", type=int, default=1000)
    ap.add_argument("--cpu_only", action="store_true")
    ap.add_argument("--slow_snn", action="store_true", help="latency with the original per-step SNN loop (A/B)")
    ap.add_argument("--ab", action="store_true",
                    help="latency A/B in one process (one data build): original SNN loop, then fast path")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else HERE / f"routing_study_s{a.seed}_{a.price_mode}.json"
    log = ExperimentLogger(out.with_suffix(".log"), experiment_name="Exp C routing / latency study")
    device = get_device(verbose=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    feats, labels, regime = T.build_binance_multi_asset_data(log, max_ticks=a.max_ticks, price_mode=a.price_mode)
    (Xtr, ytr, _, dt_tr, Xva, yva, _, dt_va, Xte, yte, _, dt_te) = T.make_windows_binance(feats, labels, regime)
    W = dict(Xva=Xva, yva=yva, dt_va=dt_va, Xte=Xte, yte=yte, dt_te=dt_te)
    n_rows = int(len(feats))
    del feats, labels, regime, Xtr, ytr, dt_tr; import gc; gc.collect()   # train split not needed: lower peak RAM

    report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    report["config"] = dict(weights=str(a.weights), price_mode=a.price_mode, max_ticks=a.max_ticks, seed=a.seed,
                            block=a.block, n_boot=a.n_boot, n_rows=n_rows,
                            generated=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if a.phase in ("analysis", "all"):
        report["analysis"] = analysis(a, log, device, W)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if a.phase in ("latency", "all") and a.ab:
        for slow, key in ((True, "latency_snn_loop"), (False, "latency_snn_fast")):
            a.slow_snn = slow
            report[key] = latency(a, log, W)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    elif a.phase in ("latency", "all"):
        report["latency"] = latency(a, log, W)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
