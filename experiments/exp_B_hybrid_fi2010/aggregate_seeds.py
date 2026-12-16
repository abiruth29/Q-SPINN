"""
Aggregate FI-2010 k=H seeds (review 12: "single seed; a 0.004 gap needs multi-seed intervals").

    python experiments/exp_B_hybrid_fi2010/aggregate_seeds.py --horizon 10

Reads RESULTS_k{H}_s{S}.md (ablation table; legacy-flagged files are skipped) and seed_study_k{H}_s{S}.json, and writes
SEEDS_k{H}.md / SEEDS_k{H}.json: per-seed values, mean, sample std and a 95% Student-t interval over seeds, for model F1s
and for paired per-seed differences (PINN-SNN, hybrid-PINN, cascade/gate minus random at matched fraction, ...).
"""
import argparse, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
ROWS = {"LSTM baseline": "lstm", "DeepLOB (re-implemented, same split)": "deeplob", "SNN only": "snn",
        "PINN only (always awake)": "pinn", "Q-SPINN (full hybrid)": "hybrid"}


def summarise(v):
    v = np.asarray(v, float); n = len(v); m = float(v.mean())
    if n < 2:
        return dict(n=n, mean=m, std=None, lo=None, hi=None, values=v.tolist())
    s = float(v.std(ddof=1)); h = T975.get(n - 1, 1.96) * s / np.sqrt(n)
    return dict(n=n, mean=m, std=s, lo=m - h, hi=m + h, values=v.tolist())


def parse_results(p):
    txt = p.read_text(encoding="utf-8")
    if "LEGACY RESULTS" in txt[:400]:
        return None
    out = {}
    for line in txt.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0] in ROWS:
            out[ROWS[cells[0]]] = dict(acc=float(cells[1]), f1=float(cells[2]),
                                       gate=None if cells[3] == "n/a" else float(cells[3]))
    return out


def at(curve, f):
    return next(c for c in curve if abs(c["target_fraction"] - f) < 1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--dir", default=str(HERE)); a = ap.parse_args(); RUN = Path(a.dir)
    H = a.horizon; per = {}
    for s in range(10):
        r = RUN / f"RESULTS_k{H}_s{s}.md"; j = RUN / f"seed_study_k{H}_s{s}.json"
        res = parse_results(r) if r.exists() else None
        st = json.loads(j.read_text(encoding="utf-8")) if j.exists() else None
        if res or st:
            per[s] = dict(results=res, study=st)
    seeds = sorted(per)
    metrics = {}
    def add(name, fn):
        vals, used = [], []
        for s in seeds:
            try:
                v = fn(per[s])
            except (KeyError, TypeError, StopIteration):
                continue
            if v is not None:
                vals.append(v); used.append(s)
        if vals:
            metrics[name] = dict(summarise(vals), seeds=used)
    for k in ROWS.values():
        add(f"f1_{k}", lambda d, k=k: d["results"][k]["f1"])
    add("hybrid_gate_rate", lambda d: d["results"]["hybrid"]["gate"])
    add("diff_pinn_minus_snn", lambda d: d["results"]["pinn"]["f1"] - d["results"]["snn"]["f1"])
    add("diff_hybrid_minus_pinn", lambda d: d["results"]["hybrid"]["f1"] - d["results"]["pinn"]["f1"])
    add("diff_pinn_minus_lstm", lambda d: d["results"]["pinn"]["f1"] - d["results"]["lstm"]["f1"])
    add("diff_snn_minus_deeplob", lambda d: d["results"]["snn"]["f1"] - d["results"]["deeplob"]["f1"])
    add("study_cheap_f1", lambda d: d["study"]["test_cheap_f1"]["point"])
    add("study_heavy_f1", lambda d: d["study"]["test_dense_heavy_f1"]["point"])
    add("study_heavy_minus_cheap", lambda d: d["study"]["test_heavy_minus_cheap"]["mean"])
    add("only_heavy_right_share", lambda d: d["study"]["complementarity"]["test"]["only_heavy"])
    add("only_cheap_right_share", lambda d: d["study"]["complementarity"]["test"]["only_cheap"])
    add("oracle_f1_at_15pct", lambda d: at(d["study"]["oracle_test_curve"], 0.15)["macro_f1"])
    for r in ("learned_gate", "confidence_cascade", "rolling_vol", "benefit_head_valfit"):
        for f in (0.05, 0.10, 0.20):
            add(f"{r}_minus_random_at_{int(f*100)}pct",
                lambda d, r=r, f=f: next(x["diff_mean"] for x in d["study"]["routers"][r]["vs_random_at_matched_fraction"]
                                         if abs(x["target_fraction"] - f) < 1e-9))
    for r in ("confidence_cascade", "benefit_head_valfit", "learned_gate"):
        for f in (0.10, 0.20, 0.30):
            add(f"{r}_minus_dense_heavy_at_{int(f*100)}pct",
                lambda d, r=r, f=f: next(x["diff_mean"] for x in d["study"]["routers"][r]["vs_dense_heavy"]
                                         if abs(x["target_fraction"] - f) < 1e-9))
            add(f"{r}_f1_at_{int(f*100)}pct", lambda d, r=r, f=f: at(d["study"]["routers"][r]["test_curve"], f)["macro_f1"])
            add(f"{r}_routed_at_{int(f*100)}pct", lambda d, r=r, f=f: at(d["study"]["routers"][r]["test_curve"], f)["routed"])
    add("gate_op_minus_random", lambda d: d["study"]["learned_gate_operating_point"]["diff_vs_random"]["mean"])
    add("gate_op_rate", lambda d: d["study"]["learned_gate_operating_point"]["rate"])

    sig = {}
    for s in seeds:
        st = per[s]["study"]
        if st:
            sig[s] = {r: [bool(x["significant"]) and x["diff_mean"] > 0 for x in v["vs_random_at_matched_fraction"]]
                      for r, v in st["routers"].items() if r != "random"}
    out = dict(horizon=H, seeds=seeds, metrics=metrics, within_seed_positive_and_significant_vs_random=sig)
    (RUN / f"SEEDS_k{H}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    fmt = lambda x: "—" if x is None else f"{x:+.4f}" if abs(x) < 0.1 else f"{x:.4f}"
    lines = [f"# FI-2010 Setup 2, k={H}: across-seed summary", "",
             f"Seeds: {seeds}. Interval = mean ± t(0.975, n−1)·s/√n over seeds (n = seeds with that metric).", "",
             "| Metric | n | Mean | Std | 95% CI | Per seed |", "|---|---|---|---|---|---|"]
    for k, m in metrics.items():
        ci = "—" if m["lo"] is None else f"[{fmt(m['lo'])}, {fmt(m['hi'])}]"
        lines.append(f"| {k} | {m['n']} | {fmt(m['mean'])} | {'—' if m['std'] is None else f'{m['std']:.4f}'} | {ci} | "
                     + ", ".join(f"{v:.4f}" for v in m["values"]) + " |")
    (RUN / f"SEEDS_k{H}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RUN / f'SEEDS_k{H}.md'}")


if __name__ == "__main__":
    main()
