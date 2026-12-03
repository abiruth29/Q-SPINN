"""Summarise per-seed op counts (experiments/op_counts.py) per horizon: SNN event-driven energy, heavy-path energy,
and the confidence hybrid's energy at its REALISED routed share for the 10/20/30% targets (from seed_study JSON).
Writes experiments/exp_B_hybrid_fi2010/OP_COUNTS_SUMMARY.json and prints a markdown table."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
B = Path(__file__).resolve().parents[1] / "experiments" / "exp_B_hybrid_fi2010"
def ci(v):
    v = np.asarray(v, float); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h))
out = {}
print("| k | SNN rates (enc/lif1/lif2) | SNN event energy (nJ) | heavy energy (nJ) | hybrid/heavy at 10% | 20% | 30% |")
print("|---|---|---|---|---|---|---|")
for h in (10, 20, 50):
    rows = []
    for s in range(5):
        oc = json.loads((B / f"op_counts_k{h}_s{s}.json").read_text())
        st = json.loads((B / f"seed_study_k{h}_s{s}.json").read_text())
        curve = st["routers"]["confidence_cascade"]["test_curve"]
        ec, eh = oc["cheap"]["event_energy_J"], oc["heavy"]["energy_J"]
        r = dict(rates=list(oc["cheap"]["spike_rates"].values()), cheap_nJ=ec * 1e9, heavy_nJ=eh * 1e9,
                 dense_cheap_nJ=oc["cheap"]["dense_energy_J"] * 1e9)
        for f in (0.1, 0.2, 0.3):
            sh = [c["routed"] for c in curve if abs(c["target_fraction"] - f) < 1e-9][0]
            r[f"ratio_{int(f*100)}"] = (ec + sh * eh) / eh; r[f"routed_{int(f*100)}"] = sh
        rows.append(r)
    summ = {k: ci([r[k] for r in rows]) for k in rows[0] if k != "rates"}
    summ["rates"] = np.mean([r["rates"] for r in rows], 0).tolist()
    out[f"k{h}"] = dict(per_seed=rows, summary=summ)
    f = lambda k: f"{summ[k]['mean']:.3f} [{summ[k]['lo']:.3f}, {summ[k]['hi']:.3f}]"
    print(f"| {h} | {'/'.join(f'{x:.3f}' for x in summ['rates'])} | {summ['cheap_nJ']['mean']:.1f} | "
          f"{summ['heavy_nJ']['mean']:.0f} | {f('ratio_10')} | {f('ratio_20')} | {f('ratio_30')} |")
(B / "OP_COUNTS_SUMMARY.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
