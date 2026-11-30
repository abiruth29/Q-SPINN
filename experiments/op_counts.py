"""
Per-window operation counts for the cheap (SNN) and heavy (PINN) paths, and what the hybrid costs at a routing rate
(review 12: compute claims need a hardware-independent measure, not only GPU wall-clock).

    python experiments/op_counts.py --exp B --rates experiments/exp_B_hybrid_fi2010/seed_study_k10_s0.json
    python experiments/op_counts.py --exp C --rates 0.05,0.1,0.1      # encoder, lif1, lif2 spike rates

Counts (batch = 1 window, eval):
  * dense FLOPs of every module measured with torch.utils.flop_counter (2 FLOPs = 1 MAC), plus an analytic
    estimate for torch.matrix_exp (not counted by the flop counter): ~(q + s) complex n x n matmuls with q = 8, s = 4
    (Taylor/Pade with scaling-and-squaring), 1 complex MAC = 4 real MACs.
  * event-driven synaptic operations of the SNN (what neuromorphic hardware pays): per step,
    SynOps = r_in * n_in * n_out per layer (an accumulate per incoming spike per fan-out), plus one MAC per neuron
    per step for the membrane leak.
  * energy with the 45 nm figures standard in the SNN literature (Horowitz, ISSCC 2014): fp32 MAC 4.6 pJ,
    fp32 add (AC) 0.9 pJ. This is an ASSUMED cost model, not a measurement; memory traffic is ignored.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
E_MAC, E_AC = 4.6e-12, 0.9e-12


def load(exp):
    rel = {"B": "exp_B_hybrid_fi2010/train.py", "C": "exp_C_multi_asset_binance/train.py"}[exp]
    name = f"exp{exp}_train"
    if name in sys.modules:
        return sys.modules[name]
    sys.path.insert(0, str((ROOT / "experiments" / rel).parent))
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / rel)
    M = importlib.util.module_from_spec(spec); sys.modules[name] = M; spec.loader.exec_module(M)
    return M


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["B", "C"], required=True)
    ap.add_argument("--rates", default="", help="seed_study JSON with test_spike_rates, or 'r_enc,r_lif1,r_lif2'")
    ap.add_argument("--route", default="0.025,0.05,0.1,0.2", help="routing rates to cost the hybrid at")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    M = load(a.exp); torch.manual_seed(0)
    model = (M.QSPINN() if a.exp == "B" else M.MultiAssetQSPINN(n_in=M.N_FEATURES, d=M.PSI_DIM, n_assets=M.N_ASSETS)).eval()
    T, F = M.SEQ_LEN, M.N_FEATURES
    x = torch.randn(1, T, F); dt = torch.ones(1, T)
    sp = (torch.rand(1, T, 2 * F) < 0.1).float()
    with torch.no_grad():
        gate_flops = flops(lambda: model.gate(sp, dt))
        heavy_flops_counted = flops(lambda: model.heavy_infer(x))
        H, S, *_ = model.ham(x[:, 1:] - x[:, :-1])
    n = S.shape[-1]
    mexp_macs = (8 + 4) * 4 * n ** 3
    heavy_macs = heavy_flops_counted / 2 + mexp_macs
    g = model.gate
    layers = [(g.lif1.fc.in_features, g.lif1.fc.out_features),
              (g.lif2.fc.in_features, g.lif2.fc.out_features),
              (g.lif2.fc.out_features, g.cheap_head.fc.out_features + g.gate_head.fc.out_features)]
    dense_snn_macs = T * sum(i * o for i, o in layers)
    rates = None
    if a.rates:
        if a.rates.endswith(".json"):
            r = json.loads(Path(a.rates).read_text(encoding="utf-8"))["test_spike_rates"]
            rates = [r["encoder_input"], r["lif1"], r["lif2"]]
        else:
            rates = [float(v) for v in a.rates.split(",")]
    rep = dict(exp=a.exp, seq_len=T, n_features=F, generator_dim=n,
               cheap=dict(dense_flops_counted=gate_flops, dense_macs=dense_snn_macs,
                          dense_energy_J=dense_snn_macs * E_MAC),
               heavy=dict(dense_flops_counted_excl_matrix_exp=heavy_flops_counted, matrix_exp_macs_est=mexp_macs,
                          macs_total=heavy_macs, energy_J=heavy_macs * E_MAC),
               cost_model=dict(E_MAC_J=E_MAC, E_AC_J=E_AC, source="Horowitz ISSCC 2014, 45 nm fp32 (assumed)"))
    if rates:
        syn = T * sum(r * i * o for r, (i, o) in zip(rates, layers))
        leak = T * sum(o for _, o in layers[:2])
        e = syn * E_AC + leak * E_MAC
        rep["cheap"].update(spike_rates=dict(zip(("encoder_input", "lif1", "lif2"), rates)), synops=syn,
                            leak_macs=leak, event_energy_J=e)
    e_cheap = rep["cheap"].get("event_energy_J", rep["cheap"]["dense_energy_J"])
    rep["hybrid"] = {r: dict(energy_J=e_cheap + float(r) * rep["heavy"]["energy_J"],
                             ratio_to_dense_heavy=(e_cheap + float(r) * rep["heavy"]["energy_J"]) / rep["heavy"]["energy_J"])
                     for r in a.route.split(",")}
    rep["ratios"] = dict(heavy_over_cheap_dense_macs=heavy_macs / dense_snn_macs,
                         heavy_energy_over_cheap_energy=rep["heavy"]["energy_J"] / e_cheap)
    txt = json.dumps(rep, indent=2)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
