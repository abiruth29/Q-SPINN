"""
FI-2010 wall-clock latency (the paper's earlier latency numbers came from the crypto model). Run on an idle machine.

    python experiments/exp_B_hybrid_fi2010/latency_study.py --horizon 10 --seed 0

Every pipeline starts from raw CPU windows (host->device copy, spike encoding and routing decision included):
cheap SNN, always-on heavy path, the confidence cascade (the paper's hybrid: route when SNN confidence is below a fixed
threshold), LSTM and DeepLOB. The threshold is the score quantile giving --routed on the timed windows, so this measures
cost at a stated routed share, not accuracy. Pipelines are interleaved in every repetition so drift hits all equally.
"""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import seed_study as SS                                   # noqa: E402
from baselines import DeepLOB                             # noqa: E402
from qspinn_core import window_starts                     # noqa: E402
from logger import ExperimentLogger                       # noqa: E402
T, R = SS.T, SS.R


def summ(ts, scale=1.0):
    ts = np.asarray(ts) * scale
    return dict(median=float(np.median(ts)), q25=float(np.percentile(ts, 25)), q75=float(np.percentile(ts, 75)),
                p90=float(np.percentile(ts, 90)), p99=float(np.percentile(ts, 99)), mean=float(ts.mean()), n=len(ts))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default=""); ap.add_argument("--routed", type=float, nargs="+", default=[0.09, 0.18, 0.28])
    ap.add_argument("--windows", type=int, default=20000); ap.add_argument("--stream", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else HERE / f"latency_k{a.horizon}_s{a.seed}.json"
    log = ExperimentLogger(out.with_suffix(".log"), experiment_name="FI-2010 latency")
    d = T.load_fi2010_setup2(log, f"label_k{a.horizon}")["test"]
    st = window_starts(len(d["X"]), T.SEQ_LEN, d["seg"], a.horizon)
    st = st[np.linspace(0, len(st) - 1, a.windows).astype(int)]
    X = torch.from_numpy(d["X"][st[:, None] + np.arange(T.SEQ_LEN)]).contiguous(); DT = torch.ones(X.shape[:2])
    w = a.weights or HERE / f"qspinn_fi2010_k{a.horizon}_s{a.seed}.pt"
    rep = dict(config=dict(vars(a), weights=str(w), generated=time.strftime("%Y-%m-%dT%H:%M:%S")),
               env=dict(torch=torch.__version__, platform=platform.platform(), cpu=platform.processor(),
                        cpu_threads=torch.get_num_threads(), cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    for dev in [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else []):
        m = T.QSPINN().to(dev); T.load_state_compat(m, torch.load(w, map_location=dev)); m.eval()
        lstm, dl = T.LSTMBaseline().to(dev).eval(), DeepLOB().to(dev).eval()     # timing does not depend on weights
        sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
        score = torch.cat([R.confidence_score(m.gate(m.encode(X[i:i + 1024].to(dev)), DT[i:i + 1024].to(dev))[0])
                           for i in range(0, len(X), 1024)])
        thr = {f: float(torch.quantile(score.float().cpu(), 1 - f)) for f in a.routed}

        def cascade(xb, db, t):
            c = m.gate(m.encode(xb), db)[0]
            j = torch.nonzero(R.confidence_score(c) > t).squeeze(1)
            if len(j):
                c = c.clone(); c[j] = m.heavy_infer(xb[j])
            return c
        pipes = {"snn": lambda x, t: m.gate(m.encode(x), t)[0], "heavy": lambda x, t: m.heavy_infer(x),
                 **{f"cascade_{f:g}": (lambda x, t, f=f: cascade(x, t, thr[f])) for f in a.routed},
                 "lstm": lambda x, t: lstm(x), "deeplob_20ev": lambda x, t: dl(x)}

        def batched(fn):
            sync(); t0 = time.perf_counter()
            for i in range(0, len(X), a.batch):
                fn(X[i:i + a.batch].to(dev), DT[i:i + a.batch].to(dev))
            sync(); return time.perf_counter() - t0
        ts = {k: [] for k in pipes}
        for r in range(a.reps + 2):
            for k, fn in pipes.items():
                v = batched(fn)
                if r >= 2: ts[k].append(v)
        b = {k: summ(v) for k, v in ts.items()}
        for k in b: b[k]["heavy_over_this_median_paired"] = float(np.median(np.array(ts["heavy"]) / np.array(ts[k])))
        sel = np.linspace(0, len(X) - 1, a.stream).astype(int); ss = {k: [] for k in pipes}
        for n, i in enumerate(np.r_[sel[:30], sel]):
            for k, fn in pipes.items():
                sync(); t0 = time.perf_counter(); fn(X[i:i + 1].to(dev), DT[i:i + 1].to(dev)); sync()
                if n >= 30: ss[k].append(time.perf_counter() - t0)
        s = {k: summ(v, 1e3) for k, v in ss.items()}
        rep[dev.type] = dict(batched_seconds=b, streaming_ms=s,
                             streamed_routed_share={f"{f:g}": float((score.cpu().numpy()[sel] > thr[f]).mean()) for f in a.routed})
        log.info(f"[{dev.type}] batched s: " + ", ".join(f"{k}={v['median']:.3f} ({v['heavy_over_this_median_paired']:.2f}x)" for k, v in b.items()))
        log.info(f"[{dev.type}] streaming ms mean/median/p99: " + ", ".join(f"{k}={v['mean']:.2f}/{v['median']:.2f}/{v['p99']:.2f}" for k, v in s.items()))
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
