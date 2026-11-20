"""Review 12: routing headroom (oracle / complementarity), paired router-vs-random tests and latency helpers.
Synthetic only: no market data, CPU only."""
import importlib.util, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
import routing as R

ROOT = Path(__file__).resolve().parents[1]


def test_complementarity_partitions_rows():
    y = np.array([0, 1, 2, 0, 1, 2])
    c = np.array([0, 1, 0, 1, 1, 0])     # right on rows 0,1,4
    h = np.array([0, 2, 2, 0, 0, 0])     # right on rows 0,2,3
    d = R.complementarity(c, h, y)
    assert abs(sum(d.values()) - 1) < 1e-12
    assert d == dict(both_right=1 / 6, only_cheap=2 / 6, only_heavy=2 / 6, both_wrong=1 / 6)


def test_oracle_curve_is_an_upper_bound_and_peaks_at_only_heavy_share():
    rng = np.random.default_rng(0); n = 3000
    y = rng.integers(0, 3, n)
    c = np.where(rng.random(n) < .6, y, (y + 1) % 3)
    h = np.where(rng.random(n) < .65, y, (y + 2) % 3)
    gain = R.complementarity(c, h, y)["only_heavy"]
    fr = [0.0, gain, 1.0]
    orc = R.f1_vs_fraction(R.oracle_scores(c, h, y), c, h, y, fr)
    rnd = R.f1_vs_fraction(rng.random(n), c, h, y, fr)
    # routing exactly the "only heavy right" rows makes every row right that either expert gets right
    pred, _ = R.routed_predictions(R.oracle_scores(c, h, y), c, h, R.select_threshold(R.oracle_scores(c, h, y), gain))
    acc = (pred == y).mean(); d = R.complementarity(c, h, y)
    assert abs(acc - (d["both_right"] + d["only_cheap"] + d["only_heavy"])) < 2 / n
    assert orc[1]["macro_f1"] >= max(orc[0]["macro_f1"], orc[2]["macro_f1"], rnd[1]["macro_f1"]) - 1e-12


def test_latency_helpers_report_ordered_percentiles():
    s = R.latency_samples(lambda i: sum(range(200 + i % 7)), 50)
    assert s["n"] == 50 and 0 <= s["median_ms"] <= s["p90_ms"] <= s["p99_ms"]
    t = R.timed_reps(lambda: sum(range(1000)), reps=5)
    assert t["reps"] == 5 and t["min_s"] <= t["q25_s"] <= t["median_s"] <= t["q75_s"] <= t["max_s"]


def _load_study():
    sys.path.insert(0, str(ROOT / "experiments" / "exp_C_multi_asset_binance"))
    spec = importlib.util.spec_from_file_location("expC_routing_study",
                                                  ROOT / "experiments/exp_C_multi_asset_binance/routing_study.py")
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    return M


def test_study_runs_end_to_end_on_synthetic_windows(tmp_path):
    S = _load_study(); T = S.T
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = T.MultiAssetQSPINN(n_in=T.N_FEATURES, d=T.PSI_DIM, n_assets=T.N_ASSETS)
    model.encoder.fit(rng.normal(size=(500, T.N_FEATURES)).astype(np.float32))
    w = tmp_path / "w.pt"; torch.save(model.state_dict(), w)
    mk = lambda n: (torch.randn(n, T.SEQ_LEN, T.N_FEATURES), torch.randint(0, 3, (n,)), torch.ones(n, T.SEQ_LEN))
    Xva, yva, dva = mk(400); Xte, yte, dte = mk(400)
    W = dict(Xva=Xva, yva=yva, dt_va=dva, Xte=Xte, yte=yte, dt_te=dte)
    a = SimpleNamespace(weights=str(w), seed=0, block=20, n_boot=20, batch=32, reps=2, lat_windows=64,
                        stream_windows=5, cpu_only=True, slow_snn=False)
    log = S.ExperimentLogger(tmp_path / "s.log", experiment_name="test")
    rep = S.analysis(a, log, torch.device("cpu"), W)
    assert set(rep["routers"]) == {"learned_gate", "confidence_cascade", "btc_rolling_vol", "benefit_head_valfit", "random"}
    assert abs(sum(rep["complementarity"]["test"].values()) - 1) < 1e-9
    lg = rep["learned_gate_operating_point"]; assert 0 <= lg["rate"] <= 1 and "significant" in lg["diff_vs_random"]
    for r in rep["routers"]["confidence_cascade"]["vs_random_at_matched_fraction"]:
        assert r["lo"] <= r["diff_mean"] <= r["hi"]
    lat = S.latency(a, log, W)
    assert "cpu" in lat and lat["cpu"]["streaming"]["dense_heavy"]["n"] == 5
    assert set(lat["cpu"]["batched"]["hybrid_forced"]) == {"0.0", "0.05", "0.1", "0.25", "0.5", "1.0"}


def test_study_refuses_unfitted_encoder(tmp_path):
    S = _load_study(); T = S.T
    model = T.MultiAssetQSPINN(n_in=T.N_FEATURES, d=T.PSI_DIM, n_assets=T.N_ASSETS)
    w = tmp_path / "w.pt"; torch.save(model.state_dict(), w)
    try:
        S.load_model(str(w), torch.device("cpu")); assert False, "should refuse"
    except RuntimeError as e:
        assert "SpikeEncoder" in str(e)
