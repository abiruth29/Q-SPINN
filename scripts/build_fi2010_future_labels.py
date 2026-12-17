"""FI-2010 Setup 2 with labels that cover only FUTURE rows (scripts/check_fi2010_label_timing.py: the published labels
mostly cover moves already visible at their own row).

label_k at row t compares mid[t] with the mean of mid[t+1 .. t+k/10] (rows are 10 events apart), using the unnormalised
DecPre prices and the 2e-5 relative threshold that best reproduces the published labels. Classes as before: 0 up,
1 stationary, 2 down. Rows without a full future inside their stock/day segment are set to 1; window_starts purges them
(it drops k rows, more than the k/10 needed). Features and segments are unchanged.
Use: QSPINN_SETUP2_PATH=data/reference/fi2010/fi2010_setup2_future_labels.parquet QSPINN_N_FEATURES=40"""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parents[1] / "data/reference/fi2010"; TH = 2e-5
SRC = dict(train="Train_Dst_NoAuction_DecPre_CF_7", test_d8="Test_Dst_NoAuction_DecPre_CF_7",
           test_d9="Test_Dst_NoAuction_DecPre_CF_8", test_d10="Test_Dst_NoAuction_DecPre_CF_9")


def future_labels(mid, seg, h, th=TH):
    n = len(mid); c = np.r_[0.0, np.cumsum(mid)]; t = np.arange(n); e = t + h; ok = e < n; ok[ok] &= seg[e[ok]] == seg[t[ok]]
    y = np.ones(n, np.int64); r = (c[e[ok] + 1] - c[t[ok] + 1]) / h / mid[ok] - 1
    y[ok] = np.where(r >= th, 0, np.where(r <= -th, 2, 1)); return y


if __name__ == "__main__":
    df = pd.read_parquet(D / "fi2010_setup2.parquet"); rep = dict(threshold=TH, agreement_with_published={}, class_share={})
    for p, f in SRC.items():
        m = (df.partition == p).to_numpy(); a = np.load(D / "decpre" / f"{f}.npy", mmap_mode="r")
        a = a if a.shape[1] == 149 else a.T; assert len(a) == m.sum()
        assert (np.asarray(a[:, 144]).astype(int) - 1 == df.label_k10[m].to_numpy()).all(), f"{p}: rows do not line up"
        mid = (np.asarray(a[:, 0], float) + np.asarray(a[:, 2], float)) / 2; seg = df.segment_id[m].to_numpy()
        for k in (10, 20, 30, 50, 100):
            y = future_labels(mid, seg, k // 10); old = df.loc[m, f"label_k{k}"].to_numpy()
            rep["agreement_with_published"][f"{p}_k{k}"] = round(float((y == old).mean()), 4)
            rep["class_share"][f"{p}_k{k}"] = (np.bincount(y, minlength=3) / len(y)).round(4).tolist()
            df.loc[m, f"label_k{k}"] = y
    df.to_parquet(D / "fi2010_setup2_future_labels.parquet", compression="zstd")
    (D / "future_labels_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8"); print(json.dumps(rep["class_share"]))
