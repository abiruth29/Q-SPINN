"""Paper Table I and the look-ahead check of feature 86, on ALL three FI-2010 test days (8-10) and all five stocks.
CPU only; needs data/reference/fi2010/{decpre/*.npy, segment_lengths_verified.json}.
Usage:  python scripts/check_fi2010_label_base_all.py <folder data/reference/fi2010>
Base row b: the published label at row t is compared with sign(mean(mid[t+b+1..t+b+k/10]) / mid[t+b] - 1) at a relative
threshold; thresholds are searched jointly, then agreement is reported at the paper's 2e-5."""
import json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); L = json.loads((D / "segment_lengths_verified.json").read_text())
TH = (2e-3, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5); hits, tot, f86 = {}, {}, []
for p, c in (("test_d8", 7), ("test_d9", 8), ("test_d10", 9)):
    a = np.load(D / f"decpre/Test_Dst_NoAuction_DecPre_CF_{c}.npy", mmap_mode="r"); X = np.asarray(a if a.shape[1] == 149 else a.T)
    mid = (X[:, 0] + X[:, 2]) / 2; seg = np.repeat(np.arange(5), L[p]); lab = X[:, 144:149].astype(int); n = len(mid)
    d = np.sign(np.round(np.diff(X[:, 0]), 6)); same = seg[1:] == seg[:-1]; mv = same & (d != 0); s0, s1 = np.sign(X[:-1, 86]), np.sign(X[1:, 86])
    f86.append([same.sum(), (s0 == d)[same].sum(), mv.sum(), (s0 == d)[mv].sum(), (s1 == d)[mv].sum()])
    print(p, "f86 = next ask move, per stock:", [round(float((s0 == d)[same & (seg[1:] == s)].mean()), 4) for s in range(5)])
    t = np.arange(25, n - 25); t = t[seg[t - 13] == seg[t + 13]]
    for j, k in enumerate((10, 20, 30, 50, 100)):
        h = k // 10; tot[k] = tot.get(k, 0) + len(t); per = {}
        for b in range(-12, 3):
            q = np.mean([mid[t + b + i] for i in range(1, h + 1)], 0) / mid[t + b] - 1
            for th in TH:
                m = int((np.where(q >= th, 1, np.where(q <= -th, 3, 2)) == lab[t, j]).sum())
                per[b, th] = m / len(t); hits[k, b, th] = hits.get((k, b, th), 0) + m
        print(p, "k", k, "best base", max(per, key=per.get)[0], "agreement at 2e-5:", round(max(v for (b, th), v in per.items() if th == 2e-5), 4))
f = np.sum(f86, 0)
print(f"\nf86, all days and stocks: sign = next ask move in {f[1]/f[0]:.4f} of rows; on the {f[2]/f[0]:.4f} of rows where the ask moves: next {f[3]/f[2]:.4f}, previous {f[4]/f[2]:.4f}")
print("\npooled over the three test days\nk    best base  best thresholds            agreement(2e-5)  base row t (2e-5)")
for k in (10, 20, 30, 50, 100):
    r = {(b, th): v / tot[k] for (kk, b, th), v in hits.items() if kk == k}; m = max(r.values())
    top = [x for x in r if r[x] > m - 1e-9]; b = top[0][0]; assert all(x[0] == b for x in top) and any(x[1] == 2e-5 for x in top)
    print(f"{k:<4} {b:<10} {str([x[1] for x in top]):<28} {r[b, 2e-5]:.4f}         {r[0, 2e-5]:.4f}")
