import json, numpy as np, pandas as pd
PQ  = "data/reference/fi2010/fi2010_setup2.parquet"
AUD = "data/reference/fi2010/segment_audit.json"
MINGAP = 800                                   # no real stock-day in the test files is shorter than ~1.8k rows
df  = pd.read_parquet(PQ)
aud = json.load(open(AUD, encoding="utf-8"))
price_cols = [f"feature_{4*i}" for i in range(10)] + [f"feature_{4*i+2}" for i in range(10)]   # 10 ask + 10 bid prices

def detect(part, K):
    """K+1 segments. Score = mean over the 20 price columns of |step| / typical step; non-max suppression."""
    P = df[df.partition == part].sort_values("row_in_partition")[price_cols].to_numpy(np.float64)
    d = np.abs(np.diff(P, axis=0))
    score = (d / (d.mean(0) + 1e-12)).mean(1)
    picked = []
    for i in np.argsort(-score):
        if all(abs(i - j) >= MINGAP for j in picked):
            picked.append(int(i))
        if len(picked) == K + 1:                 # one extra, only to measure confidence
            break
    nxt = score[picked[K]]; picked = sorted(picked[:K], key=lambda x: x)
    kth = min(score[j] for j in picked)
    cuts = [0] + [j + 1 for j in picked] + [len(P)]
    return [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1)], float(kth / nxt)

plan = {"train": 34, "test_d8": 4, "test_d9": 4, "test_d10": 4}
out, ok = {}, True
for part, K in plan.items():
    L, conf = detect(part, K)
    old = aud[part]["segment_lengths"]
    print(f"\n{part}: confidence {conf:.2f}  min segment {min(L)}  sum {sum(L)} (file rows {aud[part]['rows']})")
    print("  new :", L)
    if part != "train":
        same = (L == old); print("  same as earlier audit:", same)
        ok &= same
    out[part] = L
ok &= min(out["train"]) >= MINGAP
print("\nALL CHECKS PASSED" if ok else "\nCHECKS FAILED - do not use; send me this output")
if ok:
    json.dump(out, open("segment_lengths.json", "w", encoding="utf-8")); print("wrote segment_lengths.json")
