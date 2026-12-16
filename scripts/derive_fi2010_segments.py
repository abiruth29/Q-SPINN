"""
Derive the FI-2010 NoAuction stock/day row counts from the dataset's own files and PROVE them by exact reconstruction.

The archive ships every training day separately (Train CF_1 = day 1, Test CF_1..CF_6 = days 2..7), each holding the 5
stocks one after another.  Inside a one-day file the 4 stock joins are unmistakable (raw price levels differ by > 10%).
Cutting the 7 day files at those joins and re-assembling them must reproduce Train CF_7 exactly, row by row, on the
40 raw order-book columns.  That also settles the ORDER of the 35 training segments (stock-major or day-major).

    python scripts/derive_fi2010_segments.py      # writes segment_lengths.json only if the reconstruction is exact

Replaces fix_segments.py, which guessed the 34 training joins from price jumps and assumed day-major order.
"""
import io, json, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "reference" / "fi2010"
BASE = "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/"
PRICE = [4 * i for i in range(10)] + [4 * i + 2 for i in range(10)]


def raw40(inner, name):
    sub = "Training" if name.startswith("Train") else "Testing"
    with inner.open(f"{BASE}NoAuction_DecPre_{sub}/{name}.txt") as f:
        t = io.TextIOWrapper(f)
        return np.stack([np.array(next(t).split(), dtype=np.float64) for _ in range(40)], 1)   # [rows, 40]


def stock_cuts(a, n=5):
    rel = np.abs(np.diff(np.log(a[:, 0])))                      # relative best-ask jump
    o = np.argsort(-rel); cut = np.sort(o[:n - 1]) + 1
    return np.r_[0, cut, len(a)], float(rel[o[n - 2]]), float(rel[o[n - 1]])


def main():
    inner = zipfile.ZipFile(zipfile.ZipFile(D / "BenchmarkDatasets.zip").open("published/BenchmarkDatasets/BenchmarkDatasets.zip"))
    load = lambda name: np.load(D / "decpre" / f"{name}.npy", mmap_mode="r")[:40].T
    tr = np.asarray(load("Train_Dst_NoAuction_DecPre_CF_7"))
    days = ["Train_Dst_NoAuction_DecPre_CF_1"] + [f"Test_Dst_NoAuction_DecPre_CF_{c}" for c in range(1, 7)]
    blocks = {}
    for day, name in enumerate(days):
        a = raw40(inner, name); c, kth, nxt = stock_cuts(a)
        print(f"day {day + 1} {name}: rows {len(a)} stocks {np.diff(c).tolist()}  smallest join {kth:.3f}  largest other move {nxt:.4f}", flush=True)
        assert kth > 10 * nxt, "stock joins are not clear-cut"
        for s in range(5):
            blocks[s, day] = a[c[s]:c[s + 1]]
    orders = {"stock-major": [(s, d) for s in range(5) for d in range(7)],
              "day-major": [(s, d) for d in range(7) for s in range(5)]}
    total = sum(len(b) for b in blocks.values())
    print("rows: day files", total, "Train CF_7", len(tr))
    exact = {}
    for k, o in orders.items():
        r = np.concatenate([blocks[i] for i in o])
        exact[k] = bool(len(r) == len(tr) and np.array_equal(r, tr))
        print(k, "reconstruction exact:", exact[k], "" if len(r) != len(tr) else f"rows equal {np.mean((r == tr).all(1)):.4f}")
    assert sum(exact.values()) == 1, "no unique exact reconstruction"
    order = next(k for k, v in exact.items() if v)
    out = {"train": [len(blocks[i]) for i in orders[order]]}
    for p, cf in (("test_d8", 7), ("test_d9", 8), ("test_d10", 9)):
        a = np.asarray(load(f"Test_Dst_NoAuction_DecPre_CF_{cf}")); c, kth, nxt = stock_cuts(a)
        assert kth > 10 * nxt; out[p] = np.diff(c).tolist(); print(p, out[p], f"join {kth:.3f} other {nxt:.4f}")
    old = json.loads((ROOT / "segment_lengths.json").read_text(encoding="utf-8"))
    for p in out:
        a, b = set(np.cumsum(old[p])), set(np.cumsum(out[p]))
        print(p, "old cuts correct:", len(a & b) - 1, "of", len(b) - 1)
    out["_order"] = order
    out["_source"] = "scripts/derive_fi2010_segments.py: exact row-by-row reconstruction of Train CF_7 from the one-day files"
    print(json.dumps(out)); (D / "segment_lengths_verified.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
