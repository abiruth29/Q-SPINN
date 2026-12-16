"""Re-stamp fi2010_setup2.parquet with the verified stock/day segments (scripts/derive_fi2010_segments.py).
Features and labels are untouched (rows are already in file order); only segment_id and day_in_partition change.
The wrongly segmented file is kept as fi2010_setup2_WRONG_DAY_SPLIT.parquet so the old runs stay reproducible."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/reference/fi2010"
sys.path.insert(0, str(ROOT / "experiments"))
import fi2010_setup2 as F
src, old = D / "fi2010_setup2.parquet", D / "fi2010_setup2_WRONG_DAY_SPLIT.parquet"
L = json.loads((D / "segment_lengths_verified.json").read_text(encoding="utf-8"))
assert L["_order"] == "stock-major"
df = pd.read_parquet(old if old.exists() else src); off = 0; rep = {}
for p in ("train", "test_d8", "test_d9", "test_d10"):
    m = (df.partition == p).to_numpy(); n = len(L[p])
    assert (df.row_in_partition[m].to_numpy() == np.arange(m.sum())).all()
    s = F.segments_from_lengths(L[p], int(m.sum()), n)
    df.loc[m, "segment_id"] = s + off; df.loc[m, "day_in_partition"] = F.segment_days(s, n); off += n
    rep[p] = dict(rows=int(m.sum()), n_segments=n, provenance="authoritative", confident=True, segment_lengths=L[p],
                  order=L["_order"], source=L["_source"])
if not old.exists():
    src.rename(old)
df.to_parquet(src, compression="zstd")
(D / "segment_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8"); (ROOT / "segment_lengths.json").write_text(json.dumps(L), encoding="utf-8")
d = F.load_setup2(src, "label_k10")
print({k: len(v["X"]) for k, v in d.items()}, "val segments", np.unique(d["val"]["seg"]).tolist())
