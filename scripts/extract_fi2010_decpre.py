"""Extract the four FI-2010 NoAuction DecPre files used by the authors' DeepLOB TF notebook and cache them as .npy
(149 x N float64, exactly as np.loadtxt returns them).  Output: data/reference/fi2010/decpre/<name>.npy"""
import zipfile, io
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "reference" / "fi2010"
OUT = D / "decpre"; OUT.mkdir(exist_ok=True)
BASE = "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/"
FILES = ["NoAuction_DecPre_Training/Train_Dst_NoAuction_DecPre_CF_7.txt"] + \
        [f"NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_{c}.txt" for c in (7, 8, 9)]
outer = zipfile.ZipFile(D / "BenchmarkDatasets.zip")
inner = zipfile.ZipFile(outer.open("published/BenchmarkDatasets/BenchmarkDatasets.zip"))
for f in FILES:
    name = Path(f).stem
    if (OUT / f"{name}.npy").exists():
        print("exists", name); continue
    a = np.loadtxt(io.TextIOWrapper(inner.open(BASE + f)))
    np.save(OUT / f"{name}.npy", a); print(name, a.shape)
