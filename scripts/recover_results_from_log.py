"""Rebuild RESULTS_k{H}_s{S}.md from a finished training log (the first q20 runs crashed while writing it, after training,
evaluation and saving weights). Uses train.write_results; scores carry the log's three decimals, as the file does anyway.
    python scripts/recover_results_from_log.py DIR HORIZON SEED   (with the run's QSPINN_* variables set)"""
import re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "experiments/exp_B_hybrid_fi2010")); sys.path.insert(0, str(R / "experiments"))
import train as T
D, h, s = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); out = D / f"RESULTS_k{h}_s{s}.md"
assert not out.exists() and (D / f"qspinn_fi2010_k{h}_s{s}.pt").exists()
body = (D / f"train_k{h}_s{s}.log").read_text(encoding="utf-8").split(f"Ablation Results (k={h}, seed={s})")[-1]
num = lambda x: float("nan") if x in ("n/a", "—") else float(x.rstrip("%")) / (100 if x.endswith("%") else 1)
rows, maj = [], None
for l in body.splitlines():
    c = [x.strip() for x in l.split("|")] if "||H" not in l else []
    if len(c) == 7 or (len(c) > 7 and c[-1] == ""): c = c[:7]
    if len(c) != 7 or not re.match(r"[\d.]+$", c[1]): continue
    if c[0].startswith("Majority"): maj = float(c[1])
    else: rows.append((c[0], *map(num, c[1:])))
assert len(rows) == 5 and maj, rows
ts = re.findall(r"\[(\S+ \S+)\]\s+Model weights", body)[-1].replace(" ", "T")
T.write_results(rows, None, ts, T.torch.cuda.get_device_name(0), maj, out_path=out, horizon=h, seed=s)
out.write_text(out.read_text(encoding="utf-8") + "\n_Rebuilt from the training log by scripts/recover_results_from_log.py._\n", encoding="utf-8")
