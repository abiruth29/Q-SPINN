"""Build the run-status page from the queue logs and result files: python scripts/make_status_page.py OUT.html ["note"]"""
import html, json, re, sys
from datetime import datetime, timedelta
from pathlib import Path
R = Path(__file__).resolve().parents[1]; B = R / "experiments/exp_B_hybrid_fi2010"; D = B / "futurelabels_f40"; L = R / "release_logs"
now = datetime.now(); fmt = lambda t: t.strftime("%a %d %b, %I:%M %p").replace(" 0", " "); clk = lambda t: t.strftime("%I:%M %p").lstrip("0")
ev = {}                                                        # step -> [start, end, rc]
for q in ("q20", "q21"):
    f = L / f"{q}_queue.log"
    for m in re.finditer(r"\[(.+?)\] (START|END)\s+(\S+)(?: rc=(\d+))?", f.read_text(encoding="utf-8") if f.exists() else ""):
        t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S")
        if m[2] == "START": ev[m[3]] = [t, None, None]
        elif m[3] in ev: ev[m[3]][1:] = [t, int(m[4])]
full = (L / "q21_queue.log").exists() or any(k.endswith(("s1", "s2", "s3", "s4")) for k in ev)
plan = [(f"{a}_k{h}_s{s}", {"train": 46, "study": 5}[a], "Pilot" if s == 0 else "Seeds 1 to 4") for s in range(5) for h in (10, 20, 50) for a in ("train", "study")]
plan += [("hybrid_acc", 1, "Seeds 1 to 4")] + [(f"deeplob_tfnb_k{h}_s{s}", 47, "DeepLOB, authors' recipe") for h in (10, 20, 50) for s in range(3)]
left, rows, cur = 0.0, {}, None
for n, mins, g in plan:
    e = ev.get(n); r = rows.setdefault(g, dict(total=0, done=0, bad=0, left=0.0)); r["total"] += mins
    if e and e[1]: r["done"] += mins; r["bad"] += e[2] != 0
    else:
        gone = (now - e[0]).total_seconds() / 60 if e else 0
        if e: cur = (n, e[0])
        r["done"] += min(gone, mins * .97); r["left"] += max(mins - gone, 2)
t = now; bars = ""
for g, r in rows.items():
    t += timedelta(minutes=r["left"]); p = 100 * r["done"] / r["total"]; held = g != "Pilot" and not full
    st = f"{r['bad']} failed" if r["bad"] else "Finished" if not r["left"] else (f"Waiting for the pilot check. If started: about {fmt(t)}" if held else f"About {fmt(t)}")
    bars += f'<div class="run"><b>{g}</b><span>{st}</span><div class="bar"><i style="width:{p:.1f}%"></i></div><em>{p:.0f}%</em></div>'
def name(n):
    h = re.search(r"k(\d+)_s(\d)", n)
    if not h: return "Accuracy summary"
    k = {"train": "Training", "study": "Testing routing", "deeplob": "DeepLOB, authors' recipe"}[n.split("_")[0]]; return f"{k}: k={h[1]}, seed {h[2]}"
if cur:
    live = name(cur[0]); sub = f"Started {clk(cur[1])}."; f = D / f"{cur[0]}.log"
    body = f.read_text(encoding="utf-8", errors="ignore") if f.exists() else ""
    tx = re.findall(r"Ep\s+(\d+)/(\d+).*?F1=([\d.]+)", body)
    if "Baseline epoch budget" in body: sub += " Our own models are trained; the LSTM and DeepLOB are next."
    elif tx: sub += f" Last logged round: {tx[-1][0]} of {tx[-1][1]}."
else: live, sub = ("Everything is finished" if full and not rows["DeepLOB, authors' recipe"]["left"] else "Nothing is running"), ""
tree = json.loads((B / "PRICE_HISTORY_BASELINE.json").read_text(encoding="utf-8"))
M = [("Simple past-price tree", None), ("LSTM", r"\| LSTM baseline"), ("DeepLOB, our settings", r"\| DeepLOB"), ("SNN alone", r"\| SNN only"), ("Heavy path, always on", r"\| PINN only"), ("Hybrid, 20% target", "study")]
def score(lab, pat, h):
    if pat is None: return f"{tree[f'fi2010_setup2_future_labels_k{h}']['macro_f1']:.3f}", 1
    v = []
    for s in range(5):
        if pat == "study":
            f = D / f"seed_study_k{h}_s{s}.json"
            if f.exists():
                c = json.loads(f.read_text(encoding="utf-8"))["routers"]["confidence_cascade"]; v.append(HYB(c))
        else:
            f = D / f"RESULTS_k{h}_s{s}.md"; m = re.search(pat + r"[^|]*\|\s*[\d.]+\s*\|\s*([\d.]+)", f.read_text(encoding="utf-8")) if f.exists() else None
            if m: v.append(float(m[1]))
    return (f"{sum(v)/len(v):.3f}", len(v)) if v else ("–", 0)
def HYB(c):
    for p in (c if isinstance(c, list) else c.get("curve") or c.get("points") or c.get("test_curve")):
        if abs(p["target_fraction"] - .2) < 1e-9: return p["macro_f1"]
tab, ns = "", set()
for lab, pat in M:
    c = [score(lab, pat, h) for h in (10, 20, 50)]; ns |= {x[1] for x in c if pat}
    tab += f"<tr><th>{lab}</th>" + "".join(f"<td>{x[0]}</td>" for x in c) + "</tr>"
seeds = {h: len(list(D.glob(f"RESULTS_k{h}_s*.md"))) for h in (10, 20, 50)}
note = html.escape(sys.argv[2]) if len(sys.argv) > 2 else ""
fails = [n for n, e in ev.items() if e[2]]
page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Forecast run status</title>
<meta name="claude:search" content="Status page for a machine-learning training queue: progress bars per stage, the job running now, expected finish times and the test scores so far. Read-only, refreshed about hourly. Also called a run tracker or training dashboard.">
<meta name="viewport" content="width=device-width">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600&family=Inter:wght@400;600&display=swap"><style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#16191c);--ink:light-dark(#111,#f2f4f5);--pan:light-dark(#d5dbe0,#2a3036);--hot:light-dark(#d01e10,#ff6a5c)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}}
section{{padding:clamp(24px,4vw,48px) max(5vw,16px)}}section>*{{max-width:1100px;margin-inline:auto}}.top{{background:var(--pan)}}
h1,h2{{font-family:"Inter Tight",Inter,sans-serif;font-weight:600;line-height:1.08;margin-top:0}}h1{{font-size:clamp(32px,5vw,50px);margin-bottom:10px}}h2{{font-size:24px;margin-bottom:14px}}p{{margin-top:0;max-width:68ch;margin-inline:auto}}section>p{{max-width:1100px}}
.run{{display:grid;grid-template-columns:1fr auto;gap:2px 16px;padding:12px 0}}.run span{{grid-column:1/-1;grid-row:2}}.run em{{font-style:normal;font-weight:600;grid-column:2;grid-row:1}}.bar{{grid-column:1/-1;height:18px;background:var(--bg);margin-top:4px}}.bar i{{display:block;height:100%;background:var(--hot)}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:10px 8px 10px 0;border-bottom:1px solid var(--pan)}}td,thead th+th{{text-align:right}}tbody th{{font-weight:400}}tbody tr:first-child>*{{font-weight:600}}@media(max-width:600px){{table{{font-size:14px}}}}
.bad{{color:var(--hot);font-weight:600}}</style></head><body>
<section class="top"><h1>{live}</h1><p>{sub} Page updated {fmt(now)} (laptop time).</p>{f'<p class="bad">Failed: {", ".join(map(name, fails))}</p>' if fails else ''}<div>{bars}</div><p>Progress is by expected training time. Finish times assume jobs take as long as they did on the old labels.</p></section>
<section><h2>Test scores so far on the new, future-only labels</h2><table><thead><tr><th>Macro-F1</th><th>k=10</th><th>k=20</th><th>k=50</th></tr></thead><tbody>{tab}</tbody></table>
<p style="margin-top:14px">Seeds finished: {seeds[10]} at k=10, {seeds[20]} at k=20, {seeds[50]} at k=50. Scores are averages over those seeds, and one seed is only a first look. The tree sees only past prices, so a model has to beat it to show it adds anything. All models use the 40 raw order-book features.</p></section>
{f'<section class="top"><h2>Latest note</h2><p>{note}</p></section>' if note else ''}</body></html>"""
Path(sys.argv[1]).write_text(page, encoding="utf-8"); print(live, "|", sub, "| seeds", seeds, "| fails", fails); print(re.sub(r"<[^>]+>", " ", bars + tab))
