"""Operation counts and energy ratios for the 40-feature, future-only-label models (paper Table IV). CPU only.
Run from a checkout of review12-routing-latency (it holds futurelabels_f40/):  python <path>/op_counts_f40.py
"""
import os,sys,json,statistics as st,math
os.environ["QSPINN_N_FEATURES"]="40"
sys.path.insert(0,"experiments")
import torch, op_counts as O
M=O.load("B"); m=M.QSPINN().eval()
n=lambda ps: sum(p.numel() for p in ps)
g=m.gate
print("cheap params (no gate head)",n(g.lif1.parameters())+n(g.lif2.parameters())+n(g.cheap_head.parameters()),"gate head",n(g.gate_head.parameters()))
print("heavy params",n(m.amp.parameters())+n(m.ham.parameters())+n(m.head.parameters()))
T,F=20,40
x=torch.randn(1,T,F)
with torch.no_grad(): hf=O.flops(lambda:m.heavy_infer(x))
heavy=hf/2+(8+4)*4*8**3
layers=[(2*F,64),(64,64),(64,4)]
dense=T*sum(i*o for i,o in layers)
print("heavy MACs",heavy,"cheap dense MACs",dense,"ratio",heavy/dense,"heavy uJ",heavy*4.6e-6)
D="experiments/exp_B_hybrid_fi2010/futurelabels_f40/"; out={}
def ci(v):
    mu=st.mean(v); h=2.776445*st.stdev(v)/math.sqrt(5); return [round(mu,4),round(mu-h,4),round(mu+h,4)]
for k in (10,20,50):
    e=[];R={10:[],20:[],30:[]};rates=[]
    for s in range(5):
        d=json.load(open(D+f"seed_study_k{k}_s{s}.json")); r=d["test_spike_rates"]; r=[r["encoder_input"],r["lif1"],r["lif2"]]; rates.append(r)
        syn=T*sum(a*i*o for a,(i,o) in zip(r,layers)); c=syn*.9e-12+T*128*4.6e-12; e.append(c*1e9)
        vd={round(q["target_fraction"]*100):q["routed"] for q in d["routers"]["confidence_cascade"]["vs_dense_heavy"]}
        for t in R: R[t].append(c/(heavy*4.6e-12)+vd[t])
    out[k]=dict(cheap_nJ=ci(e),ratio={t:ci(v) for t,v in R.items()},rates=[round(st.mean(c),4) for c in zip(*rates)])
    print(k,out[k])
