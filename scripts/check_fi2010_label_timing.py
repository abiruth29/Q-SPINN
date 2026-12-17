import zipfile, io, numpy as np, json
z=zipfile.ZipFile(zipfile.ZipFile("data/reference/fi2010/BenchmarkDatasets.zip").open("published/BenchmarkDatasets/BenchmarkDatasets.zip"))
ns=[n for n in z.namelist() if n.endswith("CF_9.txt") and "Test" in n and "/NoAuction/" in n]; print(ns)
ld=lambda t:np.loadtxt(io.TextIOWrapper(z.open([n for n in ns if t.lower() in n.lower()][0]),encoding="utf-8"))
R=ld("DecPre"); Z=ld("zscore"); print(R.shape,Z.shape)
X=R.T; lab=X[:,144:149].astype(int)
print("label rows equal in raw DecPre vs raw zscore:", (R[144:]==Z[144:]).all() if 'Z' in dir() else "n/a")
L=json.load(open("data/reference/fi2010/segment_lengths_verified.json")); print(list(L)[:6])
mid=(X[:,0]+X[:,2])/2; n=len(mid)
jump=np.r_[True,np.abs(np.diff(mid)/mid[:-1])>.02]; seg=np.cumsum(jump); print("stocks found by price jump",seg.max(), np.bincount(seg)[1:])
# f86.. derivative vs raw price change
da=np.r_[X[1:,0]-X[:-1,0],np.nan]; pa=np.r_[np.nan,X[1:,0]-X[:-1,0]]; g=seg==1; g[:5]=False; g[-1]=False; g[np.where(np.diff(seg))[0]]=False
print("deriv f86 sign agrees w/ NEXT ask move:",round(np.mean(np.sign(X[g,86])==np.sign(da[g].round(6))),4)," w/ PAST:",round(np.mean(np.sign(X[g,86])==np.sign(pa[g].round(6))),4))
for j,k in enumerate((10,20,30,50,100)):
    h=k//10; best=[]
    for b in range(-12,3):                       # base row = t+b ; future = mean of next h rows after base
        for th in (0.002,0.0002,0.00002):
            t=np.arange(15,n-15); ok=seg[t-13]==seg[t+13]; t=t[ok]
            m0=mid[t+b]; mf=np.mean([mid[t+b+i] for i in range(1,h+1)],0); r=mf/m0-1
            p=np.where(r>=th,1,np.where(r<=-th,3,2)); best.append((round(float((p==lab[t,j]).mean()),4),b,th))
    print("k",k,"best (agreement, base row offset, threshold):",sorted(best,reverse=True)[:3]," as-documented base 0:",max(x for x in best if x[1]==0))
