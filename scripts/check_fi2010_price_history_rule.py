import numpy as np, pandas as pd, itertools
from sklearn.metrics import f1_score, accuracy_score
from sklearn.tree import DecisionTreeClassifier as T
d=pd.read_parquet("data/reference/fi2010/fi2010_setup2.parquet")
def lagdata(q,k):
    seg=q.segment_id.values; mid=(q.feature_49 if 0 else q.feature_50).values.astype("f8"); n=len(q); t=np.arange(n)
    M=np.full((n,12),np.nan)            # mid at t-10..t+1
    for j,l in enumerate(range(-10,2)):
        a=t+l; ok=(a>=0)&(a<n); ok[ok]&=seg[a[ok]]==seg[t[ok]]; M[ok,j]=mid[a[ok]]
    return M,q[f"label_k{k}"].values
tr=d[d.partition=="train"]; te=d[d.partition!="train"].copy(); te["segment_id"]=te.partition.astype(str)+"_"+te.segment_id.astype(str)
for k in (10,20,30,50,100):
    r={}
    for nm,cols in (("past only (<=t)",range(0,11)),("past + next row",range(0,12))):
        out=[]
        (A,y),(B,z)=lagdata(tr,k),lagdata(te,k); cols=list(cols)
        ok=~np.isnan(A).any(1); ob=~np.isnan(B).any(1)
        f=lambda M:np.c_[[M[:,c]-M[:,10] for c in cols]+[M[:,max(0,11-j):11].mean(1)-M[:,10-j] for j in range(1,11)]+([M[:,12-j:12].mean(1)-M[:,11-j] for j in range(1,11)] if 11 in cols else [])].T
        m=T(max_depth=10,min_samples_leaf=100,class_weight="balanced",random_state=0).fit(f(A[ok]),y[ok]); p=m.predict(f(B[ob]))
        r[nm]=(round(f1_score(z[ob],p,average="macro"),3),round(accuracy_score(z[ob],p),3))
    print("k",k,r,flush=True)
