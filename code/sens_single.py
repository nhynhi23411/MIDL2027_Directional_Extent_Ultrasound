import pandas as pd, numpy as np, json
R="../results/"; rng=np.random.default_rng(9)
fin=pd.read_csv(R+"final_per_case_results.csv"); aud=pd.read_csv(R+"resize_audit_cases.csv")[["dataset","case_id","n_cc"]]
comp=json.load(open(R+"frozen_comparators.json"))
d=fin[(fin.split=="test")&(fin.pos==1)].merge(aud,on=["dataset","case_id"])
a=d.groupby(["dataset","model","loss","case_id"]).agg(e=("rel_err","mean"),g=("group","first"),n=("n_cc","first")).reset_index()
def boot(dl,g,B=5000):
    q=pd.DataFrame(dict(d=dl,g=g)).groupby("g").d.agg(["sum","count"]);s,c=q["sum"].values,q["count"].values;ix=rng.integers(0,len(s),(B,len(s)));return np.percentile(s[ix].sum(1)/c[ix].sum(1),[2.5,97.5])
for ds in ("mmotu","busi"):
    for m in ("unet","dlv3p"):
        c=comp[f"{ds}|{m}"]
        for lab,mask in (("all",lambda x:x.n>=1),("single",lambda x:x.n==1)):
            x=a[(a.dataset==ds)&(a.model==m)]; p=x[x.loss=="directional"].set_index("case_id"); q=x[x.loss==c].set_index("case_id"); p=p[mask(p)]; q=q.loc[p.index]
            dl=(p.e-q.e).values; lo,hi=boot(dl,p.g.values); print(ds,m,lab,len(p),"mean err dir %.3f comp %.3f delta %+.3f [%+.3f,%+.3f]"%(p.e.mean(),q.e.mean(),dl.mean(),lo,hi))
