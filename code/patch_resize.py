s=open("resize_audit.py",encoding="utf8").read()
a=s.index("BS = chr(92); L = []; summ = []"); b=s.index("# multi-component references")
new='''BS = chr(92); L = []; summ = []
for ds in ("MMOTU", "BUSI"):
    sub = df[df.ds == ds]
    for g in ("small", "medium", "large", "all"):
        x = sub if g == "all" else sub[sub["size"] == g]; xs = x[x.n_cc == 1]
        summ.append(dict(ds=ds, size=g, n=len(x), Drange=f"{x.D.min():.0f}--{x.D.max():.0f}", med_px=x.err_px_nearest.median(), med_pct=x.err_pct_nearest.median(), px=x.err_px_nearest.mean(), pct=x.err_pct_nearest.mean(),
                         pct_single=xs.err_pct_nearest.mean(), px_single=xs.err_px_nearest.mean(), pct_area=x.err_pct_area.mean(), n_multi=int((x.n_cc > 1).sum())))
S_ = pd.DataFrame(summ); S_.to_csv(R + "resize_audit_summary.csv", index=False); print(S_.round(2).to_string(index=False))
for r in S_.itertuples():
    L.append((f"{BS}multirow{{4}}{{*}}{{{r.ds}}}" if r.size == "small" else "") + f" & {r.size} & {r.n} & {r.Drange} & {r.med_px:.2f} & {r.med_pct:.2f} & {r.px:.2f} & {r.pct:.2f} & {r.px_single:.2f} & {r.pct_single:.2f} {BS}{BS}")
    if r.size == "all" and r.ds == "MMOTU": L.append(BS + "midrule")
open(T + "resize.tex", "w").write(chr(10).join(L))
'''
s=s[:a]+new+s[b:]
s=s.replace('open(T + "multicomp.tex", "w").write("\n".join(M))','open(T + "multicomp.tex", "w").write(chr(10).join(M))')
open("resize_audit.py","w",encoding="utf8").write(s)
