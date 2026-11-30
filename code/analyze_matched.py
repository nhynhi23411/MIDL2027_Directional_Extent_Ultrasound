"""Matched-false-positive comparison on BUSI. Thresholds are chosen on the development split only: for each model family the target is the
lesion-free false-positive rate of Dice+BCE at threshold 0.5; every loss takes the smallest threshold whose development false-positive rate does not exceed it."""
import pandas as pd, numpy as np
R = "../results/"; T = "../paper/tables/"; rng = np.random.default_rng(5); BS = chr(92)
sw = pd.read_csv(R + "matched_sweep.csv"); sw["thr"] = sw.thr.round(2)
NAME = dict(dice_bce="Dice+BCE", boundary="+ Boundary", bbox="+ BBox extent", directional="+ Directional (v1)", directional2="+ Feret-aligned (v2)", dice_neg="Dice+BCE + neg.", directional3="+ Feret-aligned + neg. (v3)")
ORDER = list(NAME); MD = dict(unet="U-Net", dlv3p="DeepLabV3+")
def fp(df, split, thr): x = df[(df.split == split) & (df.pos == 0) & (df.thr == thr)]; return x.pred_any.mean()
def boot(dl, g, B=5000):
    q = pd.DataFrame(dict(d=dl, g=g)).groupby("g").d.agg(["sum", "count"]); s, c = q["sum"].values, q["count"].values; ix = rng.integers(0, len(s), (B, len(s)))
    return np.percentile(s[ix].sum(1) / c[ix].sum(1), [2.5, 97.5])
def choose(x, target):
    ths = sorted(x.thr.unique()); f = {t: fp(x, "dev", t) for t in ths}; feas = [t for t in ths if f[t] <= target + 1e-9]
    if feas: return min(feas, key=lambda t: (abs(t - 0.5), t)), True
    mn = min(f.values()); return max(t for t in ths if f[t] <= mn + 1e-9), False
rows = []; cases = {}
for m in MD:
    d = sw[sw.model == m]; targets = dict(ref=fp(d[d.loss == "dice_bce"], "dev", 0.5), strict=0.10)
    for l in ORDER:
        x = d[d.loss == l]
        for tag, t, ok in [("default", 0.5, True)] + [(k,) + choose(x, v) for k, v in targets.items()]:
            te = x[(x.split == "test") & (x.thr == t)]; neg = te[te.pos == 0]; pos = te[te.pos == 1]
            perseed = pos.groupby("seed").missed.sum().mean(); err = pos.groupby("case_id").rel_err.mean()
            rows.append(dict(model=m, loss=l, rule=tag, thr=t, feasible=ok, target=targets.get(tag, np.nan), dev_fp=100 * fp(x, "dev", t), test_fp=100 * neg.groupby("case_id").pred_any.mean().mean(), test_area=100 * neg.groupby("case_id").area.mean().mean(),
                             missed=perseed, rel_err=err.mean(), median=err.median()))
            cases[(m, l, tag)] = pos.groupby("case_id").agg(e=("rel_err", "mean"), g=("group", "first"))
R_ = pd.DataFrame(rows); R_.to_csv(R + "matched_summary.csv", index=False); print(R_.round(3).to_string(index=False))
P = []
for m in MD:
    for tag in ("default", "ref", "strict"):
        b_ = cases[(m, "dice_bce", tag)]
        for l in ORDER[1:]:
            a_ = cases[(m, l, tag)]; ix = a_.index.intersection(b_.index); dl = (a_.loc[ix].e - b_.loc[ix].e).values; lo, hi = boot(dl, a_.loc[ix].g.values)
            P.append(dict(model=m, loss=l, rule=tag, delta=dl.mean(), lo=lo, hi=hi))
P = pd.DataFrame(P); P.to_csv(R + "matched_paired.csv", index=False); print(P.round(3).to_string(index=False))
# LaTeX
for tag, fn in (("ref", "matched.tex"), ("strict", "matched_strict.tex")):
    L = []
    for m in MD:
        sub = R_[R_.model == m]
        for l in ORDER:
            d0 = sub[(sub.loss == l) & (sub.rule == "default")].iloc[0]; d1 = sub[(sub.loss == l) & (sub.rule == tag)].iloc[0]
            pp = P[(P.model == m) & (P.loss == l) & (P.rule == tag)]; ci = "--" if not len(pp) else f"{pp.iloc[0].delta:+.3f} [{pp.iloc[0].lo:+.3f}, {pp.iloc[0].hi:+.3f}]"
            thr = f"{d1.thr:.2f}" + ("" if d1.feasible else "$^{" + BS + "dagger}$")
            L.append((f"{BS}multirow{{7}}{{*}}{{{MD[m]}}}" if l == "dice_bce" else "") + f" & {NAME[l]} & {d0.test_fp:.0f} & {d0.missed:.1f} & {d0.rel_err:.3f} & {thr} & {d1.dev_fp:.0f} & {d1.test_fp:.0f} & {d1.missed:.1f} & {d1.rel_err:.3f} & {ci} {BS}{BS}")
        if m == "unet": L.append(BS + "midrule")
    open(T + fn, "w").write(chr(10).join(L))
