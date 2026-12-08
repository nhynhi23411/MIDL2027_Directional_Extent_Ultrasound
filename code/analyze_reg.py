"""Direct Feret regression baseline vs diameters read from predicted masks (same ResNet-34 backbone, splits and seeds; positives-only training)."""
import pandas as pd, numpy as np
R = "../results/"; T = "../paper/tables/"; rng = np.random.default_rng(7); BS = chr(92)
reg = pd.read_csv(R + "reg_per_case_results.csv"); fin = pd.read_csv(R + "final_per_case_results.csv")
aud = pd.read_csv(R + "resize_audit_cases.csv")[["dataset", "case_id", "size", "D"]]
M = {"regress": ("reg", "Direct regression"), ("unet", "dice_bce"): ("unet", "U-Net Dice+BCE"), ("unet", "directional"): ("unet", "U-Net + directional"),
     ("dlv3p", "dice_bce"): ("dlv3p", "DeepLabV3+ Dice+BCE"), ("dlv3p", "directional"): ("dlv3p", "DeepLabV3+ + directional")}
def prep(df, name):
    df = df[(df.split == "test") & (df.pos == 1)].copy(); df["px"] = (df.feret_lc - df.ref_feret).abs()
    a = df.groupby(["dataset", "case_id"]).agg(e=("rel_err", "mean"), px=("px", "mean"), g=("group", "first"), s=("signed", "mean"), g20=("rel_err", lambda v: (v >= .2).mean())).reset_index(); a["method"] = name; return a
parts = [prep(reg, "Direct regression")]
for mdl, loss, nm in (("unet", "dice_bce", "U-Net Dice+BCE"), ("unet", "directional", "U-Net + directional"), ("dlv3p", "dice_bce", "DeepLabV3+ Dice+BCE"), ("dlv3p", "directional", "DeepLabV3+ + directional")):
    parts.append(prep(fin[(fin.model == mdl) & (fin.loss == loss)], nm))
A = pd.concat(parts).merge(aud[["dataset", "case_id", "size"]], on=["dataset", "case_id"])
methods = ["Direct regression", "U-Net Dice+BCE", "U-Net + directional", "DeepLabV3+ Dice+BCE", "DeepLabV3+ + directional"]
def boot(dl, g, B=5000):
    q = pd.DataFrame(dict(d=dl, g=g)).groupby("g").d.agg(["sum", "count"]); s, c = q["sum"].values, q["count"].values; ix = rng.integers(0, len(s), (B, len(s)))
    return np.percentile(s[ix].sum(1) / c[ix].sum(1), [2.5, 97.5])
# main table
L = []; out = []
for ds, DS in (("mmotu", "MMOTU"), ("busi", "BUSI")):
    for k, m in enumerate(methods):
        x = A[(A.dataset == ds) & (A.method == m)]; row = dict(ds=DS, method=m, n=len(x), err=x.e.mean(), med=x.e.median(), ge20=100 * x.g20.mean(), px=x.px.mean(), bias=100 * x.s.mean())
        if m != "Direct regression":
            b = A[(A.dataset == ds) & (A.method == "Direct regression")].set_index("case_id"); a = x.set_index("case_id"); ix = a.index.intersection(b.index)
            dl = (b.loc[ix].e - a.loc[ix].e).values; lo, hi = boot(dl, a.loc[ix].g.values); row.update(d=dl.mean(), lo=lo, hi=hi)
        out.append(row)
        ci = "--" if m == "Direct regression" else f"{row['d']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]"
        L.append((f"{BS}multirow{{5}}{{*}}{{{DS}}}" if k == 0 else "") + f" & {m} & {row['err']:.3f} & {row['med']:.3f} & {row['ge20']:.1f} & {row['px']:.1f} & {row['bias']:+.1f} & {ci} {BS}{BS}")
    if ds == "mmotu": L.append(BS + "midrule")
open(T + "reg_main.tex", "w").write("\n".join(L)); O = pd.DataFrame(out); O.to_csv(R + "reg_summary.csv", index=False); print(O.round(3).to_string(index=False))
# per-size-group table: px and %
L = []; G = []
for ds, DS in (("mmotu", "MMOTU"), ("busi", "BUSI")):
    for k, m in enumerate(methods):
        cells = []
        for g in ("small", "medium", "large"):
            x = A[(A.dataset == ds) & (A.method == m) & (A["size"] == g)]; cells += [f"{x.px.mean():.1f}", f"{100 * x.e.mean():.1f}"]; G.append(dict(ds=DS, method=m, size=g, px=x.px.mean(), pct=100 * x.e.mean(), n=len(x)))
        L.append((f"{BS}multirow{{5}}{{*}}{{{DS}}}" if k == 0 else "") + f" & {m} & " + " & ".join(cells) + f" {BS}{BS}")
    if ds == "mmotu": L.append(BS + "midrule")
open(T + "reg_size.tex", "w").write("\n".join(L)); pd.DataFrame(G).to_csv(R + "reg_size.csv", index=False); print(pd.DataFrame(G).round(2).to_string(index=False))
