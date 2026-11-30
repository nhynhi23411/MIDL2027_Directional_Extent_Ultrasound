"""Round-trip audit: reference mask -> 256x256 letterbox -> original grid, then re-measure the maximum Feret diameter.
Quantifies the error that the training grid alone imposes, and the effect of multi-component masks."""
import pickle, numpy as np, pandas as pd, cv2
from metrics import feret, largest_component
R = "../results/"; T = "../paper/tables/"; S = 256
rows = []
for ds in ("mmotu", "busi"):
    recs = [r for r in pickle.load(open(f"../prep/{ds}.pkl", "rb")) if r["split"] == "test" and r["orig_mask"].any()]
    for r in recs:
        ref = r["orig_mask"]; H, W = ref.shape; t, l, nh, nw = r["pad"]; d = feret(ref)
        n_cc = cv2.connectedComponents(ref.astype(np.uint8), connectivity=8)[0] - 1
        out = dict(dataset=ds, case_id=r["id"], group=r["group"], H=H, W=W, D=d, n_cc=n_cc)
        # (a) nearest-neighbour letterbox mask as used for training targets, mapped back like a prediction (bilinear on float, threshold 0.5)
        for name, interp in (("nearest", cv2.INTER_NEAREST), ("area", cv2.INTER_AREA)):
            sc = S / max(H, W); small = cv2.resize(ref.astype(np.float32), (nw, nh), interpolation=interp)
            back = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
            if not back.any(): out[f"D_{name}"] = 0.0; out[f"D_{name}_lc"] = 0.0; continue
            out[f"D_{name}"] = feret(back); out[f"D_{name}_lc"] = feret(largest_component(back))
        out["D_lc_ref"] = feret(largest_component(ref)) if n_cc > 1 else d
        rows.append(out)
df = pd.DataFrame(rows); df["ds"] = df.dataset.map({"mmotu": "MMOTU", "busi": "BUSI"})
for n in ("nearest", "area"):
    df[f"err_px_{n}"] = (df[f"D_{n}_lc"] - df.D).abs(); df[f"err_pct_{n}"] = 100 * df[f"err_px_{n}"] / df.D
df["err_px_cc"] = (df.D - df.D_lc_ref).abs(); df["err_pct_cc"] = 100 * df.err_px_cc / df.D
df["size"] = df.groupby("dataset").D.transform(lambda x: pd.qcut(x, 3, labels=["small", "medium", "large"]))
df.to_csv(R + "resize_audit_cases.csv", index=False)
BS = chr(92); L = []; summ = []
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
# multi-component references
M = []
for ds in ("MMOTU", "BUSI"):
    sub = df[df.ds == ds]; mc = sub[sub.n_cc > 1]
    M.append(f"{ds} & {len(sub)} & {len(mc)} & {100 * len(mc) / len(sub):.1f} & " + (f"{mc.err_px_cc.mean():.1f} & {mc.err_pct_cc.mean():.1f} & {mc.err_pct_cc.max():.1f}" if len(mc) else "-- & -- & --") + f" {BS}{BS}")
open(T + "multicomp.tex", "w").write("\n".join(M)); print("\n".join(M))
