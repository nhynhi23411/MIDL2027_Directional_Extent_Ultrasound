"""Generate compact LaTeX table bodies (default font size; no scaling) for the Overleaf submission folder."""
import pandas as pd, numpy as np
BS = chr(92); R = "E:/MIDL_2/results/"
def mr(n, txt): return BS + "multirow{" + str(n) + "}{*}{" + txt + "}"
def end(): return " " + BS + BS
def ci(d, lo, hi): return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
SHORT = {"+ Directional (ours)": "+ Directional", "+ BBox extent": "+ BBox", "Dice+BCE": "Dice+BCE", "+ Boundary": "+ Boundary", "+ BBox extent": "+ BBox", "+ Directional (v1)": "+ Directional", "+ Feret-aligned (v2)": "+ Feret (v2)"}
def tables():
    T = {}
    # first study
    m = pd.read_csv(R + "main_results.csv"); L = []
    for ds in ("MMOTU", "BUSI"):
        sub = m[m.dataset == ds]
        for mod in ("U-Net", "DeepLabV3+"):
            x = sub[sub.model == mod]
            for k, r in enumerate(x.itertuples()):
                L.append((mr(8, ds) if (mod == "U-Net" and k == 0) else "") + " & " + (mr(4, mod) if k == 0 else "") + f" & {SHORT[r.loss]} & {r.mean:.3f} & {r.ge20:.1f} & {r.dice:.1f} & {int(r.missed)}" + end())
            L.append(BS + "midrule" if not (ds == "BUSI" and mod == "DeepLabV3+") else "")
    T["main1"] = "\n".join(l for l in L if l)
    L = []
    for ds in ("MMOTU", "BUSI"):
        for mod in ("U-Net", "DeepLabV3+"):
            x = m[(m.dataset == ds) & (m.model == mod)]
            for k, r in enumerate(x.itertuples()):
                L.append((mr(8, ds) if (mod == "U-Net" and k == 0) else "") + " & " + (mr(4, mod) if k == 0 else "") + f" & {SHORT[r.loss]} & {r.median:.3f} & {r.bias:+.1f} & {r.bf1:.1f} & {r.seed_sd:.3f}" + end())
            L.append(BS + "midrule" if not (ds == "BUSI" and mod == "DeepLabV3+") else "")
    T["main1_extra"] = "\n".join(l for l in L if l)
    p = pd.read_csv(R + "paired_improvement.csv"); L = []
    for r in p.itertuples(): L.append(f"{r.dataset} & {r.model} & {SHORT.get(r.comparator, r.comparator)} & {ci(r.delta_relerr, r.lo, r.hi)} & {r.frac_improved:.0f}" + end())
    T["paired1"] = "\n".join(L)
    # subgroup by BUSI class (first study)
    fin = pd.read_csv(R + "final_per_case_results.csv"); d = fin[(fin.split == "test") & (fin.pos == 1) & (fin.dataset == "busi")]
    a = d.groupby(["model", "loss", "cls", "case_id"]).agg(e=("rel_err", "mean")).reset_index(); L = []
    nm = {"dice_bce": "Dice+BCE", "boundary": "+ Boundary", "bbox": "+ BBox", "directional": "+ Directional"}
    for mod, mn in (("unet", "U-Net"), ("dlv3p", "DeepLabV3+")):
        for k, l in enumerate(nm):
            x = a[(a.model == mod) & (a.loss == l)]; b = x[x.cls == "benign"].e; g = x[x.cls == "malignant"].e
            L.append((mr(4, mn) if k == 0 else "") + f" & {nm[l]} & {b.mean():.3f} & {100 * (b >= .2).mean():.0f} & {g.mean():.3f} & {100 * (g >= .2).mean():.0f}" + end())
        if mod == "unet": L.append(BS + "midrule")
    T["subgroup"] = "\n".join(L)
    # v2 tables
    m2 = pd.read_csv(R + "main_results_v2.csv"); L = []
    N2 = dict(SHORT); N2["+ Feret-aligned (v2)"] = "+ Feret (v2)"
    for ds in ("MMOTU", "BUSI"):
        for mod in ("U-Net", "DeepLabV3+"):
            x = m2[(m2.dataset == ds) & (m2.model == mod)]
            for k, r in enumerate(x.itertuples()):
                L.append((mr(10, ds) if (mod == "U-Net" and k == 0) else "") + " & " + (mr(5, mod) if k == 0 else "") + f" & {N2[r.loss]} & {r.mean:.3f} & {r.ge20:.1f} & {r.dice:.1f} & {int(r.missed)}" + end())
            L.append(BS + "midrule" if not (ds == "BUSI" and mod == "DeepLabV3+") else "")
    T["main2"] = "\n".join(l for l in L if l)
    p2 = pd.read_csv(R + "paired_v2.csv")
    T["paired2"] = "\n".join(f"{r.dataset} & {r.model} & {N2.get(r.new, r.new)} & {N2.get(r.comparator, r.comparator)} & {ci(r.delta, r.lo, r.hi)}" + end() for r in p2.itertuples())
    # v3 (BUSI)
    d3 = pd.concat([pd.read_csv(R + "v2final_per_case_results.csv"), pd.read_csv(R + "v3final_per_case_results.csv")]); d3 = d3[(d3.dataset == "busi") & (d3.split == "test")]
    nm3 = {"dice_bce": "Dice+BCE", "directional2": "+ Feret (v2)", "dice_neg": "Dice+BCE + penalty", "directional3": "+ Feret + penalty (v3)"}; L = []
    for mod, mn in (("unet", "U-Net"), ("dlv3p", "DeepLabV3+")):
        for k, l in enumerate(nm3):
            x = d3[(d3.model == mod) & (d3.loss == l)]; P = x[x.pos == 1]; N = x[x.pos == 0]
            a = P.groupby("case_id").agg(e=("rel_err", "mean"), dc=("dice", "mean"))
            L.append((mr(4, mn) if k == 0 else "") + f" & {nm3[l]} & {a.e.mean():.3f} & {100 * (a.e >= .2).mean():.1f} & {100 * a.dc.mean():.1f} & {P.groupby('seed').missed.sum().mean():.0f} & {100 * N.groupby('case_id').pred_any.mean().mean():.0f}" + end())
        if mod == "unet": L.append(BS + "midrule")
    T["v3"] = "\n".join(L)
    # regression
    rs = pd.read_csv(R + "reg_summary.csv"); SM = {"Direct regression": "Regression", "U-Net Dice+BCE": "U-Net Dice+BCE", "U-Net + directional": "U-Net directional", "DeepLabV3+ Dice+BCE": "DLv3+ Dice+BCE", "DeepLabV3+ + directional": "DLv3+ directional"}; L = []
    for ds in ("MMOTU", "BUSI"):
        x = rs[rs.ds == ds]
        for k, r in enumerate(x.itertuples()):
            c = "--" if r.method == "Direct regression" else ci(r.d, r.lo, r.hi)
            L.append((mr(5, ds) if k == 0 else "") + f" & {SM[r.method]} & {r.err:.3f} & {r.ge20:.1f} & {r.px:.1f} & {c}" + end())
        if ds == "MMOTU": L.append(BS + "midrule")
    T["reg_main"] = "\n".join(L)
    rz = pd.read_csv(R + "reg_size.csv"); L = []
    for ds in ("MMOTU", "BUSI"):
        for k, mth in enumerate(SM):
            x = rz[(rz.ds == ds) & (rz.method == mth)].set_index("size")
            L.append((mr(5, ds) if k == 0 else "") + f" & {SM[mth]} & {x.loc['small'].pct:.1f} & {x.loc['medium'].pct:.1f} & {x.loc['large'].pct:.1f} & {x.loc['large'].px:.1f}" + end())
        if ds == "MMOTU": L.append(BS + "midrule")
    T["reg_size"] = "\n".join(L)
    # resize
    s = pd.read_csv(R + "resize_audit_summary.csv"); L = []
    for ds in ("MMOTU", "BUSI"):
        for k, r in enumerate(s[s.ds == ds].itertuples()):
            L.append((mr(4, ds) if k == 0 else "") + f" & {r.size} & {r.n} & {r.med_px:.1f} & {r.med_pct:.2f} & {r.pct:.2f} & {r.pct_single:.2f}" + end())
        if ds == "MMOTU": L.append(BS + "midrule")
    T["resize"] = "\n".join(L)
    c = pd.read_csv(R + "resize_audit_cases.csv"); L = []
    for ds, DS in (("mmotu", "MMOTU"), ("busi", "BUSI")):
        x = c[c.dataset == ds]; mc = x[x.n_cc > 1]
        L.append(f"{DS} & {len(x)} & {len(mc)} & {100 * len(mc) / len(x):.1f} & {mc.err_px_cc.mean():.0f} & {mc.err_pct_cc.mean():.1f} & {mc.err_pct_cc.max():.1f}" + end())
    T["multicomp"] = "\n".join(L)
    # matched
    ms = pd.read_csv(R + "matched_summary.csv"); mp = pd.read_csv(R + "matched_paired.csv")
    NM = {"dice_bce": "Dice+BCE", "boundary": "+ Boundary", "bbox": "+ BBox", "directional": "+ Directional", "directional2": "+ Feret (v2)", "dice_neg": "Dice+penalty", "directional3": "v3"}
    for tag, key in (("ref", "matched_ref"), ("strict", "matched_strict")):
        L = []
        for mod, mn in (("unet", "U-Net"), ("dlv3p", "DeepLabV3+")):
            for k, l in enumerate(NM):
                d0 = ms[(ms.model == mod) & (ms.loss == l) & (ms.rule == "default")].iloc[0]; d1 = ms[(ms.model == mod) & (ms.loss == l) & (ms.rule == tag)].iloc[0]
                th = f"{d1.thr:.2f}" + ("" if d1.feasible else "$^{" + BS + "dagger}$")
                L.append((mr(7, mn) if k == 0 else "") + f" & {NM[l]} & {d0.test_fp:.0f} & {d0.missed:.1f} & {th} & {d1.test_fp:.0f} & {d1.missed:.1f} & {d1.rel_err:.3f}" + end())
            if mod == "unet": L.append(BS + "midrule")
        T[key] = "\n".join(L)
    L = []
    for mod, mn in (("unet", "U-Net"), ("dlv3p", "DeepLabV3+")):
        for k, l in enumerate(list(NM)[1:]):
            a = mp[(mp.model == mod) & (mp.loss == l) & (mp.rule == "ref")].iloc[0]; b = mp[(mp.model == mod) & (mp.loss == l) & (mp.rule == "strict")].iloc[0]
            L.append((mr(6, mn) if k == 0 else "") + f" & {NM[l]} & {ci(a.delta, a.lo, a.hi)} & {ci(b.delta, b.lo, b.hi)}" + end())
        if mod == "unet": L.append(BS + "midrule")
    T["matched_ci"] = "\n".join(L)
    T["busi_neg"] = open("E:/MIDL_2/paper/tables/busi_neg.tex").read().strip()
    T["ablK"] = open("E:/MIDL_2/paper/tables/ablK.tex").read().strip()
    return T
if __name__ == "__main__":
    for k, v in tables().items(): print("==", k); print(v[:400])
