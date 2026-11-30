BS = chr(92)
s = open("modal_app.py", encoding="utf8").read()
def rep(a, b, cnt=1):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b, cnt)
rep('''    seed = cfg["seed"]; torch.manual_seed(seed); np.random.seed(seed)''', '''    isreg = cfg["model"] == "reg"
    def feret_fast(m):
        m8 = np.pad(m.astype(np.uint8), 1); b = m8 - cv2.erode(m8, np.ones((3, 3), np.uint8)); return feret(b[1:-1, 1:-1] > 0)
    THR = np.round(np.arange(0.05, 0.951, 0.05), 2)
    seed = cfg["seed"]; torch.manual_seed(seed); np.random.seed(seed)''')
rep('''    aug = A.Compose([A.HorizontalFlip(), A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15,''', '''    for r_ in recs: r_["_y"] = float(np.log(feret(r_["orig_mask"]) / max(r_["shape"]))) if r_["orig_mask"].any() else 0.0
    aug = A.Compose([A.HorizontalFlip(), A.ShiftScaleRotate(shift_limit=0.05, scale_limit=(0.0 if isreg else 0.15),''')
rep('''            o = aug(image=train[i]["img"], mask=train[i]["mask"]); return torch.from_numpy(o["image"]).float()[None] / 255, torch.from_numpy(o["mask"]).float()[None]''',
'''            o = aug(image=train[i]["img"], mask=train[i]["mask"])
            if isreg: return torch.from_numpy(o["image"]).float()[None] / 255, torch.tensor(train[i]["_y"], dtype=torch.float32)
            return torch.from_numpy(o["image"]).float()[None] / 255, torch.from_numpy(o["mask"]).float()[None]''')
rep('''    net = (smp.Unet(**kw) if cfg["model"] == "unet" else smp.DeepLabV3Plus(**kw)).to(dev)''', '''    if isreg:
        from segmentation_models_pytorch.encoders import get_encoder
        class RegNet(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.enc = get_encoder("resnet34", in_channels=3, depth=5, weights="imagenet"); s.head = torch.nn.Linear(512, 1)
            def forward(s, x): return s.head(s.enc(x)[-1].mean((2, 3)))[:, 0]
        net = RegNet().to(dev); net.head.bias.data.fill_(float(np.mean([r_["_y"] for r_ in train])))
    else: net = (smp.Unet(**kw) if cfg["model"] == "unet" else smp.DeepLabV3Plus(**kw)).to(dev)''')
rep('''            loss = crit(lg.float(), y); opt.zero_grad''', '''            loss = F.smooth_l1_loss(lg.float(), y, beta=0.1) if isreg else crit(lg.float(), y); opt.zero_grad''')
rep('''    import pickle, time, numpy as np''', '''    import pickle, time, torch.nn.functional as F, numpy as np''')
rep('''    net.eval(); rows = []; probs = {}
    for r in recs:
        if r["split"] not in ("dev", "test"): continue
''', '''    net.eval(); rows = []; probs = {}; sweep = []
    for r in recs:
        if r["split"] not in ("dev", "test"): continue
        if isreg:
            if not r["orig_mask"].any(): continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): z = float(fwd(torch.from_numpy(r["img"]).float()[None, None].to(dev) / 255).float()[0])
            H, W = r["shape"]; dh = float(np.exp(z) * max(H, W)); d = feret(r["orig_mask"])
            rows.append(dict(dataset=cfg["dataset"], model="reg", loss="regress", lam=0, lam_n=0.0, K=0, seed=seed, split=r["split"], case_id=r["id"], group=r["group"], cls=r["cls"], pos=1, h=H, w=W,
                             ref_feret=d, feret_lc=dh, rel_err=abs(dh - d) / d, signed=(dh - d) / d, missed=0)); continue
''')
rep('''        rows.append(row)
    df = pd.DataFrame(rows)''', '''        rows.append(row)
        if cfg.get("sweep"):
            for thr in THR:
                pt = p > thr; ap = bool(pt.any())
                sr = dict(dataset=cfg["dataset"], model=cfg["model"], loss=cfg["loss"], seed=seed, case_id=r["id"], group=r["group"], split=r["split"], pos=int(ref.any()), thr=float(thr), pred_any=int(ap), area=float(pt.mean()))
                if ref.any():
                    lct = largest_component(pt) if ap else pt
                    sr.update(rel_err=abs(feret_fast(lct) - d) / d if ap else 1.0, missed=int(not ap))
                sweep.append(sr)
    df = pd.DataFrame(rows)''')
rep('''return dict(cfg=cfg, secs=time.time() - t0, rows=rows, probs=probs)''', '''return dict(cfg=cfg, secs=time.time() - t0, rows=rows, probs=probs, sweep=sweep)''')
rep('''    elif stage == "ablation":''', '''    elif stage == "reg":
        for ds in ("mmotu", "busi"):
            for seed in (0, 1, 2): add(ds, "reg", "regress", 0, 16, seed)
    elif stage == "matched":
        B = json.load(open("E:/MIDL_2/results/best_hparams_v2.json"))["busi"]
        for m in ("unet", "dlv3p"):
            for seed in (0, 1, 2):
                for loss in ("dice_bce", "boundary", "bbox", "directional", "directional2", "dice_neg", "directional3"):
                    lam = {"dice_bce": 0, "dice_neg": 0, "directional3": 4.0}.get(loss, None); lam = B[loss] if lam is None else lam
                    add("busi", m, loss, lam, 2 if loss == "bbox" else 16, seed)
                    if loss in ("dice_neg", "directional3"): C[-1]["lam_n"] = 0.5
        for c in C: c["neg"] = True; c["sweep"] = True
    elif stage == "ablation":''')
rep('''    out = []
    calls = [run.spawn(c) for c in C]
    for c, call in zip(C, calls):
        res = call.get(); out += res["rows"]; print("DONE", res["cfg"]["tag"], round(res["secs"]), flush=True)
        pd.DataFrame(out).to_csv(f"E:/MIDL_2/results/{stage}_per_case_results.csv", index=False)''', '''    out = []; sw = []
    calls = [run.spawn(c) for c in C]
    for c, call in zip(C, calls):
        res = call.get(); out += res["rows"]; sw += res.get("sweep", []); print("DONE", res["cfg"]["tag"], round(res["secs"]), flush=True)
        pd.DataFrame(out).to_csv(f"E:/MIDL_2/results/{stage}_per_case_results.csv", index=False)
        if sw: pd.DataFrame(sw).to_csv(f"E:/MIDL_2/results/{stage}_sweep.csv", index=False)''')
open("modal_app.py", "w", encoding="utf8").write(s)
