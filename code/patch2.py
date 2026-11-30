s=open("modal_app.py",encoding="utf8").read()
a='''    for r_ in recs: r_["_y"] = float(np.log(feret(r_["orig_mask"]) / max(r_["shape"]))) if r_["orig_mask"].any() else 0.0'''
b='''    if isreg:
        for r_ in recs: r_["_y"] = float(np.log(feret(r_["orig_mask"]) / max(r_["shape"]))) if r_["orig_mask"].any() else 0.0'''
assert a in s; s=s.replace(a,b)
s=s.replace('''    elif stage == "reg":''','''    elif stage == "smoke2":
        add("busi", "reg", "regress", 0, 16, 0, ep=2); add("busi", "unet", "directional3", 4.0, 16, 0, ep=2); C[-1]["lam_n"] = 0.5; C[-1]["neg"] = True; C[-1]["sweep"] = True
    elif stage == "reg":''')
open("modal_app.py","w",encoding="utf8").write(s)
