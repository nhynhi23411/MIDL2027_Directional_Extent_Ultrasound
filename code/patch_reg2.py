BS=chr(92)
s=open("analyze_reg.py",encoding="utf8").read()
a='s=("signed", "mean")).reset_index()'
assert a in s
s=s.replace(a,'s=("signed", "mean"), ge=("rel_err", lambda v: (v >= .2).mean())).reset_index()',1)
b='ge20=100 * (x.e >= .2).mean()'
assert b in s
s=s.replace(b,'ge20=100 * x.ge.mean()',1)
open("analyze_reg.py","w",encoding="utf8").write(s)
t=open("../overleaf_src/main_src.tex",encoding="utf8").read()
old="and $28.6"+BS+"%$ of lesions with error $"+BS+"ge20"+BS+"%$ against $19.8$--$21.5"+BS+"%$"
assert old in t
t=t.replace(old,"and $29.4"+BS+"%$ of lesions with error $"+BS+"ge20"+BS+"%$ against $19.6$--$21.5"+BS+"%$")
old2="percentage of images with error $"+BS+"ge0.2$; Dice"
assert old2 in t
t=t.replace(old2,"percentage of lesions with error $"+BS+"ge0.2$ (mean over seeds); Dice",1)
open("../overleaf_src/main_src.tex","w",encoding="utf8").write(t)
