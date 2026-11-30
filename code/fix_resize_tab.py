BS=chr(92)
p="E:/MIDL_2/paper/paper_src.tex"; s=open(p,encoding="utf8").read()
a=BS+"begin{tabular}{lllllllll}\n  "+BS+"toprule\n  Data & Size & $n$ & $D$ range & Med."+BS+" px & Med."+BS+" "+BS+"% & Mean px & Mean "+BS+"% & Single px / "+BS+"%"+BS+BS
assert a in s
b=BS+"begin{tabular}{llllllllll}\n  "+BS+"toprule\n  Data & Size & $n$ & $D$ range & Med."+BS+" px & Med."+BS+" "+BS+"% & Mean px & Mean "+BS+"% & Single px & Single "+BS+"%"+BS+BS
s=s.replace(a,b); open(p,"w",encoding="utf8").write(s)
