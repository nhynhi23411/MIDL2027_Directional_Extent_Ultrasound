p="E:/MIDL_2/overleaf_src/main_src.tex"; s=open(p,encoding="utf8").read()
a="Keeping all foreground instead of the largest component raised the BUSI error"
assert a in s
s=s.replace(a,"Keeping all foreground instead of the largest component raised the BUSI error (mean of the two models)",1)
open(p,"w",encoding="utf8").write(s)
