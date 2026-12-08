p="E:/MIDL_2/overleaf_src/main_src.tex"; s=open(p,encoding="utf8").read()
a="Repository with code, grouped split manifests, annotation issue log, frozen hyperparameters, measurement protocol and per-case results:"
assert a in s
s=s.replace(a,"Repository (code, split manifests, issue log, hyperparameters, protocol, per-case results):",1); open(p,"w",encoding="utf8").write(s)
