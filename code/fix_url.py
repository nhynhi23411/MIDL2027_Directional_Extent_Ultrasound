BS=chr(92)
p="E:/MIDL_2/overleaf_src/main_src.tex"; s=open(p,encoding="utf8").read()
a=BS+BS+BS+"url{https://github.com/nhynhi23411/MIDL2027_Directional_Extent_Ultrasound}"
assert a in s
b=BS+BS+BS+"href{https://github.com/nhynhi23411/MIDL2027_Directional_Extent_Ultrasound}{github.com/nhynhi23411/MIDL2027"+BS+"_Directional"+BS+"_Extent"+BS+"_Ultrasound}"
s=s.replace(a,b,1); open(p,"w",encoding="utf8").write(s)
