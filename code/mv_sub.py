import re
BS=chr(92)
p="E:/MIDL_2/overleaf_src/main_src.tex"; s=open(p,encoding="utf8").read()
pat=re.escape(BS+"begin{table}[ht]\n"+BS+"floatconts\n  {tab:subgroup}")+r".*?"+re.escape(BS+"end{table}\n\n")
m=re.search(pat,s,re.S); blk=m.group(0); s=s.replace(blk,"")
mark=BS+"section{Additional tables and figures}"+BS+"label{app:extra}\n"
s=s.replace(mark,mark+blk,1)
a=BS+"tableref{tab:subgroup}"; assert a in s
s=s.replace(a,"Appendix~"+BS+"ref{app:extra}, "+BS+"tableref{tab:subgroup}",1)
open(p,"w",encoding="utf8").write(s)
