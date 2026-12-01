import re
BS=chr(92)
p="E:/MIDL_2/overleaf_src/main_src.tex"; s=open(p,encoding="utf8").read()
blocks=[]
for env,lab in (("figure","fig:qual"),("table","tab:resize"),("table","tab:multicomp"),("table","tab:v3")):
    pat=re.escape(BS+"begin{"+env+"}[htbp]\n"+BS+"floatconts\n  {"+lab+"}")+r".*?"+re.escape(BS+"end{"+env+"}\n\n")
    m=re.search(pat,s,re.S); blocks.append(m.group(0)); s=s.replace(m.group(0),"")
mark=BS+"section{Additional tables and figures}"+BS+"label{app:extra}\n"
assert mark in s
s=s.replace(mark,mark+"".join(blocks),1)
for lab,cmd in (("fig:qual","figureref"),("tab:resize","tableref"),("tab:multicomp","tableref"),("tab:v3","tableref")):
    s=s.replace(BS+cmd+"{"+lab+"}","Appendix~"+BS+"ref{app:extra}, "+BS+cmd+"{"+lab+"}")
open(p,"w",encoding="utf8").write(s)
