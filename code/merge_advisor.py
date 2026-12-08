"""Merge the advisor's Overleaf edits (Version 58) into the source of truth main_src.tex."""
import re
BS = chr(92)
rd = lambda p: open(p, encoding="utf8", errors="replace", newline="").read().replace("\r\n", "\n")
adv = rd("E:/MIDL_2/advisor_v58/main.tex"); p = "E:/MIDL_2/overleaf_src/main_src.tex"; s = rd(p)
# 1. title + authors: take the advisor's block verbatim (from \title to the line before \begin{document})
a1 = adv.index(BS + "title["); a2 = adv.index(BS + "begin{document}"); b1 = s.index(BS + "title["); b2 = s.index(BS + "begin{document}")
s = s[:b1] + adv[a1:a2] + s[b2:]
# 2. proposition titles with a colon
for t in ("Soft supports", "Extent, not position", "Direction discretisation", "Widths to diameter; dilution", "Soft maximum", "Uniform output", "Overlap does not control diameter"):
    pass
tm = open("E:/MIDL_2/paper/theory_main.tex", encoding="utf8").read()
adv_titles = re.findall(re.escape(BS) + r"begin\{proposition\}\[([^\]]+)\]", adv)
print("advisor proposition titles:", adv_titles)
# 3. conclusion
c1 = adv.index(BS + "section{Conclusion}"); c2 = adv.index(BS + "clearpage", c1); concl = adv[c1:c2].replace("variants\ufffd advantage in missed lesions", "the advantage of the extent variants in missed lesions")
d1 = s.index(BS + "section{Conclusion}"); d2 = s.index(BS + "clearpage", d1); s = s[:d1] + concl + s[d2:]
# 4. acknowledgements
m = re.search(re.escape(BS) + r"midlacknowledgments\{.*?\}\n", adv, re.S); n = re.search(re.escape(BS) + r"midlacknowledgments\{.*?\}\n", s, re.S); s = s.replace(n.group(0), m.group(0), 1)
open(p, "w", encoding="utf8").write(s)
# theory file used by the build: colons in proposition titles
th = open("E:/MIDL_2/paper/theory_main.tex", encoding="utf8").read()
for t in adv_titles:
    base = t.rstrip(":")
    th = th.replace(BS + "begin{proposition}[" + base + "]", BS + "begin{proposition}[" + t + "]")
open("E:/MIDL_2/paper/theory_main.tex", "w", encoding="utf8").write(th)
print("merged")
