import re, os, zipfile, subprocess, shutil, fitz
BS = chr(92)
d = "E:/MIDL_2/tmp_verify"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
zipfile.ZipFile("E:/MIDL_2/MIDL2027_Overleaf_FINAL.zip").extractall(d)
BIN = "C:/Users/pc/AppData/Local/Programs/MiKTeX/miktex/bin/x64/"; env = dict(os.environ); env["PATH"] = BIN + os.pathsep + "C:/Windows/System32" + os.pathsep + "C:/Windows"
for c in ([BIN + "pdflatex.exe", "-interaction=nonstopmode", "main.tex"], [BIN + "bibtex.exe", "main"], [BIN + "pdflatex.exe", "-interaction=nonstopmode", "main.tex"], [BIN + "pdflatex.exe", "-interaction=nonstopmode", "main.tex"]): subprocess.run(c, cwd=d, capture_output=True, text=True, env=env)
tex = open(d + "/main.tex", encoding="utf8").read(); lines = tex.split("\n")
log = open(d + "/main.log", encoding="utf8", errors="ignore").read()
for m in re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\) in paragraph at lines (\d+)--(\d+)", log):
    a = int(m.group(2)); print("overfull", m.group(1), "pt at", a, "->", lines[a - 1][:110])
print("forbidden font/spacing commands:", [w for w in ("small", "scriptsize", "footnotesize", "tiny", "resizebox", "linespread", "baselinestretch", "setlength", "vspace", "hspace", "scalebox", "fontsize") if re.search(re.escape(BS) + w + r"\b", tex)])
bib = open(d + "/refs.bib", encoding="utf8").read(); keys = re.findall(r"@\w+\{([\w:-]+),", bib)
used = set(x.strip() for m in re.findall(re.escape(BS) + r"cite\w*\{([^}]+)\}", tex) for x in m.split(","))
print("cited but not in bib:", sorted(used - set(keys)), "| in bib but uncited:", sorted(set(keys) - used))
labels = set(re.findall(re.escape(BS) + r"label\{([^}]+)\}", tex)); refs = set(re.findall(re.escape(BS) + r"(?:ref|tableref|figureref|equationref)\{([^}]+)\}", tex))
print("refs without label:", sorted(refs - labels), "| unreferenced labels:", sorted(l for l in labels - refs if not l.startswith("eq:")))
doc = fitz.open(d + "/main.pdf"); print("pages", len(doc))
for i, p in enumerate(doc):
    t = p.get_text()
    for k in ("7. Conclusion", "Ethics Statement", "References", "Appendix A"):
        if k in t: print(" page", i + 1, k)
print("figures present:", all(os.path.exists(d + "/" + f) for f in re.findall(r"\{(figures/[^}]+)\}", tex)))
print("main.tex bytes", len(tex), "| non-ascii:", sum(1 for ch in tex if ord(ch) > 127))
shutil.rmtree(d, ignore_errors=True)
