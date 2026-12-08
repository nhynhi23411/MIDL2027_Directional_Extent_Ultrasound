"""Build the clean Overleaf folder for the MIDL 2027 submission (Clinical Translation & Validation track)."""
import os, re, shutil, subprocess, sys, zipfile
sys.path.insert(0, "E:/MIDL_2/code")
from tables_compact import tables
SRC = "E:/MIDL_2/overleaf_src"; OUT = "E:/MIDL_2/overleaf_midl2027"; PAP = "E:/MIDL_2/paper"
os.makedirs(OUT + "/figures", exist_ok=True)
s = open(SRC + "/main_src.tex", encoding="utf8").read()
s = s.replace("@@THEORY@@", open(PAP + "/theory_main.tex", encoding="utf8").read().strip())
s = s.replace("@@PROOFS@@", open(PAP + "/proofs.tex", encoding="utf8").read().strip())
for k, v in tables().items(): s = s.replace(f"@@{k}@@", v)
left = re.findall(r"@@\w+@@", s); assert not left, left
open(OUT + "/main.tex", "w", encoding="utf8").write(s)
shutil.copy("E:/MIDL_2/template/midl.cls", OUT + "/midl.cls"); shutil.copy(PAP + "/refs.bib", OUT + "/refs.bib")
for f in ("pipeline", "forest", "qualitative", "overlap_vs_measurement", "paired_errors"): shutil.copy(f"{PAP}/figures/{f}.pdf", f"{OUT}/figures/{f}.pdf")
BIN = "C:/Users/pc/AppData/Local/Programs/MiKTeX/miktex/bin/x64/"; env = dict(os.environ); env["PATH"] = BIN + os.pathsep + "C:/Windows/System32" + os.pathsep + "C:/Windows"
for cmd in ([BIN + "pdflatex.exe", "-interaction=nonstopmode", "main.tex"], [BIN + "bibtex.exe", "main"], [BIN + "pdflatex.exe", "-interaction=nonstopmode", "main.tex"], [BIN + "pdflatex.exe", "-interaction=nonstopmode", "main.tex"]):
    subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, env=env)
log = open(OUT + "/main.log", encoding="utf8", errors="ignore").read()
print("errors:", log.count("\n!"), "| undefined:", log.count("undefined"), "|", [l for l in log.split("\n") if "Output written" in l])
print("overfull >10pt:", [l[:70] for l in log.split("\n") if l.startswith("Overfull \\hbox") and float(re.search(r"\(([\d.]+)pt", l).group(1)) > 10])
import fitz
d = fitz.open(OUT + "/main.pdf"); print("pages:", len(d))
for i, p in enumerate(d):
    t = p.get_text()
    for k in ("7. Conclusion", "Ethics Statement", "References", "Appendix A"):
        if k in t: print(i + 1, k)
shutil.copy(OUT + "/main.pdf", "E:/MIDL_2/MIDL2027_submission_preview.pdf")
