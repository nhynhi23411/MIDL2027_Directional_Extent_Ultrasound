import re, subprocess, os, shutil, fitz
OUT="E:/MIDL_2/overleaf_midl2027"; BIN="C:/Users/pc/AppData/Local/Programs/MiKTeX/miktex/bin/x64/"
env=dict(os.environ); env["PATH"]=BIN+os.pathsep+env["PATH"]
base=open(OUT+"/main.tex",encoding="utf8").read()
def run(tex, name):
    d=f"E:/MIDL_2/tmp_{name}"; shutil.rmtree(d,ignore_errors=True); shutil.copytree(OUT,d)
    open(d+"/main.tex","w",encoding="utf8").write(tex)
    for _ in range(2): subprocess.run([BIN+"pdflatex.exe","-interaction=nonstopmode","main.tex"],cwd=d,capture_output=True,env=env)
    doc=fitz.open(d+"/main.pdf")
    for i,p in enumerate(doc):
        if "7. Conclusion" in p.get_text():
            y=[round(b[3]) for b in p.get_text("blocks") if b[3]<705][-1]; print(name,"conclusion page",i+1,"bottom",y); break
    shutil.rmtree(d,ignore_errors=True)
run(base.replace("[htbp]","[tbp]"),"tbp")
run(base.replace("[htbp]","[!tbp]"),"btbp")
run(base.replace("[htbp]","[ht]"),"ht")
