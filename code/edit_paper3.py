import re
BS = chr(92)
p = "E:/MIDL_2/paper/paper_src.tex"
s = open(p, encoding="utf8").read()
def rep(a, b):
    global s
    assert a in s, a[:80]
    s = s.replace(a, b, 1)
# a) related work compact
a = s.index(BS + "section{Related work}"); b = s.index(BS + "section{Method}")
rw = (BS + "section{Related work}\n\n" + BS + "paragraph{Losses and metrics.} Dice and cross-entropy objectives dominate medical segmentation " + BS + "citep{milletari2016vnet,isensee2021nnunet}, and large comparisons find that no single loss is uniformly best " + BS + "citep{ma2021loss}. Boundary-aware terms act on distance transforms " + BS + "citep{kervadec2019boundary}, Hausdorff surrogates penalise the largest boundary error " + BS + "citep{karimi2020hd} and topology-aware terms target connectivity " + BS + "citep{shit2021cldice}; none targets the extent of the lesion along a measurement axis, which is what a diameter reads, and our bounding-box penalty is the coarsest such control. Metric choice should follow the target of the task " + BS + "citep{maierhein2024metrics,reinke2024pitfalls}, and overlap metrics behave differently from distance metrics for small structures " + BS + "citep{taha2015metrics}; we therefore treat the diameter as the target and Dice as secondary.\n\n"
      + BS + "paragraph{Ultrasound segmentation and measurement.} Breast ultrasound segmentation has a long literature " + BS + "citep{xian2018bus}, and BUSI " + BS + "citep{aldhabyani2020busi} and the ovarian set MMOTU " + BS + "citep{zhao2022mmotu} are widely used with overlap metrics. Size enters clinical rules directly " + BS + "citep{timmerman2008iota,acr2013birads}, but diameter agreement derived from released masks is rarely reported alongside Dice, which is the gap studied here.\n\n")
s = s[:a] + rw + s[b:]
# b) move tab:main to the appendix supplement
pat = re.escape(BS + "begin{table}[htbp]\n" + BS + "floatconts\n  {tab:main}") + r".*?" + re.escape(BS + "end{table}\n\n")
m = re.search(pat, s, re.S); blk = m.group(0); s = s.replace(blk, "")
mark = BS + "section{Resize audit, size groups and matched operating points}" + BS + "label{app:resize}"
rep(mark, blk + mark)
rep(BS + "tableref{tab:main} shows Dice of", "Appendix~" + BS + "ref{app:resize}, " + BS + "tableref{tab:main} shows Dice of")
# c) pipeline width
rep("width=" + BS + "linewidth]{figures/pipeline.pdf}", "width=0.94" + BS + "linewidth]{figures/pipeline.pdf}")
open(p, "w", encoding="utf8").write(s)
