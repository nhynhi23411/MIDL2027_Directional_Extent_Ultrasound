import re
BS = chr(92)
p = "E:/MIDL_2/overleaf_src/main_src.tex"
s = open(p, encoding="utf8").read()
def rep(a, b):
    global s
    assert a in s, a[:80]
    s = s.replace(a, b, 1)
def between(a, b, new):
    global s
    i = s.index(a); j = s.index(b, i); s = s[:i] + new + s[j:]
# shorter abstract
between(BS + "begin{abstract}\n", BS + "end{abstract}", BS + "begin{abstract}\n" + r'''Segmentation models are trained and ranked by overlap, yet the lesion diameter is what is read off the mask. We ask whether a measurement-preserving training term, a \emph{directional extent loss} that compares differentiable upper and lower supports of the predicted and reference masks along $K$ directions, improves agreement with the maximum Feret diameter of released reference masks. We compare it with Dice+BCE, a boundary loss and a bounding-box extent penalty on two public ultrasound datasets (MMOTU, ovarian; BUSI, breast), two model families and three matched seeds, with cluster-grouped splits and a frozen measurement protocol. Overlap and diameter error are loosely coupled: Dice of 74--83\% coexists with a relative diameter error of at least 20\% in 19--29\% of test lesions. The directional loss gave \emph{no statistically supported improvement} over the strongest comparator frozen on development data (paired differences $-0.008$ to $+0.006$, all 95\% cluster-bootstrap intervals including zero) and inflated foreground on lesion-free images; two post-hoc revisions did not help, and one was significantly worse on MMOTU. A ResNet-34 regressing the diameter directly is no better than reading it from a mask, the $256\times256$ training grid costs a median 0.3\% of diameter whereas multi-component references disagree with their own largest component by 21--32\%, and at matched false-positive rates the extent losses lose their advantage in missed lesions. We report a bounded negative result, grounded in seven proved properties of the loss, with the audit, protocol and per-case outputs; agreement is with annotation-derived geometry, not clinical calipers.
''')
# contributions shorter
between(BS + "paragraph{Contributions.}", BS + "begin{figure}[htbp]", BS + r'''paragraph{Contributions.} (i) A differentiable directional extent loss with seven properties proved and checked numerically. (ii) A controlled comparison on MMOTU \citep{zhao2022mmotu} and BUSI \citep{aldhabyani2020busi} with two model families, a data audit and grouped splits. (iii) A bounded negative result with two post-hoc repairs and four controls. Only agreement with annotation-derived geometry is evaluated; clinical calipers, 3D size and management effects are out of scope.

''')
# move paired table to appendix
pat = re.escape(BS + "begin{table}[htbp]\n" + BS + "floatconts\n  {tab:paired}") + r".*?" + re.escape(BS + "end{table}\n\n")
m = re.search(pat, s, re.S); blk = m.group(0); s = s.replace(m.group(0), "")
mark = BS + "section{Additional tables and figures}" + BS + "label{app:extra}\n"
s = s.replace(mark, mark + blk, 1)
rep("(" + BS + "tableref{tab:paired})", "(Appendix~" + BS + "ref{app:extra}, " + BS + "tableref{tab:paired})")
# figure widths
rep("width=0.8" + BS + "linewidth]{figures/overlap", "width=0.62" + BS + "linewidth]{figures/overlap")
rep("width=0.8" + BS + "linewidth]{figures/forest", "width=0.66" + BS + "linewidth]{figures/forest")
# practice + limitations shorter
between(BS + "paragraph{What this changes for practice.}", BS + "paragraph{Limitations.}", BS + r'''paragraph{What this changes for practice.} Report diameter error next to overlap (Dice of 74--83\% was compatible with at least 20\% error in up to 29\% of lesions); compare methods at matched false-positive rates, because a default threshold can hide an operating-point difference; and state how multi-component references are measured, because they set an error floor of about 20--30\% for a few percent of lesions.

''')
between(BS + "paragraph{Limitations.}", BS + "section{Conclusion}", BS + r'''paragraph{Limitations.} (1) Reference diameters come from released masks, not clinician calipers. (2) All testing is internal; the MMOTU test set had prior exposure, and neither source has patient identifiers, so leakage control rests on near-duplicate clustering. (3) BUSI multi-mask images are merged by union, and the reference diameter is measured over all foreground whereas predictions use the largest component, an error floor for the 1.5\% (MMOTU) and 6.8\% (BUSI) multi-component references, whose exclusion changes no conclusion. (4) Tuning used a small grid, one seed and the U-Net only; results are in pixels since spacing is unavailable. (5) No external breast or cross-anatomy test was run, and only two model families and one encoder were used. (6) v2, v3, the regression baseline and the matched-threshold control were decided after test results were seen and are exploratory. (7) The matched-FP control rests on 11 lesion-free development images and covers BUSI only; the regression baseline uses one backbone without mask supervision. (8) The qualitative figure is a re-run of one configuration with cases selected by error difference.

''')
open(p, "w", encoding="utf8").write(s)
