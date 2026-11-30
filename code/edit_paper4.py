import re
BS = chr(92)
p = "E:/MIDL_2/paper/paper_src.tex"
s = open(p, encoding="utf8").read()
def rep(a, b):
    global s
    assert a in s, a[:80]
    s = s.replace(a, b, 1)
def between(a, b, new):
    global s
    i = s.index(a); j = s.index(b); s = s[:i] + new + s[j:]
# abstract
abstract = r'''Segmentation models are trained and ranked by overlap, yet the lesion diameter is what is read off the mask. We ask whether a measurement-preserving training term improves agreement with the maximum Feret diameter of released reference masks. The term, a \emph{directional extent loss}, projects the predicted probability mass and the reference mask onto $K$ directions, estimates differentiable upper and lower supports and penalises normalised width differences. We compare it with Dice+BCE, a boundary loss and a bounding-box extent penalty on two public ultrasound datasets (MMOTU, ovarian; BUSI, breast), two model families and three matched seeds, with cluster-grouped splits and a frozen measurement protocol. Overlap and diameter error are loosely coupled: Dice of 74--83\% coexists with a relative diameter error of at least 20\% in 19--29\% of test lesions. The directional loss gave \emph{no statistically supported improvement} over the strongest comparator frozen on development data (paired differences $-0.008$ to $+0.006$, all 95\% cluster-bootstrap intervals including zero) and inflated foreground on lesion-free images. Two post-hoc revisions, a Feret-aligned term (v2) and a negative-image penalty (v3), did not help; v2 was significantly worse on MMOTU ($+0.018$ to $+0.020$). Three controls tie this to measurement practice: a ResNet-34 regressing the diameter directly is no better than reading it from a mask (worse on MMOTU); the $256\times256$ training grid costs a median 0.3\% of diameter, whereas multi-component references disagree with their own largest component by 21--32\%; and at false-positive rates matched on development data, the extent losses lose their advantage in missed lesions. We report a bounded negative result with the audit, protocol and per-case outputs; agreement is with annotation-derived geometry, not clinical calipers.
'''
between(BS + "begin{abstract}\n", BS + "end{abstract}", BS + "begin{abstract}\n" + abstract)
# move tab:reg to appendix
pat = re.escape(BS + "begin{table}[htbp]\n" + BS + "floatconts\n  {tab:reg}") + r".*?" + re.escape(BS + "end{table}\n\n")
m = re.search(pat, s, re.S); blk = m.group(0); s = s.replace(blk, "")
mark = BS + "section{Resize audit, size groups and matched operating points}" + BS + "label{app:resize}"
rep(mark, blk + mark)
rep(BS + "tableref{tab:reg} compares", "Appendix~" + BS + "ref{app:resize}, " + BS + "tableref{tab:reg} compares")
# drop qualitative + direction-count paragraphs from main (kept in the appendix text)
between(BS + "paragraph{Qualitative examples.}", BS + "section{Discussion and limitations}",
        BS + "paragraph{Qualitative examples and direction count.} Appendix~" + BS + "ref{app:sup}, " + BS + "figureref{fig:qual} shows test cases: the extent losses mostly change the extent of the predicted region rather than its location, and the characteristic failure is an extended or fragmented prediction on ambiguous echogenic regions. Development error was lowest at $K=16$, but test error was not monotone in $K$ (single seed; Appendix~" + BS + "ref{app:K}), so we draw no conclusion about $K$.\n\n")
# discussion + limitations compact
between(BS + "section{Discussion and limitations}", BS + "section{Conclusion}", r'''\section{Discussion and limitations}

Under a protocol designed so that the hypothesis could fail, directional extent supervision did not improve agreement with reference-mask diameters on either dataset or model family. Following the pre-stated decision rule, this narrows the claim to a measured null result. Plausible but untested explanations are that segmentation networks already extract most of the extent information from Dice and BCE, that the remaining large errors are dominated by small and ambiguous lesions where the reference itself is uncertain, and that the extent term trades missed lesions for over-extension, which a negative penalty removes together with the benefit. The post-hoc studies are informative because they could have rescued the loss and did not, and v3 isolates the penalty from the extent term. The controls of Section~\ref{sec:controls} point the same way: reading the diameter from a mask is at least as good as regressing it, the training grid is not the bottleneck, and the one advantage of the extent losses (few missed lesions) disappears at a matched false-positive rate.

\paragraph{Limitations.} (1) Reference diameters come from released masks, not clinician calipers. (2) The MMOTU test set had prior exposure and neither source has patient identifiers, so leakage control rests on near-duplicate clustering. (3) Multi-lesion handling is limited (BUSI multi-mask images are merged by union), and the reference diameter is measured over all foreground whereas predictions use the largest component, an error floor for the 1.5\% (MMOTU) and 6.8\% (BUSI) multi-component references, whose exclusion changes no conclusion. (4) Tuning used a small grid, one seed and the U-Net only. (5) Results are in pixels, since spacing is unavailable. (6) No external breast or cross-anatomy test was run, and only two model families and one encoder were used. (7) v2, v3 and the changed BUSI training set were decided after test results were seen; they are exploratory. (8) The matched-FP control rests on 11 lesion-free development images, covers BUSI only, and the regression baseline uses one backbone without mask supervision. (9) The qualitative figure is a re-run of one configuration with cases selected by error difference.

''')
open(p, "w", encoding="utf8").write(s)
