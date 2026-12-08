BS = chr(92)
p = "E:/MIDL_2/overleaf_src/main_src.tex"; s = open(p, encoding="utf8").read()
def between(a, b, new):
    global s
    i = s.index(a); j = s.index(b, i); s = s[:i] + new + s[j:]
def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b, 1)
between(BS + "paragraph{Limitations.}", BS + "section{Conclusion}", BS + r'''paragraph{Limitations.} (1) Reference diameters come from released masks, not clinician calipers. (2) All testing is internal; the MMOTU test set had prior exposure, and neither source has patient identifiers, so leakage control rests on near-duplicate clustering. (3) The reference is measured over all foreground whereas predictions use the largest component, an error floor for the 1.5\% (MMOTU) and 6.8\% (BUSI) multi-component references (excluding them changes no conclusion); BUSI multi-mask images are merged by union. (4) Tuning used a small grid, one seed and the U-Net only, and results are in pixels. (5) No external or cross-anatomy test was run, and only two model families and one encoder were used. (6) v2, v3, the regression baseline and the matched-threshold control were decided after test results were seen. (7) The matched-FP control rests on 11 lesion-free development images and covers BUSI only. (8) The qualitative figure selects cases by error difference.

''')
between(BS + "paragraph{Why a negative result here is informative.}", BS + "paragraph{Contributions.}", BS + r'''paragraph{Why a negative result here is informative.} That an extent-aware term should help a task that reads extents is the natural expectation. The null is informative because it is grounded (seven proved and numerically checked properties, Section~\ref{sec:theory}, explain why a mean over directions cannot see a single-direction error and why lesion-free images are left unconstrained), because it survives two post-hoc repairs and four controls, and because it changes practice: an advantage seen at a default threshold (fewer missed lesions) disappears at matched false-positive rates, and multi-component references impose an error floor on any method.

''')
# move the clearpage after the three statements so they count inside the page budget
rep(BS + "clearpage\n" + BS + "section*{Ethics Statement}", BS + "section*{Ethics Statement}")
rep(BS + "midlacknowledgments{", BS + "clearpage\n" + BS + "midlacknowledgments{")
open(p, "w", encoding="utf8").write(s)
