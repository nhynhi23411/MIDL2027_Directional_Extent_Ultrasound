BS=chr(92)
p="E:/MIDL_2/paper/paper_src.tex"; s=open(p,encoding="utf8").read()
def rep(a,b):
    global s
    assert a in s, a[:70]
    s=s.replace(a,b,1)
rep("; the gap is concentrated in large lesions (pixel error $52.7$ against $30.4$--$32.8$), whereas on small lesions all methods are alike (about $30\%$)", "; the gap is concentrated in large lesions (pixel error $52.7$ against $30.4$--$32.8$)")
rep("Direct supervision of the diameter therefore does not beat the segmentation route, and the directional loss does not beat it either; on BUSI large lesions the directional models have the lowest descriptive error ($15$--$16\%$ against $18$--$20\%$ for Dice+BCE, Appendix~"+BS+"ref{app:resize}), but this post-hoc subgroup of 44 lesions is not tested.", "Direct supervision of the diameter therefore does not beat the segmentation route (size-group errors in Appendix~"+BS+"ref{app:resize}, "+BS+"tableref{tab:regsize}).")
rep(" Excluding these references leaves the first-study contrasts unchanged (e.g.\ BUSI U-Net $-0.011$ [$-0.056$, $+0.032$] against $-0.008$ [$-0.050$, $+0.034$]; MMOTU contrasts identical to the third decimal).", " Excluding them leaves the first-study contrasts unchanged (BUSI U-Net $-0.011$ [$-0.056$, $+0.032$] against $-0.008$ [$-0.050$, $+0.034$]).")
rep(" Under the strict target ($\le10\%$ development FP) the penalised objectives are unaffected by the threshold and the other baselines also lose lesions (Appendix~"+BS+"ref{app:resize}, "+BS+"tableref{tab:matchedstrict}).", " The strict target gives the same picture (Appendix~"+BS+"ref{app:resize}, "+BS+"tableref{tab:matchedstrict}).")
a=s.index(BS+"section{Conclusion}"); b=s.index(BS+"clearpage")
s=s[:a]+BS+"section{Conclusion}\n"+r'''A differentiable directional extent loss is simple, numerically stable and has provable properties, but on two public ultrasound datasets and two model families it did not reduce diameter error relative to strong baselines, and it inflated foreground on lesion-free images. A Feret-aligned revision was significantly worse on MMOTU, and a negative-aware revision repaired the false positives but not the error. A direct diameter regressor was no better than reading the diameter from a mask, the training grid costs little, and at matched false-positive rates the extent losses no longer miss fewer lesions. Overlap does not determine measurement, small and multi-component lesions drive the error tail, and component rules must be fixed in advance. Per-case results and protocols are provided for reproduction.

'''+s[b:]
open(p,"w",encoding="utf8").write(s)
