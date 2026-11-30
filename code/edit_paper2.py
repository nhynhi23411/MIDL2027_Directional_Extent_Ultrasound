import re
BS = chr(92)
p = "E:/MIDL_2/paper/paper_src.tex"
s = open(p, encoding="utf8").read()
def rep(a, b):
    global s
    assert a in s, a[:80]
    s = s.replace(a, b, 1)
# 1. insert new results before the qualitative paragraph
new = open("E:/MIDL_2/paper/results_new.tex", encoding="utf8").read()
rep(BS + "paragraph{Qualitative examples.}", new + BS + "paragraph{Qualitative examples.}")
# 2. move forest figure to the appendix supplementary section
pat = re.escape(BS + "begin{figure}[htbp]\n" + BS + "floatconts\n  {fig:forest}") + r".*?" + re.escape(BS + "end{figure}\n\n")
m = re.search(pat, s, re.S); blk = m.group(0); s = s.replace(blk, "")
mark = BS + "section{Second-study tables}" + BS + "label{app:v2}"
app = (BS + "section{Resize audit, size groups and matched operating points}" + BS + "label{app:resize}\n"
 + r'''\begin{table}[htbp]
\floatconts
  {tab:resize}
  {\caption{Round trip of the reference mask through the $256\times256$ training grid (nearest-neighbour letterbox, bilinear return, threshold 0.5, largest component), lesion-positive test images. $D$ range in pixels; Med.: median; Mean: all images; Single: single-component references only. Errors in original pixels and as a percentage of $D$.}}
  {\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{lllllllll}
  \toprule
  Data & Size & $n$ & $D$ range & Med.\ px & Med.\ \% & Mean px & Mean \% & Single px / \%\\
  \midrule
  \relax\input{tables/resize.tex}
  \bottomrule
  \end{tabular}}
\end{table}

\begin{table}[htbp]
\floatconts
  {tab:multicomp}
  {\caption{Multi-component references (lesion-positive test images). Multi: number and percentage of references with several components; the error columns give $|D(\mathrm{LC}(M))-D(M)|$ in pixels, as a mean percentage of $D(M)$ and the maximum percentage.}}
  {\small\begin{tabular}{lllllll}
  \toprule
  Data & $n$ & Multi & \% & Mean px & Mean \% & Max \%\\
  \midrule
  \relax\input{tables/multicomp.tex}
  \bottomrule
  \end{tabular}}
\end{table}

\begin{table}[htbp]
\floatconts
  {tab:regsize}
  {\caption{Diameter error by lesion-size tertile (tertiles of $D$ within each dataset), first-study masks and direct regression. Each pair gives mean absolute error in original pixels and mean relative error (\%).}}
  {\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{llllllll}
  \toprule
  & & \multicolumn{2}{c}{Small} & \multicolumn{2}{c}{Medium} & \multicolumn{2}{c}{Large}\\
  \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
  Data & Method & px & \% & px & \% & px & \%\\
  \midrule
  \relax\input{tables/reg_size.tex}
  \bottomrule
  \end{tabular}}
\end{table}

\begin{table}[htbp]
\floatconts
  {tab:matchedstrict}
  {\caption{As \tableref{tab:matched} with the strict target (at most 10\% of lesion-free development images with foreground).}}
  {\scriptsize\setlength{\tabcolsep}{2.5pt}\resizebox{\linewidth}{!}{\begin{tabular}{llccccccccl}
  \toprule
  & & \multicolumn{3}{c}{Default (0.5)} & \multicolumn{5}{c}{Matched (strict)} & \\
  \cmidrule(lr){3-5}\cmidrule(lr){6-10}
  Model & Loss & FP & Miss & Err. & $\theta$ & Dev & FP & Miss & Err. & $\Delta$ Err. [95\% CI]\\
  \midrule
  \relax\input{tables/matched_strict.tex}
  \bottomrule
  \end{tabular}}}
\end{table}

''' + blk)
rep(mark, app + mark)
# 3. discussion
rep("and v3 isolates the penalty from the extent term.", "and v3 isolates the penalty from the extent term. The three controls of Section~" + BS + "ref{sec:controls} point the same way: reading the diameter from a mask is at least as good as regressing it, the training grid is not the bottleneck, and the one advantage of the extent losses (few missed lesions) is not reproduced at a matched false-positive rate.")
rep("(9) The qualitative figure", "(9) The matched-FP control rests on 11 lesion-free development images, so thresholds are coarse, and it covers BUSI only; the direct-regression baseline uses one backbone and no mask supervision, so it bounds a simple alternative rather than the best possible one. (10) The reference diameter is measured over all foreground whereas predictions are measured on the largest component, which creates an error floor for multi-component references (1.5\\% of MMOTU and 6.8\\% of BUSI test lesions; excluding them changes no conclusion). (11) The qualitative figure")
rep("a negative-aware revision repaired the false positives but not the error, and was not better than a penalty-only control.", "a negative-aware revision repaired the false positives but not the error, and was not better than a penalty-only control. A direct diameter regressor was no better than reading the diameter from a mask, and at matched false-positive rates the extent losses no longer miss fewer lesions.")
rep("Training took 2--7 minutes per run on a single cloud GPU (L4, T4 or A10G).", "Training took 2--7 minutes per run on a single cloud GPU (L4, T4 or A10G); the matched-threshold and regression controls were run as separate stages (42 and 6 runs) with the second-study and third-study weights, thresholds being chosen on the development split only.")
open(p, "w", encoding="utf8").write(s)
