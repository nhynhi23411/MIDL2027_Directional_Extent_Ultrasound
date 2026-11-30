import re
BS = chr(92)
p = "E:/MIDL_2/paper/paper_src.tex"
s = open(p, encoding="utf8").read()
def between(a, b, new):
    global s
    i = s.index(a); j = s.index(b, i); s = s[:i] + new + s[j:]
# contributions
between(BS + "paragraph{Contributions.}", BS + "begin{figure}[htbp]", r'''\paragraph{Contributions.} (i) A differentiable directional extent loss with soft upper and lower supports and seven properties proved and checked numerically (Section~\ref{sec:theory}). (ii) A controlled comparison on MMOTU \citep{zhao2022mmotu} and BUSI \citep{aldhabyani2020busi} with two model families, a data audit and grouped splits. (iii) A bounded negative result: the loss is not distinguishable from strong baselines, fails on lesion-free images, and two post-hoc repairs do not remove the null. (iv) Controls that hold regardless of the loss: overlap does not determine measurement, a direct diameter regressor is not better, the training grid is not the bottleneck, and extent losses lose their advantage in missed lesions at matched false positives. Only agreement with annotation-derived geometry is evaluated; clinical calipers, 3D size and management effects are out of scope.

''')
# figure caption
between(BS + "caption{Study pipeline", "}}\n  {" + BS + "includegraphics[width=0.94", BS + r'''caption{Study pipeline (real BUSI test case, U-Net, seed 0, chosen to illustrate the component rule; not typical). \textbf{(a)} At test time $P$ is thresholded, the largest component $\mathcal{C}_{\max}$ is kept (all components $\mathcal{C}_{\mathrm{all}}$ is a sensitivity analysis) and the exact maximum Feret diameter on the original grid is compared with that of $M$ (NAE). \textbf{(b)} The training-only extent loss compares direction-wise widths of $P$ and $M$ (hard-mask widths shown). \textbf{(c)} Paired contrasts against the comparator frozen on development data for the three variants, and the fraction of lesion-free BUSI images with foreground.''')
# models paragraph
between(BS + "subsection{Models, losses and training}", BS + "subsection{Endpoints and statistics}", r'''\subsection{Models, losses and training}
We use a U-Net and a DeepLabV3+ \citep{ronneberger2015unet,chen2018deeplab} with a ResNet-34 encoder \citep{he2016resnet} initialised from ImageNet (segmentation\_models.pytorch, \citealp{iakubovskii2019smp}). Images are letterboxed to $256\times256$; models are trained for 60 epochs with AdamW \citep{loshchilov2019adamw} (learning rate $3\times10^{-4}$, one-cycle schedule, batch 16, mixed precision), flip, small affine and contrast augmentation, final-epoch weights and no checkpoint selection. The first study trains on lesion-positive images only. The four objectives are Dice+BCE, plus a boundary loss \citep{kervadec2019boundary}, plus a soft bounding-box extent penalty (the $K=2$ axis-aligned case of the same soft supports), and plus the directional loss. Each added term has a three-value weight grid tuned on development data with one seed on the U-Net (equal budgets; the weight is reused for DeepLabV3+). Final comparisons use three seeds (48 runs in the first study, 36 in v2, 12 in v3), and the strongest comparator was frozen from development results before testing.

''')
# controls section tightened
between(BS + "subsection{Additional controls}", BS + "section{Results}", r'''\subsection{Additional controls}\label{sec:controls}
\paragraph{Direct regression baseline.} A ResNet-34 encoder (same initialisation, splits, optimiser, epochs and seeds) with global average pooling and a linear head regresses $z=\log\big(D/\max(H,W)\big)$ from the letterboxed image,
\begin{equation}\label{eq:reg}
\hat D=\max(H,W)\,e^{g_\theta(\tilde x)},\qquad\mathcal{L}_{\mathrm{reg}}=\rho_{0.1}\big(g_\theta(\tilde x)-z\big),
\end{equation}
with Huber $\rho_{0.1}$, scale augmentation off (it changes $D$), head bias at the training mean of $z$ and lesion-positive training. $\hat D$ is compared with diameters read from the first-study U-Net and DeepLabV3+ masks (Dice+BCE, directional) with the same endpoint and bootstrap.

\paragraph{Round trip through the training grid.} Let $\mathcal{L}$ be the letterbox operator (nearest-neighbour resize to $256^2$) and $\mathcal{L}^{-1}$ its inverse as applied to predictions (crop, bilinear resize, threshold 0.5). For each lesion-positive test mask $M$ we measure $\tilde D=D\big(\mathrm{LC}(\mathcal{L}^{-1}\mathcal{L}M)\big)$, with $\mathrm{LC}$ the largest-component rule, and report $|\tilde D-D|$ in pixels and $100|\tilde D-D|/D$ per size tertile (tertiles of $D$ per dataset). For multi-component references we also report $100|D(\mathrm{LC}(M))-D(M)|/D(M)$.

\paragraph{Matched false-positive operating points.} MMOTU has no lesion-free images, so this control uses BUSI. All seven objectives (the four of the first study, v2, v3 and the penalty-only control) are retrained with lesion-free images (42 runs) and evaluated for $\theta\in\{0.05,\dots,0.95\}$. With $\mathrm{FP}_{\mathrm{dev}}(\ell,\theta)$ the fraction of lesion-free development images (11 images $\times$ 3 seeds) with any foreground above $\theta$,
\begin{equation}\label{eq:match}
\theta_\ell=\arg\min_{\theta\in\Theta_\ell}|\theta-0.5|,\qquad\Theta_\ell=\{\theta:\mathrm{FP}_{\mathrm{dev}}(\ell,\theta)\le\alpha\},
\end{equation}
with $\alpha=\mathrm{FP}_{\mathrm{dev}}(\text{Dice+BCE},0.5)$ (reference target) or $0.10$ (strict target); if $\Theta_\ell$ is empty the lowest-FP threshold is taken and flagged ($\dagger$). False positives (30 lesion-free test images), missed lesions and diameter error are measured on the test set at $\theta_\ell$. Retraining differs slightly from the second study (non-deterministic kernels), so this control stands alone.

''')
# results paragraphs tightened
between(BS + "paragraph{No supported benefit of the directional loss (v1).}", BS + "paragraph{Direct regression", r'''\paragraph{No supported benefit of the directional loss (v1).}
Against the comparator frozen on development data, paired differences in mean relative error (directional minus comparator; negative favours the directional loss) were $+0.003$ [$-0.008$, $+0.013$] (MMOTU, U-Net, boundary), $+0.006$ [$-0.004$, $+0.016$] (MMOTU, DeepLabV3+, Dice+BCE), $-0.008$ [$-0.049$, $+0.033$] (BUSI, U-Net, boundary) and $+0.001$ [$-0.021$, $+0.022$] (BUSI, DeepLabV3+, Dice+BCE). All intervals include zero and the directional loss improved 47--51\% of lesions, no more than chance (Appendix~\ref{app:sup}, \tableref{tab:paired}); Dice differences were within $\pm0.6$ points. Seed standard deviations (0.003--0.025) are as large as most gaps, which is why a single-seed development pilot (MMOTU U-Net 0.133 against 0.164 for Dice+BCE) did not replicate on test (0.160 against 0.162).

\paragraph{Failure modes: lesion-free images and the component rule.}
On the 30 lesion-free BUSI test images, directional models predicted foreground on 100\% (against 76\% for Dice+BCE with U-Net and 98\% with DeepLabV3+), with area fractions of 5.6--5.8\% against 2.7--3.8\%, as Proposition~\ref{prop:uniform} predicts. Keeping all foreground instead of the largest component raised the BUSI error of the directional loss from 0.21 to 0.49 and of the bounding-box penalty from 0.22 to 0.59, against 0.22 to 0.31 for Dice+BCE: extent terms benefit more from component filtering, so a claimed gain would be partly a component-rule effect. On MMOTU the rule matters little (0.16 against 0.18).

\paragraph{Post-hoc revisions (v2, v3).}
Appendix~\ref{app:sup}, \figureref{fig:forest} and \tableref{tab:v3} summarise the second and third studies. On MMOTU the Feret-aligned loss was \emph{worse} than the frozen comparator, $+0.018$ [$+0.006$, $+0.031$] (U-Net) and $+0.020$ [$+0.008$, $+0.033$] (DeepLabV3+), with Dice lower by 1.7 and 1.9 points; on BUSI it was indistinguishable ($+0.020$ [$-0.020$, $+0.061$], $+0.002$ [$-0.040$, $+0.047$]). Lesion-free training cut foreground on lesion-free images for the baselines (13\% and 27\% against 76\% and 98\%) but not for the directional losses (83--100\%), which, however, missed 0--2 lesions per run against 7--10 for Dice+BCE and the boundary loss. v3 repaired the foreground (20\% and 24\%) but lost that advantage (10 and 7 missed lesions) and was worse than the frozen comparators, $+0.066$ [$+0.032$, $+0.103$] (U-Net, bounding box) and $+0.019$ [$-0.003$, $+0.042$] (DeepLabV3+, Dice+BCE). Against the penalty-only control it was not distinguishable ($-0.011$ [$-0.046$, $+0.025$], $-0.005$ [$-0.037$, $+0.025$]), and the penalty alone made Dice+BCE worse on the U-Net ($+0.078$ [$+0.034$, $+0.123$]): any benefit of v3 over Dice+BCE is not due to the extent term.

''')
open(p, "w", encoding="utf8").write(s)
