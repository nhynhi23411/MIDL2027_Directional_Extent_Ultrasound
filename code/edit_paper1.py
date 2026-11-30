BS = chr(92)
p = "E:/MIDL_2/paper/paper_src.tex"
s = open(p, encoding="utf8").read()
def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b, 1)
# abstract
rep("We report a bounded negative result with the audit, protocol and per-case outputs needed to reproduce it. Agreement is with annotation-derived geometry, not clinical calipers.",
    "Three controls tie this to measurement practice: a ResNet-34 that regresses the diameter directly is no better than reading it from a mask (and worse on MMOTU); the $256\times256$ training grid costs a median 0.3\% of diameter, but multi-component references disagree with their own largest component by 21--32\%; and when false positives on lesion-free images are matched on development data, the extent losses lose their advantage in missed lesions. We report a bounded negative result with the audit, protocol and per-case outputs needed to reproduce it; agreement is with annotation-derived geometry, not clinical calipers.")
# section 4.4
sec = r'''\subsection{Additional controls}\label{sec:controls}
\paragraph{Direct regression baseline.} A ResNet-34 encoder (same ImageNet initialisation, splits, optimiser, 60 epochs and seeds) with global average pooling and a linear head regresses the log relative diameter $z=\log\big(D/\max(H,W)\big)$ from the letterboxed image,
\begin{equation}\label{eq:reg}
\hat D=\max(H,W)\,e^{g_\theta(\tilde x)},\qquad\mathcal{L}_{\mathrm{reg}}=\rho_{0.1}\big(g_\theta(\tilde x)-z\big),
\end{equation}
with $\rho_{0.1}$ the Huber loss. Scale augmentation is switched off (it changes $D$), the head bias is initialised at the training mean of $z$, and training uses lesion-positive images only, as in the first study. $\hat D$ is compared with the diameter read from the first-study U-Net and DeepLabV3+ masks (Dice+BCE and directional) with the same endpoint and cluster bootstrap.

\paragraph{Round trip through the training grid.} Let $\mathcal{L}$ be the letterbox operator (nearest-neighbour resize to $256^2$ with padding) and $\mathcal{L}^{-1}$ its inverse as applied to predictions (crop, bilinear resize, threshold 0.5). For every lesion-positive test mask $M$ we measure $\tilde D=D\big(\mathrm{LC}(\mathcal{L}^{-1}\mathcal{L}M)\big)$, with $\mathrm{LC}$ the largest-component rule, and report $|\tilde D-D|$ in pixels and $100\,|\tilde D-D|/D$ per lesion-size tertile (tertiles of $D$ within each dataset). For references with several components we also report $100\,|D(\mathrm{LC}(M))-D(M)|/D(M)$, the disagreement between the reference diameter (all foreground) and that of its own largest component.

\paragraph{Matched false-positive operating points.} MMOTU has no lesion-free images, so this control uses BUSI. All seven objectives (the four of the first study, v2, v3 and the penalty-only control) are retrained with lesion-free images (2 models $\times$ 3 seeds $=42$ runs, weights as in the second and third studies) and evaluated on thresholds $\theta\in\{0.05,\dots,0.95\}$. With $\mathrm{FP}_{\mathrm{dev}}(\ell,\theta)$ the fraction of lesion-free development images (11 images $\times$ 3 seeds) with any foreground above $\theta$, the operating point of objective $\ell$ is
\begin{equation}\label{eq:match}
\theta_\ell=\arg\min_{\theta\in\Theta_\ell}|\theta-0.5|,\qquad\Theta_\ell=\{\theta:\mathrm{FP}_{\mathrm{dev}}(\ell,\theta)\le\alpha\},
\end{equation}
with $\alpha=\mathrm{FP}_{\mathrm{dev}}(\text{Dice+BCE},0.5)$ (reference target) or $\alpha=0.10$ (strict target). If $\Theta_\ell$ is empty, the threshold with the lowest development FP is taken and flagged ($\dagger$). Actual false positives (30 lesion-free test images), missed lesions and diameter error are then measured on the test set at $\theta_\ell$. Retraining changes results slightly relative to the second study (non-deterministic GPU kernels), so this control is reported on its own.

'''
rep(BS + "section{Results}" + BS + "label{sec:results}", sec.replace("\subsection{Additional controls}", "\subsection{Additional controls}", 1) + BS + "section{Results}" + BS + "label{sec:results}")
open(p, "w", encoding="utf8").write(s)
