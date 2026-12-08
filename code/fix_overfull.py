BS=chr(92)
p="E:/MIDL_2/overleaf_src/main_src.tex"; s=open(p,encoding="utf8").read()
def rep(a,b):
    global s
    assert a in s, a[:60]
    s=s.replace(a,b,1)
rep("(segmentation"+BS+"_models.pytorch, "+BS+"citealp{iakubovskii2019smp})","(SMP library, "+BS+"citealp{iakubovskii2019smp})")
rep("were $+0.003$ [$-0.008$, $+0.013$] (MMOTU, U-Net, boundary), $+0.006$ [$-0.004$, $+0.016$] (MMOTU, DeepLabV3+, Dice+BCE), $-0.008$ [$-0.049$, $+0.033$] (BUSI, U-Net, boundary) and $+0.001$ [$-0.021$, $+0.022$] (BUSI, DeepLabV3+, Dice+BCE)",
    "were $+0.003$ [$-0.008$, $+0.013$] for MMOTU with U-Net (comparator: boundary), $+0.006$ [$-0.004$, $+0.016$] for MMOTU with DeepLabV3+ (Dice+BCE), $-0.008$ [$-0.049$, $+0.033$] for BUSI with U-Net (boundary) and $+0.001$ [$-0.021$, $+0.022$] for BUSI with DeepLabV3+ (Dice+BCE)")
rep("Code, grouped split manifests, annotation issue log, frozen hyperparameters, measurement protocol and per-case results: "+BS+"url{https://github.com/nhynhi23411/MIDL2027_Directional_Extent_Ultrasound}.",
    "Repository with code, grouped split manifests, annotation issue log, frozen hyperparameters, measurement protocol and per-case results:"+BS+BS+BS+"url{https://github.com/nhynhi23411/MIDL2027_Directional_Extent_Ultrasound}.")
open(p,"w",encoding="utf8").write(s)
