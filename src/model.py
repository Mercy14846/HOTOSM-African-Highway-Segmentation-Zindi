"""Model factory, losses and test-time augmentation."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

ARCHS = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "upernet": smp.UPerNet,
         "segformer": smp.Segformer, "fpn": smp.FPN}


def build_model(arch: str = "unet", encoder: str = "tu-efficientnet_b4", pretrained: bool = True) -> torch.nn.Module:
    kw = dict(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=2)
    if arch in ("unet", "unetpp"):
        kw["decoder_attention_type"] = "scse"
    return ARCHS[arch](**kw)


# ---------------------------------------------------------------------- losses
def soft_skel(x: torch.Tensor, iters: int = 10) -> torch.Tensor:
    def erode(t):
        return -F.max_pool2d(-t, 3, 1, 1)

    def dilate(t):
        return F.max_pool2d(t, 3, 1, 1)

    skel = F.relu(x - dilate(erode(x)))
    for _ in range(iters):
        x = erode(x)
        delta = F.relu(x - dilate(erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(p: torch.Tensor, t: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    sp, st = soft_skel(p), soft_skel(t)
    tprec = ((sp * t).sum((2, 3)) + eps) / (sp.sum((2, 3)) + eps)
    tsens = ((st * p).sum((2, 3)) + eps) / (st.sum((2, 3)) + eps)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()


def dice_loss(p, t, eps=1.0):
    inter = (p * t).sum((2, 3))
    return (1 - (2 * inter + eps) / (p.sum((2, 3)) + t.sum((2, 3)) + eps)).mean()


class RoadLoss(torch.nn.Module):
    def __init__(self, w_bce=1.0, w_dice=1.0, w_cl=0.5, core_weight=0.5):
        super().__init__()
        self.w = (w_bce, w_dice, w_cl)
        self.cw = core_weight

    def forward(self, logits, target):
        p = torch.sigmoid(logits.float())
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none").mean((0, 2, 3))
        loss = 0.0
        for ch, wch in ((0, 1.0), (1, self.cw)):
            pc, tc = p[:, ch:ch + 1], target[:, ch:ch + 1]
            l = self.w[0] * bce[ch] + self.w[1] * dice_loss(pc, tc)
            if self.w[2] > 0:
                l = l + self.w[2] * cldice_loss(pc, tc)
            loss = loss + wch * l
        return loss


# ------------------------------------------------------------------------ TTA
def _d4(x, k, flip):
    x = torch.rot90(x, k, (2, 3))
    return torch.flip(x, (3,)) if flip else x


def _d4_inv(x, k, flip):
    if flip:
        x = torch.flip(x, (3,))
    return torch.rot90(x, -k, (2, 3))


@torch.no_grad()
def predict_tta(model, x, n_tta: int = 8):
    """Average sigmoid probabilities over the dihedral group (1, 2, 4 or 8 views)."""
    views = [(k, f) for f in (False, True) for k in range(4)]
    views = {1: views[:1], 2: [views[0], views[4]], 4: views[:4], 8: views}[n_tta]
    out = 0
    for k, f in views:
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            y = model(_d4(x, k, f))
        out = out + _d4_inv(torch.sigmoid(y.float()), k, f)
    return out / len(views)
