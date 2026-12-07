"""Model factory, losses and test-time augmentation."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

ARCHS = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "upernet": smp.UPerNet,
         "segformer": smp.Segformer, "fpn": smp.FPN}


def _up(cin, cout):
    return torch.nn.Sequential(torch.nn.ConvTranspose2d(cin, cout, 2, 2), torch.nn.BatchNorm2d(cout), torch.nn.GELU())


def _conv(cin, cout, stride=1):
    return torch.nn.Sequential(torch.nn.Conv2d(cin, cout, 3, stride, 1, bias=False), torch.nn.BatchNorm2d(cout),
                               torch.nn.ReLU(inplace=True))


class SamRoad(torch.nn.Module):
    """SAM ViT image encoder (stride 16, 256-ch neck) with a SAM-Road-style transposed-conv decoder.
    A small conv stem at strides 1/2/4 adds back the fine detail the 16x patches lose, since
    centreline localisation is where our errors are."""

    def __init__(self, encoder="samvit_base_patch16", pretrained=True, img_size=512):
        super().__init__()
        import timm
        name = encoder if "." in encoder else encoder + ".sa1b"
        self.vit = timm.create_model(name, pretrained=False, img_size=img_size)
        if pretrained:  # SAM weights are for 1024 px: resample position embeddings to our size
            sd = timm.create_model(name, pretrained=True).state_dict()
            own = self.vit.state_dict()
            for k, v in sd.items():
                if k == "pos_embed" and v.shape != own[k].shape:
                    sd[k] = F.interpolate(v.permute(0, 3, 1, 2), size=own[k].shape[1:3], mode="bicubic",
                                          align_corners=False).permute(0, 2, 3, 1)
                elif "rel_pos" in k and v.shape != own[k].shape:
                    sd[k] = F.interpolate(v.T[None], size=own[k].shape[0], mode="linear",
                                          align_corners=False)[0].T
            self.vit.load_state_dict(sd)
        self.vit.set_grad_checkpointing(True)
        self.stem1 = torch.nn.Sequential(_conv(3, 32), _conv(32, 32))  # 1/1
        self.stem2 = torch.nn.Sequential(_conv(32, 64, 2), _conv(64, 64))  # 1/2
        self.stem4 = torch.nn.Sequential(_conv(64, 96, 2), _conv(96, 96))  # 1/4
        self.up8, self.up4 = _up(256, 192), _up(192, 128)
        self.fuse4 = _conv(128 + 96, 128)
        self.up2 = _up(128, 64)
        self.fuse2 = _conv(64 + 64, 64)
        self.up1 = _up(64, 32)
        self.fuse1 = _conv(32 + 32, 32)
        self.head = torch.nn.Conv2d(32, 2, 1)

    def forward(self, x):
        s1 = self.stem1(x); s2 = self.stem2(s1); s4 = self.stem4(s2)
        f = self.vit.forward_features(x)
        f = self.fuse4(torch.cat([self.up4(self.up8(f)), s4], 1))
        f = self.fuse2(torch.cat([self.up2(f), s2], 1))
        f = self.fuse1(torch.cat([self.up1(f), s1], 1))
        return self.head(f)


class DinoRoad(torch.nn.Module):
    """DINOv3 ViT (satellite SAT-493M weights) with a light multi-level decoder.
    Four intermediate blocks are projected and spread over strides 4/8/16 (ViT-Adapter-lite),
    plus a conv stem for full-resolution detail. The first `freeze` blocks stay frozen so
    ViT-L trains in 8 GB."""

    IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def __init__(self, encoder="vit_large_patch16_dinov3", pretrained=True, img_size=512, freeze=12):
        super().__init__()
        import timm
        name = encoder if "." in encoder else encoder + ".sat493m"
        self.vit = timm.create_model(name, pretrained=pretrained, img_size=img_size, num_classes=0)
        self.vit.set_grad_checkpointing(True)
        n, d = len(self.vit.blocks), self.vit.embed_dim
        self.idx = [n // 4 - 1, n // 2 - 1, 3 * n // 4 - 1, n - 1]
        for p in self.vit.patch_embed.parameters():
            p.requires_grad = False
        for n_, p in self.vit.named_parameters():
            if "." not in n_:  # cls/register tokens: trainable ones would drag gradients through frozen blocks
                p.requires_grad = False
        for b in self.vit.blocks[:freeze]:
            for p in b.parameters():
                p.requires_grad = False
        cfg = self.vit.pretrained_cfg
        # dataset normalises with ImageNet stats; convert to this encoder's own stats
        scale = torch.tensor(self.IMNET[1]) / torch.tensor(cfg["std"])
        shift = (torch.tensor(self.IMNET[0]) - torch.tensor(cfg["mean"])) / torch.tensor(cfg["std"])
        self.register_buffer("scale", scale.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, 3, 1, 1), persistent=False)
        self.proj = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(d, 256, 1, bias=False),
                                                             torch.nn.BatchNorm2d(256)) for _ in range(4)])
        self.f16 = _conv(512, 256)
        self.l8, self.up16 = _up(256, 128), _up(256, 128)
        self.f8 = _conv(256, 192)
        self.l4 = torch.nn.Sequential(_up(256, 128), _up(128, 64))
        self.up8 = _up(192, 128)
        self.stem1 = torch.nn.Sequential(_conv(3, 32), _conv(32, 32))
        self.stem2 = torch.nn.Sequential(_conv(32, 64, 2), _conv(64, 64))
        self.stem4 = torch.nn.Sequential(_conv(64, 64, 2), _conv(64, 64))
        self.f4 = _conv(128 + 64 + 64, 128)
        self.up4, self.f2 = _up(128, 64), _conv(128, 64)
        self.up2, self.f1 = _up(64, 32), _conv(64, 32)
        self.head = torch.nn.Conv2d(32, 2, 1)

    def forward(self, x):
        s1 = self.stem1(x); s2 = self.stem2(s1); s4 = self.stem4(s2)
        h = self.vit.forward_intermediates(x * self.scale + self.shift, indices=self.idx, intermediates_only=True)
        p1, p2, p3, p4 = [pr(t) for pr, t in zip(self.proj, h)]
        f = self.f16(torch.cat([p3, p4], 1))
        f = self.f8(torch.cat([self.up16(f), self.l8(p2)], 1))
        f = self.f4(torch.cat([self.up8(f), self.l4(p1), s4], 1))
        f = self.f2(torch.cat([self.up4(f), s2], 1))
        f = self.f1(torch.cat([self.up2(f), s1], 1))
        return self.head(f)


def build_model(arch: str = "unet", encoder: str = "tu-efficientnet_b4", pretrained: bool = True) -> torch.nn.Module:
    if arch == "dinoroad":
        return DinoRoad(encoder, pretrained)
    if arch == "samroad":
        return SamRoad(encoder, pretrained)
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
