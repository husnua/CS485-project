"""Loss-term registry for the new loss. **Add your term here** (issues #3 AU, #4 identity, #5 attributes/outside).

A term is a class with
  setup(device)      load its (frozen) network once; called before training
  __call__(b)        b: xhat.XHatBatch → scalar tensor (lower = better), differentiable w.r.t. b.x_on

Register it with @register("name") and enable it in a slider config:

  xhat:
    cache: C:/.../train_portraits
    terms: {outside_l2: 1.0, identity: 0.5}

What a term can use from b (all for the same neutral training portraits):
  b.x_on, b.x_off      (B,3,512,512) images in [-1,1]; x_on = slider on (has grad), x_off = slider off
  b.crops(224, "on")   differentiable face crops (fixed Haar box of the neutral portrait); "off" for the reference
  b.masks              (B,1,512,512) face mask, 1 = face (hair, neck, clothes, background = 0)
  b.s                  slider scale of x_on: +1 = towards the emotion, −1 = away from it
  b.target_emotion     'angry' | 'sad'
Networks must stay frozen (requires_grad_(False)) and should run in eval mode.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

TERMS: dict[str, "Term"] = {}


def register(name: str):
    def deco(cls):
        TERMS[name] = cls()
        return cls
    return deco


class Term:
    def setup(self, device="cuda", **opts):
        pass

    def __call__(self, b) -> torch.Tensor:
        raise NotImplementedError


# ------------------------------------------------------------------------------------------------- example
@register("outside_l2")
class OutsideL2(Term):
    """Example / sanity term: mean squared pixel change outside the face mask (x_on vs. x_off).
    Cheap stand-in for the LPIPS-outside-face term; useful to test that gradients reach the slider."""

    def __call__(self, b):
        out = 1.0 - b.masks
        d = (b.x_on - b.x_off) ** 2 * out
        return d.sum() / (out.sum() * 3 + 1e-6)


# ------------------------------------------------------------------------------------------------- to do
class _Todo(Term):
    issue = ""

    def setup(self, device="cuda", **opts):
        raise NotImplementedError(f"this loss term is not implemented yet — see {self.issue}")


@register("face_color")
class FaceColorTerm(Term):
    """Extra preservation term (not in the proposal; added after the KDEF slider changed skin tone, see
    docs/findings): squared difference of the mean colour inside the face mask, x̂_on vs. x̂_off, in [-1,1] RGB."""

    def __call__(self, b):
        m = b.masks
        n = m.sum((2, 3)) + 1e-6
        c_on = (b.x_on * m).sum((2, 3)) / n
        c_off = (b.x_off * m).sum((2, 3)) / n
        return ((c_on - c_off) ** 2).sum(1).mean()


@register("au")
class AUTerm(Term):
    """#3 λ_AU term (LibreFace, au.py): Σ_k max(0, τ − AU_k(x̂_on))² over the target emotion's AUs
    (angry AU4+5+17, sad AU1+4+15), only for steps where the slider pushes towards the emotion (b.s > 0).
    Options: tau (intensity 0–5, default 2.0), aus (override the AU list)."""

    def setup(self, device="cuda", tau=2.0, aus=None, **opts):
        from .au import load_au_model

        self.net = load_au_model(device)
        self.tau, self.aus = float(tau), aus

    def __call__(self, b):
        from .au import EMOTION_AUS, au_index

        if b.s <= 0:
            return torch.zeros((), device=b.x_on.device)
        idx = [au_index(a) for a in (self.aus or EMOTION_AUS[b.target_emotion])]
        au = self.net(b.crops(224, "on"))[:, idx]
        return (F.relu(self.tau - au) ** 2).sum(1).mean()


@register("identity")
class IdentityTerm(Term):
    """#4 λ_id term: 1 − cos(φ(crop_on), φ(crop_off)), φ = ArcFace IR101 (arcface.py). Face crops use the fixed
    Haar box of the neutral portrait (no landmark alignment) — the same crop for on/off, so only the change counts."""

    def setup(self, device="cuda", **opts):
        from .arcface import load_arcface

        self.net = load_arcface(device)

    def __call__(self, b):
        from .arcface import embed

        e_on = embed(self.net, b.crops(112, "on"))
        with torch.no_grad():
            e_off = embed(self.net, b.crops(112, "off"))
        return (1.0 - (e_on * e_off).sum(1)).mean()


@register("attributes")
class AttributeTerm(Term):
    """#5 λ_attr term: ‖s(crop_on) − s(crop_off)‖² over the probabilities of Young, Male, Gray_Hair,
    Receding_Hairline, No_Beard (CelebA ResNet-18 from train_attr.py). Option: ckpt=<path to attr_resnet18.pt>."""

    def setup(self, device="cuda", ckpt=None):
        import os

        from .train_attr import load_attr_net

        ckpt = ckpt or os.environ.get("CS485_ATTR_CKPT")
        if not ckpt:
            raise ValueError("attributes term needs ckpt: give it in the config (terms: {attributes: {lambda: .., ckpt: ..}}) "
                             "or set CS485_ATTR_CKPT")
        self.net = load_attr_net(ckpt, device)

    def __call__(self, b):
        p_on = self.net(b.crops(128, "on")).sigmoid()
        with torch.no_grad():
            p_off = self.net(b.crops(128, "off")).sigmoid()
        return ((p_on - p_off) ** 2).sum(1).mean()


@register("lpips_outside")
class LPIPSOutsideTerm(Term):
    """#5 λ_bg term: LPIPS(x̂_on, x̂_off) averaged over the pixels OUTSIDE the face mask (hair, clothes, background).

    Uses LPIPS-VGG for training; evaluation uses LPIPS-Alex (metrics.OutsideFaceLPIPS), so the test metric is not
    the exact function we optimise."""

    def setup(self, device="cuda", **opts):
        import lpips

        self.fn = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval()
        self.fn.requires_grad_(False)

    def __call__(self, b):
        d = self.fn(b.x_on, b.x_off)  # (B,1,H,W); x_off has no grad, x_on does
        out = 1.0 - F.interpolate(b.masks, size=d.shape[-2:], mode="area")
        return (d * out).sum() / (out.sum() + 1e-6)
