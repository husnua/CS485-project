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
    def setup(self, device="cuda"):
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

    def setup(self, device="cuda"):
        raise NotImplementedError(f"this loss term is not implemented yet — see {self.issue}")


@register("au")
class AUTerm(_Todo):
    """#3 LibreFace: Σ_k max(0, τ − AU_k(x̂_on))² for k in the target emotion's AUs (only when b.s > 0)."""
    issue = "https://github.com/husnua/CS485-project/issues/3"


@register("identity")
class IdentityTerm(_Todo):
    """#4 ArcFace: 1 − cos(φ(crop_on), φ(crop_off))."""
    issue = "https://github.com/husnua/CS485-project/issues/4"


@register("attributes")
class AttributeTerm(_Todo):
    """#5 CelebA classifier s: ‖s(crop_on) − s(crop_off)‖² over Young, Male, Gray_Hair, Receding_Hairline, No_Beard."""
    issue = "https://github.com/husnua/CS485-project/issues/5"


@register("lpips_outside")
class LPIPSOutsideTerm(_Todo):
    """#5 LPIPS(x_on, x_off) restricted to outside the face mask (lpips spatial=True map × (1 − mask))."""
    issue = "https://github.com/husnua/CS485-project/issues/5"
