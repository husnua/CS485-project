"""Shared x̂₀ machinery for the new loss (proposal §III-(1)). Loss terms (issues #3 #4 #5) only need to implement
a function in `losses.py`; this module gives them decoded images with gradients.

One call of XHatLoss (inside a training step):
  1. take a batch of neutral training portraits (clean latents x0, prompt, face box, face mask) from the cache
  2. sample a late denoising step t ∈ [t_min, t_max] and noise:  x_t = √ᾱ_t x0 + √(1−ᾱ_t) ε
  3. predict noise with the slider OFF (no grad) and ON (scale s, with grad)
  4. x̂₀ = (x_t − √(1−ᾱ_t) ε̂) / √ᾱ_t         (Ho et al. 2020, eq. 15)
  5. decode both with the VAE → images in [−1, 1], (B, 3, 512, 512); x̂_on keeps the graph
  6. call every enabled term:  term(batch) → scalar;  total = Σ λ_k · term_k

Terms get an `XHatBatch` (see below): x_on / x_off images, face crops, the face mask, slider sign s, and the items.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import losses as L
from .train_data import PortraitSet


@dataclass
class XHatBatch:
    x_on: torch.Tensor            # (B,3,H,W) in [-1,1], slider on — has gradients
    x_off: torch.Tensor           # (B,3,H,W) in [-1,1], slider off — no gradients
    masks: torch.Tensor           # (B,1,H,W) face mask of the neutral portrait (1 = face, hair is outside)
    boxes: torch.Tensor           # (B,4) Haar face box [x0,y0,x1,y1] of the neutral portrait (pixels)
    s: float                      # slider scale used for x_on (+1: towards the emotion, −1: away from it)
    t: torch.Tensor               # (B,) timesteps
    target_emotion: str           # 'angry' | 'sad'
    items: list = field(default_factory=list)
    _crops: dict = field(default_factory=dict)

    def crops(self, size: int = 224, which: str = "on") -> torch.Tensor:
        """Face crops (B,3,size,size) in [-1,1], differentiable for 'on'. Cached per (size, which)."""
        key = (size, which)
        if key not in self._crops:
            x = self.x_on if which == "on" else self.x_off
            self._crops[key] = crop_faces(x, self.boxes, size)
        return self._crops[key]


def crop_faces(x: torch.Tensor, boxes: torch.Tensor, size: int) -> torch.Tensor:
    """Differentiable square crop around each box, resized to size×size (bilinear grid_sample)."""
    B, _, H, W = x.shape
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    half = torch.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2
    lin = torch.linspace(-1, 1, size, device=x.device)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    # pixel → normalized coords (align_corners=False convention)
    px = cx[:, None, None] + gx[None] * half[:, None, None]
    py = cy[:, None, None] + gy[None] * half[:, None, None]
    grid = torch.stack([(px + 0.5) / W * 2 - 1, (py + 0.5) / H * 2 - 1], dim=-1)
    return F.grid_sample(x, grid.to(x.dtype), mode="bilinear", padding_mode="border", align_corners=False)


class XHatLoss:
    """Callable used as `extra_loss_fn` in train_slider.train().

    cfg["xhat"] keys:
      cache:        folder written by `python -m emoslider.train_data`
      terms:        {name: λ} or {name: {lambda: λ, option: value}}, names from losses.TERMS (λ = 0 disables)
      t_min, t_max: timestep range (1000-step DDPM indices), "late step" = small t; default 100..400
      batch_size:   portraits per step (default 1)
      every:        apply every n-th training step (default 1)
      decode:       'full' (default) — 512×512 decode
      vae_checkpointing: true (default) — gradient checkpointing in the VAE decoder (saves memory)
    """

    def __init__(self, cfg: dict, tok, te, protocol_model_id: str, dtype, device="cuda"):
        from diffusers import AutoencoderKL, DDPMScheduler

        x = cfg["xhat"]
        self.cfg = x
        self.target_emotion = cfg.get("target_emotion", "angry")
        import os

        # paths may use environment variables, e.g. ${CS485_PORTRAITS} (local vs. Colab)
        self.data = PortraitSet(os.path.expandvars(x["cache"]))
        if len(self.data) == 0:
            raise RuntimeError(f"no portraits with a face in {x['cache']}")
        # terms: {name: λ} or {name: {lambda: λ, <setup options>}}
        self.terms, self.term_opts = {}, {}
        for k, v in x.get("terms", {}).items():
            opts = dict(v) if isinstance(v, dict) else {"lambda": v}
            opts = {o: os.path.expandvars(w) if isinstance(w, str) else w for o, w in opts.items()}
            lam = float(opts.pop("lambda", 1.0))
            if lam != 0:
                self.terms[k], self.term_opts[k] = lam, opts
        unknown = set(self.terms) - set(L.TERMS)
        if unknown:
            raise KeyError(f"unknown loss terms {unknown}; registered: {sorted(L.TERMS)}")
        self.t_min, self.t_max = int(x.get("t_min", 100)), int(x.get("t_max", 400))
        self.bs = int(x.get("batch_size", 1))
        self.every = int(x.get("every", 1))
        self.tok, self.te, self.device, self.dtype = tok, te, device, dtype
        self.vae = AutoencoderKL.from_pretrained(protocol_model_id, subfolder="vae", variant="fp16", dtype=dtype).to(device)
        self.vae.requires_grad_(False)
        if x.get("vae_checkpointing", True):
            self.vae.enable_gradient_checkpointing()
            self.vae.train()  # no dropout/BN in use; train mode only switches checkpointing on
        sched = DDPMScheduler.from_pretrained(protocol_model_id, subfolder="scheduler")
        self.alphas = sched.alphas_cumprod.to(device)
        self.rng = random.Random(cfg.get("seed", 0) + 1)
        for name in self.terms:
            L.TERMS[name].setup(device=device, **self.term_opts[name])  # loads its network once

    def _encode(self, texts):
        ids = self.tok(texts, padding="max_length", max_length=self.tok.model_max_length, truncation=True,
                       return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            return self.te(ids)[0]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.vae.decode(z / self.vae.config.scaling_factor).sample
        return x.float().clamp(-1, 1)

    def __call__(self, *, net, unet, s, step, **_):
        if not self.terms or step % self.every:
            return torch.zeros((), device=self.device), {}
        idx = self.rng.sample(range(len(self.data)), self.bs)
        b = self.data.batch(idx, self.device)
        x0 = b["latents"].to(self.dtype)
        cond = self._encode(b["prompts"])
        t = torch.randint(self.t_min, self.t_max + 1, (self.bs,), device=self.device)
        a = self.alphas[t].view(-1, 1, 1, 1).to(torch.float32)
        noise = torch.randn_like(x0, dtype=torch.float32)
        x_t = (a.sqrt() * x0.float() + (1 - a).sqrt() * noise).to(self.dtype)

        def x0_hat(eps):
            return ((x_t.float() - (1 - a).sqrt() * eps.float()) / a.sqrt()).to(self.dtype)

        old = net.multiplier
        with torch.no_grad():
            net.set_multiplier(0.0)
            x_off = self.decode(x0_hat(unet(x_t, t, encoder_hidden_states=cond).sample))
        net.set_multiplier(s)
        x_on = self.decode(x0_hat(unet(x_t, t, encoder_hidden_states=cond).sample))
        net.set_multiplier(old)

        batch = XHatBatch(x_on=x_on, x_off=x_off, masks=b["masks"], boxes=b["boxes"], s=s, t=t,
                          target_emotion=self.target_emotion, items=b["items"])
        total = torch.zeros((), device=self.device)
        logs = {}
        for name, lam in self.terms.items():
            v = L.TERMS[name](batch)
            total = total + lam * v
            logs[f"loss_{name}"] = float(v.detach())
        logs["xhat_t"] = float(t.float().mean())
        return total, logs
