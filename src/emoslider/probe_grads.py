"""Measure how strongly each loss term pulls on the slider, to choose λ (D14).

  python -m emoslider.probe_grads --config configs/sliders/new_angry.yaml --lora CKPT/vanilla_angry.safetensors --n 8

At a freshly initialised slider x̂_on == x̂_off, so identity / attribute / LPIPS terms have zero gradient. We therefore
load a trained vanilla slider and measure, over n random draws, the gradient norm w.r.t. the LoRA weights of
L_CS and of every enabled term (λ = 1). Suggested λ_k ≈ ratio · |∇L_CS| / |∇term_k|.
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import losses as L
from .lora import SliderNetwork
from .protocol import load_protocol
from .train_slider import DEFAULTS, encode, load_models, make_prompts
from .xhat import XHatBatch, XHatLoss


def grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, allow_unused=True)
    return float(sum((x.float() ** 2).sum() for x in g if x is not None) ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--ratio", type=float, default=1.0, help="target |λ∇term| / |∇L_CS|")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = {**DEFAULTS, **yaml.safe_load(f)}
    for v in cfg["xhat"]["terms"].values():  # probe every listed term with λ = 1
        if isinstance(v, dict):
            v["lambda"] = 1.0
    cfg["xhat"]["terms"] = {k: (v if isinstance(v, dict) else 1.0) for k, v in cfg["xhat"]["terms"].items()}
    dev, dtype = "cuda", torch.bfloat16
    protocol = load_protocol()
    tok, te, unet, sched = load_models(protocol, dtype, dev)
    unet.enable_gradient_checkpointing()
    unet.train()
    net = SliderNetwork(unet, rank=cfg["rank"], alpha=cfg["alpha"], train_method=cfg["train_method"])
    net.load(a.lora)
    params = list(net.trainable_parameters())
    xl = XHatLoss(cfg, tok, te, protocol["model_id"], dtype, dev)
    rng = random.Random(0)
    uncond = encode(tok, te, [""], dev)
    norms = {k: [] for k in ["L_CS", *xl.terms]}
    values = {k: [] for k in xl.terms}
    for it in range(a.n):
        s = 1.0 if it % 2 == 0 else -1.0
        # L_CS gradient (same recipe as train_slider, k fixed in the middle)
        tgt, pos, neg = make_prompts(cfg, protocol, rng)
        c_t, c_p, c_n = (encode(tok, te, [x], dev) for x in (tgt, pos, neg))
        sched.set_timesteps(cfg["max_denoising_steps"], device=dev)
        k = rng.randint(1, cfg["max_denoising_steps"] - 1)
        x = torch.randn(1, 4, 64, 64, device=dev, dtype=dtype)
        with torch.no_grad():
            net.set_multiplier(s)
            for t in sched.timesteps[:k]:
                e = unet(torch.cat([x, x]), t, encoder_hidden_states=torch.cat([uncond, c_t])).sample
                eu, ec = e.chunk(2)
                x = sched.step(eu + cfg["denoise_cfg"] * (ec - eu), t, x).prev_sample
            t = sched.timesteps[k]
            net.set_multiplier(0.0)
            e3 = unet(torch.cat([x, x, x]), t, encoder_hidden_states=torch.cat([c_t, c_p, c_n])).sample.float()
            e_t, e_p, e_n = e3.chunk(3)
            target = e_t + s * cfg["eta"] * (e_p - e_n)
        net.set_multiplier(s)
        lcs = F.mse_loss(unet(x, t, encoder_hidden_states=c_t).sample.float(), target)
        norms["L_CS"].append(grad_norm(lcs, params))
        # each x̂ term separately on one shared x̂ draw
        xl.terms_backup = dict(xl.terms)
        for name in list(xl.terms_backup):
            xl.terms = {name: 1.0}
            xl.rng = random.Random(1000 + it)  # same portrait / t for every term in this iteration
            torch.manual_seed(1000 + it)
            v, _ = xl(net=net, unet=unet, s=s, step=it + 1)
            values[name].append(float(v))
            norms[name].append(grad_norm(v, params) if v.requires_grad else 0.0)
        xl.terms = xl.terms_backup
        net.set_multiplier(0.0)
        print(f"iter {it} s={s:+.0f} " + " ".join(f"{k}={norms[k][-1]:.2e}" for k in norms), flush=True)
    base = np.mean(norms["L_CS"])
    print("\nterm            value(mean)  |grad|(mean)  suggested λ (ratio %.2f)" % a.ratio)
    print(f"{'L_CS':15s} {'':11s}  {base:.3e}")
    for k in xl.terms:
        g = np.mean(norms[k])
        lam = a.ratio * base / g if g > 0 else float("nan")
        print(f"{k:15s} {np.mean(values[k]):11.4f}  {g:.3e}    {lam:.3g}")


if __name__ == "__main__":
    main()
