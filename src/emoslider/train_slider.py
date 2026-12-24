"""Train a text Concept Slider (vanilla L_CS) on SD1.5 — our baseline and the base of the new method.

  python -m emoslider.train_slider --config configs/sliders/vanilla_angry.yaml --out C:/.../ckpt

Per step (Gandikota et al., ECCV 2024, text sliders):
  1. pick a training prompt (random training age/gender, never 25/45/65) and a direction s ∈ {+1, -1}
  2. with the slider at scale s, denoise random noise for k ~ U[1, K-1] of K DDIM steps (CFG) → x_t
  3. frozen SD1.5 (slider off): ε_target, ε_pos, ε_neg at x_t
  4. slider at scale s:  ε_θ(x_t, c_target)  →  MSE to  ε_target + s·η·(ε_pos − ε_neg)

The new loss (Stage 4): add an `xhat:` block to the config (see configs/sliders/new_angry_example.yaml); the
terms live in losses.py and run on decoded x̂₀ images from xhat.py.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from tqdm.auto import trange

from .lora import SliderNetwork
from .protocol import load_protocol, prompt

DEFAULTS = dict(
    name="slider", target_emotion="angry",
    positive="angry", negative="neutral", target="neutral",  # words put into the protocol prompt's {emotion}
    prompt_mode="templated",  # templated: protocol prompt with training ages/genders; simple: "a photo of a person, <word> facial expression"
    eta=4.0, rank=4, alpha=1.0, train_method="noxattn", lr=2e-4, steps=1000, batch_size=1,
    max_denoising_steps=50, denoise_cfg=3.0, bidirectional=True, save_every=250, seed=0, dtype="bfloat16",
    gradient_checkpointing=True, resolution=512,
    # time gate g(t) as a step function (Stage 5): slider off for the first fraction of the denoising chain, and L_CS
    # only trained at later steps. 0.2 ≈ `generate --slider-start 5` of 25 steps (t ≲ 800).
    slider_start_frac=0.0,
)


def make_prompts(cfg, protocol, rng):
    if cfg["prompt_mode"] == "simple":
        t = "a photo of a person, {} facial expression"
        return t.format(cfg["target"]), t.format(cfg["positive"]), t.format(cfg["negative"])
    age = rng.choice(protocol["train_ages"])
    g = rng.choice(protocol["train_genders"])
    return (prompt(protocol, age, g, cfg["target"]), prompt(protocol, age, g, cfg["positive"]),
            prompt(protocol, age, g, cfg["negative"]))


def load_models(protocol, dtype, device):
    from diffusers import DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    mid = protocol["model_id"]
    tok = CLIPTokenizer.from_pretrained(mid, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(mid, subfolder="text_encoder", variant="fp16", dtype=dtype).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(mid, subfolder="unet", variant="fp16", dtype=dtype).to(device)
    sched = DDIMScheduler.from_pretrained(mid, subfolder="scheduler")
    unet.requires_grad_(False)
    te.requires_grad_(False)
    return tok, te, unet, sched


@torch.no_grad()
def encode(tok, te, texts, device):
    ids = tok(texts, padding="max_length", max_length=tok.model_max_length, truncation=True,
              return_tensors="pt").input_ids.to(device)
    return te(ids)[0]


def train(cfg: dict, out_dir: Path, extra_loss_fn=None, log_every: int = 25):
    cfg = {**DEFAULTS, **cfg}
    device = "cuda"
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["dtype"]]
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    protocol = load_protocol()
    tok, te, unet, sched = load_models(protocol, dtype, device)
    if cfg["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
        unet.train()  # checkpointing is only active in train mode; SD UNet has no dropout/BN in use
    net = SliderNetwork(unet, rank=cfg["rank"], alpha=cfg["alpha"], train_method=cfg["train_method"])
    opt = torch.optim.AdamW(list(net.trainable_parameters()), lr=cfg["lr"])
    uncond = encode(tok, te, [""], device)
    if extra_loss_fn is None and cfg.get("xhat"):
        from .xhat import XHatLoss

        extra_loss_fn = XHatLoss(cfg, tok, te, protocol["model_id"], dtype, device)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{cfg['name']}_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log = open(out_dir / f"{cfg['name']}_log.csv", "a", encoding="utf-8")
    K = cfg["max_denoising_steps"]
    lat_side = cfg["resolution"] // 8
    t0 = time.time()
    bar = trange(1, cfg["steps"] + 1, desc=cfg["name"])
    for step in bar:
        B = cfg["batch_size"]
        trip = [make_prompts(cfg, protocol, rng) for _ in range(B)]
        c_tgt = encode(tok, te, [p[0] for p in trip], device)
        c_pos = encode(tok, te, [p[1] for p in trip], device)
        c_neg = encode(tok, te, [p[2] for p in trip], device)
        s = rng.choice([1.0, -1.0]) if cfg["bidirectional"] else 1.0
        k0 = max(1, round(cfg["slider_start_frac"] * K))
        k = rng.randint(k0, K - 1)

        # 2. partial denoising with the slider on (no grad)
        sched.set_timesteps(K, device=device)
        x = torch.randn(B, 4, lat_side, lat_side, device=device, dtype=dtype) * sched.init_noise_sigma
        net.set_multiplier(s)
        with torch.no_grad():
            cond2 = torch.cat([uncond.expand(B, -1, -1), c_tgt])
            for i, t in enumerate(sched.timesteps[:k]):
                net.set_multiplier(s if i >= k0 or cfg["slider_start_frac"] == 0 else 0.0)
                e = unet(torch.cat([x, x]), t, encoder_hidden_states=cond2).sample
                eu, ec = e.chunk(2)
                x = sched.step(eu + cfg["denoise_cfg"] * (ec - eu), t, x).prev_sample
            t = sched.timesteps[k]
            # 3. frozen-model targets
            net.set_multiplier(0.0)
            e3 = unet(torch.cat([x, x, x]), t, encoder_hidden_states=torch.cat([c_tgt, c_pos, c_neg])).sample.float()
            e_tgt, e_pos, e_neg = e3.chunk(3)
            target = e_tgt + s * cfg["eta"] * (e_pos - e_neg)
        # 4. slider prediction
        net.set_multiplier(s)
        pred = unet(x, t, encoder_hidden_states=c_tgt).sample.float()
        loss_cs = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss_cs.backward()  # backward per part: the two graphs never sit in memory together
        del pred
        loss = float(loss_cs)
        extra = {}
        if extra_loss_fn is not None:
            l2, extra = extra_loss_fn(net=net, unet=unet, x_t=x, t=t, c_tgt=c_tgt, s=s, step=step, cfg=cfg)
            if l2.requires_grad:
                l2.backward()
            loss += float(l2)
        opt.step()
        net.set_multiplier(0.0)

        if step % log_every == 0 or step == 1:
            row = dict(step=step, loss=float(loss), loss_cs=float(loss_cs), s=s, k=k, sec=round(time.time() - t0, 1),
                       mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), **{a: float(b) for a, b in extra.items()})
            log.write(json.dumps(row) + "\n")
            log.flush()
            bar.set_postfix(loss=f"{float(loss_cs):.4f}", mem=f"{row['mem_gb']}G")
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            net.save(out_dir / f"{cfg['name']}_step{step}.safetensors", extra={"config": json.dumps(cfg)})
    final = out_dir / f"{cfg['name']}.safetensors"
    net.save(final, extra={"config": json.dumps(cfg)})
    log.close()
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="checkpoint folder (outside git; Drive on Colab)")
    ap.add_argument("--steps", type=int, help="override steps (smoke test)")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.steps:
        cfg["steps"] = args.steps
        cfg["save_every"] = min(cfg.get("save_every", args.steps), args.steps)
    print("saved:", train(cfg, Path(args.out)))


if __name__ == "__main__":
    main()
