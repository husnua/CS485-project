"""Image-based Concept Slider (Gandikota et al., ECCV 2024, §image sliders) — D9 fallback for the sad slider.

  python -m emoslider.train_image_slider --config configs/sliders/image_sad.yaml --out CKPT

Training data: a few (4–6) pairs of the SAME person, neutral (negative side) and sad (positive side).
Per step: pick a pair, encode both images, add the SAME noise ε at the same timestep t, then
  slider at +s on the sad image     → predict ε    (loss_pos)
  slider at −s on the neutral image → predict ε    (loss_neg)
loss = (loss_pos + loss_neg) / 2. Because everything except the expression is shared within a pair, the LoRA
learns the expression direction only. The prompt is the protocol's neutral portrait prompt (no age/gender word
by default), so the slider is used exactly like the text sliders at inference time.

KDEF images are NOT redistributable: keep them on your own machine, never in git or on the shared Drive.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from tqdm.auto import trange

from . import metrics as M
from .lora import SliderNetwork
from .train_slider import encode, load_models

DEFAULTS = dict(
    name="image_slider", target_emotion="sad", prompt="a photo of a person, facial expression",
    rank=4, alpha=1.0, train_method="noxattn", lr=2e-4, steps=1000, scale_min=1.0, scale_max=1.0,
    t_min=0, t_max=999, save_every=250, seed=0, dtype="bfloat16", gradient_checkpointing=True, resolution=512,
    kdef_auto=0,      # >0: ignore kdef_ids, take the n KDEF people with the clearest target expression (LibreFace, n/2 per sex)
    pairs_json=None,  # pairs written by `sad_search pairs` (SD1.5's own images, already aligned)
    crop=True,        # False: images are already aligned portraits, only resize
    loss_mask=False,  # True: noise-prediction loss only inside the face (union of both face masks), not hair/clothes/background
    face_pad=1.0,  # crop = face box enlarged by this fraction on each side (head-and-shoulders like our portraits)
)


def square_face_crop(img: Image.Image, pad: float, size: int) -> Image.Image:
    """Square crop centred on the Haar face, `pad`×face-size margin; falls back to a centre crop."""
    img = img.convert("RGB")
    box = M.face_box(img)
    W, H = img.size
    if box is None:
        side = min(W, H)
        cx, cy = W / 2, H / 2
    else:
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = min(max(x1 - x0, y1 - y0) * (1 + 2 * pad), min(W, H))
    left = int(np.clip(cx - side / 2, 0, W - side))
    top = int(np.clip(cy - side / 2, 0, H - side))
    return img.crop((left, top, left + int(side), top + int(side))).resize((size, size), Image.BICUBIC)


@torch.no_grad()
def encode_images(vae, imgs: list[Image.Image], device, dtype) -> torch.Tensor:
    x = torch.stack([torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1) for im in imgs])
    lat = vae.encode(x.to(device, dtype)).latent_dist.mean
    return lat * vae.config.scaling_factor


KDEF_CODE = {"sad": "SA", "angry": "AN", "happy": "HA", "afraid": "AF", "disgusted": "DI", "surprised": "SU"}


def kdef_pairs(root: str | Path, ids: list[str], emotion: str, session: str = "A", angle: str = "S") -> list[dict]:
    """KDEF file names: <session><F|M><nn><EXPR><ANGLE>.JPG, e.g. AF01NES.JPG (neutral) / AF01SAS.JPG (sad),
    stored as <root>/<session><F|M><nn>/<file>. ids like 'F01', 'M05'."""
    root = Path(root)
    out = []
    for i in ids:
        folder = root / f"{session}{i}"
        out.append(dict(neutral=str(folder / f"{session}{i}NE{angle}.JPG"),
                        emotion=str(folder / f"{session}{i}{KDEF_CODE[emotion]}{angle}.JPG")))
    return out


def train(cfg: dict, out_dir: Path, log_every: int = 25):
    from diffusers import AutoencoderKL, DDPMScheduler

    from .protocol import load_protocol

    cfg = {**DEFAULTS, **cfg}
    import os

    if cfg["pairs_json"]:
        pj = Path(os.path.expandvars(cfg["pairs_json"]))
        cfg["pairs"] = [{k: str(pj.parent / p[k]) for k in ("neutral", "emotion")}
                        for p in json.loads(pj.read_text(encoding="utf-8"))]
    elif cfg["kdef_auto"]:
        from .sad_search import clearest_kdef

        cfg["kdef_ids"] = clearest_kdef(os.path.expandvars(cfg["kdef_root"]), cfg["target_emotion"], cfg["kdef_auto"])
        print("KDEF ids:", cfg["kdef_ids"])
    if cfg.get("kdef_ids") and not cfg["pairs_json"]:
        cfg["pairs"] = kdef_pairs(os.path.expandvars(cfg["kdef_root"]), cfg["kdef_ids"], cfg["target_emotion"])
    missing = [p[k] for p in cfg["pairs"] for k in ("neutral", "emotion") if not Path(p[k]).exists()]
    if missing:
        raise FileNotFoundError(f"missing pair images: {missing[:4]}")
    device = "cuda"
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["dtype"]]
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    protocol = load_protocol()
    tok, te, unet, _ = load_models(protocol, dtype, device)
    sched = DDPMScheduler.from_pretrained(protocol["model_id"], subfolder="scheduler")
    alphas = sched.alphas_cumprod.to(device)

    # data: encode all pairs once, then free the VAE
    vae = AutoencoderKL.from_pretrained(protocol["model_id"], subfolder="vae", variant="fp16", dtype=dtype).to(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # KDEF crops are KDEF stimuli: save them only to an explicitly given LOCAL folder, never next to the checkpoint
    # (the checkpoint folder may be the shared Drive).
    crops_dir = Path(cfg["save_crops_dir"]) if cfg.get("save_crops_dir") else None
    if crops_dir:
        crops_dir.mkdir(parents=True, exist_ok=True)
    neg_imgs, pos_imgs = [], []
    for i, p in enumerate(cfg["pairs"]):
        n, s = (square_face_crop(Image.open(p[k]), cfg["face_pad"], cfg["resolution"]) if cfg["crop"] else
                Image.open(p[k]).convert("RGB").resize((cfg["resolution"],) * 2, Image.BICUBIC)
                for k in ("neutral", "emotion"))
        if crops_dir:
            n.save(crops_dir / f"{cfg['name']}_{i}_neutral.png")
            s.save(crops_dir / f"{cfg['name']}_{i}_emotion.png")
        neg_imgs.append(n)
        pos_imgs.append(s)
    lat_neg = encode_images(vae, neg_imgs, device, dtype)
    lat_pos = encode_images(vae, pos_imgs, device, dtype)
    weight = None
    if cfg["loss_mask"]:
        parser = M.FaceParser()
        m = torch.maximum(M.soft_face_mask(parser, neg_imgs), M.soft_face_mask(parser, pos_imgs))
        weight = F.interpolate(m, size=lat_pos.shape[-2:], mode="area").to(device)
        assert (weight.sum((1, 2, 3)) > 0).all(), "a training pair has no face mask"
        del parser
    del vae
    torch.cuda.empty_cache()

    if cfg["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
        unet.train()
    net = SliderNetwork(unet, rank=cfg["rank"], alpha=cfg["alpha"], train_method=cfg["train_method"])
    opt = torch.optim.AdamW(list(net.trainable_parameters()), lr=cfg["lr"])
    cond = encode(tok, te, [cfg["prompt"]], device)
    xhat = None
    if cfg.get("xhat"):  # our method: same x̂₀ loss terms as the text sliders (xhat.py / losses.py)
        from .xhat import XHatLoss

        xhat = XHatLoss(cfg, tok, te, protocol["model_id"], dtype, device)

    (out_dir / f"{cfg['name']}_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log = open(out_dir / f"{cfg['name']}_log.csv", "a", encoding="utf-8")
    t0 = time.time()
    bar = trange(1, cfg["steps"] + 1, desc=cfg["name"])
    for step in bar:
        i = rng.randrange(len(cfg["pairs"]))
        scale = rng.uniform(cfg["scale_min"], cfg["scale_max"])
        t = torch.randint(cfg["t_min"], cfg["t_max"] + 1, (1,), device=device)
        a = alphas[t].view(1, 1, 1, 1)
        noise = torch.randn_like(lat_pos[i:i + 1], dtype=torch.float32)

        def noisy(z):
            return (a.sqrt() * z.float() + (1 - a).sqrt() * noise).to(dtype)

        def mse(pred):
            if weight is None:
                return F.mse_loss(pred, noise)
            w = weight[i:i + 1]
            return ((pred - noise) ** 2 * w).sum() / (w.sum() * pred.shape[1])

        opt.zero_grad(set_to_none=True)
        net.set_multiplier(scale)
        loss_pos = mse(unet(noisy(lat_pos[i:i + 1]), t, encoder_hidden_states=cond).sample.float())
        (loss_pos / 2).backward()
        net.set_multiplier(-scale)
        loss_neg = mse(unet(noisy(lat_neg[i:i + 1]), t, encoder_hidden_states=cond).sample.float())
        (loss_neg / 2).backward()
        extra = {}
        if xhat is not None:  # alternate the slider direction for the x̂ terms (AU term only acts on s > 0)
            l2, extra = xhat(net=net, unet=unet, s=scale if step % 2 else -scale, step=step)
            if l2.requires_grad:
                l2.backward()
        opt.step()
        net.set_multiplier(0.0)

        if step % log_every == 0 or step == 1:
            row = dict(step=step, loss=(float(loss_pos) + float(loss_neg)) / 2, loss_pos=float(loss_pos),
                       loss_neg=float(loss_neg), pair=i, t=int(t), sec=round(time.time() - t0, 1),
                       mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), **extra)
            log.write(json.dumps(row) + "\n")
            log.flush()
            bar.set_postfix(loss=f"{row['loss']:.4f}", mem=f"{row['mem_gb']}G")
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            net.save(out_dir / f"{cfg['name']}_step{step}.safetensors", extra={"config": json.dumps(cfg)})
    final = out_dir / f"{cfg['name']}.safetensors"
    net.save(final, extra={"config": json.dumps(cfg)})
    log.close()
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.steps:
        cfg["steps"] = args.steps
        cfg["save_every"] = min(cfg.get("save_every", args.steps), args.steps)
    print("saved:", train(cfg, Path(args.out)))


if __name__ == "__main__":
    main()
