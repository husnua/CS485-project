"""Neutral SD1.5 training portraits for the new loss (proposal §IV "Data").

  python -m emoslider.train_data --out C:/.../train_portraits --n 400

Women and men, training ages only (never 25/45/65), seeds 10000+ (never test/validation seeds), neutral prompt.
For each portrait we store what the loss terms need, so training never runs the pipeline or the face networks
on the neutral image again:

  <out>/index.json             list of {id, seed, age, gender, prompt, box}
  <out>/latents.pt             (N, 4, 64, 64) float16 clean latents x0 (VAE-encoded space, unscaled pipeline output)
  <out>/images/<id>.png        the decoded portrait (for checking / LPIPS reference)
  <out>/masks/<id>.png         face mask (face parts, no hair), 0/255, 512×512 — M and "outside the face"

box = Haar face box with 20% padding (as in the pilot), [x0, y0, x1, y1] in pixels, or null if no face.
Portraits without a face are kept in the folder but skipped by the loader.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from . import metrics as M
from .generate import load_pipeline
from .protocol import load_protocol, prompt, train_seeds


@torch.no_grad()
def make(out: Path, n: int, batch_size: int = 4, dtype: str | None = None):
    protocol = load_protocol()
    pipe = load_pipeline(protocol, dtype=dtype)
    parser = M.FaceParser()
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    ages, genders = protocol["train_ages"], protocol["train_genders"]
    items = []
    for i, s in enumerate(train_seeds(protocol, n)):
        items.append(dict(id=f"p{s}", seed=s, age=ages[(i // len(genders)) % len(ages)],
                          gender=genders[i % len(genders)]))
    lat_all = []
    kw = dict(num_inference_steps=protocol["steps"], guidance_scale=protocol["guidance_scale"],
              height=protocol["image_size"], width=protocol["image_size"])
    neg = protocol["negative_prompt"]
    for b in tqdm(range(0, n, batch_size), desc="portraits"):
        batch = items[b:b + batch_size]
        texts = [prompt(protocol, it["age"], it["gender"], "neutral") for it in batch]
        for _ in range(3):  # NaN guard, fresh generators each try
            gens = [torch.Generator("cpu").manual_seed(it["seed"]) for it in batch]
            lat = pipe(texts, negative_prompt=[neg] * len(batch), generator=gens, output_type="latent", **kw).images
            if not torch.isnan(lat).any():
                break
        else:
            raise RuntimeError(f"NaN latents for seeds {[it['seed'] for it in batch]}")
        x = pipe.vae.decode(lat / pipe.vae.config.scaling_factor).sample
        imgs = pipe.image_processor.numpy_to_pil(((x.float() / 2 + 0.5).clamp(0, 1)).permute(0, 2, 3, 1).cpu().numpy())
        masks = parser.face_mask(parser.parse(imgs))
        for it, t, img, m, l in zip(batch, texts, imgs, masks, lat):
            it["prompt"] = t
            box = M.face_box(img)
            it["box"] = [int(v) for v in box] if box is not None else None
            img.save(out / "images" / f"{it['id']}.png")
            Image.fromarray((m * 255).astype(np.uint8)).save(out / "masks" / f"{it['id']}.png")
            lat_all.append(l.to(torch.float16).cpu())
    torch.save(torch.stack(lat_all), out / "latents.pt")
    (out / "index.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    n_face = sum(it["box"] is not None for it in items)
    print(f"{n} portraits, {n_face} with a face → {out}")


class PortraitSet:
    """Loads the cache written by make(); yields only portraits with a detected face."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        items = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        lat = torch.load(self.root / "latents.pt")
        keep = [i for i, it in enumerate(items) if it.get("box")]
        self.items = [items[i] for i in keep]
        self.latents = lat[keep]
        self._mask_cache: dict[str, torch.Tensor] = {}

    def __len__(self):
        return len(self.items)

    def mask(self, i: int) -> torch.Tensor:
        """(1, H, W) float face mask in {0,1}."""
        key = self.items[i]["id"]
        if key not in self._mask_cache:
            m = np.asarray(Image.open(self.root / "masks" / f"{key}.png"), dtype=np.float32) / 255.0
            self._mask_cache[key] = torch.from_numpy(m)[None]
        return self._mask_cache[key]

    def batch(self, idx: list[int], device):
        return dict(
            latents=self.latents[idx].to(device),
            prompts=[self.items[i]["prompt"] for i in idx],
            boxes=torch.tensor([self.items[i]["box"] for i in idx], dtype=torch.float32, device=device),
            masks=torch.stack([self.mask(i) for i in idx]).to(device),
            items=[self.items[i] for i in idx],
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"])
    a = ap.parse_args()
    make(Path(a.out), a.n, a.batch_size, a.dtype)


if __name__ == "__main__":
    main()
