"""CelebA attribute classifier s (training-only network for the λ_attr term, issue #5).

  python -m emoslider.train_attr --out CKPT_DIR [--epochs 2] [--limit 20000]

Data: CelebA (Liu et al., ICCV 2015; https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html — non-commercial research use)
via the Hugging Face copy `tpremoli/CelebA-attrs` (aligned 178×218 images + 40 attributes).
Model: ImageNet ResNet-18, 5 sigmoid outputs: Young, Male, Gray_Hair, Receding_Hairline, No_Beard.
Input of the saved model: RGB face crop in [-1, 1], any size (resized to 128) — the same crops the loss uses.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ATTRS = ["Young", "Male", "Gray_Hair", "Receding_Hairline", "No_Beard"]
HF_DATASET = "tpremoli/CelebA-attrs"
SIZE = 128
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class AttrNet(nn.Module):
    """ResNet-18 → 5 logits. forward() takes crops in [-1, 1]."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        import torchvision

        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = torchvision.models.resnet18(weights=w)
        self.net.fc = nn.Linear(512, len(ATTRS))

    def forward(self, x):
        x = F.interpolate(x.float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
        x = ((x + 1) / 2 - _MEAN.to(x.device)) / _STD.to(x.device)
        return self.net(x)


def load_attr_net(path: str | Path, device="cuda") -> AttrNet:
    net = AttrNet(pretrained=False)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval().requires_grad_(False).to(device)


def _face_crop(img):
    """CelebA aligned 178×218 → square face crop roughly like our Haar crops (face + ~20% margin)."""
    img = img.convert("RGB")
    w, h = img.size
    side = int(w * 0.85)
    left = (w - side) // 2
    top = int(h * 0.20)
    return img.crop((left, top, left + side, top + side)).resize((SIZE, SIZE))


class CelebATorch(torch.utils.data.Dataset):
    def __init__(self, hf_split, train: bool):
        self.ds, self.train = hf_split, train

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        r = self.ds[i]
        x = torch.from_numpy(np.asarray(_face_crop(r["image"]), dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)
        if self.train:
            if torch.rand(1) < 0.5:
                x = x.flip(2)
            x = (x * (0.8 + 0.4 * torch.rand(1)) + 0.2 * (torch.rand(1) - 0.5)).clamp(-1, 1)  # contrast / brightness
            if torch.rand(1) < 0.15:  # SD portraits are sometimes black-and-white
                x = x.mean(0, keepdim=True).expand(3, -1, -1).clone()
        y = torch.tensor([float(r[a] > 0) if not isinstance(r[a], bool) else float(r[a]) for a in ATTRS])
        return x, y


def main():
    from datasets import load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, help="use only n training images (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    ds = load_dataset(HF_DATASET)
    tr, va = ds["train"], ds["validation"]
    if a.limit:
        tr = tr.select(range(a.limit))
        va = va.select(range(min(a.limit // 5, len(va))))
    dl = torch.utils.data.DataLoader(CelebATorch(tr, True), a.batch_size, shuffle=True, num_workers=a.workers,
                                     drop_last=True, persistent_workers=a.workers > 0)
    dv = torch.utils.data.DataLoader(CelebATorch(va, False), a.batch_size, num_workers=a.workers)
    net = AttrNet(pretrained=True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * len(dl))
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        for i, (x, y) in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(net(x.to(dev)).float(), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if i % 100 == 0:
                print(f"ep {ep} it {i}/{len(dl)} loss {float(loss):.4f} {time.time() - t0:.0f}s", flush=True)
        net.eval()
        correct, n, pos = torch.zeros(len(ATTRS)), 0, torch.zeros(len(ATTRS))
        with torch.no_grad():
            for x, y in dv:
                p = (net(x.to(dev)).float().sigmoid().cpu() > 0.5).float()
                correct += (p == y).sum(0)
                pos += y.sum(0)
                n += len(y)
        acc = {k: round(float(v / n), 4) for k, v in zip(ATTRS, correct)}
        base = {k: round(float(max(p / n, 1 - p / n)), 4) for k, p in zip(ATTRS, pos)}
        print(f"epoch {ep} val acc {acc} (majority baseline {base})", flush=True)
    torch.save(net.state_dict(), out / "attr_resnet18.pt")
    (out / "attr_resnet18.json").write_text(json.dumps(dict(attrs=ATTRS, val_acc=acc, majority=base, epochs=a.epochs,
                                                            n_train=len(tr), dataset=HF_DATASET), indent=1))
    print("saved", out / "attr_resnet18.pt")


if __name__ == "__main__":
    main()
