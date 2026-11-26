"""LibreFace AU intensity model (Chang et al., WACV 2024) — differentiable, for the AU loss term (issue #3).

We reuse only LibreFace's "combined" ResNet-18 (encoder + AU-intensity head, DISFA labels) and its released
weights; the libreface pip package itself pins torch 2.0 / dlib / mediapipe, so we do not install it.
Licence: USC Research Licence (educational, research, non-profit use).
Weights: Google Drive id 1CbnBr8OBt8Wb73sL1ENcrtrWAFWSSRv0 (`combined_resnet.pt`, same file the package downloads),
cached in ~/.cache/cs485/libreface_combined_resnet.pt (needs `pip install gdown` the first time).

Input: RGB face crops in [-1,1]; LibreFace expects aligned faces resized to 256 and centre-cropped to 224 with
ImageNet normalisation — we use our fixed Haar-box crop instead of landmark alignment (same crop for on/off).
Output: intensities 0–5 for AUs 1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

AUS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
EMOTION_AUS = {"angry": [4, 5, 17], "sad": [1, 4, 15], "happy": [6, 12]}  # proposal §III; happy = AU6+12 (Duchenne)
GDRIVE_ID = "1CbnBr8OBt8Wb73sL1ENcrtrWAFWSSRv0"
CACHE = Path.home() / ".cache" / "cs485" / "libreface_combined_resnet.pt"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class LibreFaceAU(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision

        r = torchvision.models.resnet18(weights=None)
        self.encoder = nn.Sequential(*list(r.children())[:-1])
        self.classifier = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
                                        nn.Linear(128, len(AUS)), nn.Sigmoid())

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """crops (B,3,H,W) in [-1,1] → AU intensities (B,12) in [0,5]."""
        x = F.interpolate(crops.float(), size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
        x = x[:, :, 16:240, 16:240]  # centre crop 224
        x = ((x + 1) / 2 - _MEAN.to(x.device)) / _STD.to(x.device)
        return self.classifier(self.encoder(x).flatten(1)) * 5.0


def load_au_model(device="cuda") -> LibreFaceAU:
    if not CACHE.exists():
        import gdown

        CACHE.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=GDRIVE_ID, output=str(CACHE), quiet=True)
    sd = torch.load(CACHE, map_location="cpu", weights_only=True)["model"]
    sd = {k: v for k, v in sd.items() if k.startswith(("encoder.", "classifier."))}
    m = LibreFaceAU()
    m.load_state_dict(sd, strict=True)
    return m.eval().requires_grad_(False).to(device)


def au_index(au: int) -> int:
    return AUS.index(au)
