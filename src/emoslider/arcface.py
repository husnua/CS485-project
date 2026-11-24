"""ArcFace IResNet-100 (training-only identity network φ for the λ_id term, issue #4).

Architecture: insightface `iresnet` (MIT licence, https://github.com/deepinsight/insightface, arcface_torch).
Weights: CVLface ArcFace IR101 trained on WebFace4M, Hugging Face `minchul/cvlface_arcface_ir101_webface4m`
(model.safetensors, keys prefixed `model.net.`). Input: RGB face crop, 112×112, values in [-1, 1].
Evaluation uses FaceNet (VGGFace2) instead, so the identity metric is not the function we optimise (D7).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

HF_REPO = "minchul/cvlface_arcface_ir101_webface4m"


def conv3x3(i, o, stride=1):
    return nn.Conv2d(i, o, 3, stride, 1, bias=False)


class IBasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-5)
        self.conv1 = conv3x3(inplanes, planes)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-5)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-5)
        self.downsample = downsample

    def forward(self, x):
        out = self.bn3(self.conv2(self.prelu(self.bn2(self.conv1(self.bn1(x))))))
        return out + (self.downsample(x) if self.downsample is not None else x)


class IResNet(nn.Module):
    def __init__(self, layers=(3, 13, 30, 3), num_features=512):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, eps=1e-5)
        self.prelu = nn.PReLU(64)
        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1])
        self.layer3 = self._make_layer(256, layers[2])
        self.layer4 = self._make_layer(512, layers[3])
        self.bn2 = nn.BatchNorm2d(512, eps=1e-5)
        self.dropout = nn.Dropout(0.0)
        self.fc = nn.Linear(512 * 7 * 7, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-5)

    def _make_layer(self, planes, blocks):
        down = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, 2, bias=False), nn.BatchNorm2d(planes, eps=1e-5))
        layers = [IBasicBlock(self.inplanes, planes, 2, down)]
        self.inplanes = planes
        layers += [IBasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.prelu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.bn2(x), 1)
        return self.features(self.fc(self.dropout(x)))


def load_arcface(device="cuda") -> IResNet:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    sd = load_file(hf_hub_download(HF_REPO, "model.safetensors"))
    sd = {k[len("model.net."):]: v for k, v in sd.items() if k.startswith("model.net.")}
    net = IResNet()
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"ArcFace weights do not match: missing={missing[:5]} unexpected={unexpected[:5]}")
    net.eval().requires_grad_(False)
    return net.to(device)


def embed(net: IResNet, crops: torch.Tensor) -> torch.Tensor:
    """crops: (B,3,H,W) in [-1,1] (any size) → L2-normalised (B,512) embeddings, differentiable."""
    x = F.interpolate(crops.float(), size=(112, 112), mode="bilinear", align_corners=False, antialias=True)
    return F.normalize(net(x), dim=1)
