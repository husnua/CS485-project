"""Slider LoRA for the SD1.5 UNet.

Own small implementation instead of peft, so that Phase 5 can multiply every LoRA output by g(t)·M
(a spatial face mask and a per-timestep weight) without patching a library.

A slider at scale s adds  s · (alpha/rank) · up(down(x)) · gate  to each wrapped Linear layer.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, network: "SliderNetwork", rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.network = [network]  # list: keep the network out of this module's children / state_dict
        # LoRA weights stay float32 on the base layer's device, whatever dtype the frozen UNet uses.
        # Do not call .to(dtype) on the network: that would also cast the wrapped base layers.
        dev = base.weight.device
        self.down = nn.Linear(base.in_features, rank, bias=False, device=dev, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)  # starts as identity: slider off at init
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        net = self.network[0]
        if net.multiplier == 0:
            return out
        delta = self.up(self.down(x.to(self.down.weight.dtype))) * (self.scale * net.multiplier)
        gate = net.gate_for(x)
        if gate is not None:
            delta = delta * gate
        return out + delta.to(out.dtype)


class SliderNetwork(nn.Module):
    """Wraps Linear layers in the UNet transformer blocks.

    train_method:
      'noxattn' — everything in transformer blocks except cross-attention (Concept Sliders default for SD)
      'selfattn' — only self-attention q/k/v/out
      'full'     — all transformer-block Linear layers, including cross-attention
    """

    def __init__(self, unet: nn.Module, rank: int = 4, alpha: float = 1.0, train_method: str = "noxattn"):
        super().__init__()
        self.multiplier = 0.0
        self.rank, self.alpha, self.train_method = rank, alpha, train_method
        self._mask: torch.Tensor | None = None  # (B,1,H,W) in [0,1], latent or image resolution
        self._mask_cache: dict[int, torch.Tensor] = {}
        self.time_gate: torch.Tensor | float | None = None  # g(t): scalar or (B,) tensor, set per step
        self.lora_modules = nn.ModuleDict()

        targets = []
        for name, module in unet.named_modules():
            if "transformer_blocks" not in name or not isinstance(module, nn.Linear):
                continue
            if train_method == "noxattn" and "attn2" in name:
                continue
            if train_method == "selfattn" and not ("attn1" in name and name.split(".")[-1] in ("to_q", "to_k", "to_v", "0")):
                continue
            targets.append(name)

        for name in targets:
            parent_name, child = name.rsplit(".", 1)
            parent = unet.get_submodule(parent_name)
            base = getattr(parent, child)
            lora = LoRALinear(base, self, rank, alpha)
            setattr(parent, child, lora)
            self.lora_modules[name.replace(".", "__")] = lora
        if not targets:
            raise RuntimeError("no Linear layers matched; is this an SD UNet?")

    # ---- trainable parameters / io ------------------------------------------------------------
    def trainable_parameters(self):
        for m in self.lora_modules.values():
            yield from m.down.parameters()
            yield from m.up.parameters()

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {}
        for k, m in self.lora_modules.items():
            sd[f"{k}.down"] = m.down.weight.detach().float().cpu().contiguous()
            sd[f"{k}.up"] = m.up.weight.detach().float().cpu().contiguous()
        return sd

    def save(self, path: str | Path, extra: dict[str, str] | None = None):
        meta = {"rank": str(self.rank), "alpha": str(self.alpha), "train_method": self.train_method}
        meta.update(extra or {})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_file(self.lora_state_dict(), str(path), metadata=meta)

    def load(self, path: str | Path):
        sd = load_file(str(path))
        for k, m in self.lora_modules.items():
            m.down.weight.data.copy_(sd[f"{k}.down"])
            m.up.weight.data.copy_(sd[f"{k}.up"])

    # ---- control -------------------------------------------------------------------------------
    def set_multiplier(self, s: float):
        self.multiplier = float(s)

    def set_mask(self, mask: torch.Tensor | None):
        """Spatial gate M, shape (B,1,H,W) or (1,1,H,W); None disables it."""
        self._mask = mask
        self._mask_cache = {}

    def gate_for(self, x: torch.Tensor) -> torch.Tensor | None:
        """Gate broadcastable to a transformer token tensor x of shape (B, N, C)."""
        gate = None
        if self._mask is not None:
            n = x.shape[1]
            if n not in self._mask_cache:
                side = int(math.isqrt(n))
                assert side * side == n, "mask gating assumes square latents"
                m = F.interpolate(self._mask.float(), size=(side, side), mode="area")
                self._mask_cache[n] = m.flatten(2).transpose(1, 2)  # (B, N, 1)
            m = self._mask_cache[n].to(x.device)
            if m.shape[0] != x.shape[0]:  # classifier-free guidance doubles the batch
                m = m.repeat(x.shape[0] // m.shape[0], 1, 1)
            gate = m
        if self.time_gate is not None:
            tg = self.time_gate
            if torch.is_tensor(tg) and tg.ndim == 1:
                if tg.shape[0] != x.shape[0]:
                    tg = tg.repeat(x.shape[0] // tg.shape[0])
                tg = tg.view(-1, 1, 1)
            gate = tg if gate is None else gate * tg
        return gate
