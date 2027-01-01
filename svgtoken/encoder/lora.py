"""Minimal LoRA for nn.Linear layers (the encoder environment has no peft).

A wrapped layer computes base(x) + (x A^T B^T) * alpha / rank; B starts at zero, so the wrapped model is exactly the
original at step 0. inject() freezes every parameter of the model, earlier LoRA layers included.
"""
from __future__ import annotations

import json
import math
import re
from typing import Dict, Iterable, List, Optional

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    @property
    def weight(self):  # some callers (e.g. fused qkv helpers) read .weight
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if self.merged:
            return y
        d = x.dtype
        return y + (x @ self.lora_A.to(d).t()) @ self.lora_B.to(d).t() * self.scale

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            W = self.base.weight
            W += (self.lora_B @ self.lora_A * self.scale).to(W.dtype)
            self.merged = True


def _matches(name: str, targets: Iterable[str]) -> bool:
    return any(re.search(t, name) for t in targets)


def inject(model: nn.Module, rank: int, alpha: Optional[float], targets: Iterable[str]) -> List[str]:
    """Wrap every nn.Linear whose qualified name matches one of ``targets``. Freezes
    all original parameters. Returns the wrapped names."""
    alpha = float(rank if alpha is None else alpha)
    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and _matches(n, targets)]
    for n in names:
        parent_name, _, child = n.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha))
    return names


def lora_modules(model: nn.Module) -> Dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    out = []
    for m in lora_modules(model).values():
        out += [m.lora_A, m.lora_B]
    return out


def state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    sd = {}
    for n, m in lora_modules(model).items():
        sd[f"{n}.lora_A"] = m.lora_A.detach().float().cpu().contiguous()
        sd[f"{n}.lora_B"] = m.lora_B.detach().float().cpu().contiguous()
    return sd


def save(model: nn.Module, path: str, meta: Optional[dict] = None) -> None:
    from safetensors.torch import save_file

    mods = lora_modules(model)
    m0 = next(iter(mods.values()))
    info = {"rank": m0.rank, "alpha": m0.scale * m0.rank, **(meta or {})}
    save_file(state_dict(model), path, metadata={"lora": json.dumps(info)})


def read(path: str):
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, "pt") as f:
        meta = json.loads((f.metadata() or {}).get("lora", "{}"))
    return load_file(path), meta


def load(model: nn.Module, path: str, strict: bool = True) -> dict:
    """Inject LoRA layers (matching the saved names) into ``model`` and load the
    weights. Returns the saved metadata."""
    sd, meta = read(path)
    names = sorted({k.rsplit(".", 1)[0] for k in sd})
    rank = int(meta.get("rank", sd[f"{names[0]}.lora_A"].shape[0]))
    alpha = float(meta.get("alpha", rank))
    pattern = [r"^" + re.escape(n) + r"$" for n in names]
    wrapped = inject(model, rank, alpha, pattern) if not lora_modules(model) else list(lora_modules(model))
    if strict and sorted(wrapped) != names:
        missing = sorted(set(names) - set(wrapped))
        raise KeyError(f"LoRA layers not found in model: {missing[:5]} ...")
    mods = lora_modules(model)
    with torch.no_grad():
        for n in names:
            mods[n].lora_A.copy_(sd[f"{n}.lora_A"])
            mods[n].lora_B.copy_(sd[f"{n}.lora_B"])
    return meta


def merge(model: nn.Module) -> int:
    """Fold every LoRA delta into its base weight (inference speed = base model)."""
    mods = lora_modules(model)
    for m in mods.values():
        m.merge()
    return len(mods)
