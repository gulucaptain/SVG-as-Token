"""Fold an encoder LoRA into a copy of Unlimited-SVG that vLLM can serve.

    python -m svgtoken.encoder.merge runs/enc/lora_00257.safetensors merged/
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from svgtoken.config import UNLIMITED_SVG, weight
from svgtoken.encoder import lora


def main():
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lora", help="a file, or a path in the weight repo")
    ap.add_argument("out")
    a = ap.parse_args()
    src, out = Path(snapshot_download(UNLIMITED_SVG)), Path(a.out)
    shard = next(src.glob("model*.safetensors"))
    sd = load_file(shard)
    L, meta = lora.read(weight(a.lora))
    scale = float(meta.get("alpha", meta["rank"])) / int(meta["rank"])  # alpha = rank for every layer we train
    names = sorted({k.rsplit(".", 1)[0] for k in L})
    for n in names:
        w = sd[f"{n}.weight"]
        sd[f"{n}.weight"] = (w.float() + (L[f"{n}.lora_B"] @ L[f"{n}.lora_A"]) * scale).to(w.dtype)
    out.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != shard.name and not (out / p.name).exists():
            os.symlink(p.resolve(), out / p.name)
    save_file(sd, out / shard.name, metadata={"format": "pt"})
    print(f"{len(names)} layers merged -> {out}")


if __name__ == "__main__":
    main()
