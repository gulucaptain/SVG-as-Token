"""Decoder weights on disk: released .safetensors files and the .pt checkpoints that training writes.

    python -m svgtoken.decoder.checkpoint runs/decoder_coarse_s0/ckpt_001000.pt my_decoder.safetensors

strips a training checkpoint to its weights (no optimizer state, no arguments), a third of the size.
"""
from __future__ import annotations

import argparse
import json

import torch

PARTS = ("lora", "level_emb", "gbuf_enc")
CONFIG = ("base", "transformer", "variant", "lora_rank")


def read(path: str) -> dict:
    """-> {"config": {...}, "lora": {...}, "level_emb": {...}, "gbuf_enc": {...}}, on the CPU"""
    if not str(path).endswith(".safetensors"):
        return torch.load(path, map_location="cpu", weights_only=True)
    from safetensors import safe_open
    st = {}
    with safe_open(path, "pt") as f:
        st["config"] = json.loads(f.metadata()["config"])
        for k in f.keys():
            part, name = k.split("/", 1)
            st.setdefault(part, {})[name] = f.get_tensor(k)
    return st


def write(st: dict, path: str):
    from safetensors.torch import save_file
    sd = {f"{part}/{k}": v.detach().cpu().contiguous().clone() for part in PARTS for k, v in st.get(part, {}).items()}
    save_file(sd, path, metadata={"format": "pt", "config": json.dumps({k: st["config"][k] for k in CONFIG})})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="a .pt checkpoint of svgtoken.decoder.train")
    ap.add_argument("dst", help="the .safetensors file to write")
    a = ap.parse_args()
    write(read(a.src), a.dst)
    print(f"{a.src} -> {a.dst}")


if __name__ == "__main__":
    main()
