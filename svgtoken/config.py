"""Model names, the shared text prompt and the output sizes of the decoder."""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).parent / "assets"

WEIGHTS = "gulucaptain/SVG-as-Token"  # Hugging Face repo of the trained weights
DECODER_FILE = "decoder/final.safetensors"
UNLIMITED_SVG = "baidu/Unlimited-SVG"

INSTRUCTION = "Turn this flat vector illustration into a realistic photograph, keep the layout, shapes and colors."
LEVELS = ("L0", "L1", "L2", "L3")  # L0: full SVG; L1-L3: simplified SVGs; semantic drafts use the L3 embedding


def weight(path: str) -> str:
    """A local file as it is, anything else from the weight repo: weight("decoder/stage1.safetensors")."""
    if os.path.exists(path):
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(WEIGHTS, path)


@lru_cache(maxsize=1)
def tokenizer():
    """Tokenizer of Unlimited-SVG: every token count and budget is measured with it."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    return Tokenizer.from_file(hf_hub_download(UNLIMITED_SVG, "tokenizer.json"))


def shard(root, pid: str) -> Path:
    """Files of one photo id live in <root>/<first two hex digits of sha1(id)>/."""
    return Path(root) / hashlib.sha1(pid.encode()).hexdigest()[:2]


def read_jsonl(p) -> list[dict]:
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]
