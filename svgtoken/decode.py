"""SVG draft -> photo, with the trained decoder (one GPU, about 16 GB).

    python -m svgtoken.decode drafts/*.svg --out images/ --seeds 0,1,2
    python -m svgtoken.decode plans/*.svg --out images/ --sample-seeds      # plans from svgtoken.text_to_draft
    python -m svgtoken.decode full/*.svg --out images/ --level L0           # full Unlimited-SVG outputs
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from svgtoken.config import DECODER_FILE, INSTRUCTION, LEVELS, weight
from svgtoken.decoder.condition import nearest_bucket, plan_crop, render_condition
from svgtoken.decoder.dataset import collate, to_tensor
from svgtoken.decoder.model import SVG2Real
from svgtoken.draft import blank, text_of
from svgtoken.svg.svgio import parse, viewbox


def size_of(svg: str) -> tuple[int, int]:
    root = parse(svg)
    try:
        return int(float(root.get("width"))), int(float(root.get("height")))
    except (TypeError, ValueError):
        return tuple(int(round(v)) for v in viewbox(root)[2:])


class Decoder:
    def __init__(self, ckpt: str = DECODER_FILE, res: int = 512, device: str | None = None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, self.res = SVG2Real.from_checkpoint(weight(ckpt), device=device), res

    def decode(self, svg: str, seed: int = 0, level: str = "L3", text: str | None = None, steps: int = 28, cfg: float = 4.0):
        """-> (PIL image, the window of the SVG's frame that the image covers). The output has the bucket size nearest to
        the SVG's aspect ratio. text: prompt text instead of the one the SVG carries."""
        w, h = size_of(svg)
        c = plan_crop(w, h, *nearest_bucket(w, h, self.res))
        rgb, gb = render_condition(svg, c, self.net.variant == "B")
        it = dict(id="", photo=torch.zeros(3, c.bh, c.bw), cond=to_tensor(rgb), level=LEVELS.index(level),
                  prompt=f"{INSTRUCTION} {text_of(svg) if text is None else text}".strip())
        if gb is not None:
            it["gbuf"] = {k: torch.from_numpy(v) for k, v in gb.items()}
        b, dev = collate([it]), self.net.device_
        g = {k: v.to(dev) for k, v in b["gbuf"].items()} if gb is not None else None
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            im = self.net.sample(b["cond"].to(dev), b["level"].to(dev), b["prompt"], g, steps=steps, cfg=cfg, seed=seed)[0]
        s = c.cw / w
        return im, dict(x0=c.x / s, y0=c.y / s, w=c.bw / s, h=c.bh / s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("svgs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=DECODER_FILE, help="a file, or a path in the weight repo")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--level", choices=LEVELS, default="L3", help="L3 for semantic drafts, L0 for full SVGs")
    ap.add_argument("--blank", action="store_true", help="keep the text, draw no region")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--sample-seeds", action="store_true", help="<prompt>_<n>.svg is decoded once, with seed n")
    ap.add_argument("--seed-shift", type=int, default=0)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dec = None
    for p in map(Path, a.svgs):
        svg = p.read_text()
        jobs = [(int(p.stem.rsplit("_", 1)[1]), f"{p.stem}.png")] if a.sample_seeds else \
            [(int(s), f"{p.stem}_s{s}.png") for s in a.seeds.split(",")]
        for seed, name in jobs:
            if (out / name).exists() and not a.overwrite:
                continue
            dec = dec or Decoder(a.ckpt, a.res)
            t0 = time.time()
            im, crop = dec.decode(blank(svg) if a.blank else svg, seed + a.seed_shift, a.level, text_of(svg), a.steps, a.cfg)
            im.save(out / name)
            (out / f"{p.stem}.crop.json").write_text(json.dumps(crop))
            print(f"{p.name} seed {seed + a.seed_shift} -> {name} ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
