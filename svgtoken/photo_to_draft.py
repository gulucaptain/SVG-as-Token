"""Photo -> semantic SVG draft, with Mask2Former regions (the drafts used for every reconstruction result).

    python -m svgtoken.photo_to_draft photos/*.jpg --out drafts/ [--vocab ade] [--no-caption] [--boxes]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageOps

from svgtoken.draft import BUDGET, FULL_SVG_TOKENS, build, photo_root, regions_of, short, to_boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", choices=["coco", "ade"], default="coco", help="class names: 133 of COCO or 150 of ADE20K")
    ap.add_argument("--segmenter", choices=["m2f", "oneformer", "eomt"], default="m2f")
    ap.add_argument("--no-caption", action="store_true", help="leave <desc> out (no Qwen2.5-VL needed)")
    ap.add_argument("--budget", type=float, default=None,
                    help="most tokens a draft may take (default: 916 with --vocab coco, 883 with ade)")
    ap.add_argument("--boxes", action="store_true", help="rectangles instead of polygons")
    a = ap.parse_args()
    budget = BUDGET * FULL_SVG_TOKENS[a.vocab] if a.budget is None else a.budget
    from svgtoken.segment import Segmenter
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    caps = {}
    if not a.no_caption:
        import torch

        from svgtoken.caption import Captioner
        cap = Captioner()
        for k in range(0, len(a.photos), 16):
            caps.update(zip(a.photos[k:k + 16], cap(a.photos[k:k + 16])))
        del cap
        torch.cuda.empty_cache()
    seg = Segmenter(a.vocab, a.segmenter)
    for p in a.photos:
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        L, segs = seg(im)
        svg, _, n = build(photo_root(*im.size) + "</svg>", *regions_of(L, segs, im), budget, short(caps.get(p, "")))
        (out / f"{Path(p).stem}.svg").write_text(to_boxes(svg) if a.boxes else svg)
        print(f"{p}: {n} regions", flush=True)


if __name__ == "__main__":
    main()
