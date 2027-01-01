"""Output sizes and the decoder's condition: the SVG rendered flat, plus the G-buffer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from svgtoken.svg.labelmap import label_map, translucent_elements
from svgtoken.svg.render import render_rgb

# (w, h) of about 1 MP, sides a multiple of 16 (VAE x8, patchify x2); --res 512 halves them
BUCKETS_1024 = [(1024, 1024), (896, 1184), (1184, 896), (832, 1248), (1248, 832),
                (768, 1344), (1344, 768), (704, 1408), (1408, 704)]


def buckets(res: int) -> list[tuple[int, int]]:
    s = res / 1024
    return [(int(round(w * s / 16)) * 16, int(round(h * s / 16)) * 16) for w, h in BUCKETS_1024]


def nearest_bucket(w: int, h: int, res: int) -> tuple[int, int]:
    ar = np.log(w / h)
    return min(buckets(res), key=lambda b: abs(np.log(b[0] / b[1]) - ar))


@dataclass
class Crop:
    """Cover-resize of a (W, H) image to (cw, ch), then the window (x, y, bw, bh) is the output."""
    cw: int
    ch: int
    x: int
    y: int
    bw: int
    bh: int


def plan_crop(w: int, h: int, bw: int, bh: int, rng: np.random.Generator | None = None) -> Crop:
    s = max(bw / w, bh / h)
    cw, ch = max(bw, int(np.ceil(w * s))), max(bh, int(np.ceil(h * s)))
    if rng is None:
        x, y = (cw - bw) // 2, (ch - bh) // 2
    else:
        x, y = int(rng.integers(0, cw - bw + 1)), int(rng.integers(0, ch - bh + 1))
    return Crop(cw, ch, x, y, bw, bh)


def apply_crop(arr: np.ndarray, c: Crop) -> np.ndarray:
    return arr[c.y:c.y + c.bh, c.x:c.x + c.bw]


def render_condition(svg: str, c: Crop, gbuf: bool = True):
    """-> rgb uint8 (h, w, 3) and the G-buffer: ids int32 (path on top of each pixel, -1 = none, translucent overlays
    left out), order float32 in (0, 1], edge uint8. Both are rendered at the cover size and cropped."""
    rgb = apply_crop(render_rgb(svg, c.cw, c.ch), c)
    if not gbuf:
        return rgb, None
    ids, n = label_map(svg, c.cw, c.ch, skip=translucent_elements(svg, size=256))
    ids = apply_crop(ids, c).astype(np.int32)
    order = np.where(ids >= 0, (ids + 1) / max(n, 1), 0).astype(np.float32)
    e = np.zeros(ids.shape, bool)
    e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    e[1:, :] |= ids[1:, :] != ids[:-1, :]
    return rgb, dict(ids=ids, order=order, edge=e.astype(np.uint8))
