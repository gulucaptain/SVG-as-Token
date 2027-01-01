"""Shape coarsening of semantic drafts for decoder training.

Drafts written by a language model are crude (boxes, few background regions), while the training drafts come from
segmentation masks. To make the decoder treat a region's shape as a hint for position and extent rather than an
outline to copy, each path is, with some probability, replaced by its bounding box, convex hull or inscribed
ellipse (object classes) or by its hull / dropped (background classes); sometimes all background paths are dropped.

Paths are polylines (M/L/H/V/Z, absolute or relative), as svgtoken.draft writes them; a path that does not parse is
kept as it is. Object classes are the names in assets/thing_names.json, compared literally: the list has "window " with a
trailing space, as in ADE20K, so windows were coarsened like background in every released checkpoint.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

from svgtoken.config import ASSETS

SPEC = "item=0.6,thing=0.5,stuff=0.3,nostuff=0.15"

_TOK = re.compile(r"[MmLlHhVvZz]|-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?")
_PATH = re.compile(r"<path\b[^>]*/>")


def parse_d(d: str) -> list[np.ndarray] | None:
    """Subpaths as arrays of absolute points, or None for commands other than M/L/H/V/Z."""
    if re.search(r"[A-DF-KN-UW-Ya-df-kn-uw-y]", d.replace("e-", "")):
        return None
    toks = _TOK.findall(d)
    subs, cur, x, y, cmd, k = [], [], 0.0, 0.0, None, 0
    sx = sy = 0.0

    def num():
        nonlocal k
        v = float(toks[k])
        k += 1
        return v

    try:
        while k < len(toks):
            t = toks[k]
            if t.isalpha():
                cmd = t
                k += 1
                if cmd in "Zz":
                    if cur:
                        subs.append(np.array(cur))
                    cur, x, y = [], sx, sy
                    continue
            if cmd in "Mm":
                dx, dy = num(), num()
                x, y = (x + dx, y + dy) if cmd == "m" else (dx, dy)
                if cur:
                    subs.append(np.array(cur))
                cur, sx, sy = [(x, y)], x, y
                cmd = "l" if cmd == "m" else "L"
            elif cmd in "Ll":
                dx, dy = num(), num()
                x, y = (x + dx, y + dy) if cmd == "l" else (dx, dy)
                cur.append((x, y))
            elif cmd in "Hh":
                v = num()
                x = x + v if cmd == "h" else v
                cur.append((x, y))
            elif cmd in "Vv":
                v = num()
                y = y + v if cmd == "v" else v
                cur.append((x, y))
            else:
                return None
    except (IndexError, ValueError):
        return None
    if cur:
        subs.append(np.array(cur))
    subs = [s for s in subs if len(s) >= 3]
    return subs or None


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def hull(p: np.ndarray) -> np.ndarray:
    p = np.unique(p, axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and _cross(h[-2], h[-1], q) <= 0:
                h.pop()
            h.append(q)
        return h

    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def to_d(poly: np.ndarray) -> str:
    q = np.round(poly).astype(int)
    out = f"M{q[0, 0]} {q[0, 1]}"
    for a, b in zip(q[:-1], q[1:]):
        out += f"l{b[0] - a[0]} {b[1] - a[1]}"
    return out + "z"


def box(p, rng, jitter=0.05):
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    w, h = x1 - x0, y1 - y0
    j = rng.uniform(-jitter, jitter, 4) * np.array([w, h, w, h])
    x0, y0, x1, y1 = x0 + j[0], y0 + j[1], x1 + j[2], y1 + j[3]
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def ellipse(p, n=16):
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


class ShapeAug:
    """spec (default SPEC): probability that a draft is augmented at all; then per-path
    probabilities of coarsening an object / background path, and of dropping every background path."""

    def __init__(self, spec: str = SPEC):
        kv = dict(x.split("=") for x in spec.split(",") if x)
        self.p_item = float(kv.get("item", 0.6))
        self.p_thing = float(kv.get("thing", 0.5))
        self.p_stuff = float(kv.get("stuff", 0.3))
        self.p_nostuff = float(kv.get("nostuff", 0.15))
        self.things = set(json.loads((ASSETS / "thing_names.json").read_text()))

    def __call__(self, svg: str, rng: np.random.Generator) -> str:
        if rng.random() >= self.p_item:
            return svg
        nostuff = rng.random() < self.p_nostuff

        def one(m):
            p = m.group(0)
            name = re.search(r'data-sem="([^"]*)"', p)
            dm = re.search(r'\sd="([^"]*)"', p)
            if not name or not dm:
                return p
            thing = name.group(1) in self.things
            if not thing and nostuff:
                return ""
            if rng.random() >= (self.p_thing if thing else self.p_stuff):
                return p
            subs = parse_d(dm.group(1))
            if subs is None:
                return p
            pts = np.concatenate(subs)
            if thing:
                kind = rng.choice(["box", "hull", "ellipse"], p=[0.45, 0.3, 0.25])
                poly = box(pts, rng) if kind == "box" else hull(pts) if kind == "hull" else ellipse(pts)
            else:
                if rng.random() < 0.4:
                    return ""
                poly = hull(pts)
            if len(poly) < 3:
                return p
            return p[:dm.start(1)] + to_d(poly) + p[dm.end(1):]

        return _PATH.sub(one, svg)
