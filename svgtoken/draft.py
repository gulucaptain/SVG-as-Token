"""The semantic SVG draft: one polygon per panoptic region, largest first, with a class name and a mean colour.

    <svg ...><desc>one sentence about the photo</desc>
    <g transform="..." ...><rect .../>                          background: mean colour of the photo
    <path color="#rrggbb" data-sem="dog" d="M12 94l96 34..."/>  integer coordinates on a grid of 256 (long side)
    </g></svg>

Token budget: 10 % of the photo's full SVG. The Douglas-Peucker tolerance is raised first (3, 4, 6, 8, 12 grid px);
the smallest regions are dropped only when the coarsest outlines still do not fit.
"""
from __future__ import annotations

import html
import re

import cv2
import numpy as np
from PIL import Image

from svgtoken.config import tokenizer
from svgtoken.svg.preprocess import CANVAS, pad_geometry
from svgtoken.svg.svgio import parse, viewbox

GRID = 256
EPS_STEPS = (3.0, 4.0, 6.0, 8.0, 12.0)
BUDGET = 0.10
FULL_SVG_TOKENS = 9160  # median length of a full Unlimited-SVG output on COCO val, for photos without one
ROOT = re.compile(r"<svg\b[^>]*>")


def ntok(s: str) -> int:
    return len(tokenizer().encode(s, add_special_tokens=False).ids)


# ---------------------------------------------------------------- building


def hexcol(c) -> str:
    c = np.clip(np.round(c), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def clean_name(n: str) -> str:
    n = re.sub(r"-(merged|other|stuff)\b", "", n)
    return n.replace("-", " ").replace("_", " ").strip()


def short(cap: str, k: int = 40) -> str:
    """At most k words, ending at a sentence end when one exists."""
    w = (cap or "").split()
    if len(w) <= k:
        return " ".join(w)
    t = " ".join(w[:k])
    end = max(t.rfind(". "), t.rfind("! "), t.rfind("? "))
    return t[:end + 1] if end > 0 else t.rstrip(",;:") + "."


def photo_root(w: int, h: int) -> str:
    """Root element of a w x h photo. Coordinates are those of the encoder: the photo padded to a square = 1024 units,
    cropped back to the photo by the viewBox."""
    p, k = pad_geometry(w, h, CANVAS), 1024 / CANVAS
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="{p.x0 * k:.3f} {p.y0 * k:.3f} {p.w * k:.3f} {p.h * k:.3f}">')


def regions_of(L, segments, photo: Image.Image):
    """Label map (H, W) + [{id, name}] -> [(area, name, colour, mask)] on the grid, largest first; grid size; background."""
    H0, W0 = L.shape
    s = GRID / max(W0, H0)
    W, H = max(8, round(W0 * s)), max(8, round(H0 * s))
    Lg = cv2.resize(L.astype(np.float64), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    ph = np.asarray(photo.resize((W, H), Image.Resampling.BILINEAR), np.float32)
    out = []
    for seg in segments:
        m = Lg == seg["id"]
        a = int(m.sum())
        if a:
            out.append((a, clean_name(seg["name"]), hexcol(ph[m].mean(0)), m))
    out.sort(key=lambda t: -t[0])
    return out, W, H, hexcol(ph.reshape(-1, 3).mean(0))


def _ring(c: np.ndarray) -> str:
    c = np.round(c).astype(int)
    body = "".join((f"{dx}" if dx < 0 else f" {dx}") + (f"{dy}" if dy < 0 else f" {dy}")
                   for dx, dy in (b - a for a, b in zip(c[:-1], c[1:])))
    return f"M{c[0][0]} {c[0][1]}l{body.lstrip()}z"


def _trace(m, eps) -> str:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    parts = []
    for c in cs:
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        if len(c) >= 3 and abs(cv2.contourArea(c.astype(np.float32))) >= 1.0:
            parts.append(_ring(c + 0.5))
    return "".join(parts)


def build(frame: str, regs, W, H, bg, budget: float, desc: str):
    """-> (draft, tolerance, number of regions kept). frame: an SVG whose root (size, viewBox) the draft takes over."""
    root = parse(frame)
    mx, my, vw, vh = viewbox(root)
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{root.get("width", W)}" '
            f'height="{root.get("height", H)}" viewBox="{mx:g} {my:g} {vw:g} {vh:g}">')

    def write(shapes):
        out = [head]
        if desc:
            out.append(f"<desc>{html.escape(desc)}</desc>")
        out.append(f'<g transform="matrix({vw / W:.4g} 0 0 {vh / H:.4g} {mx:g} {my:g})" fill="currentColor" '
                   'stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" fill-rule="evenodd">')
        out.append(f'<rect width="{W}" height="{H}" fill="{bg}"/>')
        out += [f'<path color="{col}" data-sem="{html.escape(name)}" d="{d}"/>' for name, col, d in shapes]
        out.append("</g></svg>")
        return "\n".join(out)

    for eps in EPS_STEPS:
        shapes = [t for t in ((n, c, _trace(m, eps)) for _, n, c, m in regs) if t[2]]
        if budget == float("inf") or ntok(write(shapes)) <= budget:
            break
    else:
        while shapes and ntok(write(shapes)) > budget:
            shapes.pop()
    return write(shapes), eps, len(shapes)


# ---------------------------------------------------------------- reading and editing


def class_names(svg: str) -> list[str]:
    """Class names in order of first appearance."""
    return list(dict.fromkeys(html.unescape(n) for n in re.findall(r'data-sem="([^"]+)"', svg)))


def text_of(svg: str) -> str:
    """The text the decoder reads: <desc>, then "The scene contains: <class names>."."""
    desc, names = re.search(r"<desc>(.*?)</desc>", svg, re.S), class_names(svg)
    parts = [html.unescape(desc.group(1)).strip()] if desc else []
    if names:
        parts.append("The scene contains: " + ", ".join(names) + ".")
    return " ".join(parts)


def blank(svg: str) -> str:
    """The same draft without shapes: root, <desc> and background only."""
    return re.sub(r"<path\b[^>]*/>\n?", "", svg)


_NUM = re.compile(r"[MmLlHhVvZz]|-?\d+(?:\.\d+)?")


def path_points(d: str) -> list[tuple[float, float]]:
    """Vertices of a path made of M, L, H, V and Z commands (absolute or relative, implicit repeats allowed)."""
    pts, x, y, sx, sy, cmd, args = [], 0.0, 0.0, 0.0, 0.0, None, []

    def flush():
        nonlocal x, y, sx, sy, args
        if cmd is None:
            return
        rel, c = cmd.islower(), cmd.upper()
        if c in "ML":
            for k in range(0, len(args) - 1, 2):
                x, y = (x + args[k], y + args[k + 1]) if rel else (args[k], args[k + 1])
                if c == "M" and k == 0:
                    sx, sy = x, y
                pts.append((x, y))
        elif c == "H":
            for v in args:
                x = x + v if rel else v
                pts.append((x, y))
        elif c == "V":
            for v in args:
                y = y + v if rel else v
                pts.append((x, y))
        else:
            x, y = sx, sy
        args = []

    for t in _NUM.findall(d):
        if t.isalpha():
            flush()
            cmd = t
        else:
            args.append(float(t))
    flush()
    return pts


def to_boxes(svg: str) -> str:
    """Every region replaced by its bounding rectangle; names, colours, order and text unchanged."""
    def one(m):
        pts = path_points(m.group(2))
        if not pts:
            return m.group(0)
        xs, ys = zip(*pts)
        x0, y0 = round(min(xs)), round(min(ys))
        w, h = max(1, round(max(xs)) - x0), max(1, round(max(ys)) - y0)
        return f"{m.group(1)}M{x0} {y0}l{w} 0 0 {h} {-w} 0z{m.group(3)}"
    return re.sub(r'(<path\b[^>]*?\bd=")([^"]*)(")', one, svg)
