"""Draft + part of the photo's full SVG, for token budgets between the two.

The elements of the full SVG are added in order of (colour error they remove) / (tokens they cost) until the budget is
reached, and drawn in their original order on top of the draft. A partial SVG shows elements that the full one hides
under others, which would paint over the draft's objects. So a pixel shows the partial SVG only where its top-most opaque
element has at least TAU of its area inside the draft region under that pixel; elsewhere the draft stays on top. The
result is an ordinary SVG: the rule is written as a mask on a second copy of the draft.

    python -m svgtoken.compose --drafts drafts/ --full full/ --out mixed/ --budget 0.35
    python -m svgtoken.decode mixed/*.svg --out images/ --level L0

--full holds the full SVG of the same photo under the same file name, cropped to the photo (svgtoken.svg.svgio.unpad).
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from svgtoken.draft import ntok
from svgtoken.svg.render import render_rgb, render_rgba
from svgtoken.svg.svgio import clone, iter_drawables, local, parse, tostring, viewbox

ORDER_GRID, MASK_GRID = 128, 256  # long side in pixels: element order, overlay mask
OPAQUE = 128  # alpha from which an element hides what is below it
TAU = 0.3
REF = re.compile(r"url\(#([^)]+)\)|href=\"#([^\"]+)\"")


def _size(vb, grid):
    s = grid / max(vb[2], vb[3])
    return max(8, round(vb[2] * s)), max(8, round(vb[3] * s))


def silhouettes(root, W, H):
    """Alpha (N, H*W): each element rendered alone, under its ancestors' transforms and clips."""
    n = len(list(iter_drawables(root)))
    out = np.zeros((n, H * W), np.uint8)
    for i in range(n):
        r = clone(root)
        for j, el in enumerate(list(iter_drawables(r))):
            if j != i:
                el.getparent().remove(el)
        out[i] = render_rgba(tostring(r), W, H)[..., 3].ravel()
    return out


def _owner(alpha, size):
    """Index of the top-most opaque element of every pixel, -1 = none."""
    owner = np.full(size, -1)
    for i in range(len(alpha)):
        owner[alpha[i] >= OPAQUE] = i
    return owner


def element_order(root, draft_root) -> list[int]:
    """Elements by colour error between the two renders over the pixels an element owns, per token."""
    W, H = _size(viewbox(root), ORDER_GRID)
    els = list(iter_drawables(root))
    owner = _owner(silhouettes(root, W, H), H * W)
    full = render_rgb(tostring(root), W, H).reshape(-1, 3).astype(np.float32)
    draft = render_rgb(tostring(draft_root), W, H).reshape(-1, 3).astype(np.float32)
    own = owner >= 0
    gain = np.bincount(owner[own], weights=np.abs(full - draft).sum(1)[own], minlength=len(els))
    cost = np.array([max(1, ntok(re.sub(r' xmlns(:\w+)?="[^"]+"', "", tostring(el)))) for el in els])
    return [int(i) for i in np.argsort(-gain / cost, kind="stable")]


def stack(root, keep, draft_nodes) -> str:
    """The full SVG with only the elements in keep, empty groups and unused defs removed, the draft inserted below."""
    r = clone(root)
    for i, el in enumerate(list(iter_drawables(r))):
        if i not in keep:
            el.getparent().remove(el)
    changed = True
    while changed:
        changed = False
        for g in list(r.iter()):
            if g is r or local(g.tag) not in ("g", "a", "switch"):
                continue
            if not list(iter_drawables(g)) and g.getparent() is not None:
                g.getparent().remove(g)
                changed = True
    defs = [d for d in r if local(d.tag) == "defs"]
    if defs:
        body = "".join(tostring(c) for c in r if local(c.tag) != "defs")
        by_id = {c.get("id"): c for d in defs for c in d.iter() if c.get("id")}
        need, todo = set(), [m.group(1) or m.group(2) for m in REF.finditer(body)]
        while todo:
            k = todo.pop()
            if k in need or k not in by_id:
                continue
            need.add(k)
            todo += [m.group(1) or m.group(2) for m in REF.finditer(tostring(by_id[k]))]
        for d in defs:
            for c in list(d):
                if c.get("id") and c.get("id") not in need:
                    d.remove(c)
            if len(d) == 0:
                r.remove(d)
    pos = max([i + 1 for i, c in enumerate(r) if local(c.tag) == "defs"], default=0)
    for k, node in enumerate(draft_nodes):
        r.insert(pos + k, copy.deepcopy(node))
    return tostring(r)


def fit(root, order, draft_nodes, budget: float) -> int:
    """Length of the longest prefix of order that fits in budget tokens together with the draft."""
    lo, hi = 0, len(order)
    if ntok(stack(root, set(), draft_nodes)) > budget:
        return 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ntok(stack(root, set(order[:mid]), draft_nodes)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def region_map(svg: str, W: int, H: int) -> np.ndarray:
    """(H, W) index of the draft region on top of each pixel, 0 = background: every region in a colour of its own."""
    root = parse(svg)
    root.set("shape-rendering", "crispEdges")
    i = 0
    for el in list(root.iter()):
        tag = local(el.tag)
        if tag == "rect" and el.get("data-sem") is None:
            el.set("fill", "#000000")
        elif tag in ("path", "rect", "polygon", "ellipse", "circle"):
            i += 1
            el.set("color", f"#{i & 255:02x}{(i >> 8) & 255:02x}{(i >> 16) & 255:02x}")
            for a in ("fill", "stroke"):
                if el.get(a) not in (None, "none", "currentColor"):
                    el.set(a, "currentColor")
        elif tag in ("desc", "title"):
            el.getparent().remove(el)
    rgb = render_rgba(tostring(root), W, H, background="#000000", crisp=True)[..., :3].astype(np.int64)
    L = rgb[..., 0] + 256 * rgb[..., 1] + 65536 * rgb[..., 2]
    L[(L < 0) | (L > i)] = 0
    return L


def overlay_mask(R, alpha_all, keep) -> np.ndarray:
    """bool like R: True where the draft goes on top. R: draft regions; alpha_all: silhouettes of the full SVG."""
    H, W = R.shape
    R, keep = R.ravel(), sorted(keep)
    show = np.zeros(H * W, bool)
    if keep:
        alpha = alpha_all[keep]
        opq, owner = alpha >= OPAQUE, _owner(alpha, H * W)
        ids, Rc = np.unique(R, return_inverse=True)
        share = np.stack([np.bincount(Rc[o], minlength=len(ids)) for o in opq]) / np.maximum(opq.sum(1), 1)[:, None]
        has = owner >= 0
        show[has] = (share >= TAU)[owner[has], Rc[has]]
    return ~show.reshape(H, W)


def with_overlay(svg: str, draft_nodes, mask, vb) -> str:
    """svg with a copy of the draft on top, visible where mask is True."""
    r, buf = parse(svg), io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8)).save(buf, "PNG", optimize=True)
    ns, box = "{http://www.w3.org/2000/svg}", dict(zip(("x", "y", "width", "height"), map(str, vb)))
    defs = r.makeelement(f"{ns}defs", {})
    m = r.makeelement(f"{ns}mask", dict(id="p4ov", maskUnits="userSpaceOnUse", **box))
    m.append(r.makeelement(f"{ns}image", dict(
        **box, preserveAspectRatio="none", href="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())))
    defs.append(m)
    r.append(defs)
    g = r.makeelement(f"{ns}g", dict(mask="url(#p4ov)"))
    for node in draft_nodes:
        if local(node.tag) != "desc":
            g.append(copy.deepcopy(node))
    r.append(g)
    return tostring(r)


def compose(draft: str, full: str, budget: float | None):
    """-> (SVG, tokens, elements used, elements of the full SVG). budget: share of the full SVG's tokens for draft +
    elements (the overlay adds no information and is not counted); None = the draft and the whole full SVG."""
    root, d = parse(full), parse(draft)
    nodes, vb = [c for c in d if local(c.tag) in ("desc", "g")], viewbox(root)
    n = len(list(iter_drawables(root)))
    if budget is None:
        keep = set(range(n))
    else:
        order = element_order(root, d)
        keep = set(order[:fit(root, order, nodes, budget * ntok(full))])
    W, H = _size(vb, MASK_GRID)
    base = stack(root, keep, nodes)
    mask = overlay_mask(region_map(stack(root, set(), nodes), W, H), silhouettes(root, W, H), keep)
    return with_overlay(base, nodes, mask, vb), ntok(base), len(keep), n


def _one(job):
    d, f, o, budget = job
    svg, tok, k, n = compose(d.read_text(), f.read_text(), budget)
    o.write_text(svg)
    return f"{d.name}: {k} of {n} elements, {tok} tokens"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drafts", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=0.35, help="share of the full SVG's tokens; 1 or more = all of it")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, Path(a.full) / p.name, out / p.name, a.budget if a.budget < 1 else None)
            for p in sorted(Path(a.drafts).glob("*.svg")) if (Path(a.full) / p.name).exists()]
    with Pool(a.procs) as pool:
        for line in pool.imap_unordered(_one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
