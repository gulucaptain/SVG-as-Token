"""Parsing helpers for SVG documents."""
from __future__ import annotations

import copy
import re
from typing import Iterator, Optional, Tuple

from lxml import etree

from .preprocess import PadInfo

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
DRAWABLE = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "image", "use"}
NON_RENDERED = {"defs", "clipPath", "mask", "pattern", "symbol", "marker", "linearGradient",
                "radialGradient", "filter", "style", "title", "desc", "metadata"}


def local(tag) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def parse(svg: str) -> etree._Element:
    parser = etree.XMLParser(recover=True, huge_tree=True)
    return etree.fromstring(svg.encode("utf-8"), parser)


def tostring(root: etree._Element) -> str:
    return etree.tostring(root, encoding="unicode")


def _num(v: Optional[str]) -> Optional[float]:
    if v is None:
        return None
    m = re.match(r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", v)
    return float(m.group(1)) if m else None


def viewbox(root: etree._Element) -> Tuple[float, float, float, float]:
    vb = root.get("viewBox")
    if vb:
        parts = [float(p) for p in re.split(r"[\s,]+", vb.strip()) if p]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return tuple(parts)  # type: ignore[return-value]
    w, h = _num(root.get("width")), _num(root.get("height"))
    if w and h:
        return (0.0, 0.0, w, h)
    raise ValueError("SVG has neither a usable viewBox nor width/height")


def iter_drawables(root: etree._Element) -> Iterator[etree._Element]:
    """Drawable leaf elements in paint order, skipping defs/clipPath/mask/... subtrees."""

    def walk(el):
        for child in el:
            name = local(child.tag)
            if not name or name in NON_RENDERED:
                continue
            if name in DRAWABLE:
                yield child
            elif name in ("g", "a", "switch", "svg"):
                yield from walk(child)

    yield from walk(root)


def unpad(svg: str, pad: PadInfo) -> str:
    """Crop the SVG back to the original image frame (drops the gray padding).

    The model sees a ``pad.canvas``-pixel square. Whatever coordinate system its
    SVG uses, we map canvas pixels to that system linearly through the viewBox.
    """
    root = parse(svg)
    mx, my, vw, vh = viewbox(root)
    kx, ky = vw / pad.canvas, vh / pad.canvas
    root.set("viewBox", f"{mx + pad.x0 * kx:.3f} {my + pad.y0 * ky:.3f} {pad.w * kx:.3f} {pad.h * ky:.3f}")
    root.set("width", str(pad.orig_w))
    root.set("height", str(pad.orig_h))
    root.attrib.pop("preserveAspectRatio", None)
    return tostring(root)


def clone(root: etree._Element) -> etree._Element:
    return copy.deepcopy(root)
