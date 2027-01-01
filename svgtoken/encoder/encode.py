"""Photo -> draft with the fine-tuned Unlimited-SVG, no segmenter involved.

    python -m svgtoken.encoder.encode serve --port 10140                  # vLLM on one GPU; blocks
    python -m svgtoken.encoder.encode run photos/*.jpg --out drafts/ --port 10140
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lxml import etree
from PIL import Image, ImageOps

from svgtoken.config import WEIGHTS
from svgtoken.draft import ROOT, photo_root
from svgtoken.svg.preprocess import CANVAS, PAD_COLOR

NAME = "Unlimited-SVG"
TEMPERATURE = 0.65  # greedy decoding runs into loops
MAX_TOKENS = 4096


def merged_model() -> str:
    from huggingface_hub import snapshot_download
    return str(Path(snapshot_download(WEIGHTS, allow_patterns="encoder/merged/*")) / "encoder" / "merged")


def serve(a):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0")
    os.execvp("vllm", [
        "vllm", "serve", a.model or merged_model(), "--served-model-name", NAME, "--trust-remote-code",
        "--no-enable-prefix-caching", "--mm-processor-cache-gb", "0", "--limit-mm-per-prompt", '{"image":1}',
        "--max-model-len", "8192", "--max-num-seqs", "32", "--gpu-memory-utilization", str(a.gpu_mem),
        "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}',
        "--host", "127.0.0.1", "--port", str(a.port)])


def load_photo(path) -> Image.Image:
    """RGB with the EXIF rotation applied and transparency on white."""
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        return bg
    return im.convert("RGB")


ELEM = re.compile(r"<(?:desc>.*?</desc>|g\b[^>]*>|rect\b[^>]*/>|path\b[^>]*/>)", re.S)


def salvage(raw: str) -> str:
    """Repair a looping or truncated output: every complete element once, then the closing tags."""
    s = raw.find("<svg")
    m = ROOT.match(raw, s) if s >= 0 else None
    if not m:
        return raw
    out, seen, opened = [m.group(0)], set(), 0
    for e in ELEM.finditer(raw, m.end()):
        t = e.group(0)
        if t.startswith("<path"):
            k = (re.search(r'data-sem="[^"]*"', t) or [""])[0], (re.search(r' d="[^"]*"', t) or [""])[0]
            if k in seen:
                continue
            seen.add(k)
        if t.startswith("<g"):
            if opened:
                continue
            opened = 1
        out.append(t)
    return "\n".join(out) + "\n" + "</g>" * opened + "</svg>"


def body_of(raw: str) -> str:
    """What the root element of an output contains; "" when the output is not closed or not well-formed."""
    s, e = raw.find("<svg"), raw.rfind("</svg>")
    if s < 0 or e < s:
        return ""
    svg = raw[s:e + 6]
    try:
        etree.fromstring(svg.encode())
    except etree.XMLSyntaxError:
        return ""
    return svg[ROOT.match(svg).end():-6]


def encode(path, url: str, seed: int | None = None, temperature: float = TEMPERATURE, max_tokens: int = MAX_TOKENS) -> str:
    """The draft of a photo in the photo's frame; a root without regions when the output is unusable."""
    rgb, buf = load_photo(path), io.BytesIO()
    ImageOps.pad(rgb, (CANVAS, CANVAS), method=Image.Resampling.BICUBIC, color=PAD_COLOR).save(buf, format="PNG")
    body = dict(model=NAME, temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1, max_tokens=max_tokens,
                seed=zlib.crc32(Path(path).name.encode()) & 0x7FFFFFFF if seed is None else seed,
                messages=[dict(role="user", content=[
                    dict(type="image_url", image_url=dict(
                        url="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())),
                    dict(type="text", text="<image> SVG:")])])
    req = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        raw = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    return photo_root(*rgb.size) + body_of(salvage(raw)) + "</svg>"


def run(a):
    url, t0 = f"http://127.0.0.1:{a.port}/v1", time.time()
    while True:
        try:
            urllib.request.urlopen(f"{url}/models", timeout=5).close()
            break
        except OSError:
            if time.time() - t0 > a.wait:
                sys.exit(f"no server at {url}; start one with `serve`")
            time.sleep(5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def job(p):
        svg = encode(p, url, a.seed, a.temperature)
        (out / f"{Path(p).stem}.svg").write_text(svg)
        return f"{p}: {svg.count('<path')} regions"

    with ThreadPoolExecutor(8) as ex:
        for line in ex.map(job, a.photos):
            print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--model", default=None, help="merged encoder (default: encoder/merged of the weight repo)")
    s.add_argument("--gpu-mem", type=float, default=0.5, help="share of the GPU vLLM may use; about 17 GB is enough")
    s.add_argument("--port", type=int, default=10140)
    e = sub.add_parser("run")
    e.add_argument("photos", nargs="+")
    e.add_argument("--out", required=True)
    e.add_argument("--port", type=int, default=10140)
    e.add_argument("--seed", type=int, default=None, help="default: from the file name")
    e.add_argument("--temperature", type=float, default=TEMPERATURE)
    e.add_argument("--wait", type=float, default=900, help="seconds to wait for the server")
    a = ap.parse_args()
    serve(a) if a.cmd == "serve" else run(a)


if __name__ == "__main__":
    main()
