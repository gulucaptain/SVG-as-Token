"""Text prompt -> semantic SVG draft: a text-only LLM plans the photo from four examples, without training (vLLM).

    python -m svgtoken.text_to_draft "a red dog left of a bench" --out plans/
    python -m svgtoken.text_to_draft --prompts prompts.txt --out plans/ --samples 4 [--polygons]

--prompts: one prompt per line, or .jsonl with a "prompt" field (GenEval's metadata file works as it is).
Writes plans/<prompt index>_<sample>.svg, plans/prompts.jsonl and plans/plan.json. Then draw them with
    python -m svgtoken.decode plans/*.svg --out images/ --sample-seeds
"""
from __future__ import annotations

import argparse
import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from svgtoken.config import ASSETS, read_jsonl
from svgtoken.draft import to_boxes

MODEL = "Qwen/Qwen3-32B-FP8"
EXAMPLES = ["cocotr_000000453517", "cocotr_000000481252", "cocotr_000000164493", "cocotr_000000488014"]
HEAD = ('<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 1024 1024">')
GOPEN = ('<g transform="matrix(4 0 0 4 0 0)" fill="currentColor" stroke="currentColor" stroke-width="1.2" '
         'stroke-linejoin="round" fill-rule="evenodd">')

SYSTEM = f"""You plan photos as semantic SVG drafts. A draft is a coarse map of the photo: one filled polygon per object instance or background region, drawn on a grid, each named by its data-sem attribute and filled with the region's average colour.

Format rules:
- Output only the SVG, nothing else.
- The photo is square. Start with exactly these two lines, with your own one-sentence description in <desc>:
{HEAD}
<desc>...</desc>
then this group, whose grid is 256 x 256 (x to the right, y downwards, 0..256):
{GOPEN}
- First a background rect: <rect width="256" height="256" fill="#rrggbb"/>
- Then one <path color="#rrggbb" data-sem="name" d="..."/> per region, larger and farther regions first, smaller and nearer objects last (later paths are drawn on top). Use straight-line path commands (M, l or L, z) with integer grid coordinates.
- Every object instance gets its own path: three dogs means three separate paths named "dog". Background regions (sky, wall, grass, floor, table, road, ...) are paths too.
- Use COCO-style class names for objects (person, dog, bench, dining table, tv, potted plant, ...).
- The colour attribute is the average colour of that region in the photo, so an object's colour in the description must show in its fill.
- Positions follow the description: "A left of B" puts A's centre clearly to the left of B's; "above" / "below" likewise in y.
- The <desc> must keep every object, count, colour and spatial relation of the request.
- Close with </g></svg>.

Here are drafts of real photos (their canvases are not all square; yours is):
"""

BOX_EDITS = [  # the same instructions for rectangle drafts
    ("one filled polygon per object instance or background region",
     "one filled axis-aligned rectangle (the region's bounding box) per object instance or background region"),
    ("Use straight-line path commands (M, l or L, z) with integer grid coordinates.",
     "Each path is a rectangle written as M x y l w 0 0 h -w 0 z with integer grid coordinates (x, y = top-left "
     "corner, w, h = width and height)."),
]


def system_prompt(boxes: bool = True) -> str:
    ex = [(ASSETS / "few_shot" / f"{k}.svg").read_text().strip() for k in EXAMPLES]
    msg = SYSTEM
    if boxes:
        ex = [to_boxes(e) for e in ex]
        for old, new in BOX_EDITS:
            assert old in msg, old
            msg = msg.replace(old, new)
    return msg + "\n\n".join(f"Example {i + 1}:\n{s}" for i, s in enumerate(ex))


def clean(text: str) -> str | None:
    """The draft in an LLM reply, rewritten with our root and group; None when there is none or it does not parse."""
    m = re.search(r"<svg\b.*?</svg>", text.split("</think>")[-1], re.S)
    if not m:
        return None
    try:
        root = ET.fromstring(m.group(0))
    except ET.ParseError:
        return None
    ns = "{http://www.w3.org/2000/svg}"
    desc, g = root.find(f"{ns}desc"), root.find(f"{ns}g")
    if g is None:
        return None
    rect, paths = None, []
    for el in g:
        tag = el.tag.replace(ns, "")
        if tag == "rect" and rect is None:
            rect = el.get("fill", "#808080")
        elif tag == "path" and el.get("d"):
            paths.append((el.get("color") or el.get("fill") or "#808080", el.get("data-sem", ""), el.get("d")))
    if not paths:
        return None
    out = [HEAD]
    if desc is not None and (desc.text or "").strip():
        out.append(f"<desc>{html.escape(desc.text.strip(), quote=False)}</desc>")
    out.append(GOPEN)
    out.append(f'<rect width="256" height="256" fill="{rect or "#808080"}"/>')
    for col, name, d in paths:
        sem = f' data-sem="{html.escape(name)}"' if name else ""
        out.append(f'<path color="{col}"{sem} d="{d}"/>')
    out.append("</g></svg>")
    return "\n".join(out)


def add_llm_args(ap, max_tokens: int, thinking: bool):
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--gpu-mem", type=float, default=0.5, help="share of the GPU vLLM may use")
    ap.add_argument("--gpus", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-tokens", type=int, default=max_tokens)
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=thinking,
                    help="let the model reason before it answers (default as in the paper: off to plan, on to check)")


def load_llm(a):
    from vllm import LLM
    return LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
               tensor_parallel_size=a.gpus, enable_prefix_caching=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("prompt", nargs="*")
    ap.add_argument("--prompts", default=None, help=".txt (one per line) or .jsonl (field prompt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1, help="drafts per prompt")
    ap.add_argument("--polygons", action="store_true", help="polygons instead of rectangles")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--retries", type=int, default=3, help="rounds over replies that hold no valid draft")
    add_llm_args(ap, max_tokens=4096, thinking=False)
    a = ap.parse_args()
    P = list(a.prompt)
    if a.prompts:
        P += [r["prompt"] for r in read_jsonl(a.prompts)] if a.prompts.endswith(".jsonl") else \
            [l.strip() for l in open(a.prompts) if l.strip()]
    if not P:
        ap.error("no prompt given")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    listed = "".join(json.dumps(dict(prompt=p), ensure_ascii=False) + "\n" for p in P)
    if (out / "prompts.jsonl").exists() and (out / "prompts.jsonl").read_text() != listed:
        raise SystemExit(f"{out} holds the drafts of other prompts; choose another --out")
    (out / "prompts.jsonl").write_text(listed)
    boxes = not a.polygons
    (out / "plan.json").write_text(json.dumps(dict(boxes=boxes, model=a.model)))
    todo = [(i, n) for i in range(len(P)) for n in range(a.samples) if not (out / f"{i:05d}_{n}.svg").exists()]
    if not todo:
        return
    from vllm import SamplingParams
    llm, sysmsg = load_llm(a), system_prompt(boxes)
    for attempt in range(a.retries):
        convs = [[{"role": "system", "content": sysmsg},
                  {"role": "user", "content": f"Request: {P[i]}\nWrite the draft."}] for i, _ in todo]
        sps = [SamplingParams(temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens, seed=1000 * attempt + n)
               for _, n in todo]
        res = llm.chat(convs, sps, use_tqdm=True, chat_template_kwargs=dict(enable_thinking=a.thinking))
        bad = []
        for (i, n), r in zip(todo, res):
            svg = clean(r.outputs[0].text)
            if svg is None:
                bad.append((i, n))
            else:
                (out / f"{i:05d}_{n}.svg").write_text(to_boxes(svg) if boxes else svg)
        print(f"attempt {attempt}: {len(todo) - len(bad)} drafts, {len(bad)} unusable replies", flush=True)
        todo = bad
        if not todo:
            break


if __name__ == "__main__":
    main()
