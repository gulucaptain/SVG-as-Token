"""One round of self-correction: the LLM compares each generated image with its request and rewrites the draft if needed.

The image is read back into a draft by a panoptic model (EoMT), so the LLM never needs to see pixels.

    python -m svgtoken.self_check readback images/*.png --out readback/             # segmenter
    python -m svgtoken.self_check check --plans plans/ --readback readback/ --out checks/      # LLM (vLLM)
    python -m svgtoken.decode checks/retry/*.svg --out images_fixed/ --sample-seeds --seed-shift 100

checks/<id>.json has the verdict and the problem; checks/retry/<id>.svg exists for every rejected image: the corrected
draft, or the original one when the reply holds no usable correction. Images without a retry stay as they are.
--plan-only judges the draft itself, without a read-back.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from svgtoken.config import read_jsonl
from svgtoken.draft import build, regions_of, to_boxes
from svgtoken.text_to_draft import add_llm_args, clean, load_llm, system_prompt

SQUARE = '<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 1024 1024"></svg>'

CHECK_RULES = """
You now check drafts you wrote. Check the request item by item: every requested object is present with exactly the requested number of instances (count the paths of that class), each requested colour shows in that object's fill, and every requested relative position holds between the centres of the objects' boxes (left / right / above / below). Ignore background regions and extra objects the request does not exclude.
End your reply with exactly one of:
VERDICT: YES
VERDICT: NO
After VERDICT: NO, write one line starting with "PROBLEM:" that says what is wrong, then a corrected draft for a new attempt: the complete SVG in the format above. Make each requested object large enough to recognise, with a plausible outline for its class, and clearly separated from the other objects."""
BOX_EDIT = ("with a plausible outline for its class, and", "with a plausible size for its class, and")

ASK_DRAFT = "Request: {prompt}\n\nYour draft for this request:\n{draft}\n\nDoes this draft satisfy the request?"
ASK_IMAGE = ("Request: {prompt}\n\nYour draft for this request:\n{draft}\n\nThis draft was rendered into a photo. "
             "A segmentation model then read the rendered photo back into a draft of the same format: it shows what is "
             "actually visible in the photo (colours are the average colours of the photo's regions; background "
             "regions are included; very small things may be missing):\n{readback}\n\n"
             "Does the photo satisfy the request? Judge the photo from the read-back draft, not from your plan.")


def rules(boxes: bool) -> str:
    assert BOX_EDIT[0] in CHECK_RULES
    return CHECK_RULES.replace(*BOX_EDIT) if boxes else CHECK_RULES


def read_back(L, segs, img) -> str:
    """Panoptic result of a generated image -> draft without <desc>, outlines at the finest tolerance."""
    return build(SQUARE, *regions_of(L, segs, img), float("inf"), "")[0]


def parse_check(text: str):
    """-> (verdict YES / NO / "" when missing, the PROBLEM line, corrected draft or None)"""
    body = text.split("</think>")[-1]
    vs = re.findall(r"VERDICT:\s*(YES|NO)", body)
    v = vs[-1] if vs else ""
    prob = re.search(r"PROBLEM:\s*(.*)", body)
    fix = clean(body[body.rfind("VERDICT"):]) if v == "NO" else None
    return v, prob.group(1).strip()[:300] if prob else "", fix


def cmd_readback(a):
    from PIL import Image

    from svgtoken.segment import Segmenter
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seg = Segmenter("coco", a.segmenter)
    for p in map(Path, a.images):
        img = Image.open(p).convert("RGB")
        (out / f"{p.stem}.svg").write_text(read_back(*seg(img), img))
    print(f"{len(a.images)} images read back", flush=True)


def cmd_check(a):
    if not a.plan_only and not a.readback:
        raise SystemExit("--readback is needed (or --plan-only)")
    plans, out = Path(a.plans), Path(a.out)
    boxes = json.loads((plans / "plan.json").read_text())["boxes"]
    prompts = [r["prompt"] for r in read_jsonl(plans / "prompts.jsonl")]
    (out / "retry").mkdir(parents=True, exist_ok=True)
    sysmsg = system_prompt(boxes) + "\n" + rules(boxes)
    todo, convs = [], []
    for p in sorted(plans.glob("*.svg")):
        rb = None if a.plan_only else Path(a.readback) / p.name
        if (out / f"{p.stem}.json").exists() or (rb and not rb.exists()):
            continue
        draft, prompt = p.read_text().strip(), prompts[int(p.stem.rsplit("_", 1)[0])]
        if rb:
            seen = rb.read_text().strip()
            user = ASK_IMAGE.format(prompt=prompt, draft=draft, readback=to_boxes(seen) if boxes else seen)
        else:
            user = ASK_DRAFT.format(prompt=prompt, draft=draft)
        todo.append(p)
        convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}])
    print(f"{len(todo)} to check", flush=True)
    if not todo:
        return
    from vllm import SamplingParams
    llm, n_no = load_llm(a), 0
    res = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=a.max_tokens), use_tqdm=True,
                   chat_template_kwargs=dict(enable_thinking=a.thinking))
    for p, r in zip(todo, res):
        v, prob, fix = parse_check(r.outputs[0].text)
        if v == "NO":
            n_no += 1
            retry = p.read_text() if fix is None else to_boxes(fix) if boxes else fix
            (out / "retry" / p.name).write_text(retry)
        (out / f"{p.stem}.json").write_text(json.dumps(dict(verdict=v, problem=prob, corrected=fix is not None)))
    print(f"{n_no} of {len(todo)} rejected", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("readback", help="generated images -> drafts of what they show")
    r.add_argument("images", nargs="+")
    r.add_argument("--out", required=True)
    r.add_argument("--segmenter", choices=["eomt", "m2f", "oneformer"], default="eomt")
    c = sub.add_parser("check", help="accept each image or write a new draft")
    c.add_argument("--plans", required=True)
    c.add_argument("--readback", default=None)
    c.add_argument("--plan-only", action="store_true")
    c.add_argument("--out", required=True)
    add_llm_args(c, max_tokens=8192, thinking=True)
    a = ap.parse_args()
    cmd_readback(a) if a.cmd == "readback" else cmd_check(a)


if __name__ == "__main__":
    main()
