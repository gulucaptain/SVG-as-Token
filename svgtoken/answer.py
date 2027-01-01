"""Semantic SVG + question -> answer: a frozen, text-only LLM reads the draft and never sees the photo (vLLM).

    python -m svgtoken.answer "How many dogs are there?" --svg drafts/park.svg
    python -m svgtoken.answer "Where is the dog?" --svg drafts/park.svg --choices "left of the bench" "right of the bench"
    python -m svgtoken.answer --questions questions.jsonl --drafts drafts/ --out answers.jsonl

questions.jsonl has one question per line: {"svg": "park.svg", "question": "..."}, optionally with
  "choices": ["...", ...]       multiple choice, as for CV-Bench: the model reasons, then names an option
  "box": [x0, y0, x1, y1]       a "red box" the question refers to, in pixels of the photo
Questions without choices get a word or a short phrase, as for VQAv2, without reasoning.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from svgtoken.config import read_jsonl
from svgtoken.text_to_draft import add_llm_args, load_llm

MODEL = "Qwen/Qwen3-8B"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

INTRO_CHOICE = ("Here is an SVG drawing of a photo. Each path is one object or region of the photo, named by its "
                "data-sem attribute and filled with its average colour; larger regions are drawn first.")
INTRO_OPEN = ("Here is an SVG drawing of a photo. Shapes with a data-sem attribute are objects or regions of the photo, "
              "named by that attribute; a <desc>, if present, describes the photo; any other shapes add detail.")
HAS_DESC = " Its <desc> describes the photo."
HAS_BOX = ' The rectangle with data-sem="red box" is the red box that the question refers to.'

ASK_REASON = ("Think it through step by step, then end your reply with the final answer as the option's letter in "
              "parentheses, for example (A).")
ASK_DIRECT = "Answer with the option's letter from the given choices directly."
ASK_OPEN = "Answer the question using a single word or phrase."


def add_box(svg: str, box) -> str:
    """The draft with a red box, given in pixels of the photo, as its last shape."""
    root = re.search(r'<svg\b[^>]*?\bwidth="([\d.]+)"[^>]*?\bheight="([\d.]+)"', svg)
    grid = re.search(r'<rect width="([\d.]+)" height="([\d.]+)"', svg)
    if not root or not grid:
        raise ValueError("the draft has no size or no background rect")
    sx, sy = (float(g) / float(p) for g, p in zip(grid.groups(), root.groups()))
    x0, y0, x1, y1 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
    rect = (f'<rect data-sem="red box" x="{x0:.0f}" y="{y0:.0f}" width="{max(1, x1 - x0):.0f}" '
            f'height="{max(1, y1 - y0):.0f}" fill="none" color="#ff0000"/>')
    i = svg.rindex("</g>")
    return svg[:i] + rect + "\n" + svg[i:]


def prompt(svg: str, question: str, choices=None, box=None, reason: bool = True) -> str:
    svg = svg.strip()
    if box:
        svg = add_box(svg, box)
    if not choices:
        return f"{INTRO_OPEN}{HAS_BOX if box else ''}\n\n{svg}\n\nQuestion: {question}\n{ASK_OPEN}"
    intro = INTRO_CHOICE + (HAS_DESC if "<desc>" in svg else "") + (HAS_BOX if box else "")
    options = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return (f"{intro}\n\n{svg}\n\n{question} Select from the following choices.\n{options}\n"
            f"{ASK_REASON if reason else ASK_DIRECT}")


def final(text: str) -> str:
    """The reply without reasoning and special tokens; "" when it ended before the final answer."""
    if "<|channel|>final<|message|>" in text:  # gpt-oss
        text = text.split("<|channel|>final<|message|>")[-1]
    elif "<|channel|>" in text:
        return ""
    return re.sub(r"<\|[^|]*\|>", "", text.split("</think>")[-1]).strip()


def option(reply: str, choices) -> int | None:
    """Index of the chosen option: the last "(B)", else a leading "B" or "B.", else the text of the option itself."""
    found = re.findall(r"\(([A-Z])\)", reply)
    lead = re.match(r"([A-Z])(?:[.):\s]|$)", reply)
    m = found[-1] if found else lead.group(1) if lead else None
    if m and LETTERS.index(m) < len(choices):
        return LETTERS.index(m)
    t = reply.lower().rstrip(".").strip()
    return next((i for i, c in enumerate(choices) if t == str(c).lower()), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--svg", default=None, help="the draft that the question is about")
    ap.add_argument("--choices", nargs="+", default=None)
    ap.add_argument("--box", nargs=4, type=float, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--questions", default=None, help=".jsonl with many questions")
    ap.add_argument("--drafts", default=".", help="folder of the drafts that --questions names")
    ap.add_argument("--out", default=None, help="write the answers to this .jsonl")
    add_llm_args(ap, max_tokens=4096, thinking=True)
    ap.set_defaults(model=MODEL)
    a = ap.parse_args()
    if a.questions:
        qs, root = read_jsonl(a.questions), Path(a.drafts)
    elif a.question and a.svg:
        qs, root = [dict(svg=a.svg, question=a.question, choices=a.choices, box=a.box)], Path(".")
    else:
        ap.error("give a question with --svg, or --questions")

    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    llm = load_llm(a)
    for multiple in (True, False):  # the two kinds of question differ in whether the model reasons
        group = [q for q in qs if bool(q.get("choices")) == multiple]
        if not group:
            continue
        think = multiple and a.thinking
        convs = [[{"role": "user", "content": prompt((root / q["svg"]).read_text(), q["question"], q.get("choices"),
                                                     q.get("box"), think)}] for q in group]
        if think:
            sps = [SamplingParams(temperature=0.0, max_tokens=a.max_tokens, skip_special_tokens=False)] * len(group)
        elif multiple:
            sps = [SamplingParams(temperature=0.0, max_tokens=2, structured_outputs=StructuredOutputsParams(
                choice=list(LETTERS[:len(q["choices"])]))) for q in group]
        else:
            sps = [SamplingParams(temperature=0.0, max_tokens=16, skip_special_tokens=False)] * len(group)
        for q, r in zip(group, llm.chat(convs, sps, use_tqdm=True, chat_template_kwargs=dict(enable_thinking=think))):
            o = r.outputs[0]
            cut = think and len(o.token_ids) >= a.max_tokens  # stopped in the middle of its reasoning
            reply = "" if cut else final(o.text)
            if multiple:
                i = option(reply, q["choices"])
                q["answer"] = None if i is None else q["choices"][i]
            else:
                q["answer"] = reply
    for q in qs:
        print(f"{q['svg']}: {q['question']} -> {q['answer']}", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs))


if __name__ == "__main__":
    main()
