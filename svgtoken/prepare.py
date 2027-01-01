"""Build the training data. Every step skips what exists and can be cut over GPUs with --rank / --world.

Photos with a full SVG (index parquet: id, w, h, caption, split; files as in svgtoken.decoder.dataset):
  label     Mask2Former labels, COCO or ADE20K classes by the photo's hash            -> <out>/<pp>/<id>.{npz,json}
  drafts    labels -> drafts at 10 % of the photo's own full SVG                      -> <out>/<pp>/<id>.svg
COCO train2017 and ADE20K training with their ground-truth panoptic labels:
  coco, ade                                                      -> <gt>/labels/<key>.{npz,json}, <gt>/<set>.jsonl
  caption   one sentence per photo (Qwen2.5-VL-7B)               -> <gt>/captions_<rank>.jsonl
  gt-drafts labels + captions -> drafts and the decoder's extra index    -> <gt>/drafts/<key>.svg, <gt>/extra.parquet
Encoder:
  encoder   photo -> draft pairs from both sources               -> <out>/{train,val,val_gt}.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import zipfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from svgtoken.config import ASSETS, read_jsonl, shard
from svgtoken.draft import BUDGET, build, ntok, photo_root, regions_of, short

FULL_TOKENS = {"cocotr": 9160, "adetr": 8829}  # median length of full SVGs on COCO val and ADE20K val
RAW_ROOT = '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'


def train_ids(index, n: int) -> list[str]:
    """The first n training ids in a fixed random order (n = 0: all)."""
    import pandas as pd
    df = pd.read_parquet(index, columns=["id", "split"])
    ids = sorted(df[df.split == "train"].id.tolist())
    random.Random(0).shuffle(ids)
    return ids[:n or None]


def vocab_of(pid: str) -> str:
    return "coco" if int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 2 == 0 else "ade"


def save_labels(stem: Path, L, segs, **info):
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{stem}.npz", seg=L)
    Path(f"{stem}.json").write_text(json.dumps(dict(**info, segments=segs)))


def run(fn, jobs, procs: int, what: str) -> list:
    """fn over jobs in processes, results in order; a job returns a dict, with "error" when it failed."""
    ok, bad = [], 0
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap(fn, jobs, chunksize=8)):
            if "error" in r:
                bad += 1
                if bad <= 5:
                    print(r, flush=True)
            else:
                ok.append(r)
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    print(f"{what}: {len(ok)} done, {bad} failed", flush=True)
    return ok


def guarded(fn):
    def wrapped(job, *a, **k):
        try:
            return fn(job, *a, **k)
        except Exception as e:  # noqa: BLE001
            return dict(job=str(job)[:200], error=repr(e)[:200])
    return wrapped


# ---------------------------------------------------------------- photos with a full SVG


def cmd_label(a):
    from svgtoken.segment import Segmenter
    ids = train_ids(a.index, a.n)[a.rank::a.world]
    for vocab in ("coco", "ade"):
        seg, n = Segmenter(vocab), 0
        for pid in ids:
            stem = shard(a.out, pid) / pid
            if vocab_of(pid) != vocab or stem.with_suffix(".json").exists():
                continue
            try:
                img = Image.open(shard(a.photos, pid) / f"{pid}.jpg").convert("RGB")
            except Exception as e:  # noqa: BLE001
                print("skip", pid, repr(e)[:100], flush=True)
                continue
            if max(img.size) > 1024:  # drafts live on a 256 grid
                s = 1024 / max(img.size)
                img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.BILINEAR)
            L, segs = seg(img, threshold=0.5, overlap=0.8)
            save_labels(stem, L, segs, id=pid, vocab=vocab)
            n += 1
        print(f"rank {a.rank}: {n} photos labelled with {vocab} classes", flush=True)


def _draft(job, a):
    pid, caption = job
    p = shard(a.out, pid) / f"{pid}.svg"
    if not p.exists():
        stem = shard(a.labels, pid) / pid
        segs = json.loads(stem.with_suffix(".json").read_text())["segments"]
        full = (shard(a.svgs, pid) / f"{pid}.svg").read_text()
        photo = Image.open(shard(a.photos, pid) / f"{pid}.jpg").convert("RGB")
        regs = regions_of(np.load(stem.with_suffix(".npz"))["seg"], segs, photo)
        svg = build(full, *regs, BUDGET * ntok(full), short(caption))[0]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(svg)
    return dict(id=pid)


def draft_job(job, a):
    return guarded(_draft)(job, a)


def cmd_drafts(a):
    import pandas as pd
    df = pd.read_parquet(a.index, columns=["id", "caption"])
    caps = dict(zip(df.id, df.caption.fillna("")))
    jobs = [(i, caps[i]) for i in train_ids(a.index, a.n) if (shard(a.labels, i) / f"{i}.json").exists()]
    run(partial(draft_job, a=a), jobs, a.procs, "drafts")


# ---------------------------------------------------------------- COCO and ADE20K ground truth

_zip = None


def _coco(job, a, cats):
    global _zip
    im, ann, member = job
    key = f"cocotr_{im['id']:012d}"
    stem = Path(a.gt) / "labels" / key
    if not stem.with_suffix(".json").exists():
        if _zip is None:
            _zip = zipfile.ZipFile(a.panoptic_zip)
        pan = np.array(Image.open(io.BytesIO(_zip.read(member))).convert("RGB")).astype(np.int64)
        L = (pan[..., 0] + 256 * pan[..., 1] + 65536 * pan[..., 2]).astype(np.int32)
        if L.shape != (im["height"], im["width"]):
            raise ValueError(f"label map {L.shape}, image {im['height']} x {im['width']}")
        segs = [dict(id=int(s["id"]), name=cats[s["category_id"]]["name"],
                     isthing=bool(cats[s["category_id"]]["isthing"])) for s in ann["segments_info"]]
        save_labels(stem, L, segs, key=key)
    return dict(key=key, dataset="cocotr", image=str((Path(a.images) / im["file_name"]).resolve()))


def coco_job(job, a, cats):
    return guarded(_coco)(job, a, cats)


def write_rows(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def cmd_coco(a):
    js = json.loads(Path(a.panoptic_json).read_text())
    cats, imgs = {c["id"]: c for c in js["categories"]}, {i["id"]: i for i in js["images"]}
    with zipfile.ZipFile(a.panoptic_zip) as z:
        members = {n.rsplit("/", 1)[-1]: n for n in z.namelist()}
    jobs = [(imgs[x["image_id"]], x, members[x["file_name"]]) for x in js["annotations"]
            if (Path(a.images) / imgs[x["image_id"]]["file_name"]).exists()]
    write_rows(Path(a.gt) / "cocotr.jsonl", run(partial(coco_job, a=a, cats=cats), jobs, a.procs, "COCO labels"))


def ade_panoptic(sem, ins):
    """ADE20K panoptic labels as Mask2Former's prepare_ade20k_pan_seg.py: stuff from the semantic map, objects from the
    instance map, pasted over it. sem: annotations/*.png; ins: annotations_instance/*.png."""
    cats = {c["id"]: c for c in json.loads((ASSETS / "categories_ade.json").read_text())}
    to_sem = {int(k): v for k, v in json.loads((ASSETS / "ade_instance_to_semantic.json").read_text()).items()}
    sem = sem.astype(np.int64) - 1
    L, classes = np.zeros(sem.shape, np.int32), []
    for c in np.unique(sem):
        if 0 <= c < 150 and not cats[int(c)]["isthing"]:
            classes.append(int(c))
            L[sem == c] = len(classes)
    icat, iid = ins[..., 0].astype(np.int64) - 1, ins[..., 1]
    for t in np.unique(iid):
        m = iid == t
        ic = np.unique(icat[m])
        if t and len(ic) == 1 and int(ic[0]) in to_sem:
            classes.append(to_sem[int(ic[0])])
            L[m] = len(classes)
    area = np.bincount(L.ravel(), minlength=len(classes) + 1)
    return L, [dict(id=i + 1, name=cats[c]["name"], isthing=bool(cats[c]["isthing"]))
               for i, c in enumerate(classes) if area[i + 1] > 0]


def _ade(img, a):
    key, root = f"adetr_{img.stem}", Path(a.root)
    stem = Path(a.gt) / "labels" / key
    if not stem.with_suffix(".json").exists():
        sem = np.asarray(Image.open(root / "annotations" / "training" / f"{img.stem}.png"))
        ins = np.asarray(Image.open(Path(a.instances) / "training" / f"{img.stem}.png"))
        save_labels(stem, *ade_panoptic(sem, ins), key=key)
    return dict(key=key, dataset="adetr", image=str(img.resolve()))


def ade_job(img, a):
    return guarded(_ade)(img, a)


def cmd_ade(a):
    imgs = sorted((Path(a.root) / "images" / "training").glob("*.jpg"))
    write_rows(Path(a.gt) / "adetr.jsonl", run(partial(ade_job, a=a), imgs, a.procs, "ADE20K labels"))


def gt_rows(gt) -> list[dict]:
    return [r for s in ("cocotr", "adetr") if (Path(gt) / f"{s}.jsonl").exists()
            for r in read_jsonl(Path(gt) / f"{s}.jsonl")]


def captions(gt) -> dict:
    return {r["key"]: r["caption"] for p in Path(gt).glob("captions_*.jsonl") for r in read_jsonl(p)}


def cmd_caption(a):
    from svgtoken.caption import Captioner
    done = captions(a.gt)
    rows = [r for r in gt_rows(a.gt)[a.rank::a.world] if r["key"] not in done]
    cap = Captioner()
    with open(Path(a.gt) / f"captions_{a.rank}.jsonl", "a") as f:
        for k in range(0, len(rows), a.batch):
            part = rows[k:k + a.batch]
            for r, c in zip(part, cap([r["image"] for r in part])):
                f.write(json.dumps(dict(key=r["key"], caption=c)) + "\n")
            f.flush()
            print(f"rank {a.rank}: {k + len(part)}/{len(rows)} captions", flush=True)


def _gt_draft(job, a):
    r, caption = job
    stem = Path(a.gt) / "labels" / r["key"]
    photo = Image.open(r["image"]).convert("RGB")
    p = Path(a.gt) / "drafts" / f"{r['key']}.svg"
    if not p.exists():
        L = np.load(stem.with_suffix(".npz"))["seg"]
        if L.shape != (photo.height, photo.width):
            raise ValueError(f"label map {L.shape}, photo {photo.size}")
        regs = regions_of(L, json.loads(stem.with_suffix(".json").read_text())["segments"], photo)
        svg = build(photo_root(*photo.size) + "</svg>", *regs, BUDGET * FULL_TOKENS[r["dataset"]], short(caption))[0]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(svg)
    return dict(id=r["key"], w=photo.width, h=photo.height, caption="", label=r["dataset"], split="train",
                photo=r["image"], draft=str(p.resolve()))


def gt_draft_job(job, a):
    return guarded(_gt_draft)(job, a)


def cmd_gt_drafts(a):
    import pandas as pd
    caps = captions(a.gt)
    jobs = [(r, caps[r["key"]]) for r in gt_rows(a.gt) if r["key"] in caps]
    rows = run(partial(gt_draft_job, a=a), jobs, a.procs, "ground-truth drafts")
    pd.DataFrame(sorted(rows, key=lambda r: r["id"])).to_parquet(Path(a.gt) / "extra.parquet", index=False)


# ---------------------------------------------------------------- encoder


def to_raw(svg: str) -> str:
    """The draft as the encoder writes it: same coordinates, root of the padded 1024 square instead of the photo's."""
    s = svg.lstrip()
    if not s.startswith("<svg"):
        raise ValueError(s[:80])
    return RAW_ROOT + s[s.index(">") + 1:]


def _pair(job):
    pid, image, draft = job
    tgt = to_raw(Path(draft).read_text())
    return dict(id=pid, image=image, target=tgt, tokens=ntok(tgt))


def pair_job(job):
    return guarded(_pair)(job)


def cmd_encoder(a):
    import pandas as pd
    own = [(p.stem, str((shard(a.photos, p.stem) / f"{p.stem}.jpg").resolve()), str(p))
           for p in sorted(Path(a.drafts).glob("*/*.svg"), key=lambda p: p.stem)]
    random.Random(0).shuffle(own)
    gt = []
    if a.extra_index:
        gt = [(r.id, r.photo, r.draft) for r in pd.read_parquet(a.extra_index).itertuples()]
        random.Random(0).shuffle(gt)
    val, val_gt, train = own[:a.val], gt[:a.val // 2], own[a.val:] + gt[a.val // 2:] * a.gt_repeat
    random.Random(1).shuffle(train)
    for name, jobs in (("val", val), ("val_gt", val_gt), ("train", train)):
        write_rows(Path(a.out) / f"{name}.jsonl", run(pair_job, jobs, a.procs, name))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *opts, procs=False, ranks=False):
        p = sub.add_parser(name)
        for o in opts:
            p.add_argument(f"--{o}", required=True)
        if procs:
            p.add_argument("--procs", type=int, default=16)
        if ranks:
            p.add_argument("--rank", type=int, default=0)
            p.add_argument("--world", type=int, default=1)
        p.set_defaults(fn=fn)
        return p

    p = add("label", cmd_label, "index", "photos", "out", ranks=True)
    p.add_argument("--n", type=int, default=0, help="only the first n photos (24000 for the first decoder stage)")
    p = add("drafts", cmd_drafts, "index", "photos", "svgs", "labels", "out", procs=True)
    p.add_argument("--n", type=int, default=0)
    p = add("coco", cmd_coco, "images", "panoptic-json", "panoptic-zip", "gt", procs=True)
    p = add("ade", cmd_ade, "root", "instances", "gt", procs=True)
    p = add("caption", cmd_caption, "gt", ranks=True)
    p.add_argument("--batch", type=int, default=32)
    add("gt-drafts", cmd_gt_drafts, "gt", procs=True)
    p = add("encoder", cmd_encoder, "photos", "drafts", "out", procs=True)
    p.add_argument("--extra-index", default=None)
    p.add_argument("--gt-repeat", type=int, default=1, help="copies of the ground-truth pairs (2 in stage c2, 1 in c3)")
    p.add_argument("--val", type=int, default=256)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
