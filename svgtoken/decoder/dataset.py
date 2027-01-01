"""(photo, SVG) pairs in aspect-ratio buckets, rendered on the fly.

With probability p_draft an item uses the photo's semantic draft, otherwise its full SVG or one of the simplified
versions L1-L3 (drawn uniformly). Rows of the extra index (COCO / ADE20K with ground-truth drafts) always use their draft.
Photo and SVG share one crop window; with probability p_crop the item goes to a square, 3:4 or 4:3 bucket.
Prompt: "" for 10 % of the items; the instruction + the draft's own text for drafts; the instruction, for 70 % followed by
the caption, for full SVGs.

`regions` selects the second-stage variants of the paper:
  coarse    draft shapes are randomly coarsened (svgtoken.decoder.shape_aug)
  plain     never coarsened; the coarsening is still computed, so all later random decisions match a coarse run
  blank     the decoder never sees a region: only the background colour is drawn, the text still names every region
"""
from __future__ import annotations

import faulthandler
import math
import random
import signal
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from svgtoken.config import INSTRUCTION, LEVELS, shard
from svgtoken.decoder.condition import apply_crop, buckets, nearest_bucket, plan_crop, render_condition
from svgtoken.decoder.shape_aug import ShapeAug
from svgtoken.draft import blank, text_of

ITEM_TIMEOUT = 120  # s; a few SVGs make the renderer hang


def _alarm(*_):
    raise TimeoutError(f"item took > {ITEM_TIMEOUT} s")


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 127.5 - 1


class PairDataset(Dataset):
    """index: parquet with id, w, h, caption, split. Files: <photos>/<pp>/<id>.jpg, <svgs>/<pp>/<id>.svg and
    <id>.L1.svg .. .L3.svg, <drafts>/<pp>/<id>.svg (pp: svgtoken.config.shard). Only ids that have a draft are used.
    extra_index: parquet that also has the columns photo and draft (paths)."""

    def __init__(self, index, photos, svgs, drafts, extra_index=None, regions: str | None = None, gbuf: bool = True,
                 p_draft: float = 0.8, p_caption: float = 0.7, p_empty: float = 0.1, limit: int = 0):
        if regions not in (None, "coarse", "plain", "blank"):
            raise ValueError(regions)
        df = pd.read_parquet(index)
        df = df[df.split == "train"].reset_index(drop=True)
        df = df[df.id.isin({p.stem for p in Path(drafts).glob("*/*.svg")})].reset_index(drop=True)
        if extra_index:
            df = pd.concat([df, pd.read_parquet(extra_index)], ignore_index=True)
        self.df = df.iloc[:limit] if limit else df
        self.photos, self.svgs, self.drafts = Path(photos), Path(svgs), Path(drafts)
        self.regions, self.gbuf = regions, gbuf
        self.aug = ShapeAug() if regions else None
        self.p_draft, self.p_caption, self.p_empty = p_draft, p_caption, p_empty

    def __len__(self):
        return len(self.df)

    def __getitem__(self, key):
        i, bw, bh, crop_seed = key
        r = self.df.iloc[i]
        rng = np.random.default_rng(crop_seed)
        level = int(rng.integers(0, 4))
        # A slow item is skipped by SIGALRM; if it is stuck in native code, where the alarm cannot fire, the worker
        # dumps its stack and exits after 3x the timeout.
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(ITEM_TIMEOUT)
        faulthandler.dump_traceback_later(3 * ITEM_TIMEOUT, exit=True, file=sys.stderr)
        try:
            extra = isinstance(r.get("draft"), str)
            ph = Image.open(r.photo if extra else shard(self.photos, r.id) / f"{r.id}.jpg").convert("RGB")
            c = plan_crop(ph.width, ph.height, bw, bh, rng)
            ph = apply_crop(np.array(ph.resize((c.cw, c.ch), Image.Resampling.LANCZOS)), c)
            draft = None
            own = shard(self.drafts, r.id) / f"{r.id}.svg"
            if extra or rng.random() < self.p_draft:
                draft, level = Path(r.draft if extra else own).read_text(), 3
                if self.aug is not None:
                    coarse = self.aug(draft, rng)
                    if self.regions == "coarse":
                        draft = coarse
            if draft is not None:
                svg = draft
            elif self.regions == "blank":
                svg = own.read_text()
            else:
                svg = (shard(self.svgs, r.id) / f"{r.id}{'' if level == 0 else '.' + LEVELS[level]}.svg").read_text()
            cond, gb = render_condition(blank(svg) if self.regions == "blank" else svg, c, self.gbuf)
        except Exception as e:  # noqa: BLE001  (broken file or timeout): dropped by collate
            print(f"skip {r.id} {LEVELS[level]} {bw}x{bh}: {type(e).__name__}: {e}", flush=True)
            return None
        finally:
            signal.alarm(0)
            faulthandler.cancel_dump_traceback_later()
        u = rng.random()
        if u < self.p_empty:
            prompt = ""
        elif draft is not None:
            prompt = f"{INSTRUCTION} {text_of(draft)}".strip()
        elif u < self.p_empty + (1 - self.p_empty) * self.p_caption and r.caption:
            prompt = f"{INSTRUCTION} {r.caption}"
        else:
            prompt = INSTRUCTION
        item = dict(id=r.id, photo=to_tensor(ph), cond=to_tensor(cond), level=level, prompt=prompt)
        if gb is not None:
            item["gbuf"] = {k: torch.from_numpy(v) for k, v in gb.items()}
        return item


def collate(items):
    items = [x for x in items if x is not None]
    if not items:
        return None
    out = dict(id=[x["id"] for x in items], prompt=[x["prompt"] for x in items],
               photo=torch.stack([x["photo"] for x in items]), cond=torch.stack([x["cond"] for x in items]),
               level=torch.tensor([x["level"] for x in items]))
    if "gbuf" in items[0]:
        out["gbuf"] = {k: torch.stack([x["gbuf"][k] for x in items]) for k in items[0]["gbuf"]}
    return out


class BucketBatchSampler(Sampler):
    """Infinite, per-rank batches of (index, bucket_w, bucket_h, crop_seed) sharing one bucket."""

    def __init__(self, df: pd.DataFrame, res: int, batch: int, rank: int = 0, world: int = 1, seed: int = 0,
                 p_crop: float = 0.2, start_epoch: int = 0):
        self.wh = list(zip(df.w.astype(int), df.h.astype(int)))
        self.res, self.batch, self.rank, self.world = res, batch, rank, world
        self.seed, self.p_crop, self.epoch = seed, p_crop, start_epoch
        self.extra = [b for b in buckets(res) if 0.7 <= b[0] / b[1] <= 1.4]  # 1:1, 3:4, 4:3

    def batches_per_epoch(self):
        return len(self.wh) // (self.batch * self.world)

    def __iter__(self):
        while True:
            rng = random.Random(self.seed * 100003 + self.epoch)
            groups: dict = {}
            for i, (w, h) in enumerate(self.wh):
                b = rng.choice(self.extra) if rng.random() < self.p_crop else nearest_bucket(w, h, self.res)
                groups.setdefault(b, []).append(i)
            batches = []
            for b, idx in groups.items():
                rng.shuffle(idx)
                for k in range(0, len(idx) - self.batch + 1, self.batch):
                    batches.append([(i, b[0], b[1], rng.getrandbits(32)) for i in idx[k:k + self.batch]])
            rng.shuffle(batches)
            n = len(batches) // self.world * self.world
            yield from batches[self.rank:n:self.world]
            self.epoch += 1

    def __len__(self):
        return math.inf  # pragma: no cover
