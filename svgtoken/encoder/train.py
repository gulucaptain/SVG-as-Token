"""Fine-tune Unlimited-SVG with LoRA to write semantic drafts (torchrun; scripts/train_encoder.sh has the stages).

Data: <data>/train.jsonl and val.jsonl from `svgtoken.prepare encoder`. Batches are bucketed by length. LR: linear warmup
over 5 % of the steps, then cosine to 10 %. A step whose gradient norm is not finite is skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from svgtoken.config import read_jsonl, weight
from svgtoken.encoder import lora
from svgtoken.encoder.model import EOS, TARGETS, VISION, collate, forward_loss, load_image, prefix, prepare


def log(*a):
    if int(os.environ.get("RANK", 0)) == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


class Pairs(Dataset):
    def __init__(self, path, tok, max_len: int):
        self.pre, self.items = prefix(tok), []
        rows = read_jsonl(path)
        for r in rows:
            ids = tok(r["target"], add_special_tokens=False)["input_ids"] + [EOS]
            if len(self.pre) + len(ids) <= max_len:
                self.items.append((r["image"], ids))
        self.n_long = len(rows) - len(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        path, ids = self.items[i]
        return load_image(path), ids


def epoch_batches(lengths, bs: int, seed: int):
    """Shuffle, sort by length within windows of 50 batches (dropping each window's ragged end), shuffle the batches."""
    rng = random.Random(seed)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    out = []
    for s in range(0, len(idx), bs * 50):
        w = sorted(idx[s:s + bs * 50], key=lambda i: lengths[i])
        out += [w[k:k + bs] for k in range(0, len(w) - bs + 1, bs)]
    rng.shuffle(out)
    return out


def schedule(lengths, bs: int, epochs: float, skip: int, world: int, rank: int, accum: int):
    """This rank's batches and the number of all micro-batches. The global order does not depend on the number of GPUs, so
    a run can continue on another number of them after `skip` micro-batches."""
    total = math.ceil(len(epoch_batches(lengths, bs, 1234)) * epochs)
    order, e = [], 0
    while len(order) < total:
        order += epoch_batches(lengths, bs, 1234 + e)
        e += 1
    rest = order[skip:total]
    return rest[: len(rest) // (world * accum) * (world * accum)][rank::world], total


def evaluate(model, loader, dev) -> float:
    model.eval()
    t = torch.zeros(2, device=dev, dtype=torch.float64)
    with torch.no_grad():
        for batch in loader:
            s, n = forward_loss(model, *(x.to(dev) for x in batch))
            t += torch.tensor([float(s), float(n)], device=dev, dtype=torch.float64)
    dist.all_reduce(t)
    model.train()
    return float(t[0] / t[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=128, help="images per GPU and micro-batch")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per GPU and step")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--vision-rank", type=int, default=0, help="> 0: LoRA on CLIP-L and the projector too")
    ap.add_argument("--vision-lr-mult", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--init", default=None, help="LoRA of the previous stage: a file, or a path in the weight repo")
    ap.add_argument("--skip-mb", type=int, default=0, help="continue the run that wrote --init after this many "
                    "micro-batches (field mb of history.json); optimizer moments start afresh")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = prepare(dev, a.rank, a.vision_rank)
    if a.init:
        meta = lora.load(model, weight(a.init), strict=not a.vision_rank)  # new vision layers start at zero
        log(f"start from {a.init} (step {meta.get('step')})")
    params = lora.lora_parameters(model)
    D, V = Pairs(Path(a.data) / "train.jsonl", tok, a.max_len), Pairs(Path(a.data) / "val.jsonl", tok, a.max_len)
    plan, total = schedule([len(ids) for _, ids in D.items], a.batch, a.epochs, a.skip_mb, world, rank, a.accum)
    steps, per_step = len(plan) // a.accum, world * a.accum
    log(f"{len(D)} pairs ({D.n_long} too long), {steps} steps of {a.batch} x {world} GPUs x {a.accum}, "
        f"{sum(p.numel() for p in params) / 1e6:.1f} M trainable")
    col = partial(collate, pre=D.pre)
    loader = iter(DataLoader(D, batch_sampler=plan, collate_fn=col, num_workers=a.workers, pin_memory=True))
    vb = [list(range(i, min(i + a.batch, len(V)))) for i in range(0, len(V), a.batch)][rank::world]
    vloader = DataLoader(V, batch_sampler=vb, collate_fn=col, num_workers=4)
    vision = {id(p) for n, m in lora.lora_modules(model).items() if ".vision_model." in n or ".projector." in n
              for p in (m.lora_A, m.lora_B)}
    groups = [dict(params=[p for p in params if id(p) not in vision], lr=a.lr)]
    if vision:
        groups.append(dict(params=[p for p in params if id(p) in vision], lr=a.lr * a.vision_lr_mult))
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    warm = 10 if a.skip_mb else max(1, int(0.05 * total / per_step))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (
        0.1 + 0.45 * (1 + math.cos(math.pi * min(1, (a.skip_mb + s * per_step) / total)))))
    hist = [dict(step=0, val_loss=evaluate(model, vloader, dev))]
    log(json.dumps(hist[0]))
    t0, n_bad = time.time(), 0
    for step in range(1, steps + 1):
        st = torch.zeros(2, device=dev, dtype=torch.float64)
        for _ in range(a.accum):
            s, n = forward_loss(model, *(x.to(dev, non_blocking=True) for x in next(loader)))
            nt = torch.tensor(float(n), device=dev)
            dist.all_reduce(nt)  # mean over the tokens of the global micro-batch
            (s * world / nt / a.accum).backward()
            st += torch.tensor([float(s), float(n)], device=dev, dtype=torch.float64)
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if math.isfinite(gn):  # the same on every rank
            opt.step()
            n_bad = 0
        else:
            n_bad += 1
            log(f"step {step}: gradient norm {gn}, update skipped")
            if n_bad >= 5:
                raise RuntimeError("5 non-finite steps in a row")
        sched.step()
        opt.zero_grad(set_to_none=True)
        dist.all_reduce(st)
        mb = a.skip_mb + step * per_step
        rec = dict(step=step, mb=mb, loss=float(st[0] / st[1]), grad_norm=gn, lr=sched.get_last_lr()[0],
                   sec=round(time.time() - t0))
        if step % a.eval_every == 0 or step == steps:
            rec["val_loss"] = evaluate(model, vloader, dev)
        hist.append(rec)
        if step % 5 == 0 or "val_loss" in rec:
            log(json.dumps(rec))
        if rank == 0:
            (out / "history.json").write_text(json.dumps(hist, indent=1))
            if step % a.save_every == 0 or step == steps:
                lora.save(model, str(out / f"lora_{step:05d}.safetensors"),
                          dict(rank=a.rank, alpha=a.rank, vision_rank=a.vision_rank, step=step, mb=mb,
                               targets=TARGETS + (VISION if a.vision_rank else ()), args=vars(a)))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
