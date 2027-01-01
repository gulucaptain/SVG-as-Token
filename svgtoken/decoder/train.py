"""Train the decoder on semantic drafts. Single GPU or torchrun; scripts/train_decoder.sh has the settings used.

LR: linear warmup, then constant. Checkpoints hold the LoRA, the G-buffer encoder, the level embedding and the optimizer:
last.pt every --save-every steps (resume point, --resume), ckpt_<step>.pt every --keep-every steps.
A micro-batch of --batch images can be cut into --split parts to save memory; the optimiser step sees the same images.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import faulthandler
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from svgtoken.config import weight
from svgtoken.decoder.checkpoint import read
from svgtoken.decoder.dataset import BucketBatchSampler, PairDataset, collate
from svgtoken.decoder.model import SVG2Real


def _worker_init(_):
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid> prints the stack


def to_dev(batch, dev):
    out = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items() if k != "gbuf"}
    if "gbuf" in batch:
        out["gbuf"] = {k: v.to(dev, non_blocking=True) for k, v in batch["gbuf"].items()}
    return out


def parts(batch, n: int):
    """The batch cut into n parts of (nearly) equal size, in order."""
    for ix in np.array_split(np.arange(len(batch["id"])), n):
        s = slice(int(ix[0]), int(ix[-1]) + 1)
        yield {k: ({q: t[s] for q, t in v.items()} if isinstance(v, dict) else v[s]) for k, v in batch.items()}


def init_weights(net: SVG2Real, path: str):
    """Weights only, from a released file or a training checkpoint; the optimizer starts afresh."""
    st = read(weight(path))
    for k in ("variant", "lora_rank"):
        if st["config"].get(k) != net.cfg.get(k):
            raise SystemExit(f"--init {path}: {k} {st['config'].get(k)} != {net.cfg.get(k)}")
    net.load(st)


def main():
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", required=True, help="parquet: id, w, h, caption, split")
    ap.add_argument("--photos", required=True)
    ap.add_argument("--svgs", required=True, help="full SVGs and their L1-L3 versions")
    ap.add_argument("--drafts", required=True)
    ap.add_argument("--extra-index", default=None, help="COCO / ADE20K rows with ground-truth drafts")
    ap.add_argument("--regions", choices=["coarse", "plain", "blank"], default=None,
                    help="second-stage variant (svgtoken.decoder.dataset); left out in the first stage")
    ap.add_argument("--p-draft", type=float, default=0.8)
    ap.add_argument("--init", default=None, help="start from these weights: a file, or a path in the weight repo")
    ap.add_argument("--base", default="black-forest-labs/FLUX.2-klein-4B", help="VAE, text encoder and scheduler")
    ap.add_argument("--transformer", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--batch", type=int, default=20, help="images per GPU and micro-batch")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step")
    ap.add_argument("--split", type=int, default=1, help="parts a micro-batch is cut into")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=2.5e-4, help="G-buffer encoder and level embedding")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--p-crop", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--keep-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--stall-timeout", type=int, default=1800, help="s; a longer step dumps all stacks and exits")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N rows")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(a.seed * 1000 + rank)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    net = SVG2Real(base=a.base, transformer=a.transformer, variant="B", lora_rank=a.lora_rank, device=dev)
    lora = [p for n, p in net.named_parameters() if p.requires_grad and "lora" in n]
    new = [p for n, p in net.named_parameters() if p.requires_grad and "lora" not in n]
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}, {"params": new, "lr": a.lr_new}], weight_decay=0.0)
    step, epoch = 0, 0
    if a.resume and (out / "last.pt").exists():
        st = read(out / "last.pt")
        net.load(st)
        opt.load_state_dict(st["opt"])
        step, epoch = st["step"], st["epoch"] + 1
        if rank == 0:
            print(f"resumed at step {step}", flush=True)
    elif a.init:
        init_weights(net, a.init)
        if rank == 0:
            print(f"initialised from {a.init}, fresh optimizer", flush=True)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if ddp else net

    ds = PairDataset(a.index, a.photos, a.svgs, a.drafts, a.extra_index, a.regions, p_draft=a.p_draft, limit=a.limit)
    sampler = BucketBatchSampler(ds.df, a.res, a.batch, rank, world, a.seed, a.p_crop, start_epoch=epoch)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, collate_fn=collate, pin_memory=True,
                    persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None,
                    worker_init_fn=_worker_init)
    if rank == 0:
        print(f"LoRA {sum(p.numel() for p in lora) / 1e6:.1f} M, new modules {sum(p.numel() for p in new) / 1e6:.2f} M; "
              f"{len(ds)} pairs, {sampler.batches_per_epoch()} batches/epoch/GPU, world {world}", flush=True)

    def save(tag):
        st = net.state()
        st.update(opt=opt.state_dict(), step=step, epoch=sampler.epoch, args=vars(a))
        torch.save(st, out / f"{tag}.tmp")
        os.replace(out / f"{tag}.tmp", out / f"{tag}.pt")

    log = None
    if rank == 0:
        new_log = not (out / "train_log.csv").exists()
        log = open(out / "train_log.csv", "a", newline="")
        if new_log:
            log.write("step,loss,grad_norm,img_per_s,max_mem_gib\n")
    t0, losses, nimg = time.time(), [], 0
    it = iter(dl)  # the workers start here, before the watchdog below is armed
    model.train()
    while step < a.steps:
        faulthandler.dump_traceback_later(a.stall_timeout, exit=True, file=sys.stderr)  # re-armed every step
        for g, lr in zip(opt.param_groups, (a.lr, a.lr_new)):
            g["lr"] = lr * min(1.0, (step + 1) / a.warmup)
        for micro in range(a.accum):
            batch = next(it)
            while batch is None or len(batch["id"]) < a.split:
                batch = next(it)
            for k, part in enumerate(parts(batch, a.split)):
                b = to_dev(part, dev)
                last = micro == a.accum - 1 and k == a.split - 1
                with contextlib.nullcontext() if last or not ddp else model.no_sync():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(b["photo"], b["cond"], b["level"], b["prompt"], b.get("gbuf"))
                    (loss / (a.accum * a.split)).backward()
                losses.append(loss.item())
                nimg += len(b["id"])
        gn = torch.nn.utils.clip_grad_norm_(net.trainable_parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if rank == 0 and step % a.log_every == 0:
            el, mem = time.time() - t0, torch.cuda.max_memory_allocated(dev) / 2 ** 30
            print(f"[{time.strftime('%m-%d %H:%M:%S')}] step {step} loss {np.mean(losses):.4f} gn {gn:.3f} "
                  f"{nimg * world / el:.1f} img/s mem {mem:.1f} GiB", flush=True)
            log.write(f"{step},{np.mean(losses):.5f},{float(gn):.4f},{nimg * world / el:.2f},{mem:.1f}\n")
            log.flush()
            t0, losses, nimg = time.time(), [], 0
        if rank == 0:
            if step % a.save_every == 0 or step == a.steps:
                save("last")
            if step % a.keep_every == 0:
                save(f"ckpt_{step:06d}")
    faulthandler.cancel_dump_traceback_later()
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
