"""
DDP trainer for the proposal experiments.
- Real data (TinyShakespeare for the validation experiment, FineWeb-Edu later)
- SIGTERM-safe atomic checkpoints + auto-resume
- Periodic val-loss logging
- End-of-training: per-block activation magnitude + gradient norm probes (Fig. 5)

Launch:
    torchrun --standalone --nproc_per_node=8 src/train.py \\
        --residual prenorm --max_steps 3000 --ckpt_dir ckpt/tiny_prenorm

Resume: just relaunch the same command; existing ckpt/<run>/last.pt is picked up.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, GPTConfig            # noqa: E402
from data import BinaryDataset, make_step_keyed_batch  # noqa: E402
import probes as probe_mod                   # noqa: E402
from compile_utils import maybe_compile      # noqa: E402


# -------------------------- ckpt utilities --------------------------

def atomic_save(state: dict, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_latest(ckpt_dir: Path) -> dict | None:
    last = ckpt_dir / "last.pt"
    if last.exists():
        return torch.load(last, map_location="cpu", weights_only=False)
    return None


# -------------------------- args ----------------------------------

def get_args():
    p = argparse.ArgumentParser()
    # model
    p.add_argument("--residual", choices=["prenorm", "block_attnres"], default="prenorm")
    p.add_argument("--n_layer", type=int, default=8)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=256)
    p.add_argument("--d_ff", type=int, default=1024)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--vocab_size", type=int, default=50304)
    p.add_argument("--attnres_block_size", type=int, default=4)
    # data
    p.add_argument("--data_dir", default="data/tinyshakespeare")
    # training
    p.add_argument("--micro_batch", type=int, default=32)
    p.add_argument("--max_steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--ckpt_every", type=int, default=500)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--eval_steps", type=int, default=20)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--ckpt_dir", type=str, default="ckpt/tiny_prenorm")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--compile", action="store_true", help="apply torch.compile to the model")
    return p.parse_args()


def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return rank, local_rank, world, device


def lr_at(step: int, base_lr: float, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return 0.1 * base_lr + 0.5 * (base_lr - 0.1 * base_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, val_ds: BinaryDataset, args, device, world: int):
    model.eval()
    losses = []
    g = torch.Generator(device="cpu")
    g.manual_seed(args.seed + 7919 + dist.get_rank())
    for _ in range(args.eval_steps):
        x, y = val_ds.get_batch(args.micro_batch, device, g)
        with torch.amp.autocast(
            device_type="cuda",
            dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype],
        ):
            _, loss = model(x, y)
        losses.append(loss.detach())
    val_loss = torch.stack(losses).mean()
    dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
    model.train()
    return val_loss.item()


def collect_probes(raw_model, val_ds, args, device):
    """Run output-magnitude and gradient-norm probes on a fixed val batch."""
    g = torch.Generator(device="cpu")
    g.manual_seed(args.seed + 1)
    x, y = val_ds.get_batch(args.micro_batch, device, g)
    out_norms = probe_mod.output_magnitudes(raw_model, x, y)
    grad_norms = probe_mod.gradient_norms(raw_model, x, y)
    return out_norms, grad_norms


def main():
    args = get_args()
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rank, local_rank, world, device = setup_ddp()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    cfg = GPTConfig(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        d_ff=args.d_ff,
        residual=args.residual,
        attnres_block_size=args.attnres_block_size,
    )
    model = GPT(cfg).to(device)
    if is_main:
        print(
            f"[main] residual={args.residual}  non-emb params: {model.num_params()/1e6:.2f}M  "
            f"n_layer={args.n_layer} d={args.n_embd} h={args.n_head} ctx={args.block_size}",
            flush=True,
        )

    raw_model = model
    # Compile (if --compile) before the DDP wrap, see src/compile_utils.py
    model = maybe_compile(model, enabled=args.compile, verbose=is_main)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True
    )

    train_ds = BinaryDataset(Path(args.data_dir) / "train.bin", args.block_size)
    val_ds = BinaryDataset(Path(args.data_dir) / "val.bin", args.block_size)

    # Resume
    start_step = 0
    state = load_latest(ckpt_dir) if is_main else None
    obj_list = [state]
    dist.broadcast_object_list(obj_list, src=0)
    state = obj_list[0]
    if state is not None:
        raw_model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_step = state["step"] + 1
        if is_main:
            print(f"[main] resumed from step {state['step']}", flush=True)

    # SIGTERM
    sigterm_received = {"flag": False}

    def _handler(signum, frame):
        sigterm_received["flag"] = True
        if is_main:
            print(f"[main] SIGTERM received, will checkpoint and exit", flush=True)

    signal.signal(signal.SIGTERM, _handler)

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=dtype) if dtype != torch.float32 else nullcontext()

    history: list[dict] = []
    if (ckpt_dir / "history.json").exists():
        history = json.loads((ckpt_dir / "history.json").read_text())

    model.train()
    t0 = time.time()
    last_log_t = t0
    tokens_per_step = args.micro_batch * args.block_size * world

    for step in range(start_step, args.max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.warmup, args.max_steps)

        x, y = make_step_keyed_batch(
            train_ds, step, rank, args.micro_batch, args.seed, device
        )
        with amp_ctx:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step % args.log_every == 0) or step == args.max_steps - 1:
            loss_t = loss.detach().clone()
            dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
            if is_main:
                now = time.time()
                dt = now - last_log_t
                last_log_t = now
                tps = (args.log_every * tokens_per_step) / max(dt, 1e-6) if step > start_step else float("nan")
                print(
                    f"step {step:5d}  train {loss_t.item():.4f}  "
                    f"lr {opt.param_groups[0]['lr']:.2e}  "
                    f"tok/s {tps/1e3:.1f}k  elapsed {now - t0:.1f}s",
                    flush=True,
                )

        # Periodic eval
        if (step % args.eval_every == 0) or step == args.max_steps - 1:
            val_loss = evaluate(model, val_ds, args, device, world)
            if is_main:
                print(f"          [eval] step {step}  val {val_loss:.4f}  ppl {math.exp(val_loss):.2f}", flush=True)
                history.append({"step": step, "val_loss": val_loss, "val_ppl": math.exp(val_loss)})
                (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))

        # Periodic checkpoint
        if is_main and ((step + 1) % args.ckpt_every == 0 or step == args.max_steps - 1):
            atomic_save(
                {"step": step, "model": raw_model.state_dict(), "opt": opt.state_dict(),
                 "args": vars(args), "cfg": cfg.__dict__},
                ckpt_dir / "last.pt",
            )

        if sigterm_received["flag"]:
            if is_main:
                atomic_save(
                    {"step": step, "model": raw_model.state_dict(), "opt": opt.state_dict(),
                     "args": vars(args), "cfg": cfg.__dict__},
                    ckpt_dir / "last.pt",
                )
                (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))
                print(f"[main] checkpoint saved at step {step}, exiting due to SIGTERM", flush=True)
            try:
                dist.destroy_process_group()
            except Exception:
                pass
            sys.exit(0)

    # End-of-training probes (rank 0 only, on validation batch)
    if is_main:
        print("[main] running end-of-training probes (output magnitudes + grad norms)...", flush=True)
        out_norms, grad_norms = collect_probes(raw_model, val_ds, args, device)
        probe_path = ckpt_dir / "probes.json"
        probe_path.write_text(json.dumps({
            "residual": args.residual,
            "n_layer": args.n_layer,
            "output_norms_per_block": out_norms,
            "grad_norms_per_block": grad_norms,
        }, indent=2))
        print(f"[main] saved probes to {probe_path}", flush=True)
        print("\n--- per-block summary ---")
        print(f"{'block':>6} {'||out||':>10} {'||grad||':>12}")
        for i, (o, g) in enumerate(zip(out_norms, grad_norms)):
            print(f"{i:6d} {o:10.3f} {g:12.4e}")
        print(f"\n[main] done. total {time.time() - t0:.1f}s", flush=True)

    try:
        dist.destroy_process_group()
    except Exception:
        pass


if __name__ == "__main__":
    main()
