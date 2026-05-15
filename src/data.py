"""
Tiny-real-data loader: TinyShakespeare via curl, GPT-2 BPE, memmapped int16 shards.
Run once with python -m src.data --prepare; the train.py loader then reads
train.bin / val.bin via numpy memmap.
"""
from __future__ import annotations

import argparse
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import tiktoken


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)


def prepare_tiny_shakespeare(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "input.txt"
    if not raw_path.exists():
        print("[data] downloading TinyShakespeare...", flush=True)
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, raw_path)
    text = raw_path.read_text()
    n = len(text)
    print(f"[data] raw chars: {n:,}", flush=True)

    enc = tiktoken.get_encoding("gpt2")
    train_text = text[: int(0.95 * n)]
    val_text = text[int(0.95 * n):]
    train_ids = np.array(enc.encode_ordinary(train_text), dtype=np.uint16)
    val_ids = np.array(enc.encode_ordinary(val_text), dtype=np.uint16)

    print(f"[data] train tokens: {len(train_ids):,}", flush=True)
    print(f"[data] val tokens:   {len(val_ids):,}", flush=True)

    train_ids.tofile(data_dir / "train.bin")
    val_ids.tofile(data_dir / "val.bin")
    print("[data] wrote train.bin and val.bin", flush=True)


class BinaryDataset:
    """Reads a uint16 .bin file via memmap and serves random (x, y) windows."""

    def __init__(self, bin_path: str | Path, block_size: int):
        self.bin_path = str(bin_path)
        self.block_size = block_size
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")

    def get_batch(self, batch_size: int, device: torch.device, generator: torch.Generator):
        # uniformly sample windows
        n = len(self.data) - self.block_size - 1
        ix = torch.randint(0, n, (batch_size,), generator=generator)
        x = torch.stack(
            [torch.from_numpy(self.data[i : i + self.block_size].astype(np.int64)) for i in ix]
        )
        y = torch.stack(
            [torch.from_numpy(self.data[i + 1 : i + 1 + self.block_size].astype(np.int64)) for i in ix]
        )
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def make_step_keyed_batch(
    ds: BinaryDataset,
    step: int,
    rank: int,
    batch_size: int,
    seed: int,
    device: torch.device,
):
    """Deterministic batch keyed by (rank, step) so resume is exact."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed + step * 100003 + rank * 17)
    return ds.get_batch(batch_size, device, g)


def _tokenize_batch(texts: list[str], _enc=[None]) -> list[int]:
    """Worker fn: tokenize a batch of docs, append eot per doc, return a flat list."""
    if _enc[0] is None:
        _enc[0] = tiktoken.get_encoding("gpt2")
    enc = _enc[0]
    eot = enc.eot_token
    out: list[int] = []
    for text in texts:
        ids = enc.encode_ordinary(text)
        ids.append(eot)
        out.extend(ids)
    return out


def prepare_fineweb_slice(data_dir: Path, n_docs: int = 80000, n_workers: int | None = None,
                           batch_size: int = 200, val_frac: float = 0.005):
    """Download FineWeb-Edu sample-10BT, take ~n_docs documents, tokenize in
    parallel. Writes train.bin / val.bin (val_frac for validation)."""
    import multiprocessing as mp

    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("pip install datasets") from e

    data_dir.mkdir(parents=True, exist_ok=True)
    n_workers = n_workers or max(1, (os.cpu_count() or 4) - 2)

    # Use streaming so we don't have to fully download 30GB+ before starting.
    print(f"[data] streaming FineWeb-Edu sample-10BT, target {n_docs:,} docs, {n_workers} workers...", flush=True)
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    train_f = open(train_path, "wb")
    val_f = open(val_path, "wb")
    n_train_tokens = 0
    n_val_tokens = 0

    def batches():
        buf: list[str] = []
        seen = 0
        for ex in ds:
            buf.append(ex["text"])
            seen += 1
            if len(buf) >= batch_size:
                yield buf
                buf = []
            if seen >= n_docs:
                break
        if buf:
            yield buf

    docs_done = 0
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        for batch_idx, ids_list in enumerate(pool.imap(_tokenize_batch, batches(), chunksize=2)):
            arr = np.asarray(ids_list, dtype=np.uint16)
            # crude split: send first val_frac of each batch to val, rest to train
            n_val = max(1, int(len(arr) * val_frac))
            val_f.write(arr[:n_val].tobytes())
            train_f.write(arr[n_val:].tobytes())
            n_val_tokens += n_val
            n_train_tokens += len(arr) - n_val
            docs_done += batch_size
            if batch_idx % 10 == 0:
                rate = docs_done / max(time.time() - t0, 1e-3)
                print(f"  ... {docs_done:,} docs  ({n_train_tokens + n_val_tokens:,} tokens) "
                      f"@ {rate:.0f} docs/s", flush=True)
    train_f.close()
    val_f.close()
    elapsed = time.time() - t0
    print(f"[data] done in {elapsed/60:.1f} min", flush=True)
    print(f"[data] train.bin: {n_train_tokens:,} tokens", flush=True)
    print(f"[data] val.bin:   {n_val_tokens:,} tokens", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--data_dir", default="data/tinyshakespeare")
    p.add_argument("--source", choices=["tinyshakespeare", "fineweb_slice"], default="tinyshakespeare")
    p.add_argument("--n_docs", type=int, default=80000)
    args = p.parse_args()
    if args.prepare:
        if args.source == "tinyshakespeare":
            prepare_tiny_shakespeare(Path(args.data_dir))
        else:
            prepare_fineweb_slice(Path(args.data_dir), n_docs=args.n_docs)
