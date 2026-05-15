"""
Long-context retrieval eval: pass-key (a.k.a. needle-in-haystack) for base LMs.

We build prompts of the form:

   <noise tokens> ... <noise tokens>
   "\\nThe pass key is XXXXX. Remember it. XXXXX is the pass key.\\n"
   <noise tokens> ... <noise tokens>
   "\\nThe pass key is "

The model is asked to greedily generate ~8 tokens; if XXXXX appears in the
output, we count the trial as a success.

Sweeps over (context length, needle depth fraction) and reports an accuracy grid.
The same eval harness can be applied to any model checkpoint produced by
src/train.py (residual=prenorm or block_attnres).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, GPTConfig  # noqa: E402


def load_model(ckpt_path: Path, device: torch.device) -> tuple[GPT, dict]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = state["cfg"]
    cfg = GPTConfig(**cfg_dict)
    model = GPT(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def build_prompt(
    haystack_ids: np.ndarray,
    enc: tiktoken.Encoding,
    n_ctx: int,
    depth_frac: float,
    passkey: str,
) -> tuple[list[int], int]:
    needle_text = (
        f"\nThe pass key is {passkey}. Remember it. {passkey} is the pass key.\n"
    )
    query_text = "\nThe pass key is "
    needle_ids = enc.encode_ordinary(needle_text)
    query_ids = enc.encode_ordinary(query_text)

    # n_ctx is the *target* prompt length; we leave a small safety margin so
    # subsequent generation/scoring (≤8 continuation tokens) doesn't push us
    # past the model's positional capacity.
    n_avail = n_ctx - len(needle_ids) - len(query_ids)
    if n_avail < 0:
        raise ValueError(f"n_ctx={n_ctx} too small for needle+query")
    pre_n = int(depth_frac * n_avail)
    post_n = n_avail - pre_n

    if len(haystack_ids) < pre_n + post_n + 2:
        raise ValueError("haystack too small")
    start = random.randint(0, len(haystack_ids) - pre_n - post_n - 1)
    pre = list(haystack_ids[start : start + pre_n])
    post = list(haystack_ids[start + pre_n : start + pre_n + post_n])

    full = pre + needle_ids + post + query_ids
    return full, len(query_ids)


def _truncate_for_model(seq: list[int], model_block_size: int) -> list[int]:
    """Right-side truncation: keep the most recent model_block_size tokens.
    Preserves the query/continuation that needs to be predicted."""
    if len(seq) > model_block_size:
        return seq[-model_block_size:]
    return seq


@torch.no_grad()
def greedy_generate(model: GPT, prompt_ids: list[int], n_tokens: int, device: torch.device) -> list[int]:
    # Pre-truncate so the prompt itself fits inside model context with room for n_tokens
    bs = model.cfg.block_size
    prompt_ids = prompt_ids[-(bs - n_tokens) :] if len(prompt_ids) > bs - n_tokens else list(prompt_ids)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out_ids: list[int] = []
    for _ in range(n_tokens):
        ctx = x[:, -bs:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(ctx)
        next_id = int(logits[0, -1].argmax().item())
        out_ids.append(next_id)
        x = torch.cat([x, torch.tensor([[next_id]], device=device)], dim=-1)
    return out_ids


@torch.no_grad()
def passkey_logprob(
    model: GPT,
    enc: tiktoken.Encoding,
    haystack_ids: np.ndarray,
    n_ctx: int,
    depth_frac: float,
    passkey: str,
    rng: random.Random,
    device: torch.device,
) -> tuple[float, float]:
    """Returns (logprob_correct_passkey, mean_logprob_random_distractors).

    Both are sums of token logprobs for the 5-digit answer following
    "The pass key is ". A larger gap (correct - distractor) means the model is
    using the in-context needle.
    """
    needle_text = (
        f"\nThe pass key is {passkey}. Remember it. {passkey} is the pass key.\n"
    )
    query_text = "\nThe pass key is "
    needle_ids = enc.encode_ordinary(needle_text)
    query_ids = enc.encode_ordinary(query_text)

    n_avail = n_ctx - len(needle_ids) - len(query_ids)
    if n_avail < 0:
        return 0.0, 0.0
    pre_n = int(depth_frac * n_avail)
    post_n = n_avail - pre_n
    start = rng.randint(0, len(haystack_ids) - pre_n - post_n - 1)
    pre = list(haystack_ids[start : start + pre_n])
    post = list(haystack_ids[start + pre_n : start + pre_n + post_n])
    full_prompt = pre + needle_ids + post + query_ids

    # The continuation we score: " <passkey>"
    correct_ids = enc.encode_ordinary(passkey)
    # 4 random distractors of the same digit length
    distractors_ids = []
    for _ in range(4):
        d = f"{rng.randint(10000, 99999)}"
        while d == passkey:
            d = f"{rng.randint(10000, 99999)}"
        distractors_ids.append(enc.encode_ordinary(d))

    bs = model.cfg.block_size

    def logprob_of(continuation_ids: list[int]) -> float:
        # Truncate the prompt from the front so [prompt + continuation] fits
        # in the model's positional capacity.
        keep_prompt = bs - len(continuation_ids)
        prompt = full_prompt[-keep_prompt:] if len(full_prompt) > keep_prompt else list(full_prompt)
        seq = prompt + continuation_ids
        x = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        start_idx = len(prompt) - 1
        end_idx = len(seq) - 1
        log_probs = torch.log_softmax(logits[0, start_idx:end_idx].float(), dim=-1)
        targets = torch.tensor(continuation_ids, device=device)
        token_lp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        return token_lp.sum().item()

    correct_lp = logprob_of(correct_ids)
    distractor_lps = [logprob_of(d) for d in distractors_ids]
    mean_dist_lp = sum(distractor_lps) / len(distractor_lps)
    return correct_lp, mean_dist_lp


def evaluate_passkey(
    model: GPT,
    haystack_ids: np.ndarray,
    enc: tiktoken.Encoding,
    n_ctx_list: list[int],
    depth_fracs: list[float],
    n_trials_per_cell: int,
    device: torch.device,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    grid_acc: dict[str, dict[str, float]] = {}
    grid_gap: dict[str, dict[str, float]] = {}  # correct - distractor logprob, in nats
    detail: list[dict] = []
    for n_ctx in n_ctx_list:
        if n_ctx > model.cfg.block_size:
            print(f"  (skip n_ctx={n_ctx}: > model.block_size={model.cfg.block_size})", flush=True)
            continue
        grid_acc[str(n_ctx)] = {}
        grid_gap[str(n_ctx)] = {}
        for depth in depth_fracs:
            greedy_hits = 0
            gaps = []
            for t in range(n_trials_per_cell):
                passkey = f"{rng.randint(10000, 99999)}"

                # greedy generation
                prompt_ids, _ = build_prompt(haystack_ids, enc, n_ctx, depth, passkey)
                out_ids = greedy_generate(model, prompt_ids, n_tokens=10, device=device)
                out_text = enc.decode(out_ids)
                hit = passkey in out_text
                greedy_hits += int(hit)

                # logprob comparison
                lp_corr, lp_dist = passkey_logprob(
                    model, enc, haystack_ids, n_ctx, depth, passkey, rng, device
                )
                gap = lp_corr - lp_dist
                gaps.append(gap)

                detail.append({
                    "n_ctx": n_ctx, "depth": depth, "trial": t,
                    "passkey": passkey, "out": out_text[:60], "hit": hit,
                    "lp_correct": lp_corr, "lp_distractor": lp_dist, "gap_nats": gap,
                })
            acc = greedy_hits / n_trials_per_cell
            mean_gap = sum(gaps) / len(gaps)
            grid_acc[str(n_ctx)][f"{depth:.2f}"] = acc
            grid_gap[str(n_ctx)][f"{depth:.2f}"] = mean_gap
            print(
                f"  n_ctx={n_ctx:5d}  depth={depth:.2f}  greedy={acc:.2f}  gap={mean_gap:+.3f} nats",
                flush=True,
            )
    return {"grid_greedy_acc": grid_acc, "grid_logprob_gap_nats": grid_gap, "detail": detail}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="path to last.pt")
    p.add_argument("--data_bin", required=True, help="haystack source .bin (val.bin works)")
    p.add_argument("--n_ctx", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--depths", type=float, nargs="+", default=[0.05, 0.25, 0.5, 0.75, 0.95])
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = tiktoken.get_encoding("gpt2")

    haystack = np.memmap(args.data_bin, dtype=np.uint16, mode="r")
    print(f"[eval] loading {args.ckpt}", flush=True)
    model, state = load_model(Path(args.ckpt), device)
    print(f"[eval] residual={state['cfg']['residual']}  block_size={state['cfg']['block_size']}", flush=True)

    res = evaluate_passkey(
        model, haystack, enc, args.n_ctx, args.depths, args.trials, device
    )
    res["ckpt"] = str(args.ckpt)
    res["residual"] = state["cfg"]["residual"]
    res["model_block_size"] = state["cfg"]["block_size"]

    out_path = Path(args.out) if args.out else Path(args.ckpt).parent / "longtext.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[eval] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
