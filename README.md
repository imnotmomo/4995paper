# Block Attention Residuals — 1B replication

PyTorch reproduction of **Block Attention Residuals** (Kimi Team, [arXiv:2603.15031](https://arxiv.org/abs/2603.15031)) at 1B parameter scale on FineWeb-Edu, plus a per-block magnitude/gradient probe, long-context passkey eval, and block-size ablation.

Final trained 1B checkpoints (PreNorm baseline and Block AttnRes) are on the Hugging Face Hub: [aquaqua/4995](https://huggingface.co/aquaqua/4995).

## Layout

```
src/
  model.py          GPT with two residual modes: prenorm / block_attnres
  data.py           streamer + multiprocess tokenizer; writes train.bin / val.bin
  train.py          DDP trainer; SIGTERM-safe checkpoints + --compile flag
  probes.py         per-block output magnitude + gradient norm probes
  eval_longtext.py  passkey / needle-in-haystack eval (with optional position interpolation)
  analyze.py        aggregate runs into plots and printed tables

scripts/
  run_data_prep.sh    tokenize a FineWeb-Edu slice
  run_full_main.sh    main 1B experiment (baseline + Block AttnRes)
  run_block_sweep.sh  block-size ablation (S = 2, 4, 8, 16 vs baseline)
  run_eval_all.sh     passkey eval + analyze on existing checkpoints
```

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r requirements.txt
```

## Quick start

```bash
# 1. Tokenize a slice of FineWeb-Edu (set HF_TOKEN for higher throughput)
export HF_TOKEN=hf_...
N_DOCS=80000 DATA_DIR=data/fineweb_slice bash scripts/run_data_prep.sh

# 2. Train both 1B variants (~2h on 8x B200 BF16)
DATA_DIR=data/fineweb_slice MAX_STEPS=15000 bash scripts/run_full_main.sh

# 3. Long-context eval + plots
DATA_DIR=data/fineweb_slice bash scripts/run_eval_all.sh
```

For a quicker smoke test, drop the model to 8L/256d and run for 3000 steps with `N_DOCS=80000`. Block AttnRes vs PreNorm loss gap is visible from step ~1000.

## Block AttnRes mechanism

Each transformer block is two sublayers (attention + MLP), so a 36-block model has L=72 sublayers. With `--attnres_block_size 8` they group into N=9 AttnRes blocks. Inside each sublayer:

```python
sources = [b_0, b_1, ..., b_{n-1}, partial_block]    # blocks + intra-block running sum
V = torch.stack(sources, dim=0)                       # [S+, B, T, D]
K = rms_norm(V)
logits = einsum("d, s b t d -> s b t", w_l, K)        # learned per-sublayer pseudo-query
attn = logits.softmax(dim=0)                          # softmax over depth
h = einsum("s b t, s b t d -> b t d", attn, V)
```

`w_l` is initialized to **zero** so initial attention weights are uniform — this is required for stable training (see paper §5).

## Resume after preemption

The trainer auto-saves on SIGTERM (60s preemption window) and every `--ckpt_every` steps. Re-launching the same command with the same `--ckpt_dir` picks up at the saved step:

```
[main] resumed from step 2499
step  2500  train 3.8102  ...
```

Tested end-to-end through actual preemption events: persistent boot disks preserve checkpoints across stop/restart.

## Compile speedup

The naive Block AttnRes implementation has many small unfused ops and is ~5× slower than the baseline per step. Passing `--compile` to `train.py` wraps the model in `torch.compile(model, mode="default", fullgraph=False)` before the DDP wrap and gets ~3.5× of that back (final overhead vs compiled baseline: ~1.7×). The remaining gap is real extra computation and needs the paper's two-phase kernel to close.

## Results from this replication

| Metric | PreNorm baseline | Block AttnRes |
|---|---|---|
| Final val loss (1B, 1.47B tokens) | 3.0818 | **3.0309** |
| Final perplexity | 21.80 | **20.72** |
| Per-block magnitude max/min | 4.72× monotonic | bounded sawtooth |
| Per-block grad max/min | 5.08× | **2.44×** |
| Passkey log-prob gap @ ctx=1024 | 5.15 nats | **6.43 nats** |

Block-size ablation (50M models, 3000 steps):

| S | val loss | Δ vs baseline |
|---|---|---|
| baseline | 4.0279 | 0 |
| 16 | 3.9717 | −0.056 |
| 8 | 3.9578 | −0.070 |
| 4 | 3.9410 | −0.087 |
| **2** | **3.9247** | **−0.103** |