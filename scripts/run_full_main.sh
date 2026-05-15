#!/usr/bin/env bash
# Main experiment: 28-layer / 1024-dim / 16-head / d_ff=4096 decoder-only
# transformer (~510M params), baseline (PreNorm) vs Block AttnRes, on
# FineWeb-Edu sample-10BT. BF16 throughout.
#
# Args / env vars:
#   DATA_DIR  = path to prepared train.bin / val.bin (default data/fineweb_10bt)
#   N_GPUS    = number of GPUs (default 8)
#   MAX_STEPS = total optimization steps (default 10000)
#   CKPT_ROOT = checkpoint root (default ckpt)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
source .venv/bin/activate

DATA_DIR="${DATA_DIR:-data/fineweb_10bt}"
N_GPUS="${N_GPUS:-8}"
MAX_STEPS="${MAX_STEPS:-10000}"
CKPT_ROOT="${CKPT_ROOT:-ckpt}"

# 1B config: 36L × 1536d × 24h × 6144 d_ff @ ctx=1024
# Non-embedding params ≈ 1.02B; total with embedding ≈ 1.10B
# 36 transformer blocks = 72 sublayers; AttnRes block_size 8 -> 9 AttnRes blocks
# micro_batch 12 × ctx 1024 × 8 GPUs = 98K tokens/step
# 15000 steps × 98K = 1.47B training tokens (good ratio for 1B params)
COMMON_ARGS=(
  --n_layer 36
  --n_head 24
  --n_embd 1536
  --d_ff 6144
  --block_size 1024
  --micro_batch 12
  --max_steps "$MAX_STEPS"
  --eval_every 500
  --eval_steps 30
  --log_every 100
  --warmup 1000
  --lr 2.5e-4
  --ckpt_every 500
  --dtype bf16
  --data_dir "$DATA_DIR"
)

run_variant() {
  local residual=$1
  local outdir="$CKPT_ROOT/full_${residual}"
  echo "===== $residual ($MAX_STEPS steps, ckpt: $outdir) ====="
  torchrun --standalone --nproc_per_node="$N_GPUS" src/train.py \
    --residual "$residual" --attnres_block_size 8 \
    --ckpt_dir "$outdir" \
    "${COMMON_ARGS[@]}"
}

run_variant prenorm
run_variant block_attnres
