#!/usr/bin/env bash
# Block-size ablation for Block AttnRes (paper Fig. 6 style).
# Sweeps S in {2, 4, 8, 16} on a smaller model to keep total time short.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
source .venv/bin/activate

DATA_DIR="${DATA_DIR:-data/fineweb_slice}"
N_GPUS="${N_GPUS:-8}"
MAX_STEPS="${MAX_STEPS:-3000}"
CKPT_ROOT="${CKPT_ROOT:-ckpt}"

# 16 transformer blocks → 32 sublayers; S=2,4,8,16 sublayers per block
COMMON=(
  --n_layer 16
  --n_head 8
  --n_embd 512
  --d_ff 2048
  --block_size 512
  --micro_batch 16
  --max_steps "$MAX_STEPS"
  --eval_every 250
  --eval_steps 30
  --log_every 100
  --warmup 200
  --lr 6e-4
  --data_dir "$DATA_DIR"
)

# baseline
torchrun --standalone --nproc_per_node="$N_GPUS" src/train.py \
  --residual prenorm \
  --ckpt_dir "$CKPT_ROOT/sweep_baseline" "${COMMON[@]}"

# AttnRes at varying block sizes
for S in 2 4 8 16; do
  torchrun --standalone --nproc_per_node="$N_GPUS" src/train.py \
    --residual block_attnres --attnres_block_size "$S" \
    --ckpt_dir "$CKPT_ROOT/sweep_S${S}" "${COMMON[@]}"
done
