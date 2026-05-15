#!/usr/bin/env bash
# Run long-context eval on every checkpoint under CKPT_ROOT, then print and
# plot the comparison.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
source .venv/bin/activate

DATA_DIR="${DATA_DIR:-data/fineweb_slice}"
CKPT_ROOT="${CKPT_ROOT:-ckpt}"
RUN_PRENORM="${RUN_PRENORM:-$CKPT_ROOT/full_prenorm}"
RUN_ATTNRES="${RUN_ATTNRES:-$CKPT_ROOT/full_block_attnres}"
N_CTX="${N_CTX:-256 512 1024}"
DEPTHS="${DEPTHS:-0.05 0.25 0.5 0.75 0.95}"
TRIALS="${TRIALS:-12}"

for run in "$RUN_PRENORM" "$RUN_ATTNRES"; do
  if [ ! -f "$run/last.pt" ]; then
    echo "skip $run (no last.pt)"; continue
  fi
  echo "===== eval longtext: $run ====="
  python src/eval_longtext.py \
    --ckpt "$run/last.pt" \
    --data_bin "$DATA_DIR/val.bin" \
    --n_ctx $N_CTX \
    --depths $DEPTHS \
    --trials "$TRIALS"
done

echo "===== aggregating ====="
python -m src.analyze \
  --runs "$RUN_PRENORM" "$RUN_ATTNRES" \
  --labels baseline block_attnres \
  --out_dir "reports/$(basename "$RUN_PRENORM" | sed 's/^full_//')_vs_$(basename "$RUN_ATTNRES" | sed 's/^full_//')"
