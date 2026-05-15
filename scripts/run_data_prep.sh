#!/usr/bin/env bash
# Tokenize a slice of FineWeb-Edu sample-10BT into train.bin / val.bin.
# Pre-existing TinyShakespeare prep also available via --source tinyshakespeare.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Auto-load HF_TOKEN from project .env if present (avoids touching ~/.bashrc)
if [ -f .env ]; then
  set -a; source .env; set +a
fi

source .venv/bin/activate

# size of the slice in documents (~85M tokens for 80k docs)
N_DOCS="${N_DOCS:-80000}"
DATA_DIR="${DATA_DIR:-data/fineweb_slice}"

python -m src.data --prepare --source fineweb_slice --n_docs "$N_DOCS" --data_dir "$DATA_DIR"
