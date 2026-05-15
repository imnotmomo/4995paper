"""
torch.compile wrapper, isolated from the main training loop.

Design choices baked in here:
  * mode="default" — not "reduce-overhead" (CUDA graphs can conflict with
    SIGTERM checkpoint flow) and not "max-autotune" (long warmup).
  * fullgraph=False — the Block AttnRes path has dynamic Python control flow
    (block-boundary checks, growing list of source tensors). fullgraph=True
    would error; fullgraph=False lets the compiler fall back to eager around
    those graph breaks and fuse the rest.
  * Compilation must run BEFORE the DDP wrap, so the compiled forward is what
    gets gradient-synced. Compiling after DDP causes hook-ordering issues.

On Block AttnRes this gives ~3.5x speedup; on the standard PreNorm baseline
it gives ~1.3x (less because the baseline is already mostly fused via
F.scaled_dot_product_attention + linear+GELU fused paths).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def maybe_compile(model: nn.Module, enabled: bool, verbose: bool = True) -> nn.Module:
    """Wrap `model` in torch.compile if `enabled`, else return as-is.

    Call this BEFORE wrapping the model in DDP.
    """
    if not enabled:
        return model
    if verbose:
        print("[compile] applying torch.compile (mode=default, fullgraph=False)...", flush=True)
    return torch.compile(model, mode="default", fullgraph=False)
