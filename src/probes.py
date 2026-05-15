"""
Per-block activation magnitude and gradient norm probes (Fig. 5b/c of paper).

We use the GPT.forward(return_hidden=True) path to get per-block outputs
directly (avoids forward-hook fragility around custom forward methods),
then run torch.autograd.grad to get d loss / d block_output_l for each l.
"""
from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def output_magnitudes(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """Mean per-token L2 norm of each transformer block's output."""
    model.eval()
    _, _, hids = model(x, y, return_hidden=True)
    out: list[float] = []
    for h in hids:
        out.append(h.float().pow(2).sum(-1).sqrt().mean().item())
    model.train()
    return out


def gradient_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """Mean per-token L2 norm of d loss / d block_output_l (across all layers)."""
    model.eval()  # disable dropout for clean signal
    model.zero_grad(set_to_none=True)

    _, loss, hids = model(x, y, return_hidden=True)

    # autograd.grad gives us a tuple of grads matching `inputs`
    grads = torch.autograd.grad(loss, hids, retain_graph=False, allow_unused=False)
    out: list[float] = []
    for g in grads:
        out.append(g.float().pow(2).sum(-1).sqrt().mean().item())
    model.zero_grad(set_to_none=True)
    model.train()
    return out
