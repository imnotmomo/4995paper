"""
Tiny GPT decoder-only transformer with two residual modes:
  - "prenorm": standard PreNorm + additive residual (baseline)
  - "block_attnres": Block Attention Residuals (Kimi Team, arXiv:2603.15031)

Block AttnRes notation matches the paper:
  - Each transformer "layer" is split into two sublayers (attention + MLP).
  - L sublayers are partitioned into N blocks of S = L/N each.
  - Per-sublayer learned pseudo-query w_l in R^d (init to zero -> uniform attn at start).
  - alpha_{i->l} = softmax_i [ w_l^T RMSNorm(k_i) ]
  - Sources for sublayer l in block n: completed blocks b_0..b_{n-1} (b_0 = embedding)
    plus current intra-block partial sum b_n^{i-1} for sublayers after the first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50304
    block_size: int = 1024
    n_layer: int = 12          # number of transformer blocks (each = attn + MLP)
    n_head: int = 12
    n_embd: int = 768
    d_ff: int = 3072
    dropout: float = 0.0
    bias: bool = False
    residual: str = "prenorm"  # "prenorm" or "block_attnres"
    attnres_block_size: int = 6  # S = sublayers per AttnRes block
    init_std: float = 0.02


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = x_f.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x_f * rms).to(x.dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, cfg.d_ff, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_ff, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x), approximate="tanh")))


class AttnResOp(nn.Module):
    """
    Per-sublayer Block AttnRes operator.
    Each sublayer has its own learned pseudo-query w_l (init to zero) plus a
    key-side RMSNorm. Computes softmax over [completed blocks, partial-block
    representation if present], producing a single d-vector input to f_l.
    """

    def __init__(self, d: int):
        super().__init__()
        # init w to zero so initial softmax weights are uniform across sources
        self.w = nn.Parameter(torch.zeros(d))
        self.k_norm = RMSNorm(d)

    def forward(
        self, blocks: list[torch.Tensor], partial_block: torch.Tensor | None
    ) -> torch.Tensor:
        # blocks: list of [B, T, D] tensors (completed block reps incl. b_0 = embedding)
        # partial_block: [B, T, D] or None (intra-block running sum)
        sources = list(blocks)
        if partial_block is not None:
            sources.append(partial_block)
        V = torch.stack(sources, dim=0)             # [S+, B, T, D]
        K = self.k_norm(V)                          # [S+, B, T, D]
        logits = torch.einsum("d,sbtd->sbt", self.w, K)  # [S+, B, T]
        attn = logits.softmax(dim=0)                # softmax over source axis
        h = torch.einsum("sbt,sbtd->btd", attn, V)  # [B, T, D]
        return h


class Block(nn.Module):
    """One transformer block = (attention sublayer) + (MLP sublayer)."""

    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)
        if cfg.residual == "block_attnres":
            self.attn_res = AttnResOp(cfg.n_embd)
            self.mlp_res = AttnResOp(cfg.n_embd)
        else:
            self.attn_res = None
            self.mlp_res = None

    # PreNorm baseline path
    def forward_prenorm(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x

    # Block AttnRes path: takes (blocks, partial_block) and returns updated state
    def forward_attnres(
        self,
        blocks: list[torch.Tensor],
        partial_block: torch.Tensor | None,
        sublayer_idx: int,         # index of the *attention* sublayer in the network (0..L-1, step=2)
        block_size_sublayers: int, # S sublayers per block (must be even, since block = attn+mlp)
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        # ----- attention sublayer -----
        # close out a block boundary if this sublayer starts a new block
        if sublayer_idx > 0 and sublayer_idx % block_size_sublayers == 0:
            assert partial_block is not None
            blocks.append(partial_block)
            partial_block = None

        h = self.attn_res(blocks, partial_block)
        attn_out = self.attn(self.attn_norm(h))
        partial_block = attn_out if partial_block is None else partial_block + attn_out

        # ----- MLP sublayer -----
        # (no block boundary inside a single Block since we always pair attn+mlp)
        h = self.mlp_res(blocks, partial_block)
        mlp_out = self.mlp(self.mlp_norm(h))
        partial_block = partial_block + mlp_out

        return blocks, partial_block


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.final_norm = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # tie weights
        self.head.weight = self.tok_emb.weight

        if cfg.residual == "block_attnres":
            assert cfg.attnres_block_size % 2 == 0, "block size must be even (attn+mlp pairs)"
            # final aggregator over all completed blocks
            self.final_attn_res = AttnResOp(cfg.n_embd)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=self.cfg.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=self.cfg.init_std)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_hidden: bool = False,
    ):
        """If return_hidden=True, also returns a list of per-transformer-block
        outputs (length == n_layer) for probing."""
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)

        block_outputs: list[torch.Tensor] = []

        if self.cfg.residual == "prenorm":
            for blk in self.blocks:
                x = blk.forward_prenorm(x)
                if return_hidden:
                    block_outputs.append(x)
            h = self.final_norm(x)
        else:
            # Block AttnRes
            S = self.cfg.attnres_block_size  # sublayers per block
            blocks: list[torch.Tensor] = [x]  # b_0 = embedding
            partial_block: torch.Tensor | None = None
            for i, blk in enumerate(self.blocks):
                attn_sublayer_idx = 2 * i  # attn comes first in block i
                blocks, partial_block = blk.forward_attnres(
                    blocks, partial_block, attn_sublayer_idx, S
                )
                if return_hidden:
                    # capture the post-MLP partial sum (mirrors prenorm's residual)
                    block_outputs.append(partial_block)
            if partial_block is not None:
                blocks.append(partial_block)
            x = self.final_attn_res(blocks, None)
            h = self.final_norm(x)

        logits = self.head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        if return_hidden:
            return logits, loss, block_outputs
        return logits, loss
