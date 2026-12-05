"""PatchNet: one compact architecture scaled to three size tiers (phone / 8 GB / 16 GB).

ModernTCN-flavoured: per-window instance normalisation, a strided patch embedding, then blocks of
large-kernel depthwise convolution + pointwise MLP. Convolutions only, so it exports cleanly to ONNX
and runs on a phone CPU. The output is deliberately tiny: H horizons x 2 targets x Q quantiles.
No symbol embeddings: the model is scale-free and works on tickers it never saw.

Variant (2026-12-01, backlog 'Model variants'): ``heads=<n>`` swaps every block's depthwise convolution
for self-attention over the patch tokens (PatchTST-style: learned position per token, pre-norm,
``n`` heads), behind the same inputs, head, checkpoint and ONNX export. ``heads`` absent or 0 is the
convolution model, bit for bit as before: nothing is added to its weights, its ``cfg`` or its results.
``kernel`` means nothing to an attention model. Written out with matmul and softmax (no
``nn.MultiheadAttention``), so the ONNX graph is plain operators at opset 17.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, d: int, k: int, ffn: int, drop: float):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm = nn.GroupNorm(1, d)
        self.pw1 = nn.Conv1d(d, d * ffn, 1)
        self.pw2 = nn.Conv1d(d * ffn, d, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(self.dw(x))
        z = self.pw2(self.drop(F.gelu(self.pw1(z))))
        return x + self.drop(z)


class AttnBlock(nn.Module):
    """Pre-norm self-attention over the tokens, then the same pointwise MLP as ``Block``. Layout stays
    [B, d, tokens], and the norm is the one ``Block`` uses (one group over channels and tokens)."""

    def __init__(self, d: int, heads: int, ffn: int, drop: float):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.GroupNorm(1, d)
        self.qkv = nn.Conv1d(d, 3 * d, 1)
        self.proj = nn.Conv1d(d, d, 1)
        self.norm = nn.GroupNorm(1, d)
        self.pw1 = nn.Conv1d(d, d * ffn, 1)
        self.pw2 = nn.Conv1d(d * ffn, d, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, n = x.shape[1], x.shape[2]
        q, k, v = self.qkv(self.norm1(x)).view(-1, 3, self.heads, d // self.heads, n).unbind(1)
        att = torch.softmax(q.transpose(-1, -2) @ k / math.sqrt(d // self.heads), dim=-1)   # [B, h, n, n]
        x = x + self.drop(self.proj((v @ self.drop(att).transpose(-1, -2)).reshape(-1, d, n)))
        z = self.pw2(self.drop(F.gelu(self.pw1(self.norm(x)))))
        return x + self.drop(z)


def n_tokens(cfg: dict) -> int:
    return max((int(cfg["lookback"]) - int(cfg["patch"])) // int(cfg["stride"]) + 1, 1)


def n_heads(cfg: dict) -> int:
    """Attention heads of a model shape; 0 = the convolution model. Shapes come from job files and
    results, so anything that is not a whole number is refused here rather than deep inside a layer."""
    h = cfg.get("heads") or 0
    if isinstance(h, float) and h.is_integer():
        h = int(h)
    if isinstance(h, bool) or not isinstance(h, int) or h < 0:
        raise ValueError(f"heads must be a whole number (0 or absent = convolution blocks), not {cfg.get('heads')!r}")
    return h


class PatchNet(nn.Module):
    def __init__(self, n_channels: int, n_tab: int, n_horizons: int, n_quantiles: int, lookback: int = 64,
                 patch: int = 4, stride: int = 2, d_model: int = 32, n_blocks: int = 2, kernel: int = 9,
                 ffn: int = 2, dropout: float = 0.1, heads: int = 0):
        super().__init__()
        if n_quantiles % 2 == 0:
            raise ValueError("use an odd number of quantiles so the median anchors the head")
        self.cfg = dict(n_channels=n_channels, n_tab=n_tab, n_horizons=n_horizons, n_quantiles=n_quantiles,
                        lookback=lookback, patch=patch, stride=stride, d_model=d_model, n_blocks=n_blocks,
                        kernel=kernel, ffn=ffn, dropout=dropout)
        heads = n_heads({"heads": heads})
        self.lookback, self.H, self.Q = lookback, n_horizons, n_quantiles
        self.embed = nn.Conv1d(n_channels, d_model, patch, stride)
        if heads:
            if d_model % heads:
                raise ValueError(f"d_model {d_model} is not a multiple of heads {heads}")
            if lookback < patch:
                raise ValueError(f"lookback {lookback} is shorter than one patch ({patch})")
            self.cfg["heads"] = heads   # only an attention model carries the key: older checkpoints load as they are
            self.pos = nn.Parameter(torch.zeros(1, d_model, n_tokens(self.cfg)))
            nn.init.trunc_normal_(self.pos, std=0.02)
            self.blocks = nn.Sequential(*[AttnBlock(d_model, heads, ffn, dropout) for _ in range(n_blocks)])
        else:
            self.blocks = nn.Sequential(*[Block(d_model, kernel | 1, ffn, dropout) for _ in range(n_blocks)])
        self.side = nn.Linear(2 * n_channels + n_tab, d_model)
        self.head = nn.Linear(3 * d_model, n_horizons * 2 * n_quantiles)

    def forward(self, x: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        """x [B, C, L>=lookback] (most recent bar last), tab [B, T] -> [B, H, 2, Q] sorted along Q."""
        x = x[..., -self.lookback:]
        mu = x.mean(-1, keepdim=True)
        sd = ((x - mu) ** 2).mean(-1, keepdim=True).sqrt() + 1e-5
        z = self.embed((x - mu) / sd)
        if "heads" in self.cfg:
            z = z + self.pos
        z = self.blocks(z)
        side = self.side(torch.cat([mu.squeeze(-1) / sd.squeeze(-1), torch.log(sd.squeeze(-1)), tab], dim=1))
        feat = torch.cat([z.mean(-1), z[..., -1], F.gelu(side)], dim=1)
        raw = self.head(feat).view(-1, self.H, 2, self.Q)
        m = self.Q // 2
        mid = raw[..., m:m + 1]
        up = mid + torch.cumsum(F.softplus(raw[..., m + 1:]), dim=-1)
        lo = mid - torch.flip(torch.cumsum(F.softplus(torch.flip(raw[..., :m], dims=[-1])), dim=-1), dims=[-1])
        return torch.cat([lo, mid, up], dim=-1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_vram_gb(cfg: dict, batch_size: int) -> float:
    """Rough peak GPU memory of one training step under bf16 autocast, in GB: the larger of two fits to
    pc-5070ti's recorded peaks. Used only to avoid proposing shapes that cannot fit a tier; ``fits_tier``
    still uses the measured peak.

    ``deep`` (2026-11-26): each block keeps about 8 + 8 * ffn bytes per (row, token, channel) for the
    backward pass. Fitted to runs where training and not inference was the peak; within about 1 GB
    between 2 and 16 GB, e.g. batch 512, 255 tokens, d_model 384, 8 blocks, ffn 4: measured 16.6 (past
    the 16 GB card), estimate 15.7.

    ``wide`` (2026-12-05): ``deep`` is linear in d_model and was up to 5.5 GB too low for wide models of
    few blocks at batch 2048: d_model 512, 4 blocks, ffn 4, 63 tokens measured 16.14 GB (a worker's own
    mutation, past the card: 76 minutes on a 60-minute budget, ``fits_tier`` false) where ``deep`` said
    10.6. The 174 shapes recorded since 2026-11-27 show a part that does not depend on tokens or blocks:
    4 bytes per (row, channel, channel * ffn), i.e. batch * d_model^2 * ffn * 4 (1.0 GB at batch 2048,
    d_model 256, ffn 2; 8.0 GB for the run above), on top of 7 + n_blocks * (8 + 5.5 * ffn) bytes per
    (row, token, channel). Where the part shows, ``wide`` is within 0.1 GB (d_model 192 to 512 at batch
    512, 1024 and 2048). It did NOT show in the three d_model 768 runs (batch 512 and 1024) nor with 14
    tokens or fewer at ffn 4, and what makes it is not known (it is a fit, not an account of the
    allocator), so there ``wide`` errs high by up to 4.2 GB: a shape refused that might have fitted,
    never the reverse among the recorded runs.

    An attention model (``heads``) is counted the same way plus, per block, 3 more values per (row,
    token, channel) for q, k, v and 16 bytes per (row, head, token, token) for the attention matrix.
    That part is NOT fitted: no attention run had been measured on a GPU when it was written
    (2026-12-01). It is meant to err high; correct it from the first recorded peaks."""
    tokens = n_tokens(cfg)
    d, ffn, blocks = int(cfg["d_model"]), int(cfg["ffn"]), int(cfg["n_blocks"])
    per_block = int(batch_size) * tokens * d
    values = per_block * blocks
    deep = 0.8 + values * (8 + 8 * ffn) / 2**30
    wide = 0.25 + (int(batch_size) * d * d * ffn * 4 + per_block * (7 + blocks * (8 + 5.5 * ffn))) / 2**30
    gb = max(deep, wide)
    heads = n_heads(cfg)
    if heads:
        gb += (values * 3 * 8 + int(batch_size) * heads * tokens * tokens * int(cfg["n_blocks"]) * 16) / 2**30
    return gb
