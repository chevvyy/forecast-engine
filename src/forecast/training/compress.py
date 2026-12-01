"""Model compression: global magnitude pruning and structured (channel) pruning. Distillation lives in
trainer.fit(teacher_pred=...).

Unstructured pruning (``magnitude_masks``) does not make a dense ONNX file smaller by itself; here it
acts as a regulariser and as a signal for how much capacity a tier really needs. Structured pruning
(``narrow``) removes whole channels, so what is left is an ordinary, smaller PatchNet: the file and the
forecast time really shrink. Whether that beats distilling into the same narrow shape from scratch is a
question for the leaderboard, not something this module assumes.
"""
from __future__ import annotations

import torch

from forecast.models.patchnet import PatchNet


def magnitude_masks(model: torch.nn.Module, sparsity: float) -> dict[str, torch.Tensor]:
    """Zero the smallest ``sparsity`` share of all multi-dimensional weights (biases and norms kept)."""
    weights = {n: p for n, p in model.named_parameters() if p.dim() > 1}
    if not weights or sparsity <= 0:
        return {}
    allw = torch.cat([p.detach().abs().flatten() for p in weights.values()])
    k = int(sparsity * allw.numel())
    if k < 1:
        return {}
    thr = torch.kthvalue(allw.cpu(), k).values.to(allw.device)
    return {n: (p.detach().abs() > thr).to(p.dtype) for n, p in weights.items()}


def nonzero_params(model: torch.nn.Module) -> int:
    return int(sum((p != 0).sum().item() for p in model.parameters()))


def _share(v: torch.Tensor) -> torch.Tensor:
    """A layer's per-channel energy as a share of the layer's mean, so every layer has the same say."""
    return v / v.mean().clamp_min(1e-12)


def _top(score: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` largest scores, in their original order (ties: the lower index stays)."""
    order = sorted(range(len(score)), key=lambda i: (-float(score[i]), i))
    return torch.tensor(sorted(order[:k]), dtype=torch.long)


@torch.no_grad()
def narrow(model: PatchNet, width: int) -> PatchNet:
    """Structured pruning: the same network with ``d_model = width``, built from the parent's most
    important channels. The result is a plain dense PatchNet (same interface, checkpoint and ONNX export
    as one trained at that width), meant to be finetuned next.

    What is removed, by weight magnitude only (no data is looked at):
      * channels of the residual stream, ranked by the squared weights that write them (patch embedding,
        every block's second pointwise convolution) and read them (every block's first pointwise
        convolution times the norm's gain, and the head's two views of the stream), each layer scaled to
        its own mean so no layer outvotes the others;
      * in each block, hidden units of the pointwise MLP down to ``width * ffn``, ranked by
        |weights in from the kept channels| x |weights out to them|;
      * outputs of the side-input layer down to ``width``, ranked by |weights in| x |head weights out|.
    The forecast of the narrowed model is NOT the parent's: every block's GroupNorm now normalises over
    fewer channels, and removed channels carried signal. It is a starting point for a finetune."""
    c = model.cfg
    if c.get("heads"):
        raise ValueError("width (structured pruning) is written for convolution blocks only: the parent is an "
                         "attention model (heads); distil into the narrow shape instead")
    d, ffn = int(c["d_model"]), int(c["ffn"])
    if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width < d:
        raise ValueError(f"width must be a whole number from 1 to {d - 1} (the parent's d_model is {d}), not {width!r}")
    sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    head = sd["head.weight"]
    score = _share(sd["embed.weight"].pow(2).sum((1, 2)))
    score = score + _share(head[:, :d].pow(2).sum(0)) + _share(head[:, d:2 * d].pow(2).sum(0))
    n_blocks = len(model.blocks)
    for b in range(n_blocks):
        gain = sd[f"blocks.{b}.norm.weight"]
        score = score + _share((sd[f"blocks.{b}.pw1.weight"][:, :, 0] * gain).pow(2).sum(0))
        score = score + _share(sd[f"blocks.{b}.pw2.weight"][:, :, 0].pow(2).sum(1))
    keep = _top(score, width)
    side = _top(sd["side.weight"].norm(dim=1) * head[:, 2 * d:].norm(dim=0), width)
    out = PatchNet(**{**c, "d_model": width})
    new = {"embed.weight": sd["embed.weight"][keep], "embed.bias": sd["embed.bias"][keep],
           "side.weight": sd["side.weight"][side], "side.bias": sd["side.bias"][side],
           "head.weight": head[:, torch.cat([keep, d + keep, 2 * d + side])], "head.bias": sd["head.bias"]}
    for b in range(n_blocks):
        p = f"blocks.{b}."
        w1, w2 = sd[p + "pw1.weight"], sd[p + "pw2.weight"]
        gain = sd[p + "norm.weight"][keep]
        hid = _top((w1[:, keep, 0] * gain).norm(dim=1) * w2[keep, :, 0].norm(dim=0), width * ffn)
        new.update({p + "dw.weight": sd[p + "dw.weight"][keep], p + "dw.bias": sd[p + "dw.bias"][keep],
                    p + "norm.weight": gain, p + "norm.bias": sd[p + "norm.bias"][keep],
                    p + "pw1.weight": w1[hid][:, keep], p + "pw1.bias": sd[p + "pw1.bias"][hid],
                    p + "pw2.weight": w2[keep][:, hid], p + "pw2.bias": sd[p + "pw2.bias"][keep]})
    out.load_state_dict(new)   # strict: every tensor present and of the narrow model's shape
    return out
