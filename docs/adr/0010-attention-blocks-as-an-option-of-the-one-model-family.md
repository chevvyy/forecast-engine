# ADR-0010: Attention blocks are an option of the one model family, not a second model

**Status:** accepted (2026-12-01).

**Context.** The roadmap lists a PatchTST-style Transformer next to the convolutional model. Everything
after training (checkpoints, ONNX export, int8 measurements, serving, the worker's re-runs and mutations,
the board's configurations) reads one class, `PatchNet`, and one `model` dict per run. A second model
class would need a second copy of each of those paths, and its runs could not be compared like for like:
the input normalisation, the side inputs and the quantile head would differ along with the blocks.

**Decision.** `PatchNet(heads=n)` swaps every block's depthwise convolution for self-attention over the
patch tokens (learned position per token, pre-norm, `n` heads, the same pointwise MLP). Inputs, patch
embedding, side inputs, head, checkpoint format and ONNX export are shared. A job asks for it with
`model: {heads: n}`. `heads` is in no tier preset and no search grid:

- a model without it is the convolution model exactly as before (same weights drawn, same `cfg`, same
  recorded `model`, signature and configuration; a CPU dry run of train, distil, prune, narrow and int8
  jobs on both tracks gave identical numbers before and after);
- a run with it carries `heads` in its recorded shape, through a prune (the parent decides), the worker's
  seed re-runs and its mutations (which then leave `kernel` alone: an attention model has none);
- workers never switch it on by themselves. It enters the search only if such a run takes a tier by the
  board's margin rule (ADR-0007).

Same rows, folds, labels, inputs and baselines: no `eval.version` change.

**Consequences.**
- An attention run and a convolution run of the same recipe differ in the blocks only, which is the
  comparison wanted. They do not have the same number of parameters (attention adds q/k/v and output
  projections and the positions: 1.7x to 2x at the holders' shapes).
- The norm is the convolution block's (one group over channels and tokens), not PatchTST's per-token or
  batch norm, and there is no channel independence: all input channels are embedded together, as in the
  convolution model. "PatchTST-style" names the block, not a reproduction of the paper.
- Structured pruning (`width`) is written for convolution blocks and refuses an attention parent.
  Magnitude pruning, distillation and int8 measurement work unchanged.
- `train_vram_gb` for attention is an unfitted guess meant to err high until real peaks are recorded.
- Memory grows with tokens squared: 127 tokens (patch 4 / stride 2 at lookback 256) at batch 2048 is the
  practical limit of the mid tier; longer token sequences need a smaller batch.
