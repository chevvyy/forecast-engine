# 20261213-w3-minute3-nano-finetune-ed66-s12

PatchNet, tier nano (d_model 24, dropout 0.3, ffn 2, kernel 15, lookback 60, n_blocks 2, patch 16, stride 8); prune None of 20261213-103815-pc-5070ti-ed66. Targets: return and realized-volatility quantiles (ADR-0001) at horizons 5, 15, 30, 60 bars.

- Track / evaluation version: loop_minute / minute-3    Git: 8ed1914c    Data hash: b1f8ab268f40    Symbols: 10    Seed: 12
- GPU: NVIDIA GeForce RTX 5070 Ti    Wall time: 0.7 min    Max VRAM: 0.10 GB    Finished: 2026-12-13 16:32 UTC
- Folds: 3 purged walk-forward, embargo 211 bars, validation share 0.08 each; the final holdout (share 0.08) is not used
- Size: 11,272 parameters, ONNX 57 KB, 0.060 ms per forecast on one CPU thread of the training machine

| Metric | Model | Best baseline | Skill | DM p-value |
|---|---|---|---|---|
| Return quantiles, pinball loss | 0.29140 | 0.29158 (har_tod_scaled) | +0.0006 | 0.738 |
| Realized-volatility quantiles, pinball loss | 0.08336 | 0.08484 (gbdt) | +0.0174 | 0.005 |
| Score (mean of the two skills) | | | +0.0090 | 0.041 |
| Rank IC, first horizon | +0.0046 | | | |
| Coverage of the 80% interval, horizon 5 (return / volatility) | 0.797 / 0.803 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 15 (return / volatility) | 0.781 / 0.793 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 30 (return / volatility) | 0.788 / 0.784 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 60 (return / volatility) | 0.772 / 0.793 | 0.800 nominal | | |

Skill = 1 - model loss / best-baseline loss; the DM test is the model against that baseline.

Every baseline candidate's loss on the same rows (the lowest is the one scored against):

- Return quantiles: unconditional 0.29331, har_scaled 0.29174, har_tod_scaled 0.29158, gbdt 0.29196
- Realized-volatility quantiles: unconditional 0.10150, har 0.09189, har_tod 0.08988, gbdt 0.08484

Per fold (validation losses on that fold's own rows, against the baseline the run is scored against; the score above is over all rows together, not the mean of these):

| Fold | Training rows | Validation rows | Epochs | Best epoch | Return loss (model / baseline) | Return skill | Volatility loss (model / baseline) | Volatility skill | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 162,930 | 19,410 | 11 | 6 | 0.29632 / 0.29681 | +0.0016 | 0.08643 / 0.08682 | +0.0045 | 12 |
| 1 | 180,400 | 19,410 | 6 | 1 | 0.27504 / 0.27655 | +0.0055 | 0.08471 / 0.08596 | +0.0146 | 7 |
| 2 | 198,340 | 19,410 | 13 | 8 | 0.30284 / 0.30137 | -0.0049 | 0.07894 / 0.08173 | +0.0342 | 18 |

Folds in which the model's loss is below the baseline's: returns 2 of 3, volatility 3 of 3. Three folds are three periods, not a test: read it as where the edge sits, not as evidence for it.

Seeds of this configuration: 3, mean +0.0089, sd 0.0001, range +0.0088 to +0.0090.

Backtest: none. The loop builds no trading code; scores are forecast losses, not returns.

Reading: Ahead of the best baseline on both targets on the validation folds (volatility with DM p < 0.05). Its configuration scores +0.0089 over 3 seeds (sd 0.0001); this run is one of them, and a champion is the luckiest seed tried. Those seeds share the parent run's weights, so they are one draw, not independent. Selected on these validation folds among every run of the version, so the score is biased upward; only the final holdout settles it. Research, not investment advice.
