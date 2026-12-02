# 20261202-g5-minute3-nano-finetune-c02c-s14

PatchNet, tier nano (d_model 24, dropout 0.3, ffn 2, kernel 9, lookback 60, n_blocks 2, patch 16, stride 8); prune None of 20261129-235948-pc-5070ti-c02c. Targets: return and realized-volatility quantiles (ADR-0001) at horizons 5, 15, 30, 60 bars.

- Track / evaluation version: loop_minute / minute-3    Git: d1938d57    Data hash: b1f8ab268f40    Symbols: 10    Seed: 14
- GPU: NVIDIA GeForce RTX 5070 Ti    Wall time: 0.7 min    Max VRAM: 0.10 GB    Finished: 2026-12-02 17:16 UTC
- Folds: 3 purged walk-forward, embargo 211 bars, validation share 0.08 each; the final holdout (share 0.08) is not used
- Size: 10,984 parameters, ONNX 56 KB, 0.045 ms per forecast on one CPU thread of the training machine

| Metric | Model | Best baseline | Skill | DM p-value |
|---|---|---|---|---|
| Return quantiles, pinball loss | 0.29115 | 0.29158 (har_tod_scaled) | +0.0015 | 0.381 |
| Realized-volatility quantiles, pinball loss | 0.08389 | 0.08484 (gbdt) | +0.0111 | 0.097 |
| Score (mean of the two skills) | | | +0.0063 | 0.092 |
| Rank IC, first horizon | +0.0116 | | | |
| Coverage of the 80% interval, horizon 5 (return / volatility) | 0.797 / 0.806 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 15 (return / volatility) | 0.782 / 0.797 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 30 (return / volatility) | 0.789 / 0.786 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 60 (return / volatility) | 0.775 / 0.795 | 0.800 nominal | | |

Skill = 1 - model loss / best-baseline loss; the DM test is the model against that baseline.

Every baseline candidate's loss on the same rows (the lowest is the one scored against):

- Return quantiles: unconditional 0.29331, har_scaled 0.29174, har_tod_scaled 0.29158, gbdt 0.29196
- Realized-volatility quantiles: unconditional 0.10150, har 0.09189, har_tod 0.08988, gbdt 0.08484

Per fold (validation losses on that fold's own rows, against the baseline the run is scored against; the score above is over all rows together, not the mean of these):

| Fold | Training rows | Validation rows | Epochs | Best epoch | Return loss (model / baseline) | Return skill | Volatility loss (model / baseline) | Volatility skill | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 162,930 | 19,410 | 8 | 3 | 0.29648 / 0.29681 | +0.0011 | 0.08659 / 0.08682 | +0.0027 | 9 |
| 1 | 180,400 | 19,410 | 14 | 9 | 0.27467 / 0.27655 | +0.0068 | 0.08496 / 0.08596 | +0.0116 | 18 |
| 2 | 198,340 | 19,410 | 9 | 4 | 0.30230 / 0.30137 | -0.0031 | 0.08014 / 0.08173 | +0.0195 | 12 |

Folds in which the model's loss is below the baseline's: returns 2 of 3, volatility 3 of 3. Three folds are three periods, not a test: read it as where the edge sits, not as evidence for it.

Seeds of this configuration: 3, mean +0.0059, sd 0.0004, range +0.0056 to +0.0063.

Backtest: none. The loop builds no trading code; scores are forecast losses, not returns.

Reading: Ahead of the best baseline on both targets on the validation folds (neither difference has DM p < 0.05). Its configuration scores +0.0059 over 3 seeds (sd 0.0004); this run is one of them, and a champion is the luckiest seed tried. Those seeds share the parent run's weights, so they are one draw, not independent. Selected on these validation folds among every run of the version, so the score is biased upward; only the final holdout settles it. Research, not investment advice.
