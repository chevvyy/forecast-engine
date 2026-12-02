# 20261202-e3-minute3-mid-prune30-n7-s12

PatchNet, tier mid (d_model 64, dropout 0.2, ffn 2, kernel 25, lookback 60, n_blocks 3, patch 16, stride 8); prune 0.3 of 20261129-n7-minute3-mid-patch16-k25-lb60-s12. Targets: return and realized-volatility quantiles (ADR-0001) at horizons 5, 15, 30, 60 bars.

- Track / evaluation version: loop_minute / minute-3    Git: 5a0e6748    Data hash: b1f8ab268f40    Symbols: 10    Seed: 12
- GPU: NVIDIA GeForce RTX 5070 Ti    Wall time: 0.8 min    Max VRAM: 0.12 GB    Finished: 2026-12-02 09:28 UTC
- Folds: 3 purged walk-forward, embargo 211 bars, validation share 0.08 each; the final holdout (share 0.08) is not used
- Size: 70,120 parameters, ONNX 290 KB, 0.088 ms per forecast on one CPU thread of the training machine

| Metric | Model | Best baseline | Skill | DM p-value |
|---|---|---|---|---|
| Return quantiles, pinball loss | 0.29160 | 0.29158 (har_tod_scaled) | -0.0001 | 0.968 |
| Realized-volatility quantiles, pinball loss | 0.08389 | 0.08484 (gbdt) | +0.0112 | 0.114 |
| Score (mean of the two skills) | | | +0.0056 | 0.274 |
| Rank IC, first horizon | +0.0118 | | | |
| Coverage of the 80% interval, horizon 5 (return / volatility) | 0.799 / 0.802 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 15 (return / volatility) | 0.782 / 0.789 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 30 (return / volatility) | 0.790 / 0.779 | 0.800 nominal | | |
| Coverage of the 80% interval, horizon 60 (return / volatility) | 0.771 / 0.787 | 0.800 nominal | | |

Skill = 1 - model loss / best-baseline loss; the DM test is the model against that baseline.

Every baseline candidate's loss on the same rows (the lowest is the one scored against):

- Return quantiles: unconditional 0.29331, har_scaled 0.29174, har_tod_scaled 0.29158, gbdt 0.29196
- Realized-volatility quantiles: unconditional 0.10150, har 0.09189, har_tod 0.08988, gbdt 0.08484

Per fold (validation losses on that fold's own rows, against the baseline the run is scored against; the score above is over all rows together, not the mean of these):

| Fold | Training rows | Validation rows | Epochs | Best epoch | Return loss (model / baseline) | Return skill | Volatility loss (model / baseline) | Volatility skill | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 162,930 | 19,410 | 12 | 7 | 0.29656 / 0.29681 | +0.0008 | 0.08706 / 0.08682 | -0.0027 | 17 |
| 1 | 180,400 | 19,410 | 8 | 3 | 0.27482 / 0.27655 | +0.0063 | 0.08560 / 0.08596 | +0.0042 | 12 |
| 2 | 198,340 | 19,410 | 10 | 5 | 0.30342 / 0.30137 | -0.0068 | 0.07901 / 0.08173 | +0.0333 | 17 |

Folds in which the model's loss is below the baseline's: returns 2 of 3, volatility 2 of 3. Three folds are three periods, not a test: read it as where the edge sits, not as evidence for it.

Seeds of this configuration: 3, mean +0.0054, sd 0.0002, range +0.0052 to +0.0056.

Backtest: none. The loop builds no trading code; scores are forecast losses, not returns.

Reading: No edge: not distinguishable from the best baseline on the validation folds. Its configuration scores +0.0054 over 3 seeds (sd 0.0002); this run is one of them, and a champion is the luckiest seed tried. Those seeds share the parent run's weights, so they are one draw, not independent. Selected on these validation folds among every run of the version, so the score is biased upward; only the final holdout settles it. Research, not investment advice.
