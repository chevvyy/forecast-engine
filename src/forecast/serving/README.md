# forecast.serving

## What exists (2026-11-30)
| File | What it does |
|---|---|
| `export.py` | ONNX export with a parity check and a CPU latency measurement (used by every loop job) |
| `forecaster.py` | Loads each tier's champion of a track from `models/<id>/model.onnx` (onnxruntime, no torch) and forecasts at a symbol's last bar: return and realized-volatility quantiles per horizon, in real units, with the run's validation metrics |
| `api.py` | Read-only FastAPI layer: `GET /health`, `GET /models`, `GET /forecast/{symbol}?tier=nano` |

```
pip install "forecast-engine[serving]"
python -m forecast.serving.api --config loop            # daily track; loop_minute for minute bars
curl "http://127.0.0.1:8000/forecast/AAPL?tier=nano"
```

Out of the box it binds to localhost and uses the loop's own pinned bars (`data.end`), so every forecast
is as of that date and says so (`as_of`). Fresh bars are a deployment decision: pass a function to
`Forecaster(bars=...)`. A forecast is made at the last bar only; there is no date parameter, so nothing
served can be scored against the final holdout. Cross-sectional and sector inputs are not built here
(both off in every config); a config with them on is refused at start.

Not built: authentication, rate limiting, a predictions table, monitoring. The rest of this file is the
original scaffold plan.

## Files to create
| File | Responsibility |
|---|---|
| `registry.py` | Load the "production" model version from MLflow model registry |
| `batch.py` | After-close scoring → predictions table (Parquet + optional Postgres) |
| `stream.py` | (Phase 5) Incremental features on each new bar → score → publish |
| `api.py` | FastAPI: `GET /forecast/{symbol}` → horizons × quantiles for return and vol, model version, validation metrics, timestamp |
| `monitor.py` | Daily realized-vs-predicted comparison; drift alerts |

## Contract with forecast-chat
The chat should present ranges and model confidence, never a single price target. Return quantiles are
converted to price bands at display time: `price_now × exp(q)`. Include the model's validation metrics in
the response so the chat can state how good (or not) the model is.

## Latency budget (Phase 5)
Bar close → prediction available: < 5 s for the full universe.
