"""Small read-only HTTP API over ``serving.forecaster`` (FastAPI). GET only; nothing is written.

  GET /health              the track, its evaluation version and which tiers have a served model
  GET /models              each served tier champion with its validation metrics
  GET /forecast/{symbol}   ?tier=nano|mid|large : return and volatility quantiles per horizon at the
                           symbol's last bar, plus the model and its validation metrics

  pip install "forecast-engine[serving]"
  python -m forecast.serving.api --config loop --host 127.0.0.1 --port 8000
  ... --int8     serve a champion's committed int8 file where its measurement holds (smaller file; each
                 model then says its ``precision`` and quotes the int8 measurement's validation numbers)

Code only: where it runs, behind what, and where fresh bars come from is the deployment's business. Out of
the box it binds to localhost and forecasts as of the loop's pinned ``data.end``.
This is research output, never investment advice; every response says so.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from forecast.serving.forecaster import Forecaster, NoForecastError, NotServedError
from forecast.utils.common import REPO


def create_app(forecaster: Forecaster) -> FastAPI:
    app = FastAPI(title="forecast-engine", description=__doc__, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> dict:
        d = forecaster.describe()
        return {"status": "ok", "track": d["track"], "eval_version": d["eval_version"], "tiers": sorted(d["models"])}

    @app.get("/models")
    def models() -> dict:
        return forecaster.describe()

    @app.get("/forecast/{symbol}")
    def forecast(symbol: str, tier: str = Query("nano", pattern="^(nano|mid|large)$")) -> dict:
        try:
            return forecaster.forecast(symbol, tier)
        except NotServedError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except NoForecastError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Serve the tier champions of one track, read-only.")
    ap.add_argument("--config", default="loop", help="track: configs/<name>.yaml (loop = daily, loop_minute)")
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--int8", action="store_true",
                    help="serve models/<champion>/model.int8.onnx where one is committed and its measurement holds")
    a = ap.parse_args()
    uvicorn.run(create_app(Forecaster(a.repo, a.config, int8=a.int8)), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
