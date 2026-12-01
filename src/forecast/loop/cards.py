"""Result cards: one markdown file per reportable run, written from its result file.

  python -m forecast.loop.cards                       # current daily champions -> experiments/cards/
  python -m forecast.loop.cards --config loop_minute  # current minute champions
  python -m forecast.loop.cards --run <id>            # any finished run of the track's current version

A card is a view of ``results/<id>.json`` plus the two things a single result cannot know: what its
configuration scores over its seeds (``leaderboard.configurations``) and whether an int8 measurement of
it exists (``leaderboard.measurements``). Nothing is stored and nothing reads a card: champions,
holders, proposals and serving are untouched. Results are worker-written data, so only finite numbers
and short plain names reach the page; anything else is shown as '?'. The same results give the same
card, byte for byte (no clock is read).

The ``Reading`` line is mechanical, by rule 4 of loop/PLANNER.md, and it describes validation folds
only: the final holdout is never read here.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from forecast.loop.leaderboard import (
    _PLAIN_ID,
    _made_by,
    champions,
    config_key,
    configurations,
    measurements,
)
from forecast.utils.common import REPO

TARGETS = (("ret", "Return quantiles"), ("vol", "Realized-volatility quantiles"))
BASELINES = {"ret": ("unconditional", "har_scaled", "har_tod_scaled", "gbdt"),
             "vol": ("unconditional", "har", "har_tod", "gbdt")}


def _num(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _fmt(v: object, spec: str = ".4f") -> str:
    x = _num(v)
    return "?" if x is None else format(x, spec)


def _name(v: object) -> str:
    return v if isinstance(v, str) and _PLAIN_ID.fullmatch(v) else "?"


_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\+00:00|Z)?")


def _stamp(v: object) -> str:
    return v[:16].replace("T", " ") + " UTC" if isinstance(v, str) and _STAMP.fullmatch(v) else "?"


def _pval(dm: object) -> str:
    p = _p(dm)
    return "?" if p is None else "< 0.001" if p < 0.001 else f"{p:.3f}"


def _dict(v: object) -> dict:
    return v if isinstance(v, dict) else {}


def _p(dm: object) -> float | None:
    """p-value of a recorded Diebold-Mariano test ``[statistic, p]``."""
    return _num(dm[1]) if isinstance(dm, (list, tuple)) and len(dm) == 2 else None


def reading(r: dict, conf: dict | None) -> str:
    """One sentence by rule 4 of the runbook: a run is ahead of the baseline only if its skill is
    positive on both targets, or positive on one with DM p < 0.05; and a tier has beaten the baseline
    only if that holds over other seeds, which a single run cannot show."""
    sr, sv = _num(r.get("skill_ret")), _num(r.get("skill_vol"))
    dm = _dict(r.get("dm"))
    if sr is None or sv is None:
        return "Not readable: a skill is missing from the result."
    sig = [n for n, s, k in (("returns", sr, "ret"), ("volatility", sv, "vol"))
           if s > 0 and (_p(dm.get(k)) or 1.0) < 0.05]
    if sr > 0 and sv > 0:
        head = "Ahead of the best baseline on both targets on the validation folds"
        head += f" ({' and '.join(sig)} with DM p < 0.05)" if sig else " (neither difference has DM p < 0.05)"
    elif sig:
        head = f"Ahead of the best baseline on {sig[0]} only (DM p < 0.05); not on the other target"
    else:
        head = "No edge: not distinguishable from the best baseline on the validation folds"
    if conf is None or conf["n"] < 2:
        tail = "One seed: unconfirmed until the configuration has been re-run."
    else:
        tail = (f"Its configuration scores {conf['mean']:+.4f} over {conf['n']} seeds (sd {conf['sd']:.4f}); "
                "this run is one of them, and a champion is the luckiest seed tried.")
        if _dict(r.get("job")).get("init_from"):
            tail += " Those seeds share the parent run's weights, so they are one draw, not independent."
    return f"{head}. {tail}"


def card(r: dict, results: list[dict], eval_cfg: dict | None = None) -> str:
    """The card of one finished run. ``results`` gives the seed context; ``eval_cfg`` (``cfg['eval']``)
    the fold settings, which a result does not carry."""
    ver = r.get("eval_version", 1)
    ev = _dict(eval_cfg)
    job, model, pin, dm = _dict(r.get("job")), _dict(r.get("model")), _dict(r.get("pinball")), _dict(r.get("dm"))
    folds = [f for f in r.get("folds", []) if isinstance(f, dict)] if isinstance(r.get("folds"), list) else []
    conf = next((c for c in configurations(results, ver, min_seeds=1)
                 if config_key(c["runs"][0]) == config_key(r)), None)
    hz = r.get("horizons") if isinstance(r.get("horizons"), list) else []
    hz = [int(h) for h in hz if _num(h) is not None]
    shape = ", ".join(f"{k} {_fmt(model[k], 'g')}" for k in sorted(model) if _PLAIN_ID.fullmatch(str(k)))
    out = [f"# {_name(r.get('id'))}", "",
           f"PatchNet, tier {_name(r.get('tier'))} ({shape or '?'}); {_made_by_plain(r)}. Targets: return and "
           f"realized-volatility quantiles (ADR-0001) at horizons {', '.join(map(str, hz)) or '?'} bars.", "",
           f"- Track / evaluation version: {_name(r.get('config') or 'loop')} / {_name(str(ver))}"
           f"    Git: {_name(r.get('git'))}    Data hash: {_name(r.get('data_hash'))}"
           f"    Symbols: {_fmt(r.get('symbols'), '.0f')}    Seed: {_fmt(job.get('seed'), '.0f')}",
           f"- GPU: {_gpu(r.get('gpu'))}    Wall time: {_fmt(r.get('minutes'), '.1f')} min"
           f"    Max VRAM: {_fmt(r.get('peak_vram_gb'), '.2f')} GB    Finished: {_stamp(r.get('finished'))}",
           f"- Folds: {len(folds) or '?'} purged walk-forward, embargo {_fmt(ev.get('embargo_bars'), '.0f')} bars, "
           f"validation share {_fmt(ev.get('val_frac'), 'g')} each; the final holdout "
           f"(share {_fmt(ev.get('holdout_frac'), 'g')}) is not used",
           f"- Size: {_fmt(r.get('params'), ',.0f')} parameters, ONNX {_fmt((_num(r.get('onnx_bytes')) or math.nan) / 1024, '.0f')} KB, "
           f"{_fmt(r.get('cpu_ms_per_forecast'), '.3f')} ms per forecast on one CPU thread of the training machine",
           "", "| Metric | Model | Best baseline | Skill | DM p-value |", "|---|---|---|---|---|"]
    for k, label in TARGETS:
        out.append(f"| {label}, pinball loss | {_fmt(pin.get(k + '_model'), '.5f')} | "
                   f"{_fmt(pin.get(k + '_baseline'), '.5f')} ({_name(r.get(k + '_baseline'))}) | "
                   f"{_fmt(r.get('skill_' + k), '+.4f')} | {_pval(dm.get(k))} |")
    out.append(f"| Score (mean of the two skills) | | | {_fmt(r.get('score'), '+.4f')} | {_pval(dm.get('all'))} |")
    out.append(f"| Rank IC, first horizon | {_fmt(r.get('rank_ic_h1'), '+.4f')} | | | |")
    cov = r.get("coverage_80") if isinstance(r.get("coverage_80"), list) else []
    for h, c in zip(hz, cov, strict=False):
        if isinstance(c, list) and len(c) == 2:
            out.append(f"| Coverage of the 80% interval, horizon {h} (return / volatility) | "
                       f"{_fmt(c[0], '.3f')} / {_fmt(c[1], '.3f')} | 0.800 nominal | | |")
    out += ["", "Skill = 1 - model loss / best-baseline loss; the DM test is the model against that baseline.",
            "", "Every baseline candidate's loss on the same rows (the lowest is the one scored against):", ""]
    for k, label in TARGETS:
        cands = [f"{b} {pin[f'{k}_{b}']:.5f}" for b in BASELINES[k] if _num(pin.get(f"{k}_{b}")) is not None]
        out.append(f"- {label}: {', '.join(cands) or '?'}")
    if folds:
        vals = [_fold_val(f) for f in folds]
        if all(vals):
            # Since 2026-12-01 13:10 a result carries each fold's own validation losses (``folds[k].val``).
            out += ["", "Per fold (validation losses on that fold's own rows, against the baseline the run is "
                        "scored against; the score above is over all rows together, not the mean of these):", "",
                    "| Fold | Training rows | Validation rows | Epochs | Best epoch | Return loss (model / baseline) "
                    "| Return skill | Volatility loss (model / baseline) | Volatility skill | Seconds |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
        else:
            out += ["", "Per fold (training; a fold's own validation losses are not recorded separately):", "",
                    "| Fold | Training rows | Validation rows | Epochs | Best epoch | Early-stopping loss | Seconds |",
                    "|---|---|---|---|---|---|---|"]
        for i, f in enumerate(folds):
            head = (f"| {i} | {_fmt(f.get('n_train'), ',.0f')} | {_fmt(f.get('n_val'), ',.0f')} | "
                    f"{_fmt(f.get('epochs'), '.0f')} | {_fmt(f.get('best_epoch'), 'g')} | ")
            if all(vals):
                v = vals[i]
                mid = " | ".join(f"{v[k + '_model']:.5f} / {v[k + '_baseline']:.5f} | "
                                 f"{1 - v[k + '_model'] / v[k + '_baseline']:+.4f}" for k, _ in TARGETS)
            else:
                mid = _fmt(f.get("es_pinball"), ".5f")
            out.append(f"{head}{mid} | {_fmt(f.get('seconds'), '.0f')} |")
        if all(vals):
            ahead = [sum(v[k + "_model"] < v[k + "_baseline"] for v in vals) for k, _ in TARGETS]
            out += ["", f"Folds in which the model's loss is below the baseline's: returns {ahead[0]} of "
                        f"{len(vals)}, volatility {ahead[1]} of {len(vals)}. Three folds are three periods, "
                        "not a test: read it as where the edge sits, not as evidence for it."]
    if conf is not None and conf["n"] >= 2:
        out += ["", f"Seeds of this configuration: {conf['n']}, mean {conf['mean']:+.4f}, sd {conf['sd']:.4f}, "
                    f"range {conf['min']:+.4f} to {conf['max']:+.4f}."]
    for m in measurements(results, ver):
        if m["parent"] == r.get("id"):
            out += ["", f"int8 ({m['method']}): score {m['score']:+.4f} ({m['change']:+.4f} against float, limit "
                        f"{m['limit']:+.4f}: {'holds' if m['holds'] else 'does not hold'}), file "
                        f"{m['bytes'] / 1024:.0f} KB against {m['float_bytes'] / 1024:.0f} KB."]
    out += ["", "Backtest: none. The loop builds no trading code; scores are forecast losses, not returns.",
            "", f"Reading: {reading(r, conf)} Selected on these validation folds among every run of the "
                "version, so the score is biased upward; only the final holdout settles it. "
                "Research, not investment advice.", ""]
    return "\n".join(out)


def _fold_val(f: dict) -> dict | None:
    """A fold's recorded validation losses if all four are finite and the baselines positive, else None
    (results from before 2026-12-01 13:10 have none; a result is worker-written data)."""
    v = _dict(f.get("val"))
    out = {k: _num(v.get(k)) for k in ("ret_model", "ret_baseline", "vol_model", "vol_baseline")}
    if any(x is None for x in out.values()) or out["ret_baseline"] <= 0 or out["vol_baseline"] <= 0:
        return None
    return out


def _made_by_plain(r: dict) -> str:
    text = _made_by(r)
    return text if all(_PLAIN_ID.fullmatch(w) for w in text.split()) else "?"


def _gpu(v: object) -> str:
    return v if isinstance(v, str) and len(v) <= 60 and v.replace(" ", "").replace("-", "").isalnum() else "?"


def write_cards(results: list[dict], eval_cfg: dict, out_dir: Path, run_ids: list[str] | None = None) -> list[Path]:
    """Cards of the current champions of ``eval_cfg['version']`` (or of ``run_ids``, finished runs of
    that version) into ``out_dir``. A card of a run that is no longer champion is left as it was."""
    ver = eval_cfg.get("version", 1)
    ok = {r["id"]: r for r in results if r.get("status") == "ok" and r.get("eval_version", 1) == ver
          and isinstance(r.get("id"), str) and _PLAIN_ID.fullmatch(r["id"])}
    chosen = [ok[i] for i in run_ids if i in ok] if run_ids else \
        [c for c in champions(results, ver).values() if c.get("id") in ok]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in chosen:
        p = out_dir / f"{r['id']}.md"
        p.write_text(card(r, results, eval_cfg), encoding="utf-8", newline="\n")
        paths.append(p)
    return paths


if __name__ == "__main__":
    import argparse

    from forecast.loop.leaderboard import load_results
    from forecast.loop.run_job import load_cfg

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="loop", help="track: loop (daily, default) or e.g. loop_minute")
    ap.add_argument("--run", action="append", help="a finished run of the track's current version (repeatable)")
    args = ap.parse_args()
    for path in write_cards(load_results(), load_cfg(REPO, args.config)["eval"], REPO / "experiments" / "cards", args.run):
        print(path.relative_to(REPO))
