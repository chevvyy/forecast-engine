"""Result cards: a view of a result file, with the seed context a single result cannot know."""
import math

from forecast.loop.cards import card, reading, write_cards
from forecast.loop.leaderboard import champions

EVAL = {"version": 3, "n_folds": 3, "val_frac": 0.08, "holdout_frac": 0.08, "embargo_bars": 5}


def _run(i, score, seed, ret=0.001, vol=None, p_ret=0.4, p_vol=0.01, **job):
    vol = 2 * score - ret if vol is None else vol
    return {"id": f"r{i}", "status": "ok", "fits_tier": True, "tier": "nano", "eval_version": 3, "config": "loop",
            "finished": f"2026-11-30T00:{i:02d}:00+00:00", "score": score, "skill_ret": ret, "skill_vol": vol,
            "dm": {"all": [-2.0, 0.04], "ret": [-0.8, p_ret], "vol": [-2.6, p_vol]},
            "pinball": {"ret_model": 0.2997, "ret_baseline": 0.3006, "ret_gbdt": 0.3006, "ret_unconditional": 0.3056,
                        "vol_model": 0.1775, "vol_baseline": 0.1797, "vol_gbdt": 0.1797, "vol_har": 0.193},
            "ret_baseline": "gbdt", "vol_baseline": "gbdt", "horizons": [1, 5, 20],
            "coverage_80": [[0.80, 0.79], [0.79, 0.78], [0.80, 0.80]], "rank_ic_h1": 0.01,
            "params": 19454, "onnx_bytes": 94208, "cpu_ms_per_forecast": 0.15, "peak_vram_gb": 0.65,
            "minutes": 4.2, "git": "abc1234", "data_hash": "500294764fb3", "symbols": 539,
            "gpu": "NVIDIA GeForce RTX 5070 Ti", "kind": "train",
            "model": {"d_model": 32, "lookback": 256}, "train": {"lr": 0.001, "batch_size": 512},
            "folds": [{"n_train": 1000, "n_val": 100, "epochs": 6, "best_epoch": 1.0, "es_pinball": 0.23,
                       "seconds": 60.0}] * 3,
            "job": {"seed": seed, **job}}


def test_a_card_quotes_the_result_and_the_seed_mean_not_only_the_lucky_run():
    res = [_run(1, 0.0075, 11), _run(2, 0.0030, 12), _run(3, 0.0045, 13)]
    text = card(res[0], res, EVAL)
    assert text.startswith("# r1\n")
    assert "| Return quantiles, pinball loss | 0.29970 | 0.30060 (gbdt) | +0.0010 | 0.400 |" in text
    assert "| Score (mean of the two skills) | | | +0.0075 | 0.040 |" in text
    assert "Seeds of this configuration: 3, mean +0.0050" in text      # the champion alone says +0.0075
    assert "the final holdout (share 0.08) is not used" in text and "embargo 5 bars" in text
    assert "- Realized-volatility quantiles: har 0.19300, gbdt 0.17970" in text
    assert "Backtest: none" in text and "Research, not investment advice." in text
    assert card(res[0], res, EVAL) == text                              # no clock: same results, same card


def test_the_reading_follows_the_runbooks_rule_and_says_no_edge_when_there_is_none():
    one = _run(1, 0.0075, 11)
    assert reading(one, None).startswith("Ahead of the best baseline on both targets on the validation folds "
                                         "(volatility with DM p < 0.05). One seed: unconfirmed")
    only_vol = _run(2, 0.004, 11, ret=-0.002)
    assert reading(only_vol, None).startswith("Ahead of the best baseline on volatility only (DM p < 0.05)")
    for r in (_run(3, 0.004, 11, ret=-0.002, p_vol=0.2),         # positive on one target, not significant
              _run(4, -0.004, 11, ret=-0.003, p_vol=0.001)):     # below the baseline, significantly: still no edge
        assert reading(r, None).startswith("No edge")
    assert "No edge" in card(_run(4, -0.004, 11, ret=-0.003), [], EVAL)
    pruned = [_run(5 + i, 0.007, 20 + i, init_from="r1", sparsity=0.3) for i in range(2)]
    conf = {"n": 2, "mean": 0.007, "sd": 0.0}
    assert "one draw, not independent" in reading(pruned[0], conf)
    assert "one draw" not in reading(one, {"n": 3, "mean": 0.005, "sd": 0.002})


def test_worker_written_text_and_numbers_never_reach_a_card_unchecked():
    bad = _run(1, 0.0075, 11)
    bad.update(git="<script>alert(1)</script>", gpu="x | [link](http://example.invalid)", ret_baseline="a|b",
               finished="| injected |", minutes="12", rank_ic_h1=math.nan, coverage_80="nonsense", folds="x")
    bad["pinball"]["vol_har"] = "0.1"
    bad["model"] = {"d_model": 32, "bad | key": 1}
    bad["job"]["teacher"] = "t](http://example.invalid) | x"
    text = card(bad, [bad], EVAL)
    for s in ("script", "example.invalid", "injected", "a|b", "bad | key"):
        assert s not in text
    assert "Git: ?" in text and "GPU: ?" in text and "Wall time: ? min" in text and "Finished: ?" in text


def test_cards_are_written_for_the_champions_of_the_current_version_only(tmp_path):
    old = {**_run(9, 0.5, 1), "eval_version": 2}
    measured = {**_run(8, 0.9, 1), "status": "measured"}
    res = [_run(1, 0.0075, 11), _run(2, 0.003, 12), old, measured,
           {**_run(3, 0.002, 11), "tier": "mid"}, {**_run(4, 0.9, 11), "id": "../escape"}]
    paths = write_cards(res, EVAL, tmp_path)
    # a result may claim any id: no file follows it, and no other run gets the champion's card instead
    assert champions(res, 3)["nano"]["id"] == "../escape"
    assert [p.name for p in paths] == ["r3.md"] and {p.name for p in tmp_path.iterdir()} == {"r3.md"}
    assert [p.name for p in write_cards(res[:5], EVAL, tmp_path)] == ["r1.md", "r3.md"]
    assert [p.name for p in write_cards(res, EVAL, tmp_path, ["r2", "r9", "nope"])] == ["r2.md"]


def test_a_card_shows_each_folds_own_validation_losses_when_the_result_has_them():
    r = _run(1, 0.0075, 11)
    r["folds"] = [{"n_train": 1000, "n_val": 100, "epochs": 6, "best_epoch": 1.0, "es_pinball": 0.23, "seconds": 60.0,
                   "val": {"ret_model": rm, "ret_baseline": 0.3, "vol_model": vm, "vol_baseline": 0.18}}
                  for rm, vm in ((0.297, 0.171), (0.303, 0.1782), (0.2994, 0.1791))]
    text = card(r, [r], EVAL)
    assert "| 0 | 1,000 | 100 | 6 | 1 | 0.29700 / 0.30000 | +0.0100 | 0.17100 / 0.18000 | +0.0500 | 60 |" in text
    assert "| 1 | 1,000 | 100 | 6 | 1 | 0.30300 / 0.30000 | -0.0100 | 0.17820 / 0.18000 | +0.0100 | 60 |" in text
    assert "below the baseline's: returns 2 of 3, volatility 3 of 3" in text
    assert "not the mean of these" in text and "Early-stopping loss" not in text
    # a result from before the losses were recorded keeps the training table, word for word
    old = card(_run(1, 0.0075, 11), [], EVAL)
    assert "a fold's own validation losses are not recorded separately" in old and "Return skill" not in old
    assert "| 0 | 1,000 | 100 | 6 | 1 | 0.23000 | 60 |" in old
    # worker-written data: one fold with a missing, non-finite or non-positive number and the card
    # falls back to the training table rather than print or divide by it
    for bad in ({"ret_model": "0.3"}, {"vol_baseline": math.nan}, {"ret_baseline": 0.0}, {"vol_model": None}):
        b = _run(1, 0.0075, 11)
        b["folds"] = [dict(f, val=dict(f["val"])) for f in r["folds"]]
        b["folds"][1]["val"].update(bad)
        assert "Early-stopping loss" in card(b, [b], EVAL) and "Return skill" not in card(b, [b], EVAL)
    b["folds"][1]["val"] = "| injected |"
    assert "injected" not in card(b, [b], EVAL)
