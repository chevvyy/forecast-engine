"""The configuration board: seed means next to the single-run board."""
import math
import statistics

from forecast.loop.leaderboard import (
    champions,
    config_key,
    configurations,
    lineage_values,
    promoted,
    promotion_settings,
    render,
)


def _run(i, score, seed, tier="nano", ver=2, d_model=24, lr=0.001, **job):
    return {"id": f"r{i}", "status": "ok", "fits_tier": True, "tier": tier, "eval_version": ver,
            "finished": f"2026-11-27T00:{i:02d}:00+00:00", "score": score, "skill_ret": score - 0.01,
            "skill_vol": score + 0.01, "dm": {"all": [0.0, 0.5]}, "params": 1, "onnx_bytes": 1024,
            "cpu_ms_per_forecast": 0.1, "peak_vram_gb": 0.1, "kind": "train",
            "model": {"d_model": d_model, "lookback": 64}, "train": {"lr": lr, "batch_size": 512},
            "job": {"seed": seed, **job}}


def test_configurations_rank_by_seed_mean_not_by_the_luckiest_seed():
    lucky = [_run(1, 0.050, 1, d_model=32), _run(2, 0.010, 2, d_model=32), _run(3, 0.012, 3, d_model=32)]
    steady = [_run(4, 0.030, 1), _run(5, 0.032, 2)]
    res = lucky + steady
    assert champions(res, 2)["nano"]["id"] == "r1"          # the single-run board is unchanged
    confs = configurations(res, 2)
    assert [c["best"]["id"] for c in confs] == ["r5", "r1"]
    assert confs[0]["n"] == 2 and math.isclose(confs[0]["mean"], 0.031)
    assert math.isclose(confs[0]["sd"], 0.002 / math.sqrt(2))   # sample sd of two seeds
    assert confs[1]["n"] == 3 and (confs[1]["min"], confs[1]["max"]) == (0.010, 0.050)
    assert [r["id"] for r in confs[1]["runs"]] == ["r1", "r2", "r3"]
    text = render(res, 2)
    assert "## Configurations by seed mean" in text
    assert text.index("| +0.0310 |") < text.index("| +0.0240 |")


def test_a_configuration_is_shape_settings_teacher_and_parent_and_needs_different_seeds():
    res = [_run(1, 0.02, 1), _run(2, 0.03, 1),                # the same seed twice: one draw, first kept
           _run(3, 0.04, 2, lr=0.0003),                       # other training settings
           _run(4, 0.05, 2, teacher="t"),                     # other teacher
           _run(5, 0.06, 2, init_from="p", sparsity=0.5),     # a prune of something
           _run(6, 0.07, 2, tier="mid"),                      # other tier
           _run(7, 0.08, 2, ver=1),                           # other evaluation version
           _run(8, math.nan, 2),                              # not a score
           {**_run(9, 0.09, 2), "fits_tier": False},
           {**_run(10, 0.09, 2), "status": "error"},
           {"id": "junk", "status": "ok", "fits_tier": True, "score": 0.5, "eval_version": 2,
            "tier": "nano", "job": "not a dict", "model": 3}]
    assert configurations(res, 2) == []                       # nothing ran with two different seeds
    assert "Configurations by seed mean" not in render(res[:-1], 2)   # (the run table itself needs complete rows)
    singles = configurations(res, 2, min_seeds=1)
    assert sorted(c["best"]["id"] for c in singles) == ["junk", "r1", "r3", "r4", "r5", "r6"]
    assert all(c["n"] == 1 and math.isnan(c["sd"]) for c in singles)
    # a second seed joins its own configuration only; `kind` is a label and does not split one
    more = res + [{**_run(11, 0.04, 3), "kind": "distill"}]
    (c,) = configurations(more, 2)
    assert [r["id"] for r in c["runs"]] == ["r1", "r11"] and math.isclose(c["mean"], 0.03)


def _seeds(first, scores, **kw):
    return [_run(first + k, s, k + 1, **kw) for k, s in enumerate(scores)]


def test_a_tier_changes_hands_only_by_more_than_the_seed_noise():
    """2026-11-28: the board gave mid to a prune at +0.0454 over the +0.0437 it was pruned from (seed sd
    0.002) and the minute nano tier to a mutation whose two re-runs averaged one sd above the old one."""
    a = _seeds(1, [0.030, 0.032, 0.034])                       # mean 0.032, sd 0.002: first confirmed
    b = _seeds(4, [0.033, 0.035, 0.037], d_model=32)           # +0.003: inside 2 x 0.002 x sqrt(2/3) = 0.0033
    c = _seeds(7, [0.036, 0.038, 0.040], d_model=48)           # +0.006 over a: takes the tier
    lucky = [_run(10, 0.060, 1, d_model=16), _run(11, 0.020, 2, d_model=16)]   # best single run, 2 seeds
    held = promoted(a + b + lucky, 2)
    assert champions(a + b + lucky, 2)["nano"]["id"] == "r10"  # the single-run board is unchanged
    h = held["nano"]
    assert h["best"]["id"] == "r3" and h["n"] == 3 and math.isclose(h["noise"], 0.002)
    assert math.isclose(h["margin"], 2 * 0.002 * math.sqrt(2 / 3))
    assert [x["best"]["id"] for x in h["challengers"]] == ["r6"]   # higher mean, not shown to be better
    assert promoted(a + b + c + lucky, 2)["nano"]["best"]["id"] == "r9"
    assert promoted(a + b, 2, z=1.0)["nano"]["best"]["id"] == "r6"  # a lower bar lets b through
    # Order of confirmation, not of score: c confirmed first holds the tier, and b (lower) never takes it;
    # a holder is compared with each newcomer, so b inside the margin of a does not shield a from c.
    assert promoted(c + [{**r, "id": r["id"] + "x", "finished": "2026-11-27T09:00:00+00:00"} for r in a + b],
                    2)["nano"]["best"]["id"] == "r9"
    # More seeds narrow the margin: the same means with six seeds each are a step.
    six = promoted(_seeds(1, [0.030, 0.032, 0.034, 0.030, 0.032, 0.034])
                   + _seeds(11, [0.033, 0.035, 0.037, 0.033, 0.035, 0.037], d_model=32), 2)
    assert six["nano"]["best"]["id"] == "r13" and six["nano"]["n"] == 6
    # Per tier and per evaluation version; a tier without a confirmed configuration is absent, and
    # with fewer than 2 seeds required (or a senseless z) there is no noise to speak of: nothing is held.
    assert set(promoted(a + _seeds(30, [0.01, 0.02], tier="mid"), 2)) == {"nano"}
    assert promoted(a, 1) == {} and promoted(a, 2, min_seeds=1) == {} and promoted(a, 2, z=math.nan) == {}
    assert promoted(a, 2, min_seeds=4) == {}
    text = render(a + b + lucky, 2)
    assert "## Tier holders after seed noise" in text and "| r6 (+0.0350 over 3) |" in text
    assert "Tier holders" not in render(lucky, 2)
    assert promotion_settings({"search": {"confirm_seeds": 4, "promote_z": 1.5}}) == (4, 1.5)
    assert promotion_settings({}) == (3, 2.0) == promotion_settings({"search": {"confirm_seeds": "x", "promote_z": []}})


def test_a_prune_of_a_lucky_seed_does_not_take_a_tier_on_its_parents_luck():
    """Seeds of a prune / finetune share one parent run's weights: the parent's luck is taken off, the
    configuration counts as one draw and its sd is not seed noise (minute mid and daily nano, 2026-11-29)."""
    base = _seeds(1, [0.030, 0.032, 0.037])                     # mean 0.033; r3 is the lucky seed (+0.004)
    other = _seeds(4, [0.029, 0.033, 0.034], d_model=32)        # a second scratch configuration: sd for the noise
    prune = _seeds(11, [0.0380, 0.0382, 0.0384], init_from="r3", sparsity=0.3)   # +0.0012 over its parent RUN
    res = base + other + prune
    worth = lineage_values(res, 2)
    w = worth[config_key(prune[0])]
    assert math.isclose(w["luck"], 0.004) and math.isclose(w["value"], 0.0342) and w["n_eff"] == 1
    assert worth[config_key(base[0])] == {"value": statistics.fmean([0.030, 0.032, 0.037]), "luck": 0.0, "n_eff": 3}
    h = promoted(res, 2)["nano"]
    # By seed mean the prune is 0.0052 ahead with sd 0.0002; by value it is 0.0012 ahead as one draw.
    assert h["best"]["id"] == "r3" and [c["best"]["id"] for c in h["challengers"]] == ["r13"]
    sds = sorted(c["sd"] for c in configurations(base + other, 2))
    assert math.isclose(h["noise"], (sds[0] + sds[1]) / 2)       # the prune's 0.0002 is not in the median
    assert math.isclose(h["margin"], 2 * h["noise"] * math.sqrt(2 / 3))
    text = render(res, 2)
    assert "| r13 (+0.0342; mean +0.0382 over 3) |" in text and "| Value |" in text
    # A prune that gains more over its parent run than the margin for one draw against three does take it.
    big = _seeds(21, [0.050, 0.051, 0.052], init_from="r3", sparsity=0.5)       # value 0.051 - 0.004 = 0.047
    hb = promoted(res + big, 2)["nano"]
    assert hb["best"]["id"] == "r23" and math.isclose(hb["value"], 0.047) and hb["n_eff"] == 1
    # A prune of the best run of a prune does not ratchet: the luck of every run on the way back comes off.
    again = _seeds(31, [0.0390, 0.0392, 0.0394], init_from="r13", sparsity=0.5)  # +0.0008 over r13
    w2 = lineage_values(res + again, 2)[config_key(again[0])]
    assert math.isclose(w2["luck"], 0.0384 - 0.0342) and math.isclose(w2["value"], 0.0350)
    assert promoted(res + again, 2)["nano"]["best"]["id"] == "r3"
    # Only a tier with nothing else takes its noise from prunes; an unknown parent or a loop is luck 0.
    lone = promoted(_seeds(41, [0.020, 0.021, 0.022], init_from="gone", sparsity=0.3), 2)["nano"]
    assert lone["luck"] == 0.0 and lone["n_eff"] == 1 and math.isclose(lone["noise"], 0.001)
    loop = [_run(51, 0.03, 1, init_from="r52", sparsity=0.3), _run(52, 0.04, 1, d_model=32, init_from="r51", sparsity=0.3),
            _run(53, 0.05, 1, d_model=48, init_from="r53", sparsity=0.3)]
    assert all(v["n_eff"] == 1 and math.isfinite(v["value"]) for v in lineage_values(loop, 2).values())



def test_the_board_names_the_baselines_each_run_was_scored_against():
    from forecast.loop.leaderboard import scored_against

    new = {**_run(1, 0.004, 5, ver=3), "ret_baseline": "har_scaled", "vol_baseline": "gbdt"}
    assert scored_against(new) == "har_scaled / gbdt"
    # Older results: returns were always scored against the unconditional quantiles.
    assert scored_against({"vol_baseline": "har_tod"}) == "unconditional / har_tod"
    assert scored_against({}) == "unconditional / har or unconditional"
    # Results are worker-written data: nothing but a short plain name reaches the table.
    assert scored_against({"ret_baseline": "x | y\n# injected", "vol_baseline": 7}) == "? / ?"
    text = render([new], 3)
    assert "| Baselines |" in text and "| har_scaled / gbdt |" in text
    rows = [ln for ln in text.splitlines() if ln.startswith("| nano | r1 ")]
    assert rows and all(ln.count("|") == 12 for ln in rows)


def test_a_closed_versions_board_says_that_it_is_closed():
    from forecast.loop.leaderboard import closed_note

    note = closed_note(2, 3)
    assert "version 2" in note and "closed" in note and "\n> 3." in note and note.endswith("\n\n")
