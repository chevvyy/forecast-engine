"""The configuration board: seed means next to the single-run board."""
import math
import statistics

from forecast.loop.leaderboard import (
    champions,
    config_key,
    configurations,
    lineage_values,
    parse_since,
    promoted,
    promotion_settings,
    render,
    round_controls,
    round_pairs,
    round_recipes,
    second_rounds,
    since_counts,
    since_table,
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


def test_the_second_round_is_read_parent_by_parent():
    """The prune round's gain is each prune's score minus its OWN parent run's score, and the round helps
    a recipe only if the mean gain over its pruned parents is above 2 standard errors (rule of 2026-12-01)."""
    base = _seeds(1, [0.030, 0.032, 0.037], ver=3)                      # one recipe, three seeds: r1, r2, r3
    prunes = (_seeds(11, [0.0380, 0.0382, 0.0384], ver=3, init_from="r3", sparsity=0.3)   # +0.0012 over r3
              + [_run(14, 0.0334, 12, ver=3, init_from="r2", sparsity=0.3),               # +0.0014 over r2
                 _run(15, 0.0310, 12, ver=3, init_from="r1", sparsity=0.3)])              # +0.0010 over r1
    (g,) = second_rounds(base + prunes, 3)
    assert [x["parent"]["id"] for x in g["parents"]] == ["r3", "r2", "r1"] and [x["n"] for x in g["parents"]] == [3, 1, 1]
    assert all(math.isclose(x["gain"], want, abs_tol=1e-12) for x, want in zip(g["parents"], [0.0012, 0.0014, 0.0010], strict=True))
    assert math.isclose(g["mean_gain"], 0.0012) and math.isclose(g["se"], 0.0002 / math.sqrt(3)) and g["helps"]
    assert g["tier"] == "nano" and g["sparsity"] == 0.3
    text = render(base + prunes, 3)
    assert "## Second round by parent" in text and "| prune 0.3 | **all 3 parents** | | | | **+0.0012** (se 0.0001; helps: yes) |" in text
    assert "| nano | trained directly | prune 0.3 | r2 | +0.0320 | 1 | +0.0334 | +0.0014 |" in text
    # The same round as one row: the recipe after it, n draws = n parents (r3's three prunes count once).
    (q,) = round_recipes(base + prunes, 3)
    assert q["n"] == 3 and q["recipe_n"] == 3 and q["sparsity"] == 0.3 and q["tier"] == "nano"
    assert math.isclose(q["mean_after"], (0.0382 + 0.0334 + 0.0310) / 3) and math.isclose(q["recipe_mean"], 0.033)
    assert math.isclose(q["parents_mean"], 0.033) and math.isclose(q["mean_after"] - q["parents_mean"], g["mean_gain"])
    assert math.isclose(q["sd"], statistics.stdev([0.0382, 0.0334, 0.0310])) and math.isclose(q["recipe_sd"], statistics.stdev([0.030, 0.032, 0.037]))
    assert "## Recipes after the second round" in text
    assert "| nano | trained directly | prune 0.3 | 3 | +0.0342 | 0.0037 | +0.0330 | +0.0330 | 0.0036 | 3 |" in text
    # Two of three seeds pruned: the parents are a chosen subset, shown beside the whole recipe.
    (q2,) = round_recipes(base + prunes[:4], 3)
    assert q2["n"] == 2 and q2["recipe_n"] == 3 and math.isclose(q2["parents_mean"], 0.0345) and math.isclose(q2["recipe_mean"], 0.033)
    assert round_recipes(base + prunes[:3], 3) == [] and "## Recipes after the second round" not in render(base + prunes[:3], 3)
    # Gains that scatter around zero do not help, whatever the luckiest parent's prune scored.
    noisy = [_run(21, 0.0400, 12, ver=3, init_from="r3", sparsity=0.5), _run(22, 0.0300, 12, ver=3, init_from="r2", sparsity=0.5),
             _run(23, 0.0310, 12, ver=3, init_from="r1", sparsity=0.5)]
    by = {g["sparsity"]: g for g in second_rounds(base + prunes + noisy, 3)}
    assert not by[0.5]["helps"] and by[0.3]["helps"] and len(by) == 2      # another sparsity is another round
    # The finetune without pruning is a round of its own (the control), shown as such.
    ft = [_run(31, 0.0372, 12, ver=3, init_from="r3"), _run(32, 0.0318, 12, ver=3, init_from="r2")]
    (c,) = [g for g in second_rounds(base + ft, 3)]
    assert c["sparsity"] is None and "| finetune only | r3 |" in render(base + ft, 3)
    # One pruned parent is no measurement of the round; nor are other versions, other recipes' seeds
    # taken together, prunes of a prune (their parents share one grandparent) or narrowed runs.
    assert second_rounds(base + prunes[:3], 3) == [] and second_rounds(base + prunes, 2) == []
    assert "## Second round by parent" not in render(base + prunes[:3], 3)
    other = _seeds(41, [0.031, 0.033], ver=3, d_model=32)                # r41, r42: another recipe
    mixed = [_run(51, 0.035, 12, ver=3, init_from="r3", sparsity=0.7), _run(52, 0.035, 12, ver=3, d_model=32, init_from="r41", sparsity=0.7)]
    assert second_rounds(base + other + mixed, 3) == []
    again = [_run(61, 0.039, 12, ver=3, init_from="r11", sparsity=0.5), _run(62, 0.039, 12, ver=3, init_from="r12", sparsity=0.5)]
    assert [g["sparsity"] for g in second_rounds(base + prunes + again, 3)] == [0.3]
    narrow = [_run(71, 0.036, 12, ver=3, init_from="r3", width=16), _run(72, 0.031, 12, ver=3, init_from="r2", width=16)]
    assert second_rounds(base + narrow, 3) == []
    # Results are worker-written data: a parent that is missing, failed, of another tier or oddly named is left out.
    bad = [_run(81, 0.04, 12, ver=3, init_from="gone", sparsity=0.9), _run(82, 0.04, 12, ver=3, init_from=["r3"], sparsity=0.9),
           {**_run(83, 0.04, 12, ver=3, init_from="r3", sparsity=0.9), "tier": "mid"},
           _run(84, 0.04, 12, ver=3, init_from="r2", sparsity="| x |"), _run(85, 0.04, 12, ver=3, init_from="r1", sparsity="| x |")]
    assert second_rounds(base + bad, 3) == []


def test_the_board_counts_configurations_and_the_results_since_a_time():
    """The log's "configurations tried" and "runs since last cycle" come from the board, not from a hand count."""
    res = (_seeds(1, [0.030, 0.032, 0.037], ver=3) + [_run(5, 0.02, 11, ver=3, d_model=32)]
           + [{**_run(6, 0.0, 11, ver=3), "status": "error"}, {**_run(7, 0.01, 11, ver=3), "status": "measured"},
              _run(8, 0.02, 11, ver=2), {**_run(9, 0.02, 11, ver=3, d_model=48), "finished": "2026-11-27T00:09:00"},
              {**_run(10, 0.02, 11, ver=3, d_model=64), "finished": ["x"]}])
    assert "Evaluation version 3: 6 finished runs in 4 configurations." in render(res, 3)
    since = parse_since("2026-11-27T00:02:00+00:00")
    # r3, r5 finished later; r2 is not after its own minute; the other version, the naive time and the non-time are not counted.
    assert since_counts(res, 3, since) == {"finished": 2, "measured": 1, "failed": 1}
    assert since_counts(res, 3, parse_since("2026-11-26T17:02:00-07:00")) == since_counts(res, 3, since)
    assert since_counts(res, 2, since) == {"finished": 1, "measured": 0, "failed": 0}
    text = render(res, 3, since=since)
    assert "Since 2026-11-27T00:02+00:00: 2 finished, 1 measured, 1 failed (version 3)." in text
    assert "Since " not in render(res, 3)
    for naive in ("2026-11-27T00:02:00", "2026-11-27"):
        try:
            parse_since(naive)
        except ValueError as e:
            assert "offset" in str(e)
        else:
            raise AssertionError("a naive time was accepted")


def test_two_recipes_with_one_label_are_told_apart_on_the_round_tables():
    """2026-12-02: the large d_model 256 and 384 recipes, both taught by n3, read as one line twice on the
    round tables. Where a tier's recipes share a label, the settings in which they differ are added."""
    wide = _seeds(1, [0.030, 0.032], ver=3)                                   # d_model 24: r1, r2
    slim = _seeds(5, [0.020, 0.022], ver=3, d_model=16, lr=0.002)             # d_model 16, lr 0.002: r5, r6
    prunes = [_run(11, 0.031, 12, ver=3, init_from="r1", sparsity=0.3), _run(12, 0.034, 12, ver=3, init_from="r2", sparsity=0.3),
              _run(15, 0.021, 12, ver=3, d_model=16, lr=0.002, init_from="r5", sparsity=0.3),
              _run(16, 0.024, 12, ver=3, d_model=16, lr=0.002, init_from="r6", sparsity=0.3)]
    by = {g["parents"][0]["parent"]["id"]: g["recipe"] for g in second_rounds(wide + slim + prunes, 3)}
    assert by == {"r2": "trained directly; d_model 24, lr 0.001", "r6": "trained directly; d_model 16, lr 0.002"}
    assert sorted(q["recipe"] for q in round_recipes(wide + slim + prunes, 3)) == sorted(by.values())
    text = render(wide + slim + prunes, 3)
    assert "| nano | trained directly; d_model 16, lr 0.002 | prune 0.3 | r6 | +0.0220 | 1 | +0.0240 | +0.0020 |" in text
    assert "| nano | trained directly; d_model 24, lr 0.001 | prune 0.3 | 2 |" in text
    # Two rounds on ONE recipe are one recipe: the label stays as it was. So does a label that is already
    # unique (another teacher, another tier), whatever else differs.
    ft = [_run(21, 0.030, 12, ver=3, init_from="r1"), _run(22, 0.032, 12, ver=3, init_from="r2")]
    assert {g["recipe"] for g in second_rounds(wide + prunes[:2] + ft, 3)} == {"trained directly"}
    taught = _seeds(31, [0.020, 0.022], ver=3, d_model=16, teacher="t1")
    tp = [_run(41, 0.021, 12, ver=3, d_model=16, teacher="t1", init_from="r31", sparsity=0.3),
          _run(42, 0.024, 12, ver=3, d_model=16, teacher="t1", init_from="r32", sparsity=0.3)]
    assert {g["recipe"] for g in second_rounds(wide + prunes[:2] + taught + tp, 3)} == {"trained directly", "distilled from t1"}
    # Results are worker-written data: only a finite number or a short plain name is shown, and a field
    # with an odd name not at all; the table keeps its columns.
    odd = [{**r, "model": {**r["model"], "d_model": "16 | x |\n# injected", "a | b": 1, "act": "gelu", "bias": True}} for r in slim]
    op = [{**r, "model": odd[0]["model"]} for r in prunes[2:]]
    by = {g["parents"][0]["parent"]["id"]: g["recipe"] for g in second_rounds(wide + odd + prunes[:2] + op, 3)}
    assert by == {"r2": "trained directly; d_model 24, lr 0.001", "r6": "trained directly; act gelu, bias yes, d_model ?, lr 0.002"}
    text = render(wide + odd + prunes[:2] + op, 3)
    assert "injected" not in text and "a | b" not in text
    rows = [ln for ln in text.splitlines() if ln.startswith("| nano | trained directly;")]
    assert len(rows) == 8 and {ln.count("|") for ln in rows} == {9, 11}


def test_a_prune_round_is_set_against_its_control_on_the_same_parent():
    """What pruning adds beyond the extra training: prune seeds minus control seeds on ONE parent run,
    'adds something' only above 2 standard errors of the difference (rule of the control jobs, 2026-12-02)."""
    base = _seeds(1, [0.030, 0.032, 0.037], ver=3)                                        # r1, r2, r3
    prune = _seeds(11, [0.0400, 0.0402, 0.0404], ver=3, init_from="r3", sparsity=0.3)      # mean 0.0402, sd 0.0002
    ctl = _seeds(21, [0.0380, 0.0382, 0.0384], ver=3, init_from="r3")                      # mean 0.0382, sd 0.0002
    (x,) = round_controls(base + prune + ctl, 3)
    assert x["parent"]["id"] == "r3" and x["tier"] == "nano" and x["sparsity"] == 0.3
    assert (x["prune_n"], x["control_n"]) == (3, 3)
    assert math.isclose(x["prune_mean"], 0.0402) and math.isclose(x["control_mean"], 0.0382)
    assert math.isclose(x["diff"], 0.0020) and math.isclose(x["se"], 0.0002 * math.sqrt(2 / 3)) and x["adds"]
    text = render(base + prune + ctl, 3)
    assert "## Prune against its control, by parent" in text
    assert "| nano | r3 | +0.0370 | prune 0.3 | 3 | +0.0402 | 0.0002 | 3 | +0.0382 | 0.0002 | +0.0020 | 0.0002 | yes |" in text
    # A difference inside the seeds' scatter adds nothing shown, whichever sign it has.
    flat = _seeds(31, [0.0370, 0.0382, 0.0396], ver=3, init_from="r3", sparsity=0.5)
    by = {x["sparsity"]: x for x in round_controls(base + prune + ctl + flat, 3)}
    assert by[0.3]["adds"] and not by[0.5]["adds"] and by[0.5]["diff"] > 0
    worse = _seeds(41, [0.0300, 0.0302], ver=3, init_from="r3", sparsity=0.7)
    assert not {x["sparsity"]: x for x in round_controls(base + ctl + worse, 3)}[0.7]["adds"]
    # One seed a side is no comparison; nor is a control with other training settings, on another
    # parent, of another version, or a narrowed run. Without a row there is no section.
    assert round_controls(base + prune + ctl[:1], 3) == [] and round_controls(base + prune[:1] + ctl, 3) == []
    assert "## Prune against its control" not in render(base + prune + ctl[:1], 3)
    assert round_controls(base + prune + _seeds(51, [0.038, 0.039], ver=3, init_from="r3", lr=0.0003), 3) == []
    assert round_controls(base + prune + _seeds(61, [0.038, 0.039], ver=3, init_from="r2"), 3) == []
    assert round_controls(base + prune + ctl, 2) == []
    assert round_controls(base + ctl + _seeds(71, [0.036, 0.037], ver=3, init_from="r3", width=16), 3) == []
    # Results are worker-written data: an odd sparsity or a parent that is no run of the version is left out.
    bad = (_seeds(81, [0.04, 0.05], ver=3, init_from="r3", sparsity="| x |") + _seeds(84, [0.04, 0.05], ver=3, init_from="gone")
           + _seeds(87, [0.04, 0.05], ver=3, init_from="gone", sparsity=0.3))
    assert [x["sparsity"] for x in round_controls(base + prune + ctl + bad, 3)] == [0.3]


def test_a_prune_round_is_set_against_its_control_over_the_common_parents_of_a_recipe():
    """Recipe-wide: per parent that has both rounds, prune mean minus control mean (each parent counts
    once); 'adds something' only above 2 standard errors of the mean difference (rule of i6 to i8)."""
    base = _seeds(1, [0.030, 0.032, 0.037], ver=3)                                        # r1, r2, r3
    prune = (_seeds(11, [0.0400, 0.0402, 0.0404], ver=3, init_from="r3", sparsity=0.3)     # r3: mean 0.0402
             + [_run(14, 0.0344, 12, ver=3, init_from="r2", sparsity=0.3), _run(15, 0.0318, 12, ver=3, init_from="r1", sparsity=0.3)])
    ctl = (_seeds(21, [0.0380, 0.0384], ver=3, init_from="r3")                             # r3: mean 0.0382
           + [_run(24, 0.0322, 12, ver=3, init_from="r2"), _run(25, 0.0300, 12, ver=3, init_from="r1")])
    (q,) = round_pairs(base + prune + ctl, 3)
    assert [x["parent"]["id"] for x in q["parents"]] == ["r3", "r2", "r1"] and q["sparsity"] == 0.3 and q["tier"] == "nano"
    assert all(math.isclose(x["diff"], want, abs_tol=1e-12) for x, want in zip(q["parents"], [0.0020, 0.0022, 0.0018], strict=True))
    assert math.isclose(q["mean_diff"], 0.0020) and math.isclose(q["se"], 0.0002 / math.sqrt(3)) and q["adds"]
    # It is the difference of the two rounds' gains: the parents' own scores cancel.
    by = {g["sparsity"]: g for g in second_rounds(base + prune + ctl, 3)}
    assert math.isclose(q["mean_diff"], by[0.3]["mean_gain"] - by[None]["mean_gain"])
    text = render(base + prune + ctl, 3)
    assert ("| nano | trained directly | prune 0.3 minus finetune only | **3 common parents** | | | | **+0.0020** "
            "(se 0.0001; the pruning adds something: yes) |") in text
    # Only common parents count: with the control on r3 and r2 alone, r1's prune is left out.
    (q2,) = round_pairs(base + prune + ctl[:3], 3)
    assert [x["parent"]["id"] for x in q2["parents"]] == ["r3", "r2"] and "**2 common parents**" in render(base + prune + ctl[:3], 3)
    # Differences that scatter around zero add nothing shown, whatever their mean's sign.
    flat = [_run(31, 0.0390, 12, ver=3, init_from="r3", sparsity=0.5), _run(32, 0.0318, 12, ver=3, init_from="r2", sparsity=0.5),
            _run(33, 0.0306, 12, ver=3, init_from="r1", sparsity=0.5)]
    by = {x["sparsity"]: x for x in round_pairs(base + prune + ctl + flat, 3)}
    assert by[0.3]["adds"] and not by[0.5]["adds"] and by[0.5]["mean_diff"] > 0
    # No row without a control round, with one common parent, with a control of other training
    # settings, or in another version; and the board then has no such row.
    assert round_pairs(base + prune, 3) == [] and round_pairs(base + prune + ctl, 2) == []
    assert "minus finetune only |" not in render(base + prune, 3)
    one = _seeds(41, [0.0380, 0.0384], ver=3, init_from="r3") + [_run(44, 0.0322, 12, ver=3, init_from="r9")]
    assert round_pairs(base + prune + one, 3) == []
    other = [_run(51, 0.0382, 12, ver=3, init_from="r3", lr=0.0003), _run(52, 0.0322, 12, ver=3, init_from="r2", lr=0.0003)]
    assert round_pairs(base + prune + other, 3) == []


def test_the_board_tabulates_the_runs_since_a_time_by_tier_and_origin():
    """What the planner counted by hand each cycle: per tier and job origin, how many finished runs,
    their mean and best score, and how many single runs are above the tier holder's value."""
    old = _seeds(1, [0.030, 0.032, 0.037], ver=3)                                   # r1..r3: the nano holder, 0.033
    new = [_run(10, 0.040, 21, ver=3, d_model=32, origin="planner"), _run(11, 0.020, 22, ver=3, d_model=32, origin="planner"),
           _run(12, 0.050, 23, ver=3, d_model=48, origin="worker"),
           _run(13, 0.010, 24, ver=3, d_model=48, origin="| x |"), _run(14, 0.012, 25, ver=3, d_model=64),
           _run(15, 0.020, 26, ver=3, tier="mid", origin="worker"),
           # not counted: another version, failed, measured, NaN, a naive time
           _run(16, 0.9, 27, ver=2, origin="worker"), {**_run(17, 0.9, 28, ver=3, origin="worker"), "status": "error"},
           {**_run(18, 0.9, 29, ver=3, origin="worker"), "status": "measured"},
           {**_run(20, 0.9, 31, ver=3, origin="worker"), "score": float("nan")},
           {**_run(23, 0.9, 34, ver=3, d_model=96, origin="worker"), "finished": "2026-11-27T00:23:00"}]
    res = old + new
    since = parse_since("2026-11-27T00:05:00+00:00")
    held = promoted(res, 3)
    assert math.isclose(held["nano"]["value"], 0.033) and "mid" not in held
    # A score that is text or a bool is no score here, and a tier that is not one of the three is no tier.
    junk = [{**_run(19, 0.9, 30, ver=3, origin="worker"), "score": "0.9"}, {**_run(21, 0.9, 32, ver=3, origin="worker"), "score": True},
            {**_run(22, 0.9, 33, ver=3, origin="worker"), "tier": "| huge |"}, {**_run(24, 0.9, 35, ver=3), "job": "worker"}]
    junk[3]["tier"] = ["nano"]
    rows = since_table(res + junk, 3, since, held)
    assert [(x["tier"], x["origin"], x["n"], x["above"]) for x in rows] == [
        ("nano", "planner", 2, 1), ("nano", "worker", 1, 1), ("nano", "other", 2, 0), ("mid", "worker", 1, None)]
    assert math.isclose(rows[0]["mean"], 0.030) and rows[0]["best"] == 0.040 and math.isclose(rows[2]["mean"], 0.011)
    assert since_table(res, 3, parse_since("2026-11-28T00:00:00+00:00"), held) == []
    assert since_table(res, 3, since, held) == rows
    assert since_table(res, 3, since) == [{**x, "above": None, "holder_value": None} for x in rows]   # no holders known
    text = render(res, 3, since=since)
    assert "## Finished runs since 2026-11-27T00:05+00:00" in text
    assert text.index("## Finished runs since") < text.index("## Champions")
    assert "| nano | planner | 2 | +0.0300 | +0.0400 | +0.0330 | 1 |" in text
    assert "| mid | worker | 1 | +0.0200 | +0.0200 | - | - |" in text
    assert "| x |" not in text.split("## Champions")[0]            # an odd origin is 'other', never printed
    # Only with --since, and nothing else on the board moves.
    plain = render(res, 3)
    assert "## Finished runs since" not in plain
    assert text.split("## Champions")[1] == plain.split("## Champions")[1]
    assert promoted(res, 3) == held                              # reading the table moved no holder


def test_a_result_whose_score_is_not_a_number_is_left_out_everywhere_and_nothing_raises(tmp_path):
    """Results are worker-written files and the worker's own proposals read every one of them through
    ``champions`` and ``promoted``: until 2026-12-03 a single result with a text score raised TypeError
    there, which would have stopped every proposal on every machine (and a bool counted as 1.0)."""
    import json

    from forecast.loop.leaderboard import _score, ensembles, load_results, measurements

    since = parse_since("2026-11-27T00:00:00+00:00")
    good = (_seeds(1, [0.030, 0.032, 0.037], ver=3) + _seeds(4, [0.050, 0.052, 0.054], ver=3, d_model=32)
            + _seeds(7, [0.020, 0.021, 0.022], ver=3, tier="mid")
            + _seeds(10, [0.040, 0.041], ver=3, init_from="r3", sparsity=0.3)
            + _seeds(12, [0.058, 0.059], ver=3, d_model=32, init_from="r6", sparsity=0.3))
    scores = ["0.9", "nan", True, False, [0.9], {"v": 0.9}, None, 10 ** 400, float("inf"), float("-inf"), float("nan")]
    junk = [{**_run(30 + k, 0.9, 40 + k, ver=3, d_model=32), "score": s} for k, s in enumerate(scores)]
    junk.append({k: v for k, v in _run(50, 0.9, 60, ver=3).items() if k != "score"})          # no score at all
    junk += [{**_run(52 + k, 0.9, 62 + k, ver=3, init_from="r3", sparsity=0.3), "score": s} for k, s in enumerate(scores[:3])]
    assert all(_score(r) is None for r in junk) and _score(good[0]) == 0.030 and _score("x") is None
    for mixed in (good + junk, junk + good):
        assert {t: r["id"] for t, r in champions(mixed, 3).items()} == {"nano": "r13", "mid": "r9"}
        assert champions(mixed) == champions(good)
        for f in (configurations, lineage_values, promoted, second_rounds, round_recipes, round_controls, round_pairs,
                  measurements, ensembles):
            assert f(mixed, 3) == f(good, 3), f.__name__
        assert configurations(mixed, 3, min_seeds=1) == configurations(good, 3, min_seeds=1)
        assert since_table(mixed, 3, since, promoted(mixed, 3)) == since_table(good, 3, since, promoted(good, 3))
    # A tier that is not a name (it need not even be hashable) is no tier: no champion, no holder. Its
    # run stays a configuration of its own that no tier's table lists, as before.
    odd = [{**_run(51, 0.9, 61 + k, ver=3), "tier": ["nano"]} for k in range(3)]
    assert champions(good + odd, 3) == champions(good, 3) and promoted(good + odd, 3) == promoted(good, 3)
    assert champions(junk, 3) == {} and promoted(junk, 3) == {} and configurations(junk, 3, min_seeds=1) == []
    # The board: such a file is still a result on record (the head line counts files), and it is on no
    # table. Below the head the text is the board without it.
    text, clean = render(good + junk, 3, since=since), render(good, 3, since=since)
    assert text.split("## Finished runs since", 1)[1] == clean.split("## Finished runs since", 1)[1]
    assert not any(f"| {r['id']} |" in text for r in junk)
    # A result file that holds something other than an object is not a result.
    (tmp_path / "results").mkdir()
    for name, body in (("a.json", good[0]), ("b.json", [good[1]]), ("c.json", "text"), ("d.json", 7), ("e.json", None)):
        (tmp_path / "results" / name).write_text(json.dumps(body))
    (tmp_path / "results" / "f.json").write_text("{not json")
    assert load_results(tmp_path) == [good[0]]
