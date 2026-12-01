import numpy as np
import pytest
import torch

from forecast.data.sources import parse_yahoo_chart
from forecast.evaluation.metrics import diebold_mariano, pinball_rows
from forecast.models.baselines import HarRV, HarScaledReturn, Unconditional
from forecast.models.patchnet import PatchNet
from forecast.serving.export import export_onnx
from forecast.training.compress import magnitude_masks, narrow, nonzero_params
from forecast.training.trainer import fit, predict

Q = [0.1, 0.25, 0.5, 0.75, 0.9]


def _data(n=600, seed=0):
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, 6, 64)).astype(np.float32)
    tab = g.standard_normal((n, 2)).astype(np.float32)
    y = np.zeros((n, 3, 2), np.float32)
    y[:, :, 1] = 0.8 * tab[:, :1] + 0.1 * g.standard_normal((n, 3))   # learnable from tab
    y[:, :, 0] = g.standard_normal((n, 3))
    return {"X": X, "tab": tab, "y": y}


def test_quantiles_are_monotone_and_shapes_match():
    m = PatchNet(6, 2, 3, 5, lookback=32, d_model=16)
    out = m(torch.randn(7, 6, 64), torch.randn(7, 2))
    assert out.shape == (7, 3, 2, 5)
    assert bool((out.diff(dim=-1) >= 0).all())


def test_training_learns_and_beats_unconditional_on_learnable_target():
    tr, va = _data(1200, 1), _data(400, 2)
    m = PatchNet(6, 2, 3, 5, lookback=32, d_model=16, n_blocks=1, dropout=0.0)
    fit(m, tr, va, {"max_epochs": 25, "lr": 3e-3, "batch_size": 128, "patience": 25}, Q, "cpu")
    base = Unconditional(Q)
    base.fit(tr)
    lm = pinball_rows(va["y"], predict(m, va["X"], va["tab"], "cpu"), Q)[..., 1].mean()
    lb = pinball_rows(va["y"], base.predict(va["X"], va["tab"]), Q)[..., 1].mean()
    assert lm < 0.6 * lb


def test_har_beats_unconditional_when_vol_is_linear_in_tab():
    tr, va = _data(1500, 3), _data(500, 4)
    u, h = Unconditional(Q), HarRV(Q)
    u.fit(tr)
    h.fit(tr)
    lu = pinball_rows(va["y"], u.predict(va["X"], va["tab"]), Q)[..., 1]
    lh = pinball_rows(va["y"], h.predict(va["X"], va["tab"]), Q)[..., 1]
    assert lh.mean() < 0.5 * lu.mean()
    stat, p = diebold_mariano(lh.mean(1), lu.mean(1), np.arange(len(lh)), lag=3)
    assert stat < 0 and p < 0.01


def test_pruning_keeps_masked_weights_at_zero_through_finetune():
    tr = _data(300, 5)
    m = PatchNet(6, 2, 3, 5, lookback=32, d_model=16)
    masks = magnitude_masks(m, 0.6)
    fit(m, tr, tr, {"max_epochs": 2, "batch_size": 64}, Q, "cpu", masks=masks)
    total = sum(p.numel() for n, p in m.named_parameters() if n in masks)
    zeros = sum(int((p == 0).sum()) for n, p in m.named_parameters() if n in masks)
    assert zeros / total > 0.58
    assert nonzero_params(m) < sum(p.numel() for p in m.parameters())


def test_onnx_export_matches_torch(tmp_path):
    m = PatchNet(6, 2, 3, 5, lookback=64, d_model=24)
    r = export_onnx(m, tmp_path / "m.onnx", 2)
    assert r["onnx_max_abs_diff"] < 1e-4 and r["onnx_bytes"] < 1_000_000


def test_yahoo_parser_adjusts_and_drops_gaps():
    payload = {"chart": {"result": [{"timestamp": [86400, 172800, 259200], "indicators": {
        "quote": [{"open": [10, None, 12], "high": [11, None, 13], "low": [9, None, 11],
                   "close": [10, None, 12], "volume": [100, None, 300]}],
        "adjclose": [{"adjclose": [5, None, 12]}]}}]}}
    df = parse_yahoo_chart("X", payload)
    assert df.height == 2
    assert df["close"].to_list() == [5.0, 12.0] and df["high"].to_list() == [5.5, 13.0]
    assert str(df["t"].dtype) == "Datetime(time_unit='us', time_zone='UTC')"


def test_inference_batch_shrinks_for_wide_models_and_forecasts_do_not_change():
    """2026-11-26: predict() used 4096 rows whatever the model, so a wide large-tier model ran out of
    VRAM in inference after training fine. The batch now follows the model's widest activation."""
    from forecast.features.build import CHANNELS, TAB
    from forecast.training.trainer import predict_batch

    def net(**kw):
        return PatchNet(len(CHANNELS), len(TAB), 3, 5, **kw)

    nano = net(lookback=128, patch=2, stride=1, d_model=32, n_blocks=3, kernel=25, ffn=2)
    assert predict_batch(nano) == 4096                      # small models keep the old batch
    c = dict(lookback=256, patch=2, stride=1, n_blocks=1, kernel=5, ffn=4)
    oom, spill = net(d_model=512, **c), net(d_model=384, **c)   # the two runs that went wrong
    for m in (oom, spill):
        b = predict_batch(m)
        assert 64 <= b < 4096
        assert b * 255 * m.cfg["d_model"] * 4 * 4 <= 2**29  # widest activation at most 0.5 GB
    assert predict_batch(oom) < predict_batch(spill)
    torch.manual_seed(0)
    x, tab = np.random.default_rng(0).standard_normal((300, len(CHANNELS), 128)).astype(np.float32), \
        np.zeros((300, len(TAB)), np.float32)
    a, b = predict(nano, x, tab, "cpu"), predict(nano, x, tab, "cpu", batch=64)
    assert a.shape == (300, 3, 2, 5) and np.allclose(a, b, atol=1e-5)


def test_har_with_time_of_day_learns_the_session_shape_and_plain_har_never_sees_the_clock():
    from forecast.models.baselines import HarRV, HarTod

    rng = np.random.default_rng(0)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]

    def make(n, lo=0.0, hi=1.0):
        tod = rng.uniform(lo, hi, n).astype(np.float32)
        tab = np.stack([rng.normal(size=n), rng.normal(size=n), tod, (2 * tod - 1) ** 2], axis=1).astype(np.float32)
        y = np.zeros((n, 2, 2), np.float32)
        y[:, :, 0] = rng.normal(size=(n, 2))
        # log-vol: linear in the HAR columns plus a U over the session, deeper at the longer horizon
        u = (2 * tod - 1) ** 2
        y[:, 0, 1] = 0.5 * tab[:, 0] - 0.2 * tab[:, 1] + 1.0 * u + 0.1 * rng.normal(size=n)
        y[:, 1, 1] = 0.3 * tab[:, 0] + 2.0 * u + 0.1 * rng.normal(size=n)
        return {"tab": tab, "y": y}

    tr, va = make(20000), make(5000)
    har, hod = HarRV(q, 2), HarTod(q, tod_col=2, n_har=2)
    har.fit(tr)
    hod.fit(tr)
    lh = pinball_rows(va["y"], har.predict(None, va["tab"]), q)[..., 1].mean()
    lt = pinball_rows(va["y"], hod.predict(None, va["tab"]), q)[..., 1].mean()
    assert lt < 0.5 * lh
    # Plain HAR reads its own two columns only: the clock columns can hold anything.
    scrambled = va["tab"].copy()
    scrambled[:, 2:] = 99.0
    np.testing.assert_array_equal(har.predict(None, va["tab"]), har.predict(None, scrambled))
    # Returns stay the unconditional quantiles in both.
    np.testing.assert_array_equal(hod.predict(None, va["tab"])[:, :, 0], har.predict(None, va["tab"])[:, :, 0])
    # A time of day never seen in training (rows only from the first half of the session) still gives a
    # finite forecast near the overall level, not zero and not an explosion.
    half = make(5000, 0.0, 0.5)
    hod2 = HarTod(q, tod_col=2, n_har=2)
    hod2.fit(half)
    late = make(200, 0.6, 1.0)
    p = hod2.predict(None, late["tab"])[:, :, 1]
    assert np.isfinite(p).all() and np.abs(p[:, 0, 2].mean() - half["y"][:, 0, 1].mean()) < 0.5


def test_a_parent_from_before_the_clock_inputs_is_refused_with_a_clear_error():
    from forecast.features.build import CHANNELS
    from forecast.loop.run_job import _same_inputs

    m = PatchNet(len(CHANNELS), 2, 3, 5, lookback=16, d_model=8, n_blocks=1, kernel=5)
    assert _same_inputs(m, 2, "old") is m
    with pytest.raises(ValueError, match="old was trained on 2 side inputs, this track has 4"):
        _same_inputs(m, 4, "old")


def test_early_stopping_inside_the_epoch_looks_more_often_on_the_same_training_path():
    """2026-11-26/27: on the 539-symbol universe an epoch is 370 to 1800 steps and 75 of 165 runs without
    a teacher kept the weights of their first epoch in every fold. ``train.evals_per_epoch`` scores the
    early-stopping slice inside the epoch too. Absent or 1, nothing changes."""
    from forecast.training.trainer import eval_steps

    assert eval_steps(1800) == eval_steps(1800, 1) == {1800}
    assert eval_steps(1800, 4) == {450, 900, 1350, 1800}
    assert eval_steps(10, 4) == {2, 5, 8, 10}
    assert eval_steps(3, 8) == {1, 2, 3} and eval_steps(1, 4) == {1}     # never more points than steps
    assert eval_steps(10, 2.0) == {5, 10}
    for junk in (0, -2, 65, 2.5, float("nan"), "4", None, True, [4]):                   # the value can come from a job file
        assert eval_steps(100, junk) == {100}, junk

    tr, es = _data(1000, 6), _data(300, 7)
    base = {"max_epochs": 3, "lr": 3e-3, "batch_size": 100, "patience": 99}

    def run(cfg, deadline=None):
        torch.manual_seed(0)
        m = PatchNet(6, 2, 3, 5, lookback=32, d_model=16, n_blocks=1, dropout=0.1)
        st = fit(m, tr, es, cfg, Q, "cpu", deadline=deadline)
        loss = float(pinball_rows(es["y"], predict(m, es["X"], es["tab"], "cpu"), Q).mean())
        return st, loss, m

    one, loss1, m1 = run(base)
    same, _, m1b = run({**base, "evals_per_epoch": 1})
    clock = ("seconds", "es_seconds")        # wall clock, the only fields that differ between two equal fits
    assert all(v >= 0 for st in (one, same) for v in (st.pop(k) for k in clock))
    assert one == same and all(torch.equal(a, b) for a, b in zip(m1.parameters(), m1b.parameters(), strict=True))
    assert one["steps"] == 30 and one["best_step"] % 10 == 0 and one["best_epoch"] == one["best_step"] / 10
    # Five looks per epoch: the same 30 steps (scoring draws no random numbers), every end-of-epoch
    # point is among the 15 looked at, so the kept weights are at least as good on the slice, and they
    # are the weights of the step the stats name.
    five, loss5, _ = run({**base, "evals_per_epoch": 5})
    assert five["steps"] == 30 and five["epochs"] == 3 and five["best_step"] % 2 == 0
    assert five["es_pinball"] <= one["es_pinball"] + 1e-9
    assert loss5 == pytest.approx(five["es_pinball"], abs=1e-6) and loss1 == pytest.approx(one["es_pinball"], abs=1e-6)
    # Patience stays a number of epochs: 1 epoch without improvement = 5 looks. A learning rate of zero
    # after the first look cannot improve, so training stops one epoch after the best point, mid-epoch.
    stuck = {**base, "max_epochs": 40, "patience": 1, "evals_per_epoch": 5, "lr": 0.0}
    st, _, _ = run(stuck)
    assert st["best_step"] == 2 and st["steps"] == 12 and st["epochs"] == 2 and st["best_epoch"] == 0.2
    st, _, _ = run({**stuck, "evals_per_epoch": 1})
    assert st["best_step"] == 10 and st["steps"] == 20 and st["epochs"] == 2
    # A deadline already passed: one step, one look, and the weights of that look are returned.
    st, _, _ = run({**base, "evals_per_epoch": 5}, deadline=1.0)
    assert st["steps"] == 1 and st["best_step"] == 1 and st["epochs"] == 1


def _hetero(n, seed, known=True):
    """Returns whose width follows the forward / trailing volatility ratio, as the real target does.
    ``known``: the ratio is forecastable from ``tab`` (else it is noise nobody can know in advance)."""
    d = _data(n, seed)
    g = np.random.default_rng(seed + 100)
    log_ratio = 0.8 * d["tab"][:, :1] if known else 0.8 * g.standard_normal((n, 1)).astype(np.float32)
    d["y"][:, :, 1] = log_ratio + 0.1 * g.standard_normal((n, 3))
    d["y"][:, :, 0] = np.exp(log_ratio) * g.standard_normal((n, 3))
    return d


def test_return_baseline_scaled_by_the_volatility_forecast_takes_the_width_and_nothing_else():
    """The scored return baseline has one width for every row, so knowing tomorrow's volatility alone
    earns "return skill". The scaled baseline must take exactly that part: clearly better where the
    width is forecastable, level where it is not, and the same volatility forecast as plain HAR."""
    def losses(tr, va):
        u, h, s = Unconditional(Q), HarRV(Q), HarScaledReturn(Q)
        for m in (u, h, s):
            m.fit(tr)
        ps = s.predict(va["X"], va["tab"])
        assert ps.shape == (len(va["tab"]), 3, 2, len(Q)) and np.isfinite(ps).all()
        assert (np.diff(ps[:, :, 0, :], axis=-1) >= 0).all()
        assert np.array_equal(ps[:, :, 1, :], h.predict(va["X"], va["tab"])[:, :, 1, :])
        lu = pinball_rows(va["y"], u.predict(va["X"], va["tab"]), Q)[..., 0]
        return lu, pinball_rows(va["y"], ps, Q)[..., 0]

    lu, ls = losses(_hetero(4000, 3), _hetero(2000, 4))
    assert ls.mean() < 0.95 * lu.mean()
    stat, p = diebold_mariano(ls.mean(1), lu.mean(1), np.arange(len(ls)), lag=3)
    assert stat < 0 and p < 0.01
    lu, ls = losses(_hetero(4000, 5, known=False), _hetero(2000, 6, known=False))   # width not forecastable
    assert abs(ls.mean() / lu.mean() - 1) < 0.01
    # Volatility forecastable but returns of one width whatever it is (cannot happen with the real
    # targets, which share the forward volatility): scaling hurts, which is why a result compares
    # against the better of the two return baselines and never against the scaled one alone.
    lu, ls = losses(_data(4000, 7), _data(2000, 8))
    assert ls.mean() > lu.mean()


def test_scaled_return_baseline_survives_a_wild_extrapolation():
    tr, va = _hetero(500, 1), _hetero(50, 2)
    s = HarScaledReturn(Q)
    s.fit(tr)
    va["tab"][0] = 1e4                                  # far outside anything seen in training
    assert np.isfinite(s.predict(va["X"], va["tab"])).all()


def test_narrow_removes_the_weakest_channels_and_leaves_an_ordinary_smaller_model(tmp_path):
    """Structured pruning (backlog 'Phone tier', part 3): unlike zeroed weights, removed channels make
    the dense file smaller. The narrowed model must be exactly a PatchNet of that width, built from the
    parent's strongest channels, and still trainable and exportable."""
    torch.manual_seed(0)
    m = PatchNet(6, 2, 3, 5, lookback=32, d_model=16, n_blocks=2, ffn=2, dropout=0.0)
    weak, weak_hidden, weak_side = [1, 6, 7, 12], [0, 5, 9, 13, 14, 22, 30, 31], [2, 3, 8, 15]
    with torch.no_grad():
        for b in m.blocks:
            b.norm.weight.copy_(torch.rand(16) + 0.5)        # channels must be told apart after slicing
            b.pw1.weight[:, weak] *= 1e-3
            b.pw2.weight[weak] *= 1e-3
            b.pw1.weight[weak_hidden] *= 1e-3
        m.embed.weight[weak] *= 1e-3
        m.head.weight[:, weak] *= 1e-3
        m.head.weight[:, [16 + c for c in weak]] *= 1e-3
        m.side.weight[weak_side] *= 1e-3
    small = narrow(m, 12)
    fresh = PatchNet(6, 2, 3, 5, lookback=32, d_model=12, n_blocks=2, ffn=2, dropout=0.0)
    assert small.cfg == fresh.cfg and small.cfg["d_model"] == 12 and m.cfg["d_model"] == 16
    assert {k: v.shape for k, v in small.state_dict().items()} == {k: v.shape for k, v in fresh.state_dict().items()}
    keep = [c for c in range(16) if c not in weak]
    hid = [h for h in range(32) if h not in weak_hidden]
    side = [c for c in range(16) if c not in weak_side]
    assert torch.equal(small.embed.weight, m.embed.weight[keep])
    assert torch.equal(small.side.weight, m.side.weight[side]) and torch.equal(small.head.bias, m.head.bias)
    assert torch.equal(small.head.weight, m.head.weight[:, keep + [16 + c for c in keep] + [32 + c for c in side]])
    for bs, bm in zip(small.blocks, m.blocks, strict=True):
        assert torch.equal(bs.dw.weight, bm.dw.weight[keep]) and torch.equal(bs.norm.weight, bm.norm.weight[keep])
        assert torch.equal(bs.pw1.weight, bm.pw1.weight[hid][:, keep]) and torch.equal(bs.pw1.bias, bm.pw1.bias[hid])
        assert torch.equal(bs.pw2.weight, bm.pw2.weight[keep][:, hid]) and torch.equal(bs.pw2.bias, bm.pw2.bias[keep])
    assert torch.equal(narrow(m, 12).head.weight, small.head.weight)          # no randomness
    x, tab = torch.randn(5, 6, 40), torch.randn(5, 2)
    out = small(x, tab)
    assert out.shape == (5, 3, 2, 5) and bool(torch.isfinite(out).all()) and bool((out.diff(dim=-1) >= 0).all())
    big, little = export_onnx(m, tmp_path / "m.onnx", 2), export_onnx(small, tmp_path / "s.onnx", 2)
    assert little["onnx_bytes"] < big["onnx_bytes"] and little["onnx_max_abs_diff"] < 1e-4
    tr = _data(300, 3)
    st = fit(small, tr, _data(100, 4), {"max_epochs": 1, "batch_size": 64}, Q, "cpu")
    assert st["steps"] > 0 and small.embed.weight.shape[0] == 12
    for bad in (16, 17, 0, -1, 8.0, True, "8", None):
        with pytest.raises(ValueError, match="width"):
            narrow(m, bad)


def test_attention_variant_keeps_the_interface_and_leaves_the_convolution_model_alone(tmp_path):
    """Backlog 'Model variants' (2026-12-01): ``heads`` swaps the blocks' depthwise convolutions for
    self-attention over the patch tokens. Same inputs, head, checkpoint and ONNX export; and a model
    without ``heads`` must be exactly the model it was: same weights drawn, same ``cfg``, same forecast."""
    from forecast.loop.run_job import load_model, save_model
    from forecast.models.patchnet import n_params, train_vram_gb
    from forecast.training.trainer import predict_batch

    kw = dict(lookback=32, patch=4, stride=2, d_model=16, n_blocks=2, kernel=9, ffn=2, dropout=0.0)
    torch.manual_seed(0)
    conv = PatchNet(6, 2, 3, 5, **kw)
    torch.manual_seed(0)
    zero = PatchNet(6, 2, 3, 5, **kw, heads=0)
    assert "heads" not in conv.cfg and conv.cfg == zero.cfg and not hasattr(conv, "pos")
    assert all(torch.equal(a, b) for a, b in zip(conv.state_dict().values(), zero.state_dict().values(), strict=True))
    assert not any(k.startswith("pos") or ".qkv." in k for k in conv.state_dict())

    torch.manual_seed(0)
    m = PatchNet(6, 2, 3, 5, **kw, heads=4).eval()
    assert m.cfg["heads"] == 4 and m.pos.shape == (1, 16, 15)
    assert not any(".dw." in k for k in m.state_dict())               # no convolution over tokens is left
    x, tab = torch.randn(7, 6, 64), torch.randn(7, 2)
    out = m(x, tab)
    assert out.shape == (7, 3, 2, 5) and bool(torch.isfinite(out).all()) and bool((out.diff(dim=-1) >= 0).all())
    # bars older than the lookback are never read, and rows of a batch do not see each other
    older = x.clone()
    older[..., :32] += 5.0
    assert torch.equal(m(older, tab), out)
    assert torch.allclose(m(x[2:3], tab[2:3]), out[2:3], atol=1e-6)
    # attention reads the whole window: the earliest bars of it reach the forecast, and so does their order
    early = x.clone()
    early[..., 32:36] += 1.0
    assert not torch.allclose(m(early, tab), out, atol=1e-5)
    # checkpoint round trip (half precision on disk, like every run) and ONNX parity
    save_model(m, tmp_path / "fold0.pt")
    back = load_model(tmp_path / "fold0.pt")
    assert back.cfg == m.cfg and torch.allclose(back.eval()(x, tab), out, atol=2e-2)
    r = export_onnx(m, tmp_path / "m.onnx", 2)
    assert r["onnx_max_abs_diff"] < 1e-4
    # what it cannot be says so
    for bad in (dict(heads=3), dict(heads=-1), dict(heads=2.5), dict(heads="4"), dict(heads=True)):
        with pytest.raises(ValueError, match="heads"):
            PatchNet(6, 2, 3, 5, **{**kw, **bad})
    with pytest.raises(ValueError, match="convolution blocks only"):
        narrow(m, 8)
    # the planning numbers know about the attention matrices
    shape = {**kw, "lookback": 256, "d_model": 64}
    assert train_vram_gb({**shape, "heads": 4}, 2048) > train_vram_gb(shape, 2048) == train_vram_gb({**shape, "heads": 0}, 2048)
    wide = PatchNet(6, 2, 3, 5, lookback=256, patch=2, stride=1, d_model=16, n_blocks=1, heads=8)
    assert predict_batch(wide) * 8 * 255 * 255 <= 2**27 and predict_batch(conv) == 4096
    assert n_params(m) > 0


def test_attention_model_learns_the_learnable_target_and_survives_pruning():
    tr, va = _data(1200, 1), _data(400, 2)
    torch.manual_seed(0)
    m = PatchNet(6, 2, 3, 5, lookback=32, d_model=16, n_blocks=1, dropout=0.0, heads=4)
    fit(m, tr, va, {"max_epochs": 25, "lr": 3e-3, "batch_size": 128, "patience": 25}, Q, "cpu")
    base = Unconditional(Q)
    base.fit(tr)
    lm = pinball_rows(va["y"], predict(m, va["X"], va["tab"], "cpu"), Q)[..., 1].mean()
    lb = pinball_rows(va["y"], base.predict(va["X"], va["tab"]), Q)[..., 1].mean()
    assert lm < 0.6 * lb
    masks = magnitude_masks(m, 0.5)
    fit(m, tr, tr, {"max_epochs": 1, "batch_size": 128}, Q, "cpu", masks=masks)
    assert nonzero_params(m) < sum(p.numel() for p in m.parameters())
    assert np.isfinite(predict(m, va["X"], va["tab"], "cpu")).all()
