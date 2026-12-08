"""T30 step 2: the learned crop re-ranker and the personal adapter (no models needed).

Safety: whatever the learned score or the adapter say, the hard constraints hold and every warning
is a geometric test of the crop that is returned."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from shotsieve.models import patch_features as pf
from shotsieve.pipeline import crop_geom as g
from shotsieve.pipeline import crop_personal as cp
from shotsieve.pipeline import crop_rerank as rr
from shotsieve.pipeline import crop_score as cs
from shotsieve.pipeline.cache import Cache
from shotsieve.pipeline.crop_score import Scene, Subject

FW, FH = 6000, 4000
GH, GW = 24, 32


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOTSIEVE_DATA_DIR", str(tmp_path / "appdata"))
    saved = (rr.ENABLED, rr._model, dict(rr.PEN))
    yield
    rr.ENABLED, rr._model = saved[0], saved[1]
    rr.PEN.clear()
    rr.PEN.update(saved[2])


def _scene(with_tokens=True, strangers=False, halo=True):
    sub = Subject("a1", "animal", (0.40, 0.30, 0.60, 0.70))
    if halo:
        m = np.zeros((GH, GW), bool)
        m[7:17, 12:20] = True
        sub.halo = pf.pack_mask(m)
    ev = [sub]
    if strangers:
        ev.append(Subject("p9", "person", (0.05, 0.2, 0.2, 0.9)))
    z = None
    if with_tokens:
        rng = np.random.default_rng(3)
        z = rng.normal(size=(GH, GW, rr.DIM)).astype(np.float16)
        z[7:17, 12:20] += 2.0
    return Scene([sub], ev, FW, FH, np.random.default_rng(1).random((GH, GW)), ztokens=z), sub


def _random_model(alpha=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = len(rr.NAMES)
    return rr.Model(
        rng.normal(size=n), np.zeros(n), np.ones(n), alpha,
        rng.normal(size=(384, rr.DIM)).astype(np.float32), "test",
    )  # fmt: skip


def test_shipped_model_is_small_loads_and_matches_the_feature_list():
    assert rr.WEIGHTS_FILE.stat().st_size < 1_000_000
    m = rr.load()
    assert m is not None and len(m.w) == len(rr.NAMES) == rr.N_TERMS + rr.N_GEOM + rr.N_EMB
    assert m.proj.shape == (384, rr.DIM) and 0.0 <= m.alpha <= 1.0
    z = np.load(rr.WEIGHTS_FILE, allow_pickle=False)
    assert list(z["names"]) == list(rr.NAMES)  # the file and the code agree on the order
    assert rr.load("/nonexistent/file.npz") is None


def test_token_integral_features_equal_a_direct_mean():
    sc, _ = _scene()
    ctx = rr.TokenCtx(sc.ztokens, sc)
    x0, y0, x1, y1 = (np.array([v]) for v in (0.25, 0.20, 0.75, 0.80))
    e = ctx.features(x0, y0, x1, y1)
    assert e.shape == (1, rr.N_EMB)
    z = np.asarray(sc.ztokens, np.float64)
    j0, j1 = int(np.floor(0.25 * GW + 0.5)), int(np.ceil(0.75 * GW - 0.5))
    i0, i1 = int(np.floor(0.20 * GH + 0.5)), int(np.ceil(0.80 * GH - 0.5))
    assert np.allclose(e[0, 4:], z[i0:i1, j0:j1].mean((0, 1)), atol=1e-9)


def test_missing_tokens_give_neutral_embedding_features():
    sc, _ = _scene(with_tokens=False)
    m = _random_model()
    m.mu[-rr.N_EMB :] = 0.7
    x0, y0, x1, y1 = (np.array([v]) for v in (0.2, 0.2, 0.8, 0.8))
    t = sc.terms(x0, y0, x1, y1)
    x = rr.features(sc, rr.TokenCtx(None, sc), x0, y0, x1, y1, t, m)
    assert np.allclose(((x - m.mu) / m.sd)[0, -rr.N_EMB :], 0.0)  # standardises to zero


def _check_candidates(sc, res):
    """Hard constraints and flags of every returned candidate, recomputed from its rect."""
    for c in res.candidates:
        r = c.rect
        a = np.array
        cut = sc.halo_cut(r.x0, r.y0, r.x1, r.y1) or sc.peak_cut(r.x0, r.y0, r.x1, r.y1)
        t = sc.terms(a([r.x0]), a([r.y0]), a([r.x1]), a([r.y1]))
        cut = cut or t["ecut_flag"][0] > 0
        assert ("subject_may_be_cut" in c.warnings) == bool(cut)
        assert ("unselected_person_cut" in c.warnings) == bool(
            sc.strangers and t["strangers"][0] < 1
        )


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("ratio", ["4:5", "16:9", "1:1"])
def test_learned_score_never_adds_or_removes_a_warning_nor_breaks_constraints(seed, ratio):
    sc, sub = _scene(strangers=True)
    rr.ENABLED = True
    rr._model = _random_model(alpha=1.0, seed=seed)  # a nonsense model with all the say
    rr.PEN.update(strangers=0.0, halo=0.0, cut=0.0, ecut=0.0)  # and no penalties
    sc.adapter = cp.Adapter(np.random.default_rng(seed).normal(size=cp.NF) * 5, 500,
                            rr._model.mu[: cp.NF], rr._model.sd[: cp.NF])  # fmt: skip
    calls = []
    orig = rr.rescore
    rr.rescore = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        res = cs.suggest(sc, g.parse_ratio(ratio), 3)
    finally:
        rr.rescore = orig
    assert calls and res.candidates  # the learned path really ran
    _check_candidates(sc, res)
    # the subject box is always inside: the hard constraint is applied before the learned score
    for c in res.candidates:
        r = c.rect
        b = cs.grown(sub.box, 0.03)
        iw = min(r.x1, b[2]) - max(r.x0, b[0])
        ih = min(r.y1, b[3]) - max(r.y0, b[1])
        assert iw * ih / ((b[2] - b[0]) * (b[3] - b[1])) >= cs.CONTAIN_NONFACE - 1e-3
    # same rect scored with and without the re-ranker carries the same warnings
    rr.ENABLED = False
    plain = cs.suggest(sc, g.parse_ratio(ratio), 3)
    _check_candidates(sc, plain)


def test_reranker_only_orders_feasible_candidates_and_is_skipped_without_selection_or_in_crowds():
    sc, _ = _scene()
    rr.ENABLED = True
    assert rr.active() is not None
    empty = Scene([], [], FW, FH, None, ztokens=sc.ztokens)
    res = cs.suggest(empty, g.parse_ratio("4:5"), 3)
    assert res.candidates and all(c.feat is None for c in res.candidates)
    crowd, _ = _scene(strangers=True)
    crowd.crowd = True
    called = []
    orig = rr.rescore
    rr.rescore = lambda *a, **k: called.append(1) or orig(*a, **k)
    try:
        cs.suggest(crowd, g.parse_ratio("4:5"), 3)
    finally:
        rr.rescore = orig
    assert not called


def test_disabled_reranker_is_deterministic_and_leaves_no_features():
    sc, _ = _scene()
    rr.ENABLED = False
    a = cs.suggest(sc, g.parse_ratio("4:5"), 3)
    b = cs.suggest(sc, g.parse_ratio("4:5"), 3)
    assert [c.rect for c in a.candidates] == [c.rect for c in b.candidates]  # deterministic
    assert all(c.feat is None for c in a.candidates)


# ---- personal adapter -----------------------------------------------------------------------


def _adapter(n=0):
    m = rr.load()
    return cp.Adapter(None, n, m.mu[: cp.NF], m.sd[: cp.NF])


def test_adapter_has_no_effect_before_30_events_and_its_effect_is_capped():
    a = _adapter(29)
    a.w[:] = 50.0  # even a huge vector does nothing below the threshold
    x = np.random.default_rng(0).normal(size=(5, cp.NF))
    assert not a.active() and np.all(a.bonus(x) == 0.0)
    a.n = 30
    assert a.active() and a.strength() == pytest.approx(1 / cp.RAMP)
    a.n = 10_000
    assert a.strength() == 1.0
    assert np.all(np.abs(a.bonus(x)) <= cp.CAP + 1e-12)


def test_adapter_learns_a_preference_and_persists_it(tmp_path):
    path = tmp_path / "taste.json"
    j = rr.NAMES.index("thirds")
    rng = np.random.default_rng(5)
    m = rr.load()
    for _ in range(120):
        shown = m.mu[: cp.NF] + rng.normal(size=(3, cp.NF)) * m.sd[: cp.NF]
        taken = int(np.argmax(shown[:, j]))  # this user always takes the best "thirds" one
        assert cp.learn(shown.tolist(), taken, None, "accept", path)
    a = cp.load(path)
    assert a.n == 120 and a.active() and a.strength() == 1.0
    assert a.w[j] > 0.2 and a.w[j] == a.w.max()
    shown = m.mu[: cp.NF] + rng.normal(size=(40, cp.NF)) * m.sd[: cp.NF]
    bonus = a.bonus(shown)
    assert np.corrcoef(bonus, shown[:, j])[0, 1] > 0.5 and np.abs(bonus).max() <= cp.CAP
    st = cp.status(path)
    assert st["events"] == 120 and st["active"]
    cp.reset(path)
    assert cp.status(path)["events"] == 0 and not path.exists()


def test_adapter_adjust_and_reject_events_and_bad_input(tmp_path):
    path = tmp_path / "t.json"
    m = rr.load()
    rng = np.random.default_rng(1)
    shown = (m.mu[: cp.NF] + rng.normal(size=(3, cp.NF)) * m.sd[: cp.NF]).tolist()
    pos = (m.mu[: cp.NF] + rng.normal(size=cp.NF) * m.sd[: cp.NF]).tolist()
    assert cp.learn(shown, 1, pos, "adjust", path)
    assert cp.learn(shown, 2, None, "reject", path)
    assert not cp.learn(shown, None, None, "reject", path)  # reject of "all": nothing to learn
    assert not cp.learn([[1.0, 2.0]], 0, None, "accept", path)  # wrong width
    assert not cp.learn([], 0, None, "accept", path)
    assert cp.load(path).n == 2
    (tmp_path / "bad.json").write_text("{not json")
    assert cp.load(tmp_path / "bad.json").n == 0


def test_adapter_adds_a_bonus_to_the_blend_but_flags_stay_geometric():
    sc, _ = _scene()
    rr.ENABLED = True
    m = rr.load()
    ad = cp.Adapter(np.ones(cp.NF) * 3, 500, m.mu[: cp.NF], m.sd[: cp.NF])
    sc.adapter = ad
    res = cs.suggest(sc, g.parse_ratio("4:5"), 3)
    _check_candidates(sc, res)


def test_events_are_learned_from_the_shoots_history(tmp_path, monkeypatch):
    """suggest -> remembered features -> Apply / Reject update the shared adapter file."""
    from shotsieve.pipeline import crop as pcrop

    c = Cache.for_folder(tmp_path)
    m = rr.load()
    rng = np.random.default_rng(2)
    feats = (m.mu[: cp.NF] + rng.normal(size=(3, cp.NF)) * m.sd[: cp.NF]).round(4).tolist()
    c.put_crop_feats(7, "4:5", {"feats": feats, "args": {}})
    assert c.last_crop_feats(7)["ratio"] == "4:5"
    pcrop._learn(tmp_path, c, 7, "x.jpg", None, "accept", "4:5", 0)
    assert cp.load().n == 1
    pcrop._learn(tmp_path, c, 7, "x.jpg", None, "accept", "3:2", 0)  # other ratio: not the same set
    assert cp.load().n == 1
    pcrop.reject(c, 7, 2)  # logs the event and learns
    assert cp.load().n == 2
    assert [e["action"] for e in c.crop_events(7)] == ["reject"]
    c.close()


def test_crop_tokens_cache_roundtrip_and_version(tmp_path):
    c = Cache.for_folder(tmp_path)
    z = np.random.default_rng(0).normal(size=(24, 32, rr.DIM)).astype(np.float16)
    c.put_crop_tokens("a.jpg", "fp1", "v1", z)
    assert np.array_equal(c.get_crop_tokens("a.jpg", "fp1", "v1"), z)
    assert c.get_crop_tokens("a.jpg", "fp2", "v1") is None  # the file changed
    assert c.get_crop_tokens("a.jpg", "fp1", "v2") is None  # another projection
    c.close()


def test_cli_status_and_reset(capsys):
    from shotsieve.cli_crop import cmd_crop_taste

    m = rr.load()
    shown = (m.mu[: cp.NF] + np.zeros((3, cp.NF))).tolist()
    cp.learn(shown, 0, None, "accept")
    assert cmd_crop_taste(argparse.Namespace(reset=False, json=True)) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["events"] == 1 and not st["active"]
    assert cmd_crop_taste(argparse.Namespace(reset=True, json=False)) == 0
    assert cp.status()["events"] == 0
