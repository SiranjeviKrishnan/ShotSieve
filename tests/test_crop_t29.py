"""T29 steps B and C on synthetic scenes (no models): enclosing persons, crowds, stranger-free
alternatives, saliency peak cut flag, composition alternatives, horizon / symmetry / balance /
lead terms, symmetry measure and horizon side."""

from __future__ import annotations

import numpy as np
import pytest

from shotsieve.models import patch_features as pf
from shotsieve.pipeline import crop as pcrop
from shotsieve.pipeline import crop_geom as g
from shotsieve.pipeline import crop_score as cs
from shotsieve.pipeline.crop_score import Scene, Subject

FW, FH = 6000, 4000


def person(sid, x0, y0, x1, y1, **kw):
    return Subject(sid, "person", (x0, y0, x1, y1), **kw)


def face(sid, cx, cy, w=0.05):
    h = w * FW / FH
    return Subject(sid, "face", (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


def suggest(sc, ratio="16:9", n=3):
    return cs.suggest(sc, g.parse_ratio(ratio), n)


@pytest.fixture(autouse=True)
def _restore_weights():
    from shotsieve.pipeline import crop_rerank

    saved = dict(cs.T29_WEIGHTS)
    enabled = crop_rerank.ENABLED
    crop_rerank.ENABLED = False  # these tests are about the hand-made scorer (T30: own tests)
    yield
    crop_rerank.ENABLED = enabled
    cs.T29_WEIGHTS.clear()
    cs.T29_WEIGHTS.update(saved)


def test_cutting_a_person_that_encloses_the_selection_is_flagged_as_a_subject_cut():
    # group_04 16:9: the click selected a small nested detection; the real person (unselected)
    # is the big box around it. A crop edge through that person must carry `subject_may_be_cut`.
    inner = person("p1", 0.40, 0.40, 0.46, 0.58, select_mode="person")
    outer = person("p2", 0.30, 0.10, 0.62, 0.80)
    sc = Scene([inner], [inner, outer], FW, FH)
    assert outer in sc.enclosing
    rect_cut = (0.0, 0.2, 1.0, 0.2 + 0.5625 * FW / FH * 1.0)  # 16:9 band that slices `outer`
    t = sc.terms(*(np.array([v]) for v in rect_cut))
    assert t["ecut"][0] == 1.0 and t["strangers"][0] < 1.0
    res = suggest(sc, "16:9")
    for c in res.candidates:
        inside = (min(c.rect.y1, 0.80) - max(c.rect.y0, 0.10)) / 0.70
        whole = inside >= 0.90 and c.rect.x0 <= 0.30 and c.rect.x1 >= 0.62  # T30: flag below 90 %
        assert whole or "subject_may_be_cut" in c.warnings


def test_a_bystander_is_not_an_enclosing_person():
    sel = person("p1", 0.40, 0.30, 0.55, 0.80, select_mode="person")
    other = person("p2", 0.70, 0.30, 0.85, 0.80)
    sc = Scene([sel], [sel, other], FW, FH)
    assert sc.enclosing == []


def test_crowd_mode_makes_cutting_strangers_cost_more():
    sel = face("f1", 0.50, 0.40)
    crowd = [person(f"c{i}", 0.05 + 0.1 * i, 0.55, 0.12 + 0.1 * i, 0.95) for i in range(5)]
    sc = Scene([sel], [sel, *crowd], FW, FH)
    assert sc.crowd
    solo = Scene([sel], [sel, crowd[0]], FW, FH)
    assert not solo.crowd
    cs.CROWD_STRANGER_W = 4.0
    try:
        w = cs.current_weights()
        t_cut = {k: np.array([1.0]) for k in w}
        t_cut["strangers"] = np.array([0.5])
        t_ok = {k: np.array([1.0]) for k in w}
        drop_crowd = sc.total(t_ok)[0] - sc.total(t_cut)[0]
        drop_solo = solo.total(t_ok)[0] - solo.total(t_cut)[0]
        assert drop_crowd > 2.5 * drop_solo
    finally:
        cs.CROWD_STRANGER_W = 1.0


def test_stranger_free_alternative_is_flagged_and_offered():
    sel = face("f1", 0.50, 0.30)
    # strangers across the lower edge band: a crop low enough would cut one
    bys = [person("b1", 0.10, 0.60, 0.20, 0.90), person("b2", 0.80, 0.60, 0.90, 0.90)]
    sc = Scene([sel], [sel, *bys], FW, FH)
    res = suggest(sc, "1:1")
    assert any(c.terms["ncut"] == 0 for c in res.candidates) or all(
        "stranger_free_alternative" not in c.warnings for c in res.candidates
    )
    for c in res.candidates:
        if "unselected_person_cut" in c.warnings:
            assert "stranger_free_alternative" in c.warnings


def test_peak_holding_the_selection_flags_a_cut_peak():
    f = face("f1", 0.60, 0.40, w=0.2)
    peak = (0.10, 0.10, 0.90, 0.95)
    sc = Scene([f], [f], FW, FH, peak=peak)
    assert sc.peak_has_sel
    assert sc.peak_cut(0.3, 0.0, 1.0, 0.78)  # 4:5-ish crop slicing the object
    assert not sc.peak_cut(0.0, 0.0, 1.0, 1.0)
    other = Scene([face("f2", 0.05, 0.05, w=0.05)], [], FW, FH, peak=peak)
    assert not other.peak_has_sel and not other.peak_cut(0.3, 0.0, 1.0, 0.78)


def test_alternatives_keep_the_best_first_in_every_mode():
    f = face("f1", 0.50, 0.40, w=0.08)
    sc = Scene([f], [f], FW, FH)
    base = suggest(sc, "4:5")
    for mode in ("iou", "type", "size", "both"):
        cs.COMP_MODE = mode
        try:
            res = suggest(sc, "4:5")
        finally:
            cs.COMP_MODE = "iou"
        assert len(res.candidates) >= 2
        assert res.candidates[0].rect.iou(base.candidates[0].rect) > 0.95
        assert res.candidates[0].score >= max(c.score for c in res.candidates[1:]) - 1e-9


def test_comp_types_split_thirds_centred_other():
    f = face("f1", 0.5, 0.5, w=0.05)
    sc = Scene([f], [f], FW, FH)
    x0 = np.array([0.0, 0.25, 0.1])
    y0 = np.array([0.0, 0.0, 0.0])
    x1 = x0 + 0.5
    y1 = y0 + 1.0
    ty = cs._comp_type(sc, x0, y0, x1, y1)
    assert ty[1] == 1  # the face sits in the middle of the second crop
    assert ty[0] != 1


# ---- step C terms -------------------------------------------------------------------------


def test_horizon_on_a_third_scores_higher_and_follows_the_texture_side():
    sc = Scene([], [], FW, FH, horizon=(0.5, 0.0), horizon_pref=1 / 3)
    x0 = y0 = np.array([0.0, 0.0])
    x1 = np.array([1.0, 1.0])
    y1 = np.array([1.0, 1.0])
    # two crops, horizon at 1/3 and at 2/3 of the crop height
    y0 = np.array([0.5 - 1 / 3 * 0.8, 0.5 - 2 / 3 * 0.8])
    y1 = y0 + 0.8
    t = sc.terms(x0, y0, x1, y1)
    assert t["hthirds"][0] > 0.95 > t["hthirds"][1] > 0.5  # ground textured: 1/3 preferred
    sc2 = Scene([], [], FW, FH, horizon=(0.5, 0.0), horizon_pref=2 / 3)
    t2 = sc2.terms(x0, y0, x1, y1)
    assert t2["hthirds"][1] > t2["hthirds"][0]
    none = Scene([], [], FW, FH).terms(x0, y0, x1, y1)
    assert np.all(none["hthirds"] == 1.0)


def test_symmetry_term_prefers_a_crop_centred_on_the_axis():
    sc = Scene([], [], FW, FH, symmetry=(0.8, 0.5))
    assert sc.sym_on
    x0 = np.array([0.25, 0.0])
    x1 = np.array([0.75, 0.5])
    y0 = np.zeros(2)
    y1 = np.ones(2)
    t = sc.terms(x0, y0, x1, y1)
    assert t["sym"][0] > 0.99 and t["sym"][1] < 0.01
    assert not Scene([], [], FW, FH, symmetry=(0.1, 0.5)).sym_on
    assert not Scene([], [], FW, FH).sym_on


def test_symmetric_scene_moves_the_weight_to_the_centre_line():
    a = face("f1", 0.5, 0.5)
    plain = Scene([a], [a], FW, FH)
    sym = Scene([a], [a], FW, FH, symmetry=(0.9, 0.5))
    x0, y0 = np.array([0.25]), np.array([0.2])
    x1, y1 = x0 + 0.5, y0 + 0.5 * FW / FH * 0.8
    assert sym.terms(x0, y0, x1, y1)["thirds"][0] >= plain.terms(x0, y0, x1, y1)["thirds"][0]


def test_balance_prefers_the_crop_that_centres_the_saliency():
    sal = np.zeros((20, 30), np.float32)
    sal[8:12, 20:26] = 1.0  # one blob right of the middle (x ~ 0.77)
    sc = Scene([], [], FW, FH, saliency=sal)
    y0, y1 = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    x0 = np.array([0.55, 0.0])  # crop A: blob in the middle; crop B: blob far right
    x1 = np.array([1.0, 0.9])
    t = sc.terms(x0, y0, x1, y1)
    assert t["balance"][0] > t["balance"][1]
    assert np.all((t["balance"] >= 0) & (t["balance"] <= 1))


def test_lead_room_for_an_animal_looking_right():
    sal = np.zeros((20, 30), np.float32)
    sal[8:12, 17:25] = 1.0  # the head end (right of the box centre) is the salient part
    animal = Subject("a1", "animal", (0.40, 0.35, 0.80, 0.65))
    sc = Scene([animal], [animal], FW, FH, saliency=sal)
    assert sc.lead2 is not None and sc.lead2[0] == 1
    y0, y1 = np.array([0.1, 0.1]), np.array([0.9, 0.9])
    x0 = np.array([0.2, 0.30])
    x1 = np.array([0.95, 0.85])  # room ahead (right) vs behind
    t = sc.terms(x0, y0, x1, y1)
    assert t["lead2"][0] in (0.5, 1.0) and t["lead2"][1] in (0.5, 1.0)
    ahead_more = np.array([0.3]), np.array([1.0])
    assert (
        sc.terms(ahead_more[0], np.array([0.0]), ahead_more[1], np.array([1.0]))["lead2"][0] == 1.0
    )
    behind_more = np.array([0.0]), np.array([0.85])
    assert (
        sc.terms(behind_more[0], np.array([0.0]), behind_more[1], np.array([1.0]))["lead2"][0]
        == 0.5
    )


def test_phi_lines_option_moves_the_preferred_line():
    try:
        cs.LINES_MODE = "phi"
        lines = cs._lines(cs._X_BASE)
        assert any(abs(p - 0.382) < 1e-3 for p, _ in lines) and any(
            abs(p - 0.618) < 1e-3 for p, _ in lines
        )
        assert not any(abs(p - 1 / 3) < 1e-3 for p, _ in lines)
        cs.LINES_MODE = "both"
        both = cs._lines(cs._X_BASE)
        assert any(abs(p - 1 / 3) < 1e-3 for p, _ in both) and any(
            abs(p - 0.382) < 1e-3 for p, _ in both
        )
    finally:
        cs.LINES_MODE = "thirds"
    assert any(abs(p - 1 / 3) < 1e-3 for p, _ in cs._lines(cs._X_BASE))


def test_weights_sum_to_one_with_and_without_new_terms():
    assert sum(cs.CROP_WEIGHTS.values()) == pytest.approx(1.0)
    cs.T29_WEIGHTS["balance"] = 0.1
    w = cs.current_weights()
    assert sum(w.values()) == pytest.approx(1.0) and w["balance"] > 0


# ---- detection side -------------------------------------------------------------------------


def _tokens(gh=16, gw=24, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(gh, gw, 32)).astype(np.float32)
    return t / np.linalg.norm(t, axis=-1, keepdims=True)


def test_symmetry_finds_the_mirror_axis_and_ignores_uniform_scenes():
    t = _tokens()
    gw = t.shape[1]
    sym = t.copy()
    sym[:, gw // 2 :] = sym[:, : gw // 2][:, ::-1]  # mirrored about the middle
    s, axis = pf.symmetry(sym)
    assert axis == pytest.approx(0.5, abs=0.03) and s > 0.5
    rnd, _ = pf.symmetry(_tokens(seed=3))
    assert rnd < 0.2
    flat = np.tile(t[:, :1], (1, gw, 1))  # similar everywhere (sky): no preferred axis
    f, _ = pf.symmetry(flat)
    assert f < 0.05
    shifted = t.copy()
    k = 14  # mirror axis off the middle: tokens 7..14 mirror 21..14... built by hand
    shifted[:, k:] = shifted[:, :k][:, ::-1][:, : gw - k]
    s2, axis2 = pf.symmetry(shifted)
    assert axis2 == pytest.approx((k - 0.5) / gw + 0.5 / gw, abs=0.06) and s2 > 0.3


def test_horizon_side_follows_the_textured_half():
    rng = np.random.default_rng(0)
    img = np.full((300, 400, 3), 128, np.uint8)
    img[150:] = (rng.random((150, 400, 3)) * 255).astype(np.uint8)  # textured ground
    assert pcrop.horizon_side(img, 0.5) == pytest.approx(1 / 3)
    img2 = np.full((300, 400, 3), 128, np.uint8)
    img2[:150] = (rng.random((150, 400, 3)) * 255).astype(np.uint8)  # textured sky
    assert pcrop.horizon_side(img2, 0.5) == pytest.approx(2 / 3)
    assert pcrop.horizon_side(np.full((300, 400, 3), 90, np.uint8), 0.5) is None


def test_point_region_pad_grows_the_box_by_patches():
    b = (0.2, 0.2, 0.4, 0.4)
    assert pf._pad_box(b, 20, 30, 0.0) == b
    p = pf._pad_box(b, 20, 30, 2.0)
    assert p[0] == pytest.approx(0.2 - 2 / 30) and p[3] == pytest.approx(0.4 + 2 / 20)
    assert pf._pad_box((0.0, 0.0, 1.0, 1.0), 20, 30, 3.0) == (0.0, 0.0, 1.0, 1.0)


def test_a_user_drawn_box_is_exact_so_enclosing_detections_and_the_peak_never_flag_it():
    box = Subject("box:1", "user", (0.80, 0.12, 0.95, 0.42))
    around = person("p9", 0.70, 0.05, 1.0, 0.95)  # a person that holds the whole box
    sc = Scene([box], [box, around], FW, FH, peak=(0.6, 0.0, 1.0, 1.0))
    assert sc.enclosing == [] and not sc.peak_has_sel
    t = sc.terms(np.array([0.75]), np.array([0.0]), np.array([1.0]), np.array([0.5]))
    assert t["ecut"][0] == 0.0
