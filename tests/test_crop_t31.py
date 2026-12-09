"""T31 steps 4-5: attached detected objects (player + racket) and attached part segments (statue +
plinth). Warning only: the candidate order never changes. Synthetic scenes, no models."""

from __future__ import annotations

import numpy as np
import pytest

from shotsieve.models import patch_features as pf
from shotsieve.pipeline import crop_geom as g
from shotsieve.pipeline import crop_score as cs
from shotsieve.pipeline.crop_score import Scene, Subject

FW, FH = 6000, 4000
PLAYER = (0.20, 0.15, 0.55, 0.95)
RACKET = (0.52, 0.30, 0.85, 0.55)  # overlaps the player box by 3 % of the frame width
FAR = (0.85, 0.05, 0.97, 0.15)


def _scene(extra=(), sel_kind="person"):
    p = Subject("p1", sel_kind, PLAYER)
    p.select_mode = "person"
    objs = [
        Subject(f"o{i}", "object", b, 0.8, "yolox", "tennis_racket") for i, b in enumerate(extra)
    ]
    return Scene([p], [p, *objs], FW, FH), p


def test_overlapping_object_is_attached_and_a_cut_of_it_is_flagged():
    sc, _ = _scene([RACKET])
    assert [a.sid for a in sc.attached] == ["o0"]
    assert sc.attached_cut(0.10, 0.0, 0.70, 1.0)  # the crop edge runs through the racket
    assert not sc.attached_cut(0.10, 0.0, 0.95, 1.0)  # the racket is held


def test_a_distant_object_is_not_attached():
    sc, _ = _scene([FAR])
    assert sc.attached == []
    assert not sc.attached_cut(0.0, 0.0, 0.7, 1.0)


def test_an_object_mostly_inside_the_selected_box_is_not_attached():
    sc, _ = _scene([(0.25, 0.4, 0.45, 0.6)])
    assert sc.attached == []


def test_a_touching_object_attaches_but_not_one_with_a_gap():
    touch = (PLAYER[2], 0.3, 0.8, 0.5)
    gap = (PLAYER[2] + 0.02, 0.3, 0.8, 0.5)
    assert len(_scene([touch])[0].attached) == 1
    assert _scene([gap])[0].attached == []  # ATTACH_GAP = 0 (train fit)


def test_only_held_objects_are_attached_by_default(monkeypatch):
    p = Subject("p1", "person", PLAYER, select_mode="person")
    bag = Subject("o0", "object", RACKET, 0.8, "yolox", "handbag")
    assert Scene([p], [p, bag], FW, FH).attached == []
    monkeypatch.setattr(cs, "ATTACH_LABELS", None)
    assert len(Scene([p], [p, bag], FW, FH).attached) == 1


def test_the_frame_edge_is_never_a_cut():
    sc, _ = _scene([(0.52, 0.30, 1.0, 0.55)])
    assert not sc.attached_cut(0.0, 0.0, 1.0, 1.0)


def test_attached_rule_adds_a_warning_but_never_changes_the_candidates(monkeypatch):
    sc, _ = _scene([RACKET])
    r = g.parse_ratio("4:5")
    on = cs.suggest(sc, r, 3)
    monkeypatch.setattr(cs, "ATTACH_ON", False)
    sc2, _ = _scene([RACKET])
    off = cs.suggest(sc2, r, 3)
    assert [(c.rect.as_tuple(), round(c.score, 9)) for c in on.candidates] == [
        (c.rect.as_tuple(), round(c.score, 9)) for c in off.candidates
    ]
    assert not any(c.warnings.count("subject_may_be_cut") for c in off.candidates)
    cut = [c for c in on.candidates if sc.attached_cut(*c.rect.as_tuple())]
    assert all("subject_may_be_cut" in c.warnings for c in cut)


@pytest.mark.parametrize("sel_kind", ["person", "animal"])
def test_person_and_animal_parents_attach(sel_kind):
    sc, _ = _scene([RACKET], sel_kind=sel_kind)
    assert len(sc.attached) == 1


# ---- step 5: attached part segments --------------------------------------------------------

GH, GW = 20, 28


def _grid():
    """sky / ground (background), a statue block, a plinth block right below it, a far tree."""
    rng = np.random.default_rng(1)
    kind = np.zeros((GH, GW), int)  # 0 sky
    kind[18:, :] = 1  # ground
    kind[10:14, 10:15] = 2  # statue
    kind[14:18, 9:16] = 3  # plinth
    kind[13:18, 22:26] = 4  # far tree
    kind[2:5, 3:7] = 5  # a cloud: six clusters for K = 6
    basis = np.eye(8)[:6]
    t = basis[kind] + 0.01 * rng.standard_normal((GH, GW, 8))
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    return t.astype(np.float32)


def _statue_scene(seg, kind="object"):
    box = (10 / GW, 10 / GH, 15 / GW, 14 / GH)
    s = Subject("o1", kind, box, 0.9, "yolox" if kind == "object" else "dino", "statue")
    return Scene([s], [s], FW, FH, segments=seg), s


def test_segment_map_is_deterministic_and_labels_connected_parts():
    t = _grid()
    a, b = pf.segments(t, 6), pf.segments(t, 6)
    assert a.dtype == np.uint8 and a.shape == (GH, GW) and np.array_equal(a, b)
    probes = [(11, 12), (16, 12), (0, 0), (19, 2), (15, 24), (3, 4)]
    assert len({int(a[r, c]) for r, c in probes}) == 6
    assert pf.unpack_segments(pf.pack_segments(a)).tolist() == a.tolist()


def test_plinth_is_attached_sky_is_background_tree_is_not_attached():
    seg = pf.segments(_grid(), 6)
    sc, _ = _statue_scene(seg)
    ids = [int(seg[r, c]) for r, c in ((16, 12),)]
    assert len(sc.aps) == 1
    assert sc.aps[0][seg == ids[0]].all() and sc.aps[0].sum() == (seg == ids[0]).sum()
    assert sc.aps_cut(0.0, 0.0, 1.0, 16 / GH + 0.01) is True  # two plinth rows outside (14 patches)
    assert sc.aps_cut(0.0, 0.0, 1.0, 17 / GH + 0.01) is False  # one row: 7 < APS_MIN_OUT
    assert sc.aps_cut(0.0, 0.0, 1.0, 18 / GH + 0.01) is False  # plinth held
    assert not sc.aps_cut(0.0, 0.0, 1.0, 1.0)  # the frame edge is never a cut


def test_faces_and_user_boxes_have_no_attached_segments():
    seg = pf.segments(_grid(), 6)
    for kind in ("face", "user"):
        sc, _ = _statue_scene(seg, kind=kind)
        assert sc.aps == []


def test_a_statue_detected_as_person_gets_its_plinth_with_the_person_thresholds():
    """T31 follow-up (user cap 45 %): object_03 16:9, a statue detected as `person`; the plinth
    segment (small, directly below, gap 2) is attached; a cut needs >= APS_PERSON_MIN_OUT
    patches."""
    seg = pf.segments(_grid(), 6)
    sc, _ = _statue_scene(seg, kind="person")
    assert len(sc.aps) == 1 and sc.aps[0][14:18, 9:16].any()
    assert sc.aps_cut(0.0, 0.0, 1.0, 15 / GH + 0.01) is True  # three plinth rows out (21 patches)
    assert sc.aps_cut(0.0, 0.0, 1.0, 16 / GH + 0.01) is False  # two rows: 14 < 16
    assert sc.aps_cut(0.0, 0.0, 1.0, 18 / GH + 0.01) is False  # plinth held
    big = np.array(seg)
    big[14:18, 0:28] = big[16, 12]  # a plinth wider than APS_PERSON_BG_AREA is background
    sc2, _ = _statue_scene(big, kind="person")
    assert sc2.aps == []
    sc3, _ = _statue_scene(seg, kind="object")  # objects keep their own thresholds
    assert sc3.aps_cut(0.0, 0.0, 1.0, 16 / GH + 0.01) is True


def test_a_person_with_a_selected_face_mode_has_no_attached_segments():
    seg = pf.segments(_grid(), 6)
    sc, s = _statue_scene(seg, kind="person")
    s.select_mode = "face"
    assert Scene([s], [s], FW, FH, segments=seg).aps == []


def test_aps_adds_a_warning_but_never_changes_the_candidates(monkeypatch):
    seg = pf.segments(_grid(), 6)
    r = g.parse_ratio("1:1")
    sc, _ = _statue_scene(seg)
    on = cs.suggest(sc, r, 3)
    monkeypatch.setattr(cs, "APS_ON", False)
    sc2, _ = _statue_scene(seg)
    off = cs.suggest(sc2, r, 3)
    assert [(c.rect.as_tuple(), round(c.score, 9)) for c in on.candidates] == [
        (c.rect.as_tuple(), round(c.score, 9)) for c in off.candidates
    ]
    for c in on.candidates:
        if sc.aps_cut(*c.rect.as_tuple()):
            assert "subject_may_be_cut" in c.warnings


def test_a_fallback_point_box_uses_the_dilated_halo_not_the_near_box_rule():
    """symmetric_07: the box of a fallback point is a 15 % square, not the object's extent, so the
    halo patches far from it must count (T31 refit)."""
    m = np.zeros((20, 28), bool)
    m[2:18, 4:24] = True  # a big object: 320 patches
    box = (0.15, 0.40, 0.28, 0.55)  # the fallback square at the left end of the object
    s = Subject("pt:1", "point", box, 1.0, "fallback", "point", halo=pf.pack_mask(m))
    sc = Scene([s], [s], FW, FH)
    assert sc.halo_cut(0.0, 0.0, 17 / 28, 1.0)  # the crop edge runs through the object
    s2 = Subject("pt:2", "point", box, 1.0, "dino", "point", halo=pf.pack_mask(m))
    assert not Scene([s2], [s2], FW, FH).halo_cut(0.0, 0.0, 17 / 28, 1.0)  # detected: near rule
