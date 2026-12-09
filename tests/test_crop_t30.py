"""T30 step 1: fewer false `subject_may_be_cut` warnings. Per-kind halo rules (a crop edge must
INTERSECT the halo), no peak flag for person selections, enclosing detections flagged below 90 %
inside. Synthetic scenes, no models."""

from __future__ import annotations

import numpy as np

from shotsieve.models import patch_features as pf
from shotsieve.pipeline import crop_geom as g
from shotsieve.pipeline import crop_score as cs
from shotsieve.pipeline.crop_score import Scene, Subject

GH, GW = 20, 28
FW, FH = 6000, 4000


def _halo(kind, patches, box=None):
    m = np.zeros((GH, GW), bool)
    x0, y0, x1, y1 = patches
    m[y0:y1, x0:x1] = True
    box = box or (x0 / GW, y0 / GH, x1 / GW, y1 / GH)
    s = Subject("s1", kind, box, halo=pf.pack_mask(m))
    if kind == "person":
        s.select_mode = "person"
    return Scene([s], [s], FW, FH), s


def test_person_halo_tolerates_a_one_patch_graze_but_flags_a_real_cut():
    sc, _ = _halo("person", (8, 4, 14, 16))  # 6 x 12 = 72 patches
    assert not sc.halo_cut(0.0, 0.0, 14 / GW + 0.002, 1.0)  # only the grown ring is outside (14)
    assert sc.halo_cut(0.0, 0.0, 13 / GW + 0.002, 1.0)  # a whole column plus the ring (28 >= 24)
    assert not sc.halo_cut(0.0, 0.0, 1.0, 1.0)


def test_an_object_needs_halo_patches_outside_the_crop_not_the_grown_ring():
    sc, _ = _halo("object", (8, 4, 14, 16))
    # T31 refit: two 12-patch columns outside the crop (24 >= 16) are flagged for an object
    assert sc.halo_cut(0.0, 0.0, 12 / GW + 0.002, 1.0) is True
    assert not sc.halo_cut(0.0, 0.0, 13 / GW + 0.002, 1.0)  # one column (12 < 16)
    assert not sc.halo_cut(0.0, 0.0, 14 / GW + 0.002, 1.0)  # nothing of the halo itself is out
    # the same halo as a person: 12 raw + ring = 28 >= 24, also flagged (both rules fire here)
    scp, _ = _halo("person", (8, 4, 14, 16))
    assert scp.halo_cut(0.0, 0.0, 13 / GW + 0.002, 1.0)


def test_halo_patches_far_from_the_box_do_not_count_for_an_object():
    # the halo reaches 10 patches beyond the detected box (a look-alike background run): the part
    # outside the crop is far from the box, so no flag; the same cut next to the box is flagged
    m = np.zeros((GH, GW), bool)
    m[6:12, 4:24] = True
    box = (4 / GW, 6 / GH, 8 / GW, 12 / GH)  # box on the left end of the halo
    s = Subject("s1", "animal", box, halo=pf.pack_mask(m))
    sc = Scene([s], [s], FW, FH)
    assert not sc.halo_cut(0.0, 0.0, 14 / GW, 1.0)  # edge 6 patches right of the box
    assert sc.halo_cut(0.0, 0.0, 6 / GW, 1.0)  # edge through the box area (24 patches near it)


def test_peak_flag_is_off_for_person_selections_and_on_for_the_rest():
    peak = (0.1, 0.1, 0.9, 0.9)
    p = Subject("p1", "person", (0.4, 0.3, 0.6, 0.8), select_mode="person")
    a = Subject("a1", "animal", (0.4, 0.3, 0.6, 0.8))
    for sub, expect in ((p, False), (a, True)):
        sc = Scene([sub], [sub], FW, FH, peak=peak)
        assert sc.peak_has_sel
        assert sc.peak_cut(0.3, 0.0, 1.0, 0.6) is expect
    mixed = Scene([p, a], [p, a], FW, FH, peak=peak)
    assert mixed.peak_cut(0.3, 0.0, 1.0, 0.6)  # one non-person selected: the rule stays on


def test_enclosing_detection_is_flagged_below_90_percent_inside_but_still_penalised_from_98():
    inner = Subject("p1", "person", (0.40, 0.40, 0.46, 0.58), select_mode="person")
    outer = Subject("p2", "person", (0.30, 0.10, 0.62, 0.80))
    sc = Scene([inner], [inner, outer], FW, FH)
    grown = cs.grown(outer.box, cs.ENCLOSE_PAD)
    h = grown[3] - grown[1]
    # crop that keeps 95 % of the (grown) outer box: a mild cut, penalised not flagged
    y1 = grown[1] + 0.95 * h
    t = sc.terms(*(np.array([v]) for v in (0.0, 0.0, 1.0, y1)))
    assert t["ecut"][0] == 1.0 and t["ecut_flag"][0] == 0.0
    y1 = grown[1] + 0.6 * h
    t = sc.terms(*(np.array([v]) for v in (0.0, 0.0, 1.0, y1)))
    assert t["ecut"][0] == 1.0 and t["ecut_flag"][0] == 1.0


def test_crowds_keep_the_older_one_patch_rule():
    sc, _ = _halo("person", (8, 4, 10, 9))  # a small person: 10 halo patches
    edge = 9 / GW + 0.002  # cuts one column (5 patches) + the grown ring (7) = 12 outside
    assert not sc.halo_cut(0.0, 0.0, edge, 1.0)  # 12 < 16
    sc.crowd = True
    assert sc.halo_cut(0.0, 0.0, edge, 1.0)  # crowd: max(1, 20 % of 10) = 2


def test_flags_are_a_function_of_the_final_geometry_only():
    """Whatever the weights say, the warning follows the crop that is returned."""
    sc, s = _halo("animal", (8, 6, 22, 12), box=(8 / GW, 6 / GH, 22 / GW, 12 / GH))
    res = cs.suggest(sc, g.parse_ratio("9:16"), 3)
    for c in res.candidates:
        r = c.rect
        assert ("subject_may_be_cut" in c.warnings) == (
            sc.halo_cut(r.x0, r.y0, r.x1, r.y1) or sc.peak_cut(r.x0, r.y0, r.x1, r.y1)
        )
