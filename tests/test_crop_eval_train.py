"""T31 step 1: the train eval script (crop4 set, per-subject click map, harness sha check).
Synthetic labels, no models."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_crop_train as et  # noqa: E402
from tests import crop_eval as ce  # noqa: E402

A = (100, 100, 500, 500)
B = (100, 550, 500, 900)
LABELS = {
    "crop4__x.jpg": {
        "w": 1000, "h": 1000,
        "subjects": [
            {"kind": "object", "box_px": list(A), "must": True},
            {"kind": "object", "box_px": list(B), "must": True},
        ],
    }
}  # fmt: skip


def _norm(b):
    return ce.norm_box(b, 1000, 1000)


@pytest.fixture
def patched(monkeypatch):
    """Let the test restore whatever install_clicks patches on the harness module."""
    monkeypatch.setattr(ce, "click_point", ce.click_point)
    monkeypatch.setattr(ce.pcrop, "point_subject", ce.pcrop.point_subject)
    monkeypatch.setattr(ce.Env, "subjects", ce.Env.subjects)
    monkeypatch.setattr(ce.Env, "select", ce.Env.select)
    monkeypatch.setattr(ce.Env, "suggest", ce.Env.suggest)
    monkeypatch.setattr(ce.Env, "click", ce.Env.click)


def test_crop4_has_42_images_and_the_override_is_train_only():
    out = et.sets()
    d, lab, keep = out["crop4"]
    assert d.name == "crop4" and keep is not None and len(keep) == 42
    assert not keep & {"animal_07.jpg", "horizon_02.jpg"}
    assert lab["symmetric_02.jpg"]["subjects"] == []  # label_overrides.json (decision 1b)
    assert lab["symmetric_02.jpg"]["reference_px"]  # reference crops are kept
    frozen = json.loads((et.FIX / "crop4" / "crop_labels.json").read_text())
    assert frozen["symmetric_02.jpg"]["subjects"]  # the frozen file is unchanged
    sha = hashlib.sha256((et.FIX / "crop4" / "crop_labels.json").read_bytes()).hexdigest()
    assert sha == (et.FIX / "crop4" / "crop_labels.sha256").read_text().split()[0]


def test_subject_click_map_gives_the_labeller_point_to_the_containing_must_only(patched):
    clicks = {"crop4": {"x.jpg": {"point_px": [300, 300]}}}
    h = et.install_clicks(LABELS, "subject", clicks)
    h.current("crop4__x.jpg")
    assert ce.click_point(_norm(A), [_norm(A), _norm(B)]) == pytest.approx((0.3, 0.3))
    assert ce.click_point(_norm(B), [_norm(A), _norm(B)]) == pytest.approx((0.3, 0.725))


def test_per_subject_format_targets_the_named_subject(patched):
    clicks = {"crop4": {"x.jpg": [{"subject": 1, "point_px": [250, 600]}]}}
    h = et.install_clicks(LABELS, "subject", clicks)
    h.current("crop4__x.jpg")
    assert ce.click_point(_norm(B), [_norm(A), _norm(B)]) == pytest.approx((0.25, 0.6))
    assert ce.click_point(_norm(A), [_norm(A), _norm(B)]) == pytest.approx((0.3, 0.3))


def test_subject_mode_does_not_swap_point_subject_calls(patched):
    calls = []
    ce.pcrop.point_subject = lambda fo, ca, fid, path, px, py, se: calls.append((px, py)) or 1
    clicks = {"crop4": {"x.jpg": {"point_px": [300, 300]}}}
    et.install_clicks(LABELS, "subject", clicks)
    ce.pcrop.point_subject(None, None, None, "/z/crop4__x.jpg", 0.1, 0.2, None)
    assert calls == [(0.1, 0.2)]


def test_legacy_mode_swaps_every_point_call(patched):
    calls = []
    ce.pcrop.point_subject = lambda fo, ca, fid, path, px, py, se: calls.append((px, py)) or 1
    orig_click = ce.click_point
    clicks = {"crop4": {"x.jpg": {"point_px": [300, 300]}}}
    et.install_clicks(LABELS, "legacy", clicks)
    assert ce.click_point is orig_click
    ce.pcrop.point_subject(None, None, None, "/z/crop4__x.jpg", 0.1, 0.2, None)
    ce.pcrop.point_subject(None, None, None, "/z/crop4__x.jpg", 0.7, 0.8, None)
    ce.pcrop.point_subject(None, None, None, "/z/crop2__y.jpg", 0.7, 0.8, None)
    assert calls == [(0.3, 0.3), (0.7, 0.8)]  # both crop4 calls became (0.3, 0.3): one real call


def test_harness_sha_check_fails_on_a_changed_copy(tmp_path):
    et.check_harness()
    bad = tmp_path / "crop_eval.py"
    bad.write_bytes(Path(ce.__file__).read_bytes() + b"\n# x\n")
    with pytest.raises(AssertionError):
        et.check_harness(bad)


def test_object_03_16x9_is_flagged_with_the_subject_click_map(tmp_path, patched):
    """T31 follow-up (user cap 45 %, zero silent): the statue of crop4 object_03 is detected as a
    `person`; its plinth segment makes the 16:9 crop (which cuts the plinth) carry a warning."""
    import shutil

    d, lab, _ = et.sets()["crop4"]
    key = "crop4__object_03.jpg"
    folder = tmp_path / "shoot"
    folder.mkdir()
    shutil.copy(d / "real" / "object_03.jpg", folder / key)
    labels = {key: lab["object_03.jpg"]}
    et.install_clicks(labels, "subject")
    env = ce.Env(folder, [key], et.Settings())
    try:
        st = ce.evaluate(env, [key], labels)
    finally:
        env.close()
    assert not [f for f in st["fails"] if "SILENT" in f], st["fails"]
