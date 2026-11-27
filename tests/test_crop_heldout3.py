"""T22 acceptance held-out #3 (`tests/fixtures/crop3`, independent labeller, scored ONCE).

Recorded by `scripts/score_crop_heldout3.py` in `tests/fixtures/crop3_heldout_result.json` with the
frozen harness v3 `tests/crop_eval.py` (point clicks from the labeller's `point_clicks.json`).
This set is BURNED: no retuning on it. The tests verify both shas and compare the RECORDED
numbers with the targets; targets MISSED on the recorded run are listed in `RECORDED_MISSES` and
pinned as floors (a recorded miss, not a pass); they must not silently get worse."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests import crop_eval as ce

pytestmark = pytest.mark.models

ROOT = Path(__file__).resolve().parents[1]
CROP3 = ROOT / "tests" / "fixtures" / "crop3"
RESULT = ROOT / "tests" / "fixtures" / "crop3_heldout_result.json"
HARNESS_SHA = "d1e88ac42443dc720254140bda128654a9bbf97338a1e3e992cb703fbbbbd2de"
LABELS_SHA = "fb3aed6073fda3975d17b1a55e611a12d669cbaada8f3a338efa8cd32f5f608d"

# RECORDED MISSES (held-out #3, scored once 2026-11-27): metric -> (op, recorded value)
RECORDED_MISSES = {
    "no_cut_without_warning": (">=", 63 / 64),  # one SILENT cut: group_04.jpg 16:9
    "stranger_cut_rate": ("<=", 7 / 48),  # target <= 0.10, n = 48 pairs
    "ref_best_rate": (">=", 20 / 40),  # target >= 0.70
    "point_contains_rate": (">=", 40 / 43),  # target >= 0.95
}
SILENT = ["group_04.jpg 16:9"]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _result() -> dict:
    if not RESULT.exists():
        pytest.skip("crop3 held-out not scored yet")
    return json.loads(RESULT.read_text())


def test_labels_and_harness_are_frozen():
    assert _sha(CROP3 / "crop_labels.json") == LABELS_SHA
    assert (CROP3 / "crop_labels.sha256").read_text().split()[0] == LABELS_SHA
    assert _sha(ROOT / "tests" / "crop_eval.py") == HARNESS_SHA


def test_recorded_result_belongs_to_these_labels_and_harness():
    r = _result()
    assert r["labels_sha256"] == LABELS_SHA
    assert r["harness_sha256"] == HARNESS_SHA
    assert r["n_images"] == 23
    for key in ("date", "code_fingerprint", "metrics", "verdicts"):
        assert key in r


def test_recorded_result_vs_targets():
    m = _result()["metrics"]
    ver = ce.verdicts(m)
    assert ver == _result()["verdicts"]
    assert m["stranger_pairs"] >= 20  # the stranger target counts
    missed = {k for k, ok in ver.items() if not ok}
    assert missed == set(RECORDED_MISSES), f"targets missed: {sorted(missed)}"
    assert m["face_cut"] == 0
    assert m["silent_miss"] == 1 and m["containment"] >= 0.95
    assert [f.split(": ")[0] for f in m["fails"] if "SILENT" in f] == SILENT


def test_recorded_misses_are_pinned_as_floors():
    m = _result()["metrics"]
    for k, (op, v) in RECORDED_MISSES.items():
        assert (m[k] >= v - 1e-9) if op == ">=" else (m[k] <= v + 1e-9), (k, m[k], v)


def test_reported_numbers():
    m = _result()["metrics"]
    assert m["false_alarm_rate"] == pytest.approx(45 / 120)
    assert m["point_iou_rate"] == pytest.approx(2 / 7)
    assert m["person_recall"] == pytest.approx(55 / 63)
    assert m["ref_gap"] > 0 and m["contain_gain"] >= 0.05
