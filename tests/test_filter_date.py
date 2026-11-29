# ruff: noqa: E501
"""T28 date filter: the server sends the offset-corrected EXIF capture time as `taken`; the
range rule (inclusive bounds, optional time, undated photos, To before From) is the pure
`ShotFilters.dateRange` / `inRange` in filters.js, exercised here in a real browser page."""

from __future__ import annotations

import shutil
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from shotsieve.config import Settings
from shotsieve.features.record import RawFeatures
from shotsieve.io.exif import ImageMeta
from shotsieve.pipeline.cache import Cache, CachedImage
from shotsieve.server.app import create_app
from tests.test_api import _row


def ts(*a) -> float:
    return datetime(*a).timestamp()


@pytest.fixture()
def dated(tmp_path, shoot_dir):
    f = tmp_path / "shoot"
    f.mkdir()
    names = ["a", "b", "c", "d"]
    for n in names:
        shutil.copy(shoot_dir / "landscape.jpg", f / f"{n}.jpg")
    with Cache.for_folder(f) as c:
        c.save_decisions([_row(f / f"{n}.jpg", "keep", i, True) for i, n in enumerate(names)])
        spec = {  # name: (timestamp, source, body serial)
            "a": (ts(2026, 5, 1, 10, 0, 0) + 0.5, "exif", "S1"),
            "b": (ts(2026, 5, 1, 10, 0, 0), "exif", "S2"),  # S2 clock is 1 h slow
            "c": (ts(2026, 5, 3, 9, 0, 0), "mtime", "S1"),  # file time, not a capture time
            "d": (ts(2026, 5, 2, 23, 59, 59), "exif", "S1"),
        }
        for n, (t, src, ser) in spec.items():
            p = f / f"{n}.jpg"
            st = p.stat()
            c.put(str(p), st.st_size, st.st_mtime_ns, CachedImage(
                ImageMeta(timestamp=t, ts_source=src, camera_serial=ser), RawFeatures(width=10, height=10),
                np.zeros(384, np.float32), np.zeros((0, 128), np.float32)))
        c.commit()
        c.set_clock_offset("S2", 3600.0, "manual")
    return f


def taken_of(f) -> dict:
    with TestClient(create_app(Settings(), default_folder=f)) as cl:
        d = cl.get("/api/shoot", params={"folder": str(f)}).json()
    return {im["name"]: im["taken"] for im in d["images"]}


def test_taken_is_offset_corrected_exif_time_and_missing_for_mtime(dated):
    t = taken_of(dated)
    assert t["a.jpg"] == pytest.approx(ts(2026, 5, 1, 10) + 0.5)  # sub-second kept
    assert t["b.jpg"] == pytest.approx(ts(2026, 5, 1, 11))  # +3600 s body offset applied
    assert t["c.jpg"] is None  # mtime fallback is not a capture time
    assert t["d.jpg"] == pytest.approx(ts(2026, 5, 2, 23, 59, 59))


def test_taken_follows_a_changed_offset(dated):
    with Cache.for_folder(dated) as c:
        c.set_clock_offset("S2", 0.0, "manual")
    assert taken_of(dated)["b.jpg"] == pytest.approx(ts(2026, 5, 1, 10))


# ---- the range rule (pure JS, run in a page) --------------------------------------------------

RULE = """([taken, f]) => ShotFilters.inRange(taken, ShotFilters.dateRange(f))"""
BASE = {"dfrom": "", "dto": "", "tfrom": "", "tto": "", "dundated": True}


@pytest.fixture()
def rule(browser):
    page = browser.new_page()
    page.goto("about:blank")
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "src/shotsieve/server/static"
    page.set_content("<div id=filterbar></div><div id=detail></div>")
    page.evaluate("""() => { window.S = {images: [], groups: [], folder: 'x'}; window.$ = (i) => document.getElementById(i) || document.createElement('div');
      window.api = async () => ({}); window.q = () => ''; window.esc = (s) => s; window.toast = () => {};
      window.relayout = () => {}; window.select = () => {}; window.renderDetail = () => {}; window.decide = () => {}; }""")
    errs = []
    page.on("pageerror", lambda e: errs.append(str(e)))
    page.add_script_tag(path=str(root / "filters.js"))
    assert not errs, errs
    yield lambda taken, **kw: page.evaluate(RULE, [taken, {**BASE, **kw}])
    page.close()


@pytest.mark.ui
def test_range_rule_inclusive_bounds_time_undated_and_swapped(rule):
    t = lambda *a: ts(*a)  # noqa: E731
    d = dict(dfrom="2026-05-01", dto="2026-05-02")
    assert rule(t(2026, 5, 1, 0, 0, 0), **d)  # From inclusive (00:00:00)
    assert rule(t(2026, 5, 2, 23, 59, 59) + 0.9, **d)  # To inclusive (end of the day)
    assert not rule(t(2026, 4, 30, 23, 59, 59) + 0.99, **d)
    assert not rule(t(2026, 5, 3, 0, 0, 0), **d)
    # time of day on a single-day shoot
    one = dict(dfrom="2026-05-01", dto="2026-05-01", tfrom="10:00", tto="10:30")
    assert rule(t(2026, 5, 1, 10, 0, 0), **one)
    assert rule(t(2026, 5, 1, 10, 30, 59), **one)  # minute precision: To covers its whole minute
    assert not rule(t(2026, 5, 1, 10, 31, 0), **one)
    assert not rule(t(2026, 5, 1, 9, 59, 59), **one)
    # open ended
    assert rule(t(2030, 1, 1), dfrom="2026-05-01") and not rule(t(2026, 4, 1), dfrom="2026-05-01")
    assert rule(t(2020, 1, 1), dto="2026-05-01") and not rule(t(2026, 5, 2), dto="2026-05-01")
    # undated photos: included by default, excluded when the box is off, never filtered when no range
    assert rule(None, **d) and not rule(None, dundated=False, **d)
    assert rule(None, dundated=False)  # no range set: the box alone does nothing
    # To before From: the range is swapped, not empty
    sw = dict(dfrom="2026-05-02", dto="2026-05-01")
    assert rule(t(2026, 5, 1, 12), **sw) and rule(t(2026, 5, 2, 12), **sw) and not rule(t(2026, 5, 3, 12), **sw)
