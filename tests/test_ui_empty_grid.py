# ruff: noqa: E501, E702, E731
"""Bug hunt: a culled RAW shoot with a Key-faces person showed no grid and no totals in the app.
A model-free seeded RAW shoot (Sony-style .arw names, SubSec capture times) is opened with old,
odd or invalid per-shoot filter state saved in localStorage; the grid and the totals must always
show, or a clear "hidden by filters" message with a way out. Runs in Chromium and (with
SHOTSIEVE_TEST_BROWSER=webkit) WebKit, the engine of the macOS app."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from playwright.sync_api import expect

from shotsieve.config import Settings
from shotsieve.features.record import RawFeatures
from shotsieve.features.subject import FaceObs
from shotsieve.io.exif import ImageMeta
from shotsieve.pipeline.cache import Cache, CachedImage
from shotsieve.server import filters as filters_server
from tests.test_api import _row
from tests.test_faces_api import make_person, put_emb, put_raw
from tests.test_ui import Server, Ui

pytestmark = pytest.mark.ui
N = 6


def _taken(i: int) -> float:  # 14:30:05 + i s on 6 Dec
    """Capture times with a SubSec part, a few frames apart, the way a RAW burst records them."""
    return datetime(2026, 12, 6, 14, 30, 5 + i).timestamp() + 0.37


@pytest.fixture(scope="module")
def rawshoot(tmp_path_factory, gen_dir) -> Path:
    f = tmp_path_factory.mktemp("rawgrid") / "06:12:2026"  # a colon in the folder name, like a date folder
    f.mkdir()
    for i in range(N):
        shutil.copy(gen_dir / "raw" / "panasonic_lx1.dng", f / f"DSC{i:05d}.arw")
    rows = [_row(f / f"DSC{i:05d}.arw", ["keep", "review", "reject"][i % 3], i // 2, best=i % 2 == 0) for i in range(N)]
    with Cache.for_folder(f) as c:
        c.save_decisions(rows)
        for i in range(N):
            p = f / f"DSC{i:05d}.arw"
            st = p.stat()
            c.put(str(p), st.st_size, st.st_mtime_ns, CachedImage(
                ImageMeta(timestamp=_taken(i), ts_source="exif", make="SONY", model="ILCE-7M4"), RawFeatures(width=6000, height=4000),
                np.zeros(384, np.float32), np.zeros((0, 128), np.float32)))
        c.commit()
        for i in range(N):
            box = FaceObs((100, 200, 200, 200), 0.99, 100.0, 0.1, 0.1, 0.3, True, True)
            put_raw(c, f / f"DSC{i:05d}.arw", 6000, 4000, [box])
            put_emb(c, f / f"DSC{i:05d}.arw", 1)
        c.set_meta("people_consent", True)
        make_person(c, "Ana", [(f / f"DSC{i:05d}.arw", 0) for i in range(N)])
    filters_server.scan(f, Settings())
    return f


@pytest.fixture()
def srv(rawshoot, tmp_path):
    dest = tmp_path / "06:12:2026"
    shutil.copytree(rawshoot, dest)
    s = Server(dest)
    yield s
    s.stop()


def open_with(browser, srv, saved: dict | None):
    """A fresh page whose localStorage already holds `saved` (key -> JSON text) before the app runs."""
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    if saved:
        ctx.add_init_script(
            "try { const s = " + json.dumps(saved) + "; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); } catch (e) {}"
        )
    u = Ui(ctx.new_page(), srv)
    u.page.set_default_timeout(10_000)
    u.page.goto(srv.url + "/")
    return ctx, u


def fkey(srv) -> str:
    return "shotsieve.filters:" + str(srv.folder)


def assert_grid_and_totals(u, n=N):
    u.page.wait_for_selector(".cell")
    assert u.page.locator(".cell").count() == n
    expect(u.page.locator("#c-all")).to_have_text(str(n))
    expect(u.page.locator("#fb-count")).to_have_text(f"Showing {n} of {n}")
    u.check()


OLD_EMPTY = '{"people":[],"pmode":"any","flags":[],"labels":[],"stars":[],"ftype":[],"orient":[],"warn":[],"faces":[],"dups":[],"make":[],"model":[],"lens":[],"serial":[]}'


def test_raw_subsec_shoot_with_a_key_faces_person_shows_grid_and_totals(browser, srv):
    ctx, u = open_with(browser, srv, None)
    try:
        assert_grid_and_totals(u)
        u.page.wait_for_function("document.querySelector('#people-strip img[data-id]')")
    finally:
        ctx.close()


def test_filter_state_saved_before_the_date_filter_existed_is_harmless(browser, srv):
    ctx, u = open_with(browser, srv, {fkey(srv): OLD_EMPTY})
    try:
        assert_grid_and_totals(u)
    finally:
        ctx.close()


HIDING = [   # valid current-format state that hides every photo: the notice with a way out
    '{"v":2,"dfrom":"2026-12-07","dto":"2026-12-07"}',                                              # a day with no photo
    '{"v":2,"dfrom":"2026-12-06","dto":"2026-12-06","tfrom":"09:00","tto":"09:00"}',                # a minute with no photo
    '{"v":2,"dfrom":"2026-12-06","dto":"2026-12-06","dundated":false,"stars":[5]}',                 # AND with a star filter
    '{"v":2,"dfrom":"2026-12-06","dto":"2026-12-06","tfrom":"09:00","tto":"09:00","dundated":false,"people":[999]}',
]
DROPPED = [   # old format, other formats and junk: dropped, the filters start empty
    '{"dfrom":"2026-12-07","dto":"2026-12-07"}',                                                    # no version: an older format
    '{"v":1,"dfrom":"2026-12-07","dto":"2026-12-07","dundated":false}',
    '{"v":2,"dfrom":"06/12/2026","dto":"2026-12-06"}',                                              # another date format
    '{"v":2,"dfrom":1796000000,"dto":1796100000,"dundated":0}',                                     # epoch numbers, wrong types
    '{"v":2,"flags":"picked","stars":null,"labels":[1,2],"ftype":["xx",3],"people":"x"}',      # wrong shapes
    'null', '[]', '"x"', '123', '{not json',
]


@pytest.mark.parametrize("saved", HIDING)
def test_saved_filters_that_hide_every_photo_show_a_notice_with_clear_filters(browser, srv, saved):
    ctx, u = open_with(browser, srv, {fkey(srv): saved})
    try:
        expect(u.page.locator("#c-all")).to_have_text(str(N))   # the totals always show
        expect(u.page.locator("#empty")).to_contain_text(f"All {N} photos are hidden by filters")
        assert u.page.locator(".cell").count() == 0
        u.page.click("#empty button")
        assert_grid_and_totals(u)
    finally:
        ctx.close()


@pytest.mark.parametrize("saved", DROPPED)
def test_old_or_invalid_saved_filter_state_is_dropped(browser, srv, saved):
    ctx, u = open_with(browser, srv, {fkey(srv): saved})
    try:
        assert_grid_and_totals(u)
        assert u.page.locator(".fb-chip").count() == 0
    finally:
        ctx.close()


def test_clear_all_filters_resets_the_date_range(browser, srv):
    ctx, u = open_with(browser, srv, {fkey(srv): '{"v":2,"dfrom":"2026-12-07","dto":"2026-12-07","dundated":false}'})
    try:
        u.page.wait_for_selector("#filterbar:not([hidden])")
        expect(u.page.locator("#fb-count")).to_have_text(f"Showing 0 of {N}")
        u.page.click("#fb-clear")
        assert_grid_and_totals(u)
        assert json.loads(u.page.evaluate("k => localStorage.getItem(k)", fkey(srv)))["dfrom"] == ""
    finally:
        ctx.close()


def test_a_shoot_of_only_undated_raws_and_a_range_that_hides_everything(browser, srv):
    ctx, u = open_with(browser, srv, None)
    try:
        assert_grid_and_totals(u)
        u.page.click("#fb-date")
        u.page.fill("#fd-from", "2026-12-06"); u.page.fill("#fd-tfrom", "09:00")
        u.page.fill("#fd-to", "2026-12-06"); u.page.fill("#fd-tto", "09:00")
        expect(u.page.locator("#empty")).to_contain_text(f"All {N} photos are hidden by filters")
        u.page.click("#sb-info", force=True)  # a click outside closes the date popover
        u.page.click("#empty button")
        assert_grid_and_totals(u)
    finally:
        ctx.close()


# ---- opening a folder that was culled before ------------------------------------------------------


def _open_other_then_pick(browser, srv, tmp_path, cull_reply):
    """The page starts on an empty (never culled) folder, then the user picks the culled RAW shoot
    while `/api/cull` answers `cull_reply` (a 409 because a background job is still running, a 503,
    or a job that ends in an error). The existing results must show regardless."""
    empty = tmp_path / "empty"
    empty.mkdir()
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    u = Ui(ctx.new_page(), srv)
    u.page.set_default_timeout(10_000)
    u.page.route("**/api/cull", cull_reply)
    u.page.goto(srv.url + "/?folder=" + str(empty))
    u.page.wait_for_selector("#empty:not([hidden])")
    u.expect_uncullled_404()
    u.page.fill("#folder", str(srv.folder))
    u.page.press("#folder", "Enter")
    return ctx, u


@pytest.mark.parametrize("status,detail", [(409, "a cull job is already running"), (503, "models missing: sface"), (500, "boom")])
def test_picking_a_culled_folder_shows_its_results_even_when_the_cull_cannot_start(browser, srv, tmp_path, status, detail):
    ctx, u = _open_other_then_pick(browser, srv, tmp_path, lambda r: r.fulfill(status=status, content_type="application/json", body=json.dumps({"detail": detail})))
    try:
        u.page.wait_for_selector(".cell")
        assert u.page.locator(".cell").count() == N
        expect(u.page.locator("#c-all")).to_have_text(str(N))
        expect(u.page.locator("#fb-count")).to_have_text(f"Showing {N} of {N}")
        u.errors[:] = [e for e in u.errors if "/api/cull" not in e]   # the stubbed failure is the browser's own console line
        u.expect_uncullled_404()
        u.check()
    finally:
        ctx.close()


def test_picking_a_culled_folder_whose_cull_job_fails_keeps_showing_its_results(browser, srv, tmp_path):
    def reply(route):
        route.fulfill(status=200, content_type="application/json", body=json.dumps({"job_id": "nojob"}))   # /api/jobs/nojob is a 404
    ctx, u = _open_other_then_pick(browser, srv, tmp_path, reply)
    try:
        u.page.wait_for_selector(".cell")
        assert u.page.locator(".cell").count() == N
        expect(u.page.locator("#c-all")).to_have_text(str(N))
        u.errors[:] = [e for e in u.errors if "/api/jobs/" in e and "404" in e]
        u.errors.clear()
        u.check()
    finally:
        ctx.close()
