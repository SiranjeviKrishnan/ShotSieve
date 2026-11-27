# ruff: noqa: E501
"""T23f denoise toggle in a real browser (Playwright + Chromium; `ui` marker): D in the loupe and in
compare, the badge states, Shift+D for one side, zoom (viewport region first, then the whole
full-resolution image), the remembered strength and persistence across frames with "keep"."""

from __future__ import annotations

import json
import shutil

import cv2
import numpy as np
import pytest
from PIL import Image

from shotsieve.pipeline.cache import Cache
from tests.test_api import _row
from tests.test_ui import Server, Ui

pytestmark = pytest.mark.ui


def _noisy_photo(gen_dir, seed: int, w=1800, h=1200) -> np.ndarray:
    src = cv2.cvtColor(cv2.imread(str(gen_dir / "shoot" / "landscape.jpg")), cv2.COLOR_BGR2RGB)
    img = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def dshoot(tmp_path_factory, gen_dir) -> Server | None:
    folder = tmp_path_factory.mktemp("dn") / "shoot"
    folder.mkdir()
    names = ["a.jpg", "b.jpg", "c.jpg"]
    for i, n in enumerate(names):
        Image.fromarray(_noisy_photo(gen_dir, i)).save(folder / n, quality=95)
    rows = [
        _row(folder / "a.jpg", "keep", 0, True),
        _row(folder / "b.jpg", "reject", 0, False),
        _row(folder / "c.jpg", "keep", 1, True),
    ]
    with Cache.for_folder(folder) as c:
        c.save_decisions(rows)
    return folder


@pytest.fixture()
def srv(dshoot, tmp_path):
    dest = tmp_path / "shoot"
    shutil.copytree(dshoot, dest)
    s = Server(dest)
    yield s
    s.stop()


@pytest.fixture()
def ui(browser, srv):
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    u = Ui(ctx.new_page(), srv).open()
    yield u
    try:
        u.check()
    finally:
        ctx.close()


def open_loupe(ui, name="a.jpg"):
    for attempt in range(3):  # the grid may re-render once right after load
        try:
            ui.select(name)
            break
        except Exception:  # noqa: BLE001
            if attempt == 2:
                raise
            ui.page.wait_for_timeout(300)
    ui.key("Space")
    ui.page.wait_for_function("(() => { const i = document.getElementById('big'); return i.complete && i.naturalWidth > 0; })()")
    return ui


def state(ui, host="#lz-denoise"):
    return ui.page.get_attribute(host, "data-state")


def wait_state(ui, want, host="#lz-denoise", timeout=90000):
    ui.page.wait_for_function(
        f"document.querySelector('{host}').dataset.state && {want!r}.split('|').includes(document.querySelector('{host}').dataset.state)",
        timeout=timeout,
    )


def src(ui, sel="#big"):
    return ui.page.get_attribute(sel, "src")


def set_slider(ui, key, value):
    ui.page.evaluate(
        "([k, v]) => { const i = document.querySelector('#lz-denoise .dn-menu input[data-key=' + k + ']');"
        " i.value = v; i.dispatchEvent(new Event('input', { bubbles: true })); }",
        [key, value],
    )


def wait_src(ui, part, sel="#big", timeout=90000):
    ui.page.wait_for_function(f"document.querySelector('{sel}').src.includes({part!r})", timeout=timeout)


def test_d_toggles_the_badge_and_swaps_the_picture(ui):
    open_loupe(ui)
    assert state(ui) == "off" and ui.page.inner_text("#lz-denoise .dn-badge") == "Off"
    assert "/api/preview/" in src(ui)
    ui.key("d")
    wait_state(ui, "loading|ai|basic")
    wait_state(ui, "ai|basic")
    wait_src(ui, "/api/denoise/")
    assert ui.page.inner_text("#lz-denoise .dn-badge") in ("AI", "Basic")
    assert ui.page.get_attribute("#lz-denoise .dn-btn", "aria-pressed") == "true"
    assert "amount=50" in src(ui) and "detail=35" in src(ui)
    ui.key("d")
    wait_state(ui, "off")
    wait_src(ui, "/api/preview/")
    assert ui.page.inner_text("#lz-denoise .dn-badge") == "Off"


def test_the_spinner_shows_while_working(ui):
    open_loupe(ui, "c.jpg")
    ui.page.click("#lz-denoise .dn-btn")
    ui.page.wait_for_selector("#lz-denoise .dn-spin:not([hidden])", timeout=5000)
    wait_state(ui, "ai|basic")
    assert ui.page.is_hidden("#lz-denoise .dn-spin")


def test_zoomed_in_the_visible_region_comes_first_then_the_whole_full_resolution_image(ui):
    open_loupe(ui)
    ui.key("d")
    wait_state(ui, "ai|basic")
    ui.key("z")  # 100 %
    ui.page.wait_for_function("document.getElementById('lz-view').dataset.pct === '100'")
    ui.page.wait_for_selector("#lz-view img.dn-region:not([hidden]), #lz-view[data-full='1']", timeout=90000)
    ui.page.wait_for_selector("#lz-view[data-full='1']", timeout=120000)
    assert "/api/denoise/" in src(ui) and "/full" in src(ui)
    assert ui.page.evaluate("document.getElementById('big').naturalWidth") == 1800  # native pixels, not the preview
    assert ui.page.is_hidden("#lz-view img.dn-region")  # the full image replaced the region overlay
    ui.key("d")  # back to the plain full-resolution image, still zoomed
    wait_state(ui, "off")
    wait_src(ui, "/api/full/")


def test_region_overlay_is_placed_over_the_picture(ui):
    open_loupe(ui)
    ui.key("d")
    wait_state(ui, "ai|basic")
    ui.key("z")
    ui.page.wait_for_selector("#lz-view img.dn-region:not([hidden])", timeout=90000)
    r = ui.page.evaluate("""() => { const o = document.querySelector('#lz-view img.dn-region').getBoundingClientRect();
        const v = document.getElementById('lz-view').getBoundingClientRect(); return [o.width, o.height, v.width, v.height]; }""")
    assert r[0] > 100 and r[1] > 100  # a real region of the zoomed picture, laid over it


def test_region_overlay_fades_in_and_is_shown_only_once_loaded(ui):
    open_loupe(ui)
    ui.key("d")
    wait_state(ui, "ai|basic")
    ui.key("z")
    ui.page.wait_for_selector("#lz-view img.dn-region.shown:not([hidden])", timeout=90000)
    assert ui.page.evaluate("getComputedStyle(document.querySelector('#lz-view img.dn-region')).transitionDuration") == "0.15s"
    # an overlay is never shown before its picture has loaded (no empty / half-decoded box)
    assert ui.page.evaluate("(() => { const o = document.querySelector('#lz-view img.dn-region'); return o.complete && o.naturalWidth > 0; })()")


def test_changing_the_strength_never_flashes_the_noisy_original(ui):
    open_loupe(ui)
    ui.key("d")
    wait_state(ui, "ai|basic")
    wait_src(ui, "/api/denoise/")
    ui.page.evaluate("""() => { window.__srcs = []; const i = document.getElementById('big');
        new MutationObserver(() => window.__srcs.push(i.getAttribute('src'))).observe(i, { attributes: true, attributeFilter: ['src'] }); }""")
    ui.page.click("#lz-denoise .dn-more")
    ui.page.wait_for_selector("#lz-denoise .dn-menu:not([hidden])")
    set_slider(ui, "amount", 80)
    wait_src(ui, "amount=80")
    wait_state(ui, "ai|basic")
    seen = ui.page.evaluate("window.__srcs")
    assert seen and all("/api/denoise/" in u for u in seen), seen  # the previous denoised picture stayed until the new one swapped in
    assert ui.page.evaluate("document.getElementById('big').naturalWidth") > 0
    ui.page.evaluate("localStorage.removeItem('shotsieve.denoiseLook')")


def test_changing_the_strength_zoomed_keeps_the_denoised_picture(ui):
    open_loupe(ui)
    ui.key("d")
    wait_state(ui, "ai|basic")
    ui.key("z")
    ui.page.wait_for_selector("#lz-view img.dn-region.shown:not([hidden])", timeout=90000)
    ui.page.click("#lz-denoise .dn-more")
    ui.page.wait_for_selector("#lz-denoise .dn-menu:not([hidden])")
    set_slider(ui, "amount", 30)
    ui.page.wait_for_function("document.querySelector('#lz-denoise').dataset.amount === '30'")
    assert "/api/denoise/" in src(ui)  # still a denoised picture right after the click
    assert ui.page.is_visible("#lz-view img.dn-region")  # and the old overlay stays until the new one is ready
    wait_state(ui, "ai|basic", timeout=120000)
    ui.page.evaluate("localStorage.removeItem('shotsieve.denoiseLook')")


def test_opening_the_loupe_warms_the_model(browser, srv):
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    try:
        u = Ui(ctx.new_page(), srv).open()
        with u.page.expect_request(lambda r: r.method == "POST" and "/api/denoise/warm" in r.url, timeout=15000):
            open_loupe(u)
    finally:
        ctx.close()


def test_compare_denoises_both_sides_and_shift_d_one_side(ui):
    ui.select("b.jpg")
    ui.key("c")
    ui.page.wait_for_selector("#overlay-compare:not([hidden])")
    ui.page.wait_for_function("document.getElementById('cmp-a').naturalWidth > 0 && document.getElementById('cmp-b').naturalWidth > 0")
    assert state(ui, "#cmp-denoise") == "off"
    ui.key("d")
    wait_state(ui, "ai|basic", "#cmp-denoise")
    wait_src(ui, "/api/denoise/", "#cmp-a")
    wait_src(ui, "/api/denoise/", "#cmp-b")
    assert ui.page.get_attribute("#cmp-denoise", "data-sides") == "11"
    # Shift+D: only the side under the pointer
    box = ui.page.locator("#cmp-fig-b .cmp-view").bounding_box()
    ui.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    ui.page.keyboard.press("Shift+D")
    wait_src(ui, "/api/preview/", "#cmp-b")
    assert "/api/denoise/" in src(ui, "#cmp-a")
    assert ui.page.get_attribute("#cmp-denoise", "data-sides") == "10"
    ui.page.keyboard.press("Shift+D")
    wait_src(ui, "/api/denoise/", "#cmp-b")
    assert ui.page.get_attribute("#cmp-denoise", "data-sides") == "11"
    ui.key("d")  # both off
    wait_state(ui, "off", "#cmp-denoise")
    wait_src(ui, "/api/preview/", "#cmp-a")
    wait_src(ui, "/api/preview/", "#cmp-b")


def test_denoise_follows_frames(ui):
    open_loupe(ui, "a.jpg")
    ui.key("d")
    wait_state(ui, "ai|basic")
    first = src(ui)
    ui.key("ArrowRight")  # the next frame in the loupe
    ui.page.wait_for_function("document.getElementById('big').src !== " + repr(first))
    wait_src(ui, "/api/denoise/")
    wait_state(ui, "ai|basic")
    assert ui.page.get_attribute("#lz-denoise", "data-on") == "1"


def test_amount_and_detail_sliders_are_remembered_and_reset(ui):
    open_loupe(ui)
    ui.page.click("#lz-denoise .dn-more")
    ui.page.wait_for_selector("#lz-denoise .dn-menu:not([hidden])")
    assert ui.page.input_value("#lz-denoise .dn-menu input[data-key=amount]") == "50"
    assert ui.page.input_value("#lz-denoise .dn-menu input[data-key=detail]") == "35"
    set_slider(ui, "amount", 80)
    set_slider(ui, "detail", 10)
    ui.page.wait_for_function("document.querySelector('#lz-denoise').dataset.detail === '10'")
    assert json.loads(ui.page.evaluate("localStorage.getItem('shotsieve.denoiseLook')")) == {"amount": 80, "detail": 10}
    ui.key("d")
    wait_src(ui, "/api/denoise/")
    assert "amount=80" in src(ui) and "detail=10" in src(ui)
    ui.page.reload()
    ui.page.wait_for_selector(".cell")
    open_loupe(ui)
    ui.page.click("#lz-denoise .dn-more")
    assert ui.page.input_value("#lz-denoise .dn-menu input[data-key=amount]") == "80"
    ui.page.click("#lz-denoise .dn-menu .dn-reset")
    ui.page.wait_for_function("document.querySelector('#lz-denoise').dataset.amount === '50'")
    ui.page.evaluate("localStorage.removeItem('shotsieve.denoiseLook')")


def test_an_old_saved_level_becomes_an_amount(ui):
    ui.page.evaluate("localStorage.removeItem('shotsieve.denoiseLook'); localStorage.setItem('shotsieve.denoiseLevel', 'high')")
    ui.page.reload()
    ui.page.wait_for_selector(".cell")
    open_loupe(ui)
    ui.page.click("#lz-denoise .dn-more")
    assert ui.page.input_value("#lz-denoise .dn-menu input[data-key=amount]") == "75"
    ui.page.evaluate("localStorage.removeItem('shotsieve.denoiseLevel')")


def test_badge_says_basic_without_the_model(browser, dshoot, tmp_path):
    dest = tmp_path / "shoot"
    shutil.copytree(dshoot, dest)
    s = Server(dest, env={"SHOTSIEVE_DENOISE_BACKEND": "basic"})
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    try:
        u = Ui(ctx.new_page(), s).open()
        open_loupe(u)
        u.key("d")
        wait_state(u, "basic")
        assert u.page.inner_text("#lz-denoise .dn-badge") == "Basic"
        u.page.click("#lz-denoise .dn-more")
        u.page.wait_for_selector("#lz-denoise .dn-get")  # offers the AI model
        u.check()
    finally:
        ctx.close()
        s.stop()


def test_d_is_not_a_global_key_outside_the_loupe(ui):
    ui.select("a.jpg")
    ui.key("d")  # grid: nothing happens, no error
    assert ui.page.is_hidden("#overlay-loupe")


# ---- T26: RawNIND for Bayer RAW files ------------------------------------------------------------

RAW_FIXTURE = "tests/fixtures/generated/raw/panasonic_lx1.dng"


@pytest.fixture(scope="module")
def raw_shoot(tmp_path_factory, gen_dir):
    from pathlib import Path

    from shotsieve.models import rawnind

    if not rawnind.available():
        pytest.skip("RawNIND model not present")
    base = tmp_path_factory.mktemp("dnraw")
    folder = base / "shoot"
    folder.mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / RAW_FIXTURE, folder / "r.dng")
    Image.fromarray(_noisy_photo(gen_dir, 7)).save(folder / "j.jpg", quality=95)
    with Cache.for_folder(folder) as c:
        c.save_decisions([_row(folder / "r.dng", "keep", 0, True), _row(folder / "j.jpg", "keep", 1, True)])
    # the app's model folder WITHOUT the NAFNet files: a RAW must still be denoised, a JPEG offered the download
    models = base / "models"
    models.mkdir()
    for f in (Path(__file__).resolve().parents[1] / "models").iterdir():
        if f.is_file() and not f.name.startswith("nafnet"):
            (models / f.name).symlink_to(f)
    return folder, models


@pytest.fixture()
def raw_ui(browser, raw_shoot, tmp_path):
    folder, models = raw_shoot
    dest = tmp_path / "shoot"
    shutil.copytree(folder, dest)
    s = Server(dest, env={"SHOTSIEVE_MODELS_DIR": str(models)})
    ctx = browser.new_context(viewport={"width": 1500, "height": 900})
    u = Ui(ctx.new_page(), s).open()
    yield u
    try:
        u.check()
    finally:
        ctx.close()
        s.stop()


def test_a_raw_gets_the_ai_raw_badge_and_no_download_offer(raw_ui):
    ui = raw_ui
    open_loupe(ui, "r.dng")
    ui.key("d")
    wait_state(ui, "ai")
    wait_src(ui, "/api/denoise/")
    assert ui.page.inner_text("#lz-denoise .dn-badge") == "AI RAW"
    assert ui.page.get_attribute("#lz-denoise", "data-engine") == "rawnind"
    ui.page.click("#lz-denoise .dn-more")
    ui.page.wait_for_selector("#lz-denoise .dn-menu:not([hidden])")
    assert "RawNIND" in ui.page.inner_text("#lz-denoise .dn-info")
    assert ui.page.locator("#lz-denoise .dn-get").count() == 0  # a RAW never needs the NAFNet download
    ui.page.keyboard.press("Escape")


def test_a_jpeg_without_nafnet_stays_basic_and_keeps_the_download_offer(raw_ui):
    ui = raw_ui
    open_loupe(ui, "j.jpg")
    ui.key("d")
    wait_state(ui, "basic")
    assert ui.page.inner_text("#lz-denoise .dn-badge") == "Basic"
    ui.page.click("#lz-denoise .dn-more")
    ui.page.wait_for_selector("#lz-denoise .dn-menu:not([hidden])")
    assert ui.page.locator("#lz-denoise .dn-get").count() == 1


def test_the_main_view_button_says_ai_raw_for_a_raw(raw_ui):
    ui = raw_ui
    ui.select("r.dng")
    ui.page.click("#btn-dn-main")
    ui.page.wait_for_function("document.querySelector('#btn-dn-main .dn-badge').textContent === 'AI RAW'", timeout=90000)
    ui.page.click("#btn-dn-main")
    ui.page.wait_for_function("document.querySelector('#btn-dn-main .dn-badge').textContent === 'Off'")
