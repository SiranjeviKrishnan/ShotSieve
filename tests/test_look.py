"""T27 natural denoise: the look blend (`models.look`) and the float / dithered colour path."""

from __future__ import annotations

import numpy as np

from shotsieve.models import denoise as engine
from shotsieve.models import look
from shotsieve.models import rawnind as rn


def _pair(seed=0, shape=(96, 120)):
    rng = np.random.default_rng(seed)
    clean = np.tile(np.linspace(40, 200, shape[1], dtype=np.float32), (shape[0], 1))[..., None]
    clean = np.repeat(clean, 3, 2)
    noisy = clean + rng.normal(0, 8, clean.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8), np.clip(clean, 0, 255).astype(np.uint8)


def test_resolve_snaps_and_maps_old_levels():
    assert look.resolve() == (50, 35)
    assert look.resolve("low") == (30, 35) and look.resolve("high") == (75, 35)
    assert look.resolve("low", 62, 41) == (60, 40)  # an amount wins over a level; both snap to 5
    assert look.resolve(None, 140, -5) == (100, 0)
    assert look.token(60, 40) == "a60d40"


def test_amount_zero_is_exactly_the_normal_picture():
    noisy, clean = _pair()
    out = look.blend_u8(noisy, clean, 0, 35, sigma=8.0)
    assert np.array_equal(out, noisy)


def test_amount_is_monotonic_and_chroma_is_never_taken_in_full():
    noisy, clean = _pair()
    ch = []
    err = []
    for a in (0, 25, 50, 75, 100):
        out = look.blend_u8(noisy, clean, a, 0, sigma=8.0)
        err.append(float(np.abs(out.astype(float) - clean).mean()))
        ch.append(look.alphas(a, 8.0)[1])
    assert err == sorted(err, reverse=True) and ch == sorted(ch) and max(ch) <= 0.95


def test_detail_keeps_fine_noise_and_grain():
    noisy, clean = _pair()
    lo = look.blend_u8(noisy, clean, 100, 0, sigma=8.0).astype(float)
    hi = look.blend_u8(noisy, clean, 100, 100, sigma=8.0).astype(float)
    assert (hi - clean).std() > (lo - clean).std() + 1.0  # detail 100 leaves the pixel-scale noise


def test_a_clean_low_iso_photo_is_left_almost_alone():
    noisy, clean = _pair()
    quiet = look.blend_u8(noisy, clean, 100, 35, sigma=0.8).astype(float)
    assert np.abs(quiet - noisy).mean() < 1.0
    assert look.alphas(100, 0.8)[0] < 0.1 < look.alphas(100, 4.5)[0]


def test_sharpening_follows_the_amount_and_is_luma_only():
    rng = np.random.default_rng(1)
    base = np.zeros((64, 64, 3), np.float32)
    base[:, 32:] = 100.0
    base += 20.0
    den = cv2_blur(base)
    out = look.blend_u8(base.astype(np.uint8), den.astype(np.uint8), 100, 0, sigma=4.5).astype(
        float
    )
    # the edge of the blurred render comes back steeper than the blurred render itself
    assert np.abs(np.diff(out[32, 28:36, 1])).max() > np.abs(np.diff(den[32, 28:36, 1])).max()
    # equal change in the three channels: no colour is made by the sharpening
    assert np.abs(out[..., 0] - out[..., 1]).max() <= 1.5 and rng is not None


def cv2_blur(a):
    import cv2

    return cv2.GaussianBlur(a, (0, 0), 1.5)


def test_fit_factor_lightens_a_downscaled_picture():
    assert look.fit_factor(6000, 6000) == 1.0
    assert look.fit_factor(6000, 1500) < 0.6 and look.fit_factor(6000, 100) >= 0.35


def test_chunked_blend_equals_one_piece():
    noisy, clean = _pair(shape=(700, 40))  # taller than the 256-row chunk
    a = look.blend_u8(noisy, clean, 60, 40, sigma=6.0)
    old = look.STEP
    look.STEP = 10_000
    try:
        b = look.blend_u8(noisy, clean, 60, 40, sigma=6.0)
    finally:
        look.STEP = old
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_strength_scale_near_off_zone():
    assert engine.strength_scale(0.8) < 0.08 and engine.strength_scale(5.0) == 1.0


# ---- the colour path: no posterization, position-stable dither ---------------------------------


def _steep_tone():
    g = np.arange(256, dtype=np.float32)
    c = np.clip(255 * (0.5 + 1.6 * (g / 255 - 0.5)), 0, 255)  # slope 1.6: an 8-bit LUT skips codes
    return np.round(c).astype(np.uint8)[:, None, None].repeat(3, 2)


def test_to_srgb8_leaves_no_gaps_through_a_steep_tone_curve():
    x = np.linspace(0.02, 0.45, 4096, dtype=np.float32)
    rows = np.broadcast_to(x, (3, 4, 4096)).copy()
    out = rn.to_srgb8(rows, np.eye(3, dtype=np.float32), _steep_tone())[..., 1]
    codes = np.unique(out)
    assert len(codes) >= 0.98 * (int(out.max()) - int(out.min()) + 1)
    legacy = _steep_tone()[:, 0, 1][
        np.clip(
            np.round(255 * np.where(x <= 0.018, 4.5 * x, 1.099 * x**0.45 - 0.099)), 0, 255
        ).astype(int)
    ]
    assert len(np.unique(legacy)) < 0.8 * (
        int(legacy.max()) - int(legacy.min()) + 1
    )  # what it fixes


def test_dither_depends_on_the_absolute_position_only():
    rng = np.random.default_rng(2)
    rows = rng.uniform(0.05, 0.6, (3, 300, 400)).astype(np.float32)
    eye, tone = np.eye(3, dtype=np.float32), _steep_tone()
    whole = rn.to_srgb8(rows, eye, tone, 0, 0)
    part = rn.to_srgb8(rows[:, 130:210, 60:300], eye, tone, 130, 60)
    assert np.array_equal(whole[130:210, 60:300], part)


def test_tone_gamma8_matches_the_tone_curve_without_gaps():
    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (4, 256, 3)).copy()
    out = rn.tone_gamma8(ramp, _steep_tone(), 0, 0)[..., 1]
    want = _steep_tone()[:, 0, 1].astype(float)
    assert np.abs(out[0].astype(float) - want).max() <= 3.0
