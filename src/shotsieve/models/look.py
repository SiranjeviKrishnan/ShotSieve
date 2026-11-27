"""The look of a denoised view (T27): how the denoiser's output is mixed into the normal picture.

Both engines (RawNIND on the raw mosaic, NAFNet / OpenCV on a rendered picture) hand over a fully
denoised picture `den` next to the normal picture `off` (same geometry). This module turns the two
into what the viewer shows, the way a modern AI denoise looks rather than a filter:

* **Amount** (0..100, default 50): the share of the denoiser's luminance change that is taken. It is
  scaled by the measured noise of the photo (a clean low-ISO file is left almost alone) and by a
  Fit factor (a downsized picture has already lost most of its noise).
* **Detail** (0..100, default 35): how much of the fine (pixel-scale) luminance change is NOT taken,
  so a little natural grain and texture stays. 0 = the plain model output, 100 = only the coarse
  blotches go.
* **Colour**: its own share (about 0.65 at the default amount, never 1.0): colour mottling goes,
  real colour texture stays. Not a slider.
* **Sharpening**: a light luminance-only unsharp mask (radius ~0.9 px) after the blend, scaled by
  the amount so that Amount 0 is exactly the normal picture. Denoisers soften; the normal picture is
  camera-sharpened, so without this the A/B reads as "filtered".

Everything works in row chunks (24 MP never needs full-size float arrays) with a few rows of halo
for the blurs, so a region is the same picture as the crop of the full image to within the halo.
Old saved levels (low / medium / high) map to amounts (`LEVEL_AMOUNT`).
"""

from __future__ import annotations

import cv2
import numpy as np

LOOK_VERSION = 1  # part of every denoise cache key: bump when the look of a result changes
DEFAULT_AMOUNT = 50
DEFAULT_DETAIL = 35
LEVEL_AMOUNT = {"low": 30, "medium": 50, "high": 75}  # the old three levels, as amounts
AMOUNT_STEP = 5  # amount / detail are snapped to this grid: a dragged slider cannot flood the cache
DETAIL_STEP = 5
CHROMA_GAIN = 1.6  # colour share = CHROMA_GAIN x amount, at most CHROMA_MAX (never a full removal)
CHROMA_MAX = 0.92
SPLIT_SIGMA = 1.5  # px: the luminance change is split at this scale into coarse and fine parts
SHARP_SIGMA = 0.9  # px: unsharp-mask radius
CORE_K = 0.5  # coring threshold of the sharpening, x the noise level
SHARP_K = 0.55  # unsharp amount at full strength (tuned against the normal view's acutance)
HALO = 6  # rows of context around a chunk
STEP = 256
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _snap(v: float, step: int) -> int:
    return int(min(100, max(0, round(float(v) / step) * step)))


def resolve(
    level: str | None = None, amount: float | None = None, detail: float | None = None
) -> tuple[int, int]:
    """(amount, detail) from the API arguments: `amount` wins over an old `level`; both snap."""
    a = amount if amount is not None else LEVEL_AMOUNT.get(level or "", DEFAULT_AMOUNT)
    d = DEFAULT_DETAIL if detail is None else detail
    return _snap(a, AMOUNT_STEP), _snap(d, DETAIL_STEP)


def token(amount: int, detail: int) -> str:
    """The part of a cache file name that says which look it is."""
    return f"a{amount}d{detail}"


def fit_factor(full_px: int, shown_px: int) -> float:
    """Strength share of a Fit picture of `shown_px` (long edge) of a photo of `full_px` px:
    shrinking by s averages noise down by ~sqrt(s) already, so the same strength over-cleans it."""
    s = max(1.0, full_px / max(1, shown_px))
    return float(np.clip(1.0 / np.sqrt(s), 0.35, 1.0))


def alphas(amount: float, sigma: float, fit: float = 1.0) -> tuple[float, float]:
    """(luma, chroma) shares of the denoiser's change for this amount and noise level."""
    from shotsieve.models.denoise import strength_scale

    a = float(amount) / 100.0
    luma = a**0.8  # a slightly lifted slider: 50 takes ~57 % of the denoiser's luminance change
    ramp = float(np.clip((sigma - 1.2) / 2.3, 0.0, 1.0))
    chroma = min(CHROMA_MAX, CHROMA_GAIN * a) * (0.1 + 0.9 * ramp)
    return luma * strength_scale(sigma) * fit, chroma * fit


def sharp_k(luma_alpha: float) -> float:
    """Unsharp amount: proportional to the denoising applied (none denoised, none sharpened)."""
    return SHARP_K * float(np.clip(luma_alpha, 0.0, 1.0))


def blend_chunk(
    off: np.ndarray,
    den: np.ndarray,
    a_luma: float,
    a_chroma: float,
    detail: float,
    k_sharp: float,
    core: float = 0.0,
) -> np.ndarray:
    """float32 (h, w, 3) `off` and `den` (0..255) -> the mixed, sharpened float32 picture."""
    d = den - off
    dl0 = d @ _LUMA
    dl = dl0
    if detail > 0:
        lo = cv2.GaussianBlur(dl0, (0, 0), SPLIT_SIGMA)
        dl = lo + (1.0 - detail / 100.0) * (dl0 - lo)
    d *= a_chroma  # chroma part: a_chroma * (d - dl0), luma part: a_luma * dl
    d += ((a_luma * dl) - a_chroma * dl0)[..., None]
    res = off + d
    if k_sharp > 0:
        lum = res @ _LUMA
        hp = lum - cv2.GaussianBlur(lum, (0, 0), SHARP_SIGMA)
        if core > 0:  # coring: what is no stronger than the leftover noise is not sharpened
            hp = np.sign(hp) * np.maximum(np.abs(hp) - core, 0.0)
        res += (k_sharp * hp)[..., None]
    return res


def blend_u8(
    off: np.ndarray,
    den: np.ndarray,
    amount: float,
    detail: float,
    sigma: float,
    fit: float = 1.0,
) -> np.ndarray:
    """The viewer picture from the normal picture `off` and the denoised one `den` (uint8 RGB,
    same shape)."""
    a_l, a_c = alphas(amount, sigma, fit)
    k = sharp_k(a_l)
    core = CORE_K * float(sigma) * (1.0 - 0.5 * min(1.0, a_l))
    out = np.empty(off.shape, np.uint8)
    h = off.shape[0]
    for r in range(0, h, STEP):
        lo, hi = max(0, r - HALO), min(h, r + STEP + HALO)
        res = blend_chunk(
            off[lo:hi].astype(np.float32), den[lo:hi].astype(np.float32), a_l, a_c, detail, k, core
        )
        out[r : r + STEP] = np.clip(res[r - lo : r - lo + STEP] + 0.5, 0, 255).astype(np.uint8)
    return out
