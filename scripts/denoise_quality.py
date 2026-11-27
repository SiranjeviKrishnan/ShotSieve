#!/usr/bin/env python
# ruff: noqa: E501, E741
"""Dev-only measurements for the denoise look (T27). Not part of the app, no extra dependencies.

  uv run python scripts/denoise_quality.py --tag after  --out docs/denoise_quality_after.json
  uv run python scripts/denoise_quality.py --tag before --out ...   (run from a checkout of the old code)

Synthetic part: a linear-light chart (slanted edge, dead-leaves texture, a flat patch, a gradient, a
coloured dead-leaves texture) is mosaicked (RGGB), given Poisson-Gaussian noise and run through the
real RawNIND network. The result is rendered the old way (frozen copy of the 8-bit pipeline and the
old Low / Medium / High blend) and the current way (`models.look`), and measured:

  mtf50         slanted-edge MTF50 (cycles / px, known edge line, 0.25 px oversampling)
  tex_mtf       dead-leaves texture MTF: |cross spectrum with the clean scene| / clean power, in bands
  nps           noise power on the flat patch: residual std, and HF / LF power ratio (spectrum shape)
  post          gradient patch: share of the code range that is used, mean flat run (px) of the
                column-median profile (posterization = few codes, long runs)
  acutance      mean luma gradient on edge + texture, relative to the Off picture (noisy base)
  chroma_corr   correlation of the output's colour (R-G, B-G) with the clean scene on coloured texture

Real part: the CC0 raws in tests/fixtures (and any extra file given with --extra, decoded read-only,
reported under a hashed id only): acutance vs the viewer's Off picture, flat-block std, histogram gaps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
N = 1024
A_NOISE, B_NOISE = 3e-3, 1e-5  # Poisson-Gaussian: var = A x + B (about ISO 6400 on a small sensor)
CAM_BLUR = 0.8  # px: what the lens / AA filter does before the sampling


# ---- synthetic scene --------------------------------------------------------------------------


def _leaves(h: int, w: int, rng, colour: bool, rmin=2.0, rmax=60.0, n=2600) -> np.ndarray:
    ss = 2
    img = np.full((h * ss, w * ss, 3), 0.25, np.float32)
    for _ in range(n):
        r = rmin * (rmax / rmin) ** (rng.random() ** 1.6) * ss
        x, y = rng.random() * w * ss, rng.random() * h * ss
        v = 0.04 + 0.6 * rng.random()
        c = (v * (0.6 + 0.8 * rng.random(3)) if colour else np.full(3, v)).astype(np.float32)
        cv2.circle(img, (int(x), int(y)), int(r), c.tolist(), -1, cv2.LINE_AA)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def scene(seed=1) -> tuple[np.ndarray, dict]:
    """(N, N, 3) clean linear scene (before the camera blur) and the geometry of its parts."""
    rng = np.random.default_rng(seed)
    s = np.full((N, N, 3), 0.18, np.float32)
    ss, h = 4, N // 2
    yy, xx = np.mgrid[0 : h * ss, 0 : h * ss].astype(np.float32) / ss
    th = np.deg2rad(5.0)
    d = (xx - h / 2) * np.cos(th) - (yy - h / 2) * np.sin(th)
    edge = np.where(d > 0, 0.55, 0.07).astype(np.float32)
    s[:h, :h] = cv2.resize(np.repeat(edge[..., None], 3, 2), (h, h), interpolation=cv2.INTER_AREA)
    s[:h, h:] = _leaves(h, h, rng, False)
    s[h:, h:] = _leaves(h, h, rng, True, 3.0, 50.0, 1800)
    ramp = np.linspace(0.15, 0.21, h, dtype=np.float32)[None, :, None]
    s[h + h // 2 :, :h] = ramp
    s[h : h + h // 2, :h] = 0.18
    s = cv2.GaussianBlur(s, (0, 0), CAM_BLUR)
    geo = {"th": th, "h": h}
    return s, geo


def mosaic_noise(s: np.ndarray, seed=2) -> np.ndarray:
    """RGGB mosaic (N, N) of the scene with noise, 0..1 float32."""
    rng = np.random.default_rng(seed)
    m = np.empty((N, N), np.float32)
    m[0::2, 0::2], m[0::2, 1::2] = s[0::2, 0::2, 0], s[0::2, 1::2, 1]
    m[1::2, 0::2], m[1::2, 1::2] = s[1::2, 0::2, 1], s[1::2, 1::2, 2]
    return np.clip(
        m + rng.normal(0, 1, m.shape).astype(np.float32) * np.sqrt(A_NOISE * m + B_NOISE), 0, 1
    )


def pack(m: np.ndarray) -> np.ndarray:
    return np.stack([m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2]]).astype(np.float32)


def demosaic(m: np.ndarray) -> np.ndarray:
    """(3, N, N) linear RGB, OpenCV edge-aware demosaic of an RGGB mosaic."""
    u = np.clip(m * 65535 + 0.5, 0, 65535).astype(np.uint16)
    rgb = cv2.cvtColor(u, cv2.COLOR_BAYER_BG2RGB_EA).astype(np.float32) / 65535.0
    return rgb.transpose(2, 0, 1)


# ---- frozen copy of the old (T26 / v0.1) pipeline ---------------------------------------------


def _old_gamma():
    v = np.arange(4096, dtype=np.float64) / 4095.0
    g = np.where(v <= 0.018, 4.5 * v, 1.099 * np.power(np.maximum(v, 1e-12), 0.45) - 0.099)
    return np.clip(np.round(g * 255.0), 0, 255).astype(np.uint8)


_OLD_G = _old_gamma()


def old_to_srgb8(rows: np.ndarray, tone=None) -> np.ndarray:
    a = np.ascontiguousarray(rows.transpose(1, 2, 0), dtype=np.float32)
    np.clip(a, 0.0, 1.0, out=a)
    u8 = _OLD_G[(a * 4095.0 + 0.5).astype(np.uint16)]
    return cv2.LUT(u8, tone) if tone is not None else u8


def old_strength(sigma: float) -> float:
    k = float(np.clip((sigma - 1.5) / 1.5, 0.0, 1.0))
    floor = 0.25 + 0.25 * k
    return float(np.clip(sigma / 6.0, floor, 1.0))


def old_blend(off: np.ndarray, den: np.ndarray, level: str, sigma: float) -> np.ndarray:
    al = {"low": 0.5, "medium": 0.8, "high": 1.0}[level] * old_strength(sigma)
    ac = {"low": 0.9, "medium": 1.0, "high": 1.0}[level] * (
        0.3 + 0.7 * float(np.clip((sigma - 1.5) / 2.0, 0.0, 1.0))
    )
    a_c = 1.0 * ac if level != "low" else 1.0 * ac  # RawNIND CHROMA was 1.0 at every level
    o, d = off.astype(np.float32), den.astype(np.float32)
    dd = d - o
    dl = (dd @ LUMA)[..., None]
    return np.clip(o + al * dl + a_c * (dd - dl) + 0.5, 0, 255).astype(np.uint8)


# ---- metrics ----------------------------------------------------------------------------------


def luma(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float32) @ LUMA


def mtf50(l: np.ndarray, geo: dict) -> float:
    h, th = geo["h"], geo["th"]
    m = 150
    c = h // 2
    sub = l[c - m : c + m, c - m : c + m]
    yy, xx = np.mgrid[-m:m, -m:m].astype(np.float32)
    d = xx * np.cos(th) - yy * np.sin(th)
    bins = np.round(d * 4).astype(int)
    lo = bins.min()
    idx = (bins - lo).ravel()
    esf = np.bincount(idx, sub.ravel()) / np.maximum(np.bincount(idx), 1)
    esf = esf[8:-8]
    lsf = np.diff(esf) * np.hamming(len(esf) - 1)
    sp = np.abs(np.fft.rfft(lsf, 4096))
    sp /= sp[0]
    f = np.fft.rfftfreq(4096, 0.25)
    below = np.nonzero(sp < 0.5)[0]
    if not len(below):
        return float(f[-1])
    i = below[0]
    return float(np.interp(0.5, [sp[i], sp[i - 1]], [f[i], f[i - 1]]))


def _radial(p2: np.ndarray, bands):
    n = p2.shape[0]
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    r = np.hypot(fx, fy)
    return [float(p2[(r >= a) & (r < b)].mean()) for a, b in bands]


BANDS = [(0.03, 0.08), (0.08, 0.16), (0.16, 0.28), (0.28, 0.45)]


def tex_mtf(out_l: np.ndarray, truth_l: np.ndarray) -> list[float]:
    n = 256
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    acc_xy, acc_xx = 0, 0
    for oy in (0, 256):
        o = out_l[oy : oy + n, 512:768] if oy + n <= 512 else out_l[oy : oy + n, 512:768]
        t = truth_l[oy : oy + n, 512:768]
        fo = np.fft.fft2((o - o.mean()) * win)
        ft = np.fft.fft2((t - t.mean()) * win)
        acc_xy = acc_xy + np.conj(ft) * fo
        acc_xx = acc_xx + np.abs(ft) ** 2
    return [
        a / b for a, b in zip(_radial(np.abs(acc_xy), BANDS), _radial(acc_xx, BANDS), strict=True)
    ]


def nps(out_l: np.ndarray, truth_l: np.ndarray, geo: dict) -> dict:
    h = geo["h"]
    r = (out_l - truth_l)[h : h + 256, 0:256] if False else (out_l - truth_l)[h : h + h // 2, :h]
    r = r[:256, :256]
    r = r - r.mean()
    p = np.abs(np.fft.fft2(r * np.outer(np.hanning(256), np.hanning(256)))) ** 2
    lf, hf = _radial(p, [(0.02, 0.1), (0.3, 0.5)])
    return {"std": float(r.std()), "hf_lf": float(hf / lf)}


def posterization(out: np.ndarray, geo: dict) -> dict:
    h = geo["h"]
    g = out[h + h // 2 : h + h // 2 + 200, 40 : h - 40, 1]
    prof = np.median(g, axis=0)
    codes = np.unique(g)
    span = int(g.max() - g.min()) + 1
    runs = np.diff(np.flatnonzero(np.diff(prof) != 0))
    return {
        "codes_used": float(len(codes) / span),
        "mean_flat_run": float(runs.mean()) if len(runs) else float(len(prof)),
    }


def grad_mean(l: np.ndarray) -> float:
    gx = cv2.Sobel(l, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(l, cv2.CV_32F, 0, 1)
    return float(np.hypot(gx, gy).mean())


def acutance(out: np.ndarray, off: np.ndarray, geo: dict) -> float:
    h = geo["h"]
    reg = (slice(0, h), slice(0, N))
    return grad_mean(luma(out)[reg]) / grad_mean(luma(off)[reg])


def chroma_corr(out: np.ndarray, truth: np.ndarray, geo: dict) -> float:
    h = geo["h"]
    sl = (slice(h + 8, N - 8), slice(h + 8, N - 8))

    def ch(a):
        a = a.astype(np.float32)
        return np.stack([a[..., 0] - a[..., 1], a[..., 2] - a[..., 1]], -1)[sl]

    a, b = ch(out).ravel(), ch(truth).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def measure(out, off, truth, geo) -> dict:
    ol, tl = luma(out), luma(truth)
    return {
        "mtf50": round(mtf50(ol, geo), 3),
        "tex_mtf": [round(v, 3) for v in tex_mtf(ol, tl)],
        "nps": {k: round(v, 3) for k, v in nps(ol, tl, geo).items()},
        "post": {k: round(v, 3) for k, v in posterization(out, geo).items()},
        "acutance": round(acutance(out, off, geo), 3),
        "chroma_corr": round(chroma_corr(out, truth, geo), 3),
    }


def stage_posterization() -> dict:
    """The conversion stage alone: a smooth linear gradient (4096 px) through a realistic contrast
    tone curve. Reports the share of output codes in [min, max] that never occur (histogram gaps)
    and the RMS error against the float result (levels)."""
    from shotsieve.models import rawnind as rn

    x = np.linspace(0.015, 0.45, 4096, dtype=np.float32)
    rows = np.broadcast_to(x, (3, 8, 4096)).copy()
    g = np.arange(256, dtype=np.float32) / 255.0
    curve = np.clip(
        255
        * (
            g + 0.18 * np.sin(2 * np.pi * g) * -1 * 0.5 + 0.25 * (g - 0.5) * (1 - np.abs(2 * g - 1))
        ),
        0,
        255,
    )
    tone = np.round(curve).astype(np.uint8)[:, None, None].repeat(3, 2)
    ideal = np.interp(
        np.where(x <= 0.018, 4.5 * x, 1.099 * x**0.45 - 0.099) * 255, np.arange(256), curve[:,]
    ).astype(np.float32)
    if hasattr(rn, "tone_gamma8"):
        out = rn.to_srgb8(rows, np.eye(3, dtype=np.float32), tone)[..., 1]
    else:
        out = old_to_srgb8(rows, tone)[..., 1]
    codes = np.unique(out)
    span = int(out.max() - out.min()) + 1
    err = float(np.sqrt(((out.astype(np.float32) - ideal[None, :]) ** 2).mean()))
    return {"gap_share": round(1 - len(codes) / span, 3), "rms_err": round(err, 3)}


# ---- synthetic run ----------------------------------------------------------------------------


def run_synthetic() -> dict:
    from shotsieve.models import denoise as engine
    from shotsieve.models import rawnind as rn

    s, geo = scene()
    m = mosaic_noise(s)
    pk = pack(m)
    base_lin = demosaic(m)
    truth_lin = s.transpose(2, 0, 1)
    with rn.holder().use() as net:
        y = net.tile(np.ascontiguousarray(pk))
    sin = float(rn.binned_rgb(pk).sum()) * 4.0
    den_lin = y * (sin / float(y.sum()))
    new = hasattr(rn, "tone_gamma8")
    M = np.eye(3, dtype=np.float32)
    if new:
        t8 = lambda r: rn.to_srgb8(r, M, None)  # noqa: E731
    else:
        t8 = old_to_srgb8
    off, den, truth = t8(base_lin), t8(den_lin), t8(truth_lin)
    sigma = float(engine.effective_sigma(off, 6400))
    res = {
        "sigma": round(sigma, 2),
        "stage_post": stage_posterization(),
        "off": measure(off, off, truth, geo),
    }
    for lv in ("low", "medium", "high"):
        res[f"old_{lv}"] = measure(old_blend(off, den, lv, sigma), off, truth, geo)
    res["model_full"] = measure(den, off, truth, geo)
    try:
        from shotsieve.models import look
    except ImportError:
        return res
    for am, dt in ((30, 35), (50, 35), (75, 35), (100, 35), (100, 0), (50, 0), (50, 70)):
        res[f"new_a{am}_d{dt}"] = measure(look.blend_u8(off, den, am, dt, sigma), off, truth, geo)
    return res


# ---- real raws --------------------------------------------------------------------------------


def _flat_block(l: np.ndarray, b=96) -> tuple[int, int]:
    g = cv2.GaussianBlur(
        np.hypot(cv2.Sobel(l, cv2.CV_32F, 1, 0), cv2.Sobel(l, cv2.CV_32F, 0, 1)), (0, 0), 8
    )
    gs = (
        g[: g.shape[0] // b * b, : g.shape[1] // b * b]
        .reshape(g.shape[0] // b, b, -1, b)
        .mean((1, 3))
    )
    iy, ix = np.unravel_index(int(np.argmin(gs)), gs.shape)
    return iy * b, ix * b


def real_one(path: Path, size=1400) -> dict:
    from shotsieve.io.preview import load_full
    from shotsieve.models import denoise as engine
    from shotsieve.models import rawnind as rn

    try:
        from shotsieve.io.exif import read_meta

        iso = read_meta(str(path)).iso
    except Exception:  # noqa: BLE001
        iso = None
    full = load_full(path)
    h, w = full.shape[:2]
    y0, x0 = (h - size) // 2, (w - size) // 2
    box = (x0, y0, min(w, x0 + size), min(h, y0 + size))
    t = time.perf_counter()
    den = rn.render(path, full, box)
    t_den = time.perf_counter() - t
    base = rn.render_base(path, full, box)
    sigma = float(engine.effective_sigma(base, iso))  # the app measures it on the blend base
    out: dict = {"iso": iso, "sigma": round(sigma, 2), "render_s": round(t_den, 2)}
    try:
        from shotsieve.models import look

        variants = {
            f"new_a{a}_d{d}": look.blend_u8(base, den, a, d, sigma)
            for a, d in ((50, 35), (100, 35))
        }
    except ImportError:
        variants = {}
        for lv in ("medium", "high"):
            a_l, a_c = rn.alphas(lv, sigma)
            variants[f"old_{lv}"] = np.clip(
                engine.blend_luma_chroma(base.astype(np.float32), den.astype(np.float32), a_l, a_c)
                + 0.5,
                0,
                255,
            ).astype(np.uint8)
    fy, fx = _flat_block(luma(base))
    for name, img in {"off_base": base, **variants}.items():
        l = luma(img)
        blk = l[fy : fy + 96, fx : fx + 96]
        lo, hi = np.percentile(l, [1, 99])
        hist = np.bincount(np.round(l).astype(int).ravel(), minlength=256)[int(lo) : int(hi) + 1]
        out[name] = {
            "acutance_vs_off": round(grad_mean(l) / grad_mean(luma(base)), 3),
            "flat_std": round(float((blk - blk.mean()).std()), 3),
            "hist_gap_share": round(float((hist == 0).mean()), 4),
        }
    return out


def hashed(p: Path) -> str:
    return hashlib.sha256(str(p).encode()).hexdigest()[:10]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="after")
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--extra", nargs="*", default=[], help="extra raws, decoded read-only, hashed ids"
    )
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args()
    res = {"tag": a.tag, "synthetic": run_synthetic(), "real": {}}
    if not a.no_real:
        for p in sorted((ROOT / "tests" / "fixtures" / "generated" / "raw").glob("*.dng")):
            res["real"][p.name] = real_one(p)
        for e in a.extra:
            res["real"]["extra_" + hashed(Path(e))] = real_one(Path(e))
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
