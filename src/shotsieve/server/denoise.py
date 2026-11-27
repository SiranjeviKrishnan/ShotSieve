"""Denoise for the loupe / compare (T23f): `/api/denoise/*`, registered from `create_app`.

View only: the original is never written. Denoised copies are JPEGs under
`<shoot>/.shotsieve/denoise/` (LRU-pruned like `/api/full`), keyed by image id + source mtime +
amount + detail + backend + engine VERSION (a changed blend never reuses an old result), so a
changed
original, a new strength or a freshly installed model starts clean.

Two engines (T26): a Bayer RAW file goes through RawNIND UtNet2 on the raw mosaic
(`models.rawnind`, bundled with the app, never a download); every other file (JPEG / HEIC / PNG /
TIFF, X-Trans and other non-Bayer RAWs, a RAW+JPEG pair, whose picture is the JPEG) goes through
NAFNet (optional model group `denoise`) or the OpenCV fallback. The engine is chosen per image
(`_engine_for`); its id is in every cache file name and in the `X-Denoise-Backend` header
("rawnind" | "ai" | "basic").

  GET /api/denoise/status[?image_id&folder]  model installed? backend, provider, memory state;
                                             with an image, the engine that image gets
  POST /api/denoise/warm                     load + compile the model in the background (no-op
                                             while a cull runs or when it is not installed)
  GET /api/denoise/{id}?amount&detail&w|bw&bh   the Fit picture (the viewer bucket image) denoised
  GET /api/denoise/{id}/region?amount&detail&x0&y0&x1&y1
                                             a viewport region of the FULL-resolution image
                                             (0..1 of the frame), denoised on the native pixels
  GET /api/denoise/{id}/full?amount&detail   the whole full-resolution image denoised (background)
  (amount 0-100 default 50, detail 0-100 default 35; old level=low|medium|high still works)

Region requests jump the queue: a running whole-image job pauses between tiles while one is
waiting. The cull and its decisions are not involved."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image

from shotsieve.io.formats import split_virtual
from shotsieve.io.preview import PreviewError, load_full
from shotsieve.io.viewer import VIEW_QUALITY, bucket_for, encode_jpeg
from shotsieve.log import get_logger
from shotsieve.models import denoise as engine
from shotsieve.models import look, rawnind

log = get_logger("denoise")

CACHE_CAP = 1024**3  # bytes of denoised JPEGs kept per shoot (LRU)
REGION_SNAP = 64  # region boxes are widened to this grid so a small pan re-uses the cache
REGION_MAX_PX = 6_000_000  # a viewport region above this is cropped around its centre
REGION_MARGIN = 32  # context pixels denoised around a region and discarded
ARRAY_KEEP_S = 45.0  # the decoded full-resolution array of the last image stays this long

_LEVEL_Q = Query(None, pattern="^(low|medium|high)$")  # the old three levels (an `amount` wins)
_AMOUNT_Q = Query(None, ge=0, le=100)
_DETAIL_Q = Query(None, ge=0, le=100)

_full_lock = threading.Lock()  # one whole-image denoise at a time
_decode_lock = threading.Lock()
_urgent = 0  # region requests waiting / running: whole-image jobs pause for them
_urgent_lock = threading.Lock()
_recent_full: deque[tuple] = deque(maxlen=2)  # the (compare) full jobs still wanted
_ARRAY: dict[str, Any] = {"key": None, "rgb": None, "t": 0.0, "timer": None}
_DEN: dict[str, Any] = {"key": None, "rgb": None, "t": 0.0}  # the RawNIND render of the last RAW
_BASE: dict[str, Any] = {
    "key": None,
    "rgb": None,
    "t": 0.0,
}  # its blend base: our own demosaic, same geometry
_den_lock = threading.Lock()  # guards _DEN (short holds only: a region request takes it too)
_base_job_lock = threading.Lock()
_den_job_lock = threading.Lock()  # one whole-image RawNIND render at a time (held while rendering)
_SIGMA: dict[tuple, float] = {}
_ISO: dict[tuple, int | None] = {}
_warm_lock = threading.Lock()


def _backend() -> str:
    return "ai" if engine.available() else "basic"


def _engine_for(source: Path, mtime: int, size: tuple[int, int] | None) -> str:
    """The engine an image gets: "rawnind" for a Bayer RAW whose displayed frame registers with the
    sensor (`size` = displayed (w, h)), else NAFNet ("ai") or the OpenCV fallback ("basic")."""
    if rawnind.available() and rawnind.supports(
        source, None if size is None else (size[1], size[0]), mtime
    ):
        return "rawnind"
    return _backend()


def _token(be: str) -> str:
    """The backend part of a cache file name: RawNIND carries its own version."""
    return f"rawnind{rawnind.VERSION}" if be == "rawnind" else be


def _raw_blend(
    base: np.ndarray,
    den: np.ndarray,
    amount: int,
    detail: int,
    sigma: float,
    shape: tuple[int, int] | None = None,
    fit: float = 1.0,
) -> np.ndarray:
    """Blend the RawNIND render `den` into `base` (our own demosaic of the same raw data, the same
    geometry; see `_base_full`), both brought to `shape` (the Fit picture's size) when given."""
    if shape is not None:
        base, den = (
            a
            if a.shape[:2] == shape
            else cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
            for a in (base, den)
        )
    return look.blend_u8(base, den, amount, detail, sigma, fit)


def _den_full(source: Path, mtime: int, off: np.ndarray, pause=None, cancel=None) -> np.ndarray:
    """The RawNIND render of the whole image in the frame of `off`, level independent, kept for a
    short while so Fit, regions and the full image of one viewing session share one model run."""
    key = (str(source), mtime)

    def cached() -> np.ndarray | None:
        with _den_lock:
            if _DEN["key"] == key and _DEN["rgb"] is not None:
                _DEN["t"] = time.monotonic()
                return _DEN["rgb"]
        return None

    if (hit := cached()) is not None:
        return hit
    # The render runs OUTSIDE `_den_lock`: it pauses for waiting region requests (`pause`), and a
    # region request reads `_DEN` under that lock, so holding it here would deadlock the two.
    with _den_job_lock:
        if (hit := cached()) is not None:
            return hit
        den = rawnind.render(source, off, mtime=mtime, pause=pause, cancel=cancel)
        with _den_lock:
            _DEN.update(key=key, rgb=den, t=time.monotonic())
        _arm_release()
        return den


def _pause() -> None:
    while _urgent:
        time.sleep(0.01)


def _full_rgb(source: Path, mtime: int) -> np.ndarray:
    """The decoded full-resolution image (same frame as /api/full), kept briefly in memory so the
    region requests of one viewing session do not decode a 24 MP RAW each time."""
    key = (str(source), mtime)
    with _decode_lock:
        if _ARRAY["key"] == key and _ARRAY["rgb"] is not None:
            _ARRAY["t"] = time.monotonic()
            return _ARRAY["rgb"]
        _ARRAY.update(key=None, rgb=None)
        rgb = load_full(source)
        _ARRAY.update(key=key, rgb=rgb, t=time.monotonic())
        _arm_release()
        return rgb


def prefetch(source: Path, mtime: int) -> None:
    """Decode the full-resolution image in the background (a RAW demosaic is ~1 s) while the Fit
    picture is being denoised, so the first viewport region after a zoom does not wait for it."""
    if _ARRAY["key"] == (str(source), mtime):
        return

    def run() -> None:
        with contextlib.suppress(Exception):
            _full_rgb(source, mtime)

    threading.Thread(target=run, name="denoise-prefetch", daemon=True).start()


def _base_full(source: Path, mtime: int, off: np.ndarray) -> np.ndarray:
    """The blend base of a RAW (`rawnind.render_base`): our own demosaic in the geometry of the
    RawNIND render, never the distortion-corrected picture the viewer shows without denoising."""
    key = (str(source), mtime)
    with _den_lock:
        if _BASE["key"] == key and _BASE["rgb"] is not None:
            _BASE["t"] = time.monotonic()
            return _BASE["rgb"]
    with _base_job_lock:
        with _den_lock:
            if _BASE["key"] == key and _BASE["rgb"] is not None:
                return _BASE["rgb"]
        base = rawnind.render_base(source, off, mtime=mtime)
        with _den_lock:
            _BASE.update(key=key, rgb=base, t=time.monotonic())
        _arm_release()
        return base


def _arm_release() -> None:
    if _ARRAY["timer"] is not None:
        _ARRAY["timer"].cancel()
    t = threading.Timer(ARRAY_KEEP_S, _release_array)
    t.daemon = True
    _ARRAY["timer"] = t
    t.start()


def _release_array() -> None:
    with _decode_lock:
        if time.monotonic() - _ARRAY["t"] < ARRAY_KEEP_S - 0.5:
            _arm_release()
            return
        _ARRAY.update(key=None, rgb=None, timer=None)
    with _den_lock:
        recent = max(_DEN["t"], _BASE["t"])
        if (_DEN["rgb"] is not None or _BASE["rgb"] is not None) and (
            time.monotonic() - recent < ARRAY_KEEP_S - 0.5
        ):
            keep = True  # the RawNIND render of the last RAW is still in use: look again later
        else:
            keep = False
            _DEN.update(key=None, rgb=None)
        _BASE.update(key=None, rgb=None)
    if keep:
        _arm_release()
        return
    rawnind.release_scene()
    from shotsieve.models.idle import _trim

    _trim()


def release_all() -> None:
    """Drop the cached array and the model session (tests, shutdown)."""
    with _decode_lock:
        if _ARRAY["timer"] is not None:
            _ARRAY["timer"].cancel()
        _ARRAY.update(key=None, rgb=None, timer=None)
    with _den_lock:
        _DEN.update(key=None, rgb=None)
        _BASE.update(key=None, rgb=None)
    engine.release()
    rawnind.release()


def _iso_of(master: str, mtime: int) -> int | None:
    key = (master, mtime)
    if key not in _ISO:
        try:
            from shotsieve.io.exif import read_meta

            _ISO[key] = read_meta(master).iso
        except Exception:  # noqa: BLE001
            _ISO[key] = None
        if len(_ISO) > 5000:
            _ISO.clear()
    return _ISO[key]


def _sigma_for(rgb: np.ndarray, source: Path, mtime: int, master: str, kind: str = "") -> float:
    """The noise level of a photo (8-bit levels), measured once on the full-resolution pixels of
    `rgb`: for a RAW (`kind` "raw") on the blend base (our own demosaic, which is what the denoised
    view is mixed into, far noisier than a camera-processed picture), else on the viewer image."""
    key = (str(source), mtime, kind)
    if key not in _SIGMA:
        _SIGMA[key] = engine.effective_sigma(rgb, _iso_of(master, mtime))
        if len(_SIGMA) > 5000:
            _SIGMA.clear()
    return _SIGMA[key]


def _prune(cache_dir: Path, keep: Path, cap: int) -> None:
    try:
        files = [(f, f.stat()) for f in cache_dir.glob("*.jpg") if f != keep]
    except OSError:
        return
    total = sum(st.st_size for _, st in files)
    with contextlib.suppress(OSError):
        total += keep.stat().st_size
    for f, st in sorted(files, key=lambda x: x[1].st_mtime_ns):  # hits touch mtime: oldest = LRU
        if total <= cap:
            break
        with contextlib.suppress(OSError):
            f.unlink()
            total -= st.st_size


def _write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    _prune(dest.parent, dest, CACHE_CAP)


def _hit(dest: Path) -> bool:
    if dest.exists():
        with contextlib.suppress(OSError):
            os.utime(dest)  # LRU touch
        return True
    return False


def _jpeg_response(dest: Path, backend: str, extra: dict[str, str] | None = None) -> FileResponse:
    headers = {"Cache-Control": "max-age=86400, immutable", "X-Denoise-Backend": backend}
    headers.update(extra or {})
    return FileResponse(dest, media_type="image/jpeg", headers=headers)


def register(app: FastAPI, state: Any) -> None:
    from shotsieve.server.app import (
        _full_source,
        _image_file,
        _image_size,
        _path_of,
        validate_folder,
    )

    def prep(folder: str | None, image_id: int) -> tuple[Path, Path, int, str]:
        f = validate_folder(folder, state)
        master = _path_of(f, image_id)
        if split_virtual(master) is not None:
            raise HTTPException(422, "videos cannot be denoised")
        source, mtime = _full_source(f, image_id)
        return f, source, mtime, master

    def guard(fn):  # decode / model errors become 422, a superseded job 409
        try:
            return fn()
        except engine.Cancelled as exc:
            raise HTTPException(409, "superseded by a newer request") from exc
        except (PreviewError, OSError, ValueError) as exc:
            raise HTTPException(422, f"cannot denoise: {exc}") from exc

    @app.get("/api/denoise/status")
    def status(image_id: int | None = None, folder: str | None = None) -> dict[str, Any]:
        from shotsieve.models.registry import MODEL_SPECS

        spec, raw = MODEL_SPECS["nafnet_sidd"], MODEL_SPECS["rawnind_utnet2"]
        out: dict[str, Any] = {
            "model": {"name": spec.name, "installed": engine.available(), "bytes": spec.size,
                      "license": spec.license, "group": spec.group},
            "raw_model": {"name": raw.name, "installed": rawnind.available(), "bytes": raw.size,
                          "license": raw.license, "group": raw.group},
            "backend": _backend(), "loaded": engine.loaded() or rawnind.loaded(),
            "levels": list(engine.LEVELS),
            "amount": look.DEFAULT_AMOUNT, "detail": look.DEFAULT_DETAIL,
            "look_version": look.LOOK_VERSION,
        }  # fmt: skip
        if image_id is not None:  # the engine this image gets (the UI badge and the download offer)
            f = validate_folder(folder, state)
            master = _path_of(f, image_id)
            if split_virtual(master) is not None:
                raise HTTPException(422, "videos cannot be denoised")
            source, mtime = _full_source(f, image_id)
            out["engine"] = _engine_for(source, mtime, _image_size(f, image_id))
        return out

    @app.post("/api/denoise/warm", status_code=202)
    def warm() -> dict[str, Any]:
        """Warm the model (CoreML compile) in the background when the loupe opens, so the first
        press of D is fast. Never while a cull runs; the session idle-unloads as usual."""
        if not (engine.available() or rawnind.available()):
            return {"warming": False, "reason": "no model"}
        with state.lock:
            if state.active is not None and state.active.state in ("queued", "running"):
                return {"warming": False, "reason": "cull running"}
        if (engine.loaded() or not engine.available()) and (
            rawnind.loaded() or not rawnind.available()
        ):
            return {"warming": False, "reason": "loaded"}
        if _warm_lock.acquire(blocking=False):

            def run() -> None:
                try:
                    if rawnind.available() and not rawnind.loaded():
                        rawnind.warm()
                    if engine.available() and not engine.loaded():
                        engine.warm()
                finally:
                    _warm_lock.release()

            threading.Thread(target=run, name="denoise-warm", daemon=True).start()
        return {"warming": True}

    def raw_pixels(source, mtime, full, box):
        """The RawNIND render of `box` = (x0, y0, x1, y1) (whole image: box None) in the frame of
        `full`: sliced from the cached whole-image render when there is one, else rendered alone."""
        key = (str(source), mtime)
        with _den_lock:
            den = _DEN["rgb"] if _DEN["key"] == key else None
        if den is not None:
            return den if box is None else den[box[1] : box[3], box[0] : box[2]]
        return rawnind.render(source, full, box, mtime=mtime)

    @app.get("/api/denoise/{image_id}/region")
    def region(
        image_id: int,
        x0: float = Query(..., ge=0, le=1), y0: float = Query(..., ge=0, le=1),
        x1: float = Query(..., ge=0, le=1), y1: float = Query(..., ge=0, le=1),
        level: str | None = _LEVEL_Q,
        amount: int | None = _AMOUNT_Q,
        detail: int | None = _DETAIL_Q,
        folder: str | None = None,
    ) -> FileResponse:  # fmt: skip
        """A box of the full-resolution frame (fractions 0..1) denoised on its native pixels."""
        global _urgent
        f, source, mtime, master = prep(folder, image_id)
        iw, ih = _image_size(f, image_id)
        px0, px1 = sorted((int(x0 * iw), int(np.ceil(x1 * iw))))
        py0, py1 = sorted((int(y0 * ih), int(np.ceil(y1 * ih))))
        if px1 - px0 < 8 or py1 - py0 < 8:
            raise HTTPException(422, "empty region")
        if (px1 - px0) * (py1 - py0) > REGION_MAX_PX:  # keep the middle of an over-large request
            k = (REGION_MAX_PX / ((px1 - px0) * (py1 - py0))) ** 0.5
            cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
            hw, hh = (px1 - px0) * k / 2, (py1 - py0) * k / 2
            px0, px1, py0, py1 = int(cx - hw), int(cx + hw), int(cy - hh), int(cy + hh)
        g = REGION_SNAP  # widen to the grid
        px0, py0 = px0 // g * g, py0 // g * g
        px1, py1 = min(iw, -(-px1 // g) * g), min(ih, -(-py1 // g) * g)
        be = _engine_for(source, mtime, (iw, ih))
        am, dt = look.resolve(level, amount, detail)

        def dest_for(b: str) -> Path:
            return (f / ".shotsieve" / "denoise"
                    / f"r_{image_id}_{mtime}_v{engine.VERSION}_{look.token(am, dt)}_{_token(b)}"
                      f"_{px0}_{py0}_{px1}_{py1}.jpg")  # fmt: skip

        dest = dest_for(be)
        extra = {"X-Region": f"{px0},{py0},{px1},{py1}", "X-Image-Size": f"{iw},{ih}"}
        if _hit(dest):
            return _jpeg_response(dest, be, extra)
        with _urgent_lock:
            _urgent += 1
        try:

            def work() -> tuple[bytes, str]:
                full = _full_rgb(source, mtime)
                sigma = _sigma_for(full, source, mtime, master)
                if be == "rawnind":
                    try:
                        base_full = _base_full(source, mtime, full)  # first: libraw's peak
                        sigma = _sigma_for(base_full, source, mtime, master, "raw")
                        den = raw_pixels(source, mtime, full, (px0, py0, px1, py1))
                        base = base_full[py0:py1, px0:px1]
                        res = _raw_blend(base, den, am, dt, sigma)
                        return encode_jpeg(res, VIEW_QUALITY, icc=False), "rawnind"
                    except engine.Cancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        log.warning("RawNIND failed (%s); using %s", exc, _backend())
                ex0, ey0 = max(0, px0 - REGION_MARGIN), max(0, py0 - REGION_MARGIN)
                ex1, ey1 = min(iw, px1 + REGION_MARGIN), min(ih, py1 + REGION_MARGIN)
                crop = np.ascontiguousarray(full[ey0:ey1, ex0:ex1])
                out, used = engine.denoise(crop, sigma=sigma, amount=am, detail=dt)
                res = out[py0 - ey0 : py1 - ey0, px0 - ex0 : px1 - ex0]
                return encode_jpeg(np.ascontiguousarray(res), VIEW_QUALITY, icc=False), used

            data, used = guard(work)
        finally:
            with _urgent_lock:
                _urgent -= 1
        dest = dest_for(used)  # the model failed at run time: file it under what really made it
        _write(dest, data)
        return _jpeg_response(dest, used, extra)

    @app.get("/api/denoise/{image_id}/full")
    def full(
        image_id: int,
        level: str | None = _LEVEL_Q,
        amount: int | None = _AMOUNT_Q,
        detail: int | None = _DETAIL_Q,
        folder: str | None = None,
    ) -> FileResponse:
        """The whole full-resolution image denoised (cached; a minute-scale background job)."""
        f, source, mtime, master = prep(folder, image_id)
        be = _engine_for(source, mtime, _image_size(f, image_id))
        am, dt = look.resolve(level, amount, detail)

        def dest_for(b: str) -> Path:
            name = f"f_{image_id}_{mtime}_v{engine.VERSION}_{look.token(am, dt)}_{_token(b)}.jpg"
            return f / ".shotsieve" / "denoise" / name

        dest = dest_for(be)
        if _hit(dest):
            return _jpeg_response(dest, be)
        key = (image_id, mtime, am, dt)
        if key not in _recent_full:
            _recent_full.append(key)
        with _full_lock:
            if _hit(dest):
                return _jpeg_response(dest, be)

            def work() -> tuple[bytes, str]:
                rgb = _full_rgb(source, mtime)
                sigma = _sigma_for(rgb, source, mtime, master)
                if be == "rawnind":
                    try:
                        base = _base_full(source, mtime, rgb)
                        sigma = _sigma_for(base, source, mtime, master, "raw")
                        den = _den_full(
                            source, mtime, rgb, pause=_pause, cancel=lambda: key not in _recent_full
                        )
                        res = _raw_blend(base, den, am, dt, sigma)
                        return encode_jpeg(res, VIEW_QUALITY, icc=True), "rawnind"
                    except engine.Cancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        log.warning("RawNIND failed (%s); using %s", exc, _backend())
                out, used = engine.denoise(
                    rgb,
                    sigma=sigma,
                    amount=am,
                    detail=dt,
                    pause=_pause,
                    cancel=lambda: key not in _recent_full,
                )
                return encode_jpeg(out, VIEW_QUALITY, icc=True), used

            data, used = guard(work)
            dest = dest_for(used)
            _write(dest, data)
        return _jpeg_response(dest, used)

    @app.get("/api/denoise/{image_id}")
    def view(
        image_id: int,
        level: str | None = _LEVEL_Q,
        amount: int | None = _AMOUNT_Q,
        detail: int | None = _DETAIL_Q,
        w: int | None = Query(None, ge=64, le=100000),
        bw: int | None = Query(None, ge=64, le=100000),
        bh: int | None = Query(None, ge=64, le=100000),
        folder: str | None = None,
    ) -> FileResponse:
        """The Fit picture (the viewer image of that size) denoised. Above the top viewer bucket
        this is the whole full-resolution image (same as /full)."""
        f, source, mtime, master = prep(folder, image_id)
        prefetch(source, mtime)  # the zoomed-in regions will need the full-resolution pixels
        iw, ih = _image_size(f, image_id)
        if w is None and bw and bh:
            w = round(max(iw, ih) * min(1.0, bw / iw, bh / ih))
        edge = bucket_for(w)
        if edge is None:
            return full(image_id, level, amount, detail, folder)
        be = _engine_for(source, mtime, (iw, ih))
        am, dt = look.resolve(level, amount, detail)

        def dest_for(b: str) -> Path:
            tok = f"{look.token(am, dt)}_{_token(b)}"
            name = f"v_{image_id}_{mtime}_v{engine.VERSION}_{tok}_{edge}.jpg"
            return f / ".shotsieve" / "denoise" / name

        dest = dest_for(be)
        if _hit(dest):
            return _jpeg_response(dest, be)

        def work() -> tuple[bytes, str]:
            # one noise level per photo, measured on the full-resolution pixels (a downscaled
            # picture hides its noise): Fit, region and full all use the same strength
            full_rgb = _full_rgb(source, mtime)
            sigma = _sigma_for(full_rgb, source, mtime, master)
            src = _image_file(f, image_id, edge, "v", VIEW_QUALITY)  # the picture the loupe shows
            with Image.open(src) as im:
                rgb = np.asarray(im.convert("RGB"))
            fit = look.fit_factor(max(iw, ih), max(rgb.shape[:2]))
            if be == "rawnind":
                try:
                    base = _base_full(source, mtime, full_rgb)  # first: libraw's memory peak
                    sigma = _sigma_for(base, source, mtime, master, "raw")
                    den = _den_full(source, mtime, full_rgb, pause=_pause)
                    res = _raw_blend(base, den, am, dt, sigma, rgb.shape[:2], fit)
                    return encode_jpeg(res, VIEW_QUALITY, icc=True), "rawnind"
                except engine.Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    log.warning("RawNIND failed (%s); using %s", exc, _backend())
            out, used = engine.denoise(
                rgb, sigma=sigma, amount=am, detail=dt, pause=_pause, fit=fit
            )
            return encode_jpeg(out, VIEW_QUALITY, icc=True), used

        data, used = guard(work)
        dest = dest_for(used)
        _write(dest, data)
        return _jpeg_response(dest, used)
