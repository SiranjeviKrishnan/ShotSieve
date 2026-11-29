"""A cropped pixel copy of a JPEG/HEIC master, for editors that ignore sidecar crops.

Lightroom reads no XMP crop for JPEG/HEIC files, so "Apply crop" writes a new file
`<shoot>/shotsieve_edits/<same sub-folder>/<stem>_crop.jpg`: JPEG quality 95, 4:4:4, the EXIF and
the colour profile of the master, Orientation = 1 with the pixels rotated to match, and a comment
marker that says the file is ours (and which crop version it shows). The master is only read.
Only a file that carries our marker is ever replaced or removed; removal goes to the Trash.
"""

from __future__ import annotations

import os
from pathlib import Path

from shotsieve.pipeline import crop_geom as g

MARK = b"shotsieve-crop"
SUFFIX = "_crop"
QUALITY = 95
COPY_EXTS = frozenset({".jpg", ".jpeg", ".heic", ".heif"})


def is_copy_source(path: str | Path) -> bool:
    return Path(path).suffix.lower() in COPY_EXTS


def copy_path(folder: str | Path, master: str | Path, root: str | Path | None = None) -> Path:
    """Where the cropped copy of `master` goes (mirrors the sub-folder inside the shoot)."""
    base = Path(root) if root else Path(folder) / "shotsieve_edits"
    rel = Path(os.path.relpath(Path(master).parent, folder))
    return base / rel / f"{Path(master).stem}{SUFFIX}.jpg"


def _comment(path: Path) -> bytes | None:
    from PIL import Image

    try:
        with Image.open(path) as im:
            c = im.info.get("comment")
    except Exception:  # noqa: BLE001 - not an image we can read: not ours
        return None
    return c if isinstance(c, bytes) else None


def is_ours(path: str | Path) -> bool:
    c = _comment(Path(path))
    return bool(c) and c.startswith(MARK)


def copy_version(path: str | Path) -> int | None:
    """The crop version a copy of ours shows, else None."""
    c = _comment(Path(path))
    if not c or not c.startswith(MARK):
        return None
    try:
        return int(c.split(b" v", 1)[1].split()[0])
    except (IndexError, ValueError):
        return None


def is_current(dst: Path, src: Path, version: int) -> bool:
    try:
        return copy_version(dst) == version and dst.stat().st_mtime >= src.stat().st_mtime
    except OSError:
        return False


def write_copy(src: str | Path, dst: str | Path, rect: g.Rect, version: int) -> tuple[int, int]:
    """Crop `src` to `rect` (display-normalised) and save it as `dst`; returns (w, h) in pixels."""
    from PIL import Image, ImageOps

    src, dst = Path(src), Path(dst)
    if src.suffix.lower() in (".heic", ".heif"):
        import pillow_heif

        pillow_heif.register_heif_opener()
    with Image.open(src) as im:
        im.load()
        exif = im.getexif()
        icc = im.info.get("icc_profile")
        upright = ImageOps.exif_transpose(im)  # pixels rotated to match the orientation
        if upright.mode not in ("RGB", "L"):
            upright = upright.convert("RGB")
        w, h = upright.size
        x0, y0, x1, y1 = g.rect_to_px(rect, w, h)
        out = upright.crop((x0, y0, x1, y1))
    exif[0x0112] = 1
    try:  # the Exif sub-IFD pixel dimensions describe the new file
        sub = exif.get_ifd(0x8769)
        if 0xA002 in sub:
            sub[0xA002], sub[0xA003] = out.width, out.height
    except Exception:  # noqa: BLE001 - odd sub-IFD: leave it
        pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        out.save(
            tmp,
            "JPEG",
            quality=QUALITY,
            subsampling=0,
            exif=exif.tobytes(),
            icc_profile=icc,
            comment=MARK + b" v%d" % version,
        )
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return out.width, out.height
