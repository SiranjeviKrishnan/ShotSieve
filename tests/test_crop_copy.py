"""T29 step A: the cropped pixel copy of a JPEG/HEIC master (Lightroom-ready)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from shotsieve.io import cropcopy
from shotsieve.pipeline import crop_geom as g


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_jpeg(path: Path, size=(400, 300), orientation=1, icc=None, quality=92) -> Path:
    rng = np.random.default_rng(1)
    arr = (rng.random((size[1], size[0], 3)) * 255).astype("uint8")
    arr[:, : size[0] // 2, 0] = 250  # left half red-ish: tells rotations apart
    im = Image.fromarray(arr)
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = "TestCam"
    kw = {"icc_profile": icc} if icc else {}
    im.save(path, "JPEG", quality=quality, exif=exif.tobytes(), **kw)
    return path


def test_copy_size_ratio_exif_and_original_untouched(tmp_path):
    src = make_jpeg(tmp_path / "a.jpg", (400, 300))
    before = sha(src)
    rect = g.Rect(0.1, 0.2, 0.7, 0.8)  # 240 x 180
    dst = cropcopy.copy_path(tmp_path, src)
    assert dst == tmp_path / "shotsieve_edits" / "a_crop.jpg"
    w, h = cropcopy.write_copy(src, dst, rect, 3)
    assert (w, h) == (240, 180)
    with Image.open(dst) as im:
        assert im.size == (240, 180) and im.format == "JPEG"
        ex = im.getexif()
        assert ex[0x0112] == 1 and ex[0x010F] == "TestCam"
    assert cropcopy.is_ours(dst) and cropcopy.copy_version(dst) == 3
    assert sha(src) == before
    assert not cropcopy.is_ours(src)


@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_orientation_is_baked_into_the_pixels(tmp_path, orientation):
    src = make_jpeg(tmp_path / "o.jpg", (400, 300), orientation)
    before = sha(src)
    # the display frame of 6/8 is 300 x 400; take the top half of the DISPLAYED photo
    rect = g.Rect(0.0, 0.0, 1.0, 0.5)
    dst = tmp_path / "out" / "o_crop.jpg"
    w, h = cropcopy.write_copy(src, dst, rect, 1)
    dw, dh = (300, 400) if orientation in (6, 8) else (400, 300)
    assert (w, h) == (dw, dh // 2)
    with Image.open(dst) as im:
        assert im.size == (w, h) and im.getexif()[0x0112] == 1
    with Image.open(src) as im:  # the displayed photo, cropped by hand
        from PIL import ImageOps

        want = np.asarray(ImageOps.exif_transpose(im).crop((0, 0, dw, dh // 2))).astype(int)
    got = np.asarray(Image.open(dst)).astype(int)
    assert np.abs(want - got).mean() < 12  # same content (JPEG re-encode noise only)
    assert sha(src) == before


def test_icc_profile_is_kept(tmp_path):
    from PIL import ImageCms

    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    src = make_jpeg(tmp_path / "p.jpg", icc=icc)
    dst = tmp_path / "p_crop.jpg"
    cropcopy.write_copy(src, dst, g.Rect(0, 0, 0.5, 0.5), 1)
    with Image.open(dst) as im:
        assert im.info.get("icc_profile") == icc


def test_quality_is_95(tmp_path):
    src = make_jpeg(tmp_path / "q.jpg", (800, 600))
    dst = tmp_path / "q_crop.jpg"
    cropcopy.write_copy(src, dst, g.Rect(0, 0, 1, 1), 1)
    with Image.open(dst) as im:
        q = im.quantization[0]
    assert max(q) <= 12  # the q95 table (q75 reaches 50+)


def test_heic_master_becomes_a_jpeg(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    src = tmp_path / "h.heic"
    arr = (np.random.default_rng(2).random((200, 300, 3)) * 255).astype("uint8")
    Image.fromarray(arr).save(src, "HEIF")
    dst = cropcopy.copy_path(tmp_path, src)
    assert dst.name == "h_crop.jpg"
    w, h = cropcopy.write_copy(src, dst, g.Rect(0.0, 0.0, 0.5, 1.0), 2)
    assert (w, h) == (150, 200)
    with Image.open(dst) as im:
        assert im.format == "JPEG" and im.getexif()[0x0112] == 1


def test_sub_folder_is_mirrored(tmp_path):
    sub = tmp_path / "day1"
    sub.mkdir()
    src = make_jpeg(sub / "x.jpg")
    assert cropcopy.copy_path(tmp_path, src) == tmp_path / "shotsieve_edits" / "day1" / "x_crop.jpg"


def test_foreign_file_is_not_ours(tmp_path):
    p = tmp_path / "f.jpg"
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG", comment=b"someone else")
    p.write_bytes(buf.getvalue())
    assert not cropcopy.is_ours(p) and cropcopy.copy_version(p) is None
