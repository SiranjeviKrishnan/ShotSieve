#!/usr/bin/env python
# ruff: noqa: E501, E741
"""Blind A/B helper for the denoise look (T27). Dev tool, not part of the app.

  uv run python scripts/denoise_ab.py FILE_OR_FOLDER [...] [--crops 3] [--size 900] [--amount 50]
                                       [--detail 35] [--out DIR] [--no-open]

For every RAW (Bayer; read only, decoded in memory) it renders crops at 100 % twice: OLD (the v0.1
look: 8-bit pipeline, Medium blend, no sharpening) and NEW (the current look at --amount / --detail),
puts them side by side with a RANDOM left / right, opens the picture and asks which one looks more
natural / better. Answers are appended to `choices.jsonl` in the output folder; at the end a tally of
new vs old is printed. The key (which side was new) is only written to the log after you answer.

Output folder (default: a `shotsieve_ab` folder in the system temp directory) gets the side-by-side
JPEGs (named by a hash, never by the file name) and the log. Nothing is written next to the photos.
Answer with  l  (left), r (right), s (same / cannot tell), q (quit).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

RAW_EXT = {".arw", ".cr2", ".cr3", ".nef", ".raf", ".rw2", ".orf", ".dng", ".pef", ".srw"}


def _old_gamma():
    v = np.arange(4096, dtype=np.float64) / 4095.0
    g = np.where(v <= 0.018, 4.5 * v, 1.099 * np.power(np.maximum(v, 1e-12), 0.45) - 0.099)
    return np.clip(np.round(g * 255.0), 0, 255).astype(np.uint8)


_OLD_G = _old_gamma()


def _old_to_srgb8(rows, M, tone, y0=0, x0=0):
    a = np.ascontiguousarray(rows.transpose(1, 2, 0), dtype=np.float32)
    lin = cv2.transform(a, M)
    np.clip(lin, 0.0, 1.0, out=lin)
    u8 = _OLD_G[(lin * 4095.0 + 0.5).astype(np.uint16)]
    return cv2.LUT(u8, tone) if tone is not None else u8


def _old_tone(img8, tone, y0=0, x0=0):
    return cv2.LUT(img8, tone)


def _old_alphas(sigma: float) -> tuple[float, float]:
    k = float(np.clip((sigma - 1.5) / 1.5, 0.0, 1.0))
    scale = float(np.clip(sigma / 6.0, 0.25 + 0.25 * k, 1.0))
    return 0.8 * scale, 1.0 * (0.3 + 0.7 * float(np.clip((sigma - 1.5) / 2.0, 0.0, 1.0)))


def render_pair(path: Path, box, amount: int, detail: int):
    """(old, new) uint8 crops of the same box. The old look is rebuilt by swapping the colour
    functions of the RawNIND module for frozen copies of the 8-bit ones."""
    from shotsieve.io.preview import load_full
    from shotsieve.models import denoise as engine
    from shotsieve.models import look
    from shotsieve.models import rawnind as rn

    full = load_full(path)
    base = rn.render_base(path, full, box)
    den = rn.render(path, full, box)
    sigma = float(engine.effective_sigma(rn.render_base(path, full), None))
    new = look.blend_u8(base, den, amount, detail, sigma)
    saved = rn.to_srgb8, rn.tone_gamma8
    rn.to_srgb8, rn.tone_gamma8 = _old_to_srgb8, _old_tone
    try:
        rn._PARAMS.clear()
        base_o = rn.render_base(path, full, box)
        den_o = rn.render(path, full, box)
    finally:
        rn.to_srgb8, rn.tone_gamma8 = saved
        rn._PARAMS.clear()
    a_l, a_c = _old_alphas(sigma)
    old = np.clip(
        engine.blend_luma_chroma(base_o.astype(np.float32), den_o.astype(np.float32), a_l, a_c)
        + 0.5,
        0,
        255,
    ).astype(np.uint8)
    return old, new, full.shape[:2]


def files(args) -> list[Path]:
    out: list[Path] = []
    for a in args:
        p = Path(a).expanduser()
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() in RAW_EXT) if p.is_dir() else [p]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--crops", type=int, default=3, help="crops per file")
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--amount", type=int, default=50)
    ap.add_argument("--detail", type=int, default=35)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "shotsieve_ab"))
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    log = out / "choices.jsonl"
    tally = {"new": 0, "old": 0, "same": 0}
    print(
        f"output folder: {out}\nl / r = which side looks better and more natural, s = same, q = quit"
    )
    for f in files(a.inputs):
        fid = hashlib.sha256(str(f).encode()).hexdigest()[:8]
        for k in range(a.crops):
            try:
                from shotsieve.io.preview import load_full

                h, w = load_full(f).shape[:2]
            except Exception as exc:  # noqa: BLE001
                print(f"skip {fid}: {exc}")
                break
            s = min(a.size, h, w)
            x0 = int(rng.uniform(0.1, 0.9) * max(1, w - s))
            y0 = int(rng.uniform(0.1, 0.9) * max(1, h - s))
            try:
                old, new, _ = render_pair(f, (x0, y0, x0 + s, y0 + s), a.amount, a.detail)
            except Exception as exc:  # noqa: BLE001
                print(f"skip {fid}: {exc}")
                break
            new_left = rng.random() < 0.5
            left, right = (new, old) if new_left else (old, new)
            sheet = np.concatenate([left, np.full((s, 8, 3), 20, np.uint8), right], axis=1)
            png = out / f"ab_{fid}_{k}.jpg"
            cv2.imwrite(
                str(png), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
            )
            if not a.no_open:
                subprocess.run(["open", str(png)], check=False)
            ans = ""
            while ans not in ("l", "r", "s", "q"):
                ans = input(f"[{fid} crop {k + 1}] better side? (l/r/s/q) ").strip().lower()[:1]
            if ans == "q":
                print("tally", tally)
                return
            pick = "same" if ans == "s" else ("new" if (ans == "l") == new_left else "old")
            tally[pick] += 1
            with log.open("a") as fh:
                fh.write(
                    json.dumps({"id": fid, "crop": k, "box": [x0, y0, s], "new_left": new_left,
                                "answer": ans, "pick": pick, "amount": a.amount, "detail": a.detail})
                    + "\n"
                )  # fmt: skip
    print("tally (new / old / same):", tally, "| log:", log)


if __name__ == "__main__":
    main()
