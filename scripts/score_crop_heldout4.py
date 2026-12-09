"""Score the independent T22 crop held-out set #4 (tests/fixtures/crop4) EXACTLY ONCE.

Refuses to run if tests/fixtures/crop4_heldout_result.json already exists. Verifies the label and
harness sha256 first and calls the frozen harness v3 `tests/crop_eval.py` unchanged. The point
prompts of set #4 are stored by the labeller in `point_clicks.json` (pixels, inside the intended
subject); only this script reads that side file: it swaps the click given to `point_subject`
(the harness would otherwise compute its own click point from the label boxes)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import crop_eval as ce  # noqa: E402

from shotsieve.config import Settings  # noqa: E402

CROP4 = ROOT / "tests" / "fixtures" / "crop4"
RESULT = ROOT / "tests" / "fixtures" / "crop4_heldout_result.json"
HARNESS_SHA = "d1e88ac42443dc720254140bda128654a9bbf97338a1e3e992cb703fbbbbd2de"
LABELS_SHA = "b04f453fe8fcf396800d55dffcee566031f333c32d87133bb01411405d453381"
# Same Commons source as a TRAIN image (crop/animal_04, crop/horizon_01): never scored.
EXCLUDED = {"animal_07.jpg", "horizon_02.jpg"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_fingerprint() -> str:
    src = ROOT / "src" / "shotsieve"
    files = sorted((src / "pipeline").glob("crop*.py")) + [
        src / "models" / "patch_features.py", src / "models" / "object_detect.py"]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def main() -> None:
    if RESULT.exists():
        sys.exit("held-out #4 already scored: refusing to score again")
    lab_sha = sha(CROP4 / "crop_labels.json")
    assert lab_sha == LABELS_SHA == (CROP4 / "crop_labels.sha256").read_text().split()[0]
    assert sha(ROOT / "tests" / "crop_eval.py") == HARNESS_SHA, "harness changed"
    labels = json.loads((CROP4 / "crop_labels.json").read_text())
    labels = {k: v for k, v in labels.items() if k not in EXCLUDED}
    clicks = json.loads((CROP4 / "point_clicks.json").read_text())
    used: list[str] = []
    real_point = ce.pcrop.point_subject

    def point_subject(folder, cache, fid, path, px, py, settings):
        name = Path(path).name
        if name in clicks:
            w, h = labels[name]["w"], labels[name]["h"]
            cx, cy = clicks[name]["point_px"]
            px, py = cx / w, cy / h
            used.append(name)
        return real_point(folder, cache, fid, path, px, py, settings)

    ce.pcrop.point_subject = point_subject
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "shoot"
        f.mkdir()
        for n in labels:
            shutil.copy(CROP4 / "real" / n, f / n)
        env = ce.Env(f, sorted(labels), Settings())
        try:
            st = ce.evaluate(env, sorted(labels), labels)
        finally:
            env.close()
    ver = ce.verdicts(st)
    quality = {k: (st[k] >= v if op == ">=" else st[k] <= v)
               for k, (op, v) in ce.QUALITY_TARGETS.items()}
    out = {
        "date": dt.date.today().isoformat(), "labels_sha256": lab_sha,
        "harness_sha256": HARNESS_SHA, "code_fingerprint": code_fingerprint(),
        "n_images": len(labels), "excluded": sorted(EXCLUDED), "point_clicks_used": sorted(used),
        "metrics": st, "verdicts": ver, "quality_targets": quality,
    }
    RESULT.write_text(json.dumps(out, indent=1, default=float))
    skip = ("fails", "ref_iou_top1", "ref_iou_centre")
    print(json.dumps({k: v for k, v in st.items() if k not in skip}, indent=1, default=float))
    print(ver, quality)
    print(*st["fails"], sep="\n")


if __name__ == "__main__":
    main()
