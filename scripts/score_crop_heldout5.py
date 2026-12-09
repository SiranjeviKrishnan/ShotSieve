"""Score the independent T22 crop held-out set #5 (tests/fixtures/crop5) EXACTLY ONCE.

Refuses to run if tests/fixtures/crop5_heldout_result.json already exists. Verifies the label,
click and harness sha256 first and calls the frozen harness v3 `tests/crop_eval.py` unchanged
(file on disk). The labeller gives one click per must subject (`point_clicks.json`, #5 protocol);
they are mapped to their subjects with the same in-memory patch the train eval uses
(`scripts/eval_crop_train.py`, `--click-map subject`)."""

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
sys.path.insert(0, str(ROOT / "scripts"))

from tests import crop_eval as ce  # noqa: E402

from eval_crop_train import install_clicks  # noqa: E402
from shotsieve.config import Settings  # noqa: E402

CROP5 = ROOT / "tests" / "fixtures" / "crop5"
RESULT = ROOT / "tests" / "fixtures" / "crop5_heldout_result.json"
HARNESS_SHA = "d1e88ac42443dc720254140bda128654a9bbf97338a1e3e992cb703fbbbbd2de"
LABELS_SHA = "e6079a8c7a1a964e03884ff2f17e78bc3750ed018e6cefa12d9c005db08a73e8"
CLICKS_SHA = "44cf7a154a2b0915a7585605126d2c604237b5f8af261ea4ad252da0dd45247b"
TAG = "crop5"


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
        sys.exit("held-out #5 already scored: refusing to score again")
    lab_sha, clk_sha = sha(CROP5 / "crop_labels.json"), sha(CROP5 / "point_clicks.json")
    assert lab_sha == LABELS_SHA == (CROP5 / "crop_labels.sha256").read_text().split()[0]
    assert clk_sha == CLICKS_SHA == (CROP5 / "point_clicks.sha256").read_text().split()[0]
    assert sha(ROOT / "tests" / "crop_eval.py") == HARNESS_SHA, "harness changed"
    raw = json.loads((CROP5 / "crop_labels.json").read_text())
    clicks = json.loads((CROP5 / "point_clicks.json").read_text())
    labels = {f"{TAG}__{n}": v for n, v in raw.items()}
    clk = install_clicks(labels, "subject", {TAG: clicks})
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "shoot"
        f.mkdir()
        for n in raw:
            shutil.copy(CROP5 / "real" / n, f / f"{TAG}__{n}")
        names = sorted(labels)
        env = ce.Env(f, names, Settings())
        try:
            st = ce.evaluate(env, names, labels)
        finally:
            env.close()
    ver = ce.verdicts(st)
    quality = {k: (st[k] >= v if op == ">=" else st[k] <= v)
               for k, (op, v) in ce.QUALITY_TARGETS.items()}
    out = {
        "date": dt.date.today().isoformat(), "labels_sha256": lab_sha, "clicks_sha256": clk_sha,
        "harness_sha256": HARNESS_SHA, "code_fingerprint": code_fingerprint(),
        "n_images": len(labels), "clicks_applied": len(clk.applied),
        "clicks_unmatched": sorted(set(clk.unmatched)),
        "metrics": st, "verdicts": ver, "quality_targets": quality,
    }
    RESULT.write_text(json.dumps(out, indent=1, default=float))
    skip = ("fails", "ref_iou_top1", "ref_iou_centre")
    print(json.dumps({k: v for k, v in st.items() if k not in skip}, indent=1, default=float))
    print(ver, quality)
    print(*st["fails"], sep="\n")


if __name__ == "__main__":
    main()
