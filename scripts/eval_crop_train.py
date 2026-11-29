"""T29: run the FROZEN harness v3 (`tests/crop_eval.py`, unchanged) over the enlarged TRAIN set.

Since 2026-11-29 the burned sets (held-out #1 = crop/held-out, #2 = crop2, #3 = crop3) are part of
TRAIN (user decision; they were scored once and are burned, so tuning on them is allowed). A NEW
independent held-out #4 will be the next unseen set. Images are copied once into a persistent
folder (default `data/tmp/crop_train_env`, git-ignored) as `<set>__<name>`, so the detection cache
is reused between runs; set CROP_EVAL_FRESH=1 to start over.

    uv run python scripts/eval_crop_train.py [--out FILE] [--sets crop,crop_h,crop2,crop3]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import crop_eval as ce  # noqa: E402

from shotsieve.config import Settings  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
SKIP = ("fails", "ref_iou_top1", "ref_iou_centre")


def sets() -> dict[str, tuple[Path, dict, set[str] | None]]:
    m1 = json.loads((FIX / "crop" / "manifest.json").read_text())
    out: dict[str, tuple[Path, dict, set[str] | None]] = {}
    for tag, split in (("crop", "train"), ("crop_h", "held-out")):
        names = {n for n, v in m1.items() if v.get("split") == split and "copy_of" not in v}
        lab = json.loads((FIX / "crop" / "crop_labels.json").read_text())
        out[tag] = (FIX / "crop", lab, names)
    for tag in ("crop2", "crop3"):
        out[tag] = (FIX / tag, json.loads((FIX / tag / "crop_labels.json").read_text()), None)
    return out


def build(root: Path, wanted: list[str]):
    folder = root / "shoot"
    if os.environ.get("CROP_EVAL_FRESH") and root.exists():
        shutil.rmtree(root)
    folder.mkdir(parents=True, exist_ok=True)
    labels: dict[str, dict] = {}
    groups: dict[str, list[str]] = {}
    for tag, (d, lab, keep) in sets().items():
        if tag not in wanted:
            continue
        for n, v in lab.items():
            if keep is not None and n not in keep:
                continue
            key = f"{tag}__{n}"
            dst = folder / key
            if not dst.exists():
                shutil.copy(d / "real" / n, dst)
            labels[key] = v
            groups.setdefault(tag, []).append(key)
    return folder, labels, groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--sets", default="crop,crop_h,crop2,crop3")
    ap.add_argument("--root", default=str(ROOT / "data" / "tmp" / "crop_train_env"))
    a = ap.parse_args()
    folder, labels, groups = build(Path(a.root), a.sets.split(","))
    clicks = json.loads((FIX / "crop3" / "point_clicks.json").read_text())
    real_point = ce.pcrop.point_subject

    def point_subject(fo, cache, fid, path, px, py, settings):
        n = Path(path).name
        if n.startswith("crop3__") and n[7:] in clicks:
            w, h = labels[n]["w"], labels[n]["h"]
            cx, cy = clicks[n[7:]]["point_px"]
            px, py = cx / w, cy / h
        return real_point(fo, cache, fid, path, px, py, settings)

    ce.pcrop.point_subject = point_subject
    env = ce.Env(folder, sorted(labels), Settings())
    res: dict[str, dict] = {}
    try:
        allnames = sorted(labels)
        res["ALL"] = ce.evaluate(env, allnames, labels)
        for tag, names in groups.items():
            res[tag] = ce.evaluate(env, sorted(names), labels)
    finally:
        env.close()
    keys = (
        "pairs",
        "containment",
        "containment_raw",
        "no_cut_without_warning",
        "silent_miss",
        "flagged_miss",
        "face_cut",
        "stranger_cut_rate",
        "stranger_pairs",
        "ref_best_rate",
        "ref_gap",
        "contain_gain",
        "person_recall",
        "click_rate",
        "point_contains_rate",
        "point_region_contains_rate",
        "point_iou_rate",
        "false_alarm_rate",
        "infeasible_flag_rate",
    )
    for tag, st in res.items():
        print(tag, {k: round(st[k], 3) for k in keys})
    full = res["ALL"]
    print("verdicts", ce.verdicts(full))
    print("silent:", [f for f in full["fails"] if "SILENT" in f])
    print("stranger pairs:", full["stranger_cut_pairs"])
    if a.out:
        Path(a.out).write_text(
            json.dumps(
                {t: {k: v for k, v in s.items() if k not in SKIP} for t, s in res.items()}
                | {"fails": full["fails"]},
                indent=1,
                default=float,
            )
        )


if __name__ == "__main__":
    main()
