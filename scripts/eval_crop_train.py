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


KEYS = (
    "pairs", "containment", "no_cut_without_warning", "silent_miss", "flagged_miss", "face_cut",
    "stranger_cut_rate", "stranger_pairs", "ref_best_rate", "ref_gap", "contain_gain",
    "person_recall", "click_rate", "point_contains_rate", "point_region_contains_rate",
    "point_iou_rate", "false_alarm_rate", "infeasible_flag_rate",
)  # fmt: skip


def apply_overrides(items: list[str]) -> None:
    from shotsieve.pipeline import crop_rerank

    mods = {"cs": ce.pcrop.cs, "pf": ce.pcrop.patch_features, "pc": ce.pcrop, "rr": crop_rerank}
    for item in items:
        key, val = item.split("=", 1)
        mod, name = key.split(".", 1)
        old = getattr(mods[mod], name)
        new = json.loads(val)
        setattr(mods[mod], name, {**old, **new} if isinstance(old, dict) else type(old)(new))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--sets", default="crop,crop_h,crop2,crop3")
    ap.add_argument("--root", default=str(ROOT / "data" / "tmp" / "crop_train_env"))
    ap.add_argument("--set", action="append", default=[], metavar="MOD.NAME=VALUE",
                    help="override a module constant, e.g. cs.HALO_MIN_OUT=2 (cs = crop_score, "
                    "pf = patch_features, pc = crop, rr = crop_rerank, e.g. rr.ENABLED=false); "
                    "several allowed")  # fmt: skip
    ap.add_argument(
        "--weights", help="JSON from fit_crop_t29.py --out: scorer weights + lines mode"
    )
    ap.add_argument("--sweep", help="JSON file: a list of override lists, run one after another")
    ap.add_argument("--all-only", action="store_true", help="skip the per-set tables")
    a = ap.parse_args()
    if a.weights:
        wj = json.loads(Path(a.weights).read_text())
        for k, v in wj["raw"].items():
            if k in ce.pcrop.cs.T29_WEIGHTS:
                ce.pcrop.cs.T29_WEIGHTS[k] = v
            else:
                ce.pcrop.cs._RAW_WEIGHTS[k] = v
        ce.pcrop.cs.LINES_MODE = wj.get("lines", "thirds")
    folder, labels, groups = build(Path(a.root), a.sets.split(","))
    clicks = json.loads((FIX / "crop3" / "point_clicks.json").read_text())
    real_point = ce.pcrop.point_subject
    memo: dict = {}

    def point_subject(fo, cache, fid, path, px, py, settings):
        n = Path(path).name
        k = (n, round(px, 5), round(py, 5))
        if k not in memo:
            if n.startswith("crop3__") and n[7:] in clicks:
                w, h = labels[n]["w"], labels[n]["h"]
                cx, cy = clicks[n[7:]]["point_px"]
                px, py = cx / w, cy / h
            memo[k] = real_point(fo, cache, fid, path, px, py, settings)
        return memo[k]

    ce.pcrop.point_subject = point_subject
    env = ce.Env(folder, sorted(labels), Settings())
    runs = json.loads(Path(a.sweep).read_text()) if a.sweep else [[]]
    from shotsieve.pipeline import crop_rerank

    mod_list = (
        ("cs", ce.pcrop.cs), ("pf", ce.pcrop.patch_features), ("pc", ce.pcrop),
        ("rr", crop_rerank),
    )  # fmt: skip
    defaults = {m: {k: (dict(v) if isinstance(v, dict) else v) for k, v in vars(mod).items()}
                for m, mod in mod_list}  # fmt: skip
    try:
        for extra in runs:
            for m, mod in mod_list:
                for k, v in defaults[m].items():
                    if k.isupper():
                        setattr(mod, k, dict(v) if isinstance(v, dict) else v)
            apply_overrides([*a.set, *extra])
            if any(x.startswith(("pf.", "pc.")) for x in [*a.set, *extra]):
                env._sets.clear()  # detection-level change: detect again
                memo.clear()
            res: dict[str, dict] = {"ALL": ce.evaluate(env, sorted(labels), labels)}
            if not a.all_only:
                for tag, names in groups.items():
                    res[tag] = ce.evaluate(env, sorted(names), labels)
            if a.sweep:
                st = res["ALL"]
                print(json.dumps(extra), {k: round(st[k], 3) for k in KEYS}, flush=True)
                continue
            for tag, st in res.items():
                print(tag, {k: round(st[k], 3) for k in KEYS})
            full = res["ALL"]
            print("verdicts", ce.verdicts(full))
            print("silent:", [f for f in full["fails"] if "SILENT" in f])
            print("stranger pairs:", full["stranger_cut_pairs"])
            print("false alarms:", full["false_alarm_pairs"])
            if a.out:
                skip_keys = ("ref_iou_top1", "ref_iou_centre")
                Path(a.out).write_text(
                    json.dumps(
                        {
                            t: {k: v for k, v in s.items() if k not in skip_keys}
                            for t, s in res.items()
                        },
                        indent=1,
                        default=float,
                    )
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
