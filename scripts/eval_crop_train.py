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
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))
from tests import crop_eval as ce  # noqa: E402

from score_crop_heldout4 import EXCLUDED  # noqa: E402
from shotsieve.config import Settings  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
SKIP = ("fails", "ref_iou_top1", "ref_iou_centre")
HARNESS_SHA = "d1e88ac42443dc720254140bda128654a9bbf97338a1e3e992cb703fbbbbd2de"
OLD_SETS = "crop,crop_h,crop2,crop3"
ALL_SETS = OLD_SETS + ",crop4"


def check_harness(path: Path | str | None = None) -> None:
    got = hashlib.sha256(Path(path or ce.__file__).read_bytes()).hexdigest()
    assert got == HARNESS_SHA, f"frozen harness changed: {got}"


def sets() -> dict[str, tuple[Path, dict, set[str] | None]]:
    m1 = json.loads((FIX / "crop" / "manifest.json").read_text())
    out: dict[str, tuple[Path, dict, set[str] | None]] = {}
    for tag, split in (("crop", "train"), ("crop_h", "held-out")):
        names = {n for n, v in m1.items() if v.get("split") == split and "copy_of" not in v}
        lab = json.loads((FIX / "crop" / "crop_labels.json").read_text())
        out[tag] = (FIX / "crop", lab, names)
    for tag in ("crop2", "crop3"):
        out[tag] = (FIX / tag, json.loads((FIX / tag / "crop_labels.json").read_text()), None)
    lab4 = json.loads((FIX / "crop4" / "crop_labels.json").read_text())
    ov = FIX / "crop4" / "label_overrides.json"  # train-only, crop4 only (T31 decision 1b)
    if ov.exists():
        for n, patch in json.loads(ov.read_text()).items():
            if n.startswith("_"):
                continue
            if n in lab4:
                lab4[n] = {**lab4[n], **patch}
                OVERRIDES_APPLIED.append(f"crop4/{n}: {sorted(patch)}")
    out["crop4"] = (FIX / "crop4", lab4, {n for n in lab4 if n not in EXCLUDED})
    return out


OVERRIDES_APPLIED: list[str] = []


def norm_clicks(raw: dict) -> dict[str, list[dict]]:
    """Both formats -> {image: [{"subject": i | None, "point_px": [x, y]}]}."""
    return {
        n: [{"subject": None, "point_px": v["point_px"]}]
        if isinstance(v, dict)
        else [{"subject": c.get("subject"), "point_px": c["point_px"]} for c in v]
        for n, v in raw.items()
    }


def load_clicks() -> dict[str, dict[str, list[dict]]]:
    """Labeller clicks per set (see `norm_clicks`); accepts the one-click format and the
    per-subject format of the #5 protocol."""
    out = {}
    for tag in ("crop3", "crop4"):
        f = FIX / tag / "point_clicks.json"
        out[tag] = norm_clicks(json.loads(f.read_text()) if f.exists() else {})
    return out


class Clicks:
    """The labeller click map patched into the frozen harness (the harness file is unchanged).

    `subject` (default): the click replaces the harness point of the smallest MUST box that contains
    it (or of subject i in the per-subject format); every other box keeps the harness point.
    `legacy`: the held-out #4 scorer behaviour, every `point_subject` call of an image with a click
    gets that click (one click per image, so a 2nd must subject was never selected)."""

    def __init__(self, labels: dict, clicks: dict, mode: str) -> None:
        self.labels, self.clicks, self.mode = labels, clicks, mode
        self.name: str | None = None
        self.memo: dict = {}
        self.applied: list[str] = []
        self.unmatched: list[str] = []
        self._targets: dict[str, list[tuple[tuple, tuple]]] = {}

    def lookup(self, key: str):
        tag, _, n = key.partition("__")
        return self.clicks.get(tag, {}).get(n)

    def current(self, name: str) -> None:
        self.name = name

    def targets(self, key: str) -> list[tuple[tuple, tuple]]:
        if key not in self._targets:
            lab, tl = self.labels[key], []
            w, h = lab["w"], lab["h"]
            subs = lab["subjects"]
            for c in self.lookup(key) or []:
                cx, cy = c["point_px"]
                tgt = None
                if c["subject"] is not None and c["subject"] < len(subs):
                    tgt = subs[c["subject"]]
                else:
                    best, area = None, float("inf")
                    for s in subs:
                        b = s["box_px"]
                        a = (b[2] - b[0]) * (b[3] - b[1])
                        if s["must"] and b[0] <= cx <= b[2] and b[1] <= cy <= b[3] and a < area:
                            best, area = s, a
                    tgt = best
                if tgt is None:
                    self.unmatched.append(key)
                    continue
                self.applied.append(key)
                tl.append((ce.norm_box(tgt["box_px"], w, h), (cx / w, cy / h)))
            self._targets[key] = tl
        return self._targets[key]


def install_clicks(labels: dict, mode: str = "subject", clicks: dict | None = None) -> Clicks:
    """Patch `tests.crop_eval` (module attributes only) with the labeller click map."""
    assert mode in ("subject", "legacy")
    clicks = load_clicks() if clicks is None else {t: norm_clicks(v) for t, v in clicks.items()}
    h = Clicks(labels, clicks, mode)
    real_point = ce.pcrop.point_subject

    def point_subject(fo, cache, fid, path, px, py, settings):
        n = Path(path).name
        if mode == "legacy":
            c = h.lookup(n)
            if c:
                w, hh = labels[n]["w"], labels[n]["h"]
                px, py = c[0]["point_px"][0] / w, c[0]["point_px"][1] / hh
        k = (n, round(px, 5), round(py, 5))
        if k not in h.memo:
            h.memo[k] = real_point(fo, cache, fid, path, px, py, settings)
        return h.memo[k]

    ce.pcrop.point_subject = point_subject
    if mode == "subject":
        real_click = ce.click_point

        def click_point(box, others):
            if h.name is not None:
                for b, pt in h.targets(h.name):
                    if all(abs(x - y) < 1e-9 for x, y in zip(b, box, strict=True)):
                        return pt
            return real_click(box, others)

        ce.click_point = click_point
        for meth in ("subjects", "select", "suggest", "click"):
            real = getattr(ce.Env, meth)

            def wrapped(self, name, *a, _real=real, **k):
                h.current(name)
                return _real(self, name, *a, **k)

            setattr(ce.Env, meth, wrapped)
    return h


def build(root: Path, wanted: list[str]):
    """Copy the images of the wanted sets once; returns (folder, labels, groups). Labels of crop4
    carry the train-only overrides (printed by `eval_crop_train.py`)."""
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
    ap.add_argument("--sets", default=ALL_SETS)
    ap.add_argument("--old-only", action="store_true", help="the 4 old sets (do-not-hurt checks)")
    ap.add_argument("--click-map", choices=["subject", "legacy"], default="subject")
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
    check_harness()
    if a.old_only:
        a.sets = OLD_SETS
    if a.weights:
        wj = json.loads(Path(a.weights).read_text())
        for k, v in wj["raw"].items():
            if k in ce.pcrop.cs.T29_WEIGHTS:
                ce.pcrop.cs.T29_WEIGHTS[k] = v
            else:
                ce.pcrop.cs._RAW_WEIGHTS[k] = v
        ce.pcrop.cs.LINES_MODE = wj.get("lines", "thirds")
    folder, labels, groups = build(Path(a.root), a.sets.split(","))
    if "crop4" in groups:
        print("label overrides applied:", OVERRIDES_APPLIED or "none")
    clk = install_clicks(labels, a.click_map)
    memo = clk.memo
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
