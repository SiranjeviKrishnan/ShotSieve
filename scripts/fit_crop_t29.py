"""T29: fit the scorer weights on the enlarged TRAIN set against the labelled reference crops.

Caches every candidate's term values once (per image and ratio that has a reference crop) and then
searches weights by a plain dot product, so a fit takes seconds. Objective: best-of-3 hit rate
(IoU >= 0.75 with the reference), then mean best-of-3 IoU. The result is then checked with the
frozen harness (scripts/eval_crop_train.py) for containment, strangers and silent cuts.

    uv run python scripts/fit_crop_t29.py [--lines thirds|phi|both] [--ablate] [--passes 3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tests import crop_eval as ce  # noqa: E402

import eval_crop_train as et  # noqa: E402
from shotsieve.config import Settings  # noqa: E402
from shotsieve.pipeline import crop_geom as g  # noqa: E402
from shotsieve.pipeline import crop_score as cs  # noqa: E402

BASE_KEYS = [
    "thirds",
    "head",
    "lead",
    "cut",
    "strangers",
    "clear",
    "sal",
    "size",
    "horizon",
    "halo",
]
NEW_KEYS = ["fill", "hthirds", "sym", "balance", "lead2"]


def iou_vec(x0, y0, x1, y1, rb):
    iw = np.clip(np.minimum(x1, rb[2]) - np.maximum(x0, rb[0]), 0, None)
    ih = np.clip(np.minimum(y1, rb[3]) - np.maximum(y0, rb[1]), 0, None)
    inter = iw * ih
    return inter / ((x1 - x0) * (y1 - y0) + (rb[2] - rb[0]) * (rb[3] - rb[1]) - inter)


def build_cases(env, labels, names):
    cases = []
    for name in names:
        lab = labels[name]
        w, h = lab["w"], lab["h"]
        subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
        musts = [b for _, b, m in subs if m]
        sset = env.subjects(name)
        sel, pts = env.select(name, musts, [b for _, b, _m in subs]) if musts else ([], [])
        for rt, ref in (lab.get("reference_px") or {}).items():
            rb = ce.norm_box(ref, w, h)
            scene = cs.Scene(
                sel,
                [*sset.subjects, *pts],
                sset.fw,
                sset.fh,
                sset.saliency,
                sset.horizon,
                None,
                sset.peak,
                sset.symmetry,
                sset.horizon_pref,
            )
            a, b = g.parse_ratio(rt).resolve(sset.fw, sset.fh)
            X0, Y0, W, infe, k, _ = cs._candidates(scene, a, b, 1200)
            if infe:
                continue
            X1, Y1 = X0 + W, Y0 + W * k
            t = scene.terms(X0, Y0, X1, Y1)
            cases.append(
                {
                    "name": name,
                    "ratio": rt,
                    "crowd": scene.crowd,
                    "t": {kk: v.astype(np.float32) for kk, v in t.items()},
                    "feas": scene.feasible_mask(X0, Y0, X1, Y1),
                    "iou": iou_vec(X0, Y0, X1, Y1, rb),
                    "box": (X0, Y0, X1, Y1),
                    "centre": ce.iou(ce.centre_crop(rt, sset.fw, sset.fh).as_tuple(), rb),
                }
            )
    return cases


def score(cases, w):
    hit = 0
    iou3 = []
    iou1 = []
    cen = []
    for c in cases:
        ww = dict(w)
        if c["crowd"] and cs.CROWD_STRANGER_W != 1.0:
            ww["strangers"] = ww.get("strangers", 0) * cs.CROWD_STRANGER_W
        tot = sum(ww.get(k, 0.0) * c["t"][k] for k in ww if ww.get(k, 0.0))
        obj = np.where(c["feas"], tot, -np.inf)
        keep = min(len(obj), 400)
        top = np.argpartition(-obj, keep - 1)[:keep]
        order = top[np.argsort(-obj[top], kind="stable")]
        order = order[np.isfinite(obj[order])]
        if not len(order):
            continue
        X0, Y0, X1, Y1 = c["box"]
        picks = cs._diverse(order, X0, Y0, X1, Y1, 3)
        b3 = max(c["iou"][i] for i in picks)
        hit += b3 >= 0.75
        iou3.append(b3)
        iou1.append(c["iou"][picks[0]])
        cen.append(c["centre"])
    n = len(iou3)
    return {
        "n": n,
        "best3": hit / n,
        "iou3": float(np.mean(iou3)),
        "gap": float(np.mean(iou1) - np.mean(cen)),
        "iou1": float(np.mean(iou1)),
    }


def objective(r):
    return r["best3"] + 0.5 * r["iou3"] + 0.25 * r["iou1"]


def fit(cases, keys, start, passes=3, grid=(0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    w = dict(start)
    best = objective(score(cases, w))
    for _ in range(passes):
        changed = False
        for k in keys:
            base = w.get(k, 0.0)
            ref_val = base if base > 0 else 0.06
            for m in grid:
                v = ref_val * m
                if v == base:
                    continue
                trial = {**w, k: v}
                o = objective(score(cases, trial))
                if o > best + 1e-9:
                    best, w, changed = o, trial, True
        if not changed:
            break
    return w, best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default="thirds")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--cv", action="store_true", help="leave-one-set-out cross-validation")
    ap.add_argument("--out", help="write the fitted raw weights (JSON)")
    ap.add_argument("--keys", default="", help="comma list of the keys to fit (default: all)")
    ap.add_argument("--only", default="")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cs.LINES_MODE = a.lines
    et.apply_overrides(a.set)
    folder, labels, _ = et.build(
        ROOT / "data" / "tmp" / "crop_train_env", ["crop", "crop_h", "crop2", "crop3"]
    )
    env = ce.Env(folder, sorted(labels), Settings())
    cases = build_cases(env, labels, sorted(labels))
    env.close()
    print("cases", len(cases))
    base_w = dict(cs._RAW_WEIGHTS)
    print("current", json.dumps(score(cases, base_w)))
    keys = BASE_KEYS + [k for k in NEW_KEYS if not a.only or k in a.only.split(",")]
    if a.keys:
        keys = a.keys.split(",")
    start = {**base_w, **{k: 0.0 for k in NEW_KEYS}}
    if a.cv:
        tags = ["crop__", "crop_h__", "crop2__", "crop3__"]
        agg = []
        for tg in tags:
            tr = [c for c in cases if not c["name"].startswith(tg)]
            te = [c for c in cases if c["name"].startswith(tg)]
            wf, _o = fit(tr, keys, start, a.passes)
            r0, r1 = score(te, start), score(te, wf)
            agg.append((len(te), r0, r1))
            print(
                tg,
                "n",
                len(te),
                "before",
                round(r0["best3"], 3),
                round(r0["iou3"], 3),
                "after",
                round(r1["best3"], 3),
                round(r1["iou3"], 3),
            )
        n = sum(x[0] for x in agg)
        print(
            "CV best3 before",
            round(sum(x[0] * x[1]["best3"] for x in agg) / n, 3),
            "after",
            round(sum(x[0] * x[2]["best3"] for x in agg) / n, 3),
            "| iou3 before",
            round(sum(x[0] * x[1]["iou3"] for x in agg) / n, 3),
            "after",
            round(sum(x[0] * x[2]["iou3"] for x in agg) / n, 3),
        )
        return
    w, o = fit(cases, keys, start, a.passes)
    tot = sum(w.values())
    print("fitted", json.dumps({k: round(v / tot, 4) for k, v in w.items() if v}))
    print("fitted raw", json.dumps({k: round(v, 4) for k, v in w.items() if v}))
    print("result", json.dumps(score(cases, w)))
    if a.out:
        Path(a.out).write_text(json.dumps({"raw": w, "lines": a.lines, "result": score(cases, w)}))
    if a.ablate:
        for k in [k for k in w if w[k] > 0]:
            r = score(cases, {**w, k: 0.0})
            print("ablate", k, json.dumps({kk: round(v, 3) for kk, v in r.items()}))


if __name__ == "__main__":
    main()
