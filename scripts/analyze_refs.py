"""T29: why best-of-3 misses the labelled reference crops (oracle over all candidates)."""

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

folder, labels, _ = et.build(
    ROOT / "data" / "tmp" / "crop_train_env", ["crop", "crop_h", "crop2", "crop3"]
)
names = sorted(labels)
env = ce.Env(folder, names, Settings())
tot = ok3 = okor = 0
rows = []
for name in names:
    lab = labels[name]
    w, h = lab["w"], lab["h"]
    subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
    musts = [b for _, b, m in subs if m]
    sset = env.subjects(name)
    sel, pts = env.select(name, musts, [b for _, b, _m in subs]) if musts else ([], [])
    for rt, ref in (lab.get("reference_px") or {}).items():
        rb = ce.norm_box(ref, w, h)
        res = env.suggest(name, sel, pts, rt)
        best3 = max(ce.iou(c.rect.as_tuple(), rb) for c in res.candidates)
        top1 = ce.iou(res.candidates[0].rect.as_tuple(), rb)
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
        X0, Y0, W, infe, k, step = cs._candidates(scene, a, b, 1200)
        X1, Y1 = X0 + W, Y0 + W * k
        t = scene.terms(X0, Y0, X1, Y1)
        sc = scene.total(t)
        obj = np.where(scene.feasible_mask(X0, Y0, X1, Y1), sc, -np.inf)
        ious = np.array([ce.iou((X0[i], Y0[i], X1[i], Y1[i]), rb) for i in range(len(X0))])
        oracle = (
            float(ious[np.isfinite(obj)].max()) if np.isfinite(obj).any() else float(ious.max())
        )
        j = int(np.argmax(np.where(np.isfinite(obj), ious, -1)))
        # rank of the best-IoU candidate
        rank = int((obj > obj[j]).sum()) if np.isfinite(obj[j]) else -1
        tot += 1
        ok3 += best3 >= 0.75
        okor += oracle >= 0.75
        rows.append(
            (
                name,
                rt,
                round(top1, 2),
                round(best3, 2),
                round(oracle, 2),
                rank,
                round((rb[2] - rb[0]) * (rb[3] - rb[1]), 2),
                round(res.candidates[0].rect.area, 2)
                if hasattr(res.candidates[0].rect, "area")
                else None,
            )
        )
for r in rows:
    print(*r)
print("refs", tot, "best3>=.75", ok3, "oracle>=.75", okor)
