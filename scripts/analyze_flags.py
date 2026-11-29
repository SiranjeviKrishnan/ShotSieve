"""Features of every top-1 on the enlarged train set, to pick flag thresholds (T29 step B)."""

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

folder, labels, _ = et.build(
    ROOT / "data" / "tmp" / "crop_train_env", ["crop", "crop_h", "crop2", "crop3"]
)
names = sorted(labels)
env = ce.Env(folder, names, Settings())
rows = []
for name in names:
    lab = labels[name]
    w, h = lab["w"], lab["h"]
    subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
    musts = [b for _, b, m in subs if m]
    sset = env.subjects(name)
    sel, pts = env.select(name, musts, [b for _, b, _m in subs]) if musts else ([], [])
    sal = sset.saliency
    for ratio in ce.RATIOS:
        if not ce.feasible(musts, ratio, sset.fw, sset.fh):
            continue
        res = env.suggest(name, sel, pts, ratio)
        c = res.candidates[0]
        r = c.rect
        good = all(ce.inside_frac(r, b) >= 0.98 for b in musts)
        flagged = res.infeasible or any(x in ce.FLAG_WARNINGS for x in c.warnings)
        feat = {}
        if sal is not None:
            gh, gw = sal.shape
            ys = (np.arange(gh) + 0.5) / gh
            xs = (np.arange(gw) + 0.5) / gw
            inside = ((ys >= r.y0) & (ys <= r.y1))[:, None] & ((xs >= r.x0) & (xs <= r.x1))[None, :]
            tot = float(sal.sum())
            feat["sal_out"] = float(sal[~inside].sum() / tot)
            hi = sal >= 0.6
            feat["hi_out"] = float((hi & ~inside).sum() / max(1, hi.sum()))
            feat["hi_edge"] = 0.0
        pk = sset.peak
        feat["peak_cut"] = (1 - ce.inside_frac(r, pk)) if pk else 0.0
        has = False
        if pk:
            for q in sel:
                cx, cy = (q.box[0] + q.box[2]) / 2, (q.box[1] + q.box[3]) / 2
                has |= pk[0] <= cx <= pk[2] and pk[1] <= cy <= pk[3]
        feat["peak_sel"] = has
        feat["peak_sel_cut"] = feat["peak_cut"] if has else 0.0
        rows.append(dict(name=name, ratio=ratio, good=good, flagged=flagged, **feat))
json.dump(rows, open(ROOT / "data" / "tmp" / "flag_rows.json", "w"))
sil = [x for x in rows if not x["good"] and not x["flagged"]]
for x in sil:
    print("SILENT", x)
good = [x for x in rows if x["good"]]
for f in ("peak_sel_cut",):
    for t in (0.05, 0.1, 0.2, 0.3, 0.4):
        catch = sum(x[f] > t for x in sil)
        newfa = sum(x[f] > t and not x["flagged"] for x in good)
        print(f, t, "catch", catch, "/", len(sil), "extra false alarms", newfa, "/", len(good))
