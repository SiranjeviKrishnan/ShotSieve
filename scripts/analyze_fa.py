"""T29: which flag causes the false alarms (good top-1 that still carries a cut warning)."""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tests import crop_eval as ce  # noqa: E402

import eval_crop_train as et  # noqa: E402
from shotsieve.config import Settings  # noqa: E402

et.apply_overrides(sys.argv[1:])
folder, labels, _ = et.build(
    ROOT / "data" / "tmp" / "crop_train_env", ["crop", "crop_h", "crop2", "crop3"]
)
names = sorted(labels)
env = ce.Env(folder, names, Settings())
cnt, by_kind, tot, crowd_fa, crowd_good = Counter(), Counter(), 0, 0, 0
for name in names:
    lab = labels[name]
    w, h = lab["w"], lab["h"]
    subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
    musts = [b for _, b, m in subs if m]
    sset = env.subjects(name)
    sel, pts = env.select(name, musts, [b for _, b, _m in subs]) if musts else ([], [])
    kinds = "+".join(sorted({k for k, _, m in subs if m}))
    for ratio in ce.RATIOS:
        res = env.suggest(name, sel, pts, ratio)
        c = res.candidates[0]
        good = all(ce.inside_frac(c.rect, b) >= 0.98 for b in musts)
        if not good or not ce.feasible(musts, ratio, sset.fw, sset.fh):
            continue
        tot += 1
        flagged = res.infeasible or any(x in ce.FLAG_WARNINGS for x in c.warnings)
        crowd_good += name.split("__")[1].startswith("group")
        if flagged:
            crowd_fa += name.split("__")[1].startswith("group")
            by_kind[name.split("__")[1].split("_")[0]] += 1
            if res.infeasible:
                cnt["infeasible"] += 1
            sc = ce.pcrop.cs.Scene(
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
            r = c.rect
            h_ = sc.halo_cut(r.x0, r.y0, r.x1, r.y1)
            p_ = sc.peak_cut(r.x0, r.y0, r.x1, r.y1)
            e_ = c.terms.get("ecut", 0) > 0
            cnt["halo" if h_ else ""] += 0
            cnt[f"halo={h_} peak={p_} ecut={e_}"] += 1
            for x in c.warnings:
                if x in ce.FLAG_WARNINGS:
                    cnt[x] += 1
print("good pairs", tot, "flagged by category", dict(by_kind), "flags", dict(cnt))
print("group good", crowd_good, "group false alarms", crowd_fa)
