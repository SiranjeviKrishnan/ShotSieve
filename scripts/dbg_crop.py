"""Debug one (image, ratio) pair of the enlarged train set: python scripts/dbg_crop.py NAME RATIO"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tests import crop_eval as ce  # noqa: E402

import eval_crop_train as et  # noqa: E402
from shotsieve.config import Settings  # noqa: E402

name, ratio = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3:
    import json as _j
    wj = _j.loads(Path(sys.argv[3]).read_text())
    from shotsieve.pipeline import crop_score as _cs
    for k, v in wj["raw"].items():
        (_cs.T29_WEIGHTS if k in _cs.T29_WEIGHTS else _cs._RAW_WEIGHTS)[k] = v
folder, labels, _ = et.build(
    ROOT / "data" / "tmp" / "crop_train_env", ["crop", "crop_h", "crop2", "crop3"]
)
env = ce.Env(folder, [name], Settings())
lab = labels[name]
w, h = lab["w"], lab["h"]
subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
musts = [b for _, b, m in subs if m]
sel, pts = env.select(name, musts, [b for _, b, _m in subs])
print("labels:")
for k, b, m in subs:
    print("  ", k, "MUST" if m else "stranger", [round(v, 3) for v in b])
print("selected:")
for s in sel:
    print(
        "  ",
        s.kind,
        s.sid,
        [round(v, 3) for v in s.box],
        "ext",
        s.ext and [round(v, 3) for v in s.ext],
        s.select_mode,
    )
res = env.suggest(name, sel, pts, ratio)
print("infeasible", res.infeasible)
for c in res.candidates:
    print("  cand", [round(v, 3) for v in c.rect.as_tuple()], round(c.score, 3), c.warnings)
    print(
        "      inside:",
        [round(ce.inside_frac(c.rect, b), 2) for b in musts],
        {k: round(v, 2) for k, v in c.terms.items()},
    )
sset = env.subjects(name)
print("detected:", [(s.kind, [round(v, 3) for v in s.box]) for s in sset.subjects])
