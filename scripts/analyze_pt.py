"""T29: point-prompt objects (3 % to PT_MAX_AREA): region vs label, unsafe pairs."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tests import crop_eval as ce  # noqa: E402

import eval_crop_train as et  # noqa: E402
from shotsieve.config import Settings  # noqa: E402
from shotsieve.models.patch_features import PT_MAX_AREA  # noqa: E402

et.apply_overrides(sys.argv[1:])
folder, labels, _ = et.build(
    ROOT / "data" / "tmp" / "crop_train_env", ["crop", "crop_h", "crop2", "crop3"]
)
clicks = json.loads((et.FIX / "crop3" / "point_clicks.json").read_text())
env = ce.Env(folder, sorted(labels), Settings())
for name in sorted(labels):
    lab = labels[name]
    w, h = lab["w"], lab["h"]
    subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
    sset = env.subjects(name)
    for kind, b, m in subs:
        area = (b[2] - b[0]) * (b[3] - b[1])
        if not (kind == "object" and m and 0.03 <= area <= PT_MAX_AREA):
            continue
        px, py = ce.click_point(b, [x[1] for x in subs])
        if name.startswith("crop3__") and name[7:] in clicks:
            cx, cy = clicks[name[7:]]["point_px"]
            px, py = cx / w, cy / h
        pid = env.ids[env.paths[name]]
        pt = ce.pcrop.point_subject(
            env.folder, env.cache, pid, env.paths[name], px, py, env.settings
        )
        bad = []
        for ratio in ce.RATIOS:
            if not ce.feasible([b], ratio, sset.fw, sset.fh):
                continue
            res = env.suggest(name, [pt], [pt], ratio)
            top = res.candidates[0]
            if not (
                ce.inside_frac(top.rect, b) >= 0.98
                or res.infeasible
                or any(x in ce.FLAG_WARNINGS for x in top.warnings)
            ):
                bad.append((ratio, round(ce.inside_frac(top.rect, b), 2)))
        print(
            name,
            "area",
            round(area, 3),
            "label",
            [round(v, 2) for v in b],
            "region",
            [round(v, 2) for v in pt.box],
            pt.source,
            "iou",
            round(ce.iou(pt.box, b), 2),
            "ctn",
            round(ce.inside_frac(ce.Rect(*pt.box), b), 2),
            "BAD",
            bad,
        )
