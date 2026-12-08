"""T30: dump, for every (train image, ratio) pair, the top-1 crop and the raw inputs of every
warning rule, so the flag rules can be tuned (and cross-validated) without re-running detection.

    uv run python scripts/dump_crop_pairs.py --out FILE.json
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
from shotsieve.pipeline import crop_score as cs  # noqa: E402


def rule_inputs(scene: cs.Scene, r: tuple[float, float, float, float], tokens=None) -> dict:
    """Everything the flag rules look at, for the final (snapped) rect `r`."""
    x0, y0, x1, y1 = r
    halos = []
    sels = [
        s
        for s in scene.selected
        if s.halo is not None and not (s.kind == "person" and s.select_mode == "face")
    ]
    for s, (m, n) in zip(sels, scene.halos, strict=True):
        gh, gw = m.shape
        ys = (np.arange(gh) + 0.5) / gh
        xs = (np.arange(gw) + 0.5) / gw
        inside = ((ys >= y0) & (ys <= y1))[:, None] & ((xs >= x0) & (xs <= x1))[None, :]
        e = cs._dilate(m)
        # distance (patches) from the crop edge to the nearest halo patch outside, on each side
        from shotsieve.models.patch_features import _patch_mask

        bm = _patch_mask(s.box, gh, gw)
        near = {}
        cur = bm
        for d in range(1, 7):
            cur = cs._dilate(cur)
            near[d] = int((m & ~inside & cur).sum())
        sal = None
        if scene.saliency is not None and np.size(scene.saliency):
            import cv2

            sal = np.asarray(scene.saliency, dtype=np.float64)
            if sal.shape != m.shape:
                sal = cv2.resize(sal, (gw, gh), interpolation=cv2.INTER_LINEAR)
        cosf = {}
        if tokens is not None and tokens.shape[:2] == m.shape:
            proto = tokens[bm].mean(0)
            proto = proto / max(float(np.linalg.norm(proto)), 1e-12)
            cosg = tokens @ proto
            oo = m & ~inside
            for th in (0.40, 0.45, 0.5, 0.55, 0.6, 0.7):
                cosf[str(th)] = int((oo & (cosg >= th)).sum())
            cosf["sum"] = float(np.clip(cosg[oo] - 0.4, 0, None).sum())
        halos.append(
            {
                "cos": cosf,
                "near": near,
                "box_patches": int(bm.sum()),
                "sal_out": float(sal[m & ~inside].sum()) if sal is not None else None,
                "sal_halo": float(sal[m].sum()) if sal is not None else None,
                "sal_out_max": float(sal[m & ~inside].max())
                if sal is not None and (m & ~inside).any()
                else 0.0,
                "kind": s.kind,
                "label": s.label,
                "source": s.source,
                "n": n,
                "n_in": int((m & inside).sum()),
                "out_raw": int((m & ~inside).sum()),
                "out_dil": int((e & ~inside).sum()),
                "dil_n": int(e.sum()),
                "box_in": ce.inside_frac(ce.Rect(x0, y0, x1, y1), s.box),
                "ext_in": ce.inside_frac(ce.Rect(x0, y0, x1, y1), s.ext) if s.ext else None,
                "box_area": s.area,
                "ext_area": ((s.ext[2] - s.ext[0]) * (s.ext[3] - s.ext[1]) if s.ext else None),
                "halo_bbox_area": float(
                    (np.ptp(np.where(m.any(1))[0]) + 1)
                    * (np.ptp(np.where(m.any(0))[0]) + 1)
                    / m.size
                ),
            }
        )
    pk = None
    if scene.peak is not None:
        p = scene.peak
        iw = min(x1, p[2]) - max(x0, p[0])
        ih = min(y1, p[3]) - max(y0, p[1])
        ins = max(iw, 0) * max(ih, 0)
        pk = {
            "has_sel": bool(scene.peak_has_sel),
            "cut": 1 - ins / max((p[2] - p[0]) * (p[3] - p[1]), 1e-12),
            "area": (p[2] - p[0]) * (p[3] - p[1]),
        }
    enc = []
    for st in scene.enclosing:
        b = cs.grown(st.box, cs.ENCLOSE_PAD)
        iw = min(x1, b[2]) - max(x0, b[0])
        ih = min(y1, b[3]) - max(y0, b[1])
        f = max(iw, 0) * max(ih, 0) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-12)
        enc.append({"kind": st.kind, "label": st.label, "f": f, "area": st.area, "score": st.score})
    sel = []
    for s in scene.selected:
        rr = ce.Rect(x0, y0, x1, y1)
        sel.append(
            {
                "kind": s.kind,
                "label": s.label,
                "mode": s.select_mode,
                "source": s.source,
                "box_in": ce.inside_frac(rr, s.box),
                "area": s.area,
                "ext_in": ce.inside_frac(rr, s.ext) if s.ext else None,
                "has_halo": s.halo is not None,
            }
        )
    return {"sel": sel, "halos": halos, "peak": pk, "enc": enc, "crowd": bool(scene.crowd)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="crop,crop_h,crop2,crop3")
    ap.add_argument("--root", default=str(ROOT / "data" / "tmp" / "crop_train_env"))
    a = ap.parse_args()
    import shotsieve.pipeline.crop as pcrop  # noqa: E402

    folder, labels, groups = et.build(Path(a.root), a.sets.split(","))
    import json as _j

    clicks = _j.loads((et.FIX / "crop3" / "point_clicks.json").read_text())
    real_point = pcrop.point_subject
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

    pcrop.point_subject = point_subject
    env = ce.Env(folder, sorted(labels), Settings())
    rows = []
    toks: dict = {}
    try:
        for name in sorted(labels):
            lab = labels[name]
            w, h = lab["w"], lab["h"]
            subs = [
                (s["kind"], ce.norm_box(s["box_px"], w, h), bool(s["must"]))
                for s in lab["subjects"]
            ]
            musts = [b for _, b, m in subs if m]
            sset = env.subjects(name)
            if name not in toks:
                toks[name] = pcrop._tokens_for(
                    folder, env.ids[env.paths[name]], env.paths[name], env.settings
                )
            sel, pts = env.select(name, musts, [b for _, b, _m in subs]) if musts else ([], [])
            for ratio in ce.RATIOS:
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
                res = cs.suggest(
                    scene, ce.g.parse_ratio(ratio), 3, env.settings.crop_min_long_edge_px
                )
                top = res.candidates[0]
                r = top.rect.as_tuple()
                good = all(ce.inside_frac(top.rect, b) >= 0.98 for b in musts)
                rows.append(
                    {
                        "name": name,
                        "ratio": ratio,
                        "good": good,
                        "feasible": ce.feasible(musts, ratio, sset.fw, sset.fh),
                        "infeasible": bool(res.infeasible),
                        "warnings": top.warnings,
                        "rect": r,
                        "inputs": rule_inputs(scene, r, toks.get(name)),
                        "n_sel": len(sel),
                        "kinds": [s.kind for s in sel],
                        "min_must_in": min(
                            [ce.inside_frac(top.rect, b) for b in musts], default=1.0
                        ),
                    }
                )
        Path(a.out).write_text(json.dumps(rows, default=float))
        print(len(rows), "pairs")
    finally:
        env.close()


if __name__ == "__main__":
    main()
