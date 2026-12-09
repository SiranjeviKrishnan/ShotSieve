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
from shotsieve.models import patch_features as pf  # noqa: E402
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


KS = (4, 6, 8, 10, 12)


def extra_inputs(scene: cs.Scene, r: tuple[float, float, float, float], segs: dict | None) -> dict:
    """T31 raw inputs: attached detections (step 4) and attached part segments per K (step 5),
    recorded loosely so `fit_crop_flags.py` can search the thresholds."""
    from shotsieve.models.patch_features import _patch_mask

    x0, y0, x1, y1 = r
    sel_sids = {s.sid for s in scene.selected}
    att = []
    parents = [s for s in scene.selected if s.kind in ("person", "animal")]
    for st in scene.everything:
        if st.kind not in ("object", "animal") or st.sid in sel_sids or st.area <= 0:
            continue
        if any(st.box == sel.box for sel in scene.selected):
            continue
        b = st.box

        def inter(q, b=b, st=st):
            iw = min(b[2], q[2]) - max(b[0], q[0])
            ih = min(b[3], q[3]) - max(b[1], q[1])
            return max(iw, 0.0) * max(ih, 0.0) / max(st.area, 1e-12)

        in_sel = max((inter(sel.box) for sel in scene.selected), default=0.0)
        for par in parents:
            q = par.box
            gap = max(b[0] - q[2], q[0] - b[2], b[1] - q[3], q[1] - b[3], 0.0)
            if gap > 0.12:
                continue
            g_ = cs.grown(b, cs.ENCLOSE_PAD)
            iw = min(x1, g_[2]) - max(x0, g_[0])
            ih = min(y1, g_[3]) - max(y0, g_[1])
            f = max(iw, 0.0) * max(ih, 0.0) / max((g_[2] - g_[0]) * (g_[3] - g_[1]), 1e-12)
            att.append({"label": st.label, "kind": st.kind, "inter": inter(q), "gap": gap,
                        "in_sel": in_sel, "f": f, "parent": par.kind})  # fmt: skip
            break
    aps: dict[str, list] = {}
    for k, seg in (segs or {}).items():
        gh, gw = seg.shape
        ys = (np.arange(gh) + 0.5) / gh
        xs = (np.arange(gw) + 0.5) / gw
        inside = ((ys >= y0) & (ys <= y1))[:, None] & ((xs >= x0) & (xs <= x1))[None, :]
        others = [
            _patch_mask(o.box, gh, gw)
            for o in scene.everything
            if o.kind in ("person", "animal", "object") and o.sid not in sel_sids
        ]
        info = {}
        for i in np.unique(seg):
            if not i:
                continue
            m = seg == i
            n = int(m.sum())
            info[int(i)] = {
                "n": n, "area": n / m.size,
                "sides": int(m[0].any()) + int(m[-1].any()) + int(m[:, 0].any())
                + int(m[:, -1].any()),
                "other": max((float((m & o).sum()) / n for o in others), default=0.0),
                "out": int((m & ~inside).sum()), "in": bool((m & inside).any()),
            }  # fmt: skip
        rows = []
        for s in scene.selected:
            if s.kind not in ("object", "point", "animal", "person") or (
                s.kind == "person" and s.select_mode == "face"
            ):
                continue
            box_m = _patch_mask(s.box, gh, gw)
            ext_m = box_m | (_patch_mask(s.ext, gh, gw) if s.ext else box_m)
            for i, inf in info.items():
                m = seg == i
                own = float((m & box_m).sum()) / inf["n"]
                c = []
                for reg in (box_m, ext_m):
                    near = reg
                    row = []
                    for _gap in (1, 2):
                        near = cs._dilate(near)
                        row.append(int((m & near).sum()))
                    c.append(row)
                if max(c[0][1], c[1][1]) < 1 or own >= 0.95:
                    continue
                cols = np.nonzero(box_m.any(0))[0]
                rows_ = np.nonzero(box_m.any(1))[0]
                cb = []
                for gap in (1, 2):  # contact BELOW the box: rows bottom+1..bottom+gap, box columns
                    lo, hi = rows_.max() + 1, min(gh, rows_.max() + 1 + gap)
                    cb.append(int(m[lo:hi, cols.min() : cols.max() + 1].sum()) if lo < gh else 0)
                rows.append({"kind": s.kind, "seg": i, "own": own,
                             "own_x": float((m & ext_m).sum()) / inf["n"], "c": c, "cb": cb,
                             "wb": int(len(cols)), **inf})  # fmt: skip
        aps[str(k)] = rows
    return {"att": att, "aps": aps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default=et.ALL_SETS)
    ap.add_argument("--click-map", choices=["subject", "legacy"], default="subject")
    ap.add_argument("--root", default=str(ROOT / "data" / "tmp" / "crop_train_env"))
    a = ap.parse_args()
    et.check_harness()
    folder, labels, groups = et.build(Path(a.root), a.sets.split(","))
    et.install_clicks(labels, a.click_map)
    env = ce.Env(folder, sorted(labels), Settings())
    rows = []
    toks: dict = {}
    seg_cache: dict = {}

    def segs_of(name):
        if name not in seg_cache:
            t = toks.get(name)
            seg_cache[name] = (
                {k: pf.segments(t, k) for k in KS} if t is not None else None
            )
        return seg_cache[name]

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
                toks[name] = ce.pcrop._tokens_for(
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
                    ztokens=sset.ztokens,  # as run_suggest: the re-ranker picks the same top-1
                    segments=sset.segments,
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
                        "inputs": {
                            **rule_inputs(scene, r, toks.get(name)),
                            **extra_inputs(scene, r, segs_of(name)),
                        },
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
