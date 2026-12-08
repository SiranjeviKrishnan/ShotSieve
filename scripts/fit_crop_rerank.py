"""T30 step 2: fit and cross-validate the learned crop re-ranker on the TRAIN references.

Candidates are the feasible crops of every (train image, reference ratio) pair that has a labelled
reference crop (the hard constraints already applied); the target is the IoU with the reference.
A ridge regression (numpy) is fitted per fold (leave-one-image-out) and the final score is
`alpha * learned + (1 - alpha) * hand-made`, both rescaled over the candidate pool. The table is the
cross-validated best-of-3 hit rate (IoU >= 0.75 with the reference), the mean best-of-3 IoU and the
top-1 gap to the centre crop (ref_gap). `--out` fits on everything and writes the shipped file.

    uv run python scripts/fit_crop_rerank.py --cv
    uv run python scripts/fit_crop_rerank.py --out src/shotsieve/pipeline/crop_rerank_v1.npz \
        --lam 0.01 --alpha 0.7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tests import crop_eval as ce  # noqa: E402

import eval_crop_train as et  # noqa: E402
from fit_crop_t29 import iou_vec  # noqa: E402
from shotsieve.config import Settings  # noqa: E402
from shotsieve.pipeline import crop as pcrop  # noqa: E402
from shotsieve.pipeline import crop_geom as g  # noqa: E402
from shotsieve.pipeline import crop_rerank as rr  # noqa: E402
from shotsieve.pipeline import crop_score as cs  # noqa: E402

N_BASE = rr.N_TERMS + rr.N_GEOM


def make_env(sets: list[str]):
    folder, labels, _ = et.build(ROOT / "data" / "tmp" / "crop_train_env", sets)
    clicks = json.loads((et.FIX / "crop3" / "point_clicks.json").read_text())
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
    return ce.Env(folder, sorted(labels), Settings()), labels


def fit_projection(env, names, dim: int = rr.DIM) -> np.ndarray:
    toks = []
    for n in names:
        t = pcrop._tokens_for(env.folder, env.ids[env.paths[n]], env.paths[n], env.settings)
        toks.append(t.reshape(-1, t.shape[-1]))
    allt = np.concatenate(toks)
    _u, _s, vt = np.linalg.svd(allt[::7] - allt.mean(0), full_matrices=False)
    return vt[:dim].T.astype(np.float32)


def build_cases(env, labels, names, proj):
    dummy = rr.Model(np.zeros(len(rr.NAMES)), np.zeros(len(rr.NAMES)), np.ones(len(rr.NAMES)),
                     0.0, proj, "fit")  # fmt: skip
    cases = []
    for name in names:
        lab = labels[name]
        w, h = lab["w"], lab["h"]
        subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
        musts = [b for _, b, m in subs if m]
        sset = env.subjects(name)
        sel, pts = env.select(name, musts, [b for _, b, _m in subs]) if musts else ([], [])
        tok = pcrop._tokens_for(env.folder, env.ids[env.paths[name]], env.paths[name], env.settings)
        z = dummy.project(tok)
        for rt, ref in (lab.get("reference_px") or {}).items():
            rb = ce.norm_box(ref, w, h)
            scene = cs.Scene(
                sel, [*sset.subjects, *pts], sset.fw, sset.fh, sset.saliency, sset.horizon, None,
                sset.peak, sset.symmetry, sset.horizon_pref, ztokens=z,
            )  # fmt: skip
            a, b = g.parse_ratio(rt).resolve(sset.fw, sset.fh)
            X0, Y0, W, infe, k, _ = cs._candidates(scene, a, b, 1200)
            if infe or not sel:
                continue
            X1, Y1 = X0 + W, Y0 + W * k
            t = scene.terms(X0, Y0, X1, Y1)
            hand = scene.total(t)
            obj = np.where(scene.feasible_mask(X0, Y0, X1, Y1), hand, -np.inf)
            kk = min(rr.POOL, int(np.isfinite(obj).sum()))
            if kk < 3:
                continue
            top = np.argpartition(-obj, kk - 1)[:kk]
            top = top[np.argsort(-obj[top], kind="stable")]
            sub = {kk_: np.asarray(v)[top] for kk_, v in t.items() if kk_ in rr.TERMS}
            ctx = rr.TokenCtx(z, scene)
            F = rr.features(scene, ctx, X0[top], Y0[top], X1[top], Y1[top], sub, dummy)
            cases.append(
                {
                    "name": name, "ratio": rt, "F": F, "hand": hand[top],
                    "iou": iou_vec(X0[top], Y0[top], X1[top], Y1[top], rb),
                    "box": (X0[top], Y0[top], X1[top], Y1[top]),
                    "centre": ce.iou(ce.centre_crop(rt, sset.fw, sset.fh).as_tuple(), rb),
                }
            )  # fmt: skip
    return cases


def ridge(cases, lam, ncols):
    X = np.vstack([c["F"][:, :ncols] for c in cases])
    y = np.concatenate([c["iou"] - c["iou"].mean() for c in cases])
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    Xs = (X - mu) / sd
    w = np.linalg.solve(Xs.T @ Xs + lam * len(Xs) * np.eye(Xs.shape[1]), Xs.T @ y)
    return w, mu, sd


def z(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def pick3(c, final):
    X0, Y0, X1, Y1 = c["box"]
    return cs._diverse(np.argsort(-final, kind="stable"), X0, Y0, X1, Y1, 3)


def evaluate(cases, scorer):
    hit, i3, i1, cen = 0, [], [], []
    for c in cases:
        picks = pick3(c, scorer(c))
        b3 = max(c["iou"][i] for i in picks)
        hit += b3 >= 0.75
        i3.append(b3)
        i1.append(c["iou"][picks[0]])
        cen.append(c["centre"])
    n = len(cases)
    return hit / n, float(np.mean(i3)), float(np.mean(i1) - np.mean(cen))


def loo(cases, ncols, lam, alpha):
    out = []
    for n in sorted({c["name"] for c in cases}):
        tr = [c for c in cases if c["name"] != n]
        te = [c for c in cases if c["name"] == n]
        w, mu, sd = ridge(tr, lam, ncols)
        out += [
            (
                c,
                alpha * z(((c["F"][:, :ncols] - mu) / sd) @ w) + (1 - alpha) * z(c["hand"]),
            )
            for c in te
        ]
    lookup = {id(c): f for c, f in out}
    return evaluate([c for c, _ in out], lambda c: lookup[id(c)])


def merge(parts: list[dict]) -> dict:
    """Add up the raw counters of several `ce.evaluate` results and recompute the harness rates
    (same formulas as `tests/crop_eval.py`, which stays frozen)."""
    st: dict = {}
    for p in parts:
        for k, v in p.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, list):
                st.setdefault(k, []).extend(v)
            elif isinstance(v, int):
                st[k] = st.get(k, 0) + v

    def rate(a, b):
        return st[a] / st[b] if st[b] else float("nan")

    st["containment"] = 1.0 - st["silent_miss"] / st["feasible"]
    st["no_cut_without_warning"] = rate("cut_flagged", "cut_pairs")
    st["stranger_cut_rate"] = rate("stranger_cut_top1", "alt_free_pairs")
    st["ref_best_rate"] = rate("ref_best_ok", "ref_cases")
    st["ref_gap"] = float(np.mean(st["ref_iou_top1"]) - np.mean(st["ref_iou_centre"]))
    st["contain_gain"] = rate("contain_ok", "feasible") - rate("centre_contain_ok", "feasible")
    st["point_contains_rate"] = rate("point_pairs_safe", "point_pairs")
    st["false_alarm_rate"] = rate("false_alarms", "good_pairs")
    return st


def harness_cv(env, labels, names, cases, lam, alpha, proj, version) -> dict:
    """Leave-one-image-out through the real pipeline: refit without the image, then run the frozen
    harness on that image with the refitted model."""
    ncols = len(rr.NAMES)
    saved = rr._model
    parts = []
    try:
        for n in names:
            tr = [c for c in cases if c["name"] != n]
            w, mu, sd = ridge(tr, lam, ncols)
            rr._model = rr.Model(w, mu, sd, alpha, proj, version)
            parts.append(ce.evaluate(env, [n], labels))
    finally:
        rr._model = saved
    return merge(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true")
    ap.add_argument(
        "--cv-harness",
        action="store_true",
        help="leave-one-image-out through the frozen harness (needs the shipped file)",
    )
    ap.add_argument("--out")
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--variant", default="full", choices=["full", "base"])
    ap.add_argument("--sets", default="crop,crop_h,crop2,crop3")
    a = ap.parse_args()
    env, labels = make_env(a.sets.split(","))
    names = sorted(labels)
    proj = fit_projection(env, names)
    cases = build_cases(env, labels, names, proj)
    env.close()
    print("cases", len(cases), "images", len({c["name"] for c in cases}))
    h = evaluate(cases, lambda c: c["hand"])
    print(f"hand-made only: best3 {h[0]:.3f}  iou3 {h[1]:.3f}  ref_gap {h[2]:+.3f}")
    if a.cv:
        print("leave-one-image-out (variant, lambda, alpha): best3 / iou3 / ref_gap")
        for name, ncols in (
            ("base (terms+geometry)", N_BASE),
            ("full (+ token terms)", len(rr.NAMES)),
        ):
            for lam in (0.003, 0.01, 0.03):
                for alpha in (0.5, 0.7, 0.85, 1.0):
                    r = loo(cases, ncols, lam, alpha)
                    print(f"{name:24s} {lam:<6} {alpha:<5} {r[0]:.3f} {r[1]:.3f} {r[2]:+.3f}")
    if a.cv_harness:
        env2, labels2 = make_env(a.sets.split(","))
        m = rr.load()
        keys = (
            "pairs", "containment", "no_cut_without_warning", "silent_miss", "stranger_cut_rate",
            "ref_best_rate", "ref_gap", "contain_gain", "point_contains_rate", "false_alarm_rate",
        )  # fmt: skip
        try:
            rr.ENABLED = True  # first: the detection sets keep the projected tokens
            ins = ce.evaluate(env2, names, labels2)
            cv = harness_cv(env2, labels2, names, cases, a.lam, a.alpha, m.proj, m.version)
            rr.ENABLED = False
            base = ce.evaluate(env2, names, labels2)
        finally:
            env2.close()
        print(f"{'':28s}" + "".join(f"{k[:12]:>13s}" for k in keys))
        for tag, st in (
            ("hand-made only", base),
            ("re-ranker in-sample", ins),
            ("re-ranker leave-1-out", cv),
        ):
            print(f"{tag:28s}" + "".join(f"{st[k]:13.3f}" for k in keys))
    if a.out:
        ncols = N_BASE if a.variant == "base" else len(rr.NAMES)
        w, mu, sd = ridge(cases, a.lam, ncols)
        wf = np.zeros(len(rr.NAMES))
        wf[:ncols] = w
        muf = np.zeros(len(rr.NAMES))
        muf[:ncols] = mu
        sdf = np.ones(len(rr.NAMES))
        sdf[:ncols] = sd
        if ncols < len(rr.NAMES):  # unused columns keep a neutral standardisation
            muf[ncols:], sdf[ncols:] = 0.0, 1.0
        ver = "rr1-" + hashlib.sha256(proj.tobytes() + wf.tobytes()).hexdigest()[:8]
        np.savez_compressed(
            a.out, w=wf.astype(np.float32), mu=muf.astype(np.float32), sd=sdf.astype(np.float32),
            alpha=np.float32(a.alpha), proj=proj.astype(np.float16), version=np.str_(ver),
            names=np.array(rr.NAMES),
        )  # fmt: skip
        m = rr.load(a.out)
        ins = evaluate(
            cases,
            lambda c: a.alpha * z(((c["F"] - m.mu) / m.sd) @ m.w) + (1 - a.alpha) * z(c["hand"]),
        )
        print(f"wrote {a.out} ({Path(a.out).stat().st_size} bytes) version {ver}")
        print(f"in-sample: best3 {ins[0]:.3f}  iou3 {ins[1]:.3f}  ref_gap {ins[2]:+.3f}")


if __name__ == "__main__":
    main()
