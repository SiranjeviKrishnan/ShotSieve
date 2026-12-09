"""T31 step 6: choose the attached-object (step 4) and attached-part-segment (step 5) flag rules
jointly with the T30 rules on TRAIN, with leave-one-image-out (LOO).

Input: `scripts/dump_crop_pairs.py --out pairs.json` (130 images, 1040 pairs; the warnings never
change the picked crop, so the table is enough). The T30 base family (`fit_crop_flags.family`) is
pruned to its (silent, false-alarm) Pareto members; every combination base x attached x APS is
scored; the LOO picks the combination on the other images (silent first, then false alarms) and
scores it on the held-out image.

    uv run python scripts/fit_crop_t31.py pairs.json [--cap 0.42]
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np

from fit_crop_flags import SHIPPED, family2, flag

HELD = {
    "tennis_racket", "baseball_bat", "baseball_glove", "sports_ball", "frisbee", "skis",
    "snowboard", "skateboard", "surfboard", "kite", "umbrella", "bicycle", "motorcycle", "horse",
}  # fmt: skip
ENC_IN = 0.8
SHIP2 = {**SHIPPED, 'crowd_f': 0.2}


def att_flag(r: dict, q: dict) -> bool:
    for a in r["inputs"]["att"]:
        if a["in_sel"] >= ENC_IN:
            continue
        if q["labels"] == "held" and a["label"] not in HELD:
            continue
        if not (a["inter"] >= q["min"] or a["gap"] <= q["gap"]):
            continue
        if 0.02 < a["f"] < q["inn"]:
            return True
    return False


def aps_flag(r: dict, p: dict) -> bool:
    kinds = {"object", "point"} | ({"animal"} if p["animals"] else set()) | (
        {"person"} if p["persons"] else set()
    )
    for e in r["inputs"]["aps"].get(str(p["k"]), []):
        if e["kind"] not in kinds or e["sides"] >= 3 or e["area"] > p["bg"] or e["other"] >= 0.8:
            continue
        own = e["own_x"] if p["ext"] else e["own"]
        if own >= 0.5:
            continue
        if p["below"]:  # the segment lies under the box: contact along its bottom edge
            if e["cb"][p["gap"] - 1] < max(p["contact"], p["below"] * e["wb"]):
                continue
        elif e["c"][1 if p["ext"] else 0][p["gap"] - 1] < p["contact"]:
            continue
        if e["in"] and e["out"] >= max(p["minout"], 0.05 * e["n"]):
            return True
    return False


def att_family() -> list[dict]:
    return [
        dict(min=a, gap=b, inn=c, labels=d)
        for a, b, c, d in itertools.product([0.05, 0.15, 0.3], [0.0, 1 / 32], [0.8, 0.9, 0.95],
                                            ["all", "held"])
    ]  # fmt: skip


def aps_family() -> list[dict]:
    return [
        dict(k=k, gap=g, contact=c, bg=bg, minout=m, animals=an, persons=pe, ext=ex, below=bl)
        for k, g, c, bg, m, an, pe, ex, bl in itertools.product(
            [4, 6, 8, 10, 12], [1, 2], [2, 3], [0.3], [4, 8, 12, 16], [False], [False, True],
            [False], [None, 0.3, 0.5, 0.7],
        )
    ]  # fmt: skip


def main() -> None:
    rows = json.loads(open(sys.argv[1]).read())
    cap = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 0.42
    names = sorted({r["name"] for r in rows})
    img = np.array([names.index(r["name"]) for r in rows])
    good = np.array([r["good"] for r in rows])
    n_img = len(names)
    onehot = np.eye(n_img, dtype=np.float32)[img]  # (pairs, images)
    ng = int(good.sum())

    fam = family2()
    bflags = np.array([[flag(r, p) for r in rows] for p in fam])
    bs, bf = (~bflags & ~good).sum(1), (bflags & good).sum(1)
    keep = {int(i) for i in range(len(fam)) if fam[i] == SHIP2}
    order = np.lexsort((bf, bs))
    best_f = 10**9
    for i in order:  # Pareto frontier of (silent, false alarm)
        if bf[i] < best_f:
            keep.add(int(i))
            best_f = bf[i]
    for i in np.argsort(bf + 10 * bs)[:50]:  # near-Pareto members as well
        keep.add(int(i))
    keep_l = sorted(keep)
    base = bflags[keep_l]
    print(f"base members {len(keep_l)} (of {len(fam)}); shipped silent/FA:",
          int(bs[[i for i in range(len(fam)) if fam[i] == SHIP2][0]]),
          int(bf[[i for i in range(len(fam)) if fam[i] == SHIP2][0]]))  # fmt: skip
    af, pf_ = att_family(), aps_family()
    A = np.array([[False] * len(rows)] + [[att_flag(r, q) for r in rows] for q in af])
    B = np.array([[False] * len(rows)] + [[aps_flag(r, p) for r in rows] for p in pf_])
    A_id = [None, *af]
    B_id = [None, *pf_]
    print("extras:", len(A), "x", len(B))
    # per combination: silent / false alarms per image, then totals
    ncomb = len(base) * len(A) * len(B)
    S = np.zeros((ncomb, n_img), np.int16)
    F = np.zeros((ncomb, n_img), np.int16)
    idx = 0
    index = []
    for bi in range(len(base)):
        for ai in range(len(A)):
            u = base[bi] | A[ai]
            miss = (~good & ~u)[None, :] & ~B
            fa = (good & u)[None, :] | (good[None, :] & B)
            S[idx : idx + len(B)] = (miss.astype(np.float32) @ onehot).astype(np.int16)
            F[idx : idx + len(B)] = (fa.astype(np.float32) @ onehot).astype(np.int16)
            index += [(bi, ai, bj) for bj in range(len(B))]
            idx += len(B)
    St, Ft = S.sum(1), F.sum(1)
    rate = Ft / ng
    print("combinations", ncomb)
    # Pareto table in-sample: for each silent count the best false-alarm rate
    print("in-sample Pareto (silent -> lowest FA):")
    for s_ in sorted(set(St.tolist()))[:6]:
        m = St == s_
        j = int(np.argmin(np.where(m, Ft, 10**9)))
        bi, ai, bj = index[j]
        print(f"  silent {s_}: FA {rate[j]:.3f} base {keep_l[bi]} att {A_id[ai]} aps {B_id[bj]}")
    # leave-one-image-out
    loo_s = loo_f = 0
    bad = []
    pick = []
    for k in range(n_img):
        cost = (St - S[:, k]).astype(np.int64) * 100000 + (Ft - F[:, k])
        j = int(np.argmin(cost))
        pick.append(j)
        loo_s += int(S[j, k])
        loo_f += int(F[j, k])
        if S[j, k]:
            bad.append((names[k], int(S[j, k])))
    print(f"LOO: silent {loo_s} {bad}, FA {loo_f / ng:.3f}")
    ok = np.where(St == 0)[0]
    if len(ok):
        j = int(ok[np.argmin(Ft[ok])])
        bi, ai, bj = index[j]
        print(f"best in-sample 0-silent: FA {rate[j]:.3f} (cap {cap}); base {fam[keep_l[bi]]}"
              f"\n  att {A_id[ai]}\n  aps {B_id[bj]}")  # fmt: skip
    # the combinations that are 0 silent in-sample AND whose own LOO is 0 are not defined (the LOO
    # picks per image); report the number of distinct LOO picks
    print("distinct LOO picks:", len(set(pick)))
    np.savez_compressed(
        sys.argv[1] + ".t31.npz", S=S, F=F, index=np.array(index), keep=np.array(keep_l),
    )


if __name__ == "__main__":
    main()
