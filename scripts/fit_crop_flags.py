"""T30 step 1: choose the `subject_may_be_cut` rule parameters on TRAIN and cross-validate them.

Reads the per-pair table written by `scripts/dump_crop_pairs.py` (top-1 crop of every (image, ratio)
pair plus the raw inputs of every warning rule; the flag rules never change which crop is picked, so
the table is enough). The parameter family is small on purpose (4 numbers per kind group, the peak
and enclosing rules, the infeasible fall-through); the best member under "no silent cut first, then
fewest false alarms" is the shipped rule. Leave-one-image-out: the family member is chosen on the
other 87 images and scored on the held-out image.

    uv run python scripts/dump_crop_pairs.py --out pairs.json
    uv run python scripts/fit_crop_flags.py pairs.json
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np

CUR = dict(
    t_p=1, t_o=1, m_p="dil", m_o="dil", peak_p=0.15, peak_o=0.15, inf_box=None, enc_hi=0.98,
    m_fb=None,
)  # T29 rule (the baseline)  # fmt: skip
SHIPPED = dict(
    t_p=16, t_o=8, m_p="dil", m_o="near4", peak_p=2.0, peak_o=0.15, inf_box=None, enc_hi=0.9,
    m_fb=None,
)  # fmt: skip


def flag(r: dict, p: dict) -> bool:
    i = r["inputs"]
    crowd = i["crowd"]
    if r["infeasible"]:
        mb = min((s["box_in"] for s in i["sel"]), default=1.0)
        if p["inf_box"] is None or mb < p["inf_box"]:
            return True
    for h in i["halos"]:
        if h["n_in"] == 0:
            continue
        person = h["kind"] == "person"
        if crowd:  # T29 crowd rule, unchanged
            v, need = h["out_dil"], max(1, p.get("crowd_f", 0.2) * h["n"])
        else:
            m = p["m_p" if person else "m_o"]
            if h["source"] == "fallback" and p.get("m_fb"):
                m = p["m_fb"]  # T31: a fallback box is not an extent: `near` is meaningless
            t = p["t_p" if person else "t_o"]
            v = {"dil": h["out_dil"], "near4": h["near"]["4"], "raw": h["out_raw"]}[m]
            need = max(t, 0.03 * h["n"])
        if v >= need and v > 0:
            return True
    pk = i["peak"]
    if pk and pk["has_sel"]:
        only_persons = all(s["kind"] == "person" for s in i["sel"])
        if pk["cut"] > p["peak_p" if only_persons else "peak_o"]:
            return True
    return any(0.02 < e["f"] < p["enc_hi"] for e in i["enc"])


def family2() -> list[dict]:
    """T31 family: finer person / object thresholds, the crowd fraction, the fallback rule."""
    return [
        dict(t_p=a, t_o=b, m_p="dil", m_o=d, peak_p=2.0, peak_o=f, inf_box=None, enc_hi=h, m_fb=i,
             crowd_f=j)
        for a, b, d, f, h, i, j in itertools.product(
            [8, 12, 16, 24], [4, 8, 12, 16], ["dil", "near4"], [0.15, 0.3], [0.98, 0.9],
            [None, "dil", "raw"], [0.2, 0.12, 0.08],
        )
    ]  # fmt: skip


def family(fallback: bool = False) -> list[dict]:
    return [
        dict(t_p=a, t_o=b, m_p=c, m_o=d, peak_p=e, peak_o=f, inf_box=g, enc_hi=h, m_fb=i)
        for a, b, c, d, e, f, g, h, i in itertools.product(
            [1, 2, 4, 8, 16], [1, 2, 4, 8, 16], ["dil", "near4"], ["dil", "near4"],
            [0.15, 0.3, 2.0], [0.15, 0.3, 2.0], [None, 0.999], [0.98, 0.9],
            [None, "dil", "raw"] if fallback else [None],
        )
    ]  # fmt: skip


def main() -> None:
    rows = json.loads(open(sys.argv[1]).read())
    names = sorted({r["name"] for r in rows})
    img = np.array([names.index(r["name"]) for r in rows])
    good = np.array([r["good"] for r in rows])
    feas = np.array([r["feasible"] for r in rows])
    fam = family()
    flags = np.array([[flag(r, p) for r in rows] for p in fam])  # (members, pairs)

    def score(sel):
        miss = ~flags[:, sel] & ~good[sel]
        fa = flags[:, sel] & good[sel]
        return miss.sum(1), fa.sum(1)

    allp = np.ones(len(rows), bool)
    s_all, f_all = score(allp)
    best = int(np.argmin(s_all * 1000 + f_all))
    base = flag_stats(rows, CUR, good, feas)
    ship = flag_stats(rows, SHIPPED, good, feas)
    print("best in family:", fam[best], "silent", s_all[best], "false alarms", f_all[best])
    print("shipped == best:", fam[best] == SHIPPED)
    loo_s = loo_f = loo_sf = 0
    bad = []
    for k, n in enumerate(names):
        tr, te = img != k, img == k
        s, f = score(tr)
        c = int(np.argmin(s * 1000 + f))
        miss = ~flags[c, te] & ~good[te]
        loo_s += int(miss.sum())
        loo_sf += int((miss & feas[te]).sum())
        loo_f += int((flags[c, te] & good[te]).sum())
        if miss.any():
            bad.append((n, int(miss.sum())))
    ng, nb, nf = int(good.sum()), int((~good).sum()), int(feas.sum())
    print(f"pairs {len(rows)}, good {ng}, bad {nb}, feasible {nf}")
    print(f"{'':16s}{'silent':>8s}{'(feasible)':>12s}{'false alarm':>14s}")
    for tag, st in (("T29 baseline", base), ("T30 in-sample", ship)):
        print(f"{tag:16s}{st[0]:8d}{st[1]:12d}{st[2] / ng:14.3f}")
    print(f"{'T30 leave-1-out':16s}{loo_s:8d}{loo_sf:12d}{loo_f / ng:14.3f}   silent in: {bad}")
    print(f"no_cut_without_warning: in-sample {1 - ship[0] / nb:.3f}, LOO {1 - loo_s / nb:.3f}")
    print(f"containment (feasible, silent only): in-sample {1 - ship[1] / nf:.3f}, "
          f"LOO {1 - loo_sf / nf:.3f}")  # fmt: skip


def flag_stats(rows, p, good, feas):
    f = np.array([flag(r, p) for r in rows])
    miss = ~f & ~good
    return int(miss.sum()), int((miss & feas).sum()), int((f & good).sum())


if __name__ == "__main__":
    main()
