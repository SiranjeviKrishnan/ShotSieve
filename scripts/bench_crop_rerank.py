"""T30: cost of the learned re-ranker per suggestion (CPU time, hand-made scorer vs re-ranker) and
the resident-memory change. Detection is cached, so this times only `run_suggest`.

    uv run python scripts/bench_crop_rerank.py [--reps 3]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tests import crop_eval as ce  # noqa: E402

import fit_crop_rerank as fr  # noqa: E402
from shotsieve.pipeline import crop_geom as g  # noqa: E402
from shotsieve.pipeline import crop_personal as cp  # noqa: E402
from shotsieve.pipeline import crop_rerank as rr  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    env, labels = fr.make_env(["crop", "crop_h", "crop2", "crop3"])
    names = sorted(labels)
    proc = psutil.Process()
    rr.ENABLED = True
    jobs = []
    for n in names:
        lab = labels[n]
        w, h = lab["w"], lab["h"]
        subs = [(s["kind"], ce.norm_box(s["box_px"], w, h), s["must"]) for s in lab["subjects"]]
        musts = [b for _, b, m in subs if m]
        sset = env.subjects(n)
        sel, pts = env.select(n, musts, [b for _, b, _m in subs]) if musts else ([], [])
        jobs.append((sset, sel, pts))
    ratio = g.parse_ratio("4:5")
    ad = cp.Adapter(np.ones(cp.NF) * 0.1, 200, rr.load().mu[: cp.NF], rr.load().sd[: cp.NF])

    def run(enabled: bool, adapter=None) -> float:
        rr.ENABLED = enabled
        best = []
        for _ in range(a.reps):
            t0 = time.process_time()
            for sset, sel, pts in jobs:
                ce.pcrop.run_suggest(sset, sel, ratio, 3, env.settings, extra=pts, adapter=adapter)
            best.append((time.process_time() - t0) / len(jobs) * 1000)
        return min(best)

    run(False)  # warm up
    rss0 = proc.memory_info().rss
    hand = run(False)
    rr.load()
    rss1 = proc.memory_info().rss
    learned = run(True)
    withad = run(True, ad)
    rss2 = proc.memory_info().rss
    print(f"images {len(jobs)}, 4:5, 3 candidates, CPU ms per suggestion (best of {a.reps})")
    print(f"hand-made only      {hand:7.1f} ms")
    print(f"re-ranker           {learned:7.1f} ms   (+{learned - hand:.1f})")
    print(f"re-ranker + adapter {withad:7.1f} ms   (+{withad - hand:.1f})")
    print(f"RSS: before {rss0 / 2**20:.0f} MB, model loaded +{(rss1 - rss0) / 2**20:.1f} MB, "
          f"after the re-ranked runs +{(rss2 - rss0) / 2**20:.1f} MB")  # fmt: skip
    env.close()


if __name__ == "__main__":
    main()
