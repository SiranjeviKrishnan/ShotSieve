"""T30: the personal crop adapter (docs/11_CROP.md section 16.3).

A small per-user weight vector over the 30 hand-made and geometry features of a crop candidate
(`crop_rerank.TERMS + GEOM`), learned on this machine from the user's own Apply / adjust / Reject
events, by online pairwise logistic updates (the accepted crop against the crops that were shown
but not taken). It lives in one file next to the personal culling model, so it is shared by every
shoot (each event is also kept per shoot in `crop_events`, and the shown candidates in
`crop_feats`, in that shoot's cull.db). It has no effect before `MIN_EVENTS` learned events, ramps
up over the next `RAMP`, and its bonus is capped at `CAP` score units (the blended score is in
z-score units, a typical gap between two good crops is about 0.5), so it can reorder close
candidates but never override the hard constraints or the warnings: those are computed on the crop
that is returned, after the choice.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from shotsieve.config import data_dir
from shotsieve.pipeline import crop_rerank as rr

NF = rr.N_TERMS + rr.N_GEOM
MIN_EVENTS = 30  # events before the adapter has any effect
RAMP = 60  # events over which the effect grows to its cap
CAP = 0.35  # largest bonus, in blended-score units
LR = 0.15
L2 = 0.02
FILE_NAME = "crop_personal.json"
_lock = threading.Lock()


def default_path() -> Path:
    return data_dir() / FILE_NAME


class Adapter:
    def __init__(self, w: np.ndarray | None = None, n: int = 0, mu=None, sd=None) -> None:
        self.w = np.zeros(NF) if w is None else np.asarray(w, dtype=np.float64)
        self.n = int(n)
        self.mu = mu
        self.sd = sd

    # ---- effect ----
    def strength(self) -> float:
        if self.n < MIN_EVENTS:
            return 0.0
        return min(1.0, (self.n - MIN_EVENTS + 1) / RAMP)

    def active(self) -> bool:
        return self.strength() > 0 and self.mu is not None

    def bonus(self, x: np.ndarray) -> np.ndarray:
        """Bonus for a candidate matrix `x` (n, NF) of raw base features."""
        if not self.active():
            return np.zeros(len(x))
        s = ((x - self.mu) / self.sd) @ self.w
        return CAP * self.strength() * np.tanh(s)

    # ---- learning ----
    def update(self, pos: np.ndarray, neg: np.ndarray, weight: float = 1.0) -> None:
        """One pairwise step: the `pos` feature vector should beat every row of `neg`."""
        if self.mu is None:
            return
        zp = (np.asarray(pos, float) - self.mu) / self.sd
        zn = (np.atleast_2d(neg).astype(float) - self.mu) / self.sd
        for row in zn:
            d = zp - row
            p = 1.0 / (1.0 + np.exp(np.clip(self.w @ d, -30, 30)))  # 1 - sigmoid(w.d)
            self.w += weight * LR * (p * d - L2 * self.w) / max(len(zn), 1) * 2.0
        self.n += 1

    # ---- file ----
    def to_json(self) -> dict[str, Any]:
        return {"version": 1, "n": self.n, "w": [round(float(v), 6) for v in self.w],
                "updated": time.time()}  # fmt: skip


def _norms() -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    m = rr.load()
    if m is None:
        return None, None
    return m.mu[:NF], m.sd[:NF]


def load(path: str | Path | None = None) -> Adapter:
    mu, sd = _norms()
    p = Path(path) if path else default_path()
    try:
        d = json.loads(p.read_text())
        w = np.asarray(d["w"], dtype=np.float64)
        if d.get("version") == 1 and len(w) == NF:
            return Adapter(w, int(d["n"]), mu, sd)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return Adapter(None, 0, mu, sd)


def save(a: Adapter, path: str | Path | None = None) -> None:
    p = Path(path) if path else default_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(a.to_json()))
    tmp.replace(p)


def reset(path: str | Path | None = None) -> None:
    p = Path(path) if path else default_path()
    p.unlink(missing_ok=True)


def status(path: str | Path | None = None) -> dict[str, Any]:
    a = load(path)
    return {"events": a.n, "min_events": MIN_EVENTS, "active": a.active(),
            "strength": round(a.strength(), 3), "cap": CAP}  # fmt: skip


def learn(
    feats: list[list[float]],
    taken: int | None,
    pos: list[float] | None,
    action: str,
    path: str | Path | None = None,
) -> bool:
    """Learn from one event. `feats` = base features of the candidates that were shown, `taken` =
    index of the accepted (or, for a reject, the rejected) one, `pos` = features of an adjusted
    crop. Returns True when the adapter was updated."""
    if not feats:
        return False
    x = np.asarray(feats, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != NF:
        return False
    with _lock:
        a = load(path)
        if a.mu is None:
            return False
        if action == "accept" and taken is not None and 0 <= taken < len(x) and len(x) > 1:
            a.update(x[taken], np.delete(x, taken, axis=0))
        elif action == "adjust" and pos is not None:
            neg = x[taken : taken + 1] if taken is not None and 0 <= taken < len(x) else x
            a.update(np.asarray(pos, dtype=np.float64), neg)
        elif action == "reject" and taken is not None and 0 <= taken < len(x) and len(x) > 1:
            others = np.delete(x, taken, axis=0)
            a.update(others.mean(0), x[taken : taken + 1], weight=0.5)
        else:
            return False
        save(a, path)
    return True
