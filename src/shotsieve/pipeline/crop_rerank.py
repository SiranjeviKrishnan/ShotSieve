"""T30: learned re-ranker for crop candidates (docs/11_CROP.md section 16.2). Pure numpy.

A ridge regression of the IoU with a labelled reference crop on 50 features of a candidate that
already passed the hard constraints: the hand-made `E_*` terms (15), simple geometry (15) and
embedding terms (20) pooled from the DINOv2 patch tokens over the crop (an integral image of the
tokens projected to 16 dimensions, stored in the shoot's cull.db next to the subjects, so no model
pass is needed). Final score = alpha * learned + (1 - alpha) * hand-made, both rescaled over the
candidate pool.

The re-ranker only orders feasible candidates. It never touches the hard constraints (face and
subject containment, ratio, minimum size) and the warnings are computed geometrically on the crop
that is returned, so the learned score cannot add or remove a warning.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WEIGHTS_FILE = Path(__file__).with_name("crop_rerank_v1.npz")
TERMS = (
    "thirds", "head", "lead", "cut", "strangers", "clear", "sal", "size", "horizon", "halo",
    "hthirds", "fill", "balance", "sym", "lead2",
)  # fmt: skip
GEOM = (
    "cx", "cy", "e0", "e1", "e2", "e3", "fill_log", "full", "h", "log_area", "u", "u2", "v", "v2",
    "w",
)  # fmt: skip
EMB = ("e_sub", "e_sub_rel", "e_share", "e_img") + tuple(f"e_pc{i}" for i in range(16))
NAMES = TERMS + GEOM + EMB
N_TERMS, N_GEOM, N_EMB = len(TERMS), len(GEOM), len(EMB)
DIM = 16  # projected token dimension
POOL = 2500  # candidates (best by the hand-made score) that are re-scored
STRONG = 0.6  # cosine to the subject prototype that counts as "the subject" in the projection
ENABLED = True
# The learned score copies the human bias towards tight crops and knows nothing about strangers or
# the subject halo, so the hand-made "do not hurt" terms stay in as penalties (z-score units of the
# blended score), scaled by how much of each rule is violated.
ALPHA = -1.0  # >= 0 overrides the stored alpha (evaluation only)
SKIP_CROWD = True  # crowds (>= 3 unselected people) keep the hand-made scorer
STRANGER_FREE_MIN = 0  # keep only stranger-free candidates in the pool when at least this many
PEN = {"strangers": 6.0, "halo": 2.0, "cut": 1.0, "ecut": 3.0}


@dataclass
class Model:
    w: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    alpha: float
    proj: np.ndarray  # (384, DIM) token projection
    version: str

    def project(self, tokens: np.ndarray) -> np.ndarray:
        return (np.asarray(tokens, np.float32) @ self.proj).astype(np.float16)

    def learned(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mu) / self.sd) @ self.w


_lock = threading.Lock()
_model: Model | None | bool = False  # False = not loaded yet


def load(path: str | Path | None = None) -> Model | None:
    """The shipped model (cached); None when the file is missing or unreadable."""
    global _model
    with _lock:
        if _model is False or path is not None:
            try:
                z = np.load(path or WEIGHTS_FILE, allow_pickle=False)
                m = Model(
                    z["w"].astype(np.float64), z["mu"].astype(np.float64),
                    z["sd"].astype(np.float64), float(z["alpha"]),
                    z["proj"].astype(np.float32), str(z["version"]),
                )  # fmt: skip
                if len(m.w) != len(NAMES) or m.proj.shape[1] != DIM:
                    m = None
            except (OSError, KeyError, ValueError):
                m = None
            if path is not None:
                return m
            _model = m
        return _model or None


def active() -> Model | None:
    return load() if ENABLED else None


# ---- features --------------------------------------------------------------------------------


def _integral(a: np.ndarray) -> np.ndarray:
    c = np.zeros((a.shape[0] + 1, a.shape[1] + 1, a.shape[2]))
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    return c


class TokenCtx:
    """Per (image, selection) integral images of the projected tokens (built once per scene)."""

    def __init__(self, z: np.ndarray | None, scene) -> None:
        self.ok = z is not None and z.ndim == 3 and z.shape[2] == DIM
        if not self.ok:
            return
        from shotsieve.models.patch_features import _patch_mask

        z = np.asarray(z, np.float64)
        self.gh, self.gw = z.shape[:2]
        self.c = _integral(z)
        self.allm = z.mean((0, 1))
        self.has_sub = bool(scene.selected)
        if self.has_sub:
            pm = np.zeros((self.gh, self.gw), bool)
            for s in scene.selected:
                pm |= _patch_mask(s.box, self.gh, self.gw)
            sp = z[pm].mean(0)
            sp = sp / max(float(np.linalg.norm(sp)), 1e-9)
            zn = z / np.maximum(np.linalg.norm(z, axis=2, keepdims=True), 1e-9)
            cos = zn @ sp
            self.cc = _integral(cos[:, :, None])
            self.cos_mean = float(cos.mean())
            strong = (cos >= STRONG).astype(float)
            self.sc = _integral(strong[:, :, None])
            self.strong_total = max(float(self.sc[-1, -1, 0]), 1.0)

    def _ij(self, x0, y0, x1, y1):
        gh, gw = self.gh, self.gw
        j0 = np.clip(np.floor(x0 * gw + 0.5).astype(int), 0, gw - 1)
        j1 = np.clip(np.ceil(x1 * gw - 0.5).astype(int), j0 + 1, gw)
        i0 = np.clip(np.floor(y0 * gh + 0.5).astype(int), 0, gh - 1)
        i1 = np.clip(np.ceil(y1 * gh - 0.5).astype(int), i0 + 1, gh)
        return i0, i1, j0, j1

    @staticmethod
    def _sum(c, i0, i1, j0, j1):
        return c[i1, j1] - c[i0, j1] - c[i1, j0] + c[i0, j0]

    def features(self, x0, y0, x1, y1) -> np.ndarray | None:
        """(n, N_EMB) or None when no tokens exist (the model then sees the training mean)."""
        if not self.ok:
            return None
        i0, i1, j0, j1 = self._ij(x0, y0, x1, y1)
        n = ((i1 - i0) * (j1 - j0)).astype(float)
        m = self._sum(self.c, i0, i1, j0, j1) / n[:, None]
        zn = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        an = self.allm / max(float(np.linalg.norm(self.allm)), 1e-9)
        cimg = zn @ an
        if self.has_sub:
            inside = self._sum(self.cc, i0, i1, j0, j1)[:, 0] / n
            share = self._sum(self.sc, i0, i1, j0, j1)[:, 0] / self.strong_total
            sub = np.stack([inside, inside - self.cos_mean, share], 1)
        else:
            sub = np.zeros((len(n), 3))
        return np.hstack([sub, cimg[:, None], m])


def geometry(scene, x0, y0, x1, y1) -> np.ndarray:
    w, h = x1 - x0, y1 - y0
    if scene.anchor is not None:
        u = (scene.anchor[0] - x0) / w - 0.5
        v = (scene.anchor[1] - y0) / h - 0.5
    else:
        u = v = np.zeros(w.shape)
    if scene.R is not None:
        ar = max((scene.R[2] - scene.R[0]) * (scene.R[3] - scene.R[1]), 1e-9)
        fill = np.log(ar / (w * h))
    else:
        fill = np.zeros(w.shape)
    cols = {
        "cx": (x0 + x1) / 2 - 0.5, "cy": (y0 + y1) / 2 - 0.5,
        "e0": (x0 <= 1e-9).astype(float), "e1": (x1 >= 1 - 1e-9).astype(float),
        "e2": (y0 <= 1e-9).astype(float), "e3": (y1 >= 1 - 1e-9).astype(float),
        "fill_log": fill, "full": ((w >= 0.999) | (h >= 0.999)).astype(float),
        "h": h, "log_area": np.log(w * h), "u": u, "u2": u**2, "v": v, "v2": v**2, "w": w,
    }  # fmt: skip
    return np.stack([cols[k] for k in GEOM], 1)


def base_features(scene, x0, y0, x1, y1, t) -> np.ndarray:
    """(n, N_TERMS + N_GEOM): the part of the features that needs no tokens (also the input of
    the personal adapter)."""
    terms = np.stack([np.asarray(t[k], dtype=np.float64) for k in TERMS], 1)
    return np.hstack([terms, geometry(scene, x0, y0, x1, y1)])


def features(scene, ctx: TokenCtx | None, x0, y0, x1, y1, t, model: Model) -> np.ndarray:
    """(n, len(NAMES)) feature matrix of candidates (terms `t` from `scene.terms`)."""
    n = len(x0)
    terms = np.stack([np.asarray(t[k], dtype=np.float64) for k in TERMS], 1)
    geo = geometry(scene, x0, y0, x1, y1)
    emb = ctx.features(x0, y0, x1, y1) if ctx is not None else None
    if emb is None:
        emb = np.tile(model.mu[N_TERMS + N_GEOM :], (n, 1))  # standardises to 0
    return np.hstack([terms, geo, emb])


# ---- pool scoring ----------------------------------------------------------------------------


def penalty(t) -> np.ndarray:
    return (
        PEN["strangers"] * (1.0 - np.asarray(t["strangers"]))
        + PEN["halo"] * (1.0 - np.asarray(t["halo"]))
        + PEN["cut"] * (1.0 - np.asarray(t["cut"]))
        + PEN["ecut"] * np.minimum(np.asarray(t["ecut"]), 1.0)
    )


def _z(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-9)


@dataclass
class Blend:
    """Pool normalisation, kept so that the local refinement uses the same scale."""

    model: Model
    ctx: TokenCtx | None
    scene: object
    ms: float
    ss: float
    mh: float
    sh: float
    adapter: object | None = None

    def __call__(self, x0, y0, x1, y1, t, hand) -> np.ndarray:
        x = features(self.scene, self.ctx, x0, y0, x1, y1, t, self.model)
        s = self.model.learned(x)
        a = self.model.alpha if ALPHA < 0 else ALPHA
        out = a * (s - self.ms) / self.ss + (1 - a) * (hand - self.mh) / self.sh - penalty(t)
        if self.adapter is not None:
            out = out + self.adapter.bonus(x[:, : N_TERMS + N_GEOM])
        return out


def rescore(scene, ctx, x0, y0, x1, y1, t, hand, order, adapter=None):
    """Blend over the pool `order` (indices, best hand score first, feasible only).

    Returns (new order of the pool, final scores of the pool, Blend for later local scoring)."""
    model = active()
    assert model is not None
    idx = order[:POOL]
    if STRANGER_FREE_MIN and "ncut" in t:
        free = np.asarray(t["ncut"])[idx] <= 0
        if free.sum() >= STRANGER_FREE_MIN:
            idx = idx[free]
    sub = {k: np.asarray(v)[idx] for k, v in t.items() if k in TERMS or k in ("ecut", "ncut")}
    x = features(scene, ctx, x0[idx], y0[idx], x1[idx], y1[idx], sub, model)
    s = model.learned(x)
    h = hand[idx]
    b = Blend(model, ctx, scene, float(s.mean()), float(s.std()) + 1e-9, float(h.mean()),
              float(h.std()) + 1e-9, adapter)  # fmt: skip
    a = model.alpha if ALPHA < 0 else ALPHA
    final = a * (s - b.ms) / b.ss + (1 - a) * (h - b.mh) / b.sh - penalty(sub)
    if adapter is not None:
        final = final + adapter.bonus(x[:, : N_TERMS + N_GEOM])
    new = idx[np.argsort(-final, kind="stable")]
    return new, final, b
