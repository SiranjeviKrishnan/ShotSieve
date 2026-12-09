"""Subject-aware crop search (docs/11_CROP.md section 3.4-3.5). Pure numpy, no models.

All rectangles are display-normalised (x, y in [0, 1] per axis). A candidate crop is a rect `C`;
its aspect in full-resolution pixels is fixed by the ratio, so in normalised units
`h_n = w_n * k` with `k = fw*b / (fh*a)`.

Hard constraints (a violating candidate is never returned): inside the frame, exact ratio, every
selected face's safe box fully inside, every other selected safe box >= 98 % inside, minimum size.
When no candidate can satisfy them at this ratio the result is flagged `infeasible` and carries
the largest crop that covers the most safe-box area (faces first): never a silent cut.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from shotsieve.pipeline.crop_geom import Ratio, Rect, snap_rect

_RAW_WEIGHTS: dict[str, float] = {
    "thirds": 0.24, "head": 0.12, "lead": 0.06, "cut": 0.12, "strangers": 0.12,
    "clear": 0.08, "sal": 0.12, "size": 0.10, "horizon": 0.04, "halo": 0.06,
}  # fmt: skip
# `halo` (Review #13 B1', soft twin of `subject_may_be_cut`) was added at 0.06 and all weights
# renormalised to sum to 1; not tuned (one value, tried once on train).
# T29 step C terms. Each one is OFF (weight 0) unless the ablation in docs/11_CROP.md keeps it; the
# weights below are what was fitted on the enlarged TRAIN set (scripts/fit_crop_t29.py).
T29_WEIGHTS: dict[str, float] = {
    "fill": 0.0, "hthirds": 0.18, "sym": 0.0, "balance": 0.0, "lead2": 0.0,
}  # kept: hthirds only (ablation table in docs/11_CROP.md section 12)


def current_weights() -> dict[str, float]:
    """The scorer weights, renormalised to sum 1 (terms with weight 0 are left out)."""
    raw = {**_RAW_WEIGHTS, **{k: v for k, v in T29_WEIGHTS.items() if v > 0}}
    tot = sum(raw.values())
    return {k: v / tot for k, v in raw.items()}


CROP_WEIGHTS: dict[str, float] = current_weights()
SAME_WEIGHT = 0.15
N_WIDTHS = 24
N_POS = 25
MIN_AREA = 0.15
MIN_LONG_EDGE_PX = 1200
DIVERSITY_IOU = 0.70
CONTAIN_NONFACE = 0.98
PAD_PX = 1.5  # search padding so the integer snap can never cut a safe box
FREE_PRESETS = ("original", "1:1", "4:5", "5:4", "2:3", "3:2", "16:9", "9:16")

PHI = 0.381966
LINES_MODE = "thirds"  # thirds | phi (0.382 / 0.618 instead) | both
SYM_MIN = 0.55  # mirror similarity of the DINOv2 patch tokens above which a scene is symmetric
SYM_SIGMA = 0.05  # crop centre vs symmetry axis (fraction of the crop width)
SYM_CENTRE_W = 1.0  # weight of the centre line in a symmetric scene (thirds keep SYM_THIRD_W)
SYM_THIRD_W = 0.5
HORIZON_SIGMA = 0.06
HORIZON_OTHER_W = 0.6  # the line that is not preferred by the sky / ground texture
BAL_SCALE = 0.30  # centre-of-mass offset (crop units) at which E_balance reaches 0
FILL_F0 = 0.35  # preferred share of the crop that the must-keep union takes
FILL_SIGMA = 0.7  # in natural-log units of the share
LEAD2_MIN_OFF = 0.08  # saliency centre of mass vs box centre (box width) before a direction exists
_X_BASE = ((1 / 3, 1.0), (1 / 2, 0.85), (2 / 3, 1.0))
_Y_P_BASE = ((1 / 3, 1.0), (1 / 2, 0.7))
_Y_O_BASE = ((1 / 3, 1.0), (1 / 2, 0.85), (2 / 3, 1.0))


def _lines(base: tuple, centre_w: float | None = None, third_w: float | None = None) -> tuple:
    out = []
    for pos, wt in base:
        if pos == 1 / 2 and centre_w is not None:
            wt = centre_w
        elif pos != 1 / 2 and third_w is not None:
            wt = wt * third_w
        out.append((pos, wt))
    if LINES_MODE in ("phi", "both"):
        phi = [(PHI, 1.0), (1 - PHI, 1.0)]
        if LINES_MODE == "phi":
            out = [(p, w) for p, w in out if p == 1 / 2] + phi
        else:
            out += phi
    return tuple(out)


X_LINES = _X_BASE
Y_LINES_PERSON = _Y_P_BASE
Y_LINES_OTHER = _Y_O_BASE
THIRDS_SIGMA = 0.07
HALO_MIN_OUT = 1  # patches outside the crop before `subject_may_be_cut` (fitted on train)
HALO_MIN_FRAC = 0.03  # fraction of the halo patches outside the crop (T29, train fit)
# T29 step B (fitted on the enlarged TRAIN set; scripts/eval_crop_train.py)
CROWD_MIN = 3  # unselected people before a scene counts as a crowd
STRANGER_STEP = 0.5  # E_strangers loses this much per cut stranger
CROWD_STRANGER_W = 3.0  # weight multiplier of E_strangers in a crowd
ENCLOSE_INSIDE = 0.8  # share of the selected box that lies inside the enclosing detection
ENCLOSE_AREA = 1.2  # the enclosing detection is at least this much bigger
ENCLOSE_PAD = 0.04  # grow the enclosing detection by this share of its size before testing a cut
ENCLOSE_COUNT = 1.0  # a cut person that ENCLOSES a selected subject counts as this many strangers
CROWD_HALO_MIN_OUT = 1  # `HALO_MIN_OUT` in a crowd
CROWD_HALO_MIN_FRAC = 0.12  # `HALO_MIN_FRAC` in a crowd (T31 refit: 0.2 -> 0.12)
PEAK_CUT_MIN = 0.15  # saliency peak holding a selected subject: flag when more is cut
# T30 flag rules (scripts/fit_crop_flags.py; fitted on train, zero silent cuts in-sample): the
# `subject_may_be_cut` warning needs the crop edge to cut a real run of the subject's halo, not just
# come near it. Person halos: dilated-halo patches outside the crop >= max(16, 3 %). Animals,
# objects, points, user boxes: halo patches outside the crop AND within 4 patches of the detected
# box >= max(8, 3 %). Crowds keep the T29 rule (1 patch, 20 %). The peak flag is off when only
# persons are selected (a person box is the subject); an enclosing detection counts as cut when
# less than 90 % of it is inside (it is still penalised from 98 %).
HALO_PERSON_MIN_OUT = 24  # T31 refit (T30: 16)
HALO_OTHER_MIN_OUT = 16  # T31 refit (T30: 8)
HALO_OTHER_NEAR = 4
PEAK_CUT_MIN_PERSON = 2.0  # > 1: never
ENC_FLAG_HI = 0.90
# T31 step 4 (warning only): an unselected object / animal detection ATTACHED to a selected person/
# animal (a held racket, a ridden horse): boxes overlap by >= ATTACH_MIN of the object, or the gap
# is <= ATTACH_GAP (one DINOv2 patch); a crop that keeps less than ATTACH_IN of it (grown by
# ENCLOSE_PAD) adds `subject_may_be_cut`. Fitted on train (scripts/fit_crop_t31.py).
ATTACH_ON = True
ATTACH_MIN = 0.05
ATTACH_GAP = 0.0
ATTACH_IN = 0.90
ATTACH_LOW = 0.02
ATTACH_HELD = frozenset({
    "tennis_racket", "baseball_bat", "baseball_glove", "sports_ball", "frisbee", "skis",
    "snowboard", "skateboard", "surfboard", "kite", "umbrella", "bicycle", "motorcycle", "horse",
})  # fmt: skip
ATTACH_LABELS: frozenset[str] | None = ATTACH_HELD  # None = every COCO object
# T31 step 5 (warning only): attached part segments (a statue's plinth): the DINOv2 token
# segment map (`patch_features.segments`); a non-background segment that touches the selected
# object / point box (<= APS_GAP patches, >= APS_CONTACT patches) and is not mostly inside it
# (APS_OWN) or inside another unselected detection is part of the subject; a crop leaving
# >= max(APS_MIN_OUT, APS_MIN_FRAC of it) patches of it outside adds `subject_may_be_cut`.
APS_ON = True
APS_BG_AREA = 0.30  # a segment over this share of the frame is background
APS_BG_SIDES = 3  # ... or touching this many frame sides
APS_GAP = 1
APS_CONTACT = 2
APS_OWN = 0.5
APS_MIN_OUT = 8
APS_MIN_FRAC = 0.05
APS_PERSONS = True  # also for selected persons (statues are detected as persons), own thresholds:
APS_PERSON_GAP = 2  # T31 follow-up (cap 45 %, object_03 16:9): the segment starts <= 2 rows under
APS_PERSON_CONTACT = 2  # the person box, contact >= max(this, APS_BELOW of the box width),
APS_PERSON_BG_AREA = 0.10  # is small (a plinth, not ground or a wall),
APS_PERSON_MIN_OUT = 16  # and the crop leaves >= this many of its patches outside
APS_ANIMALS = False
APS_USE_EXT = False  # the grown extent instead of the detected box
APS_BELOW = 0.7  # contact along the BOTTOM of the box: >= this share of the box width (0 = any)
COMP_MODE = "iou"  # how the alternatives are chosen: iou | type | size | both
COMP_GAP = 0.15  # an alternative must score within this of the top-1
COMP_IOU = 0.90  # ... and may overlap the picks up to this much (type / size modes)
TIGHT_REL = 0.80  # "tighter" = width below this x the top-1 width
LOOSE_REL = 1.25


@dataclass
class Subject:
    sid: str
    kind: str  # face | person | animal | object | point
    box: tuple[float, float, float, float]
    score: float = 1.0
    source: str = ""
    label: str = ""
    # YuNet order: right eye, left eye, nose tip, right mouth corner, left mouth corner
    landmarks: tuple[tuple[float, float], ...] | None = None
    linked: str | None = None  # face -> person sid, person -> face sid
    select_mode: str | None = None  # "person" | "face" for a selected face/person
    ext: tuple[float, float, float, float] | None = None  # box grown over same-subject patches
    halo: tuple[int, int, str] | None = None  # packed patch mask a crop edge should not cross

    @property
    def w(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def h(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def area(self) -> float:
        return max(self.w, 0.0) * max(self.h, 0.0)


@dataclass
class Candidate:
    rect: Rect
    score: float
    terms: dict[str, float]
    warnings: list[str] = field(default_factory=list)
    rect_px: tuple[int, int, int, int] | None = None
    feat: list[float] | None = None  # base features of the crop (personal adapter, T30)


@dataclass
class SuggestResult:
    candidates: list[Candidate]
    infeasible: bool
    ratio_px: tuple[float, float] | None
    ratio: str = ""


# ---- safe boxes ------------------------------------------------------------------------------


def _clip(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (max(0.0, b[0]), max(0.0, b[1]), min(1.0, b[2]), min(1.0, b[3]))


def face_safe(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Face box + 25 % of w each side, 45 % of h on top (hair), 20 % below (chin)."""
    w, h = b[2] - b[0], b[3] - b[1]
    return _clip((b[0] - 0.25 * w, b[1] - 0.45 * h, b[2] + 0.25 * w, b[3] + 0.20 * h))


def grown(b: tuple[float, float, float, float], frac: float) -> tuple[float, float, float, float]:
    w, h = b[2] - b[0], b[3] - b[1]
    return _clip((b[0] - frac * w, b[1] - frac * h, b[2] + frac * w, b[3] + frac * h))


@dataclass
class Core:
    box: tuple[float, float, float, float]
    is_face: bool
    sid: str


def cores(selected: list[Subject], everything: list[Subject]) -> list[Core]:
    """Must-keep boxes of the selection: face -> face safe box; person (mode "person") -> person
    box + 2 % plus its linked face's safe box; "face" mode -> the face safe box only; animal /
    object / point -> box + 3 %."""
    by_sid = {s.sid: s for s in everything}
    out: list[Core] = []
    for s in selected:
        if s.kind == "face":
            out.append(Core(face_safe(s.box), True, s.sid))
        elif s.kind == "person":
            if s.select_mode == "face":
                f = by_sid.get(s.linked or "")
                if f is not None and f.kind == "face":
                    out.append(Core(face_safe(f.box), True, f.sid))
                continue
            out.append(Core(grown(s.box, 0.02), False, s.sid))
            f = by_sid.get(s.linked or "")
            if f is not None and f.kind == "face":
                out.append(Core(face_safe(f.box), True, f.sid))
        else:
            out.append(Core(grown(s.ext or s.box, 0.03 if s.ext is None else 0.01), False, s.sid))
    return out


# ---- anchors -----------------------------------------------------------------------------------


def anchor_of(s: Subject, everything: list[Subject]) -> tuple[float, float]:
    b = s.box
    if s.kind == "face":
        return _face_anchor(s)
    if s.kind == "person":
        f = next((x for x in everything if x.sid == s.linked and x.kind == "face"), None)
        if f is not None:
            return _face_anchor(f)
        return ((b[0] + b[2]) / 2, b[1] + 0.07 * (b[3] - b[1]))
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _face_anchor(f: Subject) -> tuple[float, float]:
    b = f.box
    if f.landmarks and len(f.landmarks) >= 2:
        (ax, ay), (bx, by) = f.landmarks[0], f.landmarks[1]
        return ((ax + bx) / 2, (ay + by) / 2)
    return ((b[0] + b[2]) / 2, b[1] + 0.38 * (b[3] - b[1]))


def _facing(f: Subject) -> int:
    """+1 looks to the right of the frame, -1 left, 0 frontal/unknown (nose vs eye midpoint)."""
    if not f.landmarks or len(f.landmarks) < 3:
        return 0
    ex = (f.landmarks[0][0] + f.landmarks[1][0]) / 2
    off = f.landmarks[2][0] - ex
    w = f.box[2] - f.box[0]
    if abs(off) <= 0.08 * w:
        return 0
    return 1 if off > 0 else -1


# ---- saliency integral image -----------------------------------------------------------------


class _Sat:
    def __init__(self, sal: np.ndarray) -> None:
        s = np.asarray(sal, dtype=np.float64)
        self.gh, self.gw = s.shape
        self.cum = np.zeros((self.gh + 1, self.gw + 1))
        self.cum[1:, 1:] = s.cumsum(0).cumsum(1)
        self.total = float(self.cum[-1, -1])

    def _at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gx = np.clip(x, 0.0, 1.0) * self.gw
        gy = np.clip(y, 0.0, 1.0) * self.gh
        x0 = np.minimum(np.floor(gx).astype(int), self.gw - 1)
        y0 = np.minimum(np.floor(gy).astype(int), self.gh - 1)
        fx, fy = gx - x0, gy - y0
        c = self.cum
        return (
            c[y0, x0] * (1 - fx) * (1 - fy) + c[y0, x0 + 1] * fx * (1 - fy)
            + c[y0 + 1, x0] * (1 - fx) * fy + c[y0 + 1, x0 + 1] * fx * fy
        )  # fmt: skip

    def mass(self, x0, y0, x1, y1) -> np.ndarray:
        return self._at(x1, y1) - self._at(x0, y1) - self._at(x1, y0) + self._at(x0, y0)


# ---- the scorer ------------------------------------------------------------------------------


@dataclass
class Scene:
    """Everything the scorer needs, precomputed once per (image, selection)."""

    selected: list[Subject]
    everything: list[Subject]
    fw: int
    fh: int
    saliency: np.ndarray | None = None
    horizon: tuple[float, float] | None = None  # (y normalised, tilt degrees)
    same_ref: tuple[float, float] | None = None  # burst: anchor offset (u, v) inside the crop of A
    peak: tuple[float, float, float, float] | None = None  # saliency peak region
    symmetry: tuple[float, float] | None = None  # (mirror similarity, axis x) of the tokens
    horizon_pref: float | None = None  # 1/3 or 2/3: where the horizon should sit (texture)
    ztokens: np.ndarray | None = None  # (gh, gw, 16) projected DINOv2 tokens (T30 re-ranker)
    adapter: object | None = None  # personal crop adapter (T30), see pipeline/crop_personal.py
    segments: np.ndarray | None = None  # (gh, gw) uint8 token segment map (T31)

    def __post_init__(self) -> None:
        self.cores = cores(self.selected, self.everything)
        face_cores = [c for c in self.cores if c.is_face]
        self.face_boxes = np.array([c.box for c in face_cores]).reshape(-1, 4)
        other = [c for c in self.cores if not c.is_face]
        self.other_boxes = np.array([c.box for c in other]).reshape(-1, 4)
        self.other_area = np.maximum(
            (self.other_boxes[:, 2] - self.other_boxes[:, 0])
            * (self.other_boxes[:, 3] - self.other_boxes[:, 1]), 1e-12)  # fmt: skip
        allb = np.array([c.box for c in self.cores]).reshape(-1, 4)
        if len(allb):
            self.R = (allb[:, 0].min(), allb[:, 1].min(), allb[:, 2].max(), allb[:, 3].max())
        else:
            self.R = None
        sel_sids = {s.sid for s in self.selected}
        for s in self.selected:
            if s.linked:
                sel_sids.add(s.linked)
        self.strangers = [
            s for s in self.everything
            if s.kind in ("face", "person") and s.sid not in sel_sids and s.area > 0
        ]  # fmt: skip
        self.crowd = len(self.strangers) >= CROWD_MIN
        # an unselected person / animal / object box that holds the centre of a (much smaller)
        # selected subject is most likely the real subject (a click picked a nested detection):
        # cutting it is a cut of the subject
        self.enclosing = []
        for st in self.everything:
            if st.kind not in ("person", "animal", "object") or st.sid in sel_sids:
                continue
            if st.area <= 0 or any(st.box == sel.box for sel in self.selected):
                continue
            for sel in self.selected:
                if sel.kind == "user":  # a user-drawn box is exact: the user set the extent
                    continue
                b, q = st.box, sel.box
                iw = min(b[2], q[2]) - max(b[0], q[0])
                ih = min(b[3], q[3]) - max(b[1], q[1])
                inside = max(iw, 0.0) * max(ih, 0.0) / max(sel.area, 1e-12)
                if inside >= ENCLOSE_INSIDE and st.area >= ENCLOSE_AREA * sel.area:
                    self.enclosing.append(st)
                    break
        self.attached = self._find_attached(sel_sids)
        self.aps = self._find_aps(sel_sids)
        self.peak_has_sel = False
        if self.peak is not None:
            for sel in self.selected:
                if sel.kind == "user":
                    continue
                cx, cy = (sel.box[0] + sel.box[2]) / 2, (sel.box[1] + sel.box[3]) / 2
                pk = self.peak
                self.peak_has_sel |= pk[0] <= cx <= pk[2] and pk[1] <= cy <= pk[3]
        self.sat = (
            _Sat(self.saliency) if self.saliency is not None and np.size(self.saliency) else None
        )
        if self.sat is not None and self.sat.total <= 0:
            self.sat = None
        # anchors, area weighted
        anc = [(anchor_of(s, self.everything), max(s.area, 1e-6), s) for s in self.selected]
        self.anchor = None
        self.anchor_person = False
        if anc:
            tw = sum(a[1] for a in anc)
            self.anchor = (
                sum(a[0][0] * a[1] for a in anc) / tw,
                sum(a[0][1] * a[1] for a in anc) / tw,
            )
            self.anchor_person = all(s.kind in ("face", "person") for _, _, s in anc)
        heads = [c for c in self.cores if c.is_face] + [
            c for c in self.cores
            if not c.is_face and any(s.sid == c.sid and s.kind == "person" for s in self.selected)
        ]  # fmt: skip
        self.head_top = min((c.box[1] for c in heads), default=None)
        self.persons = [
            s for s in self.selected
            if s.kind == "person" and s.select_mode != "face"
            and s.h * self.fh > 1.4 * s.w * self.fw
        ]  # fmt: skip
        self.halos: list[tuple[np.ndarray, int]] = []
        self._halo_sums: list[tuple[np.ndarray, np.ndarray]] = []
        self._halo_rule: list[tuple[bool, np.ndarray, bool]] = []  # (person, near, fallback)
        from shotsieve.models.patch_features import _patch_mask, unpack_mask

        for s in self.selected:
            if s.halo is not None and not (s.kind == "person" and s.select_mode == "face"):
                m = unpack_mask(s.halo)
                self.halos.append((m, int(m.sum())))
                self._halo_sums.append((_prefix(m), _prefix(_dilate(m))))
                near = _patch_mask(s.box, *m.shape)
                for _ in range(HALO_OTHER_NEAR):
                    near = _dilate(near)
                # T31: a fallback point box is no extent, so `near` is moot: dilated halo rule
                self._halo_rule.append((s.kind == "person", near, s.source == "fallback"))
        self.lead = None
        if len(self.selected) == 1 and self.selected[0].kind == "face":
            self.lead = self.selected[0]
        self.sym_on = bool(self.symmetry and self.symmetry[0] >= SYM_MIN)
        self.sal_x = self.sal_y = None
        if self.sat is not None:
            gh, gw = self.sat.gh, self.sat.gw
            sal = np.asarray(self.saliency, dtype=np.float64)
            xs = (np.arange(gw) + 0.5) / gw
            ys = (np.arange(gh) + 0.5) / gh
            self.sal_x = _Sat(sal * xs[None, :])
            self.sal_y = _Sat(sal * ys[:, None])
        # direction of an animal / action subject: which side of its box holds the saliency
        self.lead2 = None
        if len(self.selected) == 1 and self.selected[0].kind in ("animal", "person", "object"):
            sub = self.selected[0]
            if self.saliency is not None and np.size(self.saliency) and sub.select_mode != "face":
                sal = np.asarray(self.saliency, dtype=np.float64)
                gh, gw = sal.shape
                b = sub.box
                j0, j1 = int(b[0] * gw), max(int(math.ceil(b[2] * gw)), int(b[0] * gw) + 1)
                i0, i1 = int(b[1] * gh), max(int(math.ceil(b[3] * gh)), int(b[1] * gh) + 1)
                part = sal[i0:i1, j0:j1]
                if part.sum() > 0:
                    cols = ((np.arange(j0, j1) + 0.5) / gw)
                    com = float((part.sum(0) * cols).sum() / part.sum())
                    off = (com - (b[0] + b[2]) / 2) / max(b[2] - b[0], 1e-6)
                    if abs(off) > LEAD2_MIN_OFF:
                        self.lead2 = (1 if off > 0 else -1, (b[0] + b[2]) / 2)

    # -- hard constraints --
    def feasible_mask(self, x0, y0, x1, y1) -> np.ndarray:
        ok = np.ones(x0.shape, dtype=bool)
        e = 1e-9
        for b in self.face_boxes:
            ok &= (x0 <= b[0] + e) & (y0 <= b[1] + e) & (x1 >= b[2] - e) & (y1 >= b[3] - e)
        for b, a in zip(self.other_boxes, self.other_area, strict=True):
            iw = np.clip(np.minimum(x1, b[2]) - np.maximum(x0, b[0]), 0, None)
            ih = np.clip(np.minimum(y1, b[3]) - np.maximum(y0, b[1]), 0, None)
            ok &= iw * ih / a >= CONTAIN_NONFACE - 1e-9
        return ok

    def covered(self, x0, y0, x1, y1) -> np.ndarray:
        """Infeasible-case objective: covered safe area, faces first (lexicographic weights); each
        box counts by sqrt(its area), so a large subject outweighs a distant small one."""
        tot = np.zeros(x0.shape)
        for b in self.face_boxes:
            a = max((b[2] - b[0]) * (b[3] - b[1]), 1e-12)
            iw = np.clip(np.minimum(x1, b[2]) - np.maximum(x0, b[0]), 0, None)
            ih = np.clip(np.minimum(y1, b[3]) - np.maximum(y0, b[1]), 0, None)
            tot += 1000.0 * math.sqrt(a) * iw * ih / a
        for b, a in zip(self.other_boxes, self.other_area, strict=True):
            iw = np.clip(np.minimum(x1, b[2]) - np.maximum(x0, b[0]), 0, None)
            ih = np.clip(np.minimum(y1, b[3]) - np.maximum(y0, b[1]), 0, None)
            tot += math.sqrt(a) * iw * ih / a
        return tot

    def _find_attached(self, sel_sids: set[str]) -> list[Subject]:
        parents = [s for s in self.selected if s.kind in ("person", "animal")]
        out: list[Subject] = []
        if not ATTACH_ON or not parents:
            return out
        for st in self.everything:
            if st.kind not in ("object", "animal") or st.sid in sel_sids or st.area <= 0:
                continue
            if ATTACH_LABELS is not None and st.label not in ATTACH_LABELS:
                continue
            if any(st.box == sel.box for sel in self.selected):
                continue
            b, area = st.box, st.area

            def inter(q, b=b, area=area) -> float:
                iw = min(b[2], q[2]) - max(b[0], q[0])
                ih = min(b[3], q[3]) - max(b[1], q[1])
                return max(iw, 0.0) * max(ih, 0.0) / max(area, 1e-12)

            if any(inter(sel.box) >= ENCLOSE_INSIDE for sel in self.selected):
                continue  # mostly inside a selected box: the selection already holds it
            for par in parents:
                q = par.box
                gap = max(b[0] - q[2], q[0] - b[2], b[1] - q[3], q[1] - b[3], 0.0)
                if inter(q) >= ATTACH_MIN or gap <= ATTACH_GAP:
                    out.append(st)
                    break
        return out

    def _find_aps(self, sel_sids: set[str]) -> list[np.ndarray]:
        """Boolean patch masks of the segments attached to a selected object / point subject."""
        seg = self.segments
        out: list[np.ndarray] = []
        self.aps_min_out: list[int] = []
        if not APS_ON or seg is None or not np.size(seg):
            return out
        kinds = {"object", "point"}
        if APS_ANIMALS:
            kinds.add("animal")
        if APS_PERSONS:
            kinds.add("person")
        subs = [
            s for s in self.selected
            if s.kind in kinds and not (s.kind == "person" and s.select_mode == "face")
        ]  # fmt: skip
        if not subs:
            return out
        from shotsieve.models.patch_features import _patch_mask

        gh, gw = seg.shape
        others = [
            _patch_mask(o.box, gh, gw)
            for o in self.everything
            if o.kind in ("person", "animal", "object") and o.sid not in sel_sids
        ]
        ids = [i for i in np.unique(seg) if i]
        info = {}
        for i in ids:
            m = seg == i
            sides = int(m[0].any()) + int(m[-1].any()) + int(m[:, 0].any()) + int(m[:, -1].any())
            if sides >= APS_BG_SIDES or m.mean() > APS_BG_AREA:
                continue  # sky, water, ground
            if any((m & o).sum() >= 0.8 * m.sum() for o in others):
                continue  # belongs to another detection
            info[i] = m
        for s in subs:
            region = _patch_mask(s.box, gh, gw)
            if APS_USE_EXT and s.ext:
                region = region | _patch_mask(s.ext, gh, gw)
            near = region
            for _ in range(APS_GAP):
                near = _dilate(near)
            box_m = _patch_mask(s.box, gh, gw)
            cols = np.nonzero(box_m.any(0))[0]
            rows_ = np.nonzero(box_m.any(1))[0]
            lo = int(rows_.max()) + 1
            hi = min(gh, lo + APS_GAP)
            person = s.kind == "person"
            if person:
                hi = min(gh, lo + APS_PERSON_GAP)
            contact = APS_PERSON_CONTACT if person else APS_CONTACT
            for m in info.values():
                if person and m.mean() > APS_PERSON_BG_AREA:
                    continue
                if (m & region).sum() >= APS_OWN * m.sum():
                    continue  # the subject's own segment
                if APS_BELOW > 0:  # the segment lies under the box (a plinth)
                    below = int(m[lo:hi, cols.min() : cols.max() + 1].sum()) if lo < gh else 0
                    touch = below >= max(contact, APS_BELOW * len(cols))
                else:
                    touch = int((m & near).sum()) >= contact
                if not touch:
                    continue
                min_out = APS_PERSON_MIN_OUT if person else APS_MIN_OUT
                for k, a in enumerate(out):
                    if (m == a).all():
                        self.aps_min_out[k] = min(self.aps_min_out[k], min_out)
                        break
                else:
                    out.append(m)
                    self.aps_min_out.append(min_out)
        return out

    def aps_cut(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """A crop leaves a real run of an attached part segment outside (T31 step 5)."""
        for m, min_out in zip(self.aps, self.aps_min_out, strict=True):
            gh, gw = m.shape
            ys = (np.arange(gh) + 0.5) / gh
            xs = (np.arange(gw) + 0.5) / gw
            inside = ((ys >= y0) & (ys <= y1))[:, None] & ((xs >= x0) & (xs <= x1))[None, :]
            n = int(m.sum())
            out = int((m & ~inside).sum())
            if out >= max(min_out, APS_MIN_FRAC * n) and (m & inside).any():
                return True
        return False

    def attached_cut(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """A crop keeps less than `ATTACH_IN` of an attached object (T31 step 4)."""
        for st in self.attached:
            b = grown(st.box, ENCLOSE_PAD)
            iw = min(x1, b[2]) - max(x0, b[0])
            ih = min(y1, b[3]) - max(y0, b[1])
            f = max(iw, 0.0) * max(ih, 0.0) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-12)
            if ATTACH_LOW < f < ATTACH_IN:
                return True
        return False

    def halo_cut(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """A crop edge cuts a real run of a selected subject's halo (the patches that look like
        the subject), T30: it must INTERSECT the halo, not just come near it. The halo is known to
        +-1/2 patch, so persons count the patches of the halo grown by one patch that lie outside
        the crop (>= `HALO_PERSON_MIN_OUT`); animals, objects, points and user boxes count the halo
        patches outside the crop within `HALO_OTHER_NEAR` patches of the detected box
        (>= `HALO_OTHER_MIN_OUT`), both also >= 3 % of the halo. A crowd keeps the T29 rule (one
        patch, 20 %). The frame edge is never a cut (the dilation is clipped to the frame)."""
        for (m, n), (person, near, fallback) in zip(self.halos, self._halo_rule, strict=True):
            gh, gw = m.shape
            ys = (np.arange(gh) + 0.5) / gh
            xs = (np.arange(gw) + 0.5) / gw
            inside = ((ys >= y0) & (ys <= y1))[:, None] & ((xs >= x0) & (xs <= x1))[None, :]
            if not (m & inside).any():
                continue
            if self.crowd:
                out = int((_dilate(m) & ~inside).sum())
                need = max(CROWD_HALO_MIN_OUT, CROWD_HALO_MIN_FRAC * n)
            elif person:
                out = int((_dilate(m) & ~inside).sum())
                need = max(HALO_PERSON_MIN_OUT, HALO_MIN_FRAC * n)
            elif fallback:
                out = int((_dilate(m) & ~inside).sum())
                need = max(HALO_OTHER_MIN_OUT, HALO_MIN_FRAC * n)
            else:
                out = int((m & near & ~inside).sum())
                need = max(HALO_OTHER_MIN_OUT, HALO_MIN_FRAC * n)
            if out >= need:
                return True
        return False

    def peak_cut(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """The saliency peak region holds a selected subject and the crop cuts more of it than
        `PEAK_CUT_MIN` (a subject larger than its detection, e.g. a face on a bigger object)."""
        if self.peak is None or not self.peak_has_sel:
            return False
        only_persons = all(s.kind == "person" for s in self.selected)
        pk = self.peak
        iw = min(x1, pk[2]) - max(x0, pk[0])
        ih = min(y1, pk[3]) - max(y0, pk[1])
        inside = max(iw, 0.0) * max(ih, 0.0)
        area = max((pk[2] - pk[0]) * (pk[3] - pk[1]), 1e-12)
        return 1.0 - inside / area > (PEAK_CUT_MIN_PERSON if only_persons else PEAK_CUT_MIN)

    # -- soft terms --
    def terms(self, x0, y0, x1, y1) -> dict[str, np.ndarray]:
        w, h = x1 - x0, y1 - y0
        n = x0.shape
        one = np.ones(n)
        t: dict[str, np.ndarray] = {}
        # thirds
        if self.anchor is None:
            t["thirds"] = one.copy()
        else:
            u = (self.anchor[0] - x0) / w
            v = (self.anchor[1] - y0) / h
            xl = _lines(_X_BASE, SYM_CENTRE_W, SYM_THIRD_W) if self.sym_on else _lines(_X_BASE)
            ex = _line_score(u, xl)
            ey = _line_score(v, _lines(_Y_P_BASE if self.anchor_person else _Y_O_BASE))
            t["thirds"] = (ex + ey) / 2
        # headroom
        if self.head_top is None:
            t["head"] = one.copy()
        else:
            hr = (self.head_top - y0) / h
            t["head"] = np.where(
                hr < 0.04, np.clip(hr / 0.04, 0, 1),
                np.where(hr <= 0.18, 1.0, np.clip((0.40 - hr) / (0.40 - 0.18), 0, 1)),
            )  # fmt: skip
        # lead room
        t["lead"] = one.copy()
        if self.lead is not None:
            d = _facing(self.lead)
            if d != 0:
                fcx = (self.lead.box[0] + self.lead.box[2]) / 2
                ahead = (x1 - fcx) if d > 0 else (fcx - x0)
                behind = (fcx - x0) if d > 0 else (x1 - fcx)
                t["lead"] = np.where(ahead >= behind, 1.0, 0.5)
        # cut limbs / sides through selected persons
        cut = one.copy()
        for p in self.persons:
            ph = p.h
            for edge in (y0, y1):
                crossing = (edge > p.box[1] + 1e-9) & (edge < p.box[3] - 1e-9) & (ph / h >= 0.4)
                rel = (edge - p.box[1]) / ph
                bad = (
                    ((rel >= 0.12) & (rel <= 0.20))
                    | ((rel >= 0.70) & (rel <= 0.80))
                    | (rel >= 0.92)
                )
                cut = np.where(crossing & bad, 0.0, cut)
            for e_ in (x0, x1):
                crossing = (e_ > p.box[0] + 1e-9) & (e_ < p.box[2] - 1e-9)
                cut = np.where(crossing, np.minimum(cut, 0.3), cut)
        t["cut"] = cut
        # strangers
        ncut = np.zeros(n)
        for s in self.strangers:
            b = s.box
            iw = np.clip(np.minimum(x1, b[2]) - np.maximum(x0, b[0]), 0, None)
            ih = np.clip(np.minimum(y1, b[3]) - np.maximum(y0, b[1]), 0, None)
            f = iw * ih / s.area
            ncut += ((f > 0.05) & (f < 0.95)).astype(float)
        ecut = np.zeros(n)
        ecut_flag = np.zeros(n)
        epers = np.zeros(n)
        for st in self.enclosing:
            b = grown(st.box, ENCLOSE_PAD)  # detection boxes are +-2 % of the real extent
            iw = np.clip(np.minimum(x1, b[2]) - np.maximum(x0, b[0]), 0, None)
            ih = np.clip(np.minimum(y1, b[3]) - np.maximum(y0, b[1]), 0, None)
            f = iw * ih / max((b[2] - b[0]) * (b[3] - b[1]), 1e-12)
            hit = ((f > 0.02) & (f < 0.98)).astype(float)
            ecut += hit
            ecut_flag += ((f > 0.02) & (f < ENC_FLAG_HI)).astype(float)
            if st.kind == "person":
                epers += hit  # people are already counted once as strangers above
        t["ecut"] = ecut
        t["ecut_flag"] = ecut_flag
        ncut = ncut + ENCLOSE_COUNT * ecut - epers
        t["ncut"] = ncut
        t["strangers"] = np.clip(1.0 - STRANGER_STEP * ncut, 0.0, 1.0)
        # clearance
        if self.R is None:
            t["clear"] = one.copy()
        else:
            r = self.R
            eps = 1e-6
            gaps = [
                np.where(r[0] <= eps, 1.0, (r[0] - x0) / w),
                np.where(r[2] >= 1 - eps, 1.0, (x1 - r[2]) / w),
                np.where(r[1] <= eps, 1.0, (r[1] - y0) / h),
                np.where(r[3] >= 1 - eps, 1.0, (y1 - r[3]) / h),
            ]
            t["clear"] = np.clip(np.minimum.reduce(gaps) / 0.04, 0.0, 1.0)
        # saliency
        if self.sat is None:
            t["sal"] = one.copy()
        else:
            inside = self.sat.mass(x0, y0, x1, y1)
            frac = inside / self.sat.total
            sx, sy = 0.02 * w, 0.02 * h
            strip = np.zeros(n)
            eps = 1e-6
            strip += np.where(x0 > eps, self.sat.mass(x0, y0, x0 + sx, y1), 0.0)
            strip += np.where(x1 < 1 - eps, self.sat.mass(x1 - sx, y0, x1, y1), 0.0)
            strip += np.where(y0 > eps, self.sat.mass(x0, y0, x1, y0 + sy), 0.0)
            strip += np.where(y1 < 1 - eps, self.sat.mass(x0, y1 - sy, x1, y1), 0.0)
            ratio = np.clip(strip / np.maximum(inside, 1e-12), 0.0, 1.0)
            t["sal"] = np.clip(frac * (1.0 - ratio), 0.0, 1.0)
        # halo clearance (soft twin of `subject_may_be_cut`): 1 when no crop edge is within one
        # patch of a selected subject's halo (or the crop holds none of it)
        hc = one.copy()
        for (m, _n), (pm, pe) in zip(self.halos, self._halo_sums, strict=True):
            gh, gw = m.shape
            j0 = np.clip(np.ceil(x0 * gw - 0.5 - 1e-9), 0, gw).astype(int)
            j1 = np.clip(np.floor(x1 * gw - 0.5 + 1e-9) + 1, 0, gw).astype(int)
            i0 = np.clip(np.ceil(y0 * gh - 0.5 - 1e-9), 0, gh).astype(int)
            i1 = np.clip(np.floor(y1 * gh - 0.5 + 1e-9) + 1, 0, gh).astype(int)
            j1, i1 = np.maximum(j1, j0), np.maximum(i1, i0)
            n_in = _box_sum(pm, i0, i1, j0, j1)
            e_in = _box_sum(pe, i0, i1, j0, j1)
            clean = (n_in == 0) | (e_in == pe[-1, -1])
            hc = np.minimum(hc, np.where(clean, 1.0, 0.0))
        t["halo"] = hc
        # --- T29 terms (weight 0 unless fitted on) ---
        if self.R is not None:
            ar = max((self.R[2] - self.R[0]) * (self.R[3] - self.R[1]), 1e-9)
            lf = np.log(np.maximum(ar / (w * h), 1e-9) / FILL_F0)
            t["fill"] = np.exp(-(lf**2) / (2 * FILL_SIGMA**2))
        else:
            t["fill"] = one.copy()
        if self.horizon is not None:
            yh = (self.horizon[0] - y0) / h
            pref = self.horizon_pref
            lines = (
                ((1 / 3, 1.0), (2 / 3, 1.0)) if pref is None
                else ((pref, 1.0), (1 - pref, HORIZON_OTHER_W))
            )  # fmt: skip
            hv = _line_score(yh, lines, HORIZON_SIGMA)
            t["hthirds"] = np.where((yh > 0.05) & (yh < 0.95), hv, 1.0)
        else:
            t["hthirds"] = one.copy()
        if self.sym_on:
            cx = (x0 + x1) / 2
            t["sym"] = np.exp(-(((cx - self.symmetry[1]) / w) ** 2) / (2 * SYM_SIGMA**2))
        else:
            t["sym"] = one.copy()
        if self.sal_x is not None:
            m = self.sat.mass(x0, y0, x1, y1)
            ok = m > 1e-9
            mx = self.sal_x.mass(x0, y0, x1, y1)
            my = self.sal_y.mass(x0, y0, x1, y1)
            dx = np.where(ok, mx / np.maximum(m, 1e-12) - (x0 + x1) / 2, 0.0) / w
            dy = np.where(ok, my / np.maximum(m, 1e-12) - (y0 + y1) / 2, 0.0) / h
            t["balance"] = np.clip(1.0 - np.hypot(dx, dy) / BAL_SCALE, 0.0, 1.0)
        else:
            t["balance"] = one.copy()
        t["lead2"] = one.copy()
        if self.lead2 is not None:
            d, cx0 = self.lead2
            ahead = (x1 - cx0) if d > 0 else (cx0 - x0)
            behind = (cx0 - x0) if d > 0 else (x1 - cx0)
            t["lead2"] = np.where(ahead >= behind, 1.0, 0.5)
        t["size"] = np.sqrt(w * h)
        # horizon
        if self.horizon is None:
            t["horizon"] = one.copy()
        else:
            yh = (self.horizon[0] - y0) / h
            t["horizon"] = np.where(np.abs(yh - 0.5) <= 0.04, 0.3, 1.0)
        if self.same_ref is not None and self.anchor is not None:
            u = (self.anchor[0] - x0) / w
            v = (self.anchor[1] - y0) / h
            d2 = (u - self.same_ref[0]) ** 2 + (v - self.same_ref[1]) ** 2
            t["same"] = np.exp(-d2 / (2 * 0.05**2))
        return t

    def total(self, t: dict[str, np.ndarray]) -> np.ndarray:
        wts = current_weights()
        if self.crowd and CROWD_STRANGER_W != 1.0:
            wts["strangers"] *= CROWD_STRANGER_W
            tot = sum(wts.values())
            wts = {k: v / tot for k, v in wts.items()}
        if "same" in t:
            wts = {k: v * (1 - SAME_WEIGHT) for k, v in wts.items()}
            wts["same"] = SAME_WEIGHT
        out = np.zeros(t["thirds"].shape)
        for k, v in wts.items():
            out += v * t[k]
        return out


def _dilate(m: np.ndarray) -> np.ndarray:
    """The mask grown by one patch (8-neighbourhood), clipped to the frame."""
    d = m.copy()
    d[1:] |= m[:-1]
    d[:-1] |= m[1:]
    e = d.copy()
    e[:, 1:] |= d[:, :-1]
    e[:, :-1] |= d[:, 1:]
    return e


def _prefix(m: np.ndarray) -> np.ndarray:
    p = np.zeros((m.shape[0] + 1, m.shape[1] + 1), dtype=np.int64)
    p[1:, 1:] = m.astype(np.int64).cumsum(0).cumsum(1)
    return p


def _box_sum(p: np.ndarray, i0, i1, j0, j1) -> np.ndarray:
    return p[i1, j1] - p[i0, j1] - p[i1, j0] + p[i0, j0]


def _line_score(u: np.ndarray, lines, sigma: float = THIRDS_SIGMA) -> np.ndarray:
    best = np.zeros(u.shape)
    for pos, wt in lines:
        best = np.maximum(best, wt * np.exp(-((u - pos) ** 2) / (2 * sigma**2)))
    return best


# ---- search ----------------------------------------------------------------------------------


def _grid(lo: np.ndarray, hi: np.ndarray, n: int) -> np.ndarray:
    """(len(lo), n) positions between lo and hi (a degenerate interval gives one repeated value)."""
    t = np.linspace(0.0, 1.0, n)
    return lo[:, None] + (hi - lo)[:, None] * t[None, :]


def _candidates(
    scene: Scene, a: float, b: float, min_long_px: int, free: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, float]:
    """Candidate (x0, y0, w) arrays for one ratio. Returns also `infeasible` and the width step."""
    fw, fh = scene.fw, scene.fh
    k = fw * b / (fh * a)  # h_n = w_n * k
    wmax = min(1.0, 1.0 / k)
    # padded R (so the integer snap cannot cut a safe box)
    R = scene.R
    if R is not None:
        px, py = PAD_PX / fw, PAD_PX / fh
        Rp = (max(0.0, R[0] - px), max(0.0, R[1] - py), min(1.0, R[2] + px), min(1.0, R[3] + py))
        w_need = max(Rp[2] - Rp[0], (Rp[3] - Rp[1]) / k)
    else:
        Rp, w_need = None, 0.0
    # minimum size (area >= 15 % and long edge >= min_long_px, relaxed on small images)
    w_area = math.sqrt(MIN_AREA / k)
    long_frame = max(fw, fh)
    need_px = min(min_long_px, 0.4 * long_frame)
    # crop pixel dims: W = w_n * fw, H = w_n * k * fh; long edge = w_n * max(fw, k*fh)
    w_long = need_px / max(fw, k * fh)
    w_min = min(max(w_area, w_long), wmax)
    infeasible = bool(Rp is not None and w_need > wmax + 1e-9)
    if infeasible:
        ws = np.array([wmax])
    else:
        lo = min(max(w_min, w_need), wmax)
        ws = np.geomspace(wmax, lo, N_WIDTHS) if lo < wmax - 1e-9 else np.array([wmax])
    hs = ws * k
    if Rp is None or infeasible:
        xlo = np.zeros_like(ws)
        xhi = 1.0 - ws
        ylo = np.zeros_like(ws)
        yhi = 1.0 - hs
    else:
        xlo = np.maximum(0.0, Rp[2] - ws)
        xhi = np.minimum(Rp[0], 1.0 - ws)
        ylo = np.maximum(0.0, Rp[3] - hs)
        yhi = np.minimum(Rp[1], 1.0 - hs)
        xlo, xhi = np.minimum(xlo, xhi), np.maximum(xlo, xhi)
        ylo, yhi = np.minimum(ylo, yhi), np.maximum(ylo, yhi)
    gx = _grid(xlo, xhi, N_POS)
    gy = _grid(ylo, yhi, N_POS)
    nw = len(ws)
    X0 = np.broadcast_to(gx[:, :, None], (nw, N_POS, N_POS)).ravel()
    Y0 = np.broadcast_to(gy[:, None, :], (nw, N_POS, N_POS)).ravel()
    W = np.broadcast_to(ws[:, None, None], (nw, N_POS, N_POS)).ravel()
    step = float(ws[0] - ws[1]) if nw > 1 else 0.0
    return X0, Y0, W, infeasible, k, step


def _diverse(order: np.ndarray, x0, y0, x1, y1, n: int, thr: float = DIVERSITY_IOU) -> list[int]:
    picks: list[int] = []
    for i in order:
        ok = True
        for j in picks:
            iw = min(x1[i], x1[j]) - max(x0[i], x0[j])
            ih = min(y1[i], y1[j]) - max(y0[i], y0[j])
            inter = max(iw, 0.0) * max(ih, 0.0)
            union = (x1[i] - x0[i]) * (y1[i] - y0[i]) + (x1[j] - x0[j]) * (y1[j] - y0[j]) - inter
            if union > 0 and inter / union >= thr:
                ok = False
                break
        if ok:
            picks.append(int(i))
            if len(picks) >= n:
                break
    return picks


def _refine(
    scene: Scene, k: float, x0: float, y0: float, w: float, wstep: float, infeasible: bool,
    blend=None,
):
    """Local search around one candidate: +-1/2 width step and +-1/2 position step (3x3x3)."""
    dw = np.array([-0.5, 0.0, 0.5]) * wstep
    dp = np.array([-0.5, 0.0, 0.5]) * max(wstep, 0.01)
    W = np.clip(w + dw, 1e-3, None)
    X = x0 + dp
    Y = y0 + dp
    WW, XX, YY = np.meshgrid(W, X, Y, indexing="ij")
    WW, XX, YY = WW.ravel(), XX.ravel(), YY.ravel()
    HH = WW * k
    inside = (XX >= 0) & (YY >= 0) & (XX + WW <= 1 + 1e-12) & (YY + HH <= 1 + 1e-12)
    XX, YY, WW, HH = XX[inside], YY[inside], WW[inside], HH[inside]
    x1, y1 = XX + WW, YY + HH
    t = scene.terms(XX, YY, x1, y1)
    sc = scene.total(t)
    if blend is not None and not infeasible:
        sc = blend(XX, YY, x1, y1, t, sc)  # T30: the same blend as the pool
    if infeasible:
        sc = scene.covered(XX, YY, x1, y1) * 1000.0 + sc
    else:
        sc = np.where(scene.feasible_mask(XX, YY, x1, y1), sc, -np.inf)
    i = int(np.argmax(sc))
    return float(XX[i]), float(YY[i]), float(WW[i]), float(sc[i])


def suggest_ratio(
    scene: Scene, ratio: Ratio, n: int = 3, min_long_px: int = MIN_LONG_EDGE_PX
) -> SuggestResult:
    """Top `n` diverse crops at one fixed or `original` ratio (never `free`: see `suggest`)."""
    fw, fh = scene.fw, scene.fh
    ab = ratio.resolve(fw, fh)
    assert ab is not None
    a, b = ab
    X0, Y0, W, infeasible, k, step = _candidates(scene, a, b, min_long_px)
    H = W * k
    X1, Y1 = X0 + W, Y0 + H
    t = scene.terms(X0, Y0, X1, Y1)
    sc = scene.total(t)
    if infeasible:
        obj = scene.covered(X0, Y0, X1, Y1) * 1000.0 + sc
    else:
        obj = np.where(scene.feasible_mask(X0, Y0, X1, Y1), sc, -np.inf)
    from shotsieve.pipeline import crop_rerank

    model = None if infeasible or not scene.selected else crop_rerank.active()
    if model is not None and scene.crowd and crop_rerank.SKIP_CROWD:
        model = None
    keep = min(len(obj), crop_rerank.POOL if model else 600)
    top = np.argpartition(-obj, keep - 1)[:keep] if keep < len(obj) else np.arange(len(obj))
    order = top[np.argsort(-obj[top], kind="stable")]
    order = order[np.isfinite(obj[order])]
    blend = None
    if model is not None and len(order) > 2:
        ctx = crop_rerank.TokenCtx(scene.ztokens, scene)
        order, final, blend = crop_rerank.rescore(
            scene, ctx, X0, Y0, X1, Y1, t, sc, order, scene.adapter
        )
        obj = np.full(obj.shape, -np.inf)  # pool scores back in hand units (COMP_GAP, flags)
        obj[order] = np.sort(final)[::-1] * blend.sh + blend.mh
    picks = _alternatives(scene, order, obj, X0, Y0, X1, Y1, W, t, n, infeasible)
    free_alt = bool(
        not infeasible and np.any(np.isfinite(obj) & (t["ncut"] == 0)) and bool(scene.strangers)
    )
    ranked: list[tuple[float, Candidate]] = []
    for i in picks:
        x0, y0, w = float(X0[i]), float(Y0[i]), float(W[i])
        x0, y0, w, o = _refine(scene, k, x0, y0, w, step, infeasible, blend)
        ranked.append((o, _finish(scene, ratio, x0, y0, w, k, infeasible, free_alt)))
    # refinement can only improve the objective; order by it (covered area first when infeasible)
    ranked.sort(key=lambda t: -t[0])
    out = [c for _, c in ranked]
    return SuggestResult(out, infeasible, (a, b), ratio.text())


def _overlap_iou(x0, y0, x1, y1, i: int, j: int) -> float:
    iw = min(x1[i], x1[j]) - max(x0[i], x0[j])
    ih = min(y1[i], y1[j]) - max(y0[i], y0[j])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (x1[i] - x0[i]) * (y1[i] - y0[i]) + (x1[j] - x0[j]) * (y1[j] - y0[j]) - inter
    return inter / union if union > 0 else 0.0


def _comp_type(scene: Scene, x0, y0, x1, y1) -> np.ndarray:
    """Composition type of every candidate: 0 thirds, 1 centred, 2 other (where the subject
    anchor, else the middle of the saliency peak, sits inside the crop)."""
    if scene.anchor is not None:
        ax, ay = scene.anchor
    elif scene.peak is not None:
        ax, ay = (scene.peak[0] + scene.peak[2]) / 2, (scene.peak[1] + scene.peak[3]) / 2
    else:
        return np.full(x0.shape, 2)
    u = (ax - x0) / (x1 - x0)
    v = (ay - y0) / (y1 - y0)
    third = (np.minimum(np.abs(u - 1 / 3), np.abs(u - 2 / 3)) <= 0.06) | (
        np.minimum(np.abs(v - 1 / 3), np.abs(v - 2 / 3)) <= 0.06
    )
    centred = (np.abs(u - 0.5) <= 0.08) & (np.abs(v - 0.5) <= 0.15)
    return np.where(centred, 1, np.where(third, 0, 2))


def _alternatives(
    scene: Scene, order, obj, X0, Y0, X1, Y1, W, t, n: int, infeasible: bool
) -> list[int]:
    """The candidates to show: the best one, then (COMP_MODE) alternatives of another composition
    type (thirds / centred) and size (tighter / looser), then the old IoU-diverse fill. A
    stranger-free alternative is always among them when one exists."""
    picks = _diverse(order, X0, Y0, X1, Y1, n)
    if COMP_MODE == "iou" and not (scene.strangers and not infeasible) or not len(order):
        return picks
    top = int(order[0])
    chosen = [top]
    ok = order[np.isfinite(obj[order])]
    floor = obj[top] - COMP_GAP
    pool = [int(i) for i in ok if obj[i] >= floor] if not infeasible else []

    def take(cond) -> None:
        if len(chosen) >= n:
            return
        for i in pool:
            if i in chosen or not cond(i):
                continue
            if all(_overlap_iou(X0, Y0, X1, Y1, i, j) < COMP_IOU for j in chosen):
                chosen.append(i)
                return

    if scene.strangers and not infeasible and t["ncut"][top] > 0:
        pool_all = [int(i) for i in ok if t["ncut"][i] == 0]
        for i in pool_all:
            if all(_overlap_iou(X0, Y0, X1, Y1, i, j) < COMP_IOU for j in chosen):
                chosen.append(i)
                break
    if COMP_MODE in ("type", "both"):
        ty = _comp_type(scene, X0, Y0, X1, Y1)
        take(lambda i: ty[i] != ty[top])
    if COMP_MODE in ("size", "both"):
        take(lambda i: W[i] < TIGHT_REL * W[top])
        take(lambda i: W[i] > LOOSE_REL * W[top])
    for i in picks:  # fill with the IoU-diverse ones
        if len(chosen) >= n:
            break
        if i not in chosen and all(
            _overlap_iou(X0, Y0, X1, Y1, i, j) < DIVERSITY_IOU for j in chosen
        ):
            chosen.append(i)
    return chosen


def _finish(
    scene: Scene,
    ratio: Ratio,
    x0: float,
    y0: float,
    w: float,
    k: float,
    infeasible: bool,
    free_alt: bool = False,
) -> Candidate:
    fw, fh = scene.fw, scene.fh
    rect = Rect(x0, y0, min(1.0, x0 + w), min(1.0, y0 + w * k))
    snapped, px = snap_rect(rect, ratio, fw, fh)
    t = scene.terms(
        np.array([snapped.x0]),
        np.array([snapped.y0]),
        np.array([snapped.x1]),
        np.array([snapped.y1]),
    )
    sc = float(scene.total(t)[0])
    terms = {name: float(v[0]) for name, v in t.items()}
    warns: list[str] = []
    if infeasible:
        warns.append("subjects_do_not_fit")
    cut = scene.halo_cut(snapped.x0, snapped.y0, snapped.x1, snapped.y1)
    cut = cut or scene.peak_cut(snapped.x0, snapped.y0, snapped.x1, snapped.y1)
    cut = cut or terms.get("ecut_flag", 0.0) > 0  # a detection enclosing the selection is cut
    cut = cut or scene.attached_cut(snapped.x0, snapped.y0, snapped.x1, snapped.y1)
    cut = cut or scene.aps_cut(snapped.x0, snapped.y0, snapped.x1, snapped.y1)
    if cut and "subject_may_be_cut" not in warns:
        warns.append("subject_may_be_cut")
    if scene.strangers and terms["strangers"] < 1.0:
        warns.append("unselected_person_cut")
        if free_alt:
            warns.append("stranger_free_alternative")
    if scene.persons and terms["cut"] < 1.0:
        warns.append("limb_cut")
    if scene.horizon is not None and abs(scene.horizon[1]) >= 1.0:
        warns.append(f"horizon_tilted_{abs(scene.horizon[1]):.1f}deg")
    cand = Candidate(snapped, sc, terms, warns, px)
    from shotsieve.pipeline import crop_rerank

    if crop_rerank.active() is not None and scene.selected:
        cand.feat = [
            round(float(v), 5)
            for v in crop_rerank.base_features(
                scene, *(np.array([v]) for v in (snapped.x0, snapped.y0, snapped.x1, snapped.y1)), t
            )[0]
        ]
    return cand


def suggest(
    scene: Scene, ratio: Ratio, n: int = 3, min_long_px: int = MIN_LONG_EDGE_PX
) -> SuggestResult:
    """Crop suggestions for any ratio; `free` merges the best crops of the preset ratios."""
    if ratio.kind != "free":
        return suggest_ratio(scene, ratio, n, min_long_px)
    from shotsieve.pipeline.crop_geom import parse_ratio

    pool: list[Candidate] = []
    for p in FREE_PRESETS:
        pool += suggest_ratio(scene, parse_ratio(p), 1, min_long_px).candidates
    feas = [c for c in pool if "subjects_do_not_fit" not in c.warnings]
    use = feas or pool
    use.sort(key=lambda c: -c.score)
    out: list[Candidate] = []
    for c in use:
        if all(c.rect.iou(o.rect) < DIVERSITY_IOU for o in out):
            out.append(c)
        if len(out) >= n:
            break
    return SuggestResult(out, not feas, None, "free")
