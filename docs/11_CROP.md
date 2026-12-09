# T22 spec: subject-aware crop suggestions (architect, 2026-11-08)

User request: "select one or more subjects by pointing, have AI recommend a crop; the user accepts or rejects it; preset and
custom ratios; after a crop the whole image stays available for re-cropping."

Rules from 01/03/07/08/10 still hold: decode once, lazy model singletons, unit tests per module, ruff-clean, network-free tests
except `@pytest.mark.models` / `network`, no new top-level dirs, **originals never modified**, sidecar writes keep the r3 backup
rule and the per-sidecar lock, no GET writes, local Origin only (M5). Crop never runs inside `cull` (cull throughput unchanged).
**One new model (YOLOX-s, Apache-2.0, 35.9 MB, optional group `crop`). No new pip dependencies** (onnxruntime, OpenCV, numpy
are already in use).

| # | Item | Decision | Reason |
|---|---|---|---|
| T22 | Subject picking + AI crop suggestion + accept/reject + versions + `crs:Crop*` write | **build** | high user value; every input except an object detector is already in the repo |
| — | Rotation / straighten (`CropAngle ≠ 0`) | **out of scope** | needs rotated-rect geometry and LR's angle convention; a tilted horizon is only *reported* ("horizon tilted 2.1°") |
| — | SAM-family point segmentation (MobileSAM / EfficientSAM, Apache-2.0) | **defer** | +45–60 MB weights and two sessions; crops need boxes, not masks. The point-prompt interface below is model-agnostic so a SAM backend can drop in later |
| — | Learning the user's crop taste | **defer** | accept/reject/adjust events are logged (`crop_events`) so a later task can train on them |
| — | Rendered cropped full-res exports (RAW) | **defer** | needs a RAW render that matches LR (cut in 08); JPEG cropped export is a stretch item (§Stretch) |

## 1. What already exists (grounding)
- **Faces**: YuNet (MIT) at cull time; `FaceObs.bbox` (x, y, w, h in *preview px*, orientation applied, long edge 1280) is cached in
  `features.json` (≤ 6 faces, `mark_important`). Landmarks are **not** cached → T22 re-runs YuNet on demand (1–3 ms) to get eyes/nose.
- **Previews**: `io/preview.load_preview()` returns RGB with EXIF orientation applied (RAW: embedded thumb orientation or
  `raw.sizes.flip`); `/api/preview/{id}` serves a cached 1600-px JPEG (`.shotsieve/thumbs/p_{id}_1600_{mtime}.jpg`).
- **DINOv2-small fp32** (Apache-2.0) is in core models; its ONNX takes **dynamic H×W** and returns all tokens
  (`last_hidden_state [1, ⌊H/14⌋·⌊W/14⌋+1, 384]`). Measured here (M-series, CPU EP, 4 threads): 448×308 → 154 ms, 448×448 → 248 ms.
  Patch tokens give saliency and point-prompt regions with **no new weights**.
- **No person/object detector and no saliency model** exist. `features/jersey.torso_region` is a face→torso heuristic only.
- **`io/crs.py`**: `write_develop()` is the only crs writer (merge-safe, `shotsieve:EditProfile/EditKeys/EditDigest` provenance,
  never-overwrite, `.bak` per content hash, sidecar lock, embed-copy for JPEG/DNG). The carry set already excludes all `Crop*` keys
  (`personal/edit_dataset._NO_CARRY`). **Two conflicts T22 must fix** (see §5): (a) `EditDigest` hashes the *whole* crs set, so adding
  crop keys after an edit write makes that edit look like the user's and `edit apply` would then skip the image forever;
  (b) `writable()`/`write_develop()` treat any `HasSettings=True` not tagged by an edit write as the user's, so a crop-only sidecar
  would block `edit apply`.
- Free shortcut: **R** (Lightroom's crop key). In crop mode only, keys are scoped (X flips orientation as in LR; global X = reject is
  suspended while crop mode is open).

## 2. UX (loupe crop mode)
Entry: **R**, or a "Crop" button in the detail panel → opens the full-screen loupe (`#overlay-loupe`) in crop mode. While you
edit, the **full frame is shown**; the crop is an overlay (outside darkened 55 %, rule-of-thirds grid inside, 8 handles). This holds
only while editing: **Done leaves crop mode and the photo then shows cropped** (loupe and grid, with the badge). Re-entering (R)
shows the full frame with the saved crop as the overlay, ready to adjust (no new suggestion replaces it until a selection, ratio or
flip changes).

- **Subjects layer** (SVG over the image): every detected subject as a thin dashed box with a small label (`face`, `person`, `dog`…);
  hover highlights. Selected subjects: solid accent box + number badge.
- **Pointer selection**
  - Click = select exactly that subject (replaces the selection). Shift-click = toggle add/remove. A click maps to the **smallest
    detected box containing the point**, with these rules: a click inside a face that is linked to a person box selects the *person*
    with the face as must-keep core (`select_mode="person"`); Option/Alt-click on a face selects the face only (`"face"`, tight head
    shot). A click on a person box outside the face selects the whole person.
  - Click where no box contains the point → **point prompt** (§3.3): a region box is computed (≤ 250 ms cold) and added as a
    subject of kind `point` (dotted box). Shift-click adds more points/subjects.
  - Esc: first clears the selection; second Esc leaves crop mode without changes. "Clear" button does the same as the first Esc.
  - No selection = **auto**: all `important` faces + YOLOX persons/animals (score ≥ 0.5, area ≥ 1 % of frame) + the saliency peak
    region if nothing else exists.
- **Ratio picker** (chips): `Original`, `1:1`, `4:5`, `5:4`, `2:3`, `3:2`, `5:7`, `7:5`, `16:9`, `9:16`, `Free`; plus **Custom W:H**
  (two numeric inputs, decimals allowed, e.g. `1.91:1`; allowed range 1:4 … 4:1; invalid input shows inline error). **Flip** button
  (and X) swaps W:H. Default orientation = the image's (landscape image → 3:2 not 2:3) unless the user flips; the chip that is highlighted always follows the orientation of the overlay actually shown (a portrait overlay highlights 2:3, not 3:2); **S** (subject mode) is not available while cropping: pressing it shows a one-line hint instead of doing nothing; `Original` = full-frame
  W:H. Ratios are exact in **full-resolution pixels** (§4.3), not preview pixels.
- **Suggestion**: runs automatically on entry and on every selection/ratio/flip change (debounced 150 ms; stale responses dropped by
  a request counter). Shows the top suggestion as the crop overlay and **up to 3 alternatives** as a strip of mini previews
  ("1 · 2 · 3", keys `[` / `]` cycle); each shows its warnings (e.g. "subjects don't fit at 9:16 — widest possible shown").
- **Done / Apply crop** (Enter / the prominent button, formerly "Accept") → stores a new crop version, writes XMP per §5 (RAW sidecar right away, via the automatic XMP of T23g), toast with the write outcome, **and leaves crop mode** so the loupe and grid show the cropped photo. **Esc** (with nothing selected) leaves without saving. Apply to burst uses the overlay shown, so use it before Done. **Reject** (Backspace /
  button) → dismisses the suggestion; the image keeps its *previous* crop state (none or the last accepted); logs a reject event.
- **Adjust**: drag inside the crop = move; handles = resize, ratio-locked unless `Free` (Shift while dragging temporarily unlocks →
  ratio switches to `Free`). Live red outline + warning if a selected subject leaves the crop. Accepting an adjusted crop records
  `source="ai_adjusted"` (or `"manual"` when no suggestion was used). Rects snap to exact ratio on pointer-up.
- **Reset crop** (button, anytime) → new version with no crop (full frame); **History** dropdown lists every version
  (time, ratio, source) with **Restore**. Nothing is ever deleted.
- **Show crops** toggle in the toolbar (default on): grid thumbs and the loupe preview show the cropped view client-side (CSS: a
  wrapper with `overflow:hidden` + percentage-positioned `<img>`; **not** `object-view-box`, which Safari lacks). Cropped images get a
  small ⧉ badge. Off = full frames everywhere. Denoise (D) in the detail panel shows through the crop. The zoom loupe (Space) always shows the full frame, because it exists to inspect pixels; its title says so ("⧉ cropped: the full frame is shown here"); crop mode itself shows the full frame with the overlay while editing.
- **Apply to burst**: button "Apply to burst (N)" → transfers the accepted crop to the other frames of the same `burst_id` (§3.6);
  results arrive as *pending suggestions* in a filmstrip with "Accept all" / per-frame accept/reject. Never auto-accepted.
- Works with mouse and trackpad via Pointer Events; UI fits at 1280×800; no console errors. Video virtual items (`path#t=`) have the
  Crop button disabled ("not for video frames").

## 3. AI: detection, saliency, scoring
### 3.1 Models
| Use | Model | File / size | Licence | Runtime |
|---|---|---|---|---|
| Faces + 5 landmarks | YuNet 2023mar (existing) | 232,589 B | MIT | `cv2.FaceDetectorYN`, on the 1600 preview scaled to long edge 640 |
| People, animals, objects (COCO-80) | **YOLOX-s 2022nov (new)** | `yolox_s_2022nov.onnx` **35,858,002 B** | **Apache-2.0** (Megvii YOLOX; opencv_zoo `models/object_detection_yolox/LICENSE` = Apache-2.0 at the pinned commit) | onnxruntime CPU EP, 4 intra-op threads, arena off, lazy, idle unload 120 s |
| Saliency + point regions | DINOv2-small fp32 (existing) patch tokens | 88.5 MB (already installed) | Apache-2.0 | onnxruntime CPU EP, 4 threads, **own** session at dynamic size (not the cull embedder's), idle unload 120 s |

**YOLOX pin** (verified 2026-11-08 with `curl -sIL` → HTTP 200, downloaded and hashed):
- URL `https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox/object_detection_yolox_2022nov.onnx`
  (same opencv_zoo commit as YuNet/SFace)
- size `35858002`, sha256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`
- I/O: input `images` `[1,3,640,640]` float32; output `output` `[1,8400,85]` (cx, cy, w, h raw, obj, 80 class scores). Measured
  97–102 ms per 640² frame (CPU, 4 threads), process RSS 203 MB with the session loaded (python + ORT baseline included).
- Registry: `ModelSpec("yolox_s", "yolox_s_2022nov.onnx", url, sha, 35858002, "Apache-2.0", group="crop")`; add to
  `PINNED_SHA256`; `shotsieve models download --extra crop`; the T19 wizard models step lists it as optional ("Smart crop: 36 MB").
  Record in 02_MODELS.md under "T22 crop models". Training data is COCO (annotations CC BY 4.0) — same posture as YuNet/DINOv2.
- Pre/post-processing **must match opencv_zoo `yolox.py`**: letterbox keep-ratio to 640 with pad value 114, BGR, float32 **0–255
  (no mean/std)**, HWC→CHW; decode with grids for strides 8/16/32 (`xy = (out + grid)·stride`, `wh = exp(out)·stride`),
  `score = obj · cls`, conf ≥ 0.35, class-wise NMS IoU 0.45, undo letterbox. The builder verifies the decode against the opencv_zoo
  demo on one CC0 image (boxes within 2 px) and freezes that as a golden test.
- **Graceful degradation**: without the `crop` group, crop mode works with faces + saliency + point prompts and shows "Download the
  object detector (36 MB) for better people/animal detection" (calls the T19 `/api/models` download lane).

### 3.2 Subject list (`pipeline/crop.py: detect_subjects(image_id) -> SubjectSet`)
Input: the cached 1600-px preview (orientation applied). Output in **normalized display coordinates** (§4.1):
- `face` (YuNet, score ≥ 0.6, all faces, landmarks kept), `person` / `animal` / `object:<coco name>` (YOLOX, score ≥ 0.45, area ≥ 0.3 %).
- Face↔person link: a face is linked to the person box that contains ≥ 90 % of it and whose top is within 0.25·person_h of the face top.
- Each subject: `sid` (stable within a fp), `kind`, `box`, `score`, `source`, optional `landmarks`, `linked`.
- Cached per image in cull.db `subjects` (§6), keyed by file fingerprint + `CROP_DET_VERSION`; plus a saliency map (§3.3, float16
  gh×gw ≤ 32×32 ≈ 2 KB). Patch tokens are **not** stored (≈ 540 KB/img); an in-memory LRU keeps the last 8 images' tokens (≈ 4 MB).

### 3.3 Saliency and point prompt (DINOv2 patch tokens, no new weights)
- Input: the preview resized so the long edge is 448 and both sides are multiples of 14 (short side ≥ 224), ImageNet norm (reuse
  `image_embed._MEAN/_STD`), aspect kept (no squash). Tokens `P` (gh×gw×384), L2-normalised.
- **Saliency** `s` (background-contrast on deep features): border ring patches → k-means k = 4 → centroids `c_k`;
  `d_i = 1 − max_k cos(P_i, c_k)`; `s = blur_σ=1patch(d)` normalised to [0, 1]. Saliency peak region = flood fill of `s ≥ 0.6`
  from the argmax.
- **Point prompt** at patch `p`: 4-connected flood fill over patches with `cos(P_i, P_p) ≥ τ_pt` (0.60) **or**
  (`cos ≥ 0.45` and `s_i ≥ 0.5`); dilate 1 patch; if the region exceeds 50 % of the frame, fall back to a box of 15 % frame area
  centred on the click. Box = patch bbox ± ½ patch. τ values are fitted on the train split only and frozen in code.
- The interface `point_region(image_id, x, y) -> Subject` is backend-agnostic (a future SAM backend replaces only this).

### 3.4 Crop scoring (`pipeline/crop_score.py`, pure numpy, vectorised)
Notation: crop `C` (x0, y0, x1, y1) in display-normalized coords, `w_C, h_C`; selected subjects `S`; unselected detected subjects `U`.

**Safe boxes** (must-keep core of each selected subject): face → bbox expanded 25 % of w each side, 45 % of h on top (hair), 20 % below
(chin); person (`select_mode="person"`) → person box + 2 % of its size each side; `face` mode → the face safe box only (body may be cut,
but only at allowed bands below); animal/object/point → box + 3 %. `R` = union of selected safe boxes.

**Hard constraints** (a candidate violating any is discarded):
1. `C` inside [0, 1]²; exact ratio in full-res px (§4.3).
2. Every selected face safe box fully inside `C`; every other selected safe box ≥ 98 % inside.
3. Full-res crop long edge ≥ `crop_min_long_edge_px` (default 1200) and area ≥ 15 % of the frame (prevents absurd zooms).
If no candidate satisfies 2 at this ratio → **infeasible**: return the largest crop at that ratio maximising covered safe-box area
(faces first), with `warnings=["subjects_do_not_fit"]`; the UI shows it in amber. Never a silent cut.

**Halo margin flag (Review #13 B1′).** A selected animal/object/point/person-mode subject carries a patch halo (the DINOv2 patches that belong to it, grown by one patch). A candidate whose crop edge leaves ≥ `HALO_MIN_OUT` (1) halo patch outside the crop gets `warnings=["subject_may_be_cut"]` (a sub-patch extremity such as a paw or a tail tip can sit outside the box and still be caught). The check is a flag only: it never discards a candidate. A soft term `halo` (weight 0.06) prefers crops whose edges keep a patch of clearance from the halo. Fitted on the train split only; on train `no_cut_without_warning` is 1.000 and the false-alarm rate (crops that contain every must-keep yet carry a warning) is 33 %, reported, with no target.

**Soft terms** (each in [0, 1]):
- `E_thirds`: anchor = eye line for faces (mean of YuNet eye landmarks; else box top + 0.38 h) / head point for persons (top + 0.07 h)
  / centroid for others; multi-subject anchor = area-weighted mean. `dx` = distance of anchor x (in crop-normalized units) to the
  nearest of {1/3: w 1.0, 1/2: w 0.85, 2/3: w 1.0}; `dy` to {1/3: 1.0, 1/2: 0.7} for faces/persons, {1/3, 1/2, 2/3} for others.
  `E_thirds = max_lines(w_l · exp(−d²/(2·0.07²)))` averaged over x and y.
- `E_head` (faces/persons): headroom `hr` = (top of topmost selected safe box − y0)/h_C; 1 for hr ∈ [0.04, 0.18], linear to 0 at 0 and 0.40.
- `E_lead` (single face): yaw sign from nose vs eye-midpoint offset (|offset| > 0.08 face w); 1 if space on the facing side ≥ behind,
  else 0.5; 1 when frontal.
- `E_cut` (no cut limbs, upright person boxes with h > 1.4 w and h ≥ 0.4 h_C): for each crop edge crossing the person box at relative
  height t (0 = top), penalty bands neck [0.12, 0.20], knees [0.70, 0.80], ankles/feet [0.92, 1.0) → 0; elsewhere 1; also left/right
  edges crossing a selected person box → 0.3. Term = min over crossings (1 if none).
- `E_strangers`: for each unselected face/person in `U`, inside-fraction `f`; cut if 0.05 < f < 0.95; `E = 1 − 0.5·n_cut`, floored at 0.
- `E_clear`: min gap between `R` and any crop edge / crop dimension; `min(1, gap/0.04)`.
- `E_sal`: saliency mass inside `C` / total (context kept) × (1 − saliency mass in a 2 %-wide border strip / mass inside) (no salient
  stuff sliced at the edge).
- `E_size`: `sqrt(area(C))` (prefer less zoom, keep resolution).
- `E_horizon`: if a dominant near-horizontal line exists (Canny + HoughLinesP on the preview, length ≥ 50 % width, |θ| < 5°):
  0.3 if it lies within ±4 % of the crop's vertical centre, 1 otherwise (and the UI reports tilt when |θ| ≥ 1°; no rotation).

`score = 0.24 E_thirds + 0.12 E_head + 0.06 E_lead + 0.12 E_cut + 0.12 E_strangers + 0.08 E_clear + 0.12 E_sal + 0.10 E_size + 0.04 E_horizon`
(`CROP_WEIGHTS`, frozen in code; may be re-tuned **once** on the train split, never on held-out). Terms and weights are returned per
candidate (`terms`) for debugging and tests.

### 3.5 Search
Ratio `r` in full-res px → preview-normalized ratio `r_n = r · (fh/fw)` (normalized coords are per-axis). Widths `w` from `w_max`
(largest at `r` inside the frame) down to the smallest allowed by constraint 3 or `w_R` (R's need), 24 log-spaced steps; for each,
25 × 25 positions over the interval that keeps `R` inside (clamped to the frame). ≈ 15 k candidates scored vectorised; refine the
top 10 by a ±½-step local search; snap (§4.3). **Alternatives**: greedy pick by score with diversity IoU < 0.70 to every pick
already chosen, up to `n` (default 3). Deterministic (no RNG; k-means seeded).

### 3.6 Burst transfer
For each frame B in the burst: match each selected subject of A to B (faces/persons: SFace cosine ≥ 0.5 when embeddings are cached,
else box IoU ≥ 0.3 after the burst's median shift; objects/points: DINOv2 token similarity at the anchor, best patch within 15 % of
frame). If all matched → re-run §3.4 on B with the same ratio, adding a term `E_same = exp(−‖offset_B − offset_A‖²/(2·0.05²))` (weight
0.15, others renormalised) that keeps the subject-relative framing; else the frame is returned as `needs_selection`.

## 4. Coordinates and geometry (`pipeline/crop_geom.py`)
### 4.1 Canonical form
`Rect(x0, y0, x1, y1)`, floats in [0, 1], `x0 < x1`, `y0 < y1`, **relative to the displayed image** = after EXIF orientation (and after a
`tiff:Orientation` in the sidecar when present, which is how LR stores a user rotation). Every API, DB row and UI value uses this form.
Each crop row also stores the `orientation` (1–8) it was computed under and the full-res `full_w × full_h` *display* dims.

### 4.2 To / from `crs:`
`crs:CropLeft/Top/Right/Bottom` are absolute fractions (Right/Bottom are coordinates, not margins) of the image **in stored
(sensor) orientation**, i.e. before EXIF orientation is applied. `to_crs(rect, orientation)` / `from_crs(crs, orientation)` apply the
inverse / forward of the 8 dihedral EXIF transforms (1 id, 2 mirror-x, 3 rot180, 4 mirror-y, 5 transpose, 6 rot90 CW, 7 transverse,
8 rot90 CCW). Written values: 6 decimals; `CropAngle="0"`, `CropConstrainToWarp="0"`, `HasCrop="True"`. The stored-frame convention is
the main correctness risk: confirm it with a real LR-written sidecar of a portrait RAW (CC0, `network`) **and** the user's manual LR check
(Acceptance 9). If LR turns out to use display orientation, only `to_crs`/`from_crs` change.

### 4.3 Exact ratio snapping
Full-res display dims `fw × fh`: RAW from `rawpy` `sizes.width/height` (visible area, swapped for orientations 5–8); JPEG/HEIC/PNG
from the decoded header; DNG from `DefaultCropSize` when present. Given the chosen rect and ratio `a:b`, `H = round(h·fh)`,
`W = round(H·a/b)`; if `W > fw` reduce H until it fits; keep the rect centre, clamp inside; return pixel rect → normalized. Guarantee:
`|W·b − H·a| ≤ max(a, b)` → width within **1 px** of the exact ratio for the integer height. `Original` = (fw, fh); `Free` = no snap.

### 4.4 Ratio parsing
`parse_ratio("4:5" | "1.91:1" | "original" | "free")`; numbers > 0, ≤ 2 decimals, max/min ≤ 4; else `ValueError` → HTTP 422 / CLI exit 2.

## 5. Non-destructive storage and XMP (`io/crs.py` additions)
- **JPEG/HEIC (T29, user decision 2026-11-29): Done also writes a cropped pixel copy** `<shoot>/shotsieve_edits/<same sub-folder>/<stem>_crop.jpg` (`io/cropcopy.py`): JPEG q95 4:4:4, HEIC is written as JPEG (pillow-heif is only used to read), EXIF of the master with Orientation = 1 and the pixels rotated to match, ICC profile kept, a JPEG comment `shotsieve-crop vN` marks the file as ours and the crop version. The master is only read (its sha is asserted unchanged in the tests). Re-applying replaces only our own copy (a file of that name without the marker is never touched: `skipped_user_file`, crop kept in ShotSieve); an up-to-date copy is not rewritten (`current`). Reset moves our copy to the Trash through `server/trash.py` (`removed`), never a delete. `shotsieve_edits/` stays excluded from scans. **Open in Lightroom (Cmd+L) hands over the cropped copy** (regenerated first when missing or stale) instead of the original; the response lists `copies`. **DNG**: `write: auto` now embeds the crop in a copy in `shotsieve_edits/` (same name, the T15 embed path). RAW keeps the sidecar. PNG/TIFF/WebP stay DB-only with a warning.
- **Pixels are never modified.** The crop lives in cull.db (versions) and optionally in XMP as `crs:Crop*`. The full frame is always
  recoverable: Reset writes a new version, and the XMP is set back to LR's no-crop defaults.
- `CROP_KEYS = ("HasCrop", "CropTop", "CropLeft", "CropBottom", "CropRight", "CropAngle", "CropConstrainToWarp")`.
- New `write_crop(master, rect_crs | None, *, mode="sidecar"|"embed", out_dir=None, catalog_has=False, catalog_has_crop=False) -> WriteResult`
  (status adds `skipped_user_crop`), same lock / atomic replace / `backup_by_hash` / embed-copy machinery as `write_develop`:
  - **Crop provenance is separate from edit provenance**: `shotsieve:CropDigest` = sha256 of the canonical CROP_KEYS lines only,
    `shotsieve:CropVersion` = DB version. Crop is "ours" iff the digest matches.
  - **Edit digest v2**: `EditDigest` is computed over the crs set **minus CROP_KEYS**, marked `shotsieve:DigestV="2"`. Readers: when
    `DigestV == "2"` compare against the crop-excluded digest, else the legacy full digest (old sidecars keep their meaning). When
    `write_crop` touches a sidecar whose edit write is currently ours under v1, it re-signs it as v2. Test: edit apply → crop accept →
    edit apply again ⇒ second edit is `replaced_own`, crop unchanged.
  - **User develop settings present** (`HasSettings=True`, not ours): **merge** — only CROP_KEYS (+ provenance) change; every other
    attribute/child stays byte-for-byte equal; `.bak` taken once per content hash. This differs from `write_develop`, on purpose: a
    crop must coexist with the photographer's edits.
  - **User crop present** (`HasCrop=True` and CropDigest absent/mismatched): skip `skipped_user_crop` (UI: "Lightroom crop kept";
    shown read-only as the image's crop, source `lightroom`).
  - **Catalog** (when an lrcat is known via T20): image has a crop in the catalog → `skipped_user_crop`; image has other develop settings
    in the catalog but the sidecar does not carry them → `skipped_catalog` (also when the remembered catalog is no longer found: fail closed with the reason) with "Lightroom holds edits for this photo; writing the
    sidecar could replace them on 'Read Metadata'. Crop saved in ShotSieve only." (Catalog stays read-only, T20 rule.)
  - **New sidecar** (no file): `HasSettings="True"`, `ProcessVersion` via `_process_version()` (T15 rule), CROP_KEYS, provenance;
    plus the edit-profile carry set when a profile exists (prevents LR from treating the image as "custom settings = Adobe defaults"
    instead of the user's import preset; see Risk 3).
  - `rect_crs=None` (Reset) writes `HasCrop="False"`, `CropTop="0"`, `CropLeft="0"`, `CropBottom="1"`, `CropRight="1"`, `CropAngle="0"`
    (LR's defaults, explicit so a later "Read Metadata" in LR also clears the crop), tagged as ours.
- `_describe()` gains `crop_ours`, `has_crop`, `crop` (raw values) and `only_ours` = every crs key except
  HasSettings/ProcessVersion/CROP_KEYS is absent or ours. `writable()` / `write_develop()` treat `HasSettings=True` with `only_ours`
  as **not** the user's (fixes conflict (b) in §1).
- JPEG/HEIC/PNG/DNG: LR ignores sidecars → default **DB only** + `lightroom_warning`; with `--embed-copies DIR` / UI checkbox, embedded-XMP
  copies into `<shoot>/shotsieve_edits/` exactly as T15 (original sha asserted). An existing copy with ShotSieve's edit is merged, not
  replaced.
- `read_crop(master) -> CropXmp(rect_display, ours, source)` uses `from_crs` with the sidecar/EXIF orientation.
- Settings: `crop_write_xmp: bool = True` (RAW sidecars on accept), `crop_min_long_edge_px = 1200`, `crop_threads = 4`,
  `crop_idle_unload_s = 120`.

## 6. Schema (cull.db, `CREATE TABLE IF NOT EXISTS`, no migration of old tables)
```sql
CREATE TABLE IF NOT EXISTS crops (            -- append-only history; current = max(version)
    image_id INTEGER NOT NULL, version INTEGER NOT NULL,
    x0 REAL, y0 REAL, x1 REAL, y1 REAL,       -- display-normalized; all NULL = full frame (reset)
    ratio TEXT, source TEXT NOT NULL,         -- ai | ai_adjusted | manual | reset | restore | lightroom | burst
    subjects_json TEXT, score REAL, terms_json TEXT, alt_rank INTEGER, det_version TEXT,
    orientation INTEGER, full_w INTEGER, full_h INTEGER,
    written_mode TEXT, write_status TEXT, written_at REAL, created REAL NOT NULL,
    PRIMARY KEY (image_id, version));
CREATE TABLE IF NOT EXISTS subjects (         -- detection cache
    path TEXT PRIMARY KEY, fp TEXT NOT NULL, det_version TEXT NOT NULL, json TEXT NOT NULL,
    sal_h INTEGER, sal_w INTEGER, saliency BLOB, created REAL);
CREATE TABLE IF NOT EXISTS crop_events (      -- for a future taste model; never read by T22 logic
    image_id INTEGER NOT NULL, ts REAL NOT NULL, action TEXT NOT NULL,   -- suggest|accept|reject|adjust|reset|restore
    rect_json TEXT, ratio TEXT, rank INTEGER);
```
Pending suggestions are not persisted (except burst-transfer results, kept in memory per job until accepted/rejected). Restore =
new version copying the old row (`source="restore"`). `build_shoot` adds `crop: [x0,y0,x1,y1] | null` per image (current version,
one indexed query; the T21 `build_shoot ≤ 1.0 s at 10k` budget still holds).

## 7. API (`server/crop.py`, one `register()` line in app.py, like onboarding)
All take `folder` like the existing endpoints; ids are `image_id`; POSTs only for writes; local Origin only.
- `GET /api/crop/{id}` → `{current, history[], full:{w,h}, orientation, xmp:{has_crop, ours}, ratios[]}`
- `GET /api/crop/{id}/subjects` → `{subjects[], saliency_ready, detector:"yolox_s"|null}` (computes + caches on first call; a cache
  fill inside a GET is a derived-data cache like thumbs, not a user-visible write — same rule as `/api/thumb`)
- `POST /api/crop/{id}/point {x, y}` → `{subject}`
- `POST /api/crop/{id}/suggest {subjects:[sid…], points:[{x,y}], select_modes:{sid:"person"|"face"}, ratio, flip:bool, n:3}` →
  `{candidates:[{rect, rect_px, score, terms, warnings}], ratio_px, infeasible}` (logs a `suggest` event)
- `POST /api/crop/{id}/accept {rect, ratio, source, subjects, alt_rank, write:"auto"|"none"|"embed"}` → `{version, write:{status, reason, path}}`
- `POST /api/crop/{id}/reject {alt_rank}` · `POST /api/crop/{id}/reset {write}` · `POST /api/crop/{id}/restore {version, write}`
- `POST /api/crop/burst {id, ids?}` → job (one-job lock) → `{results:[{id, rect|null, status:"suggested"|"needs_selection"}]}`;
  `POST /api/crop/accept_many {items:[{id, rect, ratio}]}`.
- Errors: unknown id 404, video item 422, bad ratio / rect outside [0,1] / rect not matching ratio (> 1 px) 422, model missing →
  works without YOLOX (`detector: null`).

## 8. CLI (`shotsieve crop …`)
- `crop detect FOLDER [--ids …|--keeps]` — fill the subject cache (job; **≥ 5 img/s cold** on a quiet machine: 5.5–6.4 measured with the pipelined workers, serial is 3.5; the bench line records the reason when it misses).
- `crop suggest FOLDER --ratio 4:5 [--flip] [--ids …|--keeps] [--n 3] [--json]` — prints candidates; **writes nothing**.
- `crop apply FOLDER --ratio R [--ids …|--keeps] [--rect x0,y0,x1,y1 --id N] [--write auto|none|embed --embed-copies DIR] [--dry-run] [--json]`
  — an explicit CLI command is the user's acceptance: stores top-1 (or `--rect`) as a version, writes XMP.
- `crop reset FOLDER [--ids …|--all] [--write auto|none]` · `crop status FOLDER [--json]` · `crop history FOLDER --id N`.
- Exit codes: 0 ok, 2 bad args/ratio (including `--catalog` naming a file that does not exist: exit 2, nothing written), 3 nothing to do. A remembered shoot catalog that has since disappeared does not fail the command: that photo is reported `skipped_catalog` with the reason and the crop stays in ShotSieve. Document in 04_API_UI.md.

## 9. Budgets (M-series 16 GB; `scripts/benchmark.py --crop` adds the lines)
| Metric | Target |
|---|---|
| Hit-test a click (client) | < 5 ms |
| `subjects` cold (preview cached; YuNet + YOLOX + DINOv2 448) | ≤ 450 ms p50, ≤ 700 ms p95 |
| `point` warm (tokens in LRU) / cold | ≤ 30 ms / ≤ 300 ms |
| `suggest` warm (subjects cached), 3 alternatives, any ratio | **≤ 60 ms p95** (server); UI overlay update ≤ 100 ms after response |
| Drag handles | 60 fps (client-only; no server call while dragging) |
| `crop detect` batch / `crop apply` warm | ≥ 5 img/s cold (amended from 6 after Review #13: 5.5–6.4 on this machine, run-to-run noise), ≥ 30 img/s warm (300 bench) |
| Accept incl. sidecar write | ≤ 50 ms |
| RSS | **≤ +300 MB** over an idle server with YOLOX + DINOv2-crop sessions loaded; back to ≤ +30 MB after 120 s idle (unload); whole process (cull + indexer + query + OCR + T15–T17 + crop) ≤ 3 GB |
| Cull | unchanged: ≥ 10 img/s and within ±5 % of the last bench (crop is not in cull) |
| `build_shoot` 10k with crops | still ≤ 1.0 s |

## 10. Fixtures and evaluation
- `scripts/make_crop_fixtures.py` → `tests/fixtures/crop/synth/`: rendered scenes (ellipse "faces" with eye dots, rect "bodies",
  textured objects, a horizon line) with exact boxes — deterministic unit tests for geometry/scoring with no models.
- `tests/fixtures/crop/real/`: **≥ 40 CC0 / public-domain photos** (≤ 1280 px long edge, ≤ 8 MB total; sources: existing CC0
  fixtures, Wikimedia Commons CC0/PD, Unsplash only for photos dated before 2017-06-05, the existing rule) listed with source URL +
  sha256 in `tests/fixtures/crop/LICENSES.md`. Mix: 10 single portraits (both orientations), 8 groups (2–6 people), 6 animals,
  6 objects outside COCO (point-prompt cases: statue, lighthouse…), 5 horizon landscapes, 5 off-centre action/sports; plus 4 copies
  re-encoded with EXIF orientation 3/6/8 (pixels rotated, tag set) and 1 CC0 portrait-orientation RAW (raw.pixls.us, `network`).
- `crop_labels.json`: per image `subjects[{kind, box (display-normalized), must}]`, optional `horizon_y`, and for 20 images a
  human **reference crop** at 4:5 and 16:9. Labels are written by someone **other than the scorer's builder** (lesson from T17 N1),
  sha256 frozen in TASKS.md; split 24 train (any tuning) / 16 held-out, **held-out scored once** at acceptance.

## 11. Acceptance criteria
1. **Containment**: over held-out images × 8 preset ratios, on every feasible (image, ratio) pair, all must-keep labelled subjects
   are ≥ 98 % inside the top-1 crop in **≥ 95 %** of pairs; labelled **faces are never cut** by a crop edge (0 faces with 2–98 %
   inside) in top-1 and in every alternative; infeasible pairs are flagged `subjects_do_not_fit` in **100 %** (no silent cut).
2. **Ratio**: every returned/stored crop's full-res pixel rect is within **1 px** of the exact ratio (property test, 1000 random
   dims × ratios incl. custom, both orientations, all 8 EXIF orientations); rect always inside the frame.
3. **Unselected people**: an unlabelled-as-must face/person is cut (5–95 % inside) in ≤ 10 % of top-1 crops where an alternative
   without the cut exists.
4. **Reference crops** (held-out 20 × 2 ratios): best-of-3 IoU with the human reference ≥ 0.75 in ≥ 70 % of cases, and top-1 mean
   IoU beats a centre-crop baseline by ≥ 0.10.
5. **Detection / pointing**: YOLOX person recall (IoU ≥ 0.5) ≥ 0.85 on labelled people; a click inside a labelled detected box selects
   it in 100 %; point prompts on non-COCO objects give box IoU ≥ 0.5 with the label in ≥ 70 %.
6. **Round-trip**: `write_crop → read_crop` equals the rect to 1e-6 for all 8 orientations; reset → reads back "no crop"; history keeps
   every version and Restore reproduces it exactly; original file sha256 unchanged in every test; every non-crop crs attribute and
   foreign XMP content byte-equal after a crop write onto a user-edited sidecar; `.bak` exactly once per content hash.
7. **Coexistence**: edit apply → crop accept → edit apply ⇒ `replaced_own`, crop unchanged; crop-only sidecar → `edit apply` writes
   (not `skipped_user_settings`); user's own crop never overwritten (`skipped_user_crop`); legacy v1 EditDigest sidecars still "ours".
8. Budgets of §9 met; recorded in `data/benchmark.md` and STATUS.
9. **Manual (user)**: in Lightroom Classic, "Read Metadata from Files" on one landscape and one portrait-orientation RAW with a ShotSieve
   4:5 crop shows the same framing as ShotSieve's overlay and the user's import preset/other edits are intact; Reset clears it. Recorded
   in STATUS like T18 acceptance 7.
10. ruff clean, full suite green, no Playwright console errors, existing UI tests unchanged.

## 12. Test plan
- `tests/test_crop_geom.py`: 8 orientation transforms (forward∘inverse = id; `to_crs` golden values for 1/3/6/8), ratio parsing
  (valid/invalid → errors), snapping property test (Acc. 2), Original/Free.
- `tests/test_crop_score.py` (synthetic, no models): face on the left third stays on a third; must-keep never cut; infeasible flagged
  and maximal; stranger at the edge avoided; neck/knee band penalised (crop bottom not at 0.15·person h); headroom window; horizon not
  centred; alternatives diverse (IoU < 0.7) and deterministic; terms sum with `CROP_WEIGHTS`.
- `tests/test_crop_detect.py`: YOLOX decode/NMS on a canned `[1,8400,85]` tensor (network-free); letterbox undo; face↔person linking;
  cache invalidation on fp change and `CROP_DET_VERSION` bump; without the model → faces + saliency only. `@models`: golden boxes on
  one CC0 image vs opencv_zoo demo (≤ 2 px); saliency peak on a single-object image inside the object box.
- `tests/test_crop_xmp.py`: every case in §5 (new sidecar, foreign keys, user develop settings merge, user crop skip, catalog skips,
  reset defaults, v1/v2 digest, re-sign, concurrent `write_decision` + `write_crop` under the lock, embed copy for JPEG/DNG with
  Pillow `getxmp()` reading `crs:CropTop`, original sha unchanged).
- `tests/test_crop_api.py` / `test_crop_cli.py`: endpoints and errors (404/422), versions/reset/restore, burst job under the job lock,
  `suggest` writes nothing, `apply --dry-run` writes nothing, no GET writes to user-visible state, local Origin enforced.
- `tests/test_crop_quality.py` (`models`): Acceptance 1, 3, 4, 5 on the labelled set (held-out run behind an explicit flag so it is
  scored once; the result is recorded in TASKS.md).
- **Playwright** (`tests/test_crop_ui.py`, `ui` marker, shared `browser` fixture): R opens crop mode with subject boxes on a two-face
  fixture; click face → selected badge; shift-click second face → both selected and the suggested rect (exposed as
  `data-rect` on the overlay) contains both safe boxes; click empty background → a `point` subject appears; 1:1 chip → overlay aspect
  1:1 within 1 CSS px; custom 7:5 + Flip → 5:7; `]` switches alternative; drag a corner → ratio kept, source becomes `ai_adjusted`;
  Accept → ⧉ badge in grid, `GET /api/crop/{id}` version 1, RAW fixture sidecar contains `crs:HasCrop="True"`; Reject leaves state
  unchanged; Reset → full frame shown, history 3 entries, Restore v1; "Show crops" toggle changes the grid thumb box; Esc/Enter/Backspace;
  video item has Crop disabled; 1280×800 fit; no console errors.
- Bench: `scripts/benchmark.py --crop` (subjects cold/warm, suggest p95, detect/apply img/s, RSS loaded/idle-unloaded, cull unchanged).

## 13. Build order (one builder, lane "product"; engine helps on models)
1. `crop_geom.py` + tests → 2. `crop_score.py` on synthetic fixtures → 3. registry YOLOX + `models/object_detect.py` + DINOv2 patch
session (`models/patch_features.py`) + `detect_subjects` + cache → 4. `io/crs.py` `write_crop`/`read_crop` + digest v2 + `only_ours`
(+ regression tests for T15/T16 write paths) → 5. schema + `pipeline/crop.py` versions → 6. API + CLI → 7. UI crop mode + Playwright →
8. burst transfer → 9. fixtures/labels (independent labeller) + quality + bench → 10. docs (02_MODELS, 04_API_UI, STATUS), then an
independent review.

## 14. Risks
1. **crs crop frame vs orientation** (stored vs display) is the biggest correctness risk; isolated in `to_crs/from_crs`, covered by
   the 8-orientation tests, a real LR-written portrait sidecar fixture and the user's manual check (Acc. 9).
2. **Lightroom reads XMP only on import or "Read Metadata from Files"**, which replaces catalog develop settings with the sidecar's.
   Mitigation: merge into the user's sidecar instead of skipping; skip + explain when the catalog holds edits the sidecar lacks; never
   write the catalog.
3. A crop-only new sidecar with `HasSettings=True` + PV 11.0 may make LR apply Adobe defaults instead of the user's import preset on
   import. Mitigation: include the edit-profile carry set when available; manual LR check; if confirmed bad, a setting
   `crop_new_sidecar=False` (DB only for never-edited RAWs) is the fallback.
4. **Edit/crop provenance collision** (§1 conflicts a/b): fixed by digest v2 + `only_ours`; regression tests on T15/T16 paths are
   mandatory before merging.
5. Saliency/point regions from DINOv2 patches are coarse (≈ 3 % of the frame per patch at 448) and weak on low-contrast subjects;
   the user can drag, and the backend is swappable (SAM deferred).
6. "Good crop" is subjective: metrics are geometric guarantees + reference-crop IoU on an independently labelled held-out set
   scored once; weights frozen.
7. Memory: YOLOX (~140 MB resident) + a second DINOv2 session at 448 (~150 MB); both lazy with 120 s idle unload; RSS test.
8. RAW full-res dims from rawpy can differ by a few px from LR's default crop → ratio exact in ShotSieve's dims, ≤ 0.2 % in LR.
9. COCO-trained weights (YOLOX) — annotations CC BY 4.0, images Flickr-licensed; same posture as existing models (Apache-2.0 weights).

## 15. T29 (2026-11-29): burned sets folded into train, fixes, new terms
**Decision (user, 2026-11-29): held-out #1, #2 and #3 are BURNED and are now part of TRAIN** (88 images, 704 (image, ratio) pairs, 130 reference crops; `scripts/eval_crop_train.py` runs the FROZEN harness v3 over them, crop3 with the labeller's point clicks). Tuning on them is allowed from here on. The next unseen set is a NEW independent held-out #4 (>= 40 CC0 images including symmetric and horizon scenes), scored once, then a review.

### 15.1 Fixes (all fitted/checked on the enlarged train set; harness v3 unchanged)
| metric (704 pairs) | before | after |
|---|---|---|
| containment (silent misses only) | 0.988 | **1.000** |
| no_cut_without_warning (hard rule) | 0.984 (5 silent) | **1.000 (0 silent)** |
| faces cut | 0 | 0 |
| stranger cut, top-1 (alt exists) | 14/119 = 11.8 % | **10/122 = 8.2 %** |
| best-of-3 (IoU >= 0.75 with the reference) | 66.9 % | 69.2 % |
| ref_gap (top-1 minus centre crop, IoU) | +0.024 | +0.026 |
| contain_gain | +0.152 | +0.142 |
| point_contains_rate | 96.7 % | **100 %** |
| point region contains >= 98 % (reported) | 43.8 % | 50.0 % |
| point IoU >= 0.5 (reported) | 50.0 % | 43.8 % |
| person recall / click rate | 0.883 / 1.000 | unchanged |
| false-alarm rate (good top-1 that still warns) | 39.1 % | **53.0 % (worse)** |

What changed, and why:
- **group_04 16:9 silent cut (cause found).** The simulated click picks the SMALLEST detection under the click; in a group that was a small nested person while the labelled subject is the big person around it, so the selected box was inside a larger unselected detection and the crop edge cut the big one with no flag (the `unselected_person_cut` warning exists but is not a cut-warning in the harness). Fix: an unselected person / animal / object detection that holds >= 80 % of a selected box (and is >= 1.2 x its area) is an ENCLOSING detection: cutting it (tested on the box grown by 4 %) adds `subject_may_be_cut` and counts as a cut stranger. The same rule fixed crop_h portrait_09 (face inside a bigger object) together with the next item, and action_04 (person inside a bike).
- **Saliency peak flag.** When the saliency peak region holds a selected subject, a crop that cuts more than 15 % of it adds `subject_may_be_cut` (a subject larger than its detection). Costs 24 false-alarm pairs of 704.
- **Wider halo for under-detected animals/objects** (`GROW_CAP` 2 -> 3, `HALO_CAP` 3 -> 5, `TAU_HALO` 0.45 -> 0.40) and `HALO_MIN_FRAC` 0.03: removes the animal_04 (held-out #1) silent cut. This is the main reason the false-alarm rate rose; the hard rule has priority.
- **Crowds** (>= 3 unselected people): the `strangers` term weighs x3 (`CROWD_STRANGER_W`), a crop edge needs >= 20 % of the halo outside before it is flagged (`CROWD_HALO_MIN_FRAC`, crowd false alarms about -6 points); a **stranger-free alternative** is always among the 3 alternatives when one exists and the top-1 gets `stranger_free_alternative` when it cuts a stranger although one exists.
- **Point region** padded by half a patch (`PT_PAD` 0.5): point_contains 100 %, region containment 43.8 -> 50.0 %, IoU 50 -> 43.8 % (IoU stays a reported quality target).
- **Best-of-3 by composition type** (`COMP_MODE` type / size / both, `crop_score._alternatives`): implemented and measured, **no train gain** (iou 66.9 %, type 66.9 %, size 67.7 %, both 66.9 %; stranger rate worse for `type`), so the default stays `iou` (the IoU-diverse fill; only the stranger-free alternative is forced in). The oracle (best of all candidates) reaches IoU >= 0.75 on 122 of 130 references, so the limit is the scoring (human crops are tighter), not the choice of alternatives.
- **Weight re-fit: rejected.** A coordinate-descent fit of all weights on the references gives best-of-3 +11 points in-sample (harness 66.9 -> 74.6 %) but leave-one-set-out cross-validation says 52.6 -> 48.7 % and it raises the stranger rate (9.7 -> 15.5 %) and creates silent cuts, so `_RAW_WEIGHTS` are unchanged. `scripts/fit_crop_t29.py --cv` reproduces this.

### 15.2 New terms: ablation (weights fitted on train only, harness v3 over all 704 pairs, one term at a time on top of the current weights)
| variant | fitted weight | best-of-3 | ref_gap | containment | no_cut_wo_warning | stranger | false alarms | kept |
|---|---|---|---|---|---|---|---|---|
| baseline (thirds, no new term) | - | 66.9 % | +0.020 | 1.000 | 1.000 | 9.7 % | 48.1 % | - |
| horizon on thirds (`hthirds`, side from sky vs ground texture) | 0.18 | **69.2 %** | +0.026 | 1.000 | 1.000 | **8.2 %** | 53.0 % | **yes** (CV +1.2 points) |
| visual balance (saliency centre of mass) | 0.12 | 68.5 % | +0.029 | 1.000 | 1.000 | 10.7 % (worse) | 48.2 % | no (stranger rate) |
| lead room for animal / action subjects | 0 (no gain) | 66.9 % | +0.020 | 1.000 | 1.000 | 9.7 % | 48.1 % | no |
| symmetry / centre mode (DINOv2 mirror similarity, peakedness) | 0 (no gain) | 66.9 % | +0.020 | 1.000 | 1.000 | 9.7 % | 48.1 % | no |
| subject share of the crop (`fill`, tried for the tight-crop bias) | 0.54 | 66.9 % | +0.027 | 0.995 | 0.994 (2 silent) | 10.2 % | 50.5 % | no (silent cuts) |
| 0.382 / 0.618 phi lines instead of thirds | - | 64.6 % | +0.019 | 0.998 | 0.997 (1 silent) | 8.9 % | 46.2 % | no |
| thirds + phi lines | - | 63.8 % | +0.015 | 0.998 | 0.997 (1 silent) | 10.6 % | 46.9 % | no |

Notes: the train set has no labelled symmetric scene and no animal reference with a clear facing direction, so the symmetry and lead-room terms cannot be fitted yet (weight 0, code and unit tests stay; held-out #4 must include symmetric and horizon scenes). `hthirds` is kept on the stated rule (helps best-of-3 and ref_gap, containment and stranger rate not worse) but raises the false-alarm rate by 5 points; the effect is small (about 2 reference crops), so it is the first thing to drop if held-out #4 disagrees. Detection: `symmetry` (best mirror axis of the patch tokens, score = best minus median over axes, so uniform sky or sea scores low) and `horizon_pref` are stored in the `subjects` cache (`CROP_DET_VERSION` 3).

### 15.3 Step D (GAIC re-ranker): stopped at the licence check
Checked 2026-11-29 (repo, README, LICENSE, issues of `HuiZeng/Grid-Anchor-based-Image-Cropping-Pytorch`, the Matlab repo `HuiZeng/Grid-Anchor-based-Image-Cropping`, the lld533 fork, the CVPR 2019 paper):
- No text says "non-commercial" or "research only" anywhere.
- The repo `LICENSE` is the MIT text of a different project (copyright "Max deGroot, Ellis Brown", the SSD.pytorch code the repo started from). The authors' own code files carry no licence header and the README gives no usage terms, so the grant for the GAIC-specific code is unclear.
- The pretrained weights and the GAICD dataset are Google Drive links with no licence or terms at all (no licence = all rights reserved). GAICD was built from ~50,000 Flickr images crawled by the authors (the paper), so the images' own licences are unknown and the weights are trained on them.
- The authors' Matlab README lists a "[PCT Patent]" next to the paper, dataset and model links: the method is subject of a patent application (Hong Kong Polytechnic University group). It would apply to a re-implementation with our own weights too.
Because of the unlicensed weights/dataset and the advertised patent, redistributing the weights as a release asset of an Apache-2.0 project is not something the builder can approve. Nothing was downloaded, exported or pushed (no `t29-gaic` branch, no asset, no sha). Options for the user: (1) written permission / a licence from the authors, (2) train our own small re-ranker on our train set plus public CC0 crops (no GAICD), (3) drop step D (the hand-made scorer stays).

## Stretch (only after acceptance passes)
- `crop export FOLDER --out DIR` for JPEG masters: cropped q95 JPEG from the full-res decode, EXIF copied, original untouched.

## 16. T30 (2026-12-08): fewer false "subject may be cut" warnings, own re-ranker

User decisions (2026-12-08): GAIC is dropped (section 15.3); we train our own re-ranker (16.2); the false warnings are reduced while silent cuts stay at zero.

### 16.1 False warnings (harness v3 unchanged; 88 train images, 704 pairs, 387 "good" top-1 crops)
Cause analysis (`scripts/dump_crop_pairs.py` writes the raw input of every warning rule for the final top-1; the warnings are geometric tests on the picked crop, so they never change which crop is picked and the rules can be tuned and cross-validated from that table, `scripts/fit_crop_flags.py`). Of the 205 false alarms before: halo only 94, halo + infeasible 34, halo + peak 30, peak only 24, infeasible (+ others) 18, enclosing detection 5. The halo flag was the main cost (T29 wider halos plus the "within one patch" dilation); the halo mask of a subject is far looser than the labelled subject, so a crop edge cutting it is usually not a cut of the subject. The 25 pairs that REALLY need a flag (the top-1 cuts a must-keep and the pair is not already flagged as infeasible) are cut halos of animals / persons / points by 11 or more patches, plus a few saliency-peak and enclosing-detection cases.

New rules (all values from the family search on train, `crop_score.py` constants):
| rule | before (T29) | after (T30) |
|---|---|---|
| person halo | grown halo (1 patch ring) outside crop >= max(1, 3 %) | grown halo outside >= max(16, 3 %) |
| animal / object / point / user box halo | the same | halo patches outside the crop AND within 4 patches of the detected box >= max(8, 3 %) (the edge must cut a run of the halo next to the subject; far look-alike patches do not count) |
| crowd (>= 3 strangers) | 1 patch, 20 % | unchanged |
| saliency peak | cut > 15 % | off when only persons are selected, else cut > 15 % |
| enclosing detection | cut at < 98 % inside | flag at < 90 % inside (the stranger penalty still starts at 98 %) |
| infeasible (`subjects_do_not_fit`) | flag | unchanged (letting a crop through that holds the boxes but not their margins was tried: 2 silent cuts) |

Results on the 704 train pairs (harness v3, all other metrics unchanged: containment 1.000, face cut 0, stranger 8.2 %, best-of-3 69.2 %, ref_gap +0.026, point_contains 100 %):
| | silent cuts | false-alarm rate | no_cut_without_warning | containment |
|---|---|---|---|---|
| T29 (in-sample) | 0 | 53.0 % (205 / 387) | 1.000 | 1.000 |
| T30 (in-sample) | **0** | **38.8 % (150 / 387)** | **1.000** | 1.000 |
| T30 leave-one-image-out | 2 pairs (both crop2 animal_04) | 39.0 % | 0.994 | 0.995 |

**The 25 % target is NOT met** (38.8 % in-sample, the best Pareto point with zero silent cuts: a free search over every metric and threshold reaches 34.9 % in-sample but 8 silent pairs in leave-one-out, so it was rejected as over-fitted). The limit is the information in the halo mask: the pairs that need the flag and the false alarms have the same halo statistics (patch counts, distance to the box, saliency, token similarity). Raising the weight of the soft halo term (0.06 -> 0.12 / 0.2 / 0.35) lowers the rate to 36.2 / 34.6 / 34.1 % but costs best-of-3 (68.5 / 66.9 / 66.9 %) and the stranger rate (9.1 / 10.8 / 10.9 %), so it was not adopted. The leave-one-out result says the zero-silent line on unseen images is not guaranteed by these rules: held-out #4 decides.

### 16.2 Our own re-ranker (GAIC dropped by the user's decision)
`pipeline/crop_rerank.py`, weights in `pipeline/crop_rerank_v1.npz` (13.6 KB, our own, Apache-2.0, no third-party weights or data; fitted by `scripts/fit_crop_rerank.py`). Nothing is downloaded at runtime and there is no new pip dependency (numpy only; training also uses numpy).
- **Candidates:** only the feasible crops of a ratio (the hard constraints are applied first), the best 2500 by the hand-made score. **Features (50):** the 15 hand-made `E_*` terms, 15 geometry numbers (size, position, anchor position in the crop, edge contacts, subject share), 20 token terms: the DINOv2 patch tokens of the image are projected to 16 dimensions once (stored fp16 next to the subjects in the shoot's cull.db, table `crop_tokens`, about 25 KB per image, computed from the tokens of the detection pass itself, so no extra model pass; an older cache costs one DINOv2 pass the first time) and pooled over the crop with an integral image: cosine of the crop mean to the subject prototype, to the whole image, the subject share inside, and the 16-d crop mean.
- **Model:** ridge regression (numpy) of the IoU with the labelled reference crop, per candidate pool. **Final score = alpha * learned + (1 - alpha) * hand-made**, both rescaled over the pool (z-scores), alpha = 0.7, lambda = 0.003 chosen by leave-one-image-out CV, minus the stay-clear penalties `PEN` (stranger cut 6, halo cut 2, limb cut 1, enclosing detection 3 per unit of violation: the learned score copies the humans' tight crops and knew nothing about bystanders or halos). The local refinement uses the same blend. Crowds (>= 3 unselected people) and scenes without a selection keep the hand-made scorer (`SKIP_CROWD`: with the re-ranker in crowds the stranger rate was 10.9 %).
- **Train data:** 130 labelled reference crops on the 88 train images, but 52 of them are at ratios where the subject margins do not fit (the infeasible branch, not ranked), so the fit sees **74 reference cases on 45 images** (about 150 k candidates). No new images were added: the CV gain was already clear and the labelling has to be independent anyway (held-out #4 is a separate labeller's job; nothing of #4 exists here).
- **Cross-validation on the references** (leave-one-image-out; best-of-3 = IoU >= 0.75 with the reference, ref_gap = top-1 IoU minus the centre crop's):
| model | best-of-3 | mean best-of-3 IoU | ref_gap |
|---|---|---|---|
| hand-made only | 58.1 % | 0.787 | +0.052 |
| ridge on terms + geometry (30), alpha 0.7 | 62.2-67.6 % | 0.79-0.81 | +0.08 |
| ridge on all 50, alpha 0.7, lambda 0.003 (shipped) | **71.6 %** | 0.802 | **+0.085** |
| same, alpha 1.0 (no hand-made part) | 73.0 % | 0.805 | +0.082 |

- **Through the frozen harness v3** (704 pairs, 88 images; "leave-1-out" = for each image the model is refitted without it and the harness runs on that image):
| | best-of-3 | ref_gap | containment | no_cut_without_warning | silent | stranger | point_contains | false alarms |
|---|---|---|---|---|---|---|---|---|
| hand-made (section 16.1) | 69.2 % | +0.026 | 1.000 | 1.000 | 0 | 8.2 % | 100 % | 38.8 % |
| re-ranker, in-sample | 73.1 % | +0.043 | 1.000 | 1.000 | 0 | 7.4 % | 100 % | 38.0 % |
| re-ranker, leave-one-image-out | **71.5 %** | **+0.041** | 1.000 | 1.000 | 0 | 7.4 % | 100 % | 38.0 % |

Kept: best-of-3 and ref_gap improve and neither containment nor the stranger rate lose (`ref_best_rate` now clears its 70 % line, 73.1 % in-sample / 71.5 % leave-one-out; it was 69.2 %). Tried and not used: no penalties (stranger rate 23.1 %, 2 silent cuts), the re-ranker inside crowds (stranger 10.9 %, one extra point-pair cut), alpha 0.85 (1 silent cut), a hard stranger-free pool (11.0 %), no token terms (CV best-of-3 62-68 %). The stranger and silent counts move by a few pairs between settings: at n = 120 pairs that is noise, so the settings were chosen on the safe side. Honest limits: the harness gain is +2.3 points of best-of-3 and +0.015 ref_gap leave-one-out (the reference-only CV above shows more because it ranks the whole pool), 74 cases is a small fit, and held-out #4 decides.
- **Cost** (`scripts/bench_crop_rerank.py`, 88 images, 4:5, 3 candidates, CPU time, machine under load): hand-made 11.8 ms, re-ranker 13.0 ms (**+1.2 ms**), with the personal adapter 13.1 ms; resident memory **+0.5 MB** (model 13.6 KB); projecting the tokens at detection time +0.4 ms and 25 KB in the cull.db. An old cache entry without tokens costs one DINOv2 pass (about 160 ms wall) once.
- **Safety.** The re-ranker only orders feasible candidates; face containment, subject containment, the ratio and the minimum size are applied before it. The warnings (`subject_may_be_cut`, `unselected_person_cut`, `limb_cut`, ...) are tests of the crop that is returned (`halo_cut`, `peak_cut`, terms of the snapped rect), so neither the learned score nor the personal adapter can add or remove one. `tests/test_crop_rerank.py` runs a nonsense model with all the say (alpha 1, no penalties, random weights, an extreme adapter) and checks every candidate: hard constraint and warnings equal the geometric recomputation.

### 16.3 Personal crop adapter
`pipeline/crop_personal.py`. Learns on this machine from the user's own **Apply / adjust / Reject** events (the same events that `crop_events` records in each shoot's cull.db; the candidates that were shown are kept per shoot in `crop_feats`, newest 5 per image, next to `crop_tokens`). The state is ONE small file next to the personal culling model, `data/crop_personal.json` (`~/Library/Application Support/ShotSieve` in the app), 30 weights and a counter, shared by every shoot like the personal model; events are learned once, when they happen (a history made before this version has no stored candidate features, so it cannot be replayed).
- Online pairwise logistic update (lr 0.15, L2 0.02): Apply = the taken candidate beats the other shown ones; adjust = the adjusted rect (features recomputed in the scene of that suggestion) beats the suggestion it replaced; Reject of candidate k = k loses against the mean of the others (half weight); reject of "all" learns nothing.
- **No effect below 30 events**, then the effect ramps up over the next 60 events and is **capped at 0.35** score units (the blended score is in z-units; a typical gap between two good crops is about 0.5), as a `tanh` bonus on the 30 hand-made and geometry features, so it can reorder close candidates and never override constraints or warnings.
- **Reset:** the personal culling model has no reset in the UI or menu, so there is none for this either: `shotsieve crop-taste` shows the event count, `shotsieve crop-taste --reset` deletes the file, `GET /api/crop_taste` and `POST /api/crop_taste/reset` do the same for the app. Tests: `tests/test_crop_rerank.py` (30-event threshold, cap, a user who always takes the best "thirds" crop is learned and persisted, adjust / reject / bad input, suggest history -> file, CLI).

## 17. Held-out #4 (scored once, 2026-12-09)

Set `tests/fixtures/crop4`: 44 CC0 Wikimedia Commons photos (7 symmetric, 7 horizon, 7 animal, 7 group, 7 action, 9 object), labelled by a new independent labeller who did not open the crop code, harness, docs or older sets. Labels frozen, sha256 `b04f453fe8fcf396800d55dffcee566031f333c32d87133bb01411405d453381`. Two photos turned out to share a Commons source with TRAIN images (`animal_07` = crop/animal_04, `horizon_02` = crop/horizon_01) and are excluded from scoring, leaving **42 images, 336 pairs**. Scored once with the frozen harness v3 (sha `d1e88ac4...`) by `scripts/score_crop_heldout4.py`; result in `tests/fixtures/crop4_heldout_result.json`.

| metric | held-out #4 | target | |
|---|---|---|---|
| containment (flagged counts) | 94.5 % (raw 83.8 %) | >= 99 % | MISS |
| no_cut_without_warning | **85.6 % (13 SILENT pairs / 139 cut)** | 100 % | MISS |
| infeasible flagged | 93.1 % | | |
| stranger cut rate | 0.0 % (25 pairs) | <= 10 % | PASS |
| best-of-3 (ref_best_rate) | 57.1 % (48/84) | >= 70 % | MISS |
| ref_gap | +0.040 | > 0 | PASS |
| contain_gain vs centre | +9.4 pts | >= +5 | PASS |
| faces cut | 0 | 0 | PASS |
| person recall | 87.1 % | | PASS |
| click | 100 % | | PASS |
| point_contains_rate | 93.0 % | >= 95 % | MISS |
| point region contains / IoU >= 0.5 | 41.2 % / 29.4 % | quality targets | MISS |
| false-alarm rate | 40.6 % (80/197) | 25 % line | above |

Silent pairs: object_04 (1:1, 5:4, 3:2, 7:5), object_09 (1:1, 3:2, 16:9), symmetric_02 (3:2, 16:9, 7:5), action_01 (5:4, 7:5), object_03 (16:9). 8 of 13 are single labelled objects the detector does not box (statues / signs); symmetric_02's "subject" is a scene region covering 69 % of the frame (a label style the train set never had); action_01 is a 9-person scene whose must person covers 63 %. **STOP RULE hit: silent cuts on a fresh set. No code was changed; the user decides the next step. Set #4 is BURNED.**

## 18. T31 (2026-12-09): fix pass after held-out #4 (train only)

Plan: `docs/12_CROP_FIX4_PLAN.md`. Set #4 (42 scored images) is now TRAIN: crop + crop_h + crop2 + crop3 + crop4 = **130 images, 1040 pairs**. User decisions: symmetric_02's scene-region must is dropped by the train-only `tests/fixtures/crop4/label_overrides.json` (frozen label and click files unchanged); #5 protocol: musts only for discrete things (statue = figure + plinth), one click per must subject, no scene-region musts; a segmenter is a later, separate task. Harness v3 unchanged (sha `d1e88ac4...`, asserted by `scripts/eval_crop_train.py`).

**Recording note on held-out #4.** `crop4_heldout_result.json` (unchanged, it stays the record) overcounts object_09 by **3 silent pairs**: `point_clicks.json` has one click per image and `score_crop_heldout4.py` swapped it into every `point_subject` call, so object_09's second must (the plate under the sign) was replaced by a second click on the triangle. Applying the click only to the must box that contains it (`--click-map subject`) gives 0 silent for object_09 (16:9 becomes infeasible and flagged). `--click-map legacy` reproduces the recorded numbers (fresh: 13 silent with symmetric_02's 3; 10 after the override).

**What changed.**
1. *Fresh == cached.* Two measurement defects: the float16 saliency of the cache vs float32 of a fresh detection, and (not in the plan) `preview_rgb` returning the uncompressed decode on its first call and the q88 JPEG read back later. Both fixed (`CROP_DET_VERSION` 4); the first suggest now equals every later one. The T30 baseline moved a little with this (tokens from the JPEG everywhere).
2. *Attached detected object* (`Scene.attached`, warning only): a held / ridden COCO object (racket, bat, board, bicycle, horse, ...) touching a selected person / animal; a crop keeping < 90 % of it adds `subject_may_be_cut`. Clears action_01.
3. *Attached part segments* (`patch_features.segments`, K = 8 k-means of the DINOv2 tokens + connected components, uint8 map in the cache; `Scene.aps`, warning only): a non-background segment lying under the box of a selected object / point subject (contact >= 70 % of the box width) is part of it; a crop leaving >= 8 patches of it outside adds `subject_may_be_cut`. Clears object_04 (plinth). Persons are excluded (cost, see below).
4. *Fallback point boxes* use the dilated-halo rule (their 15 % box is no extent); refit `HALO_PERSON_MIN_OUT` 24, `HALO_OTHER_MIN_OUT` 16, `CROWD_HALO_MIN_FRAC` 0.12. Clears symmetric_07.
Fit: `scripts/dump_crop_pairs.py` -> `scripts/fit_crop_t31.py` (joint search over the T30 family, attached and APS parameters; the warnings never change the picked crop). No candidate order changes (tests), no new weights, re-ranker unchanged.

**Results** (`--click-map subject`, fresh == cached):

| metric | all 130 | old 88 | crop4 (42) | target (plan D) |
|---|---|---|---|---|
| silent pairs, in-sample (all cut pairs) | 1 / 442 | 0 | 1 (object_03 16:9) | 0: NOT MET |
| silent pairs, leave-one-image-out | 5 (group_02 1:1, object_03 16:9, symmetric_04, portrait_09 x2) | n/a | n/a | 0: NOT MET |
| containment | 0.998 | 1.000 | 0.996 | >= 0.99 |
| no_cut_without_warning | 0.998 | 1.000 | 0.992 | 1.000: NOT MET |
| faces cut | 0 | 0 | 0 | 0 |
| stranger cut rate | 6.8 % | 8.1 % | 0.0 % | <= 10 % (old 88 <= 7.4 %: NOT MET) |
| best-of-3 | 66.4 % | 73.1 % | 56.0 % | old >= 73.1 PASS; crop4 aim 65 %: NOT MET |
| point_contains_rate | 100 % | 100 % | 100 % | >= 97 / 95 |
| false-alarm rate | 39.3 % | 39.7 % | 38.5 % | <= 42 / <= 41 |
| crop suggest warm p95 | 28 ms | | | <= 40 ms |

Per set (silent / FA %): crop 0 / 33.3, crop_h 0 / 61.5, crop2 0 / 41.3, crop3 0 / 30.8, crop4 1 / 38.5. Legacy click map on crop4 (fresh): 0 silent, FA 38.5 %. False alarms of the final point by rule family: halo / peak / enclosing / crowd 232, attached object 0 extra, APS 3 extra (crop2 object_03 4:5, 2:3, 9:16).

**Pareto (joint search, silent -> lowest FA):** 0 -> 43.1 % (above the 42 % cap), 1 -> 39.3-40.5 %, 2 -> 37-38 %, 3 -> 36 %, 4 -> 35 %, 5 -> 33-34 %. Zero silent and the cap are not reachable together with these rule families; the shipped point is the best within the cap. The one remaining pair, object_03 16:9, is a statue detected as `person`; attaching segments to persons would clear it but costs about 7 points of false alarms (45.5 % in-sample). Leave-one-out silent pairs come from rules resting on single images (the one racket, the one plinth) and group-scene thresholds. Step 7 (ridge re-ranker refit with the crop4 references) was not done.

**Follow-up (2026-12-09, user decision: false-alarm cap 42 % -> <= 45 % overall, in exchange for ZERO silent pairs).** APS now includes selected persons (a statue detected as `person`, crop4 object_03) with person-specific thresholds: segment <= 10 % of the frame, starts <= 2 rows below the person box, contact >= max(2, 70 % of the box width), a crop leaves >= 16 patches of it outside (`APS_PERSON_*` in `crop_score.py`); face-mode persons excluded; warning only (candidate order unchanged, tests). Searched on the dump table jointly with the shipped base + attached-object rule (person gap 1-2, contact 2-4, below 0.3-0.9, min-out 4-24, area 0.1-0.5): 720 of 2160 settings give 0 silent; the cheapest are at 40.1 %. The previous attempt (object thresholds for persons) gave 0 silent only at 45.5 %. Result (harness v3, `--click-map subject`, fresh == cached, all 130 images): **silent 0 / 442; leave-one-image-out 1 (object_03 16:9, the only statue-as-person image); false alarms 40.1 % (240 / 598; old 88 40.8 %, crop4 38.9 %; new pairs: crop4 group_02 7:5, crop action_03 1:1, 2:3, 4:5, 9:16); containment 1.000; no_cut_without_warning 1.000; faces cut 0; stranger 6.8 % (old 88 8.1 %); best-of-3 66.4 % (old 88 73.1 %, crop4 56.0 %); point_contains 100 %** (all unchanged except false alarms). Test: `tests/test_crop_eval_train.py::test_object_03_16x9_is_flagged_with_the_subject_click_map`. The Pareto line "0 silent -> 43.1 % / above the cap" above is superseded by this point.

**Budgets** (`benchmark.py --crop`, machine loaded: load average 47-155 during the run): suggest warm p50 / p95 23 / 28 ms, `crop detect` 4.1 img/s (under load; the k-means adds ~1 ms per image), RSS +273 MB first cycle / +328 MB worst, whole-process peak 1687 MB.

**Next:** held-out #5 by a NEW independent labeller under the protocol above (one click per must subject, no scene-region musts), scored once with an updated scorer (per-subject click map, fresh == cached), then independent review #14.

## 19. Held-out #5 (scored once, 2026-12-10)

Set `tests/fixtures/crop5`: 48 CC0 Wikimedia Commons photos (symmetric 9, horizon 8, animal 8, group 7, action 7, object 9), a new independent labeller under the section-B protocol of docs/12_CROP_FIX4_PLAN.md (statue = figure + plinth, one click per must subject, no scene-region musts; 2 pure-scene images). No source shared with any earlier set (checked by Commons file name and image sha). Labels sha `e6079a8c...`, clicks sha `44cf7a15...`. Scored once with the frozen harness v3 by `scripts/score_crop_heldout5.py` (subject click map, 76 clicks applied, 0 unmatched); result `tests/fixtures/crop5_heldout_result.json`. Code = T31 (b2c7b6a). Deviation: only 5 object-category images have a 3-35 % object (the labeller counted 26 images with any 3-35 % must subject); the point split has 17 point subjects.

| metric | held-out #5 | target | held-out #4 |
|---|---|---|---|
| containment (flagged counts) | 98.1 % (raw 93.3 %) | >= 99 % | 94.5 % |
| no_cut_without_warning | **88.2 % (11 unwarned cut pairs / 93)** | 100 % | 85.6 % |
| silent must-keep misses (top-1) | 6 / 312 feasible | 0 | 13 |
| stranger cut rate | 10.0 % (60 pairs) | <= 10 % | 0 % |
| best-of-3 | 67.7 % (65/96) | >= 70 % | 57.1 % |
| ref_gap / contain_gain | +0.030 / +12.2 pts | > 0 / >= +5 | +0.040 / +9.4 |
| faces cut, click | 0, 100 % | 0, 100 % | same |
| point_contains | 98.8 % | >= 95 % | 93.0 % |
| point region / IoU >= 0.5 | 58.3 % / 41.7 % | quality targets | 41.2 / 29.4 % |
| false-alarm rate | 30.2 % (88/291) | 25 % line (45 % cap) | 40.6 % |

Silent misses: animal_03 4:5 (animal 20 % of frame), animal_07 1:1 (animal 49 %), group_05 5:4 + 16:9 (must person 10 %, 4 non-must people around), object_02 4:5 (object 13 %), object_06 3:2 (object 38 %). (Containment, verdict PASS by the harness's flagged-counts rule, is no longer below target; the harness verdict for containment is True.) **STOP RULE hit again (silent cuts on a fresh set). No code changed; the user decides. Set #5 is BURNED.**
