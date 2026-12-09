# 12. Crop fix after held-out #4 (T31 plan, advisor, 2026-12-09)

Scope: crop only (`pipeline/crop*.py`, `models/patch_features.py`, `models/object_detect.py` read-only, scripts, tests, docs). The cull path is not touched. The frozen harness `tests/crop_eval.py` (sha `d1e88ac4...`) and the frozen label files (`crop*/crop_labels.json`, sha files) are NOT edited. Set #4 is BURNED and is now TRAIN: crop + crop_h + crop2 + crop3 + crop4 minus `animal_07.jpg`, `horizon_02.jpg` (130 images, 1040 pairs).

## A. Diagnosis of the 13 silent pairs (reproduced with `data/tmp/advisor4/probe*.py`)

| image (pairs) | what the label says | what the pipeline sees | why no warning |
|---|---|---|---|
| object_09 1:1, 3:2, 16:9 (3) | 2 musts: triangle sign + text plate under it | YOLOX: `bicycle` + `person` (the pictogram) inside the sign; no sign box | **Scoring-script artefact.** `point_clicks.json` has ONE click per image; `score_crop_heldout4.py` swaps that click into EVERY `point_subject` call, so the 2nd must (the plate) was replaced by a 2nd point on the triangle and never selected. With the click applied only to the must box that contains it: **0 silent** (16:9 becomes infeasible + flagged). |
| object_04 5:4, 3:2, 16:9, 7:5 (4; 1:1 too on a fresh run) | statue + white plinth, box runs to the frame bottom | no detection (COCO has no statue); point region = bronze figure only (y <= 0.667) | Plinth touches the frame bottom, so the border-ring saliency rates it background (s <= 0.3); the halo grows by token similarity to bronze and never enters the stone. Crops end at y 0.74-0.89, inside 0.72-0.88. |
| object_03 16:9 (1) | statue + plinth, y to 0.836 | statue detected as `person` (0.84), plinth not | Crop bottom 0.80-0.81 cuts 3-5 % of the plinth; the halo rows there are > `HALO_OTHER_NEAR` = 4 patches from the selected box, so they do not count. |
| action_01 5:4, 7:5 (2) | player incl. racket arm, x 0.184-1.0 | player box to x 0.821; racket boxed separately as `tennis_racket` (0.87), unselected | The crop cuts the racket; only `unselected_person_cut` fires, which the harness does not count as a cut warning. |
| symmetric_02 3:2, 16:9, 7:5 (3) | "subject" = lake + mountains, 69 % of the frame, touching right and bottom edges | point region 15 % on the cloud reflection; saliency peak = a cloud at the top right | A scene region, not an object: any crop that is not nearly full width cuts it. Label-style question (USER DECISION 1). |

Common cause: **composite subjects** (statue + plinth, player + racket, sign + plate, a whole scene) where the detector, the token-similarity halo and the border saliency each find only one part. Two measurement defects were found as well:
1. the single-click reuse above (3 of 13 pairs);
2. **fresh vs cached detection differ**: the cache stores saliency as float16 (`cache.py`), a fresh `detect_subjects` uses float32, so point regions / halos and therefore warnings can differ between the first and later suggests (object_04 1:1 is silent fresh, flagged cached). The held-out scorer ran fresh; `eval_crop_train.py` runs cached.

Checked and rejected as the main fix: a "salient-region fallback" or "uncovered saliency at a crop edge" trigger. The border-ring saliency is near 0 exactly on the missed parts (plinth at the frame bottom, the lake's right side), so it cannot see them. An open-vocabulary detector would box "statue", not "statue + plinth", and is too slow for the budgets (section E).

## B. USER DECISIONS

**ANSWERED by the user (2026-12-09):** (1) option (b): train-only `label_overrides.json` drops symmetric_02's scene-region must; frozen labels unchanged. (2) Protocol for #5 as written below, **statue = figure + plinth** (attached things count), one click per must subject, no scene-region musts. (3) Segmenter: later, as a separate task (not in T31).

Original options:
1. **symmetric_02 scene-region must.** Options: (a) keep it: the code then needs a "scene subject" rule that warns on almost every crop of a landscape click (false alarms rise sharply); (b) **recommended:** a train-only override file `tests/fixtures/crop4/label_overrides.json` (`{"symmetric_02.jpg": {"subjects": []}}`, reference crops kept), applied by the train eval script only; the frozen label file and its sha stay unchanged; (c) drop symmetric_02 from the silent count and only report it.
2. **Labelling protocol for held-out #5** (before the labeller starts): must boxes only for discrete things (a person, an animal, an object, incl. what is attached: plinth, held racket); no scene-region musts (the composition goes into the reference crops); **one click per must subject** in `point_clicks.json` (`{"img": [{"subject": i, "point_px": [x, y]}, ...]}`). Also decide whether "statue = figure + plinth" is the rule (this plan assumes yes, as #4 labelled it).
3. **New weights:** this plan adds none. If the user wants a segmenter later (MobileSAM / SAM 2.1 / EfficientSAM, Apache-2.0 as far as known, licence to be verified from LICENSE + weight card), that is a separate task with its own budget check (section E).

## C. Steps (in order; tests first in every step)

**Step 0: Integrity and baseline.** `eval_crop_train.py` asserts the harness sha `d1e88ac4...` at start (copy `HARNESS_SHA` from `score_crop_heldout4.py`). Run the old 88 images and check that T30 is reproduced (0 silent, FA 38.0 %, best-of-3 73.1 % in-sample, stranger 7.4 %, point_contains 100 %). If not: stop and report.

**Step 1: Extend `scripts/eval_crop_train.py` to crop4.**
- `sets()`: add tag `crop4` (`FIX/"crop4"`, labels minus `EXCLUDED`; import `EXCLUDED` from `score_crop_heldout4.py`, do not copy it). Apply `label_overrides.json` only if it exists and only for crop4 (USER DECISION 1); print which overrides were applied.
- Default `--sets crop,crop_h,crop2,crop3,crop4`; add `--old-only` (= the 4 old sets) for the "do not hurt" checks.
- Clicks: a dict `CLICKS = {"crop3": ..., "crop4": ...}` from the two `point_clicks.json` files (accept both the current one-click format and the per-subject format of decision 2). New `--click-map subject|legacy`, default `subject`:
  - `subject`: monkeypatch `ce.click_point` (the harness file stays unchanged) so that, for the smallest MUST box that contains the labeller click, the click returns the labeller point; every other box keeps the harness point; the `point_subject` swap is removed.
  - `legacy`: today's behaviour (swap every point call), to reproduce the held-out #4 numbers.
- The current image name is needed inside the patched `click_point`: wrap `ce.Env.select` / `ce.evaluate` per image (a module-level "current image" set by a wrapper around `Env.subjects`).
- Update `scripts/dump_crop_pairs.py`, `scripts/fit_crop_flags.py` and `scripts/fit_crop_rerank.py` so they use the same `build()` / click map (crop4 included).
- Tests first, `tests/test_crop_eval_train.py`: crop4 gives 42 images (the 2 excluded are absent); the click map returns the labeller point for the containing must and the harness point for the others (object_09-shaped synthetic labels: 2 musts, click in the first); the legacy mode is unchanged; the sha check fails on a changed file (tmp copy).
- Report crop4 in both click modes. `legacy` + fresh detection must give the 13 silent pairs of `crop4_heldout_result.json` (sanity check); `subject` mode should give 10 (object_09 cleared).

**Step 2: Fresh == cached detection.** In `crop.detect_subjects` (fresh branch), round the saliency through float16 (`sal.astype(np.float16).astype(np.float32)`) BEFORE peak / extents / point regions use it, so the first suggest equals every later one. Bump `CROP_DET_VERSION`. Test first (`tests/test_crop.py`): the same image detected fresh and then from the cache gives identical `SubjectSet` (subjects, halos, peak) and identical `point_subject` and `run_suggest` output. Re-baseline all sets with `CROP_EVAL_FRESH=1`.

**Step 3: USER DECISION 1 gate.** Apply the answer (override file or not), then re-baseline.

**Step 4: Attached detected object (action_01).** In `crop_score.Scene.__post_init__`, next to `enclosing`: an unselected `object`/`animal` detection is ATTACHED to a selected person/animal when the boxes overlap (intersection >= `ATTACH_MIN` = 5 % of the object's area, or a gap <= 1 patch) and the object is not itself mostly inside another selected box. Start with all COCO objects; if false alarms rise, restrict to a held/ridden list (`tennis_racket baseball_bat baseball_glove sports_ball frisbee skis snowboard skateboard surfboard kite umbrella bicycle motorcycle horse`). A crop that leaves the attached box (grown by `ENCLOSE_PAD`) less than `ATTACH_IN` = 90 % inside adds `subject_may_be_cut`. Warning only: no soft term and no hard constraint in this step (the crop choice is unchanged, so best-of-3 / stranger / containment cannot move). Tests first (`tests/test_crop_score.py`): person + overlapping racket, crop cuts the racket -> flag; crop holds it -> no flag; distant object -> no flag; candidate order identical with the rule on and off.

**Step 5: Attached part segments (APS: object_04, object_03, sign + plate).** No new weights, DINOv2 tokens only.
- Detection time (`patch_features.segments(tokens)`): seeded k-means (reuse `_kmeans`) of the patch tokens, K = 6 to start, then 4-connected components per cluster, giving a `uint8` segment map (gh x gw, about 700 bytes, packed into the subjects JSON; this is the `CROP_DET_VERSION` bump of step 2). A segment is BACKGROUND when it touches >= 3 frame sides or covers > `APS_BG_AREA` = 30 % of the frame (sky, water, ground). Probe: on object_04 the plinth is a clean segment directly under the statue (13 % of the frame, touches 2 sides); on object_03 the plinth is one segment under the statue; on symmetric_02 the lake segments touch 3 sides, i.e. background.
- Suggest time: for every selected `object` / `point` subject (persons, faces and user boxes are excluded; animals are tried as a flag in the fit), the ATTACHED segments are the non-background segments that touch the selected box / extent within `APS_GAP` = 1 patch along >= `APS_CONTACT` = 2 patches, and are not inside another unselected detection. A crop that leaves >= `APS_MIN_OUT` patches (start at max(4, 5 % of the segment)) of an attached segment outside adds `subject_may_be_cut`. The frame edge is never a cut. Warning only, as in step 4.
- Instead of K-means on the 384-d tokens you may try the stored 16-d `ztokens` (no extra cost at detection time); keep whichever has fewer false alarms at 0 silent.
- Tests first (`tests/test_patch_features.py`, `tests/test_crop_score.py`): synthetic token grid (sky / statue / plinth block below / far tree): the plinth is attached, the sky is background, the tree is not attached; a crop cutting the plinth by 1 row is flagged, a crop holding it is not; the segment map is deterministic (two runs are equal); the candidate order is identical with APS on and off.

**Step 6: Fit thresholds, leave-one-image-out.** Add the raw inputs of steps 4 and 5 to `dump_crop_pairs.py`; extend `fit_crop_flags.py` to search `ATTACH_*`, `K`, `APS_*` jointly with the T30 rules (as in T30: the warnings never change the pick, so the search runs on the dump table). Choose the point with 0 silent in-sample AND 0 silent in leave-one-image-out over all 130 images and the lowest false-alarm rate. This includes the 2 known T30 leave-one-out silent pairs (crop2 animal_04). If no point reaches 0/0 within the false-alarm cap: STOP, report the Pareto table and do not loosen the cap.

**Step 7 (optional, gated): best-of-3.** Refit the ridge re-ranker (`fit_crop_rerank.py`) with the crop4 references (84 more cases, LOO over images); re-check `hthirds` on crop4 (section 15.2 named it the first to drop). Keep a change only if the old-88 LOO best-of-3 is >= 71.5 % and the old-88 stranger rate is <= 7.4 %; report crop4 LOO best-of-3 (it was 57.1 % held-out).

**Step 8: Budgets and the full suite.** `scripts/benchmark.py --crop` on a quiet machine: crop suggest warm p95 <= 40 ms (T30: 28 ms; hard line 100 ms), crop detect >= 5 img/s (the extra k-means costs <= 10 ms per image), RSS unchanged within 50 MB. Then the full pytest suite once, and ruff.

**Step 9: Docs.** `docs/11_CROP.md` section 18 (the tables below, per set and ALL, both click modes for crop4), `docs/TASKS.md` T31, the #5 labelling protocol (decision 2), and a `score_crop_heldout5.py` built from the #4 scorer with the per-subject click map and the step-2 parity. Then STOP: held-out #5 by a new independent labeller, scored once, then review #14.

## D. Acceptance numbers (harness v3 unchanged, `--click-map subject`, fresh-equivalent detection)

| metric | all train (130 img) | old 88 images | crop4 (42) |
|---|---|---|---|
| silent pairs, in-sample | **0** | 0 | 0 |
| silent pairs, leave-one-image-out (thresholds refitted without the image) | **0** | 0 | 0 |
| containment (flagged counts) | >= 0.99 | 1.000 | >= 0.99 |
| no_cut_without_warning | 1.000 | 1.000 | 1.000 |
| faces cut | 0 | 0 | 0 |
| stranger cut rate (top-1) | <= 10 % | <= 7.4 % (T30) | report |
| best-of-3 | report | >= 73.1 % in-sample / >= 71.5 % LOO (not lower) | report (aim >= 65 %) |
| point_contains_rate | >= 97 % | 100 % | >= 95 % |
| **false-alarm rate (cap)** | **<= 45 %** (USER DECISION 2026-12-09, raised from 42 %: zero silent first; missing a cut is worse than an extra warning) | **<= 41 %** (T30 38.0 %; at most +3 points; reached 40.8 %) | report (was 40.6 %) |
| crop suggest warm p95 | <= 40 ms | | |

Always report false alarms split by rule (halo / peak / enclosing / attached object / APS) and list each new false-alarm pair. `--click-map legacy` numbers are reported next to these, not gated.

## E. Models and licences (no new weights in this plan)
- YOLOX-s (Apache-2.0, COCO-80): no statue / monument / sign class except `stop_sign`. DINOv2-small (Apache-2.0) is already used for saliency and points, crop-only session.
- Open-vocabulary detectors: OWL-ViT / OWLv2 (Apache-2.0 code and weights as far as known) and Grounding DINO (Apache-2.0) are 150-170 M parameters, about 100-300 ms per image on the CPU. That fits neither crop detect (>= 5 img/s) nor suggest. YOLO-World (GPL-3.0) and Ultralytics YOLOv8/11 (AGPL-3.0) are excluded by licence. They would also box "statue", not "statue + plinth".
- Click segmenters: SAM / SAM 2.1, MobileSAM, EfficientSAM (Apache-2.0 as far as known; EdgeSAM is S-Lab non-commercial, excluded). Possible later as a `point_region` backend (the docstring already allows it), encoder run lazily on the first click only. Its output (2-4 MB per image) is not cached. USER DECISION 3, licence verified from the repo LICENSE and the weight card before any download.
