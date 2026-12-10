# 13. Universal Embedder (EmbeddingGemma 2) A/B against SigLIP2 (T32 plan, advisor, 2026-12-10)

Scope: natural-language search only (`models/text_image.py`, `pipeline/indexer.py`, `pipeline/search.py`, `pipeline/cache.py`
embedding tables, `models/registry.py`, scripts, tests, docs). The cull path (`ImageEmbedder` DINOv2, decisions, grouping) is
not touched: cull >= 23.7 img/s must not move. SigLIP2 stays the default until the A/B below is won **and** the user approves the switch.
Probes for this plan: `data/tmp/advisor_emb/probe_io.py`, `probe_speed.py`, `probe_split.py`, `probe_siglip_ref.py`
(downloaded files under `data/tmp/advisor_emb/dl/`, not committed).

## A. What search does today (read from the code)

- **Model:** SigLIP2-B/16 224 (`google/siglip2-base-patch16-224`, Apache-2.0, onnx-community conversion). Vision fp32 371.8 MB
  (int8 vision failed the gate: top-20 overlap 0.365, cos 0.833), text int8 283.4 MB (lazy, query only), tokenizer 34.4 MB
  = 689.6 MB against a 720 MB budget (docs/02_MODELS.md).
- **Index:** `pipeline/indexer.py`, one low-priority daemon thread per shoot, pauses during a cull and releases its sessions
  (`_release_models`), resumable by fingerprint. Cached preview <= 1280 -> 224 squash, ORT CPU 4 threads, bs 8. Stored as
  `embeddings(kind='siglip2', dim=768)` + `vec_siglip` vec0 (cosine), numpy fallback. `meta.siglip_variant` clears the index
  when the tower changes.
- **Query:** `pipeline/search.py`: filters (`person:`, `jersey:`, `is:`, `camera:`), rest -> SigLIP2 text -> cosine kNN, keep
  `cos >= top1 - 0.08` (`SCORE_MARGIN`).
- **Second consumer:** `pipeline/shotlist.py` (T17) uses the same embeddings with **frozen raw-SigLIP2 cosine thresholds**
  `TAU = 0.0946`, `TAU_HI = 0.1106` (`scripts/fit_shotlist.py`). Any other embedding space breaks these numbers.
- **Measured:** index 8.8-8.9 img/s (budget >= 5), query 33 ms warm / 0.65 s cold (< 300 ms warm), recall@10 = 1.00 on
  `tests/fixtures/search_queries.json`, whole-process peak RSS <= 3 GB (2497 MB last review).
- **Weakness of the current eval:** `search_queries.json` is 30 queries over 13 subjects x 5 synthetic variants
  (`tests/test_search_real.py`). It is saturated (1.00): it cannot tell two good models apart. The A/B needs a new set (section E).

## B. What the "Universal Embedder" is (sources checked 2026-12-10)

| Fact | Value | Source |
|---|---|---|
| Name | **Universal Embedder** = a Google AI Edge **MediaPipe Tasks** component (retrieval), runs the **EmbeddingGemma 2** model as a `.litertlm` file (LiteRT-LM runtime) | [AI Edge blog, 2026-10-06](https://developers.googleblog.com/en/google-ai-edge-with-embeddinggemma-2/), [MediaPipe Universal Embedder](https://developers.google.com/edge/mediapipe/solutions/retrieval/universal_embedder) |
| Modalities | **Multimodal**: text (incl. code), images, video, audio in **one shared 768-d space**; text and image vectors are compared directly by cosine | [HF model card google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2), [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2/) |
| Size | 740M total = text 270M (130M backbone + 140M embedding table) + vision encoder 170M + audio 300M; modules are optional: **text+image = 440M** | HF model card |
| Output | 768-d, L2-normalised, Matryoshka 512/256/128 (re-normalise after truncation; 128-d degrades multimodal quality a lot) | HF model card |
| Image path | ViT (patch 16, 16 layers) -> 3x3 spatial pool to a **soft-token budget** (70 / 140 / **280 default** / 560 / 1120) -> interleaved into the bidirectional Gemma backbone (24 layers, width 512) -> mean pool -> 768 | [tech report arXiv 2610.37364](https://arxiv.org/html/2610.37364), `processor_config.json` |
| Prompts | text query `task: search result \| query: {q}`; images take **no** prefix | HF model card |
| Precision | **no float16** (NaN or silently wrong embeddings); bf16 / fp32 / quantized | HF model card |
| Quality claims | MMEB-v2 image retrieval 65.8; MIEB-lite multilingual retrieval 65.4 vs SigLIP-SO400M 35.4 (vendor numbers, not text-to-photo recall on our kind of photos; no COCO/Flickr numbers published). Image quality saturates at 280 tokens (55.15 Hit@1 ablation) and drops at 70 (50.90) | tech report Tables 5, 8, 9 |
| Vendor speed | 37.3 ms/image (26.9 img/s) on a **MacBook M5 Pro GPU** at 70 vision tokens (LiteRT) | AI Edge blog |
| Weights | `google/embeddinggemma-2` sha `f9972ac22e696a105c482202646979e33e4b5a1e` (safetensors bf16, not gated) | HF API |
| ONNX | `onnx-community/embeddinggemma-2-ONNX` sha `daa72c51243991dfcaf9f9137d2c573d8f7790c0` (2026-10-06, not gated, apache-2.0 metadata). Split: `vision_encoder*.onnx` + `model*.onnx` (backbone, takes `input_ids`, `attention_mask`, `image_features[N,512]`, `video_features`, `audio_features` -> `sentence_embedding[B,768]`) | HF API, `probe_io.py` |
| LiteRT | `litert-community/embeddinggemma-2-740m-litert-lm` (`.litertlm`, int4/int8 QAT); MediaPipe Python (`pip install mediapipe`) lists the task; macOS desktop GPU is not documented | AI Edge blog, MediaPipe page |

ONNX file sizes (bytes, from the HF tree): vision fp32 671.0 MB, q8 (`_quantized`, MatMulNBits) 195.2 MB, q4 109.0 MB;
backbone fp32 1084.2 MB, q8 313.7 MB, q4 174.0 MB; `tokenizer.json` 32.2 MB. fp16 / q4f16 variants are excluded (fp16 warning).
The card claims q8 worst-case cosine 0.9997 to fp32 and q4 0.975; **we measure this ourselves** (SigLIP2 int8 also looked fine on paper and failed).

**Answer to "text-only or multimodal?":** EmbeddingGemma **1** (308M, 2025) was text-only. EmbeddingGemma **2** (the model behind
the Universal Embedder) is multimodal: one image tower + one text tower in a shared space, so it **can** replace SigLIP2 for
text-to-photo search directly. No captioning step is needed.

## C. Licence verdict

- `google/embeddinggemma-2` model card metadata: **apache-2.0**; the card's licence link goes to the "Gemma 4 license" page
  ([gemma.ai/resources/apache-2](https://gemma.ai/resources/apache-2/)), which is the **plain Apache License 2.0 text**. The
  Gemma Terms of Use (last modified 2026-04-01, [gemma.ai/resources/terms](https://gemma.ai/resources/terms/)) say "For Gemma 4
  terms, see the Gemma 4 license", so the older Gemma ToU (with its incorporated Prohibited Use Policy and remote-restriction
  clause) does **not** govern this model. The MediaPipe page and the ONNX repo also say Apache 2.0.
- One extra line on the model card: "Deployments must adhere to the Gemma Prohibited Use Policy." This is **not** a condition
  in the Apache-2.0 text. Treat it as Google's stated policy: photo search does not touch it; list it in the notice; do not
  try to enforce it on users.
- **Verdict: compatible** with our Apache-2.0 app and with shipping the weights inside the `.dmg`, same posture as SigLIP2.
- **What redistribution requires (Apache-2.0 section 4):** (a) ship a copy of the Apache-2.0 licence with the weights
  (THIRD_PARTY_NOTICES.md via `scripts/gen_third_party.py`, plus `LICENSE` text in the bundle); (b) keep copyright /
  attribution notices: "EmbeddingGemma 2, Google DeepMind; ONNX conversion by onnx-community" with both repo URLs and pinned
  shas; (c) the upstream repo has **no NOTICE file**, so there is no NOTICE text to carry over (re-check at the pinned sha);
  (d) if we change any file (our own quantisation, graph surgery, a trimmed tokenizer), mark it as modified by us in the notice.
  Not legal advice; the user signs off (USER DECISION 4).
- Alternatives named in section G have **different** licences; each must be checked from its own LICENSE + weight card before any download.

## D. Fit with our search: measured probe (indicative, not a gate)

`probe_speed.py` / `probe_split.py`: q8 vision + q8 backbone, ORT 1.31.1 CPU EP, 4 threads, arena off, batch 1, dummy pixels,
M1 Pro **under load (load average 31-49)**. SigLIP2 fp32 bs 8 on the same loaded machine: **7.43 img/s** (8.9 quiet).

| Arm | vision tokens (patch grid) | ms/img | img/s | peak RSS of the probe process |
|---|---|---|---|---|
| EG2 q8 | 70 (21x30 = 336x480 px) | 1126 (vision 909 + backbone 130) | **0.89** | 563 MB |
| EG2 q8 | 117 of 140 (27x39) | 2055 | 0.49 | 642 MB |
| EG2 q8 | 247 of 280 (39x57) | 4011 | 0.25 | 784 MB |
| EG2 q8 text query (15 tokens) | - | 79 | - | - |

Reading: on the CPU EP the ViT dominates (630-2500 patches, 16 layers, MatMulNBits dequant) and EG2 is **8x (70 tokens) to
30x (280 tokens) slower than SigLIP2**. Even allowing 2-3x for a quiet machine, batching and fp32 vision, the 70-token arm is
about 2-3 img/s, **below the >= 5 img/s index budget**, and the default 280-token arm is < 1 img/s (a 10k shoot = 3-4 h, vs
~20 min today). Text query latency (79 ms) and memory (q8 ~545 MB on disk incl. tokenizer, < 720 MB budget) are fine.
fp32 weights (1.76 GB) break the 720 MB size budget and push RSS towards the 3 GB ceiling.

**Consequence:** quality could well be better (vendor numbers, multilingual), but on our ONNX CPU stack speed is the blocker.
The only route to the vendor's 26.9 img/s is the GPU (LiteRT-LM / MediaPipe GPU delegate, or ORT CoreML EP, which does not
run MatMulNBits). That needs a new runtime dependency and is a USER DECISION (2). The A/B is therefore run in stages: a cheap
**speed gate first**, the labelled quality A/B only if an arm passes it.

## E. A/B design

**Arms** (all 768-d, cosine, same indexer, same preview decode):
- A0 SigLIP2 (shipped: fp32 vision, int8 text).
- B70 / B140 / B280: EG2 ONNX, q8 vision + q8 backbone, 70 / 140 / 280 soft tokens.
- B70-fv: EG2 fp32 vision + q8 backbone at 70 tokens (speed/quality check of the dequant cost; 985 MB, over the size budget, report only).
- B-q4: q4 vision + q4 backbone at the best budget (only if q8 passes quality but not size/speed).
- (optional, USER DECISION 2) L70: LiteRT-LM/MediaPipe `.litertlm` int8 on GPU, 70 tokens.

**Stage 1, speed + fidelity gate (no labels needed):** `scripts/benchmark.py --embedder-gate`. On `data/bench/shoot_300_7`,
quiet machine (load average < 4, the rule from RESUME), index img/s, warm/cold query ms, whole-process peak RSS with the
indexer + a query running, index bytes per image. Fidelity of each quantised arm vs EG2 fp32 (both towers, 300 images x 30
queries): median image cosine >= 0.98 and mean top-20 overlap >= 0.90 (the T10 gate). An arm that fails stage 1 is dropped and
not labelled. If **no EG2 arm** reaches >= 5 img/s, stop and go to USER DECISION 1.

**Stage 2, labelled quality (only for stage-1 survivors):**
- **Corpus:** >= 400 CC0 / public-domain photos (Wikimedia Commons CC0/PD, Unsplash only for photos dated before 2017-06-05,
  the existing rule), <= 1280 px long edge, in `tests/fixtures/search_ab/` with `sources.json` (URL, licence, author, sha256).
  Mix that looks like our users' shoots: weddings / events (~30 %), sports (~20 %), portraits and groups (~15 %), travel /
  landscape / architecture (~15 %), animals / food / objects (~10 %), hard cases (night, motion blur, back-lit, small subjects, ~10 %).
  Include near-duplicate bursts (>= 20 sets of 3) so a query has many partially relevant frames.
- **Queries:** >= 80, written **before** any model is run, by the labeller: 30 % short nouns ("a cake"), 40 % scenes / actions
  ("bride and groom cutting the cake", "goalkeeper diving"), 15 % attributes / composition ("black and white portrait",
  "silhouette at sunset"), 10 % negations / counts / text in image (expected hard; report separately), 5 % non-English
  (report only).
- **Labels:** an **independent labeller** who has not seen the code or either model's results grades every query against
  every image with a pooled shortlist to keep it tractable: the union of the top-30 of each arm **plus** a full pass of the
  labeller's own keyword browse of all images; grades 2 = clearly relevant, 1 = partly, 0 = not. Unseen images count as 0.
  Store `queries.json` + `qrels.json`; write the sha256 of both into `tests/fixtures/search_ab/FROZEN.sha` **before scoring**;
  score **once**. 20 % of the queries are double-labelled by a second person; report Cohen's kappa (target >= 0.6).
- **Metrics (per arm):** nDCG@10 (graded, primary), recall@10 and recall@50 (grade >= 1), MRR, precision of the kept set
  after `SCORE_MARGIN` (margin re-fitted per arm on a 20-query **train split**, scored on the other 60+), per-category
  breakdown; paired bootstrap 95 % CI of the nDCG@10 difference (10k resamples over queries); index img/s, query ms
  (warm/cold), peak RSS, model MB on disk, index MB per 10k images, licence.
- **Shotlist:** report the AUC of item-present vs absent on the T17 train items for each arm. Do not move `TAU` in the A/B.

## F. Acceptance (an EG2 arm wins only if ALL hold)

| Gate | Number |
|---|---|
| Quality | nDCG@10 >= A0 + 0.05 absolute **and** bootstrap CI lower bound > 0; recall@10 >= A0; no category worse than A0 by > 0.05 nDCG@10 |
| Fidelity (quantised arm) | median cos >= 0.98, top-20 overlap >= 0.90 vs EG2 fp32 |
| Index speed | >= 5 img/s on a quiet M1 Pro (CPU EP, or the GPU route if the user allowed it) |
| Query | warm < 300 ms, cold < 2 s |
| Memory | whole-process peak RSS <= 3 GB with cull + indexer paused + a query; indexer increment <= the SigLIP2 one + 150 MB |
| Size | all shipped search files <= 720 MB |
| Cull | >= 23.7 img/s, decisions identical (indexer paused during the cull as today) |
| Licence | Apache-2.0 verified at the pinned sha; notices generated |

If it wins: the user decides the switch (USER DECISION 3). If not: SigLIP2 stays; the EG2 code stays behind the option (or is
removed, USER DECISION 5) and the result is written to 02_MODELS.md.

## G. Honest alternatives (if EG2 fails the speed gate)

1. **Keep SigLIP2** (no change, recommended default).
2. **EG2 on GPU** via LiteRT-LM / MediaPipe Python (new dependency, macOS GPU support undocumented, must be proven offline and
   bundled in the `.app`; re-measure RSS). Only route to the vendor's 26.9 img/s.
3. **EG2 text-only (270M, ~191 MB q-RAM on Pixel per vendor)** as a **second-stage re-ranker of text we already have**: jersey
   OCR numbers, roster names, people names, folder/file names, user tags. Small value: we have no captions, and adding a
   captioner (a VLM) is far over every budget. Not recommended unless the user wants multilingual text-over-metadata search.
4. **Other open image-text models** (A/B with the same harness; licence checked from each LICENSE + weight card first):
   SigLIP2 B/16 at 256/384 px or So400m (Apache-2.0, same family, known ONNX); MobileCLIP / MobileCLIP2 (Apple, check the weight
   licence: it may not be OSI); OpenCLIP / DataComp ViT-B (code MIT, check each weight card); nomic-embed-vision v1.5 (check).
   Exclude any CC-BY-NC weights and any gated / custom-terms weights.

## H. Build steps for the Sonnet builder (in order; tests first in every step; SigLIP2 stays default)

1. **Setting + registry, no behaviour change.** `Settings.search_model = "siglip2"` (values `siglip2 | egemma2`) and
   `Settings.egemma2_tokens = 70`. Registry group `search-eg2` (not in the default install, not in `bundle_models.py` until
   decision 3): `egemma2_vision_q8.onnx(+_data)`, `egemma2_backbone_q8.onnx(+_data)`, `egemma2_tokenizer.json`, URLs pinned to
   onnx-community sha `daa72c51...`, sha256 per file. Tests: default is siglip2; unknown value -> error; the group is opt-in;
   bundle script still drops it.
2. **Preprocessing in numpy (the risky part).** `models/egemma2.py`: Gemma4 image processor equivalent (aspect-preserving
   bicubic resize so the 16 px patch grid is a multiple of 3 and grid/9 <= budget, rescale 1/255, no mean/std, patchify to
   `[1, P, 768]`, `pixel_position_ids [1, P, 2]`), token layout `BOS, BOI, IMG x N, EOI` (ids from config: 2, 255999, 258880,
   258882), query prompt `task: search result | query: {q}`. **Golden test first:** a dev-only script (not shipped, run in a
   throwaway `uvx --with transformers` env) writes reference embeddings for 5 CC0 images + 5 queries from the HF reference
   implementation at the pinned sha into `tests/fixtures/egemma2_golden.npz`; our numpy+ORT path must reach cosine >= 0.999 (fp32
   backbone) / >= 0.98 (q8). No float16 anywhere (test: graphs loaded have no fp16 inputs).
3. **Towers behind the existing interface.** `Egemma2Vision.embed_batch(list[RGB]) -> (N, 768)` and `Egemma2Text.embed(str)
   -> (768,)`, lazy, idle unload, arena off, released on pause (same `_release_models` contract). Tests: shapes, L2 norm,
   "a dog" ranks the dog fixture top-3, "a red car" picks the red car (the T10 model test), pause releases the sessions.
4. **Separate index per model.** `embeddings(kind='egemma2')` + its own vec0 table `vec_egemma2`; never mixed with
   `siglip2`; `meta.search_model` + token budget invalidate only that model's rows. `search()` picks the text tower and table
   from the setting. `SCORE_MARGIN` per model. Shotlist keeps reading `siglip2` only (if SigLIP2 is absent it reports
   "shot list needs the SigLIP2 index"). Tests: switching the setting does not delete the other index; vec0 == numpy top-k for
   egemma2; shotlist unchanged under `search_model=egemma2`.
5. **Stage-1 gate script.** `scripts/benchmark.py --embedder-gate [--arms ...]` (section E stage 1), JSON + markdown into
   `data/benchmark.md`. Run on a quiet machine. **Stop here and report** if no EG2 arm reaches 5 img/s (USER DECISION 1).
6. **Stage-2 harness, frozen before labels.** `tests/search_ab_eval.py` (pooling, nDCG@10, recall@k, MRR, bootstrap,
   margin fit on the train split) with unit tests on toy qrels; write its sha to `FROZEN.sha`. Then the corpus + labeller
   (USER DECISION 6), freeze `queries.json` / `qrels.json` shas, score once, record in 02_MODELS.md + TASKS T32.
7. **Docs + notices.** 02_MODELS.md section "T32 EmbeddingGemma 2 A/B" with the table, `gen_third_party.py` entries (section C
   wording), CHANGELOG. Full suite once, ruff clean, cull bench >= 23.7 img/s, whole-process RSS <= 3 GB. Then independent review.

## I. USER DECISIONS

1. **If EG2 fails the speed gate on CPU** (likely, per section D): (a) stop, keep SigLIP2 (recommended); (b) try the GPU route (2); (c) accept slower indexing for EG2 (state the new budget, e.g. >= 2 img/s, and that a 10k shoot indexes in ~1.5 h).
2. **New runtime dependency** (LiteRT-LM / MediaPipe) for a GPU arm: yes / no. It adds an install, a bundle size and an unknown macOS GPU path.
3. **Switch the default** to EG2 if it wins all gates: yes / no; and whether SigLIP2 then stays installed for the shot list (two indexes, +~545 MB and a second indexing pass) or the shot-list thresholds are re-fitted on EG2 (a T17 re-fit with its own held-out check).
4. **Licence sign-off:** accept Apache-2.0 at the pinned sha + the "Gemma Prohibited Use Policy" note in THIRD_PARTY_NOTICES as sufficient for shipping in the `.dmg`.
5. If EG2 loses: keep the option in the code (unbundled) or remove it.
6. **Labeller** for the stage-2 set (independent, has not seen the code or results) and the corpus size (>= 400 images, >= 80 queries proposed). Also whether to test alternatives from section G in the same run (each adds a licence check and download).
