# Denoise quality (T27, natural look)

Reproduce: `uv run python scripts/denoise_quality.py --tag after --out docs/denoise_quality_after.json`
(the "before" numbers come from the same script run on the commit before T27;
`docs/denoise_quality_before.json`). Dev tool, no extra dependency. Blind A/B helper:
`scripts/denoise_ab.py` (see its docstring; output goes to a `shotsieve_ab` folder in the system
temp directory, choices in `choices.jsonl`).

## Method
A synthetic linear-light chart (slanted edge at 5 degrees, dead-leaves texture, a flat patch, a
smooth gradient, coloured dead leaves; camera blur 0.8 px) is turned into an RGGB mosaic, given
Poisson-Gaussian noise (about ISO 6400 on a small sensor, measured sigma 4.6 in 8-bit levels) and run
through the real RawNIND network. "Off" is the noisy base picture (edge-aware demosaic). Metrics:
slanted-edge MTF50 (cycles/px, 0.25 px oversampling, known edge line); dead-leaves texture MTF
(|cross spectrum with the clean scene| / clean power) in four bands of cycles/px (0.03-0.08, 0.08-0.16,
0.16-0.28, 0.28-0.45); noise on the flat patch (residual std in levels and the high / low frequency
power ratio of its spectrum); posterization of the colour path alone (share of output codes missing
on a gradient pushed through a contrast tone curve); acutance (mean luma gradient, relative to Off);
correlation of the colour of the coloured texture with the clean scene. Real part: the two CC0 raw
fixtures (a Pentax K-x at ISO 2000, a Panasonic LX1 at ISO 100), 1400 px crops through the app's own
functions, acutance relative to the blend base and the std of the flattest 96 px block.

## Synthetic chart (sigma 4.6)
| picture | MTF50 | texture MTF by band | flat-patch std | HF/LF noise | acutance | colour corr. |
|---|---|---|---|---|---|---|
| Off (noisy) | 0.173 | 0.99 / 0.94 / 0.85 / 1.36 | 4.29 | 0.22 | 1.00 | 0.92 |
| old Low | 0.168 | 0.99 / 0.93 / 0.72 / 0.87 | 2.73 | 0.19 | 0.81 | 0.96 |
| old Medium | 0.166 | 0.99 / 0.93 / 0.65 / 0.59 | 1.84 | 0.16 | 0.71 | 0.95 |
| old High | 0.165 | 0.99 / 0.93 / 0.61 / 0.44 | 1.31 | 0.13 | 0.65 | 0.95 |
| new Amount 30 | 0.173 | 0.99 / 0.95 / 0.80 / 1.14 | 3.34 | 0.30 | 0.89 | 0.96 |
| **new Amount 50 (default)** | 0.174 | 1.00 / 0.96 / 0.78 / 1.00 | 2.82 | 0.37 | 0.83 | 0.96 |
| new Amount 75 | 0.179 | 1.00 / 0.98 / 0.76 / 0.84 | 2.21 | 0.50 | 0.77 | 0.96 |
| new Amount 100 | 0.179 | 1.01 / 0.99 / 0.74 / 0.69 | 1.64 | 0.69 | 0.71 | 0.96 |
| new Amount 100, Detail 0 | 0.173 | 1.01 / 0.99 / 0.65 / 0.44 | 0.84 | 0.05 | 0.61 | 0.96 |
| network output alone | 0.160 | 0.99 / 0.92 / 0.56 / 0.32 | 0.81 | 0.04 | 0.59 | 0.95 |

Reading: the edge MTF50 stays at the camera view's (0.173) at the default (the sharpening gives back
what the denoiser takes), the fine-texture bands keep 0.78-1.0 instead of 0.59 / 0.44, and the
residual noise keeps a grain-like spectrum (HF/LF 0.37 against 0.05 for the plain network output, which
is the "filtered" signature: all fine structure removed). Amount 100 with Detail 0 reproduces the
plain network.

## Colour path (posterization)
Gradient through a contrast curve: share of output codes that never occur, before 29.9 %, after 0 %
(RMS error to the float result 0.52 -> 0.46 levels). Real fixtures: no histogram gaps before or after
(the demosaic noise fills the codes; the fix matters once the noise is gone).

## Real raws (acutance relative to the blend base / std of the flattest block)
| file | base | old Medium | old High | new 50 | new 100 |
|---|---|---|---|---|---|
| Panasonic LX1 ISO 100 (sigma 1.6) | 1.00 / 6.5 | 0.88 / 6.4 | 0.85 / 6.4 | 0.98 / 6.5 | 0.97 / 6.5 |
| Pentax K-x ISO 2000 (sigma 4.0) | 1.00 / 6.4 | 0.57 / 5.2 | 0.47 / 5.0 | 0.73 / 5.5 | 0.50 / 4.9 |

Low ISO is now almost untouched (near-off zone); at ISO 2000 the default keeps 73 % of the base's
acutance and removes about 13 % of the flat-block noise (the old Medium kept 57 % and removed 18 %),
Amount 100 is the strongest setting. (Before-numbers use the noise level measured on the blend base,
as the new code does; the old app measured it on the camera-processed view, which made it weaker.)

## Budgets (24 MP Bayer RAW, M-series Mac, one image, cold model)
| step | before | after |
|---|---|---|
| render of the whole image | 2.1 s (with scene load) | 1.9 s + base 1.8 s (with scene load, base first) |
| base (libraw) | 1.0 s | in the line above |
| blend (Amount 50) | 0.36 s | 0.57 s |
| region warm (1.2 MP) | 0.10 s | 0.09-0.11 s |
| peak RSS of the process | 1167 MB | 1262-1268 MB |

The new total is about 4.2 s against 3.5 s (the float colour path, the interpolation tables, the
sharpening). Peak RSS stays under the 1.3 GB budget only because the base is rendered first and keeps
libraw's 8-bit output (libraw 16-bit output measured 1411 MB).

## Not measured / open
Large NAFNet tiles (no seam or tone shift showed in the existing seam tests), a noise-level input
for the networks, blending in linear light. The blind A/B (`scripts/denoise_ab.py`) is for the user's
own judgement; no preference data is recorded here.
