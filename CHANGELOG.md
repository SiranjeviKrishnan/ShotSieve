# Changelog

## 0.2.0

### Crop (still Beta)
- Crops now import into Lightroom: RAW files get Lightroom crop settings in the XMP sidecar, DNG
  files get a copy with the crop embedded, and JPEG/HEIC files get a cropped pixel copy in
  `shotsieve_edits/` (original untouched, EXIF kept). "Open in Lightroom" sends the copy.
- Better suggestions: AI composition (rule of thirds, horizon, head and lead room) with our own
  small learned re-ranker, plus a personal crop-taste adapter that learns from your Apply / adjust /
  Reject choices (`shotsieve crop-taste`, `--reset` to start over).
- Fewer false "subject may be cut" warnings. Apply crop (Enter) now shows the cropped photo.

### Denoise
- Natural-looking model-based denoise with Amount and Detail sliders in the loupe and compare view:
  RawNIND for Bayer RAW, NAFNet for JPEG and other files.

### Filters and workflow
- Date filter with From / To.
- The Cull button is gone: culling starts when you pick a folder; use File > Re-cull this folder
  (Cmd+Shift+R) to run it again.

### Fixes
- Picking a folder always shows its results instead of an empty grid.
- Static files always revalidate, so a rebuilt app never runs stale cached scripts.

### Known limits
- Crop is still Beta: the false-alarm rate of the "subject may be cut" warning (about 39 % on our
  test set) is still above the 25 % target.
