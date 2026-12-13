# Caught Slacking — Baseline Notes

Cheap per-second visual/temporal baseline for the *Caught Slacking* segment
detection challenge.

## Pipeline

- `extract_features.py` samples a balanced subset from `train.json`, downloads
  each video into `videos/` (skipping existing files), reads one frame per
  second with OpenCV, and caches per-second features in `features_cache.pkl`.
- `train.py` splits by `person` with `GroupShuffleSplit`, trains a balanced
  LightGBM classifier, and searches thresholds `0.30`–`0.80` plus minimum
  segment-length filters.
- `predict.py` loads `model.joblib` once at import, smooths per-second
  probabilities over a centered 3-second window, thresholds, merges runs,
  clamps to duration, and returns `[]` when nothing is detected.

## Run constraints

The workspace had limited free disk, so the full run used videos up to 60
seconds and deleted each source after its features were extracted. Videos are
never committed; `train.json` is ignored as well.
