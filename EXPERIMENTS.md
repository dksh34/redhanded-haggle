# Experiment log

Local validation uses 110 videos from the public metadata with 512-d CLIP
embeddings and a fixed person-grouped 5-fold split (83 people, 60 positive
videos). Scores are duration-overlap F1 on the simple threshold decoder with
3-second smoothing, threshold 0.10, and minimum length 2 unless noted.

## CLIP model variants (predict.py)

| Change | Fixed F1 | Threshold 0.09 F1 | Decision |
|---|---:|---:|---|
| Previous config c16/e250/mc50/reg5 | 0.5485 | 0.5799 | baseline |
| c12/e180/mc20/reg10, 3 seeds | 0.5864 | 0.6037 | kept |
| Soft fractional targets (cross-entropy) | 0.5609 | 0.5987 | rejected |
| Hard-negative sample weights (gain 2 / 5) | 0.5831 / 0.5670 | 0.6013 / 0.6007 | rejected |
| Balanced class weights | 0.5837 | 0.5640 | rejected |
| Extra multi-resolution features | 0.5585 | 0.5731 | rejected |
| PCA components 8 / 10 / 12 / 16 / 24 / 32 | .5635 / .5666 / **.5864** / .5645 / .5519 / .5181 | .5807 / .5940 / **.6037** / .5790 / .5800 / .5725 | 12 kept |

Final CLIP model now refits the PCA basis and all three boosters on every
available training video after the held-person F1 estimate. The old path held
out 20% of people permanently.

## Decoder post-processing (110-video local validation)

Person-grouped 60-video tuning split / 50-video untouched report split:

- Current settings (threshold 0.10, min length 2, smoothing 3): tune 0.5769,
  report 0.6040.
- Best parameter combination found on the tuning split (alpha 0.12, threshold
  0.09, min length 3, pad 0.25 s): tune 0.6315, report 0.5921.
- No searched combination beat the current settings on the untouched report
  split, so the deployed decoder settings stay unchanged.

## Audit fixes

- `train.py`: preserved fractional duration (`min(original, steps)` instead of
  overwriting it with `steps`), used it for truth segments and summaries.
- `engine/color_light.py`: static pauses now use raw, uncentred motion.
- `train.py`: vision calibration is fitted on held-out people; nested
  person-grouped meta validation is implemented (inner-only base OOF).
- `extract_features.py`: emits fractional overlap targets (`label_fraction`)
  alongside binary labels; neural training uses the fractional targets when
  present.
- `handy_mechanics`: decoder tuning now evaluates the deployed simple threshold
  decoder on a tuning split and reports on an untouched person split.

### Static-pause correction and retraining check

On the 110-video local validation set (in-sample for the final base models),
recomputing `static_pause` from raw motion while keeping the old base/Handy
artifacts moved gated F1 from 0.4893 to 0.4763.

A full base + HandyMechanics retrain on the corrected cache (with held-out
calibration and fractional neural targets) was also run in a temporary copy:

- Base OOF competition F1 (old grid): 0.4481, versus 0.4511 for the saved
  model on the same 2,952 videos.
- HandyMechanics simple-decoder tuning changed the probability calibration
  scale and chose threshold 0.20 instead of 0.10 on the vision-included OOF
  path; the deployed frames-only path needed a different threshold.
- The retrained artifacts were rejected because they did not improve the
  out-of-fold score and they changed the calibrated threshold scale. The
  previous saved artifacts are kept.

The code fixes (duration, static pauses, held-out calibration, nested validation,
fractional targets, decoder-matched tuning and separate no-vision decoder
parameters) remain in the source for future retrains.

### Video categories

All 6,060 metadata videos were categorized by slacking duration share:

- good: 4,987 videos (`segments` empty)
- good_half_bad: 950 videos (0 < slack share <= 50%)
- bad: 123 videos (slack share > 50%)

For the 3,000 extracted videos: good 2,189, good_half_bad 723, bad 88.

A 3-class LightGBM model over per-video summary and quantile features
(person-grouped 5-fold CV, 2,952 videos):

- Best grouped CV accuracy: 0.7353 at 1150 trees.
- Grouped CV accuracy at the tree count whose training accuracy is 0.9127:
  0.6833.
- The 90-94% target was met on training accuracy only. Grouped CV stayed near
  74%, because good and good_half_bad videos overlap strongly in the summary
  features.

### Category model merged into the temporal predictor

The newly trained category model is now used as a soft negative gate in
`predict.py`. For each video, the temporal probability curve is multiplied by
`(1 - p_good)^2` before decoding. The saved temporal model weights and the
decoder threshold (0.10) are unchanged.

Evaluation on the 2,915 cached videos with person-grouped 5-fold OOF temporal
curves and person-grouped 5-fold OOF category probabilities (category OOF
accuracy 0.6995). The 20% person report split is the same split used by the
decoder tuning code:

| Strategy | Tune F1 | Report F1 | All-videos F1 |
|---|---:|---:|---:|
| Saved temporal model only | 0.4213 | 0.3164 | 0.4078 |
| Hard gate when p_good >= 0.3 | 0.4474 | 0.3733 | - |
| Curve * (1 - p_good) | 0.4577 | 0.3798 | - |
| Curve * (1 - p_good)^2 (kept) | 0.4653 | 0.3997 | 0.4573 |

The soft gate improves both the tune and report person splits. `predict.py`
skips the merge when `category_model.txt`, `category_meta.json`, or frame
features are missing. It never imports torch and uses no network.

Hidden test result: the merged soft gate scored 0.6663 F1, down from 0.6862
for the saved temporal model alone. The gate was removed from `predict.py` to
restore the previous best model. The category table, script, and model files
stay in the repo, but inference does not load them.

| Model | Hidden F1 |
|---|---:|
| Saved temporal model (kept) | 0.6862 |
| Saved temporal + category soft gate | 0.6663 |
