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

The 0.6663 run also used the raw-motion `static_pause` change, while the saved
model and cache used centred motion. `engine/color_light.py` was restored to
the centred-motion definition before the next retrain.

### Full-data aligned retrain and category gate v2

Features and 1024-d embeddings were extracted for all 6,060 metadata videos.
The temporal split uses 6,009 videos from 420 people (the remaining videos have
too few steps). The category model uses 663 features (summary, quantiles, and
43 motion-shape features), 3 seeded balanced LightGBM boosters, 450 trees
chosen by grouped-CV macro F1, and a Platt calibrator for `p_good`.

Category model, 10 reference videos per category held out (6,030 train videos):

- Grouped 5-fold CV: accuracy 0.7839, macro F1 0.5138, logloss 0.5182.
- Held-out reference 30 videos: accuracy 0.5667, macro F1 0.5548.
- Calibrator: slope 0.5601, intercept 0.9562.

Temporal and HandyMechanics training used `--zero-vision` to match hidden
inference, where the 512-d CLIP vectors are ignored by the 1024-d base path.
The 5-fold person-grouped base OOF `competition_f1` was 0.4452 (10 engines,
gate 0.45). HandyMechanics simple-decoder tuning selected gate 0.05 for the
no-vision path.

Local estimate from 5,968 person-grouped OOF videos (category OOF covers 5,939
of them; calibrated `p_good`; gate threshold 0.05):

| Strategy | All F1 | Positive-only F1 | Tune F1 | Report F1 |
|---|---:|---:|---:|---:|
| New aligned temporal + Handy, no category gate | 0.4240 | 0.5094 | 0.4332 | 0.3460 |
| Soft gate gamma 0.75, floor 0.00 | 0.4623 | 0.4944 | 0.4664 | 0.4233 |
| Soft gate gamma 1.50, floor 0.30 (kept) | 0.4654 | 0.4969 | 0.4694 | 0.4282 |
| Soft gate gamma 2.00, floor 0.35 | 0.4643 | 0.4963 | 0.4687 | 0.4240 |

Decoder settings for the kept row: threshold 0.10, min_len 3, smoothing 3.
The no-vision minimum run length changed from 2 to 3, threshold 0.10 and
smoothing 3 stay unchanged. Settings were tuned on the tune split and checked
on the untouched report split. These local estimates exclude the CLIP blend,
which is not available offline; the hidden F1 was not measured here.

The old `category_model.txt` was removed. `predict.py` now loads the three
seeded boosters and reads the merge setting from `category_meta.json`.

| Model | Hidden F1 |
|---|---:|
| Saved temporal model (`fe092bc`) | 0.6862 |
| Full-data aligned retrain + calibrated category gate v2 | not measured locally |

### Full-path simulation and stronger CLIP blend

The deployed hidden path uses 512-d CLIP vectors for the runtime CLIP branch,
while the base 1024-d vision branch stays zeroed. To measure the whole path
(base engines + HandyMechanics + CLIP + category gate + decoder), a 5-fold
person-grouped CLIP simulation was run on the cached 1024-d frame embeddings
(5,968 videos). The simulated CLIP curves are honest out-of-fold predictions
from the same PCA/feature/LightGBM setup as `predict.py`.

| Strategy (category gate gamma 1.50, floor 0.30) | All F1 | Tune F1 | Report F1 |
|---|---:|---:|---:|
| HandyMechanics only | 0.4654 | 0.4694 | 0.4282 |
| HandyMechanics + CLIP blend alpha 0.10 (old range) | 0.4673 | 0.4715 | 0.4286 |
| HandyMechanics + calibrated CLIP alpha 0.40 | 0.4723 | 0.4766 | 0.4319 |
| Per-fold validation calibration and alpha mapping | 0.4720 | 0.4766 | 0.4285 |

The old CLIP alpha range was 0.08-0.14. The full-path check showed the CLIP
curve is useful at a larger weight, and a Platt/isotonic calibrator fitted on
held-person validation curves aligns its scale better with the calibrated
Handy curve. `predict.py` now fits that calibrator on the held-person
validation split and maps the validation F1 to alpha in 0.32-0.48 (default
0.35). The base meta model and binary category variants were also tested
and rejected: the base meta gain was in-sample leakage, and binary good-vs-rest
category models scored below the current 3-class calibrated `p_good`.

An integration test (`test_predict_full_pipeline_with_clip_and_category`) now
runs the complete offline path on a temporary fixture with frames, 512-d test
and train embeddings, CLIP training, category merge, HandyMechanics, and the
prediction CSV schema.

After the CLIP blend weight was raised, the category gate floor was rechecked on
the same full-path simulation. With the calibrated CLIP curve mixed in, a
higher floor keeps more of the CLIP-supported positives:

| Gate (gamma 1.50) | All F1 | Tune F1 | Report F1 |
|---|---:|---:|---:|
| Floor 0.30 | 0.4720 | 0.4766 | 0.4285 |
| Floor 0.40 (kept) | 0.4771 | 0.4820 | 0.4305 |
| Floor 0.50 | 0.4744 | 0.4789 | 0.4323 |

The deployed `category_meta.json` merge floor is now 0.40.

### HandyMechanics meta capacity retrain

The HandyMechanics fold meta boosters were retrained with 700 trees instead of
350, keeping the same fold split, fold components, and calibration. Honest
HandyMechanics CV changed from tune 0.4691 / report 0.4059 to tune 0.4744 /
report 0.4161. On the full-path CLIP simulation (category floor 0.40, decoder
threshold 0.10, minimum length 3), all-video F1 changed from 0.4771 to 0.4790
and tune F1 from 0.4820 to 0.4843. The frames-only decoder settings stay at
threshold 0.10, minimum length 3, smoothing 3. The five `handy_meta_fold*.txt`
boosters, `redhanded_weights.npz`, and `redhanded_meta.json` were updated.

### Logit-space CLIP blend

With the calibrated CLIP curve and 700-tree HandyMechanics meta, blending in
probability space versus logit space was checked on the same 5-fold full-path
simulation (category floor 0.40, decoder 0.10/3/3):

| CLIP blend | All F1 | Tune F1 | Report F1 |
|---|---:|---:|---:|
| Linear, smooth 3 (old) | 0.4799 | 0.4853 | 0.4292 |
| Logit, smooth 3 | 0.4818 | 0.4865 | 0.4378 |
| Logit, smooth 5 (kept) | 0.4827 | 0.4874 | 0.4394 |

`predict.py` now blends the calibrated Handy curve and calibrated CLIP curve
in logit space with a 5-frame CLIP moving average.

### Bidirectional CLIP v2 features and pre-blend category gating

Error analysis on the 5,968-video person-grouped OOF set showed two structural
bottlenecks in the deployed pipeline:

1. The photometric `category_model` soft gate was applied *after* blending with
   the CLIP curve, suppressing semantic CLIP detections on visually static
   slacking videos. Moving `apply_category_scale()` before the logit blend
   (so photometric `p_good` scales only the photometric HandyMechanics curve,
   with floor 0.30) improved both tune and untouched report splits.
2. `_clip_embedding_features()` used backward-only lags and lacked workspace
   start/end anchors, relative time, and video-level embedding trajectory
   summaries. Adding forward lags `(1, 3, 10)` and `fwd - bwd` asymmetry,
   start/end anchor cosine similarity (plus 11-frame mean), relative position,
   and 8 video-level trajectory stats (with `n_estimators=220, min_child_samples=25`)
   substantially improved standalone and blended 5-fold person-grouped OOF F1:

| Configuration (5,968 videos, 5-fold person-grouped OOF) | All F1 | Tune F1 | Report F1 |
|---|---:|---:|---:|
| Standalone CLIP v1 (s5, th=0.18) | 0.4440 | 0.4498 | 0.3941 |
| Standalone CLIP v2 (s5, th=0.20) | 0.4643 | 0.4716 | 0.3992 |
| Standalone CLIP v2 (s9, th=0.18) | 0.4682 | 0.4743 | 0.4138 |
| Deployed baseline (CLIP v1, cat after blend, a=0.40, floor=0.40) | 0.4801 | 0.4845 | 0.4397 |
| CLIP v1 + cat before blend (a=0.50, floor=0.30) | 0.4837 | 0.4882 | 0.4413 |
| CLIP v2 + cat before blend (a=0.50, floor=0.30, hidden 0.7060) | 0.4878 | 0.4920 | 0.4496 |
| **CLIP v2 + cat after blend (a=0.45, floor=0.40, hidden 0.7169, kept)** | **0.4870** | **0.4915** | **0.4463** |

Server ablation (`9482103` = `0.7061`, `a921b31` = `0.7060`): moving the
photometric category gate before the CLIP blend increased negative-video false
positives by +30.5% (`1386s -> 1809s`), cancelling the `CLIP v2` gain on the
hidden test set. Restoring `apply_category_scale()` after the CLIP blend
(`floor=0.40`, `_CLIP_ALPHA` in `0.32-0.48`) while keeping `CLIP v2` strictly
dominates `9482103` across ALL (`0.4870`), TUNE (`0.4915`), REPORT (`0.4463`),
POS (`0.5154`), HIGH (`0.7159`), and negative-video FP (`1340s` vs `1386s`).
Adding `XGBClassifier` (`tree_method="hist"`) alongside LightGBM in CLIP v2
scored lower (`0.4858` ALL / `0.4430` REPORT) and was rejected.

Rejected variants on the same 5-fold split: full-dimensional Ridge probe on raw
embeddings (standalone F1 0.1952, hurt blend), hysteresis/gap-bridging decoder
variants (hurt report F1), and an additional video-level CLIP soft gate (hurt
blended recall once video trajectory stats were included inside CLIP v2).
