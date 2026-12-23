# RedHanded — Caught Slacking Detection with HandyMechanics

RedHanded detects "slacking" time intervals in screen-recording videos. It
predicts `[start, end]` seconds for each video (or `[]` when there is none).

The final system has three layers:

1. **Stage 0 gate** — a light boosted gate over per-video summary features
   skips clearly negative videos early.
2. **10-engine ensemble** — nine tabular engines (LightGBM, LightGBM-DART,
   XGBoost, CatBoost, HistGradientBoosting, ExtraTrees, RandomForest, a
   residual tabular MLP, and a calibrated L2 logistic model) plus a dilated
   convolutional BiGRU vision engine over 1024-d MobileNetV3 frame embeddings.
   Their per-second probabilities are cross-amplified by a level-2 meta model.
3. **HandyMechanics** — 20 sub-engines that refine the ensemble output:
   - Sub-engines 1-4: structural track decomposition and canonical workspace
     remaking (per-video median/IQR normalisation).
   - Sub-engines 5-8: 10-gold-standard reference templates (5 work, 5 slacking)
     and cross-reference similarity streams over 64-point descriptors.
   - Sub-engines 9-12: OOF-weighted consensus, epistemic uncertainty damping,
     within-video rank/z-score calibration, and multi-horizon derivatives.
   - Sub-engines 13-14: a normal-work manifold (24 spherical prototypes plus a
     pure-NumPy bottleneck autoencoder).
   - Sub-engines 15-16: a dilated SwiGLU TCN with BiGRU refiner, trained with
     an exact F1 surrogate loss and evaluated with a pure-NumPy forward pass.
   - Sub-engines 17-18: an online auto-learner (used for validation curves)
     and a label-free test-time self-calibrator.
   - Sub-engines 19-20: probability calibration (Platt / isotonic) and a
     simple calibrated-probability threshold decoder (3 s moving-average
     smoothing, threshold 0.10, minimum run length 2 s). The training code
     also keeps a Numba Semi-Markov Viterbi evaluator for diagnostics.

Five fold pipelines are trained with `GroupKFold` by person and averaged at
inference. All fold components and the final Handy meta boosters are stored in
version-safe formats.

## Inference without torch

`predict.py` never imports `torch`. All neural weights are stored as NumPy
arrays in `redhanded_weights.npz`; tree boosters use native serialization:

- `boosters/lgbm.txt`, `lgbm_dart.txt`, `meta.txt`, `gate_*.txt`,
  `handy_meta_fold*.txt` — LightGBM native text models
- `boosters/xgboost.json` — XGBoost native JSON
- `boosters/catboost.cbm` — CatBoost native binary
- `redhanded_weights.npz` — PCA, scalers, vision nets, ResTabNet, linear
  heads, sklearn tree arrays, HandyMechanics fold components, calibrators
- `redhanded_meta.json` — column names, thresholds, decoder parameters,
  calibrators, CV metadata

No pickle is needed to load checkpoints at inference. `requirements.txt`
contains only fast lightweight packages and no strict version pins.

## Project structure

```
engine/
  color_light.py        per-frame photometric / behavioral features
  stream.py             in-memory 1 FPS video decoding (av)
  decoder.py            Numba Viterbi decoder and score_grid
  ensemble10.py         9 tabular engines, meta features, meta amplifier
  torch_models.py       torch-only training classes (never imported by predict.py)
  temporal_net.py       torch temporal networks (training/tests)
  screen_net.py         torch ScreenNet (training/tests)
  router.py             Stage 0 video summary and gate helpers
  native_models.py      pure-NumPy loaders + forward passes for exported models
  export_artifacts.py   exports model.joblib + redhanded_engine.pt to artifacts
  metrics.py            competition_f1 / overlap metrics
handy_mechanics/
  deconstructor.py      sub-engines 1-4
  gold_crossref.py      sub-engines 5-8 (10 gold templates + cross-reference)
  kinematics.py         sub-engines 9-12
  manifold.py           sub-engines 13-14 (pure NumPy)
  neural_refiner.py     sub-engine 15-16 pure NumPy forward pass
  torch_refiner.py      torch refiner training classes (training only)
  online_learner.py     sub-engines 17-18
  decoding.py           sub-engines 19-20 (calibration + Semi-Markov Viterbi)
  pipeline.py           fold runtime + feature extraction + decoding
  training.py           5-fold HandyMechanics training + artifact export
extract_features.py     feature extraction and embedding helpers
train.py                full base-ensemble training (and Handy export hook)
train_handy.py          train HandyMechanics from cached OOF + base artifacts
predict.py              offline inference (reads test/, writes predictions.csv)
redhanded_weights.npz   exported NumPy weights
redhanded_meta.json     exported metadata
boosters/               native LightGBM / XGBoost / CatBoost files
categorize_videos.py    video categories and video-level category model
category_model.txt      trained LightGBM category model
category_meta.json      category model metadata
```

## Training

Full base training (needs torch for training only):

```bash
python train.py
```

`train.py` trains the 5-fold base ensemble, saves `model.joblib` and
`redhanded_engine.pt`, then exports the inference artifacts and trains all
five HandyMechanics folds. Add `--skip-handy` to skip the HandyMechanics step.

To retrain only HandyMechanics from the existing caches and exported base
artifacts (about 1 minute):

```bash
python train_handy.py
```

It reads `features_cache.pkl`, `oof_cache.pkl`, `embed_cache.pkl`, and
`redhanded_weights.npz`/`redhanded_meta.json`.

To categorize the training videos and train the video-level category model:

```bash
python categorize_videos.py --metadata train.json --cache features_cache.pkl
```

It writes `video_categories.csv`, `category_model.txt`, and
`category_meta.json`. Categories: `good` (no slacking segment),
`good_half_bad` (some slacking, at most 50% of the duration), and `bad`
(slacking over 50% of the duration). `predict.py` merges this model into the
temporal predictor as a soft gate: it multiplies the probability curve by
`(1 - p_good)^2` before decoding. If the category files or frame features are
missing, the merge is skipped.

## Test inference

```bash
python predict.py
```

With no arguments it looks for `test/videos.csv` next to `predict.py` or in
the current directory, then:

1. reads `test/videos.csv` (detects ID/filename/duration columns dynamically),
2. uses `test/frames/` (image frame directories, per-video `.npy`/`.npz`
   archives, whole-frame archives, or local video files) and/or
   `test/embeddings.npz` (keys by video ID, stem, or filename); embeddings
   whose width does not match the trained 1024-d features (for example
   512-d CLIP vectors) are ignored by the old vision branch and the frames are
   used there instead; frame directories with more than one image per second
   are resampled to 1 FPS,
   - when `train/embeddings.npz` and `train/train.json` are present (the Haggle
     layout), a lightweight LightGBM model is trained offline at startup on
     the provided training CLIP vectors. It uses only NumPy, scikit-learn PCA,
     and LightGBM (never torch). The 12-component PCA and three-seed LightGBM
     bundle are refitted on every training video after the held-person F1
     estimate. Test CLIP vectors with the same width are blended into the
     frames probability curve; if training vectors are absent or widths differ,
     the CLIP branch is skipped automatically,
3. runs the 10-engine base ensemble + HandyMechanics 5-fold pipeline +
   calibration, applies the category soft gate, and runs simple threshold
   decoding (3 s smoothing, threshold 0.10, minimum run 2 s),
4. writes `predictions.csv` next to `predict.py` with exactly the columns
   `id,start,end` (one row per predicted segment; videos with no segment have
   no row):

```
id,start,end
video_001,12.0,25.0
video_001,40.0,52.5
```

Single-video testing is also supported:

```bash
python predict.py --video path/to/clip.mp4 --duration 45
```

## Validation progression (5-fold GroupKFold by person)

| Stage | Videos | OOF `competition_f1` |
|---|---:|---:|
| Single tabular LightGBM baseline | 250 | 0.3386 |
| 10-engine ensemble (first version) | 1,500 | 0.4604 |
| 10-engine meta-amplifier | 1,452 | 0.5003 |
| 10-engine ensemble on larger harder negative prior | 3,000 | 0.4511 |
| HandyMechanics 20 sub-engines (honest OOF, no in-sample meta leak) | 2,915 | 0.4369 |

The video sets and negative priors changed between runs, so rows are not
directly comparable. The HandyMechanics row uses 5-fold person-grouped OOF
predictions from the cached base ensemble, trains each fold meta model on a
held-out half of its training split, and evaluates the deployed simple
threshold decoder on a separate person-grouped report split.

See `EXPERIMENTS.md` for the local validation log of CLIP, feature, hard-negative,
PCA, temporal-context, decoder, and video-category experiments, and for the
retraining check.

## Data rules

No external datasets are used. `train.json`, `videos/`, `test/`, `*.pkl`,
`*.npy`, `venv/`, and old training checkpoints stay in `.gitignore`. Every
committed model file is well under 95 MB (total exported artifacts are about
23 MB).
