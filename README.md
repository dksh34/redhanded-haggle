# RedHanded

Detects slacking intervals (`[start, end]` seconds) in screen-recording videos.

## Pipeline

1. Stage 0 gate: LightGBM video-level gate skips obvious negative videos early.
2. Base ensemble: 9 tabular models (LightGBM, LightGBM-DART, XGBoost, CatBoost, HistGradientBoosting, ExtraTrees, RandomForest, tabular MLP, L2 logistic regression) plus a Conv + BiGRU vision sequence model.
3. 5-fold refinement (`handy_mechanics/`): per-video median/IQR normalization, template matching, OOF-weighted consensus, variance damping, within-video ranks/z-scores, derivatives, prototype distance + linear autoencoder, NumPy TCN + BiGRU refiner, and 5 fold LightGBM meta boosters.
4. Runtime CLIP model (`predict.py`): 3-seed LightGBM trained on `train/embeddings.npz` using 12-d PCA, forward/backward cosine lags, start/end anchor similarity, relative position, and video trajectory stats, calibrated on held-out people and blended in logit space.
5. Category soft gate (`category_model_s0..2.txt`): 3-seed LightGBM video classifier (`good` / `good_half_bad` / `bad`) scaling the blended curve by `0.40 + 0.60 * (1 - p_good)^1.5` before threshold decoding (3s moving average, threshold 0.10, min length 3s).

## Run

Offline inference requires no `torch`:

```bash
python predict.py
python predict.py --video path/to/video.mp4 --duration 45
```

## Files

- `predict.py`: inference (`test/videos.csv` -> `predictions.csv`)
- `extract_features.py`: 1 FPS streaming and feature extraction
- `train.py`: 5-fold base ensemble training and artifact export
- `train_handy.py`: 5-fold refinement training from cached OOF
- `categorize_videos.py`: 3-class video category training
- `evaluate_local.py`: local person-grouped OOF F1 evaluation
- `test_engine.py`: unit and integration tests
- `engine/`: feature extraction, streaming, base models, NumPy forward passes, metrics
- `handy_mechanics/`: 5-fold refinement, calibration, and decoding
- `boosters/`, `redhanded_weights.npz`, `redhanded_meta.json`, `category_model_s*.txt`, `category_meta.json`: exported weights and metadata
