# RedHanded

Detects slacking intervals (`[start, end]` seconds) in screen-recording videos.

## Usage

Inference runs without `torch`:

```bash
python predict.py
python predict.py --video path/to/video.mp4 --duration 45
```

`predict.py` reads `test/videos.csv` (with `test/frames/` and/or `test/embeddings.npz`), optionally trains a runtime CLIP model when `train/embeddings.npz` is present, applies the category soft gate, and writes `predictions.csv` (`id,start,end`).

## Layout

- `predict.py`: offline inference
- `extract_features.py`: 1 FPS frame streaming and feature extraction
- `train.py`: 5-fold base ensemble training
- `train_handy.py`: 5-fold refinement training
- `categorize_videos.py`: 3-class category classifier training
- `evaluate_local.py`: local OOF F1 evaluation
- `test_engine.py`: tests
- `engine/`: streaming, features, models, NumPy forward passes, metrics
- `handy_mechanics/`: refinement, calibration, and threshold decoding
- `boosters/`, `redhanded_weights.npz`, `redhanded_meta.json`, `category_model_s*.txt`, `category_meta.json`: exported weights and metadata
