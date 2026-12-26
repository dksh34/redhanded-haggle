"""Offline prediction for RedHanded + HandyMechanics (no torch needed).

Default usage (Haggle style):
    python predict.py

Reads ``test/videos.csv`` (located next to this file or in the CWD), uses
``test/embeddings.npz`` and ``test/frames/`` when present, trains a small
CLIP-embedding model from ``train/embeddings.npz`` when available, and writes
``predictions.csv`` next to this file with columns ``id,start,end``.

Optional single-video testing:
    python predict.py --video path/to/video.mp4 --duration 45
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from engine.native_models import load_base_artifacts  # noqa: E402
from engine.router import video_summary  # noqa: E402
from extract_features import (  # noqa: E402
    FEATURE_COLS,
    TEMPORAL_COLS,
    enrich_context,
    video_features,
)
from handy_mechanics.decoding import (  # noqa: E402
    ProbabilityCalibrator,
    decode_threshold,
    moving_average_smooth,
)
from handy_mechanics.gold_crossref import embed_projection  # noqa: E402
from handy_mechanics.pipeline import HandyMechanicsPipeline  # noqa: E402

FRAME_SIZE = 160
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v")

_BASE = None
_HANDY = None
_PROJECTION = None
_EMBEDDINGS = None
_EMBED_KEYS = None
_WARNED_EMBED_DIM = False
_CLIP_MODEL = None
_CLIP_CHECKED = False
_CLIP_ALPHA_DEFAULT = 0.45
_CLIP_ALPHA_MIN = 0.38
_CLIP_ALPHA_MAX = 0.52
_CATEGORY_MODEL = None
_CATEGORY_META = None
_CATEGORY_CHECKED = False
CATEGORY_GAMMA = 1.0
CATEGORY_FLOOR = 0.0


def _natural_key(text):
    parts = re.split(r"(\d+)", text)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def _get_base():
    global _BASE
    if _BASE is None:
        _BASE = load_base_artifacts(BASE_DIR)
    return _BASE


def _get_handy():
    global _HANDY
    if _HANDY is None:
        _HANDY = HandyMechanicsPipeline(BASE_DIR)
    return _HANDY


def _get_projection():
    global _PROJECTION
    if _PROJECTION is None:
        _PROJECTION = embed_projection()
    return _PROJECTION


def _resolve_test_dir(explicit=None):
    candidates = []
    if explicit:
        candidates.append(os.path.abspath(explicit))
    candidates.append(os.path.join(BASE_DIR, "test"))
    candidates.append(os.path.join(os.getcwd(), "test"))
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "videos.csv")):
            return candidate
    if explicit:
        return os.path.abspath(explicit)
    return None


def _find_column(columns, candidates):
    lowered = {}
    for column in columns:
        lowered[str(column).strip().lower()] = column
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def read_videos_csv(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    id_col = _find_column(
        fieldnames,
        [
            "video_id",
            "id",
            "video",
            "filename",
            "file_name",
            "file",
            "name",
            "path",
            "video_path",
            "url",
            "video_url",
        ],
    )
    duration_col = _find_column(
        fieldnames,
        ["duration", "length", "seconds", "duration_sec", "duration_seconds"],
    )
    path_col = _find_column(
        fieldnames, ["video_path", "path", "local_path", "file_path"]
    )
    url_col = _find_column(fieldnames, ["video_url", "url"])
    filename_col = _find_column(fieldnames, ["filename", "file_name", "file", "name"])
    frame_col = _find_column(
        fieldnames,
        ["frame_path", "frames_path", "frames", "frames_dir", "frame_dir"],
    )
    records = []
    for index, row in enumerate(rows):
        raw_id = str(row.get(id_col, index)) if id_col else str(index)
        raw_id = raw_id.strip()
        stem = os.path.splitext(os.path.basename(raw_id))[0]
        if id_col and str(id_col).strip().lower() in ("video_id", "id"):
            video_id = raw_id
        else:
            video_id = stem or raw_id
        filename = ""
        if filename_col:
            filename = str(row.get(filename_col, "")).strip()
        file_stem = os.path.splitext(os.path.basename(filename))[0] if filename else ""
        duration = None
        if duration_col:
            text = str(row.get(duration_col, "")).strip()
            if text:
                try:
                    duration = float(text)
                except ValueError:
                    duration = None
        records.append(
            {
                "video_id": video_id,
                "raw_id": raw_id,
                "stem": stem,
                "filename": filename,
                "file_stem": file_stem,
                "duration": duration,
                "video_path": row.get(path_col) if path_col else None,
                "video_url": row.get(url_col) if url_col else None,
                "frames_path": row.get(frame_col) if frame_col else None,
            }
        )
    return records


def _read_embedding_store(path):
    store = {}
    keys = {}
    if not path or not os.path.isfile(path):
        return store, keys
    try:
        payload = np.load(path, allow_pickle=False)
    except Exception:
        try:
            payload = np.load(path, allow_pickle=True)
        except Exception as exc:
            print("WARNING: cannot read %s (%s)" % (path, exc), file=sys.stderr)
            return store, keys
    for key in payload.files:
        value = payload[key]
        try:
            array = np.asarray(value)
        except Exception:
            continue
        if array.dtype == object:
            try:
                array = np.asarray(value.tolist(), dtype=np.float32)
            except Exception:
                continue
        store[key] = array
        base = os.path.basename(str(key))
        stem = os.path.splitext(base)[0]
        keys.setdefault(str(key), str(key))
        keys.setdefault(str(key).strip(), str(key))
        keys.setdefault(base, str(key))
        keys.setdefault(stem, str(key))
    return store, keys


def _lookup_store(store, keys, video_id, raw_id, stem, filename="",
                  file_stem=""):
    if not store:
        return None
    candidates = [video_id, raw_id, stem]
    for extra in (filename, file_stem):
        if extra:
            candidates.append(extra)
    for suffix in ("_embeddings", "_embedding", "_features", "_emb"):
        candidates.append(video_id + suffix)
    for candidate in candidates:
        if candidate in store:
            return store[candidate]
        if candidate in keys:
            return store[keys[candidate]]
    wanted = set([video_id, stem, file_stem]) - set([""])
    for key, value in store.items():
        key_stem = os.path.splitext(os.path.basename(str(key)))[0]
        if key_stem in wanted:
            return value
    return None


def _load_embeddings(test_dir):
    global _EMBEDDINGS, _EMBED_KEYS
    if _EMBEDDINGS is not None:
        return _EMBEDDINGS, _EMBED_KEYS
    path = os.path.join(test_dir, "embeddings.npz") if test_dir else None
    _EMBEDDINGS, _EMBED_KEYS = _read_embedding_store(path)
    return _EMBEDDINGS, _EMBED_KEYS


def lookup_embeddings(test_dir, video_id, raw_id, stem, filename="",
                      file_stem=""):
    store, keys = _load_embeddings(test_dir)
    return _lookup_store(
        store, keys, video_id, raw_id, stem, filename=filename,
        file_stem=file_stem
    )


def _resolve_train_dir(explicit=None):
    candidates = []
    if explicit:
        candidates.append(os.path.abspath(explicit))
    candidates.append(os.path.join(BASE_DIR, "train"))
    candidates.append(os.path.join(os.getcwd(), "train"))
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "embeddings.npz")):
            return candidate
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "train.json")):
            return candidate
    return None


def _rolling_stat(values, window, kind):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return values.astype(np.float32)
    width = max(1, int(window))
    width = min(width, int(values.size))
    if width <= 1:
        return values.astype(np.float32)
    half = width // 2
    padded = np.pad(values, (half, width - 1 - half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    if kind == "mean":
        result = windows.mean(axis=1)
    elif kind == "std":
        result = windows.std(axis=1)
    elif kind == "max":
        result = windows.max(axis=1)
    else:
        result = windows.min(axis=1)
    return np.asarray(result, dtype=np.float32).reshape(-1)


def _rolling_matrix(matrix, window, kind):
    matrix = np.asarray(matrix, dtype=np.float32)
    output = np.empty_like(matrix, dtype=np.float32)
    for column in range(matrix.shape[1]):
        output[:, column] = _rolling_stat(matrix[:, column], window, kind)
    return output


def _lag_cosine(unit, lag):
    steps = unit.shape[0]
    output = np.zeros(steps, dtype=np.float32)
    if steps > lag:
        output[lag:] = np.sum(unit[lag:] * unit[:-lag], axis=1)
    return output


def _fwd_cosine(unit, lag):
    steps = unit.shape[0]
    output = np.ones(steps, dtype=np.float32)
    if steps > lag:
        output[:-lag] = np.sum(unit[:-lag] * unit[lag:], axis=1)
    return output


def _lag_l2(unit, lag):
    steps = unit.shape[0]
    output = np.zeros(steps, dtype=np.float32)
    if steps > lag:
        output[lag:] = np.linalg.norm(unit[lag:] - unit[:-lag], axis=1)
    return output


def _clip_embedding_features(value, pca, components=16, duration=None):
    embeddings = np.asarray(value, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    steps = embeddings.shape[0]
    if steps < 2:
        embeddings = np.repeat(embeddings, 2, axis=0)
    n = embeddings.shape[0]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-6
    unit = embeddings / norms
    feats = [np.log1p(norms[:, 0]).astype(np.float32)[:, None]]
    for lag in (1, 2, 3, 5, 10, 20):
        feats.append(_lag_cosine(unit, lag)[:, None])
    for lag in (1, 3, 10):
        feats.append(_lag_l2(unit, lag)[:, None])
    for lag in (1, 3, 10):
        bwd = _lag_cosine(unit, lag)
        fwd = _fwd_cosine(unit, lag)
        feats.append(fwd[:, None])
        feats.append((fwd - bwd)[:, None])
    cosine1 = _lag_cosine(unit, 1)
    distance1 = _lag_l2(unit, 1)
    for window in (3, 7, 15, 31):
        feats.append(_rolling_stat(cosine1, window, "mean")[:, None])
        feats.append(_rolling_stat(cosine1, window, "std")[:, None])
        feats.append(_rolling_stat(distance1, window, "mean")[:, None])
        feats.append(_rolling_stat(distance1, window, "std")[:, None])
    mean_vec = unit.mean(axis=0)
    mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-6)
    cosine_mean = (unit @ mean_vec).astype(np.float32)
    distance_mean = np.linalg.norm(unit - mean_vec, axis=1).astype(np.float32)
    feats.append(cosine_mean[:, None])
    feats.append(distance_mean[:, None])
    anchor_k = min(3, n)
    anchor_vec = np.concatenate([unit[:anchor_k], unit[-anchor_k:]], axis=0).mean(axis=0)
    anchor_vec = anchor_vec / (np.linalg.norm(anchor_vec) + 1e-6)
    cos_anchor = (unit @ anchor_vec).astype(np.float32)
    feats.append(cos_anchor[:, None])
    feats.append(_rolling_stat(cos_anchor, 11, "mean")[:, None])
    for window in (5, 15):
        feats.append(_rolling_stat(cosine_mean, window, "mean")[:, None])
        feats.append(_rolling_stat(distance_mean, window, "mean")[:, None])
        feats.append(_rolling_stat(distance_mean, window, "std")[:, None])
    median_c = float(np.median(cosine1))
    median_d = float(np.median(distance1)) + 1e-4
    feats.append((cosine1 - median_c)[:, None])
    feats.append((distance1 / median_d - 1.0)[:, None])
    for series in (cosine1, distance1, cosine_mean, distance_mean):
        zscore = (series - series.mean()) / (series.std() + 1e-5)
        rank = np.argsort(np.argsort(series)) / max(1, series.size - 1)
        feats.append(zscore[:, None].astype(np.float32))
        feats.append(rank[:, None].astype(np.float32))
    dur_val = float(duration) if duration and float(duration) > 0 else float(steps)
    pos = np.linspace(0.0, 1.0, n, dtype=np.float32)
    edge_dist = np.minimum(pos, 1.0 - pos)
    feats.append(pos[:, None])
    feats.append(edge_dist[:, None])
    for sval in (
        np.log1p(dur_val),
        float(np.mean(cosine1)),
        float(np.std(cosine1)),
        float(np.percentile(cosine1, 10)),
        float(np.mean(distance_mean)),
        float(np.percentile(distance_mean, 90)),
        float(np.mean(cos_anchor)),
        float(np.percentile(cos_anchor, 10)),
    ):
        feats.append(np.full((n, 1), sval, dtype=np.float32))
    if pca is not None:
        width = min(int(components), unit.shape[1])
        projected = (unit @ pca).astype(np.float32)[:, :width]
        feats.append(projected)
        delta1 = np.zeros_like(projected)
        delta1[1:] = projected[1:] - projected[:-1]
        delta3 = np.zeros_like(projected)
        if projected.shape[0] > 3:
            delta3[3:] = projected[3:] - projected[:-3]
        feats.append(delta1)
        feats.append(delta3)
        centered = projected - projected.mean(axis=0, keepdims=True)
        feats.append(centered)
        for window in (5, 11, 21):
            feats.append(_rolling_matrix(projected, window, "mean") - centered)
            feats.append(_rolling_matrix(centered, window, "std"))
        activity = np.abs(delta1).mean(axis=1)
        for window in (5, 15):
            feats.append(_rolling_stat(activity, window, "mean")[:, None])
            feats.append(_rolling_stat(activity, window, "max")[:, None])
    matrix = np.concatenate(feats, axis=1).astype(np.float32)
    return matrix[:steps]


def _clip_labels(segments, steps):
    labels = np.zeros(int(steps), dtype=np.int32)
    for start, end in segments or []:
        lo = max(0, int(np.floor(float(start))))
        hi = min(int(steps), int(np.ceil(float(end))))
        if hi > lo:
            labels[lo:hi] = 1
    return labels


def _clip_decode_f1(truth_by_id, curves, durations):
    found = 0.0
    predicted = 0.0
    actual = 0.0
    for video_id, curve in curves.items():
        duration = float(durations.get(video_id, curve.size))
        segments = []
        if curve.size > 0 and duration > 0:
            smoothed = _rolling_stat(curve, 3, "mean")
            mask = smoothed[:min(smoothed.size, int(np.ceil(duration)))] >= 0.10
            index = 0
            length = mask.size
            while index < length:
                if not mask[index]:
                    index += 1
                    continue
                end = index + 1
                while end < length and mask[end]:
                    end += 1
                if end - index >= 2:
                    segments.append([float(index), min(float(end), duration)])
                index = end
        truth = truth_by_id.get(video_id, [])
        merged_truth = []
        for start, end in sorted(
            (max(0.0, float(s)), min(duration, float(e))) for s, e in truth
        ):
            if merged_truth and start <= merged_truth[-1][1]:
                merged_truth[-1][1] = max(merged_truth[-1][1], end)
            elif end > start:
                merged_truth.append([start, end])
        merged_pred = []
        for start, end in segments:
            if merged_pred and start <= merged_pred[-1][1]:
                merged_pred[-1][1] = max(merged_pred[-1][1], end)
            elif end > start:
                merged_pred.append([start, end])
        actual += sum(e - s for s, e in merged_truth)
        predicted += sum(e - s for s, e in merged_pred)
        for start, end in merged_pred:
            for t_start, t_end in merged_truth:
                overlap = min(end, t_end) - max(start, t_start)
                if overlap > 0:
                    found += overlap
    total = actual + predicted
    return (2.0 * found / total) if total > 0 else 0.0


def _fit_clip_bundle(items, components=12, seeds=(42, 1, 2)):
    """Fit a PCA basis and seed-averaged LightGBM bundle on items."""
    from sklearn.decomposition import PCA
    import lightgbm as lgb

    width = int(items[0]["embeddings"].shape[1])
    sample_parts = []
    for index, item in enumerate(items):
        if index % 2 != 0:
            continue
        emb = item["embeddings"][:20]
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6)
        sample_parts.append(emb)
        if sum(part.shape[0] for part in sample_parts) >= 24000:
            break
    sample = np.concatenate(sample_parts, axis=0) if sample_parts else None
    if sample is None or sample.shape[0] < 8:
        return None
    chosen = min(int(components), width, sample.shape[0])
    pca = PCA(
        n_components=chosen, random_state=42, svd_solver="randomized"
    ).fit(sample)
    basis = pca.components_.T.astype(np.float32)
    feature_parts = []
    label_parts = []
    for item in items:
        feature_parts.append(
            _clip_embedding_features(
                item["embeddings"],
                basis,
                chosen,
                duration=item.get("duration"),
            )
        )
        label_parts.append(item["labels"])
    features = np.concatenate(feature_parts, axis=0).astype(np.float32)
    labels = np.concatenate(label_parts, axis=0).astype(np.int32)
    if np.unique(labels).size < 2:
        return None
    models = []
    for seed in seeds:
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=25,
            colsample_bytree=0.7,
            subsample=0.9,
            subsample_freq=1,
            reg_lambda=10.0,
            random_state=seed,
            n_jobs=max(1, min(8, os.cpu_count() or 4)),
            verbosity=-1,
        )
        model.fit(features, labels)
        models.append(model)
    return {"models": models, "pca": basis, "components": chosen}


def _train_clip_model(train_dir):
    """Train a lightweight LightGBM model on provided train CLIP embeddings."""
    global _CLIP_MODEL, _CLIP_CHECKED
    if _CLIP_CHECKED:
        return _CLIP_MODEL
    _CLIP_CHECKED = True
    resolved = _resolve_train_dir(train_dir)
    if not resolved:
        return None
    json_path = os.path.join(resolved, "train.json")
    if not os.path.isfile(json_path):
        parent_json = os.path.join(BASE_DIR, "train.json")
        if os.path.isfile(parent_json):
            json_path = parent_json
        else:
            return None
    store, keys = _read_embedding_store(os.path.join(resolved, "embeddings.npz"))
    if not store:
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            rows = json.load(handle)
        if isinstance(rows, dict):
            rows = rows.get("videos") or rows.get("data") or list(rows.values())
    except Exception:
        return None
    if not isinstance(rows, list) or not rows:
        return None
    try:
        from sklearn.decomposition import PCA
        import lightgbm as lgb
    except Exception:
        return None
    items = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        video_id = str(row.get("id") or row.get("video_id") or "")
        if not video_id:
            continue
        value = _lookup_store(
            store, keys, video_id, video_id, video_id,
            filename=str(row.get("filename") or ""),
            file_stem=str(row.get("file_stem") or ""),
        )
        if value is None:
            continue
        try:
            array = np.asarray(value, dtype=np.float32)
        except Exception:
            continue
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] < 4:
            continue
        if array.shape[0] == 1 and float(row.get("duration") or 0) > 1:
            array = np.repeat(array, max(1, int(round(float(row["duration"])))), axis=0)
        if not np.all(np.isfinite(array)):
            array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
        labels = _clip_labels(row.get("segments") or [], array.shape[0])
        items.append({
            "id": video_id,
            "person": str(row.get("person") or ""),
            "duration": float(row.get("duration") or array.shape[0]),
            "segments": row.get("segments") or [],
            "embeddings": array.astype(np.float32),
            "labels": labels,
        })
    if len(items) < 4:
        return None
    width = int(items[0]["embeddings"].shape[1])
    items = [item for item in items if item["embeddings"].shape[1] == width]
    if len(items) < 4:
        return None
    # Group split by person for a quick internal check of embedding strength.
    persons = sorted(set(item["person"] for item in items if item["person"]))
    train_items = items
    valid_items = []
    if len(persons) >= 10 and len(items) >= 20:
        rng = np.random.RandomState(42)
        order = rng.permutation(len(persons))
        cut = max(2, int(0.2 * len(persons)))
        valid_persons = set(persons[int(order[k])] for k in order[:cut])
        train_items = [item for item in items if item["person"] not in valid_persons]
        valid_items = [item for item in items if item["person"] in valid_persons]
        if not train_items or not valid_items:
            train_items = items
            valid_items = []
    components = min(12, width)
    try:
        holdout_bundle = _fit_clip_bundle(
            train_items, components=components, seeds=(42, 1, 2)
        )
    except Exception:
        return None
    if holdout_bundle is None:
        return None
    alpha = _CLIP_ALPHA_DEFAULT
    calibrator = None
    if valid_items:
        valid_curves = {}
        truth_by_id = {}
        durations = {}
        calibration_curves = []
        calibration_labels = []
        for item in valid_items:
            item_features = _clip_embedding_features(
                item["embeddings"],
                holdout_bundle["pca"],
                holdout_bundle["components"],
                duration=item.get("duration"),
            )
            curve = np.mean(
                [
                    model.predict_proba(item_features)[:, 1]
                    for model in holdout_bundle["models"]
                ],
                axis=0,
            ).astype(np.float32)
            valid_curves[item["id"]] = curve
            truth_by_id[item["id"]] = item["segments"]
            durations[item["id"]] = item["duration"]
            steps = min(int(curve.shape[0]), int(item["labels"].shape[0]))
            if steps > 0:
                calibration_curves.append(curve[:steps])
                calibration_labels.append(item["labels"][:steps])
        validation_f1 = _clip_decode_f1(truth_by_id, valid_curves, durations)
        print(
            "CLIP model trained on %d videos; held-person F1 %.3f"
            % (len(train_items), validation_f1),
            file=sys.stderr,
        )
        alpha = _CLIP_ALPHA_MIN + max(
            0.0,
            min(
                _CLIP_ALPHA_MAX - _CLIP_ALPHA_MIN,
                (validation_f1 - 0.30) * 0.7,
            ),
        )
        if calibration_curves:
            flat_curves = np.concatenate(calibration_curves, axis=0)
            flat_labels = np.concatenate(calibration_labels, axis=0).astype(
                np.int32
            )
            if flat_labels.min() != flat_labels.max():
                calibrator = ProbabilityCalibrator(seed=42).fit(
                    flat_curves, flat_labels
                )
    else:
        print(
            "CLIP model trained on %d videos" % len(train_items),
            file=sys.stderr,
        )
    # Refit on every available training video after the held-person estimate.
    try:
        bundle = _fit_clip_bundle(items, components=components, seeds=(42, 1, 2))
    except Exception:
        bundle = None
    if bundle is None:
        bundle = holdout_bundle
    else:
        print(
            "CLIP final model refitted on all %d videos" % len(items),
            file=sys.stderr,
        )
    print("CLIP blend weight %.3f" % alpha, file=sys.stderr)
    _CLIP_MODEL = {
        "models": bundle["models"],
        "pca": bundle["pca"],
        "components": bundle["components"],
        "dim": width,
        "alpha": float(max(_CLIP_ALPHA_MIN, min(_CLIP_ALPHA_MAX, alpha))),
        "calibrator": calibrator,
    }
    return _CLIP_MODEL


def _get_clip_model(train_dir=None):
    if not _CLIP_CHECKED:
        return _train_clip_model(train_dir)
    return _CLIP_MODEL


def apply_category_scale(probability, good_probability,
                         gamma=CATEGORY_GAMMA, floor=CATEGORY_FLOOR):
    """Scale a temporal curve down when the video looks like a good video."""
    values = np.asarray(probability, dtype=np.float32).reshape(-1)
    good = min(1.0, max(0.0, float(good_probability)))
    base = min(1.0, max(0.0, float(floor)))
    scale = base + (1.0 - base) * ((1.0 - good) ** float(gamma))
    return (values * scale).astype(np.float32)


def _load_category_model():
    global _CATEGORY_MODEL, _CATEGORY_META, _CATEGORY_CHECKED
    if _CATEGORY_CHECKED:
        return _CATEGORY_MODEL, _CATEGORY_META
    _CATEGORY_CHECKED = True
    meta_path = os.path.join(BASE_DIR, "category_meta.json")
    if not os.path.isfile(meta_path):
        return None, None
    try:
        import lightgbm as lgb

        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        categories = [str(name) for name in meta.get("categories", [])]
        if "good" not in categories:
            return None, None
        files = meta.get("model_files") or []
        if not files and meta.get("model_file"):
            files = [meta["model_file"]]
        models = []
        for filename in files:
            model_path = os.path.join(
                BASE_DIR, os.path.basename(str(filename))
            )
            if os.path.isfile(model_path):
                models.append(lgb.Booster(model_file=model_path))
        if not models:
            return None, None
        _CATEGORY_MODEL = models
        _CATEGORY_META = meta
    except Exception as exc:
        print(
            "WARNING: category model skipped (%s)" % exc,
            file=sys.stderr,
        )
        _CATEGORY_MODEL = None
        _CATEGORY_META = None
    return _CATEGORY_MODEL, _CATEGORY_META


def _category_good_probability(frame_df, duration):
    models, meta = _load_category_model()
    if not models or meta is None or frame_df is None:
        return None
    try:
        from categorize_videos import video_category_features

        features = video_category_features(frame_df, duration)
    except Exception:
        return None
    if features is None:
        return None
    if int(meta.get("feature_version", 0)) != 2:
        return None
    expected = int(meta.get("feature_dim", features.shape[0]))
    if int(features.shape[0]) != expected:
        return None
    categories = [str(name) for name in meta.get("categories", [])]
    if "good" not in categories:
        return None
    matrix = np.asarray(features, dtype=np.float32).reshape(1, -1)
    probability = np.mean(
        [
            np.asarray(model.predict(matrix), dtype=np.float64).reshape(-1)
            for model in models
        ],
        axis=0,
    )
    if probability.size != len(categories):
        return None
    good = float(probability[categories.index("good")])
    calibrator = meta.get("good_calibrator") or {}
    if calibrator:
        clipped = min(1.0 - 1e-5, max(1e-5, good))
        logit = np.log(clipped / (1.0 - clipped))
        z = (
            logit * float(calibrator.get("slope", 1.0))
            + float(calibrator.get("intercept", 0.0))
        )
        z = max(-30.0, min(30.0, float(z)))
        good = float(1.0 / (1.0 + np.exp(-z)))
    return good


def _align_curve(values, steps):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return np.zeros(int(steps), dtype=np.float32)
    if values.size == int(steps):
        return values
    if values.size > int(steps):
        return values[:int(steps)]
    result = np.empty(int(steps), dtype=np.float32)
    result[:values.size] = values
    result[values.size:] = values[-1]
    return result


def _usable_embeddings(value, expected_dim):
    """Return embeddings only when they match the trained feature width."""
    global _WARNED_EMBED_DIM
    try:
        array = np.asarray(value, dtype=np.float32)
    except Exception:
        array = None
    usable = (
        array is not None
        and array.size > 0
        and (array.ndim == 1 or array.ndim == 2)
        and array.shape[-1] == int(expected_dim)
    )
    if not usable:
        if not _WARNED_EMBED_DIM:
            shape = None if array is None else tuple(array.shape)
            print(
                "WARNING: ignoring incompatible embeddings %s (expected width %d)"
                % (shape, int(expected_dim)),
                file=sys.stderr,
            )
            _WARNED_EMBED_DIM = True
        return None
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if not np.all(np.isfinite(array)):
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return array


def _read_image(path):
    import cv2

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    if image.shape[0] != FRAME_SIZE or image.shape[1] != FRAME_SIZE:
        image = cv2.resize(
            image, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _frames_from_directory(directory):
    filenames = [
        name
        for name in os.listdir(directory)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    ]
    filenames.sort(key=_natural_key)
    frames = []
    for name in filenames:
        image = _read_image(os.path.join(directory, name))
        if image is not None:
            frames.append(image)
    if not frames:
        return None
    return np.stack(frames, axis=0)


def _frames_from_video(path, duration=None):
    from engine.stream import stream_1fps

    frames = stream_1fps(
        path, duration=duration, size=(FRAME_SIZE, FRAME_SIZE)
    )
    if frames is None or frames.shape[0] == 0:
        return None
    return np.asarray(frames, dtype=np.uint8)


def _normalize_frames(value):
    try:
        array = np.asarray(value)
    except Exception:
        return None
    if array.dtype == object or array.size == 0:
        return None
    if array.ndim == 3 and array.shape[-1] in (1, 3, 4):
        array = array.reshape(1, array.shape[0], array.shape[1], array.shape[2])
    if array.ndim == 3:
        array = np.repeat(array[:, :, :, None], 3, axis=-1)
    if array.ndim != 4:
        return None
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.shape[-1] >= 4:
        array = array[:, :, :, :3]
    elif array.shape[-1] == 2:
        return None
    if array.dtype.kind == "f":
        if float(np.nanmax(array)) <= 1.0:
            array = array * 255.0
        array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
    array = np.clip(array, 0, 255).astype(np.uint8)
    if array.shape[1] != FRAME_SIZE or array.shape[2] != FRAME_SIZE:
        import cv2

        array = np.stack(
            [
                cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
                for frame in array
            ],
            axis=0,
        )
    return array


def _archive_lookup(obj, candidates):
    wanted = set([str(item) for item in candidates if item])
    wanted.update(
        [os.path.splitext(os.path.basename(item))[0] for item in list(wanted)]
    )
    if isinstance(obj, dict):
        for key in obj:
            name = str(key)
            if name in wanted or os.path.splitext(os.path.basename(name))[0] in wanted:
                return obj[key]
        return None
    if isinstance(obj, (list, tuple)):
        for entry in obj:
            if isinstance(entry, dict):
                name = str(entry.get("video_id", entry.get("id", "")))
                if name in wanted:
                    return entry.get("frames", entry.get("frame", entry))
        return None
    return obj


def _frames_from_archive(path, candidates):
    try:
        if path.lower().endswith(".npz"):
            with np.load(path, allow_pickle=True) as payload:
                keys = list(payload.files)
                value = None
                for key in keys:
                    name = str(key)
                    if name in candidates:
                        value = payload[key]
                        break
                if value is None:
                    for key in keys:
                        name = os.path.splitext(os.path.basename(str(key)))[0]
                        if name in candidates:
                            value = payload[key]
                            break
                if value is None and len(keys) == 1:
                    value = payload[keys[0]]
                if value is None:
                    return None
                if value.dtype == object and value.shape == ():
                    value = value.item()
                return _normalize_frames(value)
        if path.lower().endswith(".npy"):
            value = np.load(path, allow_pickle=True)
            if value.dtype == object and value.shape == ():
                value = value.item()
            chosen = _archive_lookup(value, candidates) if value.dtype == object else value
            return _normalize_frames(chosen)
        if path.lower().endswith(".pkl"):
            import pickle

            with open(path, "rb") as handle:
                value = pickle.load(handle)
            chosen = _archive_lookup(value, candidates)
            return _normalize_frames(chosen)
    except Exception:
        return None
    return None


def _frames_from_any_path(path, duration, candidates):
    if not path or not os.path.exists(path):
        return None
    if os.path.isdir(path):
        frames = _frames_from_directory(path)
        if frames is not None:
            return frames
        # Some archives store one sub-directory per video inside a parent.
        for root, dirs, _ in os.walk(path):
            for name in dirs:
                if name in candidates:
                    frames = _frames_from_directory(os.path.join(root, name))
                    if frames is not None:
                        return frames
        return None
    lower = path.lower()
    if lower.endswith(IMAGE_EXTENSIONS):
        image = _read_image(path)
        return None if image is None else image.reshape(1, FRAME_SIZE, FRAME_SIZE, 3)
    if lower.endswith(VIDEO_EXTENSIONS):
        try:
            return _frames_from_video(path, duration)
        except Exception:
            return None
    if lower.endswith((".npz", ".npy", ".pkl")):
        return _frames_from_archive(path, candidates)
    return None


def _resample_frames(frames, duration):
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim == 3:
        frames = frames.reshape(1, frames.shape[0], frames.shape[1], frames.shape[2])
    if frames.shape[0] == 0:
        return frames
    target = frames.shape[0]
    if duration is not None and float(duration) > 0:
        target = max(1, int(round(float(duration))))
    if target > 0 and frames.shape[0] > target:
        indices = np.linspace(0, frames.shape[0] - 1, target)
        frames = frames[np.round(indices).astype(int)]
    return frames


def load_frames(test_dir, video_id, raw_id, stem, duration=None,
                filename="", file_stem="", frames_path=None):
    candidates = []
    for item in (video_id, raw_id, stem, filename, file_stem):
        if item and str(item) not in candidates:
            candidates.append(str(item))
    stems = [os.path.splitext(os.path.basename(item))[0] for item in candidates]
    for item in stems:
        if item and item not in candidates:
            candidates.append(item)
    if frames_path:
        for base in (test_dir, os.getcwd(), BASE_DIR):
            candidate_path = str(frames_path)
            if base and not os.path.isabs(candidate_path):
                candidate_path = os.path.join(base, candidate_path)
            frames = _frames_from_any_path(candidate_path, duration, candidates)
            if frames is not None:
                return frames
    if not test_dir:
        return None
    frames_root = os.path.join(test_dir, "frames")
    # Whole-frame archives next to videos.csv.
    for name in ("frames.npz", "frames.npy", "frames.pkl", "redhanded_frames.pkl"):
        for path in (os.path.join(test_dir, name), os.path.join(frames_root, name)):
            frames = _frames_from_archive(path, candidates)
            if frames is not None:
                return frames
    # Per-video direct matches inside frames/.
    for root in (frames_root, os.path.join(test_dir, "videos"), test_dir):
        if not os.path.isdir(root):
            continue
        for candidate in candidates:
            frames = _frames_from_any_path(
                os.path.join(root, candidate), duration, candidates
            )
            if frames is not None:
                return frames
            for extension in VIDEO_EXTENSIONS + (".npz", ".npy", ".pkl"):
                frames = _frames_from_any_path(
                    os.path.join(root, candidate + extension), duration, candidates
                )
                if frames is not None:
                    return frames
    if os.path.isdir(frames_root):
        # Images directly inside frames/ named <video_id>_0001.jpg.
        names = []
        prefixes = tuple(
            item.lower() + "_" for item in candidates if item
        ) + tuple(item.lower() + "." for item in candidates if item)
        for name in os.listdir(frames_root):
            lowered = name.lower()
            if not lowered.endswith(IMAGE_EXTENSIONS):
                continue
            if lowered.startswith(prefixes):
                names.append(name)
        names.sort(key=_natural_key)
        if names:
            frames = []
            for name in names:
                image = _read_image(os.path.join(frames_root, name))
                if image is not None:
                    frames.append(image)
            if frames:
                return np.stack(frames, axis=0)
        # Nested layout: frames/<person>/<video_id>/... or frames/<video_id>/...
        for root, dirs, files in os.walk(frames_root):
            for name in list(dirs):
                full = os.path.join(root, name)
                if name in candidates:
                    frames = _frames_from_directory(full)
                    if frames is not None:
                        return frames
            matches = [
                name
                for name in files
                if name.lower().startswith(prefixes)
                and name.lower().endswith(IMAGE_EXTENSIONS)
            ]
            if matches:
                matches.sort(key=_natural_key)
                frames = []
                for name in matches:
                    image = _read_image(os.path.join(root, name))
                    if image is not None:
                        frames.append(image)
                if frames:
                    return np.stack(frames, axis=0)
    return None


def _frames_source_frames(record, test_dir):
    duration = record.get("duration")
    frames = load_frames(
        test_dir,
        record["video_id"],
        record["raw_id"],
        record["stem"],
        duration=duration,
        filename=record.get("filename", ""),
        file_stem=record.get("file_stem", ""),
        frames_path=record.get("frames_path"),
    )
    if frames is not None:
        return _resample_frames(frames, duration)
    # Offline only: never fetch remote URLs during inference.
    source = record.get("video_path")
    if source and os.path.isfile(str(source)):
        try:
            frames = _frames_from_video(str(source), duration)
        except Exception:
            frames = None
        if frames is not None:
            return _resample_frames(frames, duration)
    return None


def _fit_length(array, steps, width=None):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        if width is not None and width > 1 and array.shape[0] == width:
            array = array.reshape(1, width)
        else:
            array = array.reshape(-1, 1)
    if width is None:
        width = array.shape[1]
    if array.shape[0] < steps:
        pad = np.zeros((steps - array.shape[0], width), dtype=np.float32)
        array = np.vstack([array, pad])
    return array[:steps]


def predict_record(record, test_dir=None):
    """Predict segments for one video record. Returns (segments, info)."""
    base = _get_base()
    handy = _get_handy()
    raw_embeddings = lookup_embeddings(
        test_dir,
        record["video_id"],
        record["raw_id"],
        record["stem"],
        filename=record.get("filename", ""),
        file_stem=record.get("file_stem", ""),
    )
    embeddings = raw_embeddings
    if embeddings is not None:
        embeddings = _usable_embeddings(
            embeddings, int(base.weights["pca_mean"].shape[0])
        )
    frames = _frames_source_frames(record, test_dir)
    duration = record.get("duration")
    has_embed = embeddings is not None and np.asarray(embeddings).size > 0
    if frames is not None and frames.shape[0] > 0:
        if duration is None or float(duration) <= 0:
            duration = float(frames.shape[0])
        frame_df, _, _ = video_features(frames, float(duration), embedder=None)
        frame_df = enrich_context(frame_df)
        tabular_cols = base.meta.get("tabular_cols") or (
            FEATURE_COLS + TEMPORAL_COLS + ["duration"]
        )
        for column in tabular_cols:
            if column not in frame_df.columns:
                frame_df[column] = 0.0
        tabular = frame_df[tabular_cols].to_numpy(dtype=np.float32)
        steps = tabular.shape[0]
        if has_embed:
            emb = np.asarray(embeddings, dtype=np.float32)
            if emb.ndim == 1:
                emb = emb.reshape(1, -1)
            if emb.shape[0] == 1 and steps > 1:
                emb = np.repeat(emb, steps, axis=0)
            emb = _fit_length(emb, steps, width=int(emb.shape[1]))
        else:
            emb = np.zeros((steps, 1024), dtype=np.float32)
    elif has_embed:
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        if emb.shape[0] == 1 and duration and float(duration) > 1:
            emb = np.repeat(emb, max(1, int(round(float(duration)))), axis=0)
        steps = emb.shape[0]
        effective = float(duration) if duration and float(duration) > 0 else float(steps)
        frame_df = None
        tabular = np.zeros(
            (steps, len(FEATURE_COLS) + len(TEMPORAL_COLS) + 1),
            dtype=np.float32,
        )
        tabular[:, -1] = effective
        tabular[:, len(FEATURE_COLS) + 3] = np.linspace(
            0.0, 1.0, steps, dtype=np.float32
        )
        duration = effective
        emb = np.asarray(emb, dtype=np.float32)
    else:
        return [], {"reason": "no_frames_or_embeddings"}

    if duration is None or float(duration) <= 0:
        duration = float(steps)
    duration = float(duration)
    effective_duration = duration
    if tabular.shape[0] <= 0:
        return [], {"reason": "empty_frames"}
    if tabular.shape[0] > 0 and duration <= 0:
        effective_duration = float(tabular.shape[0])
    summary = video_summary(
        tabular[:, : len(FEATURE_COLS)],
        tabular[:, len(FEATURE_COLS):len(FEATURE_COLS) + len(TEMPORAL_COLS)],
        effective_duration,
    )
    gate_probability = base.gate_probability(summary)
    if gate_probability < handy.gate_threshold:
        return [], {"gate": gate_probability, "reason": "stage0_gate"}

    vision = (
        base.vision_probabilities(tabular, emb)
        if has_embed
        else np.zeros(tabular.shape[0], dtype=np.float32)
    )
    engines = base.engine_probabilities(tabular, vision)
    projected = (
        (emb[: tabular.shape[0]].astype(np.float32) @ _get_projection())
        if has_embed
        else np.zeros((tabular.shape[0], _get_projection().shape[1]), dtype=np.float32)
    )
    projected = _fit_length(
        projected, tabular.shape[0], width=_get_projection().shape[1]
    )
    record_data = {
        "features": tabular[:, : len(FEATURE_COLS)],
        "proj_embed": projected,
        "engines": engines,
        "vision": vision,
        "duration": effective_duration,
        "has_embed": bool(has_embed),
    }
    segments, probability = handy.predict(
        record_data, gate_probability=gate_probability
    )
    prefix = "" if has_embed else "_no_vision"
    use_threshold = float(
        handy.handy.get(
            "simple_threshold" + prefix,
            handy.handy.get("simple_threshold", 0.10),
        )
    )
    use_min_len = int(
        handy.handy.get(
            "simple_min_len" + prefix,
            handy.handy.get("simple_min_len", 2),
        )
    )
    use_window = int(
        handy.handy.get(
            "simple_smooth_window" + prefix,
            handy.handy.get("simple_smooth_window", 3),
        )
    )
    category_used = False
    category_good = 0.0
    category_models, category_meta = _load_category_model()
    merge = (category_meta or {}).get("merge") or {}
    if (
        category_models
        and frame_df is not None
        and probability.size > 0
        and bool(merge.get("enabled", False))
    ):
        try:
            good_probability = _category_good_probability(
                frame_df, effective_duration
            )
            if good_probability is not None:
                probability = apply_category_scale(
                    probability,
                    good_probability,
                    gamma=float(merge.get("gamma", CATEGORY_GAMMA)),
                    floor=float(merge.get("floor", CATEGORY_FLOOR)),
                )
                category_used = True
                category_good = float(good_probability)
        except Exception as exc:
            print(
                "WARNING: category merge skipped for %s (%s)"
                % (record.get("video_id"), exc),
                file=sys.stderr,
            )
    clip_used = False
    clip_alpha = 0.0
    clip_mean = 0.0
    clip_model = _get_clip_model()
    if clip_model is not None and raw_embeddings is not None:
        try:
            clip_input = np.asarray(raw_embeddings, dtype=np.float32)
            if clip_input.ndim == 1:
                clip_input = clip_input.reshape(1, -1)
            if (
                clip_input.ndim == 2
                and clip_input.size > 0
                and clip_input.shape[1] == clip_model["dim"]
            ):
                if clip_input.shape[0] == 1 and probability.size > 1:
                    clip_input = np.repeat(clip_input, probability.size, axis=0)
                clip_features = _clip_embedding_features(
                    clip_input,
                    clip_model["pca"],
                    clip_model["components"],
                    duration=effective_duration,
                )
                clip_prob = np.mean(
                    [
                        model.predict_proba(clip_features)[:, 1]
                        for model in clip_model["models"]
                    ],
                    axis=0,
                ).astype(np.float32)
                if probability.size > 0:
                    clip_calibrator = clip_model.get("calibrator")
                    if clip_calibrator is not None:
                        clip_prob = clip_calibrator.transform(clip_prob)
                    clip_prob = _align_curve(clip_prob, probability.size)
                    clip_prob = moving_average_smooth(clip_prob, 5)
                    alpha = float(clip_model["alpha"])
                    base_prob = np.clip(
                        probability.astype(np.float64), 1e-5, 1.0 - 1e-5
                    )
                    clip_osd = np.clip(
                        clip_prob.astype(np.float64), 1e-5, 1.0 - 1e-5
                    )
                    blended = 1.0 / (
                        1.0
                        + np.exp(
                            -(
                                (1.0 - alpha)
                                * np.log(base_prob / (1.0 - base_prob))
                                + alpha
                                * np.log(clip_osd / (1.0 - clip_osd))
                            )
                        )
                    )
                    probability = blended.astype(np.float32)
                    clip_used = True
                    clip_alpha = alpha
                    clip_mean = float(np.mean(clip_prob))
        except Exception as exc:
            print(
                "WARNING: CLIP blend skipped for %s (%s)"
                % (record.get("video_id"), exc),
                file=sys.stderr,
            )
    if clip_used or category_used:
        segments = decode_threshold(
            probability,
            effective_duration,
            threshold=use_threshold,
            min_len=use_min_len,
            smooth_window=use_window,
        )
    return segments, {
        "gate": float(gate_probability),
        "frames": int(tabular.shape[0]),
        "has_embed": bool(has_embed),
        "probability_mean": float(np.mean(probability)) if probability.size else 0.0,
        "clip_blend": bool(clip_used),
        "clip_alpha": float(clip_alpha),
        "clip_mean": float(clip_mean),
        "category_merge": bool(category_used),
        "category_good": float(category_good),
    }


def _write_predictions(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "start", "end"])
        for video_id, segments in rows:
            for segment in segments or []:
                if len(segment) < 2:
                    continue
                start = float(segment[0])
                end = float(segment[1])
                if end <= start:
                    continue
                writer.writerow([video_id, round(start, 3), round(end, 3)])


def _predict_single_video(path, duration=None):
    record = {
        "video_id": os.path.splitext(os.path.basename(path))[0],
        "raw_id": os.path.basename(path),
        "stem": os.path.splitext(os.path.basename(path))[0],
        "duration": duration,
        "video_path": path,
        "video_url": None,
        "frames_path": None,
    }
    return predict_record(record, test_dir=None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict Caught Slacking segments with RedHanded"
    )
    parser.add_argument("--video", default=None, help="Single local video file")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--train-dir", default=None)
    parser.add_argument("--input", default=None, help="CSV metadata path")
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.time()
    if args.video:
        segments, info = _predict_single_video(args.video, args.duration)
        payload = {
            "video_id": os.path.splitext(os.path.basename(args.video))[0],
            "segments": segments,
            "info": info,
        }
        if args.output:
            _write_predictions(args.output, [(payload["video_id"], segments)])
            print("Wrote predictions to %s" % args.output)
        else:
            print(json.dumps(payload, indent=2))
        print("Elapsed: %.3f s" % (time.time() - started), file=sys.stderr)
        return payload

    csv_path = args.input
    test_dir = None
    if csv_path is None:
        test_dir = _resolve_test_dir(args.test_dir)
        if test_dir is None:
            raise SystemExit(
                "No test/videos.csv found. Use --video for a single file."
            )
        csv_path = os.path.join(test_dir, "videos.csv")
    elif test_dir is None and args.test_dir:
        test_dir = os.path.abspath(args.test_dir)
    records = read_videos_csv(csv_path)
    if args.limit:
        records = records[: int(args.limit)]
    _train_clip_model(args.train_dir)
    _load_category_model()
    rows = []
    failures = 0
    for record in records:
        try:
            segments, info = predict_record(record, test_dir=test_dir)
        except Exception as exc:
            segments = []
            info = {"error": str(exc)}
            failures += 1
            print(
                "WARNING: %s failed: %s" % (record["video_id"], exc),
                file=sys.stderr,
            )
        rows.append((record["video_id"], segments))
        print(
            "  %s -> %d segment(s) %s"
            % (record["video_id"], len(segments), json.dumps(info)),
            file=sys.stderr,
        )
    output_path = args.output or os.path.join(BASE_DIR, "predictions.csv")
    _write_predictions(output_path, rows)
    print(
        "Wrote %d predictions to %s (failures: %d)"
        % (len(rows), output_path, failures)
    )
    print("Elapsed: %.3f s" % (time.time() - started), file=sys.stderr)
    return rows


if __name__ == "__main__":
    main()
