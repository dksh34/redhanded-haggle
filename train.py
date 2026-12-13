"""Train the LightGBM RedHanded pipeline with person-grouped cross-validation."""

import argparse
import datetime
import os

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

from extract_features import (
    EMBEDDING_COLUMN,
    HF_BACKBONE_NAME,
    FEATURE_COLS,
    VISUAL_COLS,
    build_visual_backbone,
    build_features_cache,
    filter_short_runs,
    mask_to_segments,
    segment_iou,
    smooth_probabilities,
)
from engine.metrics import competition_f1

THRESHOLDS = [round(0.30 + 0.05 * index, 2) for index in range(11)]
MERGE_GAPS = [0, 1, 2]
MIN_LENS = [1, 2, 3]


def visual_matrix(frame, embedding_dim=None):
    if EMBEDDING_COLUMN not in frame.columns:
        if embedding_dim is None:
            return np.zeros((len(frame), 576), dtype=np.float32)
        return np.zeros((len(frame), embedding_dim), dtype=np.float32)
    values = frame[EMBEDDING_COLUMN].to_numpy()
    matrix = np.asarray([np.asarray(value, dtype=np.float32).reshape(-1) for value in values])
    if matrix.size == 0:
        return np.zeros((len(frame), embedding_dim or 576), dtype=np.float32)
    return matrix


def build_feature_matrix(frame, pca=None):
    base_cols = [
        column for column in FEATURE_COLS + VISUAL_COLS
        if column in frame.columns
    ]
    base = frame[base_cols].to_numpy(dtype=np.float32)
    if EMBEDDING_COLUMN not in frame.columns:
        return base
    embeddings = visual_matrix(frame)
    if pca is not None:
        visual = pca.transform(embeddings)
    else:
        visual = embeddings
    return np.concatenate([base, visual], axis=1)


def mask_from_segments(segments, steps):
    mask = np.zeros(steps, dtype=np.int64)
    for start, end in segments:
        first = max(0, int(np.floor(start)))
        last = min(steps, int(np.ceil(end)))
        mask[first:last] = 1
    return mask


def truth_segments(frame):
    duration = float(frame["duration"].iloc[0])
    labels = frame["label"].to_numpy(dtype=np.int64)
    segments = []
    index = 0
    while index < len(labels):
        if not labels[index]:
            index += 1
            continue
        end = index
        while end < len(labels) and labels[end]:
            end += 1
        segments.append([float(index), min(duration, float(end))])
        index = end
    return segments


def probabilities_to_segments(probabilities, threshold, merge_gap, min_len, duration):
    smoothed = smooth_probabilities(probabilities, window=3)
    mask = smoothed >= float(threshold)
    mask = filter_short_runs(mask, int(min_len))
    segments = mask_to_segments(mask, duration)
    if merge_gap > 0:
        merged = []
        for start, end in segments:
            if merged and float(start) - float(merged[-1][1]) <= float(merge_gap):
                merged[-1][1] = end
            else:
                merged.append([start, end])
        segments = merged
    return segments


def evaluate_oof(inference, threshold, merge_gap, min_len):
    all_ious = []
    found = 0.0
    actual_length = 0.0
    predicted_length = 0.0
    for video_id, result in inference.items():
        labels = result["labels"]
        segments = probabilities_to_segments(
            result["probabilities"],
            threshold,
            merge_gap,
            min_len,
            result["duration"],
        )
        predictions = mask_from_segments(segments, len(labels))
        from engine.metrics import overlap
        found += overlap(result["truth"], segments)
        actual_length += overlap(result["truth"], result["truth"])
        predicted_length += overlap(segments, segments)
        all_ious.append(segment_iou(segments, result["truth"]))
    total = actual_length + predicted_length
    f1 = 1.0 if total <= 0.0 else 2.0 * found / total
    positive_ious = [
        value for value, video in zip(all_ious, inference.values())
        if video["truth"]
    ]
    temporal_iou = float(np.mean(positive_ious)) if positive_ious else 0.0
    temporal_iou_all = float(np.mean(all_ious)) if all_ious else 0.0
    return {
        "threshold": float(threshold),
        "merge_gap": int(merge_gap),
        "min_len": int(min_len),
        "f1": float(f1),
        "temporal_iou": temporal_iou,
        "temporal_iou_all": temporal_iou_all,
        "score": float(f1 + temporal_iou),
    }


def make_model(num_leaves=12):
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=num_leaves,
        max_depth=-1,
        min_child_samples=100,
        colsample_bytree=0.7,
        class_weight="balanced",
        reg_lambda=1.0,
        random_state=42,
        n_jobs=8,
        verbosity=-1,
    )


def train(args):
    if args.force_features or not os.path.exists(args.cache):
        build_features_cache(
            metadata_path=args.metadata,
            videos_dir=args.videos_dir,
            cache_path=args.cache,
            limit=args.n_pos + args.n_neg,
            seed=args.seed,
            workers=args.workers,
            delete_videos=args.delete_videos,
            force=args.force_features,
            max_duration=args.max_duration,
        )

    frame = pd.read_pickle(args.cache)
    required = {"video_id", "person", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Feature cache missing columns: %s" % sorted(missing))

    video_ids = sorted(frame["video_id"].astype(str).unique())
    if len(video_ids) < args.min_videos:
        raise ValueError(
            "Not enough videos with features: %d (minimum %d)"
            % (len(video_ids), args.min_videos)
        )

    groups = {}
    by_video = {}
    for video_id in video_ids:
        video_frame = frame[
            frame["video_id"].astype(str) == video_id
        ].sort_values("second").reset_index(drop=True)
        by_video[video_id] = video_frame
        groups[video_id] = str(video_frame["person"].iloc[0])

    X = build_feature_matrix(frame)
    video_row_indices = {
        video_id: np.flatnonzero(
            frame["video_id"].astype(str).to_numpy() == video_id
        )
        for video_id in video_ids
    }
    y = frame["label"].to_numpy(dtype=np.int64)
    persons = np.asarray([groups[video_id] for video_id in video_ids])

    embedding_dim = visual_matrix(frame.iloc[:1]).shape[1]
    if EMBEDDING_COLUMN not in frame.columns:
        print("WARNING: cache has no MobileNet embeddings; visual PCA unavailable")

    splitter = GroupKFold(n_splits=min(5, len(set(persons))))
    if len(set(persons)) < 5:
        raise ValueError("Need at least 5 distinct people for 5-fold GroupKFold")

    oof_inference = {}
    fold_rows = []
    for fold, (train_index, valid_index) in enumerate(
        splitter.split(video_ids, np.zeros(len(video_ids)), persons),
        start=1,
    ):
        train_ids = [video_ids[index] for index in train_index]
        valid_ids = [video_ids[index] for index in valid_index]
        train_rows = np.concatenate(
            [video_row_indices[video_id] for video_id in train_ids]
        )
        valid_rows = np.concatenate(
            [video_row_indices[video_id] for video_id in valid_ids]
        )

        train_embeddings = visual_matrix(frame.iloc[train_rows])
        if EMBEDDING_COLUMN in frame.columns:
            components = min(24, train_embeddings.shape[0], train_embeddings.shape[1])
            pca = PCA(n_components=components)
            pca.fit(train_embeddings)
        else:
            pca = None

        X_train = build_feature_matrix(frame.iloc[train_rows], pca=pca)
        X_valid = build_feature_matrix(frame.iloc[valid_rows], pca=pca)
        model = make_model(num_leaves=args.num_leaves)
        model.fit(X_train, y[train_rows])

        for position, video_id in enumerate(valid_ids):
            indices = video_row_indices[video_id]
            if len(indices) == 0:
                continue
            probabilities = model.predict_proba(
                build_feature_matrix(frame.iloc[indices], pca=pca)
            )[:, 1]
            video_frame = by_video[video_id]
            oof_inference[video_id] = {
                "probabilities": probabilities,
                "labels": video_frame["label"].to_numpy(dtype=np.int64),
                "duration": float(video_frame["duration"].iloc[0]),
                "truth": truth_segments(video_frame),
            }
        fold_rows.append(
            {
                "fold": fold,
                "train_videos": len(train_ids),
                "valid_videos": len(valid_ids),
                "train_people": len(set(groups[id] for id in train_ids)),
                "valid_people": len(set(groups[id] for id in valid_ids)),
            }
        )
        print(
            "Fold %d: train=%d/%d people, valid=%d/%d people"
            % (
                fold,
                len(train_ids),
                len(set(groups[id] for id in train_ids)),
                len(valid_ids),
                len(set(groups[id] for id in valid_ids)),
            )
        )

    sweep = []
    for threshold in THRESHOLDS:
        for merge_gap in MERGE_GAPS:
            for min_len in MIN_LENS:
                sweep.append(
                    evaluate_oof(
                        oof_inference,
                        threshold,
                        merge_gap,
                        min_len,
                    )
                )
    sweep = sorted(
        sweep,
        key=lambda row: (row["score"], row["f1"], row["temporal_iou"]),
        reverse=True,
    )
    best = sweep[0]

    all_embeddings = visual_matrix(frame)
    if EMBEDDING_COLUMN in frame.columns:
        components = min(24, all_embeddings.shape[0], all_embeddings.shape[1])
        final_pca = PCA(n_components=components)
        final_pca.fit(all_embeddings)
    else:
        final_pca = None
    final_model = make_model(num_leaves=args.num_leaves)
    final_model.fit(build_feature_matrix(frame, pca=final_pca), y)

    backbone = build_visual_backbone(pretrained=True)
    backbone_state = {
        key: value.detach().cpu()
        for key, value in backbone.state_dict().items()
    }
    bundle = {
        "model": final_model,
        "pca": final_pca,
        "base_feature_cols": [
            column for column in FEATURE_COLS + VISUAL_COLS
            if column in frame.columns
        ],
        "visual_embedding_dim": int(embedding_dim),
        "backbone": HF_BACKBONE_NAME,
        "backbone_state_dict": backbone_state,
        "threshold": best["threshold"],
        "merge_gap": best["merge_gap"],
        "min_len": best["min_len"],
        "smoothing_window": 3,
        "feature_version": 2,
        "num_leaves": int(args.num_leaves),
        "colsample_bytree": 0.7,
        "low_thresh": 0.35,
        "switch_cost": 0.5,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "cv_summary": {
            "folds": fold_rows,
            "f1": best["f1"],
            "temporal_iou": best["temporal_iou"],
            "temporal_iou_all": best["temporal_iou_all"],
            "top_configs": sweep[:15],
        },
    }
    joblib.dump(bundle, args.model_out)
    size_mb = os.path.getsize(args.model_out) / (1024.0 * 1024.0)

    print("\n=== 5-fold GroupKFold summary ===")
    print("Videos: %d | People: %d | Rows: %d" % (
        len(video_ids),
        len(set(persons)),
        len(frame),
    ))
    print("Out-of-fold F1: %.4f" % best["f1"])
    print("Out-of-fold Temporal IoU (positive): %.4f" % best["temporal_iou"])
    print("Out-of-fold Temporal IoU (all): %.4f" % best["temporal_iou_all"])
    print("Selected threshold/merge_gap/min_len: %.2f/%d/%d" % (
        best["threshold"],
        best["merge_gap"],
        best["min_len"],
    ))
    print("LightGBM num_leaves: %d | colsample_bytree: 0.7" % args.num_leaves)
    print("Top configurations:")
    for row in sweep[:15]:
        print(
            "  threshold=%.2f merge_gap=%d min_len=%d F1=%.4f tIoU=%.4f"
            % (
                row["threshold"],
                row["merge_gap"],
                row["min_len"],
                row["f1"],
                row["temporal_iou"],
            )
        )
    print("Saved %s (%.2f MB)" % (args.model_out, size_mb))
    return bundle


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train RedHanded LightGBM")
    parser.add_argument("--metadata", default="train.json")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--videos-dir", default="videos")
    parser.add_argument("--model-out", default="model.joblib")
    parser.add_argument("--n-pos", type=int, default=400)
    parser.add_argument("--n-neg", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--delete-videos", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--min-videos", type=int, default=20)
    parser.add_argument("--num-leaves", type=int, choices=[8, 12], default=12)
    return parser.parse_args(argv)


if __name__ == "__main__":
    arguments = parse_args()
    train(arguments)
