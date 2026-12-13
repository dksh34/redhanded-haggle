"""Train a per-second Caught Slacking classifier.

The model is a LightGBM binary classifier trained on visual/temporal features
from extract_features.py.  Validation is grouped by person so the measured
performance matches the unseen-people test split.
"""

import argparse
import datetime
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from extract_features import (
    FEATURE_COLS,
    FEATURE_VERSION,
    SMOOTH_WINDOW,
    filter_short_runs,
    mask_to_segments,
    segment_iou,
    smooth_probabilities,
)

DEFAULT_THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(11)]
DEFAULT_MIN_LENS = [1, 2, 3, 4, 5, 6]


def load_training_frame(cache_path):
    """Load and lightly clean the cached per-second features."""
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            "Feature cache not found: %s. Run extract_features.py first." % cache_path
        )
    frame = pd.read_pickle(cache_path)
    if frame.empty:
        raise ValueError("Feature cache is empty")

    required = ["video_id", "person", "second", "label"] + FEATURE_COLS
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError("Missing columns in feature cache: %s" % ", ".join(missing))

    frame = frame.copy()
    frame = frame.sort_values(["video_id", "second"]).reset_index(drop=True)
    feature_values = frame[FEATURE_COLS].to_numpy(dtype=float)
    finite_rows = np.isfinite(feature_values).all(axis=1)
    if not finite_rows.all():
        print("Dropping %d rows with non-finite features" % int((~finite_rows).sum()))
        frame = frame.loc[finite_rows].reset_index(drop=True)

    for video_id, group in frame.groupby("video_id", sort=False):
        seconds = group["second"].to_numpy(dtype=int)
        if len(seconds) == 0 or not np.array_equal(seconds, np.arange(len(seconds))):
            raise ValueError(
                "Video %s has non-contiguous seconds; rebuild the feature cache"
                % video_id
            )
    return frame


def load_ground_truth(metadata_path):
    """Map video id to clamped ground-truth segments for exact temporal IoU."""
    if not os.path.exists(metadata_path):
        return {}
    with open(metadata_path, "r") as handle:
        records = json.load(handle)
    truth = {}
    for record in records:
        duration = float(record.get("duration", 0.0))
        segments = []
        for start, end in record.get("segments", []):
            start = max(0.0, float(start))
            end = min(duration, float(end))
            if end > start:
                segments.append([start, end])
        truth[str(record["id"])] = segments
    return truth


def split_by_person(frame, test_size=0.2, seed=42):
    """Group split by person, returning positional row indices."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, val_idx = next(
        splitter.split(frame, groups=frame["person"].astype(str))
    )
    return train_idx, val_idx


def make_model(
    seed=42,
    n_estimators=200,
    learning_rate=0.04,
    num_leaves=4,
    min_child_samples=100,
):
    """Shallow, regularized LightGBM classifier with balanced class weights."""
    return LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_depth=-1,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def evaluate_thresholds(
    frame,
    val_idx,
    model,
    thresholds,
    min_lens,
    ground_truth=None,
    smoothing_window=SMOOTH_WINDOW,
):
    """Evaluate frame F1 and temporal IoU for a grid of post-processing rules.

    F1 treats every second as a sample.  temporal_iou_positive averages IoU over
    validation videos that actually contain a slacking event; videos with no
    ground truth are scored with the usual empty/empty = 1 convention in the
    overall IoU column.
    """
    val_frame = frame.iloc[val_idx].copy()
    feature_matrix = val_frame[FEATURE_COLS].to_numpy(dtype=float)
    probabilities = model.predict_proba(feature_matrix)[:, 1]
    val_frame["probability"] = probabilities

    videos = []
    for video_id, group in val_frame.groupby("video_id", sort=False):
        group = group.sort_values("second")
        smoothed = smooth_probabilities(
            group["probability"].to_numpy(), window=smoothing_window
        )
        videos.append(
            {
                "video_id": video_id,
                "duration": float(group["duration"].iloc[0]),
                "truth_labels": group["label"].to_numpy(dtype=int),
                "ground_truth": (ground_truth or {}).get(str(video_id)),
                "smoothed": smoothed,
            }
        )

    results = []
    total_positive_seconds = int((val_frame["label"] == 1).sum())
    for threshold in thresholds:
        for min_len in min_lens:
            true_all = []
            pred_all = []
            iou_all = []
            iou_positive = []

            for video in videos:
                truth = video["truth_labels"]
                mask = video["smoothed"] >= threshold
                mask = filter_short_runs(mask, min_len)
                pred = mask.astype(int)

                true_all.append(truth)
                pred_all.append(pred)

                duration = video["duration"]
                truth_segments = video["ground_truth"]
                if truth_segments is None:
                    truth_segments = mask_to_segments(truth.astype(bool), duration)
                pred_segments = mask_to_segments(mask, duration)
                iou = segment_iou(pred_segments, truth_segments)
                iou_all.append(iou)
                if truth_segments:
                    iou_positive.append(iou)

            y_true = np.concatenate(true_all)
            y_pred = np.concatenate(pred_all)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            positive_iou = float(np.mean(iou_positive)) if iou_positive else 0.0
            overall_iou = float(np.mean(iou_all)) if iou_all else 0.0
            score = f1 + positive_iou

            results.append(
                {
                    "threshold": float(threshold),
                    "min_len": int(min_len),
                    "f1": float(f1),
                    "precision": float(precision),
                    "recall": float(recall),
                    "temporal_iou": positive_iou,
                    "temporal_iou_all": overall_iou,
                    "score": float(score),
                }
            )

    results = pd.DataFrame(results)
    results = results.sort_values(
        ["score", "f1", "temporal_iou"], ascending=False
    ).reset_index(drop=True)

    selected = results.iloc[0].to_dict()
    summary = {
        "positive_seconds": total_positive_seconds,
        "val_videos": len(videos),
        "positive_videos": int(sum(1 for v in videos if v["truth_labels"].sum() > 0)),
        "results": results,
    }
    return selected, summary


def format_notes(
    frame,
    train_idx,
    val_idx,
    model,
    selected,
    summary,
    args,
    elapsed,
    thresholds,
    min_lens,
):
    """Build the Markdown block appended to NOTES.md."""
    train_frame = frame.iloc[train_idx]
    val_frame = frame.iloc[val_idx]
    train_videos = train_frame["video_id"].nunique()
    val_videos = val_frame["video_id"].nunique()
    train_people = train_frame["person"].nunique()
    val_people = val_frame["person"].nunique()
    train_positive = int((train_frame["label"] == 1).sum())
    val_positive = int((val_frame["label"] == 1).sum())

    results = summary["results"]
    lines = []
    lines.append("")
    lines.append("## Training run: %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("")
    lines.append("- Rows: **%d** (%d videos, %d people)" % (len(frame), frame["video_id"].nunique(), frame["person"].nunique()))
    lines.append("- Train: **%d rows**, %d videos, %d people, %d positive seconds" % (len(train_frame), train_videos, train_people, train_positive))
    lines.append("- Validation: **%d rows**, %d videos, %d people, %d positive seconds" % (len(val_frame), val_videos, val_people, val_positive))
    lines.append("- Positive videos in validation: **%d/%d**" % (summary["positive_videos"], summary["val_videos"]))
    lines.append("- Split: GroupShuffleSplit by person, test_size=%.2f, seed=%d" % (args.test_size, args.seed))
    lines.append(
        "- Model: LightGBM, n_estimators=%d, learning_rate=%.3f, num_leaves=%d, min_child_samples=%d, class_weight='balanced'"
        % (
            args.n_estimators,
            args.learning_rate,
            args.num_leaves,
            args.min_child_samples,
        )
    )
    lines.append("- Smoothing window: %d seconds (centered)" % SMOOTH_WINDOW)
    lines.append(
        "- Search grid: thresholds %s, min segment lengths %s seconds"
        % (list(thresholds), list(min_lens))
    )
    lines.append("- Runtime: %.1f seconds" % elapsed)
    lines.append("")
    lines.append("### Top post-processing configurations")
    lines.append("")
    lines.append("| threshold | min_len | F1 | precision | recall | tIoU (positive videos) | tIoU (all) | selection score |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in results.head(12).iterrows():
        lines.append(
            "| %.2f | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |"
            % (
                row["threshold"],
                row["min_len"],
                row["f1"],
                row["precision"],
                row["recall"],
                row["temporal_iou"],
                row["temporal_iou_all"],
                row["score"],
            )
        )
    lines.append("")
    lines.append("### Selected configuration")
    lines.append("")
    lines.append("- Threshold: **%.2f**" % selected["threshold"])
    lines.append("- Minimum segment length: **%d s**" % selected["min_len"])
    lines.append("- Validation F1: **%.4f**" % selected["f1"])
    lines.append("- Validation precision / recall: **%.4f / %.4f**" % (selected["precision"], selected["recall"]))
    lines.append("- Temporal IoU on positive videos: **%.4f**" % selected["temporal_iou"])
    lines.append("- Temporal IoU over all videos: **%.4f**" % selected["temporal_iou_all"])
    lines.append("")

    importances = getattr(model, "feature_importances_", None)
    if importances is not None:
        pairs = sorted(zip(FEATURE_COLS, importances), key=lambda item: item[1], reverse=True)
        lines.append("### Feature importance (split gain)")
        lines.append("")
        for name, value in pairs:
            lines.append("- %s: %d" % (name, int(value)))
        lines.append("")

    lines.append("### Observations")
    lines.append("")
    lines.append(
        "- The person-grouped split is the important guardrail here: random row splits would leak the same person's screen and idle patterns into validation."
    )
    lines.append(
        "- The selected rule balances frame-level F1 with temporal overlap; the selection score is F1 + tIoU(positive videos)."
    )
    if selected["recall"] < 0.5:
        lines.append(
            "- Recall is low at the selected point, so the conservative threshold may miss short or subtle idle periods. Lowering the threshold raises recall but adds false positives."
        )
    else:
        lines.append(
            "- Recall is reasonable at the selected point, which matters because a missed slacking segment costs recall directly."
        )
    if selected["temporal_iou"] < 0.35:
        lines.append(
            "- Temporal boundaries are coarse because predictions are on a one-second grid; the 3-second smoother also blurs isolated events."
        )
    lines.append(
        "- Features are deliberately cheap and global (brightness, motion, edges, saturation). They separate code editors from video/browser content, but cannot read window titles, so some idle-looking activity will be ambiguous."
    )
    lines.append(
        "- Threshold and minimum-length selection used the same person-grouped validation split that produced the reported metrics, so those numbers are mildly optimistic. A nested person split would be the stricter next step."
    )
    if args.max_duration is not None:
        lines.append(
            "- Training videos were capped at %.0f seconds to fit the available disk while keeping a broad duration range; longer test videos rely on the per-second features and relative-position signal." % args.max_duration
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Caught Slacking model")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--metadata", default="train.json")
    parser.add_argument("--model-out", default="model.joblib")
    parser.add_argument("--notes", default="NOTES.md")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--num-leaves", type=int, default=4)
    parser.add_argument("--min-child-samples", type=int, default=100)
    parser.add_argument("--max-duration", type=float, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    start_time = time.time()

    frame = load_training_frame(args.cache)
    print("Loaded %d rows from %s" % (len(frame), args.cache))

    train_idx, val_idx = split_by_person(frame, args.test_size, args.seed)
    train_frame = frame.iloc[train_idx]
    val_frame = frame.iloc[val_idx]
    print(
        "Train: %d rows / %d videos / %d people"
        % (len(train_frame), train_frame["video_id"].nunique(), train_frame["person"].nunique())
    )
    print(
        "Validation: %d rows / %d videos / %d people"
        % (len(val_frame), val_frame["video_id"].nunique(), val_frame["person"].nunique())
    )

    if train_frame["label"].nunique() < 2:
        raise ValueError("Training split needs both positive and negative seconds")
    if val_frame["label"].nunique() < 2:
        raise ValueError("Validation split needs both positive and negative seconds")
    if int(val_frame["label"].sum()) == 0:
        raise ValueError("Validation split has no positive seconds; choose another seed")

    model = make_model(
        seed=args.seed,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
    )
    model.fit(
        train_frame[FEATURE_COLS].to_numpy(dtype=float),
        train_frame["label"].to_numpy(dtype=int),
    )
    print("Model trained")

    ground_truth = load_ground_truth(args.metadata)
    selected, summary = evaluate_thresholds(
        frame,
        val_idx,
        model,
        DEFAULT_THRESHOLDS,
        DEFAULT_MIN_LENS,
        ground_truth=ground_truth,
        smoothing_window=SMOOTH_WINDOW,
    )
    print(
        "Selected threshold=%.2f min_len=%d F1=%.4f tIoU_pos=%.4f"
        % (
            selected["threshold"],
            selected["min_len"],
            selected["f1"],
            selected["temporal_iou"],
        )
    )

    bundle = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "threshold": float(selected["threshold"]),
        "min_len": int(selected["min_len"]),
        "smoothing_window": SMOOTH_WINDOW,
        "feature_version": FEATURE_VERSION,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, args.model_out)
    print("Saved model bundle to %s" % args.model_out)

    elapsed = time.time() - start_time
    notes_block = format_notes(
        frame,
        train_idx,
        val_idx,
        model,
        selected,
        summary,
        args,
        elapsed,
        DEFAULT_THRESHOLDS,
        DEFAULT_MIN_LENS,
    )
    with open(args.notes, "a") as handle:
        handle.write(notes_block)
    print("Appended results to %s" % args.notes)
    return bundle


if __name__ == "__main__":
    main()
