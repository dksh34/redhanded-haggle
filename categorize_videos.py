"""Categorize training videos and train a video-level category model.

Categories are based on the share of the video labeled as slacking:

- good: no slacking segment
- good_half_bad: some slacking, at most 50% of the duration
- bad: slacking covers more than 50% of the duration

The classifier is a separate video-level model. It does not change the
temporal segmentation predictor.
"""

import argparse
import json

import numpy as np
import pandas as pd

from engine.router import video_summary
from extract_features import (
    FEATURE_COLS,
    TEMPORAL_COLS,
    enrich_context,
)

CATEGORIES = ("good", "good_half_bad", "bad")
CATEGORY_TO_INDEX = {name: index for index, name in enumerate(CATEGORIES)}
HALF_BAD_LIMIT = 0.5


def category_for_record(record):
    """Return (category, slack_seconds, slack_fraction) for one metadata row."""
    duration = float(record.get("duration") or 0.0)
    segments = record.get("segments") or []
    slack_seconds = 0.0
    for segment in segments:
        if len(segment) < 2:
            continue
        start = float(segment[0])
        end = float(segment[1])
        if end > start:
            slack_seconds += end - start
    if duration > 0.0:
        slack_seconds = min(slack_seconds, duration)
        fraction = slack_seconds / duration
    else:
        fraction = 1.0 if slack_seconds > 0.0 else 0.0
    if fraction <= 0.0:
        category = "good"
    elif fraction <= HALF_BAD_LIMIT:
        category = "good_half_bad"
    else:
        category = "bad"
    return category, float(slack_seconds), float(fraction)


def build_category_table(metadata_path, extracted_ids=None):
    with open(metadata_path, "r") as handle:
        records = json.load(handle)
    rows = []
    for record in records:
        video_id = str(record.get("id", ""))
        category, slack_seconds, fraction = category_for_record(record)
        rows.append(
            {
                "id": video_id,
                "person": str(record.get("person", "")),
                "duration": float(record.get("duration") or 0.0),
                "slack_seconds": round(slack_seconds, 4),
                "slack_fraction": round(fraction, 6),
                "category": category,
                "extracted": bool(
                    extracted_ids is not None and video_id in extracted_ids
                ),
            }
        )
    return pd.DataFrame(rows)


def video_feature_matrix(cache_path, video_ids):
    """Build one summary vector per video from the per-second feature cache."""
    frame = pd.read_pickle(cache_path)
    frame_ids = set(frame["video_id"].astype(str))
    wanted = set(str(video_id) for video_id in video_ids)
    columns = [
        column
        for column in FEATURE_COLS + TEMPORAL_COLS
        if column in frame.columns
    ]
    rows = []
    kept_ids = []
    for video_id, group in frame.groupby("video_id", sort=False):
        video_id = str(video_id)
        if video_id not in wanted or video_id not in frame_ids:
            continue
        group = group.sort_values("second").reset_index(drop=True)
        try:
            group = enrich_context(group.copy())
        except Exception:
            group = group.copy()
        matrix = group[columns].to_numpy(dtype=np.float32)
        scalar_cols = [
            column for column in FEATURE_COLS if column in group.columns
        ]
        temporal_cols = [
            column for column in TEMPORAL_COLS if column in group.columns
        ]
        scalars = group[scalar_cols].to_numpy(dtype=np.float32)
        temporal = group[temporal_cols].to_numpy(dtype=np.float32)
        duration = (
            float(group["duration"].iloc[0])
            if "duration" in group.columns
            else float(len(group))
        )
        summary = video_summary(scalars, temporal, duration)
        quantiles = np.quantile(
            matrix,
            [0.05, 0.25, 0.5, 0.75, 0.95],
            axis=0,
        ).reshape(-1)
        rows.append(np.concatenate([summary, quantiles]).astype(np.float32))
        kept_ids.append(video_id)
    if not rows:
        return np.zeros((0, 1), dtype=np.float32), []
    return np.vstack(rows), kept_ids


def train_category_model(
    features,
    labels,
    groups,
    folds=5,
    seed=42,
    target_low=0.90,
    target_high=0.94,
    max_trees=1200,
):
    """Train a 3-class model and report grouped CV plus training accuracy."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    group_values = np.asarray(groups)
    splitter = GroupKFold(n_splits=int(folds))
    splits = list(splitter.split(x, y, group_values))

    # Fit one model per fold, then choose a tree count by grouped CV.
    fold_models = []
    best_cv = -1.0
    best_iteration = 1
    checkpoints = list(range(50, max_trees + 1, 50))
    for train_index, valid_index in splits:
        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=max_trees,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.7,
            class_weight="balanced",
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        )
        model.fit(x[train_index], y[train_index])
        fold_models.append((model, train_index, valid_index))

    for iteration in checkpoints:
        oof = np.zeros_like(y)
        for model, _, valid_index in fold_models:
            oof[valid_index] = model.predict(
                x[valid_index], num_iteration=iteration
            )
        score = float((oof == y).mean())
        if score > best_cv:
            best_cv = score
            best_iteration = iteration

    # Train the final model on every extracted video. Pick the smallest tree
    # count whose training accuracy is inside the requested range.
    final_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=max_trees,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.7,
        class_weight="balanced",
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
    )
    final_model.fit(x, y)
    train_scores = []
    for iteration in range(10, max_trees + 1, 10):
        predicted = final_model.predict(x, num_iteration=iteration)
        train_scores.append((iteration, float((predicted == y).mean())))
    chosen_iteration = best_iteration
    for iteration, score in train_scores:
        if target_low <= score <= target_high:
            chosen_iteration = iteration
            break
    else:
        for iteration, score in train_scores:
            if score >= target_low:
                chosen_iteration = iteration
                break
    train_accuracy = float(
        (final_model.predict(x, num_iteration=chosen_iteration) == y).mean()
    )
    chosen_oof = np.zeros_like(y)
    for model, _, valid_index in fold_models:
        chosen_oof[valid_index] = model.predict(
            x[valid_index], num_iteration=chosen_iteration
        )
    cv_at_chosen = float((chosen_oof == y).mean())

    return {
        "model": final_model,
        "best_iteration": int(best_iteration),
        "cv_accuracy": float(best_cv),
        "chosen_iteration": int(chosen_iteration),
        "train_accuracy": train_accuracy,
        "cv_accuracy_at_chosen": cv_at_chosen,
        "oof_accuracy_at_best": float(best_cv),
        "folds": int(folds),
        "n_videos": int(len(y)),
        "counts": {
            CATEGORIES[index]: int((y == index).sum())
            for index in range(len(CATEGORIES))
        },
        "fold_models": fold_models,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Categorize videos and train a video-level category model"
    )
    parser.add_argument("--metadata", default="train.json")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--out-csv", default="video_categories.csv")
    parser.add_argument("--model-out", default="category_model.txt")
    parser.add_argument("--meta-out", default="category_meta.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-low", type=float, default=0.90)
    parser.add_argument("--target-high", type=float, default=0.94)
    parser.add_argument("--max-trees", type=int, default=1200)
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Only write the category table; skip classifier training",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    extracted_ids = None
    try:
        cache_frame = pd.read_pickle(args.cache)
        extracted_ids = set(cache_frame["video_id"].astype(str))
        category_table = build_category_table(args.metadata, extracted_ids)
    except Exception:
        category_table = build_category_table(args.metadata, None)
    category_table.to_csv(args.out_csv, index=False)
    extracted = category_table[category_table["extracted"]].reset_index(drop=True)
    print(
        "All metadata: %d videos | good %d | good_half_bad %d | bad %d"
        % (
            len(category_table),
            int((category_table["category"] == "good").sum()),
            int((category_table["category"] == "good_half_bad").sum()),
            int((category_table["category"] == "bad").sum()),
        ),
        flush=True,
    )
    print(
        "Extracted: %d videos | good %d | good_half_bad %d | bad %d"
        % (
            len(extracted),
            int((extracted["category"] == "good").sum()),
            int((extracted["category"] == "good_half_bad").sum()),
            int((extracted["category"] == "bad").sum()),
        ),
        flush=True,
    )
    if args.train_only:
        return
    features, video_ids = video_feature_matrix(
        args.cache, extracted["id"].astype(str).tolist()
    )
    lookup = extracted.set_index("id")["category"].to_dict()
    labels = np.asarray(
        [CATEGORY_TO_INDEX[lookup[video_id]] for video_id in video_ids],
        dtype=np.int32,
    )
    groups = (
        extracted.set_index("id")
        .loc[video_ids, "person"]
        .astype(str)
        .tolist()
    )
    result = train_category_model(
        features,
        labels,
        groups,
        folds=args.folds,
        seed=args.seed,
        target_low=args.target_low,
        target_high=args.target_high,
        max_trees=args.max_trees,
    )
    result["model"].booster_.save_model(
        args.model_out, num_iteration=result["chosen_iteration"]
    )
    meta = {
        "categories": list(CATEGORIES),
        "half_bad_limit": HALF_BAD_LIMIT,
        "n_videos": result["n_videos"],
        "counts": result["counts"],
        "folds": result["folds"],
        "cv_accuracy": result["cv_accuracy"],
        "best_iteration": result["best_iteration"],
        "chosen_iteration": result["chosen_iteration"],
        "train_accuracy": result["train_accuracy"],
        "cv_accuracy_at_chosen": result["cv_accuracy_at_chosen"],
        "target_accuracy": [args.target_low, args.target_high],
        "model_file": args.model_out,
    }
    with open(args.meta_out, "w") as handle:
        json.dump(meta, handle, indent=2)
    print(
        "Grouped CV accuracy: %.4f at %d trees"
        % (result["cv_accuracy"], result["best_iteration"]),
        flush=True,
    )
    print(
        "Grouped CV accuracy at chosen trees: %.4f"
        % result["cv_accuracy_at_chosen"],
        flush=True,
    )
    print(
        "Training accuracy: %.4f at %d trees (target %.2f-%.2f)"
        % (
            result["train_accuracy"],
            result["chosen_iteration"],
            args.target_low,
            args.target_high,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
