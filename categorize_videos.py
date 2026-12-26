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
import os
import pickle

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


def select_reference_videos(category_table, metadata_path=None, per_category=10):
    """Pick deterministic reference videos across each category."""
    records = {}
    if metadata_path and os.path.isfile(metadata_path):
        with open(metadata_path, "r") as handle:
            for record in json.load(handle):
                records[str(record.get("id", ""))] = record
    pool = category_table[category_table["extracted"].astype(bool)]
    rows = []
    for category in CATEGORIES:
        part = pool[pool["category"] == category].copy()
        part = part.sort_values(
            ["slack_fraction", "duration", "id"]
        ).reset_index(drop=True)
        if part.empty:
            continue
        if len(part) <= int(per_category):
            chosen = part
        else:
            positions = np.linspace(
                0, len(part) - 1, int(per_category)
            ).round().astype(int)
            chosen = part.iloc[np.unique(positions)]
        for _, row in chosen.iterrows():
            record = records.get(str(row["id"]), {})
            rows.append(
                {
                    "id": str(row["id"]),
                    "category": str(row["category"]),
                    "person": str(row["person"]),
                    "duration": float(row["duration"]),
                    "slack_seconds": float(row["slack_seconds"]),
                    "slack_fraction": float(row["slack_fraction"]),
                    "video_url": str(record.get("video_url", "")),
                    "segments": json.dumps(record.get("segments") or []),
                }
            )
    return pd.DataFrame(rows)


MOTION_BINS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.01)


def _longest_true_run(mask):
    best = 0
    current = 0
    for value in np.asarray(mask, dtype=bool).reshape(-1):
        if value:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return float(best)


def extra_video_features(group, duration):
    """Activity-shape features that separate good and partially bad videos."""
    motion = group["motion"].to_numpy(dtype=np.float32)
    motion = np.nan_to_num(motion, nan=0.0, posinf=0.0, neginf=0.0)
    steps = max(int(motion.shape[0]), 1)
    features = []
    histogram, _ = np.histogram(np.clip(motion, 0.0, 1.0), bins=MOTION_BINS)
    features.extend((histogram / float(steps)).astype(np.float32).tolist())
    for threshold in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        low = motion <= threshold
        features.append(float(low.mean()))
        features.append(float((~low).mean()))
    for threshold in (0.005, 0.01, 0.05, 0.1):
        low = motion <= threshold
        features.append(_longest_true_run(low) / float(steps))
        features.append(_longest_true_run(~low) / float(steps))
    for threshold in (0.01, 0.05, 0.1):
        active = motion > threshold
        if steps > 1:
            starts = int(
                np.sum(active & ~np.roll(active, 1))
            )
        else:
            starts = int(active.sum())
        features.append(float(starts) / float(steps))
    centered = motion - float(motion.mean())
    denom = float(np.dot(centered, centered)) + 1e-8
    for lag in (1, 3, 5, 10, 30):
        if steps > lag:
            features.append(
                float(np.dot(centered[lag:], centered[:-lag]) / denom)
            )
        else:
            features.append(0.0)
    features.extend(
        [
            float(np.log1p(max(float(duration), 0.0))),
            float(steps),
            float(duration),
            float(motion.mean()),
            float(np.percentile(motion, 99)),
        ]
    )
    if steps > 1:
        positions = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        weights = motion + 1e-6
        features.append(
            float(np.sum(positions * weights) / np.sum(weights))
        )
    else:
        features.append(0.0)
    return np.asarray(features, dtype=np.float32)


def video_category_features(group, duration=None):
    """Build one feature vector for one video frame table."""
    group = group.sort_values("second").reset_index(drop=True)
    try:
        group = enrich_context(group.copy())
    except Exception:
        group = group.copy()
    columns = []
    for column in FEATURE_COLS + TEMPORAL_COLS:
        if column in group.columns and column not in columns:
            columns.append(column)
    scalar_cols = [
        column for column in FEATURE_COLS if column in group.columns
    ]
    temporal_cols = [
        column for column in TEMPORAL_COLS if column in group.columns
    ]
    if not columns or not scalar_cols or "motion" not in group.columns:
        return None
    matrix = group[columns].to_numpy(dtype=np.float32)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    if matrix.shape[0] == 0:
        return None
    scalars = np.nan_to_num(
        group[scalar_cols].to_numpy(dtype=np.float32), nan=0.0
    )
    temporal = (
        np.nan_to_num(
            group[temporal_cols].to_numpy(dtype=np.float32), nan=0.0
        )
        if temporal_cols
        else np.zeros((matrix.shape[0], 0), dtype=np.float32)
    )
    if duration is None:
        if "duration" in group.columns:
            duration = float(group["duration"].iloc[0])
        else:
            duration = float(matrix.shape[0])
    duration = float(duration)
    summary = video_summary(scalars, temporal, duration)
    quantiles = np.quantile(
        matrix, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0
    ).reshape(-1)
    extra = extra_video_features(group, duration)
    return np.concatenate(
        [summary, quantiles, extra]
    ).astype(np.float32)


def video_feature_matrix(cache_path, video_ids):
    """Build one feature vector per video from the per-second feature cache."""
    frame = pd.read_pickle(cache_path)
    wanted = set(str(video_id) for video_id in video_ids)
    rows = []
    kept_ids = []
    for video_id, group in frame.groupby("video_id", sort=False):
        video_id = str(video_id)
        if video_id not in wanted:
            continue
        features = video_category_features(group)
        if features is None:
            continue
        rows.append(features)
        kept_ids.append(video_id)
    if not rows:
        return np.zeros((0, 1), dtype=np.float32), []
    return np.vstack(rows), kept_ids


def _category_lgbm_params(seed, max_trees):
    return {
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": int(max_trees),
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": 40,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "class_weight": "balanced",
        "reg_lambda": 10.0,
        "random_state": int(seed),
        "n_jobs": 8,
        "verbosity": -1,
    }


def category_metrics(labels, probabilities):
    from sklearn.metrics import f1_score, log_loss

    predictions = np.asarray(probabilities).argmax(axis=1)
    accuracy = float((predictions == labels).mean())
    macro_f1 = float(f1_score(labels, predictions, average="macro"))
    try:
        logloss = float(log_loss(labels, probabilities, labels=[0, 1, 2]))
    except ValueError:
        logloss = float("nan")
    confusion = [[0] * 3 for _ in range(3)]
    for truth, guess in zip(labels, predictions):
        confusion[int(truth)][int(guess)] += 1
    per_class = {}
    for index, name in enumerate(CATEGORIES):
        true_positive = confusion[index][index]
        predicted_total = sum(confusion[row][index] for row in range(3))
        actual_total = sum(confusion[index])
        precision = true_positive / predicted_total if predicted_total else 0.0
        recall = true_positive / actual_total if actual_total else 0.0
        per_class[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "support": int(actual_total),
        }
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "logloss": logloss,
        "confusion": confusion,
        "per_class": per_class,
    }


def fit_good_calibrator(labels, probabilities):
    """Platt-calibrate the good-vs-rest probability for gating."""
    from handy_mechanics.decoding import make_logistic_regression

    good = (np.asarray(labels) == 0).astype(np.int32)
    probability = np.clip(
        np.asarray(probabilities, dtype=np.float64)[:, 0],
        1e-5,
        1.0 - 1e-5,
    )
    logit = np.log(probability / (1.0 - probability)).reshape(-1, 1)
    model = make_logistic_regression(alpha=1.0, max_iter=500, solver="lbfgs")
    model.fit(logit, good)
    return {
        "slope": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0]),
    }


def train_category_model(
    features,
    labels,
    groups,
    folds=5,
    seed=42,
    target_low=0.90,
    target_high=0.94,
    max_trees=1000,
    seeds=(42, 1, 2),
):
    """Train a 3-class model with person-grouped CV and macro-F1 selection."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    group_values = np.asarray(groups)
    splitter = GroupKFold(n_splits=int(folds))
    splits = list(splitter.split(x, y, group_values))
    seeds = tuple(int(value) for value in seeds)
    fold_models = []
    for seed_index, current_seed in enumerate(seeds):
        for fold_index, (train_index, valid_index) in enumerate(splits):
            model = lgb.LGBMClassifier(
                **_category_lgbm_params(current_seed, max_trees)
            )
            model.fit(x[train_index], y[train_index])
            fold_models.append((model, valid_index))
            print(
                "  category seed %d fold %d trained"
                % (seed_index + 1, fold_index + 1),
                flush=True,
            )
    best = None
    for iteration in range(100, max_trees + 1, 50):
        oof = np.zeros((len(y), 3), dtype=np.float64)
        for model, valid_index in fold_models:
            oof[valid_index] += model.predict_proba(
                x[valid_index], num_iteration=iteration
            ) / float(len(seeds))
        metrics = category_metrics(y, oof)
        key = (metrics["macro_f1"], metrics["accuracy"], -metrics["logloss"])
        if best is None or key > best[0]:
            best = (key, int(iteration), metrics, oof)
    _, chosen_iteration, metrics, oof_probability = best
    good_calibrator = fit_good_calibrator(y, oof_probability)
    final_models = []
    for current_seed in seeds:
        final_model = lgb.LGBMClassifier(
            **_category_lgbm_params(current_seed, chosen_iteration)
        )
        final_model.fit(x, y)
        final_models.append(final_model)
    train_probability = np.mean(
        [
            model.predict_proba(x, num_iteration=chosen_iteration)
            for model in final_models
        ],
        axis=0,
    )
    train_metrics = category_metrics(y, train_probability)
    print(
        "Category grouped CV: accuracy %.4f | macro F1 %.4f | logloss %.4f"
        % (
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["logloss"],
        ),
        flush=True,
    )
    print(
        "Category training: accuracy %.4f | macro F1 %.4f"
        % (train_metrics["accuracy"], train_metrics["macro_f1"]),
        flush=True,
    )
    print(
        "Category confusion (rows=true): %s" % metrics["confusion"],
        flush=True,
    )
    return {
        "models": final_models,
        "seeds": list(seeds),
        "best_iteration": int(chosen_iteration),
        "chosen_iteration": int(chosen_iteration),
        "fold_iterations": [int(chosen_iteration) for _ in fold_models],
        "good_calibrator": good_calibrator,
        "cv": metrics,
        "cv_accuracy": metrics["accuracy"],
        "cv_macro_f1": metrics["macro_f1"],
        "cv_logloss": metrics["logloss"],
        "cv_accuracy_at_chosen": metrics["accuracy"],
        "oof_probability": oof_probability,
        "train": train_metrics,
        "train_accuracy": train_metrics["accuracy"],
        "train_macro_f1": train_metrics["macro_f1"],
        "folds": int(folds),
        "n_videos": int(len(y)),
        "counts": {
            CATEGORIES[index]: int((y == index).sum())
            for index in range(len(CATEGORIES))
        },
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
    parser.add_argument("--reference-out", default="reference_videos.csv")
    parser.add_argument("--oof-out", default=None)
    parser.add_argument("--references-per-category", type=int, default=10)
    parser.add_argument("--merge-gamma", type=float, default=1.0)
    parser.add_argument("--merge-floor", type=float, default=0.0)
    parser.add_argument("--disable-merge", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-low", type=float, default=0.90)
    parser.add_argument("--target-high", type=float, default=0.94)
    parser.add_argument("--max-trees", type=int, default=1500)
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
    reference_table = select_reference_videos(
        category_table,
        metadata_path=args.metadata,
        per_category=args.references_per_category,
    )
    reference_table.to_csv(args.reference_out, index=False)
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
    reference_ids = set(reference_table["id"].astype(str))
    train_table = extracted[
        ~extracted["id"].astype(str).isin(reference_ids)
    ].reset_index(drop=True)
    features, video_ids = video_feature_matrix(
        args.cache, train_table["id"].astype(str).tolist()
    )
    lookup = train_table.set_index("id")["category"].to_dict()
    labels = np.asarray(
        [CATEGORY_TO_INDEX[lookup[video_id]] for video_id in video_ids],
        dtype=np.int32,
    )
    groups = (
        train_table.set_index("id")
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
    reference_metrics = None
    reference_features, reference_feature_ids = video_feature_matrix(
        args.cache, reference_table["id"].astype(str).tolist()
    )
    if reference_feature_ids:
        reference_lookup = reference_table.set_index("id")["category"].to_dict()
        reference_labels = np.asarray(
            [
                CATEGORY_TO_INDEX[reference_lookup[video_id]]
                for video_id in reference_feature_ids
            ],
            dtype=np.int32,
        )
        reference_probability = np.mean(
            [
                model.predict_proba(
                    reference_features, num_iteration=result["chosen_iteration"]
                )
                for model in result["models"]
            ],
            axis=0,
        )
        reference_metrics = category_metrics(
            reference_labels, reference_probability
        )
        reference_predictions = pd.DataFrame(
            {
                "id": reference_feature_ids,
                "category": [
                    CATEGORIES[index] for index in reference_labels
                ],
                "predicted": [
                    CATEGORIES[index]
                    for index in reference_probability.argmax(axis=1)
                ],
                "p_good": reference_probability[:, 0],
                "p_good_half_bad": reference_probability[:, 1],
                "p_bad": reference_probability[:, 2],
            }
        )
        reference_predictions.to_csv(
            os.path.splitext(args.reference_out)[0] + "_predictions.csv",
            index=False,
        )
        print(
            "Reference videos: accuracy %.4f | macro F1 %.4f"
            % (
                reference_metrics["accuracy"],
                reference_metrics["macro_f1"],
            ),
            flush=True,
        )
    if args.oof_out:
        with open(args.oof_out, "wb") as handle:
            pickle.dump(
                {
                    "ids": list(video_ids),
                    "probability": np.asarray(
                        result["oof_probability"], dtype=np.float32
                    ),
                    "labels": labels,
                    "groups": groups,
                },
                handle,
                protocol=4,
            )
        print("Saved category OOF probabilities to %s" % args.oof_out, flush=True)
    model_root, model_ext = os.path.splitext(args.model_out)
    model_files = []
    for index, model in enumerate(result["models"]):
        if len(result["models"]) == 1:
            path = args.model_out
        else:
            path = "%s_s%d%s" % (model_root, index, model_ext or ".txt")
        model.booster_.save_model(path, num_iteration=result["chosen_iteration"])
        model_files.append(os.path.basename(path))
    meta = {
        "categories": list(CATEGORIES),
        "half_bad_limit": HALF_BAD_LIMIT,
        "feature_dim": int(features.shape[1]),
        "feature_version": 2,
        "n_videos": result["n_videos"],
        "counts": result["counts"],
        "folds": result["folds"],
        "cv": result["cv"],
        "cv_accuracy": result["cv_accuracy"],
        "cv_macro_f1": result["cv_macro_f1"],
        "cv_logloss": result["cv_logloss"],
        "best_iteration": result["best_iteration"],
        "chosen_iteration": result["chosen_iteration"],
        "fold_iterations": result["fold_iterations"],
        "seeds": result["seeds"],
        "train": result["train"],
        "train_accuracy": result["train_accuracy"],
        "train_macro_f1": result["train_macro_f1"],
        "reference": reference_metrics,
        "good_calibrator": result["good_calibrator"],
        "merge": {
            "enabled": not bool(args.disable_merge),
            "gamma": float(args.merge_gamma),
            "floor": float(args.merge_floor),
        },
        "model_file": model_files[0],
        "model_files": model_files,
    }
    with open(args.meta_out, "w") as handle:
        json.dump(meta, handle, indent=2)
    print(
        "Saved %d category model(s) at %d trees: %s"
        % (
            len(model_files),
            result["chosen_iteration"],
            ", ".join(model_files),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
