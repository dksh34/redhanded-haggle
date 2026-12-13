"""Train RedHandedNet on 1 FPS frames from the Caught Slacking videos."""

import argparse
import copy
import datetime
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

from data import (
    BucketBatchSampler,
    FrameSequenceDataset,
    build_frame_cache,
    collate_sequences,
    load_frame_cache,
    mask_to_segments,
    segment_iou,
    smooth_probabilities,
)
from model import (
    BACKBONE,
    EMBED_DIM,
    GRU_HIDDEN,
    HF_BACKBONE,
    IMG_SIZE,
    OUT_INDICES,
    SMOOTH_WINDOW,
    RedHandedNet,
    parameter_counts,
)

THRESHOLDS = [round(0.30 + 0.05 * index, 2) for index in range(11)]
MERGE_GAPS = [1, 2, 3, 4]
MIN_LENS = [1, 2, 3]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_ground_truth(metadata_path):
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


def split_items(items, test_size=0.2, seed=42):
    table = pd.DataFrame(
        [
            {
                "video_id": item["video_id"],
                "person": item["person"],
                "duration": item["duration"],
                "positive": item["positive"],
                "seconds": item["frames"].shape[0],
            }
            for item in items
        ]
    )
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, val_idx = next(
        splitter.split(table, groups=table["person"].astype(str))
    )
    train_items = [items[index] for index in train_idx]
    val_items = [items[index] for index in val_idx]
    train_positive = sum(item["positive"] for item in train_items)
    val_positive = sum(item["positive"] for item in val_items)
    if train_positive == 0 or val_positive == 0:
        raise ValueError("Person split must contain positives in train and validation")
    print(
        "Split: train=%d videos/%d people/%d positive, val=%d videos/%d people/%d positive"
        % (
            len(train_items),
            table.iloc[train_idx]["person"].nunique(),
            train_positive,
            len(val_items),
            table.iloc[val_idx]["person"].nunique(),
            val_positive,
        )
    )
    return train_items, val_items


def run_inference(model, items, batch_size=8, threads=8):
    """Return logits/probabilities/labels/durations keyed by video id."""
    dataset = FrameSequenceDataset(items)
    lengths = [item["frames"].shape[0] for item in items]
    sampler = BucketBatchSampler(lengths, batch_size=batch_size, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_sequences,
        num_workers=0,
    )
    model.eval()
    results = {}
    with torch.no_grad():
        for frames, labels, mask, durations, video_ids in loader:
            logits = model(frames, mask, durations)
            probabilities = torch.sigmoid(logits)
            lengths_tensor = mask.sum(dim=1).long()
            for index, video_id in enumerate(video_ids):
                steps = int(lengths_tensor[index].item())
                results[video_id] = {
                    "logits": logits[index, :steps].cpu().numpy().astype(np.float64),
                    "probabilities": probabilities[index, :steps]
                    .cpu()
                    .numpy()
                    .astype(np.float64),
                    "labels": labels[index, :steps].cpu().numpy().astype(np.int64),
                    "duration": float(durations[index].item()),
                }
    return results


def binary_metrics(labels, predictions):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    tp = int(((labels == 1) & (predictions == 1)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    tn = int(((labels == 0) & (predictions == 0)).sum())
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def segments_to_mask(segments, steps):
    mask = np.zeros(steps, dtype=np.int64)
    for start, end in segments:
        first = max(0, int(math.floor(start)))
        last = min(steps, int(math.ceil(end)))
        if last > first:
            mask[first:last] = 1
    return mask


def evaluate_config(
    inference,
    ground_truth,
    threshold,
    merge_gap,
    min_len,
    smooth_window=SMOOTH_WINDOW,
):
    all_labels = []
    all_predictions = []
    all_probabilities = []
    iou_positive = []
    iou_all = []
    negative_videos = 0
    negative_false_videos = 0
    negative_false_seconds = 0
    negative_total_seconds = 0
    positive_videos = 0
    positive_detected = 0

    for video_id, result in inference.items():
        duration = result["duration"]
        labels = result["labels"]
        smoothed = smooth_probabilities(
            result["probabilities"], window=smooth_window
        )
        segments = mask_to_segments(
            smoothed >= threshold,
            duration,
            merge_gap=merge_gap,
            min_len=min_len,
        )
        predictions = segments_to_mask(segments, labels.shape[0])
        truth = ground_truth.get(video_id, [])
        iou = segment_iou(segments, truth)

        all_labels.append(labels)
        all_predictions.append(predictions)
        all_probabilities.append(smoothed)
        iou_all.append(iou)
        if truth:
            positive_videos += 1
            iou_positive.append(iou)
            if iou > 0:
                positive_detected += 1
        else:
            negative_videos += 1
            negative_total_seconds += labels.shape[0]
            negative_false_seconds += int(predictions.sum())
            if segments:
                negative_false_videos += 1

    labels_flat = np.concatenate(all_labels)
    probabilities_flat = np.concatenate(all_probabilities)
    try:
        auc = float(roc_auc_score(labels_flat, probabilities_flat))
    except ValueError:
        auc = 0.5
    metrics = binary_metrics(
        labels_flat, np.concatenate(all_predictions)
    )
    metrics["auc"] = auc
    metrics.update(
        {
            "threshold": float(threshold),
            "merge_gap": int(merge_gap),
            "min_len": int(min_len),
            "temporal_iou": float(np.mean(iou_positive))
            if iou_positive
            else 0.0,
            "temporal_iou_all": float(np.mean(iou_all)) if iou_all else 0.0,
            "positive_videos": int(positive_videos),
            "positive_video_recall": float(positive_detected)
            / float(positive_videos)
            if positive_videos
            else 0.0,
            "negative_videos": int(negative_videos),
            "negative_video_fp_rate": float(negative_false_videos)
            / float(negative_videos)
            if negative_videos
            else 0.0,
            "negative_second_fp_rate": float(negative_false_seconds)
            / float(negative_total_seconds)
            if negative_total_seconds
            else 0.0,
        }
    )
    metrics["score"] = metrics["f1"] + metrics["temporal_iou"]
    return metrics


def sweep_postprocessing(inference, ground_truth):
    rows = []
    for threshold in THRESHOLDS:
        for merge_gap in MERGE_GAPS:
            for min_len in MIN_LENS:
                rows.append(
                    evaluate_config(
                        inference,
                        ground_truth,
                        threshold,
                        merge_gap,
                        min_len,
                    )
                )
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(
        ["score", "f1", "temporal_iou"], ascending=False
    ).reset_index(drop=True)
    return frame


def segment_diagnostics(inference, ground_truth, config):
    """Compute segment-length recall and concrete failure examples."""
    buckets = {
        "short_0_2s": {"total": 0, "hit_any": 0, "hit_iou_03": 0, "ious": []},
        "medium_2_5s": {"total": 0, "hit_any": 0, "hit_iou_03": 0, "ious": []},
        "long_gt_5s": {"total": 0, "hit_any": 0, "hit_iou_03": 0, "ious": []},
    }
    examples = {"short_missed": [], "long_low_iou": [], "focused_fp": []}
    per_video = []

    for video_id, result in inference.items():
        duration = result["duration"]
        smoothed = smooth_probabilities(result["probabilities"])
        predicted = mask_to_segments(
            smoothed >= config["threshold"],
            duration,
            merge_gap=config["merge_gap"],
            min_len=config["min_len"],
        )
        truth = ground_truth.get(video_id, [])
        iou = segment_iou(predicted, truth)
        per_video.append(
            {
                "video_id": video_id,
                "duration": float(duration),
                "truth": truth,
                "predicted": predicted,
                "iou": float(iou),
            }
        )

        if not truth and predicted:
            examples["focused_fp"].append(
                {
                    "video_id": video_id,
                    "duration": float(duration),
                    "predicted": predicted,
                }
            )

        if truth and iou < 0.2:
            examples["long_low_iou"].append(
                {
                    "video_id": video_id,
                    "duration": float(duration),
                    "truth": truth,
                    "predicted": predicted,
                    "iou": float(iou),
                }
            )

        for start, end in truth:
            length = float(end) - float(start)
            if length <= 2.0:
                key = "short_0_2s"
            elif length <= 5.0:
                key = "medium_2_5s"
            else:
                key = "long_gt_5s"
            best = 0.0
            for pred_start, pred_end in predicted:
                overlap = min(float(end), float(pred_end)) - max(
                    float(start), float(pred_start)
                )
                if overlap > 0:
                    union = (
                        length
                        + (float(pred_end) - float(pred_start))
                        - overlap
                    )
                    best = max(best, overlap / union if union > 0 else 0.0)
            bucket = buckets[key]
            bucket["total"] += 1
            bucket["ious"].append(best)
            if best > 0:
                bucket["hit_any"] += 1
            if best >= 0.3:
                bucket["hit_iou_03"] += 1
            if key == "short_0_2s" and best == 0:
                examples["short_missed"].append(
                    {
                        "video_id": video_id,
                        "truth": [start, end],
                        "predicted": predicted,
                    }
                )

    for key, bucket in buckets.items():
        total = bucket["total"]
        bucket["hit_any_rate"] = (
            float(bucket["hit_any"]) / float(total) if total else 0.0
        )
        bucket["hit_iou_03_rate"] = (
            float(bucket["hit_iou_03"]) / float(total) if total else 0.0
        )
        bucket["mean_best_iou"] = (
            float(np.mean(bucket["ious"])) if bucket["ious"] else 0.0
        )
        bucket.pop("ious")

    per_video = sorted(per_video, key=lambda row: row["iou"])
    examples["short_missed"] = examples["short_missed"][:10]
    examples["long_low_iou"] = examples["long_low_iou"][:10]
    examples["focused_fp"] = examples["focused_fp"][:10]
    return {"buckets": buckets, "examples": examples, "per_video": per_video}


def train(args):
    set_seed(args.seed)
    torch.set_num_threads(args.threads)

    if args.skip_prep and os.path.exists(args.cache):
        items = load_frame_cache(args.cache)
        print("Loaded %d cached videos from %s" % (len(items), args.cache))
    else:
        items = build_frame_cache(
            metadata_path=args.metadata,
            cache_path=args.cache,
            videos_dir=args.videos_dir,
            n_pos=args.n_pos,
            n_neg=args.n_neg,
            seed=args.seed,
            max_duration=args.max_duration,
            workers=args.workers,
            img_size=args.img_size,
            force=args.force_frames,
        )

    if len(items) < args.min_videos:
        raise ValueError("Not enough videos with frames to train")

    if args.prepare_only:
        positive = sum(1 for item in items if item["positive"])
        print(
            "Frame cache ready: %d videos (%d positive, %d negative), %d frames"
            % (
                len(items),
                positive,
                len(items) - positive,
                sum(item["frames"].shape[0] for item in items),
            )
        )
        return None

    ground_truth = load_ground_truth(args.metadata)
    train_items, val_items = split_items(
        items, test_size=args.val_size, seed=args.seed
    )

    train_positive = sum(
        int(item["labels"].sum()) for item in train_items
    )
    train_total = sum(int(item["labels"].size) for item in train_items)
    train_negative = train_total - train_positive
    pos_weight = float(train_negative) / float(max(1, train_positive))
    print(
        "Train seconds: %d positive / %d negative / pos_weight %.3f"
        % (train_positive, train_negative, pos_weight)
    )

    model = RedHandedNet(
        pretrained=True,
        dropout=args.dropout,
        freeze_backbone_bn=args.freeze_backbone_bn,
    )
    counts = parameter_counts(model)
    print("Parameter counts: %s" % counts)
    print(
        "Backbone features: %s at reductions %s"
        % (model.feature_channels, model.backbone.feature_info.reduction())
    )

    backbone_params = [
        parameter
        for name, parameter in model.backbone.named_parameters()
        if parameter.requires_grad
    ]
    head_params = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.") and parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-5
    )
    loss_function = nn.BCEWithLogitsLoss(
        reduction="none", pos_weight=torch.tensor([pos_weight])
    )

    train_dataset = FrameSequenceDataset(train_items, img_size=args.img_size)
    val_dataset = FrameSequenceDataset(val_items, img_size=args.img_size)
    train_lengths = [item["frames"].shape[0] for item in train_items]
    val_lengths = [item["frames"].shape[0] for item in val_items]
    train_sampler = BucketBatchSampler(
        train_lengths, batch_size=args.batch_size, shuffle=True, seed=args.seed
    )
    val_sampler = BucketBatchSampler(
        val_lengths, batch_size=args.batch_size, shuffle=False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_sequences,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=collate_sequences,
        num_workers=0,
    )

    history = []
    best_score = -1.0
    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        train_loss_sum = 0.0
        train_weight_sum = 0.0
        for frames, labels, mask, durations, _ in train_loader:
            optimizer.zero_grad()
            logits = model(frames, mask, durations)
            losses = loss_function(logits, labels)
            loss = (losses * mask).sum() / mask.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            weight = float(mask.sum().item())
            train_loss_sum += float(loss.item()) * weight
            train_weight_sum += weight
        train_loss = train_loss_sum / max(1.0, train_weight_sum)

        model.eval()
        val_loss_sum = 0.0
        val_weight_sum = 0.0
        with torch.no_grad():
            for frames, labels, mask, durations, _ in val_loader:
                logits = model(frames, mask, durations)
                losses = loss_function(logits, labels)
                loss = (losses * mask).sum() / mask.sum().clamp(min=1.0)
                weight = float(mask.sum().item())
                val_loss_sum += float(loss.item()) * weight
                val_weight_sum += weight
        val_loss = val_loss_sum / max(1.0, val_weight_sum)

        inference = run_inference(
            model, val_items, batch_size=args.batch_size, threads=args.threads
        )
        epoch_metrics = evaluate_config(
            inference,
            ground_truth,
            threshold=0.5,
            merge_gap=2,
            min_len=1,
        )
        score = epoch_metrics["score"]
        auc = epoch_metrics["auc"]
        improved = auc > best_auc + 1e-6 or (
            abs(auc - best_auc) <= 1e-6 and score > best_score
        )
        if improved:
            best_score = score
            best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        elapsed = time.time() - started
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": auc,
                "val_f1": epoch_metrics["f1"],
                "val_precision": epoch_metrics["precision"],
                "val_recall": epoch_metrics["recall"],
                "val_temporal_iou": epoch_metrics["temporal_iou"],
                "score": score,
                "seconds": elapsed,
                "lr_backbone": optimizer.param_groups[0]["lr"],
                "lr_head": optimizer.param_groups[1]["lr"],
            }
        )
        print(
            "Epoch %02d/%02d train_loss=%.4f val_loss=%.4f AUC=%.4f F1=%.4f P=%.4f R=%.4f tIoU=%.4f score=%.4f %.1fs"
            % (
                epoch,
                args.epochs,
                train_loss,
                val_loss,
                auc,
                epoch_metrics["f1"],
                epoch_metrics["precision"],
                epoch_metrics["recall"],
                epoch_metrics["temporal_iou"],
                score,
                elapsed,
            ),
            flush=True,
        )
        scheduler.step()
        if epoch - best_epoch >= args.patience:
            print("Early stopping at epoch %d (best %d)" % (epoch, best_epoch))
            break

    print(
        "Best epoch: %d (AUC %.4f, score %.4f)"
        % (best_epoch, best_auc, best_score)
    )
    model.load_state_dict(best_state)
    model.eval()

    inference = run_inference(
        model, val_items, batch_size=args.batch_size, threads=args.threads
    )
    sweep = sweep_postprocessing(inference, ground_truth)
    best_row = sweep.iloc[0].to_dict()
    print("\nTop post-processing configurations:")
    print(
        sweep.head(15)[
            [
                "threshold",
                "merge_gap",
                "min_len",
                "precision",
                "recall",
                "f1",
                "temporal_iou",
                "negative_video_fp_rate",
                "score",
            ]
        ].to_string(index=False)
    )
    print("\nSelected: %s" % best_row)

    diagnostics = segment_diagnostics(inference, ground_truth, best_row)
    print("\nSegment-length recall:")
    for key, bucket in diagnostics["buckets"].items():
        print(
            "  %-14s total=%3d hit_any=%.3f hit_iou>=0.3=%.3f mean_best_iou=%.3f"
            % (
                key,
                bucket["total"],
                bucket["hit_any_rate"],
                bucket["hit_iou_03_rate"],
                bucket["mean_best_iou"],
            )
        )
    print("\nShort-segment misses: %d examples" % len(diagnostics["examples"]["short_missed"]))
    for example in diagnostics["examples"]["short_missed"][:5]:
        print("  %s" % example)
    print("\nFocused-video false positives: %d examples" % len(diagnostics["examples"]["focused_fp"]))
    for example in diagnostics["examples"]["focused_fp"][:5]:
        print("  %s" % example)

    config = {
        "backbone": BACKBONE,
        "hf_backbone": HF_BACKBONE,
        "out_indices": list(OUT_INDICES),
        "img_size": int(args.img_size),
        "embed_dim": int(EMBED_DIM),
        "gru_hidden": int(GRU_HIDDEN),
        "feature_channels": [int(channel) for channel in model.feature_channels],
        "threshold": float(best_row["threshold"]),
        "merge_gap": int(best_row["merge_gap"]),
        "min_len": int(best_row["min_len"]),
        "smooth_window": int(SMOOTH_WINDOW),
        "norm_mean": [0.485, 0.456, 0.406],
        "norm_std": [0.229, 0.224, 0.225],
        "val_size": float(args.val_size),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "pos_weight": float(pos_weight),
        "dropout": float(args.dropout),
        "freeze_backbone_bn": bool(args.freeze_backbone_bn),
        "lr_backbone": float(args.lr_backbone),
        "lr_head": float(args.lr_head),
        "weight_decay": float(args.weight_decay),
        "patience": int(args.patience),
        "parameter_counts": counts,
    }
    checkpoint = {
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        "config": config,
        "history": history,
        "sweep": sweep.to_dict(orient="records"),
        "diagnostics": diagnostics,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    torch.save(checkpoint, args.model_out)
    size_mb = os.path.getsize(args.model_out) / (1024.0 * 1024.0)
    print("Saved checkpoint %s (%.2f MB)" % (args.model_out, size_mb))

    diagnostics_path = os.path.join(os.path.dirname(args.cache), "redhanded_training.json")
    with open(diagnostics_path, "w") as handle:
        json.dump(
            {
                "config": config,
                "history": history,
                "sweep": sweep.head(30).to_dict(orient="records"),
                "diagnostics": diagnostics,
            },
            handle,
            indent=2,
        )
    print("Saved training diagnostics to %s" % diagnostics_path)
    return checkpoint


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train RedHandedNet")
    parser.add_argument("--metadata", default="train.json")
    parser.add_argument("--cache", default="cache/redhanded_frames.pkl")
    parser.add_argument("--videos-dir", default="videos")
    parser.add_argument("--model-out", default="redhanded_net.pt")
    parser.add_argument("--n-pos", type=int, default=125)
    parser.add_argument("--n-neg", type=int, default=125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-duration", type=float, default=60.0)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--freeze-backbone-bn", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--min-videos", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--skip-prep", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force-frames", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    arguments = parse_args()
    train(arguments)
