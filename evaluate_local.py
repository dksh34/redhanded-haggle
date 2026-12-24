"""Estimate competition F1 locally from cached out-of-fold curves.

This uses person-grouped out-of-fold temporal curves and an untouched
person-grouped tune/report split. It never reads hidden test data.

Usage:
    python evaluate_local.py --oof-cache oof_cache.pkl --handy-oof handy_oof.pkl
    python evaluate_local.py --category-oof category_oof.pkl
"""

import argparse
import json
import pickle

import numpy as np

from handy_mechanics.decoding import decode_threshold
from handy_mechanics.training import _split_tune_report


def load_records(oof_path):
    with open(oof_path, "rb") as handle:
        cached = pickle.load(handle)
    records = {}
    for video_id, item in cached.items():
        labels = item.get("labels")
        steps = len(labels) if labels is not None else 0
        records[str(video_id)] = {
            "person": str(item.get("person", "")),
            "duration": float(item.get("duration", steps)),
            "truth": item.get("truth") or [],
            "gate": float(item.get("gate", 0.0)),
            "has_positive": bool(
                item.get("has_positive", bool(steps and np.max(labels) > 0))
            ),
        }
    return records


def load_curves(path, key="probability_no_vision"):
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    if key not in payload and "probability" in payload:
        key = "probability"
    return {
        str(video_id): np.asarray(curve, dtype=np.float32).reshape(-1)
        for video_id, curve in payload[key].items()
    }


def _calibrate_good(probability, calibrator):
    values = np.asarray(probability, dtype=np.float64).reshape(-1)
    if not calibrator:
        return values
    clipped = np.clip(values, 1e-5, 1.0 - 1e-5)
    logit = np.log(clipped / (1.0 - clipped))
    z = (
        logit * float(calibrator.get("slope", 1.0))
        + float(calibrator.get("intercept", 0.0))
    )
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def load_category_oof(path, meta_path=None):
    if not path:
        return {}
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    calibrator = payload.get("good_calibrator")
    if meta_path:
        with open(meta_path, "rb") as handle:
            meta = json.load(handle)
        calibrator = meta.get("good_calibrator") or calibrator
    ids = [str(value) for value in payload["ids"]]
    probability = np.asarray(payload["probability"], dtype=np.float64)
    good = _calibrate_good(probability[:, 0], calibrator)
    return {
        video_id: good[index] for index, video_id in enumerate(ids)
    }


def overlap_length(segments_a, segments_b):
    total = 0.0
    for start_a, end_a in segments_a:
        for start_b, end_b in segments_b:
            total += max(
                0.0,
                min(float(end_a), float(end_b))
                - max(float(start_a), float(start_b)),
            )
    return total


def score_ids(
    ids,
    records,
    curves,
    threshold=0.10,
    min_len=2,
    smooth_window=3,
    gate_threshold=0.10,
    curve_transform=None,
):
    if not ids:
        return {"f1": 0.0, "found": 0.0, "actual": 0.0, "predicted": 0.0}
    found = 0.0
    actual = 0.0
    predicted = 0.0
    for video_id in ids:
        record = records[video_id]
        if float(record["gate"]) < float(gate_threshold):
            segments = []
        else:
            curve = curves[video_id]
            if curve_transform is not None:
                curve = curve_transform(curve, video_id)
            segments = decode_threshold(
                curve,
                float(record["duration"]),
                threshold=float(threshold),
                min_len=int(min_len),
                smooth_window=int(smooth_window),
            )
        truth = record["truth"]
        found += overlap_length(segments, truth)
        actual += overlap_length(truth, truth)
        predicted += overlap_length(segments, segments)
    total = actual + predicted
    f1 = (2.0 * found / total) if total > 0.0 else 0.0
    return {
        "f1": float(f1),
        "found": float(found),
        "actual": float(actual),
        "predicted": float(predicted),
    }


def _scaling_transform(good_probability_map, gamma, floor=0.0):
    def transform(curve, video_id):
        probability = good_probability_map.get(video_id)
        if probability is None:
            return curve
        good = min(1.0, max(0.0, float(probability)))
        scale = float(floor) + (1.0 - float(floor)) * (
            (1.0 - good) ** float(gamma)
        )
        return (curve * scale).astype(np.float32)

    return transform


def _hard_gate_transform(good_probability_map, threshold):
    def transform(curve, video_id):
        probability = good_probability_map.get(video_id)
        if probability is not None and float(probability) >= float(threshold):
            return np.zeros_like(curve)
        return curve

    return transform


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Estimate local competition F1 from cached OOF outputs"
    )
    parser.add_argument("--oof-cache", default="oof_cache.pkl")
    parser.add_argument(
        "--handy-oof", default="handy_oof.pkl",
        help="Pickle with HandyMechanics out-of-fold curves",
    )
    parser.add_argument("--category-oof", default=None)
    parser.add_argument("--category-meta", default=None)
    parser.add_argument("--gate-threshold", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.10)
    parser.add_argument("--min-len", type=int, default=2)
    parser.add_argument("--smooth-window", type=int, default=3)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    records = load_records(args.oof_cache)
    curves = load_curves(args.handy_oof)
    video_ids = sorted(set(records) & set(curves))
    if not video_ids:
        raise SystemExit("No matching OOF videos and curves")
    tune_ids, report_ids = _split_tune_report(records, video_ids, seed=42)
    category_oof = load_category_oof(args.category_oof, args.category_meta)
    good_map = {
        video_id: float(category_oof[video_id])
        for video_id in video_ids
        if video_id in category_oof
    }
    positive_count = sum(
        1 for video_id in video_ids if records[video_id]["has_positive"]
    )
    print(
        "Videos: %d | positive: %d | tune: %d | report: %d | category OOF: %d"
        % (
            len(video_ids),
            positive_count,
            len(tune_ids),
            len(report_ids),
            len(good_map),
        ),
        flush=True,
    )

    def evaluate(label, transform=None, threshold=None, min_len=None,
                 smooth_window=None):
        use_threshold = args.threshold if threshold is None else threshold
        use_min_len = args.min_len if min_len is None else min_len
        use_smooth = (
            args.smooth_window if smooth_window is None else smooth_window
        )
        all_result = score_ids(
            video_ids, records, curves,
            threshold=use_threshold, min_len=use_min_len,
            smooth_window=use_smooth,
            gate_threshold=args.gate_threshold,
            curve_transform=transform,
        )
        tune_result = score_ids(
            tune_ids, records, curves,
            threshold=use_threshold, min_len=use_min_len,
            smooth_window=use_smooth,
            gate_threshold=args.gate_threshold,
            curve_transform=transform,
        )
        report_result = score_ids(
            report_ids, records, curves,
            threshold=use_threshold, min_len=use_min_len,
            smooth_window=use_smooth,
            gate_threshold=args.gate_threshold,
            curve_transform=transform,
        )
        positive_result = score_ids(
            [v for v in video_ids if records[v]["has_positive"]],
            records, curves,
            threshold=use_threshold, min_len=use_min_len,
            smooth_window=use_smooth,
            gate_threshold=args.gate_threshold,
            curve_transform=transform,
        )
        row = {
            "strategy": label,
            "all_f1": all_result["f1"],
            "positive_f1": positive_result["f1"],
            "tune_f1": tune_result["f1"],
            "report_f1": report_result["f1"],
            "actual_seconds": all_result["actual"],
            "predicted_seconds": all_result["predicted"],
        }
        print(
            "%-30s all %.4f | pos %.4f | tune %.4f | report %.4f | pred %.0fs"
            % (
                label,
                row["all_f1"],
                row["positive_f1"],
                row["tune_f1"],
                row["report_f1"],
                row["predicted_seconds"],
            ),
            flush=True,
        )
        return row

    results = []
    results.append(evaluate("baseline"))
    if good_map:
        for gamma in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            results.append(
                evaluate(
                    "soft_good_gamma_%.2f" % gamma,
                    _scaling_transform(good_map, gamma),
                )
            )
        for gamma, floor in ((1.0, 0.5), (2.0, 0.5), (2.0, 0.35)):
            results.append(
                evaluate(
                    "soft_good_g%.1f_floor_%.2f" % (gamma, floor),
                    _scaling_transform(good_map, gamma, floor=floor),
                )
            )
        for threshold in (0.5, 0.7, 0.8, 0.9, 0.95):
            results.append(
                evaluate(
                    "hard_good_%.2f" % threshold,
                    _hard_gate_transform(good_map, threshold),
                )
            )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print("Wrote %s" % args.json_out, flush=True)
    return results


if __name__ == "__main__":
    main()
