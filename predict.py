"""Inference for the Caught Slacking challenge.

Usage:
    python predict.py path/to/video.mp4
    python predict.py test.json --output predictions.json

The trained bundle is loaded once at import time so repeated calls and batch
inference do not pay the model-loading cost.
"""

import argparse
import json
import os
import sys

import joblib

from extract_features import (
    FEATURE_VERSION,
    SMOOTH_WINDOW,
    download_video,
    extract_video_features,
    probabilities_to_segments,
    video_path_for,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")


def _load_bundle(path):
    if not os.path.exists(path):
        return None
    bundle = joblib.load(path)
    version = bundle.get("feature_version")
    if version is not None and int(version) != FEATURE_VERSION:
        raise RuntimeError(
            "model.joblib feature version %s does not match %s"
            % (version, FEATURE_VERSION)
        )
    return bundle


_MODEL_BUNDLE = _load_bundle(MODEL_PATH)


def predict(video_path, duration=None):
    """Return slacking segments for one video as [start, end] pairs.

    Args:
        video_path: Local video file.
        duration: Optional metadata duration.  When omitted the duration is
            read from the video container.

    Returns:
        A list of [start, end] pairs in seconds, clamped to [0, duration].
        Returns [] when no slacking is detected.
    """
    if _MODEL_BUNDLE is None:
        raise RuntimeError(
            "model.joblib not found. Run train.py before calling predict()."
        )

    features, actual_duration = extract_video_features(video_path, duration=duration)
    if duration is not None and float(duration) > 0:
        effective_duration = float(duration)
    else:
        effective_duration = actual_duration

    feature_cols = _MODEL_BUNDLE["feature_cols"]
    matrix = features[feature_cols].to_numpy(dtype=float)
    probabilities = _MODEL_BUNDLE["model"].predict_proba(matrix)[:, 1]

    return probabilities_to_segments(
        probabilities,
        threshold=_MODEL_BUNDLE["threshold"],
        min_len=_MODEL_BUNDLE["min_len"],
        duration=effective_duration,
        window=_MODEL_BUNDLE.get("smoothing_window", SMOOTH_WINDOW),
    )


def _load_json_input(path):
    with open(path, "r") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "videos" in payload:
        records = payload["videos"]
    elif isinstance(payload, dict) and (
        "id" in payload or "video_url" in payload or "video_path" in payload
    ):
        records = [payload]
    elif isinstance(payload, dict):
        records = []
        for key, value in payload.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", key)
                records.append(item)
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("JSON input must be a list or an object with 'videos'")
    return records


def predict_records(records, videos_dir=None, limit=None):
    """Predict a batch of metadata records containing video_path or video_url."""
    if videos_dir is None:
        videos_dir = os.path.join(BASE_DIR, "videos")
    if limit:
        records = records[: int(limit)]

    results = []
    for index, record in enumerate(records):
        video_id = str(record.get("id", index))
        duration = record.get("duration")
        local_path = record.get("video_path")
        error = None

        try:
            if not local_path:
                url = record.get("video_url")
                if not url:
                    raise ValueError("record has neither video_path nor video_url")
                local_path = video_path_for(
                    {"id": video_id, "video_url": url}, videos_dir
                )
                download_video(url, local_path)
            segments = predict(local_path, duration=duration)
        except Exception as exc:
            segments = []
            error = str(exc)

        item = {
            "id": record.get("id", video_id),
            "segments": segments,
            "duration": duration,
        }
        if error:
            item["error"] = error
        results.append(item)

    failures = [item for item in results if item.get("error")]
    if failures:
        print(
            "WARNING: %d/%d predictions failed"
            % (len(failures), len(results)),
            file=sys.stderr,
        )
        for item in failures[:5]:
            print(
                "  %s: %s" % (item.get("id"), item.get("error")),
                file=sys.stderr,
            )
        if len(failures) == len(results):
            raise RuntimeError("All predictions failed")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict Caught Slacking segments")
    parser.add_argument("input", help="Video file or JSON metadata file")
    parser.add_argument("--output", default=None, help="Write JSON output here")
    parser.add_argument("--videos-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    is_json = args.input.lower().endswith(".json")
    if is_json:
        records = _load_json_input(args.input)
        results = predict_records(
            records, videos_dir=args.videos_dir, limit=args.limit
        )
        payload = results
    else:
        segments = predict(args.input, duration=args.duration)
        payload = {"video_path": args.input, "segments": segments}
        if args.duration is not None:
            payload["duration"] = args.duration

    text = json.dumps(payload, indent=2)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text)
        print("Wrote predictions to %s" % args.output)
    else:
        print(text)
    return payload


if __name__ == "__main__":
    main()
