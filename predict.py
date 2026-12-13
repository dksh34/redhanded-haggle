"""Offline prediction for the RedHanded LightGBM pipeline."""

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
from engine.stream import stream_1fps
from engine.decoder import viterbi_decode

from extract_features import (
    EMBEDDING_COLUMN,
    FEATURE_COLS,
    VISUAL_COLS,
    build_visual_backbone,
    download_video,
    extract_video_features,
    probabilities_to_segments,
    video_path_for,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "model.joblib")


def _load_bundle(path):
    if not os.path.exists(path):
        return None
    bundle = joblib.load(path)
    backbone = build_visual_backbone(pretrained=False)
    state_dict = bundle.get("backbone_state_dict")
    if state_dict is not None:
        backbone.load_state_dict(state_dict, strict=True)
    backbone.eval()
    bundle["_backbone"] = backbone
    return bundle


_BUNDLE = _load_bundle(CHECKPOINT_PATH)


def _feature_matrix(frame, bundle):
    base_cols = bundle["base_feature_cols"]
    base = frame[[column for column in base_cols if column in frame.columns]]
    missing = [column for column in base_cols if column not in base.columns]
    if missing:
        raise RuntimeError("Feature mismatch at inference: %s" % missing)
    base_values = base.to_numpy(dtype=np.float32)

    pca = bundle.get("pca")
    if pca is not None:
        if EMBEDDING_COLUMN not in frame.columns:
            embeddings = np.zeros(
                (len(frame), int(bundle["visual_embedding_dim"])),
                dtype=np.float32,
            )
        else:
            embeddings = np.asarray(
                [
                    np.asarray(value, dtype=np.float32).reshape(-1)
                    for value in frame[EMBEDDING_COLUMN].to_numpy()
                ],
                dtype=np.float32,
            )
        visual = pca.transform(embeddings)
        return np.concatenate([base_values, visual], axis=1)
    return base_values


def predict(video_path, duration=None):
    """Return slacking segments as [start, end] pairs, or [] if none."""
    if _BUNDLE is None:
        raise RuntimeError(
            "model.joblib not found. Train or copy the checkpoint first."
        )

    try:
        frame, effective_duration = extract_video_features(
            video_path,
            duration=duration,
            visual_backbone=_BUNDLE["_backbone"],
        )
    except Exception:
        return []
    if frame.empty:
        return []
    features = _feature_matrix(frame, _BUNDLE)
    probabilities = _BUNDLE["model"].predict_proba(features)[:, 1]
    return viterbi_decode(
        probabilities.astype(np.float32),
        high_thresh=float(_BUNDLE.get("threshold", 0.5)),
        low_thresh=float(_BUNDLE.get("low_thresh", 0.35)),
        switch_cost=float(_BUNDLE.get("switch_cost", 0.5)),
        min_len=int(_BUNDLE["min_len"]),
        duration=float(effective_duration),
    )


def _load_json_input(path):
    with open(path, "r") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "videos" in payload:
        return payload["videos"]
    if isinstance(payload, dict) and (
        "id" in payload or "video_url" in payload or "video_path" in payload
    ):
        return [payload]
    if isinstance(payload, dict):
        records = []
        for key, value in payload.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", key)
                records.append(item)
        return records
    if isinstance(payload, list):
        return payload
    raise ValueError("JSON input must be a list or an object with 'videos'")


def predict_records(records, videos_dir=None, limit=None):
    if videos_dir is None:
        videos_dir = os.path.join(BASE_DIR, "videos")
    if limit:
        records = records[:int(limit)]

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
                    {"id": video_id, "video_url": url},
                    videos_dir,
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
    parser.add_argument("--output", default=None)
    parser.add_argument("--videos-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.time()
    if args.input.lower().endswith(".json"):
        records = _load_json_input(args.input)
        payload = predict_records(
            records,
            videos_dir=args.videos_dir,
            limit=args.limit,
        )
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
    print("Elapsed: %.3f s" % (time.time() - started), file=sys.stderr)
    return payload


if __name__ == "__main__":
    main()
