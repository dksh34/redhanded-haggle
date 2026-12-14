"""Offline prediction for the RedHanded 10-engine ensemble."""

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import torch

from engine.decoder import decode_segments
from engine.ensemble10 import meta_matrix
from engine.router import video_summary
from engine.screen_net import ScreenNet
from engine.temporal_net import TemporalFlowNet
from extract_features import (
    FEATURE_COLS,
    TEMPORAL_COLS,
    enrich_context,
    extract_video_features,
    screen_tensor,
    stack_matrix,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "model.joblib")


def _build_vision_ensemble(bundle):
    ensemble = []
    for screen_state, temporal_state in zip(
        bundle["screen_states"], bundle["temporal_states"]
    ):
        screen_net = ScreenNet(embed_dim=bundle["screen_dim"])
        screen_net.load_state_dict(screen_state)
        screen_net.eval()
        temporal_net = TemporalFlowNet(
            screen_dim=bundle["screen_dim"],
            scalar_dim=bundle["scalar_dim"],
            hidden_dim=96,
        )
        temporal_net.load_state_dict(temporal_state)
        temporal_net.eval()
        ensemble.append((screen_net, temporal_net))
    return ensemble


def _load_bundle(path):
    if not os.path.exists(path):
        return None
    try:
        bundle = joblib.load(path)
        bundle["_vision"] = _build_vision_ensemble(bundle)
        return bundle
    except Exception as exc:
        print("WARNING: checkpoint unusable (%s)" % exc, file=sys.stderr)
        return None


_BUNDLE = _load_bundle(CHECKPOINT_PATH)


def _vision_probabilities(screens, tabular):
    scalar_dim = int(_BUNDLE["scalar_dim"])
    temporal_dim = int(_BUNDLE["temporal_dim"])
    tensor = torch.from_numpy(screens).unsqueeze(0)
    steps = tensor.shape[1]
    flat = tensor.reshape(steps, 6, tensor.shape[-2], tensor.shape[-1])
    scalars = torch.from_numpy(tabular[:, :scalar_dim]).unsqueeze(0)
    temporal = torch.from_numpy(
        tabular[:, scalar_dim:scalar_dim + temporal_dim]
    ).unsqueeze(0)
    total = np.zeros(steps, dtype=np.float32)
    with torch.no_grad():
        for screen_net, temporal_net in _BUNDLE["_vision"]:
            embeddings = screen_net(flat).unsqueeze(0)
            logits = temporal_net(embeddings, scalars, temporal)
            total += torch.sigmoid(logits).squeeze(0).numpy().astype(np.float32)
    return total / max(len(_BUNDLE["_vision"]), 1)


def _engine_probabilities(rows):
    return _BUNDLE["engines"].predict(rows)


def _meta_probabilities(engines, vision):
    offsets = np.asarray([0, int(engines.shape[0])], dtype=np.int64)
    features = meta_matrix(
        engines, vision, _BUNDLE["engine_weights"], offsets
    )
    return _BUNDLE["meta"].predict_proba(features)[:, 1]


def _gate_probability(summary):
    total = 0.0
    for gate in _BUNDLE["gate_states"]:
        total += float(gate.predict_proba(summary.reshape(1, -1))[0, 1])
    return total / max(len(_BUNDLE["gate_states"]), 1)


def predict(video_path, duration=None):
    """Return slacking segments as [start, end] pairs, or [] if none."""
    if _BUNDLE is None:
        raise RuntimeError(
            "model.joblib not found. Train or copy the checkpoint first."
        )

    try:
        frame, thumbs = extract_video_features(video_path, duration=duration)
    except Exception:
        return []
    if frame is None or frame.empty:
        return []
    frame = enrich_context(frame)

    effective_duration = float(frame["duration"].iloc[0])
    if effective_duration <= 0:
        effective_duration = float(len(frame))

    tabular = frame[_BUNDLE["tabular_cols"]].to_numpy(dtype=np.float32)
    summary = video_summary(
        tabular[:, :len(FEATURE_COLS)],
        tabular[:, len(FEATURE_COLS):len(FEATURE_COLS) + len(TEMPORAL_COLS)],
        effective_duration,
    )
    if _gate_probability(summary) < float(_BUNDLE["gate_threshold"]):
        return []

    screens = screen_tensor(thumbs)
    vision = _vision_probabilities(screens, tabular)
    engines = _engine_probabilities(stack_matrix(tabular, vision))
    probability = _meta_probabilities(engines, vision)
    return decode_segments(
        probability,
        (
            _BUNDLE["high_thresh"],
            _BUNDLE["low_thresh"],
            _BUNDLE["switch_cost"],
            _BUNDLE["min_len"],
        ),
        effective_duration,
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
        videos_dir = BASE_DIR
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
                local_path = os.path.join(
                    videos_dir,
                    "videos",
                    "%s.mp4" % video_id,
                )
                from extract_features import download_video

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
            "WARNING: %d/%d predictions failed" % (len(failures), len(results)),
            file=sys.stderr,
        )
        for item in failures[:5]:
            print("  %s: %s" % (item.get("id"), item.get("error")), file=sys.stderr)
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
