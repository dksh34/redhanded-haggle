"""Standalone inference for RedHandedNet.

The checkpoint is loaded once at import time.  The backbone is instantiated
with ``pretrained=False`` so grading never needs Hugging Face or the internet.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from data import (
    NORM_MEAN,
    NORM_STD,
    decode_video_frames,
    download_video,
    mask_to_segments,
    smooth_probabilities,
    video_path_for,
)
from model import (
    EMBED_DIM,
    GRU_HIDDEN,
    IMG_SIZE,
    SMOOTH_WINDOW,
    RedHandedNet,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "redhanded_net.pt")
torch.set_num_threads(min(8, os.cpu_count() or 1))


def _load_checkpoint(path):
    if not os.path.exists(path):
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model = RedHandedNet(
        pretrained=False,
        embed_dim=int(config.get("embed_dim", EMBED_DIM)),
        gru_hidden=int(config.get("gru_hidden", GRU_HIDDEN)),
        dropout=0.2,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return {"model": model, "config": config, "checkpoint": checkpoint}


_MODEL_BUNDLE = _load_checkpoint(CHECKPOINT_PATH)


def predict(video_path, duration=None):
    """Return slacking segments as [start, end] pairs, or [] if none."""
    if _MODEL_BUNDLE is None:
        raise RuntimeError(
            "redhanded_net.pt not found. Train or copy the checkpoint first."
        )

    config = _MODEL_BUNDLE["config"]
    model = _MODEL_BUNDLE["model"]

    frames, actual_duration = decode_video_frames(
        video_path,
        duration=duration,
        img_size=int(config.get("img_size", IMG_SIZE)),
    )
    if duration is not None and float(duration) > 0:
        effective_duration = float(duration)
    else:
        effective_duration = float(actual_duration)

    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(NORM_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(NORM_STD, dtype=torch.float32).view(3, 1, 1)
    tensor = (tensor - mean) / std
    tensor = tensor.unsqueeze(0)
    steps = tensor.shape[1]
    mask = torch.ones(1, steps)
    duration_tensor = torch.tensor([effective_duration], dtype=torch.float32)

    with torch.no_grad():
        logits = model(tensor, mask, duration_tensor)
        probabilities = torch.sigmoid(logits)[0].cpu().numpy().astype(np.float64)

    smoothed = smooth_probabilities(
        probabilities, window=int(config.get("smooth_window", SMOOTH_WINDOW))
    )
    return mask_to_segments(
        smoothed >= float(config["threshold"]),
        effective_duration,
        merge_gap=int(config.get("merge_gap", 2)),
        min_len=int(config.get("min_len", 1)),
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
    parser.add_argument("--output", default=None)
    parser.add_argument("--videos-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.time()
    is_json = args.input.lower().endswith(".json")
    if is_json:
        records = _load_json_input(args.input)
        payload = predict_records(
            records, videos_dir=args.videos_dir, limit=args.limit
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
