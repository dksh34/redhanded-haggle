"""Fast stratified feature extraction for the Caught Slacking challenge.

One frame per second is streamed in memory (see ``engine/stream.py``), reduced
to cheap photometric / behavioral features, and cached per second.  Screen
thumbnails are cached separately for the neural experts.
"""

import argparse
import json
import os
import pickle
import random
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd
import requests

from engine.color_light import (
    CONTEXT_BASE,
    CONTEXT_DELTA,
    CONTEXT_WINDOWS,
    add_temporal_context,
    frame_features,
)
from engine.stream import build_session, stream_1fps

BASE_FEATURE_COLS = [
    "motion",
    "spatial_sparsity",
    "center_border_ratio",
    "lab_l_mean",
    "lab_l_std",
    "dark_ui_fraction",
    "bright_screen_fraction",
    "saturation_mean",
    "saturation_std",
    "saturation_p90",
    "vibrant_fraction",
    "circular_hue_variance",
    "hsv_histogram_distance",
    "burstiness_10s",
    "burstiness_30s",
    "static_pause",
]


def _context_columns():
    columns = []
    for key in CONTEXT_BASE:
        for window in CONTEXT_WINDOWS:
            columns.append("%s_roll%ds_mean" % (key, window))
            columns.append("%s_roll%ds_std" % (key, window))
    for key in CONTEXT_DELTA:
        columns.append("%s_delta" % key)
        for window in CONTEXT_WINDOWS:
            columns.append("%s_delta_roll%ds_mean" % (key, window))
            columns.append("%s_delta_roll%ds_std" % (key, window))
    return columns


FEATURE_COLS = BASE_FEATURE_COLS + _context_columns()

TEMPORAL_COLS = ["motion", "motion_roll3_mean", "motion_roll7_mean", "rel_pos"]

FRAME_SIZE = 96
SCREEN_SIZE = 48
DEFAULT_WORKERS = 6
CHECKPOINT_EVERY = 100
SCREEN_CHECKPOINT_EVERY = 500
REQUEST_TIMEOUT = (10, 60)
DEFAULT_TOTAL_VIDEOS = 1500
DEFAULT_POSITIVES = 800
SCREEN_BUDGET_MB = 400


def download_video(url, dest, timeout=120, retries=2):
    """Download a JSON-batch video to ``dest`` unless it already exists."""
    import requests

    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return dest
    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = dest + ".part"
    last_error = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                with open(tmp, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_error = exc
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            time.sleep(1.0 * (attempt + 1))
    raise last_error


def safe_duration(record):
    try:
        value = record.get("duration")
        return 0.0 if value is None else float(value)
    except (TypeError, ValueError):
        return 0.0


def label_second(segments, second, duration):
    """1 when the [second, second + 1) bucket overlaps a clamped segment."""
    start_of_second = float(second)
    end_of_second = float(second) + 1.0
    for segment in segments or []:
        start = max(0.0, float(segment[0]))
        end = min(float(duration), float(segment[1]))
        if end <= start:
            continue
        if start_of_second < end and end_of_second > start:
            return 1
    return 0


def smooth_probabilities(probabilities, window=3):
    series = pd.Series(np.asarray(probabilities, dtype=float))
    return series.rolling(window, center=True, min_periods=1).mean().to_numpy()


def filter_short_runs(mask, min_len):
    result = np.asarray(mask, dtype=bool).copy()
    n = result.shape[0]
    i = 0
    while i < n:
        if not result[i]:
            i += 1
            continue
        j = i
        while j < n and result[j]:
            j += 1
        if (j - i) < min_len:
            result[i:j] = False
        i = j
    return result


def mask_to_segments(mask, duration):
    mask = np.asarray(mask, dtype=bool)
    segments = []
    i = 0
    n = mask.shape[0]
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        start = max(0.0, float(i))
        end = min(float(duration), float(j))
        if end > start:
            segments.append([round(start, 3), round(end, 3)])
        i = j
    return segments


def _merge_intervals(segments):
    intervals = []
    for start, end in segments:
        start = float(start)
        end = float(end)
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def segment_iou(predicted, truth):
    predicted = _merge_intervals(predicted)
    truth = _merge_intervals(truth)
    if not predicted and not truth:
        return 1.0
    if not predicted or not truth:
        return 0.0
    i = 0
    j = 0
    intersection = 0.0
    while i < len(predicted) and j < len(truth):
        start = max(predicted[i][0], truth[j][0])
        end = min(predicted[i][1], truth[j][1])
        if end > start:
            intersection += end - start
        if predicted[i][1] < truth[j][1]:
            i += 1
        else:
            j += 1
    union = (
        sum(end - start for start, end in predicted)
        + sum(end - start for start, end in truth)
        - intersection
    )
    return 1.0 if union <= 0 else intersection / union


def probabilities_to_segments(
    probabilities, threshold, min_len, duration, window=3, merge_gap=0
):
    smoothed = smooth_probabilities(probabilities, window=window)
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


STACK_EXTRA_COLS = ["neural_prob", "neural_roll3", "neural_roll9"]


def neural_roll(probabilities):
    """3 s and 9 s centered rolling means of a per-second probability."""
    series = pd.Series(np.asarray(probabilities, dtype=np.float64))
    roll3 = series.rolling(3, center=True, min_periods=1).mean().to_numpy()
    roll9 = series.rolling(9, center=True, min_periods=1).mean().to_numpy()
    return np.stack([roll3, roll9], axis=1).astype(np.float32)


def stack_matrix(tabular, neural_probabilities):
    """Tabular rows plus the neural stream and its rolling context."""
    rows = np.asarray(tabular, dtype=np.float32)
    neural = np.asarray(neural_probabilities, dtype=np.float32).reshape(-1)
    rolls = neural_roll(neural)
    return np.concatenate([rows, neural.reshape(-1, 1), rolls], axis=1).astype(
        np.float32
    )


def enrich_context(frame):
    """Add the current context columns to a table built by an older cache."""
    missing = [name for name in FEATURE_COLS if name not in frame.columns]
    if not missing:
        return frame
    rows = frame[BASE_FEATURE_COLS].to_dict("records")
    add_temporal_context(rows)
    for name in missing:
        frame[name] = np.asarray(
            [row[name] for row in rows], dtype=np.float32
        )
    return frame


def frame_table(rgb_frames, duration):
    """Per-second light features for an array of RGB frames."""
    rows = frame_features(rgb_frames)
    frame_df = pd.DataFrame(rows)

    motion = frame_df["motion"].astype(np.float32)
    frame_df["motion_roll3_mean"] = motion.rolling(3, min_periods=1).mean()
    frame_df["motion_roll7_mean"] = motion.rolling(7, min_periods=1).mean()
    frame_df["second"] = np.arange(frame_df.shape[0], dtype=np.int32)
    frame_df["rel_pos"] = frame_df["second"].astype(np.float64) / max(float(duration), 1e-6)
    frame_df["duration"] = float(duration)
    return frame_df


def screen_tensor(thumbs):
    """Expand [T, S, S, 3] thumbnails to a [T, 6, 96, 96] float tensor."""
    if thumbs.ndim == 4:
        layer = thumbs.astype(np.float32) / 255.0
    else:
        layer = np.zeros((0, SCREEN_SIZE, SCREEN_SIZE, 3), dtype=np.float32)
    steps = layer.shape[0]
    small = np.zeros((steps, SCREEN_SIZE, SCREEN_SIZE, 6), dtype=np.float32)
    if steps:
        small[:, :, :, :3] = layer
        small[1:, :, :, 3:] = np.abs(layer[1:] - layer[:-1])
    upscaled = np.zeros((steps, FRAME_SIZE, FRAME_SIZE, 6), dtype=np.float32)
    for index in range(steps):
        upscaled[index] = cv2.resize(
            small[index], (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_LINEAR
        )
    return np.transpose(upscaled, (0, 3, 1, 2)).astype(np.float32)


def video_features(rgb_frames, duration):
    """Build the per-second feature table plus screen thumbnails."""
    if rgb_frames.shape[0] == 0:
        raise RuntimeError("No decoded frames")
    if duration is None or float(duration) <= 0:
        duration = float(rgb_frames.shape[0])
    duration = float(duration)

    steps = int(rgb_frames.shape[0])
    if duration > steps + 0.5:
        steps = int(duration)
    thumbs = np.zeros((steps, SCREEN_SIZE, SCREEN_SIZE, 3), dtype=np.uint8)
    if rgb_frames.shape[0] != steps:
        source = rgb_frames
        picked = np.clip(
            (np.arange(steps) * rgb_frames.shape[0]) // max(steps, 1),
            0,
            rgb_frames.shape[0] - 1,
        )
        source = rgb_frames[picked]
    else:
        source = rgb_frames
    for index in range(steps):
        thumbs[index] = cv2.resize(
            source[index], (SCREEN_SIZE, SCREEN_SIZE), interpolation=cv2.INTER_AREA
        )

    frame_df = frame_table(source, duration)
    frame_df = frame_df.iloc[:steps].reset_index(drop=True)
    return frame_df, thumbs


def _load_local_frames(videos_dir):
    """Offline frame cache: ``{video_id: [T, 160, 160, 3] uint8}``."""
    cache_path = os.path.join(videos_dir, "redhanded_frames.pkl")
    if not os.path.exists(cache_path):
        return {}
    with open(cache_path, "rb") as handle:
        entries = pickle.load(handle)
    return {str(entry["video_id"]): entry["frames"] for entry in entries}


def _process_record(record, session, local_frames=None, collect_screen=True):
    duration = safe_duration(record)
    record_id = str(record["id"])
    try:
        if local_frames is not None and record_id in local_frames:
            frames = np.asarray(local_frames[record_id], dtype=np.uint8)
            frames = np.stack(
                [
                    cv2.resize(
                        f, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA
                    )
                    for f in frames
                ]
            )
        else:
            frames = stream_1fps(
                record["video_url"],
                duration=duration if duration > 0 else None,
                size=(FRAME_SIZE, FRAME_SIZE),
                session=session,
                timeout=REQUEST_TIMEOUT,
            )
        frame_df, thumbs = video_features(
            frames, duration if duration > 0 else float(frames.shape[0])
        )
        effective = duration if duration > 0 else float(frames.shape[0])
        frame_df.insert(0, "video_id", record_id)
        frame_df.insert(1, "person", str(record.get("person", "")))
        frame_df["label"] = [
            label_second(record.get("segments", []), int(second), effective)
            for second in frame_df["second"]
        ]
        for column in frame_df.columns:
            if column not in ("video_id", "person"):
                frame_df[column] = frame_df[column].astype(np.float32)
        frame_df["second"] = frame_df["second"].astype(np.int32)
        frame_df["label"] = frame_df["label"].astype(np.int8)
        return (
            frame_df,
            thumbs if collect_screen else None,
            None,
        )
    except Exception as exc:
        return None, None, "%s: %s" % (record_id, exc)


def select_stratified_records(
    records,
    total=DEFAULT_TOTAL_VIDEOS,
    positives=DEFAULT_POSITIVES,
    seed=42,
):
    """Cover every person and keep all positive videos up to ``positives``."""
    rng = random.Random(seed)
    by_person = OrderedDict()
    for record in records:
        person = str(record.get("person", ""))
        by_person.setdefault(person, []).append(record)
    people = list(by_person.keys())
    rng.shuffle(people)

    positive_pool = [r for r in records if r.get("segments")]
    negative_pool = [r for r in records if not r.get("segments")]
    rng.shuffle(positive_pool)
    rng.shuffle(negative_pool)

    selected = []
    seen = set()

    def add(record):
        record_id = str(record["id"])
        if record_id in seen:
            return
        seen.add(record_id)
        selected.append(record)

    for record in positive_pool[:positives]:
        add(record)

    covered = set(str(record.get("person", "")) for record in selected)
    for person in people:
        if person in covered:
            continue
        candidates = sorted(by_person[person], key=lambda r: safe_duration(r))
        if candidates:
            add(candidates[len(candidates) // 2])
        covered.add(person)

    buckets = {}
    for record in negative_pool:
        duration = safe_duration(record)
        bucket = min(7, int(np.log2(max(duration, 1.0))))
        buckets.setdefault(bucket, []).append(record)

    order = []
    while len(order) < len(negative_pool):
        progressed = False
        for bucket in sorted(buckets):
            queue = buckets[bucket]
            while queue:
                candidate = queue.pop()
                if str(candidate["id"]) not in seen:
                    order.append(candidate)
                    progressed = True
                    break
        if not progressed:
            break

    for record in order:
        if len(selected) >= total:
            break
        add(record)

    rng.shuffle(selected)
    return selected


def build_features_cache(
    metadata_path="train.json",
    videos_dir="videos",
    cache_path="features_cache.pkl",
    screen_path="screen_cache.pkl",
    total=DEFAULT_TOTAL_VIDEOS,
    positives=DEFAULT_POSITIVES,
    workers=DEFAULT_WORKERS,
    force=False,
    offline_frames=False,
):
    with open(metadata_path, "r") as handle:
        records = json.load(handle)
    local_frames = _load_local_frames(videos_dir) if offline_frames else {}
    if local_frames:
        records = [r for r in records if str(r["id"]) in local_frames]
    selected = select_stratified_records(
        records, total=total, positives=positives
    )
    people = set(str(record.get("person", "")) for record in selected)
    n_pos = sum(bool(record.get("segments")) for record in selected)
    print(
        "Selected %d videos: %d positive, %d negative, %d people"
        % (len(selected), n_pos, len(selected) - n_pos, len(people)),
        flush=True,
    )

    if force:
        for path in (cache_path, screen_path):
            if os.path.exists(path):
                os.remove(path)

    cached = pd.DataFrame()
    if os.path.exists(cache_path):
        cached = pd.read_pickle(cache_path)
        selected_ids = set(str(record["id"]) for record in selected)
        if not cached.empty:
            cached = cached[
                cached["video_id"].astype(str).isin(selected_ids)
            ].reset_index(drop=True)
    screens = {}
    if os.path.exists(screen_path):
        with open(screen_path, "rb") as handle:
            screens = pickle.load(handle)

    processed = set(str(v) for v in cached["video_id"].unique()) if not cached.empty else set()
    pending = [r for r in selected if str(r["id"]) not in processed]
    print("%d videos pending (resume: %d cached)" % (len(pending), len(processed)), flush=True)

    if local_frames:
        print("Offline frame cache: %d videos" % len(local_frames), flush=True)

    session = build_session(max(2, workers))
    frames = [cached] if not cached.empty else []
    errors = []
    start = time.time()
    completed = 0
    screen_bytes = sum(
        int(np.asarray(value).nbytes) for value in screens.values()
    )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_process_record, record, session, local_frames): record
            for record in pending
        }
        for future in as_completed(futures):
            frame_df, thumbs, error = future.result()
            completed += 1
            if error:
                errors.append(error)
            elif frame_df is not None and not frame_df.empty:
                frame_id = str(frame_df["video_id"].iloc[0])
                if frame_id not in processed:
                    frames.append(frame_df)
                if thumbs is not None and screen_bytes < SCREEN_BUDGET_MB * 1024 * 1024:
                    screens[frame_id] = thumbs
                    screen_bytes += int(thumbs.nbytes)
            if completed % CHECKPOINT_EVERY == 0 or completed == len(pending):
                elapsed = max(time.time() - start, 1e-6)
                merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
                merged.to_pickle(cache_path)
                if completed % SCREEN_CHECKPOINT_EVERY == 0 or completed == len(pending):
                    with open(screen_path, "wb") as handle:
                        pickle.dump(screens, handle, protocol=4)
                print(
                    "Checkpoint %d/%d | %.2f videos/sec | %d rows | %d videos | %.1f MB | failed %d"
                    % (
                        completed,
                        len(pending),
                        completed / elapsed,
                        len(merged),
                        len(screens),
                        screen_bytes / (1024.0 * 1024.0),
                        len(errors),
                    ),
                    flush=True,
                )

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    merged.to_pickle(cache_path)
    with open(screen_path, "wb") as handle:
        pickle.dump(screens, handle, protocol=4)
    elapsed = max(time.time() - start, 1e-6)
    saved_videos = merged["video_id"].nunique() if not merged.empty else 0
    print(
        "Saved %d rows for %d videos to %s (%d videos have screen thumbnails)"
        % (len(merged), saved_videos, cache_path, len(screens)),
        flush=True,
    )
    print(
        "Extraction speed: %.2f videos/sec (%.1f s for %d videos)"
        % (completed / elapsed, elapsed, completed),
        flush=True,
    )
    success_rate = 100.0 * completed / max(len(pending) + len(processed), 1)
    print(
        "Download success rate: %.1f%% (%d ok, %d failed)"
        % (100.0 - 100.0 * len(errors) / max(len(pending), 1), len(pending) - len(errors), len(errors)),
        flush=True,
    )
    print("Selected-video success rate: %.1f%%" % success_rate, flush=True)
    if errors:
        print("First failure: %s" % errors[0], flush=True)
    return merged


def extract_video_features(path, duration=None):
    """Inference-time features for one local video file."""
    frames = stream_1fps(path, duration=duration, size=(FRAME_SIZE, FRAME_SIZE))
    frame_df, thumbs = video_features(frames, duration)
    for column in frame_df.columns:
        if column != "video_id":
            frame_df[column] = frame_df[column].astype(np.float32)
    return frame_df, thumbs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract Caught Slacking features")
    parser.add_argument("--metadata", default="train.json")
    parser.add_argument("--videos-dir", default="videos")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--screen-cache", default="screen_cache.pkl")
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL_VIDEOS)
    parser.add_argument("--positives", type=int, default=DEFAULT_POSITIVES)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--offline-frames", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    build_features_cache(
        metadata_path=args.metadata,
        videos_dir=args.videos_dir,
        cache_path=args.cache,
        screen_path=args.screen_cache,
        total=args.total,
        positives=args.positives,
        workers=args.workers,
        force=args.force,
        offline_frames=args.offline_frames,
    )


if __name__ == "__main__":
    main()
