"""Feature extraction for the Caught Slacking challenge.

The module downloads a balanced sample of training videos, samples one frame
per second with OpenCV, and writes per-second visual/temporal features to a
pickle cache.  The same feature function is reused by predict.py so training
and inference see identical inputs.
"""

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import cv2
import numpy as np
import pandas as pd
import requests
import torch
import timm
from engine.stream import stream_1fps
from engine.color_light import frame_features


FEATURE_COLS = [
    "brightness_mean",
    "brightness_std",
    "motion",
    "motion_roll3_mean",
    "motion_roll3_std",
    "motion_roll7_mean",
    "motion_roll7_std",
    "edge_density",
    "saturation_mean",
    "saturation_std",
    "rel_pos",
    "duration",
]

VISUAL_COLS = ["cos_t_prev1", "cos_t_prev3", "l2_embedding_delta"]
BACKBONE_NAME = "mobilenetv3_small_050.lamb_in1k"
HF_BACKBONE_NAME = "timm/mobilenetv3_small_050.lamb_in1k"
EMBEDDING_COLUMN = "visual_embedding"
BACKBONE_BATCH_SIZE = 32
FRAME_WIDTH = 160
FRAME_HEIGHT = 160
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)

SMOOTH_WINDOW = 3
FEATURE_VERSION = 1


def video_extension(url):
    """Return a safe local extension for a video URL."""
    path = urlparse(url).path
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".mp4", ".webm", ".mkv", ".mov", ".avi"):
        ext = ".mp4"
    return ext


def video_path_for(record, videos_dir):
    """Local cache path for a metadata record."""
    return os.path.join(videos_dir, str(record["id"]) + video_extension(record["video_url"]))


def download_video(url, dest, timeout=120, retries=3):
    """Download a video unless a non-empty local copy already exists.

    Failed partial downloads are removed and retried a few times, which makes
    the 1,555-video test batch tolerant of transient CDN/SSL errors.
    """
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return dest

    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)

    tmp = dest + ".part"
    headers = {"User-Agent": "redhanded-haggle/1.0"}
    last_error = None
    for attempt in range(retries):
        try:
            with requests.get(
                url, stream=True, timeout=timeout, headers=headers
            ) as response:
                response.raise_for_status()
                expected = response.headers.get("Content-Length")
                encoding = response.headers.get("Content-Encoding")
                written = 0
                with open(tmp, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            written += len(chunk)
                if (
                    expected is not None
                    and encoding is None
                    and int(expected) > 0
                    and written != int(expected)
                ):
                    raise IOError(
                        "Incomplete download: %d of %s bytes" % (written, expected)
                    )
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_error = exc
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise last_error


def _read_frame_at(cap, second, duration, fps):
    """Seek to the middle of a one-second bucket and read a frame."""
    t = min(second + 0.5, max(duration - 0.05, 0.0))
    seek_ok = cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, frame = cap.read()
    if (not seek_ok or not ok or frame is None) and fps > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
    if not ok:
        return None
    return frame


def build_visual_backbone(pretrained=True):
    """Create the shared visual backbone with optional pretrained weights."""
    model_name = (
        "hf-hub:timm/mobilenetv3_small_050.lamb_in1k"
        if pretrained
        else BACKBONE_NAME
    )
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=0,
    )
    model.eval()
    return model


def extract_visual_embeddings(frames, backbone, batch_size=BACKBONE_BATCH_SIZE):
    """Encode RGB uint8 frames into one embedding per second."""
    if not frames:
        return np.zeros((0, 0), dtype=np.float32)

    tensors = []
    mean = torch.tensor(NORM_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(NORM_STD, dtype=torch.float32).view(1, 3, 1, 1)
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(
            rgb,
            (FRAME_WIDTH, FRAME_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0)
        tensors.append((tensor - mean) / std)

    embeddings = []
    with torch.no_grad():
        for start in range(0, len(tensors), batch_size):
            batch = torch.cat(tensors[start:start + batch_size], dim=0)
            output = backbone(batch)
            embeddings.append(output.cpu().numpy().astype(np.float32))
    return np.concatenate(embeddings, axis=0)


def extract_video_features(video_path, duration=None, visual_backbone=None):
    """Extract one row per second for a video.

    Args:
        video_path: Local path to an mp4/webm file.
        duration: Optional metadata duration.  When supplied it defines the
            number of seconds and the relative position feature, matching the
            labels in train.json.

    Returns:
        (DataFrame, duration_seconds).  The DataFrame contains ``second`` and
        all columns in FEATURE_COLS.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video: %s" % video_path)

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        actual_duration = 0.0
        if fps and fps > 0 and frame_count and frame_count > 0:
            actual_duration = float(frame_count) / float(fps)

        if duration is None or float(duration) <= 0:
            duration = actual_duration
        if duration is None or float(duration) <= 0:
            raise RuntimeError("Unknown duration for video: %s" % video_path)

        duration = float(duration)
        n_seconds = int(math.ceil(duration - 1e-9))
        n_seconds = max(1, n_seconds)

        rows = []
        visual_frames = []
        previous_gray = None
        previous_saturation = 0.0
        previous_brightness = 0.0
        previous_edges = 0.0
        failed_reads = 0

        for second in range(n_seconds):
            frame = _read_frame_at(cap, second, duration, fps)

            if frame is not None:
                frame = cv2.resize(
                    frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA
                )
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                saturation = hsv[:, :, 1]
                edges = cv2.Canny(gray, 100, 200)
                brightness_mean = float(gray.mean()) / 255.0
                brightness_std = float(gray.std()) / 255.0
                saturation_mean = float(saturation.mean()) / 255.0
                saturation_std = float(saturation.std()) / 255.0
                edge_density = float((edges > 0).mean())
            else:
                failed_reads += 1
                # Reuse the last good frame for a small number of failures.
                if previous_gray is not None:
                    gray = previous_gray.copy()
                else:
                    gray = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
                frame = np.zeros(
                    (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8
                )
                brightness_mean = previous_brightness
                brightness_std = 0.0
                saturation_mean = previous_saturation
                saturation_std = 0.0
                edge_density = previous_edges
            visual_frames.append(frame.copy())

            if previous_gray is None:
                motion = 0.0
            else:
                motion = float(np.mean(cv2.absdiff(gray, previous_gray))) / 255.0

            rows.append(
                {
                    "second": second,
                    "brightness_mean": brightness_mean,
                    "brightness_std": brightness_std,
                    "motion": motion,
                    "edge_density": edge_density,
                    "saturation_mean": saturation_mean,
                    "saturation_std": saturation_std,
                }
            )

            previous_gray = gray
            previous_brightness = brightness_mean
            previous_saturation = saturation_mean
            previous_edges = edge_density

        max_failures = max(2, n_seconds // 3)
        if failed_reads > max_failures:
            raise RuntimeError(
                "Too many failed frame reads (%d/%d) for %s"
                % (failed_reads, n_seconds, video_path)
            )

        frame_df = pd.DataFrame(rows)
        motion = frame_df["motion"]

        frame_df["motion_roll3_mean"] = motion.rolling(3, min_periods=1).mean()
        frame_df["motion_roll3_std"] = (
            motion.rolling(3, min_periods=1).std(ddof=0).fillna(0.0)
        )
        frame_df["motion_roll7_mean"] = motion.rolling(7, min_periods=1).mean()
        frame_df["motion_roll7_std"] = (
            motion.rolling(7, min_periods=1).std(ddof=0).fillna(0.0)
        )
        frame_df["rel_pos"] = frame_df["second"].astype(float) / duration
        frame_df["duration"] = duration

        if visual_backbone is None:
            visual_backbone = build_visual_backbone(pretrained=True)
        visual_embeddings = extract_visual_embeddings(
            visual_frames, visual_backbone
        )
        if visual_embeddings.shape[0] != frame_df.shape[0]:
            visual_embeddings = np.zeros(
                (frame_df.shape[0], 576), dtype=np.float32
            )

        frame_df[EMBEDDING_COLUMN] = [
            visual_embeddings[index].copy()
            for index in range(frame_df.shape[0])
        ]
        cos_prev1 = np.zeros(frame_df.shape[0], dtype=np.float32)
        cos_prev3 = np.zeros(frame_df.shape[0], dtype=np.float32)
        l2_delta = np.zeros(frame_df.shape[0], dtype=np.float32)
        if frame_df.shape[0] > 1:
            previous = visual_embeddings[:-1]
            current = visual_embeddings[1:]
            dot = np.sum(previous * current, axis=1)
            norms = np.linalg.norm(previous, axis=1) * np.linalg.norm(
                current, axis=1
            )
            cos_prev1[1:] = np.divide(
                dot,
                norms,
                out=np.zeros_like(dot),
                where=norms > 1e-8,
            )
            l2_delta[1:] = np.linalg.norm(current - previous, axis=1)
        if frame_df.shape[0] > 3:
            previous = visual_embeddings[:-3]
            current = visual_embeddings[3:]
            dot = np.sum(previous * current, axis=1)
            norms = np.linalg.norm(previous, axis=1) * np.linalg.norm(
                current, axis=1
            )
            cos_prev3[3:] = np.divide(
                dot,
                norms,
                out=np.zeros_like(dot),
                where=norms > 1e-8,
            )
        frame_df["cos_t_prev1"] = cos_prev1
        frame_df["cos_t_prev3"] = cos_prev3
        frame_df["l2_embedding_delta"] = l2_delta

        frame_df = frame_df[
            ["second"] + FEATURE_COLS + VISUAL_COLS + [EMBEDDING_COLUMN]
        ]
        return frame_df, duration
    finally:
        cap.release()

def label_second(segments, second, duration):
    """1 when the [second, second+1) bucket overlaps a clamped segment."""
    start_of_second = float(second)
    end_of_second = float(second) + 1.0
    for segment in segments:
        start = max(0.0, float(segment[0]))
        end = min(float(duration), float(segment[1]))
        if end <= start:
            continue
        if start_of_second < end and end_of_second > start:
            return 1
    return 0


def smooth_probabilities(probabilities, window=SMOOTH_WINDOW):
    """Centered rolling mean over a short window."""
    series = pd.Series(np.asarray(probabilities, dtype=float))
    return series.rolling(window, center=True, min_periods=1).mean().to_numpy()


def filter_short_runs(mask, min_len):
    """Remove runs of True shorter than min_len seconds."""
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
    """Convert a per-second boolean mask to clamped [start, end] pairs."""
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


def probabilities_to_segments(
    probabilities,
    threshold,
    min_len,
    duration,
    window=SMOOTH_WINDOW,
    merge_gap=0,
):
    """Smooth, threshold, filter short runs, and merge close runs."""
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


def _merge_intervals(segments):
    """Merge overlapping intervals and discard empty ones."""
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


def _total_length(intervals):
    return sum(end - start for start, end in intervals)


def segment_iou(predicted, truth):
    """Temporal IoU for two lists of [start, end] pairs.

    Intervals are merged before intersection so overlapping ground-truth
    segments cannot double-count overlap.
    """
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

    union = _total_length(predicted) + _total_length(truth) - intersection
    if union <= 0:
        return 1.0
    return intersection / union

def _safe_duration(record):
    """Return a numeric duration, treating missing/null values as zero."""
    try:
        value = record.get("duration")
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _select_screen_records(records, n_pos=500, n_neg=500, seed=42):
    rng = random.Random(seed)
    positives = [record for record in records if record.get("segments")]
    negatives = [record for record in records if not record.get("segments")]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    selected = []
    selected_ids = set()
    used_people = set()
    for candidates, target in ((positives, n_pos), (negatives, n_neg)):
        for record in candidates:
            person = str(record.get("person", "") or "")
            if person and person in used_people:
                continue
            selected.append(record)
            selected_ids.add(str(record["id"]))
            if person:
                used_people.add(person)
            if sum(
                bool(item.get("segments")) == bool(record.get("segments"))
                for item in selected
            ) >= target:
                break

    for candidates, target in ((positives, n_pos), (negatives, n_neg)):
        current = sum(bool(item.get("segments")) for item in selected) if candidates is positives else sum(not bool(item.get("segments")) for item in selected)
        for record in candidates:
            if current >= target:
                break
            record_id = str(record["id"])
            if record_id in selected_ids:
                continue
            selected.append(record)
            selected_ids.add(record_id)
            current += 1
    return selected


def select_balanced_records(records, n_pos, n_neg, seed=42, max_duration=None):
    """Deterministically select balanced positive/negative records."""
    if max_duration is not None:
        records = [
            r for r in records if _safe_duration(r) <= float(max_duration)
        ]
    rng = random.Random(seed)
    rng.shuffle(records)

    positives = []
    negatives = []
    used_people = set()
    for record in records:
        person = str(record.get("person", "") or "")
        person_key = person if person else "id:" + str(record.get("id", ""))
        if person_key in used_people:
            continue
        if record.get("segments"):
            if len(positives) < n_pos:
                positives.append(record)
                used_people.add(person_key)
        elif len(negatives) < n_neg:
            negatives.append(record)
            used_people.add(person_key)
        if len(positives) >= n_pos and len(negatives) >= n_neg:
            break
    selected = positives + negatives
    rng.shuffle(selected)
    return selected


def _process_record(record, collect_screen=False, screen_size=96):
    """Stream one record in memory and extract all engine features."""
    duration = _safe_duration(record)
    try:
        rgb_frames = stream_1fps(
            record["video_url"],
            duration=duration if duration > 0 else None,
            size=(FRAME_WIDTH, FRAME_HEIGHT),
        )
        if rgb_frames.shape[0] == 0:
            raise RuntimeError("PyAV returned no frames")
        if duration <= 0:
            duration = float(rgb_frames.shape[0])

        frame_rows = []
        previous_gray = None
        previous_bgr = None
        screen_frames = None
        if collect_screen:
            screen_frames = np.zeros(
                (rgb_frames.shape[0], screen_size, screen_size, 6),
                dtype=np.uint8,
            )
        for index, rgb in enumerate(rgb_frames):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            saturation = hsv[:, :, 1]
            edges = cv2.Canny(gray, 100, 200)
            motion = (
                0.0 if previous_gray is None
                else float(np.mean(cv2.absdiff(gray, previous_gray))) / 255.0
            )
            frame_rows.append(
                {
                    "second": index,
                    "brightness_mean": float(gray.mean()) / 255.0,
                    "brightness_std": float(gray.std()) / 255.0,
                    "motion": motion,
                    "edge_density": float((edges > 0).mean()),
                    "saturation_mean": float(saturation.mean()) / 255.0,
                    "saturation_std": float(saturation.std()) / 255.0,
                }
            )
            previous_gray = gray
            if collect_screen:
                small_rgb = cv2.resize(
                    rgb,
                    (screen_size, screen_size),
                    interpolation=cv2.INTER_AREA,
                )
                if previous_bgr is None:
                    difference = np.zeros((screen_size, screen_size, 3), dtype=np.uint8)
                else:
                    previous_rgb = cv2.cvtColor(previous_bgr, cv2.COLOR_BGR2RGB)
                    previous_small = cv2.resize(
                        previous_rgb,
                        (screen_size, screen_size),
                        interpolation=cv2.INTER_AREA,
                    )
                    difference = cv2.absdiff(previous_small, small_rgb)
                screen_frames[index, :, :, :3] = small_rgb
                screen_frames[index, :, :, 3:] = difference
            previous_bgr = bgr

        frame_df = pd.DataFrame(frame_rows)
        motion = frame_df["motion"]
        frame_df["motion_roll3_mean"] = motion.rolling(3, min_periods=1).mean()
        frame_df["motion_roll3_std"] = motion.rolling(3, min_periods=1).std(ddof=0).fillna(0.0)
        frame_df["motion_roll7_mean"] = motion.rolling(7, min_periods=1).mean()
        frame_df["motion_roll7_std"] = motion.rolling(7, min_periods=1).std(ddof=0).fillna(0.0)
        frame_df["rel_pos"] = frame_df["second"].astype(float) / duration
        frame_df["duration"] = duration

        behavioral = frame_features(rgb_frames)
        behavioral_frame = pd.DataFrame(behavioral)
        for column in behavioral_frame.columns:
            frame_df[column] = behavioral_frame[column].to_numpy(dtype=np.float32)
    except Exception as exc:
        return None, None, "%s: %s" % (record.get("id", "?"), exc)
    frame_df.insert(0, "video_id", str(record["id"]))
    frame_df.insert(1, "person", str(record.get("person", "")))
    frame_df["label"] = [
        label_second(record.get("segments", []), int(second), duration)
        for second in frame_df["second"]
    ]

    for column in frame_df.columns:
        if column not in ("video_id", "person", "visual_embedding"):
            try:
                frame_df[column] = frame_df[column].astype(np.float32)
            except (TypeError, ValueError):
                pass
    return (
        frame_df,
        (
            (
                screen_frames,
                bool(record.get("segments")),
                str(record.get("person", "")),
            )
            if collect_screen
            else None
        ),
        None,
    )


def build_features_cache(
    metadata_path="train.json",
    videos_dir="videos",
    cache_path="features_cache.pkl",
    limit=None,
    seed=42,
    workers=8,
    delete_videos=False,
    force=False,
    max_duration=None,
):
    """Build or resume the per-second feature cache."""
    with open(metadata_path, "r") as handle:
        records = json.load(handle)

    if limit is None:
        selected = records
        n_pos = len([record for record in records if record.get("segments")])
        n_neg = len([record for record in records if not record.get("segments")])
    else:
        n_pos = limit // 2 + (limit % 2)
        n_neg = limit // 2
        selected = select_balanced_records(
            records, n_pos, n_neg, seed=seed, max_duration=max_duration
        )
    print(
        "Selected %d videos (%d positive, %d negative)"
        % (len(selected), n_pos, n_neg)
    )

    if force and os.path.exists(cache_path):
        os.remove(cache_path)

    if os.path.exists(cache_path):
        cached = pd.read_pickle(cache_path)
        if "video_id" not in cached.columns:
            cached = pd.DataFrame()
    else:
        cached = pd.DataFrame()

    selected_ids = set(str(record["id"]) for record in selected)
    processed = set()
    if not cached.empty:
        cached_ids = set(str(v) for v in cached["video_id"].unique())
        extra_ids = cached_ids - selected_ids
        if extra_ids:
            print(
                "Dropping %d cached videos outside the current selection"
                % len(extra_ids)
            )
            cached = cached[
                cached["video_id"].astype(str).isin(selected_ids)
            ].reset_index(drop=True)
        processed = set(str(v) for v in cached["video_id"].unique())
        print("Resuming from %s (%d videos cached)" % (cache_path, len(processed)))

    pending = [r for r in selected if str(r["id"]) not in processed]
    print("%d videos still need features" % len(pending))

    frames = [] if cached.empty else [cached]
    errors = []
    completed = 0
    start_time = time.time()
    screen_cache_path = "screen_frames_cache.pkl"
    screen_items = {}
    if os.path.exists(screen_cache_path):
        screen_items = pd.read_pickle(screen_cache_path)
    screen_records = _select_screen_records(selected, n_pos=500, n_neg=500, seed=seed)
    screen_record_ids = set(str(record["id"]) for record in screen_records)
    pending_by_id = {str(record["id"]): record for record in pending}
    for record in screen_records:
        record_id = str(record["id"])
        if record_id not in screen_items and record_id not in pending_by_id:
            pending_by_id[record_id] = record
    pending = list(pending_by_id.values())

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(
                _process_record,
                record,
                str(record["id"]) in screen_record_ids
                and str(record["id"]) not in screen_items,
            ): record
            for record in pending
        }
        for future in as_completed(futures):
            frame_df, screen_result, error = future.result()
            completed += 1
            if error:
                errors.append(error)
                print("FAILED %s" % error)
            elif frame_df is not None and not frame_df.empty:
                record_id = str(frame_df["video_id"].iloc[0])
                if record_id not in processed:
                    frames.append(frame_df)
                if screen_result is not None:
                    screen_items[record_id] = screen_result

            if completed % 500 == 0 or completed == len(pending):
                merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
                merged.to_pickle(cache_path)
                pd.to_pickle(
                    {
                        record_id: screen_items[record_id]
                        for record_id in screen_record_ids
                        if record_id in screen_items
                    },
                    screen_cache_path,
                )
                elapsed = time.time() - start_time
                print(
                    "Checkpoint %d/%d (%.1fs, %d rows, %d videos)"
                    % (
                        completed,
                        len(pending),
                        elapsed,
                        len(merged),
                        len(set(str(v) for v in merged["video_id"].unique())) if not merged.empty else 0,
                    )
                )

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    merged.to_pickle(cache_path)
    balanced_ids = {
        record_id for record_id in screen_record_ids if record_id in screen_items
    }
    pd.to_pickle(
        {
            record_id: screen_items[record_id]
            for record_id in balanced_ids
        },
        "screen_frames_cache.pkl",
    )
    screen_positive_count = sum(
        bool(screen_items[record_id][1]) for record_id in balanced_ids
    )
    print(
        "Balanced screen cache: %d positive, %d negative"
        % (screen_positive_count, len(balanced_ids) - screen_positive_count)
    )
    final_ids = set(str(v) for v in merged["video_id"].unique()) if not merged.empty else set()
    print(
        "Saved %d rows for %d/%d selected videos to %s"
        % (len(merged), len(final_ids), len(selected), cache_path)
    )
    if errors:
        print("%d videos failed" % len(errors))
    if len(final_ids) != len(selected):
        print(
            "WARNING: selected %d videos but only %d have features"
            % (len(selected), len(final_ids))
        )
    return merged


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract Caught Slacking features")
    parser.add_argument("--metadata", default="train.json")
    parser.add_argument("--videos-dir", default="videos")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--delete-videos", action="store_true")
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    build_features_cache(
        metadata_path=args.metadata,
        videos_dir=args.videos_dir,
        cache_path=args.cache,
        limit=args.limit,
        seed=args.seed,
        workers=args.workers,
        delete_videos=args.delete_videos,
        force=args.force,
        max_duration=args.max_duration,
    )


if __name__ == "__main__":
    main()
