"""Data preparation, frame sampling, datasets, and post-processing helpers."""

import json
import math
import os
import pickle
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
import torch
from torch.utils.data import Dataset, Sampler

IMG_SIZE = 160
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)
FRAME_CACHE = "cache/redhanded_frames.pkl"


def safe_duration(record):
    try:
        value = record.get("duration")
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def video_extension(url):
    path = urlparse(url).path
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".mp4", ".webm", ".mkv", ".mov", ".avi"):
        ext = ".mp4"
    return ext


def video_path_for(record, videos_dir):
    return os.path.join(
        videos_dir, str(record["id"]) + video_extension(record["video_url"])
    )


def download_video(url, dest, timeout=(10, 30), retries=4):
    """Download a video unless a non-empty local copy already exists."""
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
                time.sleep(2.0 * (2 ** attempt))
    raise last_error


def select_balanced_records(
    metadata_path, n_pos, n_neg, seed=42, max_duration=None
):
    """Deterministically select balanced positive/negative metadata records."""
    with open(metadata_path, "r") as handle:
        records = json.load(handle)
    if max_duration is not None:
        records = [
            record
            for record in records
            if safe_duration(record) <= float(max_duration)
        ]
    positives = [record for record in records if record.get("segments")]
    negatives = [record for record in records if not record.get("segments")]
    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    selected = positives[:n_pos] + negatives[:n_neg]
    rng.shuffle(selected)
    return selected


def _read_frame_at(cap, second, duration, fps):
    """Seek to the middle of a one-second bucket and return one BGR frame."""
    t = min(second + 0.5, max(duration - 0.05, 0.0))
    if cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0):
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
    if fps > 0:
        if cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)):
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
    return None


def decode_video_frames(video_path, duration=None, img_size=IMG_SIZE):
    """Decode one RGB frame per second as uint8 [T, H, W, 3]."""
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
        n_seconds = max(1, int(math.ceil(duration - 1e-9)))
        frames = np.zeros(
            (n_seconds, img_size, img_size, 3), dtype=np.uint8
        )
        good = 0
        for second in range(n_seconds):
            frame = _read_frame_at(cap, second, duration, fps)
            if frame is None:
                continue
            frame = cv2.resize(
                frame, (img_size, img_size), interpolation=cv2.INTER_AREA
            )
            frames[second] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            good += 1
        if good < max(1, n_seconds // 2):
            raise RuntimeError(
                "Too many failed frames (%d/%d): %s" % (good, n_seconds, video_path)
            )
        return frames, duration
    finally:
        cap.release()


def label_second(segments, second, duration):
    bucket_start = float(second)
    bucket_end = float(second) + 1.0
    for segment in segments:
        start = max(0.0, float(segment[0]))
        end = min(float(duration), float(segment[1]))
        if end <= start:
            continue
        if bucket_start < end and bucket_end > start:
            return 1
    return 0


def _process_record(record, videos_dir, img_size):
    local_path = video_path_for(record, videos_dir)
    try:
        download_video(record["video_url"], local_path)
        frames, duration = decode_video_frames(
            local_path, duration=record.get("duration"), img_size=img_size
        )
    except Exception as exc:
        return None, "%s: %s" % (record.get("id", "?"), exc)

    labels = np.asarray(
        [
            label_second(record.get("segments", []), second, duration)
            for second in range(frames.shape[0])
        ],
        dtype=np.int8,
    )
    item = {
        "video_id": str(record["id"]),
        "person": str(record.get("person", "")),
        "duration": float(duration),
        "frames": frames,
        "labels": labels,
        "positive": int(labels.max()) if labels.size else 0,
    }
    try:
        os.remove(local_path)
    except OSError:
        pass
    return item, None


def build_frame_cache(
    metadata_path="train.json",
    cache_path=FRAME_CACHE,
    videos_dir="videos",
    n_pos=125,
    n_neg=125,
    seed=42,
    max_duration=60,
    workers=6,
    img_size=IMG_SIZE,
    force=False,
):
    """Download videos, extract 1 FPS frames, and cache them locally."""
    selected = select_balanced_records(
        metadata_path, n_pos, n_neg, seed=seed, max_duration=max_duration
    )
    selected_ids = set(str(record["id"]) for record in selected)
    print(
        "Selected %d videos (%d positive, %d negative)"
        % (len(selected), n_pos, n_neg)
    )

    if force and os.path.exists(cache_path):
        os.remove(cache_path)

    items = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as handle:
                cached = pickle.load(handle)
            items = {
                str(item["video_id"]): item
                for item in cached
                if str(item["video_id"]) in selected_ids
            }
            print("Resuming with %d cached videos" % len(items))
        except Exception as exc:
            print("Could not resume cache (%s); rebuilding" % exc)
            items = {}

    pending = [
        record for record in selected if str(record["id"]) not in items
    ]
    print("%d videos still need frames" % len(pending))

    parent = os.path.dirname(cache_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    os.makedirs(videos_dir, exist_ok=True)

    errors = []
    completed = 0
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_process_record, record, videos_dir, img_size): record
            for record in pending
        }
        for future in as_completed(futures):
            item, error = future.result()
            completed += 1
            if error:
                errors.append(error)
                print("FAILED %s" % error)
            elif item is not None:
                items[item["video_id"]] = item

            if completed % 20 == 0 or completed == len(pending):
                with open(cache_path, "wb") as handle:
                    pickle.dump(list(items.values()), handle, protocol=4)
                elapsed = time.time() - start_time
                print(
                    "Frames %d/%d (%.1fs, %d videos cached)"
                    % (completed, len(pending), elapsed, len(items))
                )

    if errors:
        # One sequential retry is cheap and often clears transient CDN errors.
        print("Retrying %d failed videos" % len(errors))
        failed_ids = set(error.split(":", 1)[0] for error in errors)
        retry_records = [
            record for record in selected if str(record["id"]) in failed_ids
        ]
        for record in retry_records:
            item, error = _process_record(record, videos_dir, img_size)
            if error:
                print("RETRY FAILED %s" % error)
            elif item is not None:
                items[item["video_id"]] = item

    with open(cache_path, "wb") as handle:
        pickle.dump(list(items.values()), handle, protocol=4)

    positive = sum(1 for item in items.values() if item["positive"])
    negative = len(items) - positive
    print(
        "Cached %d videos (%d positive, %d negative), %d frames"
        % (
            len(items),
            positive,
            negative,
            sum(item["frames"].shape[0] for item in items.values()),
        )
    )
    if len(items) < len(selected):
        print(
            "WARNING: %d/%d selected videos have frames"
            % (len(items), len(selected))
        )
    return list(items.values())


def load_frame_cache(cache_path=FRAME_CACHE):
    with open(cache_path, "rb") as handle:
        return pickle.load(handle)


class FrameSequenceDataset(Dataset):
    """Return normalized frame sequences and per-second labels."""

    def __init__(self, items, img_size=IMG_SIZE):
        self.items = list(items)
        self.img_size = img_size
        self.mean = torch.tensor(NORM_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(NORM_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        frames = torch.from_numpy(item["frames"]).permute(0, 3, 1, 2).float()
        frames = frames / 255.0
        frames = (frames - self.mean) / self.std
        labels = torch.from_numpy(item["labels"].astype(np.float32))
        return (
            frames,
            labels,
            float(item["duration"]),
            str(item["video_id"]),
        )


def collate_sequences(batch):
    """Pad variable-length videos into a single batch."""
    lengths = [sample[0].shape[0] for sample in batch]
    max_len = max(lengths)
    batch_size = len(batch)
    channels, height, width = batch[0][0].shape[1:]
    frames = torch.zeros(batch_size, max_len, channels, height, width)
    labels = torch.zeros(batch_size, max_len)
    mask = torch.zeros(batch_size, max_len)
    durations = torch.zeros(batch_size)
    video_ids = []

    for index, (video_frames, video_labels, duration, video_id) in enumerate(batch):
        steps = video_frames.shape[0]
        frames[index, :steps] = video_frames
        labels[index, :steps] = video_labels
        mask[index, :steps] = 1.0
        durations[index] = duration
        video_ids.append(video_id)
    return frames, labels, mask, durations, video_ids


class BucketBatchSampler(Sampler):
    """Group similar-length videos into batches, then shuffle batch order."""

    def __init__(self, lengths, batch_size=8, shuffle=True, seed=42):
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        order = sorted(range(len(lengths)), key=lambda index: lengths[index])
        self.batches = [
            order[start : start + self.batch_size]
            for start in range(0, len(order), self.batch_size)
        ]
        if shuffle:
            random.Random(seed).shuffle(self.batches)

    def __iter__(self):
        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)


def smooth_probabilities(probabilities, window=3):
    """Centered rolling mean with edge padding."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if window <= 1 or probabilities.size == 0:
        return probabilities
    pad = window // 2
    padded = np.pad(probabilities, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[: probabilities.shape[0]]


def mask_to_segments(mask, duration, merge_gap=0, min_len=1):
    """Convert a per-second mask into merged, filtered, clamped segments."""
    mask = np.asarray(mask, dtype=bool)
    runs = []
    index = 0
    while index < mask.shape[0]:
        if not mask[index]:
            index += 1
            continue
        end = index
        while end < mask.shape[0] and mask[end]:
            end += 1
        runs.append([float(index), float(end)])
        index = end

    merged = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= float(merge_gap):
            merged[-1][1] = max(merged[-1][1], run[1])
        else:
            merged.append(run)

    segments = []
    for start, end in merged:
        start = max(0.0, start)
        end = min(float(duration), end)
        if end - start >= float(min_len) and end > start:
            segments.append([round(start, 3), round(end, 3)])
    return segments


def probabilities_to_segments(
    probabilities,
    threshold,
    duration,
    merge_gap=0,
    min_len=1,
    window=3,
):
    smoothed = smooth_probabilities(probabilities, window=window)
    mask = smoothed >= float(threshold)
    return mask_to_segments(
        mask, duration, merge_gap=merge_gap, min_len=min_len
    )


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
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def segment_iou(predicted, truth):
    """Temporal IoU with merged intervals."""
    predicted = _merge_intervals(predicted)
    truth = _merge_intervals(truth)
    if not predicted and not truth:
        return 1.0
    if not predicted or not truth:
        return 0.0

    intersection = 0.0
    i = 0
    j = 0
    while i < len(predicted) and j < len(truth):
        start = max(predicted[i][0], truth[j][0])
        end = min(predicted[i][1], truth[j][1])
        if end > start:
            intersection += end - start
        if predicted[i][1] < truth[j][1]:
            i += 1
        else:
            j += 1

    pred_len = sum(end - start for start, end in predicted)
    truth_len = sum(end - start for start, end in truth)
    union = pred_len + truth_len - intersection
    if union <= 0:
        return 1.0
    return intersection / union
