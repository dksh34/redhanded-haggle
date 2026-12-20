"""Offline prediction for RedHanded + HandyMechanics (no torch needed).

Default usage (Haggle style):
    python predict.py

Reads ``test/videos.csv`` (located next to this file or in the CWD), uses
``test/embeddings.npz`` and ``test/frames/`` when present, and writes
``predictions.csv`` next to this file with columns ``video_id,segments``.

Optional single-video testing:
    python predict.py --video path/to/video.mp4 --duration 45
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from engine.native_models import load_base_artifacts  # noqa: E402
from engine.router import video_summary  # noqa: E402
from extract_features import (  # noqa: E402
    FEATURE_COLS,
    TEMPORAL_COLS,
    enrich_context,
    video_features,
)
from handy_mechanics.gold_crossref import embed_projection  # noqa: E402
from handy_mechanics.pipeline import HandyMechanicsPipeline  # noqa: E402

FRAME_SIZE = 160
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v")

_BASE = None
_HANDY = None
_PROJECTION = None
_EMBEDDINGS = None
_EMBED_KEYS = None


def _natural_key(text):
    parts = re.split(r"(\d+)", text)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def _get_base():
    global _BASE
    if _BASE is None:
        _BASE = load_base_artifacts(BASE_DIR)
    return _BASE


def _get_handy():
    global _HANDY
    if _HANDY is None:
        _HANDY = HandyMechanicsPipeline(BASE_DIR)
    return _HANDY


def _get_projection():
    global _PROJECTION
    if _PROJECTION is None:
        _PROJECTION = embed_projection()
    return _PROJECTION


def _resolve_test_dir(explicit=None):
    candidates = []
    if explicit:
        candidates.append(os.path.abspath(explicit))
    candidates.append(os.path.join(BASE_DIR, "test"))
    candidates.append(os.path.join(os.getcwd(), "test"))
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "videos.csv")):
            return candidate
    if explicit:
        return os.path.abspath(explicit)
    return None


def _find_column(columns, candidates):
    lowered = {}
    for column in columns:
        lowered[str(column).strip().lower()] = column
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def read_videos_csv(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    id_col = _find_column(
        fieldnames,
        [
            "video_id",
            "id",
            "video",
            "filename",
            "file_name",
            "file",
            "name",
            "path",
            "video_path",
            "url",
            "video_url",
        ],
    )
    duration_col = _find_column(
        fieldnames,
        ["duration", "length", "seconds", "duration_sec", "duration_seconds"],
    )
    path_col = _find_column(
        fieldnames, ["video_path", "path", "local_path", "file_path"]
    )
    url_col = _find_column(fieldnames, ["video_url", "url"])
    filename_col = _find_column(
        fieldnames, ["filename", "file_name", "file", "name"]
    )
    records = []
    for index, row in enumerate(rows):
        raw_id = str(row.get(id_col, index)) if id_col else str(index)
        raw_id = raw_id.strip()
        stem = os.path.splitext(os.path.basename(raw_id))[0]
        if id_col and str(id_col).strip().lower() in ("video_id", "id"):
            video_id = raw_id
        else:
            video_id = stem or raw_id
        filename = ""
        if filename_col:
            filename = str(row.get(filename_col, "")).strip()
        file_stem = os.path.splitext(os.path.basename(filename))[0] if filename else ""
        duration = None
        if duration_col:
            text = str(row.get(duration_col, "")).strip()
            if text:
                try:
                    duration = float(text)
                except ValueError:
                    duration = None
        records.append(
            {
                "video_id": video_id,
                "raw_id": raw_id,
                "stem": stem,
                "filename": filename,
                "file_stem": file_stem,
                "duration": duration,
                "video_path": row.get(path_col) if path_col else None,
                "video_url": row.get(url_col) if url_col else None,
            }
        )
    return records


def _load_embeddings(test_dir):
    global _EMBEDDINGS, _EMBED_KEYS
    if _EMBEDDINGS is not None:
        return _EMBEDDINGS, _EMBED_KEYS
    _EMBEDDINGS = {}
    _EMBED_KEYS = {}
    if not test_dir:
        return _EMBEDDINGS, _EMBED_KEYS
    path = os.path.join(test_dir, "embeddings.npz")
    if not os.path.isfile(path):
        return _EMBEDDINGS, _EMBED_KEYS
    try:
        payload = np.load(path, allow_pickle=False)
    except Exception:
        try:
            payload = np.load(path, allow_pickle=True)
        except Exception as exc:
            print("WARNING: cannot read embeddings.npz (%s)" % exc, file=sys.stderr)
            return _EMBEDDINGS, _EMBED_KEYS
    for key in payload.files:
        value = payload[key]
        try:
            array = np.asarray(value)
        except Exception:
            continue
        if array.dtype == object:
            try:
                array = np.asarray(value.tolist(), dtype=np.float32)
            except Exception:
                continue
        _EMBEDDINGS[key] = array
        base = os.path.basename(str(key))
        stem = os.path.splitext(base)[0]
        _EMBED_KEYS.setdefault(str(key), str(key))
        _EMBED_KEYS.setdefault(str(key).strip(), str(key))
        _EMBED_KEYS.setdefault(base, str(key))
        _EMBED_KEYS.setdefault(stem, str(key))
    return _EMBEDDINGS, _EMBED_KEYS


def lookup_embeddings(test_dir, video_id, raw_id, stem, filename="",
                      file_stem=""):
    store, keys = _load_embeddings(test_dir)
    if not store:
        return None
    candidates = [video_id, raw_id, stem]
    for extra in (filename, file_stem):
        if extra:
            candidates.append(extra)
    for suffix in ("_embeddings", "_embedding", "_features", "_emb"):
        candidates.append(video_id + suffix)
    for candidate in candidates:
        if candidate in store:
            return store[candidate]
        if candidate in keys:
            return store[keys[candidate]]
    # Flexible fallback: prefix match on stem.
    wanted = set([video_id, stem, file_stem]) - set([""])
    for key, value in store.items():
        key_stem = os.path.splitext(os.path.basename(str(key)))[0]
        if key_stem in wanted:
            return value
    return None


def _read_image(path):
    import cv2

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    if image.shape[0] != FRAME_SIZE or image.shape[1] != FRAME_SIZE:
        image = cv2.resize(
            image, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _frames_from_directory(directory):
    filenames = [
        name
        for name in os.listdir(directory)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    ]
    filenames.sort(key=_natural_key)
    frames = []
    for name in filenames:
        image = _read_image(os.path.join(directory, name))
        if image is not None:
            frames.append(image)
    if not frames:
        return None
    return np.stack(frames, axis=0)


def _frames_from_video(path, duration=None):
    from engine.stream import stream_1fps

    frames = stream_1fps(
        path, duration=duration, size=(FRAME_SIZE, FRAME_SIZE)
    )
    if frames is None or frames.shape[0] == 0:
        return None
    return np.asarray(frames, dtype=np.uint8)


def load_frames(test_dir, video_id, raw_id, stem, duration=None,
                filename="", file_stem=""):
    if test_dir:
        frames_root = os.path.join(test_dir, "frames")
        if os.path.isdir(frames_root):
            for candidate in (video_id, raw_id, stem, filename, file_stem):
                if not candidate:
                    continue
                directory = os.path.join(frames_root, candidate)
                if os.path.isdir(directory):
                    frames = _frames_from_directory(directory)
                    if frames is not None:
                        return frames
            for candidate in (video_id, raw_id, stem, filename, file_stem):
                if not candidate:
                    continue
                for extension in VIDEO_EXTENSIONS:
                    video_path = os.path.join(frames_root, candidate + extension)
                    if os.path.isfile(video_path):
                        try:
                            frames = _frames_from_video(video_path, duration)
                        except Exception:
                            frames = None
                        if frames is not None:
                            return frames
            # Images directly inside frames/ named <video_id>_0001.jpg.
            names = []
            for name in os.listdir(frames_root):
                lowered = name.lower()
                if not lowered.endswith(IMAGE_EXTENSIONS):
                    continue
                if lowered.startswith(video_id.lower()) or lowered.startswith(
                    stem.lower()
                ):
                    names.append(name)
            names.sort(key=_natural_key)
            if names:
                frames = []
                for name in names:
                    image = _read_image(os.path.join(frames_root, name))
                    if image is not None:
                        frames.append(image)
                if frames:
                    return np.stack(frames, axis=0)
    return None


def _frames_source_frames(record, test_dir):
    frames = load_frames(
        test_dir,
        record["video_id"],
        record["raw_id"],
        record["stem"],
        duration=record.get("duration"),
        filename=record.get("filename", ""),
        file_stem=record.get("file_stem", ""),
    )
    if frames is not None:
        return frames
    for key in ("video_path", "video_url"):
        source = record.get(key)
        if not source:
            continue
        source = str(source)
        if source.startswith("http://") or source.startswith("https://"):
            try:
                from extract_features import download_video

                local = os.path.join(
                    test_dir or BASE_DIR,
                    "videos",
                    "%s.mp4" % record["video_id"],
                )
                download_video(source, local)
                frames = _frames_from_video(local, record.get("duration"))
            except Exception:
                frames = None
        elif os.path.isfile(source):
            try:
                frames = _frames_from_video(source, record.get("duration"))
            except Exception:
                frames = None
        else:
            frames = None
        if frames is not None:
            return frames
    return None


def _fit_length(array, steps, width=None):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        if width is not None and width > 1 and array.shape[0] == width:
            array = array.reshape(1, width)
        else:
            array = array.reshape(-1, 1)
    if width is None:
        width = array.shape[1]
    if array.shape[0] < steps:
        pad = np.zeros((steps - array.shape[0], width), dtype=np.float32)
        array = np.vstack([array, pad])
    return array[:steps]


def predict_record(record, test_dir=None):
    """Predict segments for one video record. Returns (segments, info)."""
    base = _get_base()
    handy = _get_handy()
    embeddings = lookup_embeddings(
        test_dir,
        record["video_id"],
        record["raw_id"],
        record["stem"],
        filename=record.get("filename", ""),
        file_stem=record.get("file_stem", ""),
    )
    frames = _frames_source_frames(record, test_dir)
    duration = record.get("duration")
    has_embed = embeddings is not None and np.asarray(embeddings).size > 0
    if frames is not None and frames.shape[0] > 0:
        if duration is None or float(duration) <= 0:
            duration = float(frames.shape[0])
        frame_df, _, _ = video_features(frames, float(duration), embedder=None)
        frame_df = enrich_context(frame_df)
        tabular_cols = base.meta.get("tabular_cols") or (
            FEATURE_COLS + TEMPORAL_COLS + ["duration"]
        )
        for column in tabular_cols:
            if column not in frame_df.columns:
                frame_df[column] = 0.0
        tabular = frame_df[tabular_cols].to_numpy(dtype=np.float32)
        steps = tabular.shape[0]
        if has_embed:
            emb = np.asarray(embeddings)
            if emb.ndim == 1:
                emb = emb.reshape(1, -1)
            emb = _fit_length(emb, steps, width=int(emb.shape[1]))
        else:
            emb = np.zeros((steps, 1024), dtype=np.float32)
    elif has_embed:
        emb = np.asarray(embeddings)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        steps = emb.shape[0]
        effective = float(duration) if duration and float(duration) > 0 else float(steps)
        frame_df = None
        tabular = np.zeros(
            (steps, len(FEATURE_COLS) + len(TEMPORAL_COLS) + 1),
            dtype=np.float32,
        )
        tabular[:, -1] = effective
        tabular[:, len(FEATURE_COLS) + 3] = np.linspace(
            0.0, 1.0, steps, dtype=np.float32
        )
        duration = effective
        emb = np.asarray(emb, dtype=np.float32)
    else:
        return [], {"reason": "no_frames_or_embeddings"}

    if duration is None or float(duration) <= 0:
        duration = float(steps)
    duration = float(duration)
    effective_duration = duration
    if tabular.shape[0] <= 0:
        return [], {"reason": "empty_frames"}
    if tabular.shape[0] > 0 and duration <= 0:
        effective_duration = float(tabular.shape[0])
    summary = video_summary(
        tabular[:, : len(FEATURE_COLS)],
        tabular[:, len(FEATURE_COLS):len(FEATURE_COLS) + len(TEMPORAL_COLS)],
        effective_duration,
    )
    gate_probability = base.gate_probability(summary)
    if gate_probability < handy.gate_threshold:
        return [], {"gate": gate_probability, "reason": "stage0_gate"}

    vision = (
        base.vision_probabilities(tabular, emb)
        if has_embed
        else np.zeros(tabular.shape[0], dtype=np.float32)
    )
    engines = base.engine_probabilities(tabular, vision)
    projected = (
        (emb[: tabular.shape[0]].astype(np.float32) @ _get_projection())
        if has_embed
        else np.zeros((tabular.shape[0], _get_projection().shape[1]), dtype=np.float32)
    )
    projected = _fit_length(
        projected, tabular.shape[0], width=_get_projection().shape[1]
    )
    record_data = {
        "features": tabular[:, : len(FEATURE_COLS)],
        "proj_embed": projected,
        "engines": engines,
        "vision": vision,
        "duration": effective_duration,
    }
    segments, probability = handy.predict(
        record_data, gate_probability=gate_probability
    )
    return segments, {
        "gate": float(gate_probability),
        "frames": int(tabular.shape[0]),
        "has_embed": bool(has_embed),
        "probability_mean": float(np.mean(probability)) if probability.size else 0.0,
    }


def _write_predictions(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "segments"])
        for video_id, segments in rows:
            writer.writerow([video_id, json.dumps(segments)])


def _predict_single_video(path, duration=None):
    record = {
        "video_id": os.path.splitext(os.path.basename(path))[0],
        "raw_id": os.path.basename(path),
        "stem": os.path.splitext(os.path.basename(path))[0],
        "duration": duration,
        "video_path": path,
        "video_url": None,
    }
    return predict_record(record, test_dir=None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict Caught Slacking segments with RedHanded"
    )
    parser.add_argument("--video", default=None, help="Single local video file")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--input", default=None, help="CSV metadata path")
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.time()
    if args.video:
        segments, info = _predict_single_video(args.video, args.duration)
        payload = {
            "video_id": os.path.splitext(os.path.basename(args.video))[0],
            "segments": segments,
            "info": info,
        }
        if args.output:
            _write_predictions(args.output, [(payload["video_id"], segments)])
            print("Wrote predictions to %s" % args.output)
        else:
            print(json.dumps(payload, indent=2))
        print("Elapsed: %.3f s" % (time.time() - started), file=sys.stderr)
        return payload

    csv_path = args.input
    test_dir = None
    if csv_path is None:
        test_dir = _resolve_test_dir(args.test_dir)
        if test_dir is None:
            raise SystemExit(
                "No test/videos.csv found. Use --video for a single file."
            )
        csv_path = os.path.join(test_dir, "videos.csv")
    elif test_dir is None and args.test_dir:
        test_dir = os.path.abspath(args.test_dir)
    records = read_videos_csv(csv_path)
    if args.limit:
        records = records[: int(args.limit)]
    rows = []
    failures = 0
    for record in records:
        try:
            segments, info = predict_record(record, test_dir=test_dir)
        except Exception as exc:
            segments = []
            info = {"error": str(exc)}
            failures += 1
            print(
                "WARNING: %s failed: %s" % (record["video_id"], exc),
                file=sys.stderr,
            )
        rows.append((record["video_id"], segments))
        print(
            "  %s -> %d segment(s) %s"
            % (record["video_id"], len(segments), json.dumps(info)),
            file=sys.stderr,
        )
    output_path = args.output or os.path.join(BASE_DIR, "predictions.csv")
    _write_predictions(output_path, rows)
    print(
        "Wrote %d predictions to %s (failures: %d)"
        % (len(rows), output_path, failures)
    )
    print("Elapsed: %.3f s" % (time.time() - started), file=sys.stderr)
    return rows


if __name__ == "__main__":
    main()
