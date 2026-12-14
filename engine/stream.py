"""Ultra-fast in-memory 1 FPS video streamer.

The video is fetched with one HTTP GET into memory, then decoded with
keyframe-only skipping.  This removes per-frame HTTP range seeking and most
B/P-frame decode work.
"""

import io
import os

import av
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def build_session(pool_size=32):
    """Session with a large connection pool for parallel downloads."""
    session = requests.Session()
    retry = Retry(
        total=1,
        backoff_factor=0.4,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=retry,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


_DEFAULT_SESSION = build_session(32)


def is_url(source):
    return isinstance(source, str) and (
        source.startswith("http://") or source.startswith("https://")
    )


def fetch_bytes(source, session=None, timeout=(4, 12)):
    """Return the full compressed video payload for a URL or a local path."""
    if is_url(source):
        sess = session if session is not None else _DEFAULT_SESSION
        response = sess.get(source, timeout=timeout)
        response.raise_for_status()
        payload = response.content
        if not payload:
            raise ValueError("Empty response body from %s" % source)
        return payload
    with open(source, "rb") as handle:
        return handle.read()


def _video_stream(container):
    streams = [s for s in container.streams if s.type == "video"]
    if not streams:
        raise ValueError("No video stream found")
    return streams[0]


def _decode(container, size=96, keyframe_only=True):
    """Decode frames as small RGB arrays with their timestamps."""
    stream = _video_stream(container)
    stream.thread_type = "AUTO"
    try:
        stream.codec_context.skip_frame = "NONKEY" if keyframe_only else "DEFAULT"
    except Exception:
        pass

    time_base = float(stream.time_base) if stream.time_base is not None else 0.0
    frames = []
    stamps = []
    last_bucket = -1

    for frame in container.decode(stream):
        if frame.pts is not None and time_base > 0.0:
            t_sec = float(frame.pts) * time_base
        elif frame.time is not None:
            t_sec = float(frame.time)
        else:
            t_sec = float(len(frames))

        if not keyframe_only:
            bucket = int(t_sec)
            if bucket == last_bucket:
                continue
            last_bucket = bucket

        frames.append(frame.to_ndarray(width=size, height=size, format="rgb24"))
        stamps.append(t_sec)

    if not frames:
        return np.zeros((0, size, size, 3), dtype=np.uint8), np.zeros(0, np.float32)
    return np.stack(frames, axis=0), np.asarray(stamps, dtype=np.float32)


def align_to_seconds(frames, stamps, duration):
    """Hold each decoded frame onto an exact 1-second grid ``0 .. n-1``."""
    if frames.shape[0] == 0:
        return frames

    if duration and float(duration) > 0:
        steps = max(1, int(float(duration)))
    else:
        steps = max(1, int(np.ceil(float(stamps.max()) + 1e-6)))

    grid = np.arange(steps, dtype=np.float32)
    order = np.argsort(stamps, kind="stable")
    sorted_stamps = stamps[order]
    nearest = np.searchsorted(sorted_stamps, grid)
    nearest = np.clip(nearest, 0, len(sorted_stamps) - 1)
    left = np.clip(nearest - 1, 0, len(sorted_stamps) - 1)
    pick_left = np.abs(sorted_stamps[left] - grid) <= np.abs(
        sorted_stamps[nearest] - grid
    )
    chosen = np.where(pick_left, left, nearest)
    return frames[order[chosen]]


def stream_1fps(source, duration=None, size=(96, 96), session=None, timeout=(4, 12)):
    """Return decoded RGB frames on a 1-second grid as ``uint8 [T, H, W, 3]``."""
    width = int(size[0])
    height = int(size[1])
    payload = fetch_bytes(source, session=session, timeout=timeout)

    keyframes = None
    keyframe_stamps = None
    with av.open(io.BytesIO(payload)) as container:
        keyframes, keyframe_stamps = _decode(
            container, size=width, keyframe_only=True
        )

    if keyframes.shape[0] >= 2:
        frames = align_to_seconds(keyframes, keyframe_stamps, duration)
        return np.ascontiguousarray(frames)

    full = None
    full_stamps = None
    with av.open(io.BytesIO(payload)) as container:
        full, full_stamps = _decode(container, size=width, keyframe_only=False)

    return np.ascontiguousarray(align_to_seconds(full, full_stamps, duration))


def stream_frames(source, size=96, timeout=(4, 12), session=None, duration=None):
    """Backwards compatible wrapper returning ``(frames, timestamps)``."""
    frames = stream_1fps(
        source, duration=duration, size=(size, size), session=session, timeout=timeout
    )
    return frames, np.arange(frames.shape[0], dtype=np.float32)
