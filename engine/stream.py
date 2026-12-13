import io
import time
import av
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def build_session(pool_size=32):
    session = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.3,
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


def _decode_container(container, size=96, keyframe_only=True):
    video_streams = [s for s in container.streams if s.type == "video"]
    if not video_streams:
        raise ValueError("No video stream found")
    stream = video_streams[0]
    stream.thread_type = "AUTO"
    if keyframe_only:
        stream.codec_context.skip_frame = "NONKEY"

    time_base = float(stream.time_base) if stream.time_base is not None else 0.0
    frames = []
    timestamps = []
    last_sec = -1

    for frame in container.decode(video=0):
        pts = frame.pts
        if pts is not None and time_base > 0.0:
            t_sec = pts * time_base
        else:
            t_sec = float(len(frames))

        sec_bucket = int(t_sec)
        if not keyframe_only and sec_bucket == last_sec:
            continue
        last_sec = sec_bucket

        arr = frame.to_ndarray(width=size, height=size, format="rgb24")
        frames.append(arr)
        timestamps.append(t_sec)

    return frames, timestamps


def stream_frames(source, size=96, timeout=(4, 12), session=None):
    sess = session if session is not None else _DEFAULT_SESSION
    is_url = isinstance(source, str) and (
        source.startswith("http://") or source.startswith("https://")
    )

    if is_url:
        resp = sess.get(source, timeout=timeout)
        resp.raise_for_status()
        raw_bytes = resp.content
        if not raw_bytes:
            raise ValueError("Empty response body from %s" % source)
        bio = io.BytesIO(raw_bytes)
        with av.open(bio) as container:
            frames, timestamps = _decode_container(
                container, size=size, keyframe_only=True
            )
        if len(frames) < 2:
            bio.seek(0)
            with av.open(bio) as container:
                frames, timestamps = _decode_container(
                    container, size=size, keyframe_only=False
                )
    else:
        with av.open(source) as container:
            frames, timestamps = _decode_container(
                container, size=size, keyframe_only=True
            )
        if len(frames) < 2:
            with av.open(source) as container:
                frames, timestamps = _decode_container(
                    container, size=size, keyframe_only=False
                )

    if not frames:
        raise ValueError("Decoded zero frames from source")

    return np.stack(frames, axis=0), np.asarray(timestamps, dtype=np.float32)
