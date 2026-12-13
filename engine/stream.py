"""Zero-disk 1 FPS RGB frame streaming with PyAV."""

import time

import av
import numpy as np


def open_source(source, timeout=30, retries=3):
    last_error = None
    for attempt in range(retries):
        try:
            if hasattr(source, "read"):
                source.seek(0)
                return av.open(
                    source,
                    mode="r",
                    timeout=(10, timeout),
                )
            if isinstance(source, str) and (
                source.startswith("http://") or source.startswith("https://")
            ):
                return av.open(
                    source,
                    mode="r",
                    options={"user_agent": "redhanded-haggle/1.0"},
                    timeout=(10, timeout),
                )
            return av.open(
                source,
                mode="r",
                timeout=(10, timeout),
            )
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    raise last_error


def stream_1fps(source, duration=None, size=(160, 160), timeout=30):
    container = open_source(source, timeout=timeout)
    frames = []
    previous_pts = None
    try:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            timestamp = float(frame.time or 0.0)
            if previous_pts is not None and timestamp < previous_pts:
                continue
            bucket = int(timestamp)
            if duration is not None and timestamp > float(duration) + 1e-6:
                break
            if previous_pts is None or bucket > previous_pts:
                rgb = frame.to_ndarray(format="rgb24")
                import cv2
                rgb = cv2.resize(
                    rgb,
                    size,
                    interpolation=cv2.INTER_AREA,
                )
                frames.append(rgb)
                previous_pts = bucket
        return np.asarray(frames, dtype=np.uint8)
    finally:
        container.close()
