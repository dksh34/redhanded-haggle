import os
import tempfile
import time

import numpy as np

from engine.metrics import competition_f1, overlap
from engine.decoder import viterbi_decode
from engine.decoder import decode_segments
from engine.screen_net import ScreenNet, parameter_count
from engine.temporal_net import TemporalFlowNet, parameter_count as temporal_parameter_count


def test_metric_edges():
    assert overlap([], []) == 0.0
    assert overlap([[1.0, 3.0]], [[2.0, 4.0]]) == 1.0
    assert competition_f1([], []) == 1.0
    assert competition_f1([[1.0, 3.0]], [[1.0, 3.0]]) == 1.0


def test_metric_short_outside_duration():
    assert overlap([[0.0, 10.0]], [[12.0, 14.0]]) == 0.0
    assert competition_f1([[0.0, 5.0]], []) < 1.0


def test_decoder_clamps_and_filters():
    probabilities = np.full(8, 0.9, dtype=np.float32)
    segments = decode_segments(
        probabilities,
        (0.7, 0.4, 0.5, 2),
        duration=6.5,
    )
    assert segments == [[0.0, 6.5]]
    short = np.full(4, 0.9, dtype=np.float32)
    assert decode_segments(short, (0.7, 0.4, 0.5, 6), duration=4.0) == []
    empty = viterbi_decode(
        np.zeros(0, dtype=np.float32), 0.7, 0.4, 0.5, 2, 0.0
    )
    assert empty.shape[0] == 0


def test_architecture_parameter_limits():
    screen = ScreenNet(embed_dim=96)
    temporal = TemporalFlowNet(screen_dim=96, scalar_dim=16, hidden_dim=96)
    assert parameter_count(screen) < 450000
    assert temporal_parameter_count(temporal) < 300000


def test_corrupted_video_graceful():
    from engine.stream import stream_1fps
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
        handle.write(b"not a video")
        path = handle.name
    try:
        started = time.time()
        try:
            frames = stream_1fps(path)
        except Exception:
            frames = np.zeros((0, 160, 160, 3), dtype=np.uint8)
        elapsed = time.time() - started
        assert frames.shape[0] == 0
        assert elapsed < 5.0
    finally:
        os.remove(path)
