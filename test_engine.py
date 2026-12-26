import os
import time
import tempfile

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


def test_fractional_labels_static_pause_and_decode_grid():
    import tempfile

    import pandas as pd

    from engine.color_light import consecutive_static_pause, frame_features
    from extract_features import FEATURE_COLS, TEMPORAL_COLS, label_second_fraction
    from handy_mechanics.decoding import decode_threshold, simple_score_grid
    from train import load_data, split_person_holdout

    segments = [[10.1, 10.9], [12.0, 12.5]]
    assert abs(label_second_fraction(segments, 10, 20) - 0.8) < 1e-9
    assert abs(label_second_fraction(segments, 11, 20)) < 1e-9
    assert abs(label_second_fraction(segments, 12, 20) - 0.5) < 1e-9

    frames = [
        np.random.RandomState(index).randint(0, 255, (32, 32, 3), dtype=np.uint8)
        for index in range(4)
    ]
    frames += [frames[-1].copy() for _ in range(4)]
    rows = frame_features(frames)
    raw_motion = np.asarray([row["motion"] for row in rows])
    expected_pause = consecutive_static_pause(raw_motion, 0.01)
    got_pause = np.asarray([row["static_pause"] for row in rows])
    assert np.allclose(got_pause, expected_pause)

    probabilities = np.asarray([0.9, 0.9, 0.2, 0.2, 0.9, 0.9, 0.9], dtype=np.float64)
    segments = decode_threshold(probabilities, 6.5, threshold=0.5,
                                min_len=2, smooth_window=1)
    found = max(0.0, min(segments[0][1], 3.0) - max(segments[0][0], 1.0))
    predicted = sum(end - start for start, end in segments)
    actual = 2.0
    expected = 2.0 * found / (actual + predicted)
    score = simple_score_grid(
        probabilities,
        np.asarray([0, probabilities.size], dtype=np.int64),
        np.asarray([6.5]),
        np.asarray([1.0]),
        np.asarray([3.0]),
        np.asarray([0, 1], dtype=np.int64),
        np.asarray([0.5]),
        np.asarray([0.5]),
        np.asarray([0.5]),
        np.asarray([2]),
        np.asarray([1]),
    )[0, 0, 0, 0]
    assert abs(score - expected) < 1e-9

    columns = list(FEATURE_COLS) + list(TEMPORAL_COLS) + [
        "duration", "second", "video_id", "person", "label", "label_fraction"
    ]
    frame = pd.DataFrame(
        [[0.0] * len(columns) for _ in range(13)], columns=columns
    )
    frame["video_id"] = "vid"
    frame["person"] = "person"
    frame["second"] = np.arange(13)
    frame["duration"] = 12.5
    frame["label"] = 1.0
    frame["label_fraction"] = 0.4
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as handle:
        path = handle.name
    try:
        frame.to_pickle(path)
        data = load_data(path, embed_path="")
        assert data["vid"]["duration"] == 12.5
        assert abs(data["vid"]["soft_labels"][0] - 0.4) < 1e-6
    finally:
        os.remove(path)

    data_people = {
        str(index): {"person": "p%d" % (index % 10)} for index in range(50)
    }
    fit_ids, held_ids = split_person_holdout(
        list(data_people), data_people, fraction=0.2, seed=1
    )
    assert fit_ids and held_ids
    fit_people = set(data_people[v]["person"] for v in fit_ids)
    held_people = set(data_people[v]["person"] for v in held_ids)
    assert not (fit_people & held_people)


def test_ensemble10_stack_and_meta():
    from engine.ensemble10 import (
        MetaAmplifier,
        TABULAR_ENGINE_NAMES,
        engine_weights,
        meta_matrix,
    )
    from engine.torch_models import ResTabNetClassifier

    rng = np.random.RandomState(0)
    labels = (rng.rand(240) > 0.6).astype(np.int32)
    probabilities = rng.rand(240, len(TABULAR_ENGINE_NAMES)).astype(np.float32)
    weights = engine_weights(probabilities, labels)
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    features = meta_matrix(
        probabilities,
        rng.rand(240),
        weights,
        np.asarray([0, 120, 240], dtype=np.int64),
    )
    assert features.shape == (
        240,
        len(TABULAR_ENGINE_NAMES) + 11 + len(TABULAR_ENGINE_NAMES) + 2,
    )
    amplifier = MetaAmplifier(threads=1).fit(features, labels)
    blended = amplifier.predict_proba(features)[:, 1]
    assert blended.shape == (240,)
    assert float(blended.min()) >= 0.0 and float(blended.max()) <= 1.0
    net = ResTabNetClassifier(epochs=1, threads=1).fit(features, labels)
    assert net.predict_proba(features).shape == (240, 2)


def test_category_merge_scaling():
    from predict import apply_category_scale

    curve = np.asarray([0.1, 0.5, 0.9], dtype=np.float32)
    assert np.allclose(apply_category_scale(curve, 0.5, gamma=2.0), curve * 0.25)
    assert np.allclose(apply_category_scale(curve, 1.0), np.zeros_like(curve))
    assert np.allclose(apply_category_scale(curve, 0.0), curve)
    assert np.allclose(
        apply_category_scale(curve, 1.0, floor=0.5), curve * 0.5
    )


def test_video_category_rules():
    from categorize_videos import category_for_record

    good = {"duration": 100.0, "segments": []}
    half = {"duration": 100.0, "segments": [[10.0, 30.0]]}
    boundary = {"duration": 100.0, "segments": [[0.0, 50.0]]}
    bad = {"duration": 100.0, "segments": [[10.0, 80.0]]}
    over = {"duration": 100.0, "segments": [[0.0, 80.0], [90.0, 120.0]]}
    assert category_for_record(good)[0] == "good"
    assert category_for_record(half)[0] == "good_half_bad"
    assert category_for_record(boundary)[0] == "good_half_bad"
    assert category_for_record(bad)[0] == "bad"
    category, slack_seconds, fraction = category_for_record(over)
    assert category == "bad"
    assert slack_seconds == 100.0
    assert fraction == 1.0


def test_predict_full_pipeline_with_clip_and_category():
    import json
    import tempfile

    import cv2

    import predict

    rng = np.random.RandomState(7)
    with tempfile.TemporaryDirectory() as root:
        test_dir = os.path.join(root, "test")
        train_dir = os.path.join(root, "train")
        os.makedirs(train_dir)
        os.makedirs(os.path.join(test_dir, "frames", "v1"))
        os.makedirs(os.path.join(test_dir, "frames", "v2"))
        for video_id, steps in (("v1", 10), ("v2", 8)):
            for index in range(steps):
                image = rng.randint(0, 255, (160, 160, 3), dtype=np.uint8)
                cv2.imwrite(
                    os.path.join(
                        test_dir, "frames", video_id, "%05d.jpg" % index
                    ),
                    image,
                )
        with open(os.path.join(test_dir, "videos.csv"), "w") as handle:
            handle.write("id,duration\nv1,10\nv2,8\n")
        test_embeddings = {}
        for video_id, steps in (("v1", 10), ("v2", 8)):
            test_embeddings[video_id] = rng.randn(steps, 512).astype(np.float32)
        np.savez(
            os.path.join(test_dir, "embeddings.npz"), **test_embeddings
        )
        train_embeddings = {}
        rows = []
        for index in range(20):
            video_id = "t%02d" % index
            steps = int(rng.randint(8, 18))
            values = rng.randn(steps, 512).astype(np.float32)
            if index % 3 == 0:
                start = steps // 3
                end = min(steps, start + 4)
                values[start:end, :8] += 3.0
                segments = [[float(start), float(end)]]
            else:
                segments = []
            train_embeddings[video_id] = values
            rows.append(
                {
                    "id": video_id,
                    "person": "p%d" % (index % 10),
                    "duration": float(steps),
                    "segments": segments,
                    "filename": video_id + ".mp4",
                }
            )
        np.savez(
            os.path.join(train_dir, "embeddings.npz"), **train_embeddings
        )
        with open(os.path.join(train_dir, "train.json"), "w") as handle:
            json.dump(rows, handle)
        predict._CLIP_MODEL = None
        predict._CLIP_CHECKED = False
        predict._CATEGORY_MODEL = None
        predict._CATEGORY_META = None
        predict._CATEGORY_CHECKED = False
        output_path = os.path.join(root, "predictions.csv")
        rows = predict.main(
            [
                "--test-dir",
                test_dir,
                "--train-dir",
                train_dir,
                "--output",
                output_path,
            ]
        )
        assert len(rows) == 2
        assert predict._CLIP_MODEL is not None
        assert predict._CLIP_MODEL["alpha"] >= predict._CLIP_ALPHA_MIN
        with open(output_path, "r") as handle:
            header = handle.readline().strip()
        assert header == "id,start,end"


def test_logistic_regression_sklearn_compat():
    import sklearn.linear_model
    from handy_mechanics.decoding import (
        ProbabilityCalibrator,
        make_logistic_regression,
    )

    # Current environment (sklearn >=1.10 or <1.10)
    model = make_logistic_regression(alpha=2.0, max_iter=200, solver="lbfgs")
    assert model is not None

    # Simulate pre-1.10 sklearn where LogisticRegression only accepts C (no alpha)
    original_cls = sklearn.linear_model.LogisticRegression

    class LegacyLogisticRegression:
        def __init__(self, *, C=1.0, max_iter=100, solver="lbfgs"):
            self.C = C
            self.max_iter = max_iter
            self.solver = solver
            self.coef_ = np.array([[1.0]])
            self.intercept_ = np.array([0.0])

        def fit(self, X, y):
            return self

    sklearn.linear_model.LogisticRegression = LegacyLogisticRegression
    try:
        legacy = make_logistic_regression(alpha=2.0, max_iter=500, solver="lbfgs")
        assert isinstance(legacy, LegacyLogisticRegression)
        assert abs(legacy.C - 0.5) < 1e-9

        probs = np.linspace(0.05, 0.95, 40, dtype=np.float32)
        labels = (probs > 0.5).astype(np.int32)
        cal = ProbabilityCalibrator(seed=42).fit(probs, labels)
        out = cal.transform(probs)
        assert out.shape == probs.shape
        assert np.all((out >= 0.0) & (out <= 1.0))
    finally:
        sklearn.linear_model.LogisticRegression = original_cls
