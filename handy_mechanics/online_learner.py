"""Sub-engines 17-18: real-time online auto-learning and test-time cal."""

import numpy as np

from engine.decoder import viterbi_decode
from engine.metrics import competition_f1


def _segments_from_probability(probability, duration):
    array = np.ascontiguousarray(np.asarray(probability, dtype=np.float64))
    if array.shape[0] == 0:
        return []
    segments = viterbi_decode(array, 0.65, 0.45, 0.25, 2, float(duration))
    return [[float(start), float(end)] for start, end in segments]


class OnlineAutoLearner:
    """Video-by-video online SGD update weighted by duration and F1 error."""

    def __init__(self, feature_dim, seed=42, alpha=1e-4):
        from sklearn.linear_model import SGDClassifier

        self.feature_dim = int(feature_dim)
        self.seed = int(seed)
        self.alpha = float(alpha)
        self.model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=self.alpha,
            learning_rate="adaptive",
            eta0=0.05,
            random_state=self.seed,
            warm_start=True,
            average=True,
        )
        self.curve = []
        self.found = 0.0
        self.predicted_length = 0.0
        self.actual_length = 0.0
        self.videos_seen = 0
        self.fitted = False

    def _positive_probability(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        if not self.fitted:
            return np.full(rows.shape[0], 0.5, dtype=np.float32)
        classes = list(self.model.classes_)
        if 1 not in classes:
            return np.zeros(rows.shape[0], dtype=np.float32)
        index = classes.index(1)
        return self.model.predict_proba(rows)[:, index].astype(np.float32)

    def step(self, features, labels, duration, truth):
        """Predict first, score, then update the model with this video."""
        features = np.asarray(features, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.float32)
        if features.shape[0] == 0 or labels.shape[0] == 0:
            return np.zeros(0, dtype=np.float32), 0.0
        steps = min(features.shape[0], labels.shape[0])
        features = features[:steps]
        labels = labels[:steps]
        probability = self._positive_probability(features)
        segments = _segments_from_probability(probability, duration)
        actual = [[float(start), float(end)] for start, end in truth]
        score = float(competition_f1(actual, segments))
        error = 1.0 - score
        self.found += self._found(actual, segments)
        self.actual_length += self._length(actual)
        self.predicted_length += self._length(segments)
        self.videos_seen += 1
        if self.videos_seen % 500 == 0:
            self._log_checkpoint()
        # Weight rows by video duration and recent error.
        video_weight = min(max(float(duration) / 60.0, 0.5), 3.0)
        row_weight = video_weight * (1.0 + 1.5 * error)
        weights = np.full(steps, row_weight, dtype=np.float32)
        self.model.partial_fit(
            features,
            (labels > 0.5).astype(np.int32),
            classes=[0, 1],
            sample_weight=weights,
        )
        self.fitted = True
        return probability, score

    def _log_checkpoint(self):
        total = self.actual_length + self.predicted_length
        running = 1.0 if total <= 0 else 2.0 * self.found / total
        self.curve.append((int(self.videos_seen), float(running)))

    def finish(self):
        if not self.curve or self.curve[-1][0] != self.videos_seen:
            self._log_checkpoint()
        return list(self.curve)

    def predict(self, features):
        return self._positive_probability(features)

    @staticmethod
    def _found(actual, predicted):
        found = 0.0
        for start_a, end_a in actual:
            for start_b, end_b in predicted:
                found += max(0.0, min(end_a, end_b) - max(start_a, start_b))
        return found

    @staticmethod
    def _length(segments):
        return float(sum(max(0.0, end - start) for start, end in segments))


class TestTimeSelfCalibrator:
    """Fast label-free calibration using per-video crossref margin shifts."""

    def __init__(self, alpha=0.12):
        self.alpha = float(alpha)

    def transform(self, probability, crossref_features):
        probability = np.clip(
            np.asarray(probability, dtype=np.float64).reshape(-1), 1e-5, 1.0 - 1e-5
        )
        crossref = np.asarray(crossref_features, dtype=np.float64)
        if crossref.ndim != 2 or crossref.shape[0] != probability.shape[0]:
            return probability.astype(np.float32)
        if crossref.shape[1] < 3:
            return probability.astype(np.float32)
        margin = crossref[:, 2]
        median = float(np.median(margin))
        mad = float(np.median(np.abs(margin - median)))
        scale = max(mad * 1.4826, 0.02)
        normalised = np.clip((margin - median) / scale, -2.5, 2.5)
        logit = np.log(probability / (1.0 - probability))
        adjusted = np.clip(logit + self.alpha * normalised, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-adjusted))).astype(np.float32)
