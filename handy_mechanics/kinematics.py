"""Sub-engines 9-12: consensus, uncertainty, within-video ranks and dynamics."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from engine.ensemble10 import engine_weights


def _rank_percentile(values):
    values = np.asarray(values, dtype=np.float64)
    count = values.shape[0]
    if count <= 1:
        return np.zeros(count, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(count, dtype=np.float64)
    ranks[order] = np.arange(count, dtype=np.float64)
    return ranks / max(count - 1.0, 1.0)


def _zscore(values):
    values = np.asarray(values, dtype=np.float64)
    spread = float(values.std())
    if spread < 1e-6:
        return np.zeros_like(values)
    return np.clip((values - float(values.mean())) / spread, -4.0, 4.0)


def _rolling(values, window):
    values = np.asarray(values, dtype=np.float64)
    steps = values.shape[0]
    if steps == 0:
        return values.copy()
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    cumulative = np.cumsum(np.insert(padded, 0, 0.0))
    high = cumulative[window:window + steps]
    low = cumulative[:steps]
    return (high - low) / float(window)


class OOFWeightedConsensusEngine:
    """Weight the 10 engines by OOF ranking skill; vision has its own weight."""

    def __init__(self):
        self.tab_weights = np.ones(9, dtype=np.float64) / 9.0
        self.vision_weight = 0.1
        self.vision_slope = 1.0
        self.vision_intercept = 0.0

    def fit(self, probabilities, vision, labels):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        vision = np.asarray(vision, dtype=np.float64).reshape(-1)
        labels = np.asarray(labels, dtype=np.int64)
        if probabilities.ndim == 1:
            probabilities = probabilities.reshape(-1, 1)
        skills = []
        for column in range(probabilities.shape[1]):
            try:
                auc = float(roc_auc_score(labels, probabilities[:, column]))
            except ValueError:
                auc = 0.5
            skills.append(max(auc - 0.5, 0.01))
        try:
            vision_auc = float(roc_auc_score(labels, vision))
        except ValueError:
            vision_auc = 0.5
        vision_skill = max(vision_auc - 0.5, 0.01)
        total = float(sum(skills) + vision_skill)
        self.tab_weights = np.asarray(skills, dtype=np.float64) / total
        self.vision_weight = float(vision_skill / total)
        # Separate Platt calibration for the vision engine.
        sample = np.arange(labels.shape[0])
        if sample.shape[0] > 60000:
            rng = np.random.RandomState(42)
            sample = rng.choice(sample.shape[0], 60000, replace=False)
        clipped = np.clip(vision[sample], 1e-5, 1.0 - 1e-5)
        logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        target = labels[sample]
        if target.min() != target.max():
            model = LogisticRegression(alpha=1.0, max_iter=500, solver="lbfgs")
            model.fit(logit, target)
            self.vision_slope = float(model.coef_[0, 0])
            self.vision_intercept = float(model.intercept_[0])
        return self

    def calibrate_vision(self, vision):
        vision = np.clip(
            np.asarray(vision, dtype=np.float64).reshape(-1), 1e-5, 1.0 - 1e-5
        )
        logit = np.log(vision / (1.0 - vision))
        z = np.clip(
            logit * self.vision_slope + self.vision_intercept, -30.0, 30.0
        )
        return 1.0 / (1.0 + np.exp(-z))

    def transform(self, engines, vision):
        engines = np.asarray(engines, dtype=np.float64)
        if engines.ndim == 1:
            engines = engines.reshape(-1, 1)
        vision = np.asarray(vision, dtype=np.float64).reshape(-1)
        if engines.shape[1] != self.tab_weights.shape[0]:
            weights = np.ones(engines.shape[1], dtype=np.float64) / engines.shape[1]
        else:
            weights = self.tab_weights
        calibrated = self.calibrate_vision(vision) if vision.size else vision
        consensus = engines @ weights
        if vision.size:
            consensus = consensus + self.vision_weight * calibrated
        return {
            "consensus": consensus.astype(np.float32),
            "vision_calibrated": calibrated.astype(np.float32),
            "tab_consensus": (engines @ weights).astype(np.float32),
        }

    def state_dict(self):
        return {
            "tab_weights": self.tab_weights.copy(),
            "vision_weight": float(self.vision_weight),
            "vision_slope": float(self.vision_slope),
            "vision_intercept": float(self.vision_intercept),
        }

    @classmethod
    def from_state_dict(cls, state):
        instance = cls()
        instance.tab_weights = np.asarray(state["tab_weights"], dtype=np.float64)
        instance.vision_weight = float(state["vision_weight"])
        instance.vision_slope = float(state["vision_slope"])
        instance.vision_intercept = float(state["vision_intercept"])
        return instance


class EpistemicUncertaintyDamper:
    """Damp confidence when the 10 engines disagree."""

    def __init__(self, lam=0.5):
        self.lam = float(lam)

    def transform(self, engines, vision, consensus):
        engines = np.asarray(engines, dtype=np.float64)
        if engines.ndim == 1:
            engines = engines.reshape(-1, 1)
        vision = np.asarray(vision, dtype=np.float64).reshape(-1, 1)
        if vision.shape[0] != engines.shape[0]:
            vision = np.zeros((engines.shape[0], 1), dtype=np.float64)
        stacked = np.concatenate([engines, vision], axis=1)
        std = stacked.std(axis=1)
        q75 = np.percentile(stacked, 75, axis=1)
        q25 = np.percentile(stacked, 25, axis=1)
        spread = q75 - q25
        consensus = np.asarray(consensus, dtype=np.float64).reshape(-1)
        damped = consensus * np.exp(-self.lam * std)
        return np.stack(
            [
                std,
                spread,
                damped,
                _rolling(std, 7),
                _rolling(spread, 7),
                np.clip(damped, 0.0, 1.0),
            ],
            axis=1,
        ).astype(np.float32)


class WithinVideoRankCalibrator:
    """Per-engine within-video percentile ranks and z-scores."""

    def transform(self, engines, vision):
        engines = np.asarray(engines, dtype=np.float64)
        if engines.ndim == 1:
            engines = engines.reshape(-1, 1)
        vision = np.asarray(vision, dtype=np.float64).reshape(-1, 1)
        if vision.shape[0] != engines.shape[0]:
            vision = np.zeros((engines.shape[0], 1), dtype=np.float64)
        stacked = np.concatenate([engines, vision], axis=1)
        ranks = np.column_stack(
            [_rank_percentile(stacked[:, i]) for i in range(stacked.shape[1])]
        )
        zscores = np.column_stack(
            [_zscore(stacked[:, i]) for i in range(stacked.shape[1])]
        )
        return np.concatenate([ranks, zscores], axis=1).astype(np.float32)


class MultiHorizonDerivativeEngine:
    """3/7/15/31 s trajectories, velocity, acceleration and dwell counters."""

    def transform(self, probability):
        values = np.asarray(probability, dtype=np.float64).reshape(-1)
        steps = values.shape[0]
        if steps == 0:
            return np.zeros((0, 10), dtype=np.float32)
        means = [
            _rolling(values, window)
            for window in (3, 7, 15, 31)
        ]
        if steps > 1:
            velocity = np.gradient(values)
            acceleration = np.gradient(velocity)
        else:
            velocity = np.zeros(1, dtype=np.float64)
            acceleration = np.zeros(1, dtype=np.float64)
        above = np.zeros(steps, dtype=np.float64)
        below = np.zeros(steps, dtype=np.float64)
        run_above = 0
        run_below = 0
        for index in range(steps):
            if values[index] >= 0.5:
                run_above += 1
                run_below = 0
            else:
                run_below += 1
                run_above = 0
            above[index] = run_above
            below[index] = run_below
        features = [
            means[0],
            means[1],
            means[2],
            means[3],
            velocity,
            acceleration,
            above,
            below,
            _rolling(values, 5),
            values - means[1],
        ]
        return np.stack(features, axis=1).astype(np.float32)
