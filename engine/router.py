"""Stage-0 gate and Stage-1 expert blending."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def video_summary(features, temporal, duration):
    """Compact per-video summary used by the Stage 0 early-exit gate."""
    matrix = np.asarray(features, dtype=np.float32)
    extra = np.asarray(temporal, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        return np.zeros(1 + 8, dtype=np.float32)
    stats = np.concatenate(
        [
            matrix.mean(axis=0),
            matrix.std(axis=0),
            matrix.max(axis=0),
            matrix.min(axis=0),
            extra.mean(axis=0),
            extra.max(axis=0),
        ]
    )
    summary = np.concatenate(
        [
            stats,
            np.asarray(
                [
                    np.log1p(max(float(duration), 0.0)),
                    float(matrix.shape[0]),
                    1.0 if matrix.shape[0] > 120 else 0.0,
                ],
                dtype=np.float32,
            ),
        ]
    )
    return summary.astype(np.float32)


def build_gate(summaries, labels):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            alpha=0.5,
        ),
    )
    model.fit(np.asarray(summaries, dtype=np.float64), np.asarray(labels, dtype=np.int64))
    return model


def gate_decision(video_summary_vector, gate_model, threshold):
    probability = float(
        gate_model.predict_proba(
            np.asarray([video_summary_vector], dtype=np.float64)
        )[0, 1]
    )
    return probability >= float(threshold), probability


def blend_probabilities(neural_probability, expert_probability, alpha):
    return (
        float(alpha) * np.asarray(neural_probability, dtype=np.float32)
        + (1.0 - float(alpha)) * np.asarray(expert_probability, dtype=np.float32)
    )
