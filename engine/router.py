"""Stage-0 gate and Stage-1 expert blending."""

import numpy as np


def gate_decision(video_summary, gate_model, threshold):
    probability = float(
        gate_model.predict_proba(
            np.asarray([video_summary], dtype=np.float32)
        )[0, 1]
    )
    return probability >= float(threshold), probability


def blend_probabilities(neural_probability, expert_probability, alpha):
    return (
        float(alpha) * np.asarray(neural_probability, dtype=np.float32)
        + (1.0 - float(alpha)) * np.asarray(expert_probability, dtype=np.float32)
    )
