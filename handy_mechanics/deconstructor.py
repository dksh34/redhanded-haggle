"""Sub-engines 1-4: structural track decomposition and canonical remake."""

import numpy as np

from extract_features import FEATURE_COLS

SPATIAL_COLS = [
    "motion",
    "spatial_sparsity",
    "center_border_ratio",
    "center_border_x_sparsity",
]
PHOTOMETRIC_COLS = [
    "lab_l_mean",
    "lab_l_std",
    "dark_ui_fraction",
    "bright_screen_fraction",
    "saturation_mean",
    "saturation_std",
    "saturation_p90",
    "vibrant_fraction",
    "circular_hue_variance",
    "hsv_histogram_distance",
    "motion_x_vibrant_ratio",
    "dark_minus_bright",
]
KINEMATIC_COLS = [
    "burstiness_10s",
    "burstiness_30s",
    "static_pause",
    "burst_ratio_10_30",
    "motion_roll3_mean",
    "motion_roll7_mean",
    "motion_roll5s_mean",
    "motion_roll5s_std",
    "motion_roll15s_mean",
    "motion_roll15s_std",
    "motion_roll30s_mean",
    "motion_roll30s_std",
]

_FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_COLS)}
_SPATIAL_IDX = [_FEATURE_INDEX[n] for n in SPATIAL_COLS if n in _FEATURE_INDEX]
_PHOTO_IDX = [_FEATURE_INDEX[n] for n in PHOTOMETRIC_COLS if n in _FEATURE_INDEX]
_KINEMATIC_IDX = [i for i in range(len(FEATURE_COLS)) if i not in _SPATIAL_IDX + _PHOTO_IDX]


def _rows_3(values):
    """Edge-padded 3-point stack for a 2-D matrix."""
    if values.shape[0] == 0:
        return values
    first = np.vstack([values[:1], values, values[-1:]])
    return np.stack([first[:-2], first[1:-1], first[2:]], axis=0)


def median_filter_3(values):
    """3-point running median denoise along the time axis."""
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] < 3:
        return values.copy()
    stack = _rows_3(values)
    return np.median(stack, axis=0).astype(np.float32)


class StructuralTrackDecomposer:
    """Split each video into spatial, photometric, kinematic and engine tracks."""

    def decompose(self, features, engine_stream=None):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        tracks = {
            "spatial_geometry": features[:, _SPATIAL_IDX],
            "photometric_color": features[:, _PHOTO_IDX],
            "kinematic_rhythm": features[:, _KINEMATIC_IDX],
        }
        if engine_stream is None:
            tracks["engine_vision_stream"] = np.zeros(
                (features.shape[0], 1), dtype=np.float32
            )
        else:
            tracks["engine_vision_stream"] = np.asarray(
                engine_stream, dtype=np.float32
            ).reshape(features.shape[0], -1)
        return tracks

    def summary_features(self, tracks):
        """Compact 4 x 4 statistics for every track."""
        rows = []
        for key in (
            "spatial_geometry",
            "photometric_color",
            "kinematic_rhythm",
            "engine_vision_stream",
        ):
            matrix = tracks[key]
            if matrix.shape[0] == 0:
                rows.extend([0.0, 0.0, 0.0, 0.0])
                continue
            rows.extend(
                [
                    float(matrix.mean()),
                    float(matrix.std()),
                    float(np.percentile(matrix, 25)),
                    float(np.percentile(matrix, 75)),
                ]
            )
        return np.asarray(rows, dtype=np.float32)


class CanonicalWorkspaceRemaker:
    """Per-video median/IQR remaker that makes unseen apps look familiar."""

    def __init__(self, clip=20.0, jitter=3):
        self.clip = float(clip)
        self.jitter = int(jitter)

    def transform(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        steps = features.shape[0]
        if steps == 0:
            return (
                np.zeros_like(features),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros(features.shape[1], dtype=np.float32),
                np.ones(features.shape[1], dtype=np.float32),
            )
        median = np.median(features, axis=0).astype(np.float32)
        q25 = np.percentile(features, 25, axis=0)
        q75 = np.percentile(features, 75, axis=0)
        iqr = (q75 - q25).astype(np.float32)
        normalised = (features - median) / (iqr + 1e-5)
        normalised = np.clip(normalised, -self.clip, self.clip)
        denoised = median_filter_3(normalised)
        if self.jitter > 3:
            denoised = median_filter_3(denoised)
        difference = np.zeros_like(denoised)
        if steps > 1:
            difference[1:] = denoised[1:] - denoised[:-1]
        energy = np.linalg.norm(difference, axis=1).astype(np.float32)
        phase = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        return denoised, energy, phase, median, iqr
