"""Sub-engines 13-14: normal-work manifold and bottleneck autoencoder.

Pure NumPy implementation: inference never imports torch.
"""

import numpy as np

from extract_features import FEATURE_COLS

MANIFOLD_COLS = [
    "min_dist_to_normal_prototype",
    "normal_recon_error",
    "normal_manifold_score",
]


class ResidualBottleneckAutoencoder:
    """Linear bottleneck autoencoder fitted in closed form with NumPy."""

    def __init__(self, input_dim=66, hidden=64, bottleneck=8):
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.bottleneck = int(bottleneck)
        self.mean = np.zeros(self.input_dim, dtype=np.float32)
        self.components = np.zeros(
            (self.bottleneck, self.input_dim), dtype=np.float32
        )

    def fit(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.shape[0] == 0:
            return self
        self.mean = rows.mean(axis=0).astype(np.float32)
        centered = rows - self.mean
        if centered.shape[0] > 1:
            covariance = (centered.T @ centered) / float(centered.shape[0] - 1)
            values, vectors = np.linalg.eigh(covariance)
            order = np.argsort(values)[::-1]
            keep = min(self.bottleneck, vectors.shape[1])
            picked = order[:keep]
            components = vectors[:, picked].T.astype(np.float32)
            # Pad if fewer components than bottleneck.
            if components.shape[0] < self.bottleneck:
                pad = np.zeros(
                    (self.bottleneck - components.shape[0], self.input_dim),
                    dtype=np.float32,
                )
                components = np.vstack([components, pad])
            self.components = components
        return self

    def reconstruct(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.shape[0] == 0:
            return rows.copy()
        code = (rows - self.mean) @ self.components.T
        return self.mean + code @ self.components

    def state_dict(self):
        return {
            "mean": self.mean.copy(),
            "components": self.components.copy(),
            "input_dim": int(self.input_dim),
            "hidden": int(self.hidden),
            "bottleneck": int(self.bottleneck),
        }

    @classmethod
    def from_state_dict(cls, state):
        instance = cls(
            input_dim=int(state.get("input_dim", 66)),
            hidden=int(state.get("hidden", 64)),
            bottleneck=int(state.get("bottleneck", 8)),
        )
        instance.mean = np.asarray(state["mean"], dtype=np.float32)
        instance.components = np.asarray(state["components"], dtype=np.float32)
        return instance


class NormalWorkManifold:
    """Spherical 24-cluster prototypes plus a small bottleneck autoencoder."""

    def __init__(self, n_clusters=24, hidden=64, bottleneck=8, epochs=8,
                 seed=42, max_rows=30000):
        self.n_clusters = int(n_clusters)
        self.hidden = int(hidden)
        self.bottleneck = int(bottleneck)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.max_rows = int(max_rows)
        self.center = None
        self.scale = None
        self.prototypes = None
        self.model = None
        self.recon_scale = 1.0
        self.dist_scale = 1.0

    def _normalise(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        return np.clip(
            (rows - self.center) / self.scale, -15.0, 15.0
        ).astype(np.float32)

    def fit(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.shape[0] == 0:
            self.center = np.zeros(len(FEATURE_COLS), dtype=np.float32)
            self.scale = np.ones(len(FEATURE_COLS), dtype=np.float32)
            self.prototypes = np.zeros(
                (self.n_clusters, len(FEATURE_COLS)), dtype=np.float32
            )
            self.model = ResidualBottleneckAutoencoder(
                len(FEATURE_COLS), self.hidden, self.bottleneck
            )
            return self
        rng = np.random.RandomState(self.seed)
        if rows.shape[0] > self.max_rows:
            picked = rng.choice(rows.shape[0], self.max_rows, replace=False)
            rows = rows[picked]
        self.center = np.median(rows, axis=0).astype(np.float32)
        q95 = np.percentile(rows, 95, axis=0)
        q05 = np.percentile(rows, 5, axis=0)
        self.scale = np.maximum((q95 - q05) / 3.29, 1e-3).astype(np.float32)
        normalised = self._normalise(rows)
        unit = normalised / np.maximum(
            np.linalg.norm(normalised, axis=1, keepdims=True), 1e-6
        )
        clusters = int(min(self.n_clusters, max(1, rows.shape[0])))
        try:
            from sklearn.cluster import MiniBatchKMeans

            kmeans = MiniBatchKMeans(
                n_clusters=clusters,
                batch_size=min(2048, max(64, rows.shape[0])),
                n_init=3,
                max_iter=80,
                random_state=self.seed,
            )
            kmeans.fit(unit)
            centres = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
        except Exception:
            # Deterministic fallback: k-means++ style random unit prototypes.
            index = rng.choice(unit.shape[0], clusters, replace=False)
            centres = unit[index].astype(np.float32)
        self.prototypes = centres / np.maximum(
            np.linalg.norm(centres, axis=1, keepdims=True), 1e-6
        )
        auto_cap = min(int(rows.shape[0]), 8000)
        self.model = ResidualBottleneckAutoencoder(
            normalised.shape[1], self.hidden, self.bottleneck
        )
        self.model.fit(normalised[:auto_cap])
        dist, recon = self._raw_scores(normalised)
        self.dist_scale = max(float(np.percentile(dist, 95)), 1e-3)
        self.recon_scale = max(float(np.percentile(recon, 95)), 1e-3)
        return self

    def _raw_scores(self, normalised):
        unit = normalised / np.maximum(
            np.linalg.norm(normalised, axis=1, keepdims=True), 1e-6
        )
        similarity = unit @ self.prototypes.T
        distance = 1.0 - similarity.max(axis=1)
        output = self.model.reconstruct(normalised)
        recon = ((normalised - output) ** 2).mean(axis=1)
        return distance.astype(np.float32), recon.astype(np.float32)

    def transform(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if rows.shape[0] == 0:
            return np.zeros((0, len(MANIFOLD_COLS)), dtype=np.float32)
        normalised = self._normalise(rows)
        distance, recon = self._raw_scores(normalised)
        scaled_distance = np.clip(distance / self.dist_scale, 0.0, 8.0)
        scaled_recon = np.clip(recon / self.recon_scale, 0.0, 8.0)
        score = np.exp(-0.5 * (scaled_distance + scaled_recon)).astype(np.float32)
        return np.stack([scaled_distance, scaled_recon, score], axis=1).astype(
            np.float32
        )

    def state_dict(self):
        state = {
            "center": np.asarray(self.center, dtype=np.float32),
            "scale": np.asarray(self.scale, dtype=np.float32),
            "prototypes": np.asarray(self.prototypes, dtype=np.float32),
            "dist_scale": float(self.dist_scale),
            "recon_scale": float(self.recon_scale),
            "hidden": int(self.hidden),
            "bottleneck": int(self.bottleneck),
            "input_dim": int(len(self.center)),
            "ae_mean": np.asarray(self.model.mean, dtype=np.float32),
            "ae_components": np.asarray(self.model.components, dtype=np.float32),
        }
        return state

    @classmethod
    def from_state_dict(cls, state):
        instance = cls(
            hidden=int(state.get("hidden", 64)),
            bottleneck=int(state.get("bottleneck", 8)),
        )
        instance.center = np.asarray(state["center"], dtype=np.float32)
        instance.scale = np.asarray(state["scale"], dtype=np.float32)
        instance.prototypes = np.asarray(state["prototypes"], dtype=np.float32)
        instance.dist_scale = float(state["dist_scale"])
        instance.recon_scale = float(state["recon_scale"])
        instance.model = ResidualBottleneckAutoencoder(
            int(state.get("input_dim", len(instance.center))),
            instance.hidden,
            instance.bottleneck,
        ).from_state_dict(
            {
                "mean": state.get("ae_mean", state.get("center")),
                "components": state.get(
                    "ae_components", np.zeros((instance.bottleneck, len(instance.center)))
                ),
                "input_dim": int(state.get("input_dim", len(instance.center))),
                "hidden": instance.hidden,
                "bottleneck": instance.bottleneck,
            }
        )
        return instance
