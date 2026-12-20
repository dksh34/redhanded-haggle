"""Sub-engines 13-14: normal-work manifold and bottleneck autoencoder."""

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch import nn

from extract_features import FEATURE_COLS

MANIFOLD_COLS = [
    "min_dist_to_normal_prototype",
    "normal_recon_error",
    "normal_manifold_score",
]


class ResidualBottleneckAutoencoder(nn.Module):
    def __init__(self, input_dim=66, hidden=64, bottleneck=8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.down = nn.Linear(hidden, bottleneck)
        self.up = nn.Linear(bottleneck, hidden)
        self.residual = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Linear(hidden, input_dim)

    def forward(self, inputs):
        hidden = self.stem(inputs)
        code = self.down(hidden)
        decoded = hidden + self.residual(self.up(code))
        return self.head(decoded)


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
        return np.clip((rows - self.center) / self.scale, -15.0, 15.0).astype(np.float32)

    def fit(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        if rows.shape[0] == 0:
            self.center = np.zeros(len(FEATURE_COLS), dtype=np.float32)
            self.scale = np.ones(len(FEATURE_COLS), dtype=np.float32)
            self.prototypes = np.zeros((self.n_clusters, len(FEATURE_COLS)), dtype=np.float32)
            self.model = ResidualBottleneckAutoencoder(
                rows.shape[1] if rows.ndim == 2 else len(FEATURE_COLS),
                self.hidden,
                self.bottleneck,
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
        kmeans = MiniBatchKMeans(
            n_clusters=clusters,
            batch_size=min(2048, max(64, rows.shape[0])),
            n_init=3,
            max_iter=80,
            random_state=self.seed,
        )
        kmeans.fit(unit)
        centres = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
        self.prototypes = centres / np.maximum(
            np.linalg.norm(centres, axis=1, keepdims=True), 1e-6
        )
        input_dim = normalised.shape[1]
        torch.manual_seed(self.seed)
        model = ResidualBottleneckAutoencoder(input_dim, self.hidden, self.bottleneck)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        inputs = torch.from_numpy(normalised)
        generator = torch.Generator().manual_seed(self.seed)
        model.train()
        batch_size = 512
        for _ in range(max(self.epochs, 1)):
            order = torch.randperm(inputs.shape[0], generator=generator)
            for start in range(0, inputs.shape[0], batch_size):
                index = order[start:start + batch_size]
                optimizer.zero_grad()
                output = model(inputs[index])
                loss = nn.functional.mse_loss(output, inputs[index])
                loss.backward()
                optimizer.step()
        model.eval()
        self.model = model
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
        with torch.no_grad():
            inputs = torch.from_numpy(normalised.astype(np.float32))
            output = self.model(inputs).numpy()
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
        return np.stack([scaled_distance, scaled_recon, score], axis=1).astype(np.float32)

    def state_dict(self):
        weights = {}
        for name, value in self.model.state_dict().items():
            weights[name] = value.detach().numpy().astype(np.float32)
        return {
            "center": np.asarray(self.center, dtype=np.float32),
            "scale": np.asarray(self.scale, dtype=np.float32),
            "prototypes": np.asarray(self.prototypes, dtype=np.float32),
            "dist_scale": float(self.dist_scale),
            "recon_scale": float(self.recon_scale),
            "hidden": int(self.hidden),
            "bottleneck": int(self.bottleneck),
            "input_dim": int(len(self.center)),
            "weights": weights,
        }

    @classmethod
    def from_state_dict(cls, state):
        instance = cls(hidden=int(state["hidden"]), bottleneck=int(state["bottleneck"]))
        instance.center = np.asarray(state["center"], dtype=np.float32)
        instance.scale = np.asarray(state["scale"], dtype=np.float32)
        instance.prototypes = np.asarray(state["prototypes"], dtype=np.float32)
        instance.dist_scale = float(state["dist_scale"])
        instance.recon_scale = float(state["recon_scale"])
        model = ResidualBottleneckAutoencoder(
            int(state["input_dim"]), int(state["hidden"]), int(state["bottleneck"])
        )
        weights = {
            name: torch.from_numpy(np.asarray(value, dtype=np.float32))
            for name, value in state["weights"].items()
        }
        model.load_state_dict(weights)
        model.eval()
        instance.model = model
        return instance
