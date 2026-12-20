"""Torch-only model classes used at training time only.

``predict.py`` and its imports never load this module, so inference needs no
torch installation.
"""

import numpy as np
import torch
from torch import nn

from engine.ensemble10 import scaled_input_pipeline
from engine.temporal_net import ResidualDilatedBlock


class VisionSequenceEngine(nn.Module):
    """Dilated temporal net with a BiGRU over visual embedding windows."""

    def __init__(self, embed_dim=24, scalar_dim=64, temporal_dim=4, hidden=128):
        super().__init__()
        input_dim = embed_dim + scalar_dim + temporal_dim
        self.input_projection = nn.Conv1d(input_dim, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ResidualDilatedBlock(hidden, dilation)
                for dilation in (1, 2, 4, 8, 16)
            ]
        )
        self.gru = nn.GRU(
            hidden, hidden // 2, batch_first=True, bidirectional=True
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, embeddings, scalars, temporal, mask=None):
        features = torch.cat([embeddings, scalars, temporal], dim=-1)
        sequence = features.transpose(1, 2)
        sequence = self.input_projection(sequence)
        for block in self.blocks:
            sequence = block(sequence)
        sequence = sequence.transpose(1, 2)
        sequence, _ = self.gru(sequence)
        return self.head(self.norm(sequence)).squeeze(-1)


class _ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, inputs):
        return inputs + self.block(inputs)


class ResTabNet(nn.Module):
    """Residual tabular MLP with LayerNorm, SiLU and dropout."""

    def __init__(self, input_dim, hidden_dim=128, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(hidden_dim, dropout),
            _ResidualBlock(hidden_dim, dropout),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, inputs):
        return self.head(self.blocks(self.stem(inputs))).squeeze(-1)


class ResTabNetClassifier:
    """Small sklearn-style wrapper so slot 8 fits the shared bank."""

    def __init__(self, epochs=14, hidden_dim=128, batch_size=4096, lr=2e-3,
                 seed=42, threads=4, dropout=0.25):
        self.epochs = epochs
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.threads = threads
        self.dropout = dropout
        self.scaler = None
        self.model = None

    def fit(self, rows, labels):
        torch.set_num_threads(max(1, int(self.threads)))
        torch.manual_seed(self.seed)
        rows = np.asarray(rows, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.float32)
        self.scaler = scaled_input_pipeline()
        normalised = self.scaler.fit_transform(rows).astype(np.float32)
        self.model = ResTabNet(
            normalised.shape[1], hidden_dim=self.hidden_dim, dropout=self.dropout
        )
        optimiser = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        total = max(self.epochs, 1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=total
        )
        positives = float(labels.sum())
        negatives = float(labels.shape[0] - positives)
        weight_pos = negatives / max(positives, 1.0)
        inputs = torch.from_numpy(normalised)
        targets = torch.from_numpy(labels)
        generator = torch.Generator().manual_seed(self.seed)
        self.model.train()
        for _ in range(total):
            order = torch.randperm(inputs.shape[0], generator=generator)
            for start in range(0, inputs.shape[0], self.batch_size):
                index = order[start:start + self.batch_size]
                optimiser.zero_grad()
                logits = self.model(inputs[index])
                target = targets[index]
                weight = 1.0 + (weight_pos - 1.0) * target
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, target, weight=weight, reduction="mean"
                )
                loss.backward()
                optimiser.step()
            scheduler.step()
        self.model.eval()
        return self

    def predict_proba(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        normalised = self.scaler.transform(rows).astype(np.float32)
        outputs = np.zeros(normalised.shape[0], dtype=np.float32)
        with torch.no_grad():
            for start in range(0, normalised.shape[0], 8192):
                chunk = torch.from_numpy(normalised[start:start + 8192])
                logits = self.model(chunk)
                outputs[start:start + 8192] = (
                    torch.sigmoid(logits).numpy().astype(np.float32)
                )
        return np.stack([1.0 - outputs, outputs], axis=1)
