"""Sub-engines 5-8: 10 gold-standard reference videos and cross-referencing."""

import numpy as np

TEMPLATE_POINTS = 64
PROJ_DIM = 16
CROSSREF_COLS = [
    "crossref_sim_slack",
    "crossref_sim_work",
    "crossref_margin",
    "crossref_softmax_slack",
    "crossref_dist_slack",
    "crossref_dist_work",
    "crossref_dist_margin",
    "crossref_pred_label",
    "crossref_margin_shift",
    "crossref_margin_roll11",
]


def embed_projection(input_dim=1024, out_dim=PROJ_DIM, seed=2024):
    """Deterministic projection from vision embeddings to a compact signature."""
    rng = np.random.RandomState(seed)
    matrix = rng.randn(int(input_dim), int(out_dim)).astype(np.float32)
    matrix /= np.sqrt(float(input_dim))
    return matrix


def project_embeddings(embeddings, projection):
    if embeddings is None:
        return np.zeros((0, PROJ_DIM), dtype=np.float32)
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(-1, projection.shape[0])
    return np.asarray(values @ projection, dtype=np.float32)


def resample_matrix(matrix, points=TEMPLATE_POINTS):
    """Linearly resample a (T, D) matrix to a fixed number of points."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    steps = matrix.shape[0]
    if steps == 0:
        return np.zeros((int(points), matrix.shape[1]), dtype=np.float32)
    if steps == 1:
        return np.repeat(matrix, int(points), axis=0).astype(np.float32)
    source = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    target = np.linspace(0.0, 1.0, int(points), dtype=np.float32)
    output = np.empty((int(points), matrix.shape[1]), dtype=np.float32)
    for column in range(matrix.shape[1]):
        output[:, column] = np.interp(
            target, source, matrix[:, column]
        ).astype(np.float32)
    return output


def rolling_mean(values, window, axis=0):
    values = np.asarray(values, dtype=np.float32)
    if values.shape[axis] == 0:
        return values.copy()
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    pads = [(pad, pad)] + [(0, 0)] * (values.ndim - 1)
    padded = np.pad(values, pads, mode="edge")
    cumulative = np.cumsum(padded, axis=axis, dtype=np.float64)
    cumulative = np.insert(cumulative, 0, 0.0, axis=axis)
    high = np.take(cumulative, np.arange(window, window + values.shape[axis]), axis=axis)
    low = np.take(cumulative, np.arange(0, values.shape[axis]), axis=axis)
    return ((high - low) / float(window)).astype(np.float32)


def normalise_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-6)


def build_descriptor(record):
    """Canonical scalars + projected embeddings + prob scalars."""
    canonical = np.asarray(record["canonical"], dtype=np.float32)
    steps = canonical.shape[0]
    projected = np.asarray(record.get("proj_embed"), dtype=np.float32)
    if projected.shape[0] < steps:
        pad = np.zeros((steps - projected.shape[0], projected.shape[1]), dtype=np.float32)
        projected = np.vstack([projected, pad])
    projected = projected[:steps]
    # Keep embedding signature small relative to the scalar tracks.
    projected = projected / max(float(np.abs(projected).mean()), 1e-3) * 0.35
    vision = np.asarray(record.get("vision", np.zeros(steps)), dtype=np.float32).reshape(-1, 1)
    engine_mean = np.asarray(
        record.get("engines", np.zeros((steps, 1))), dtype=np.float32
    )
    if engine_mean.ndim == 1:
        engine_mean = engine_mean.reshape(-1, 1)
    engine_mean = engine_mean.mean(axis=1, keepdims=True)
    return np.concatenate(
        [canonical, projected, np.clip(vision, 0.0, 1.0), np.clip(engine_mean, 0.0, 1.0)],
        axis=1,
    ).astype(np.float32)


def window_descriptor(descriptor, window=7, points=None):
    values = rolling_mean(descriptor, window)
    if points is not None:
        values = resample_matrix(values, points=points)
    return normalise_rows(values)


class GoldStandardCrossReferencer:
    """Select 10 diverse gold videos and score every second against them."""

    def __init__(self, temperature=0.12):
        self.temperature = float(temperature)
        self.templates = []
        self.labels = []
        self.projection = embed_projection()

    def template_size_bytes(self):
        total = 0
        for template in self.templates:
            total += template["canonical"].nbytes
            total += template["proj_embed"].nbytes
        return int(total)

    def select_gold_ids(self, video_ids, records, n_work=5, n_slack=5):
        work_candidates = []
        slack_candidates = []
        for video_id in video_ids:
            record = records[video_id]
            labels = np.asarray(record["labels"], dtype=np.float32)
            if labels.size == 0:
                continue
            positive_share = float(labels.mean())
            probability = record.get("base_probability")
            if probability is None:
                probability = record.get("vision", np.zeros(labels.shape[0]))
            mean_prob = float(np.mean(probability))
            summary = self._video_signature(record)
            work = (1.0 - positive_share) - 0.15 * mean_prob
            slack = positive_share + 0.15 * mean_prob
            entry = (work if positive_share < 0.25 else -1e9, video_id, summary, positive_share)
            if positive_share < 0.25:
                work_candidates.append((work, video_id, summary))
            if positive_share > 0.25 or labels.max() > 0.5:
                slack_candidates.append((slack, video_id, summary))
        work = self._diverse_pick(work_candidates, n_work)
        slack = self._diverse_pick(slack_candidates, n_slack)
        # Relax the purity filter if fewer than requested remain.
        if len(work) < n_work:
            extra = [
                (0.0, video_id, self._video_signature(records[video_id]))
                for video_id in video_ids
                if video_id not in [item[1] for item in work]
            ]
            work.extend(self._diverse_pick(extra, n_work - len(work)))
        if len(slack) < n_slack:
            extra = [
                (0.0, video_id, self._video_signature(records[video_id]))
                for video_id in video_ids
                if video_id not in [item[1] for item in slack]
            ]
            slack.extend(self._diverse_pick(extra, n_slack - len(slack)))
        return [item[1] for item in work], [item[1] for item in slack]

    def _video_signature(self, record):
        canonical = np.asarray(record["canonical"], dtype=np.float32)
        vector = canonical.mean(axis=0) if canonical.shape[0] else np.zeros(1)
        projected = np.asarray(record.get("proj_embed"), dtype=np.float32)
        if projected.size:
            vector = np.concatenate([vector, projected.mean(axis=0)])
        norm = float(np.linalg.norm(vector))
        return vector / max(norm, 1e-6)

    def _diverse_pick(self, candidates, count):
        if count <= 0 or not candidates:
            return []
        ordered = sorted(candidates, key=lambda item: item[0], reverse=True)
        pool = ordered[: max(count * 6, count)]
        chosen = []
        chosen_ids = set()
        if pool:
            chosen.append(pool[0])
            chosen_ids.add(pool[0][1])
        while len(chosen) < count:
            best = None
            best_score = -1e9
            for item in pool:
                if item[1] in chosen_ids:
                    continue
                diversity = 1.0
                for other in chosen:
                    similarity = float(np.dot(item[2], other[2]))
                    diversity = min(diversity, 1.0 - similarity)
                score = diversity + 0.02 * max(item[0], 0.0)
                if score > best_score:
                    best_score = score
                    best = item
            if best is None:
                break
            chosen.append(best)
            chosen_ids.add(best[1])
        return chosen

    def fit(self, video_ids, records, n_work=5, n_slack=5):
        work_ids, slack_ids = self.select_gold_ids(
            video_ids, records, n_work=n_work, n_slack=n_slack
        )
        self.templates = []
        self.labels = []
        for label, ids in ((0, work_ids), (1, slack_ids)):
            for video_id in ids:
                record = records[video_id]
                descriptor = build_descriptor(record)
                windows = window_descriptor(descriptor, window=7, points=TEMPLATE_POINTS)
                self.templates.append(
                    {
                        "video_id": str(video_id),
                        "label": int(label),
                        "canonical": resample_matrix(
                            record["canonical"], TEMPLATE_POINTS
                        ).astype(np.float16),
                        "proj_embed": resample_matrix(
                            record["proj_embed"], TEMPLATE_POINTS
                        ).astype(np.float16),
                        "windows": windows.astype(np.float16),
                    }
                )
                self.labels.append(int(label))
        self.labels = np.asarray(self.labels, dtype=np.int32)
        return self

    def fit_from_records(self, records):
        """Build templates from an already selected list of records."""
        self.templates = []
        self.labels = []
        for record in records:
            descriptor = build_descriptor(record)
            windows = window_descriptor(descriptor, window=7, points=TEMPLATE_POINTS)
            self.templates.append(
                {
                    "video_id": str(record.get("video_id", "")),
                    "label": int(record.get("gold_label", 0)),
                    "canonical": resample_matrix(
                        record["canonical"], TEMPLATE_POINTS
                    ).astype(np.float16),
                    "proj_embed": resample_matrix(
                        record["proj_embed"], TEMPLATE_POINTS
                    ).astype(np.float16),
                    "windows": windows.astype(np.float16),
                }
            )
            self.labels.append(int(record.get("gold_label", 0)))
        self.labels = np.asarray(self.labels, dtype=np.int32)
        return self

    def transform(self, record):
        descriptor = build_descriptor(record)
        steps = descriptor.shape[0]
        if steps == 0 or not self.templates:
            return np.zeros((steps, len(CROSSREF_COLS)), dtype=np.float32)
        target_windows = window_descriptor(descriptor, window=7)
        anchor_bank = np.stack(
            [np.asarray(item["windows"], dtype=np.float32) for item in self.templates],
            axis=0,
        )
        # anchor_bank: (A, P, D), target_windows: (T, D)
        similarities = np.einsum("td,apd->tap", target_windows, anchor_bank)
        best_per_anchor = similarities.max(axis=2)  # (T, A)
        labels = self.labels
        work_mask = labels == 0
        slack_mask = labels == 1
        if not slack_mask.any():
            slack_mask = ~work_mask
        if not work_mask.any():
            work_mask = ~slack_mask
        sim_slack = best_per_anchor[:, slack_mask].max(axis=1)
        sim_work = best_per_anchor[:, work_mask].max(axis=1)
        margin = sim_slack - sim_work
        logits = best_per_anchor / max(self.temperature, 1e-3)
        logits = logits - logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)
        softmax_slack = weights[:, slack_mask].sum(axis=1)
        dist_slack = -np.sqrt(np.maximum(2.0 - 2.0 * sim_slack, 0.0))
        dist_work = -np.sqrt(np.maximum(2.0 - 2.0 * sim_work, 0.0))
        dist_margin = dist_slack - dist_work
        top_anchor = best_per_anchor.argmax(axis=1)
        pred_label = (labels[top_anchor] > 0).astype(np.float32)
        median_margin = float(np.median(margin))
        margin_shift = margin - median_margin
        margin_roll11 = rolling_mean(margin_shift.reshape(-1, 1), 11).reshape(-1)
        return np.stack(
            [
                sim_slack,
                sim_work,
                margin,
                softmax_slack,
                dist_slack,
                dist_work,
                dist_margin,
                pred_label,
                margin_shift,
                margin_roll11,
            ],
            axis=1,
        ).astype(np.float32)

    def state_dict(self):
        return {
            "temperature": self.temperature,
            "labels": self.labels.copy(),
            "templates": [
                {
                    "video_id": item["video_id"],
                    "label": int(item["label"]),
                    "canonical": np.asarray(item["canonical"]).copy(),
                    "proj_embed": np.asarray(item["proj_embed"]).copy(),
                    "windows": np.asarray(item["windows"]).copy(),
                }
                for item in self.templates
            ],
        }

    @classmethod
    def from_state_dict(cls, state):
        instance = cls(temperature=state.get("temperature", 0.12))
        instance.labels = np.asarray(state["labels"], dtype=np.int32)
        instance.templates = []
        for item in state["templates"]:
            instance.templates.append(
                {
                    "video_id": str(item["video_id"]),
                    "label": int(item["label"]),
                    "canonical": np.asarray(item["canonical"]),
                    "proj_embed": np.asarray(item["proj_embed"]),
                    "windows": np.asarray(item["windows"]),
                }
            )
        return instance
