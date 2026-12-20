"""Pure NumPy / JSON / native-booster model serialization.

Tree boosters are stored in their own native text/JSON/CBM formats.  Vision
nets, residual MLPs, scalers and linear heads are stored as NumPy arrays in a
single compressed ``redhanded_weights.npz``.  No pickle is used at inference,
so models load across NumPy / pandas / scikit-learn versions, and ``torch`` is
never imported.
"""

import json
import os

import numpy as np

from extract_features import embedding_context, stack_matrix


def _sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _gelu(values):
    try:
        from scipy.special import erf

        return 0.5 * values * (1.0 + erf(values / np.sqrt(2.0)))
    except Exception:
        return 0.5 * values * (
            1.0 + np.tanh(
                np.sqrt(2.0 / np.pi) * (values + 0.044715 * values ** 3)
            )
        )


def _layer_norm(values, weight, bias, eps=1e-5):
    mean = values.mean(axis=-1, keepdims=True)
    variance = ((values - mean) ** 2).mean(axis=-1, keepdims=True)
    return (values - mean) / np.sqrt(variance + eps) * weight + bias


def _sanitize(prefix, name):
    clean = name.replace(".", "__").replace("/", "__")
    return "%s__%s" % (prefix, clean) if prefix else clean


def sanitize_key(prefix, name):
    return _sanitize(prefix, name)


# ---------------------------------------------------------------------------
# Scaler pipelines (RobustScaler + QuantileTransformer normal).
# ---------------------------------------------------------------------------


def export_scaler(scaler, prefix, arrays):
    """Export a fitted scaled_input_pipeline into ``arrays``."""
    steps = dict(scaler.steps)
    robust = steps["robust"]
    quantile = steps["quantile"]
    arrays[prefix + "__center"] = np.asarray(robust.center_, dtype=np.float64)
    arrays[prefix + "__scale"] = np.asarray(robust.scale_, dtype=np.float64)
    arrays[prefix + "__quantiles"] = np.asarray(
        quantile.quantiles_, dtype=np.float64
    )
    arrays[prefix + "__references"] = np.asarray(
        quantile.references_, dtype=np.float64
    )


def transform_scaler(rows, arrays, prefix="scaler"):
    """Apply exported RobustScaler + normal QuantileTransformer with NumPy."""
    values = np.asarray(rows, dtype=np.float64)
    center = arrays[prefix + "__center"]
    scale = arrays[prefix + "__scale"]
    quantiles = arrays[prefix + "__quantiles"]
    references = arrays[prefix + "__references"]
    scaled = (values - center) / scale
    output = np.empty_like(scaled)
    eps = 1e-7
    for column in range(scaled.shape[1]):
        x = scaled[:, column]
        q = quantiles[:, column]
        forward = 0.5 * (
            np.interp(x, q, references)
            - np.interp(-x, -q[::-1], -references[::-1])
        )
        lower = (x - eps) < q[0]
        upper = (x + eps) > q[-1]
        forward[upper] = 1.0
        forward[lower] = 0.0
        probability = np.clip(forward, 0.0, 1.0)
        try:
            from scipy.special import ndtri

            normal = ndtri(probability)
        except Exception:
            normal = probability
        output[:, column] = np.clip(normal, -5.199337582187471, 5.199337582187471)
    return output.astype(np.float32)


# ---------------------------------------------------------------------------
# Sklearn tree ensembles (HistGradientBoosting, ExtraTrees, RandomForest).
# ---------------------------------------------------------------------------


def export_forest(forest, prefix, arrays):
    """Flatten a fitted RandomForest / ExtraTrees classifier into arrays."""
    left_parts = []
    right_parts = []
    feature_parts = []
    threshold_parts = []
    prob_parts = []
    offsets = [0]
    cursor = 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        left = np.asarray(tree.children_left, dtype=np.int32)
        right = np.asarray(tree.children_right, dtype=np.int32)
        feature = np.asarray(tree.feature, dtype=np.int32)
        threshold = np.asarray(tree.threshold, dtype=np.float64)
        values = np.asarray(tree.value, dtype=np.float64)
        if values.ndim == 3:
            values = values[:, 0, :]
        total = values.sum(axis=1)
        probability = values[:, 1] / np.maximum(total, 1e-12)
        leaf = left < 0
        left = np.where(leaf, -1, left + cursor).astype(np.int32)
        right = np.where(leaf, -1, right + cursor).astype(np.int32)
        left_parts.append(left)
        right_parts.append(right)
        feature_parts.append(feature)
        threshold_parts.append(threshold)
        prob_parts.append(probability.astype(np.float32))
        cursor += left.shape[0]
        offsets.append(cursor)
    arrays[prefix + "__left"] = np.concatenate(left_parts)
    arrays[prefix + "__right"] = np.concatenate(right_parts)
    arrays[prefix + "__feature"] = np.concatenate(feature_parts)
    arrays[prefix + "__threshold"] = np.concatenate(threshold_parts)
    arrays[prefix + "__prob"] = np.concatenate(prob_parts)
    arrays[prefix + "__offsets"] = np.asarray(offsets, dtype=np.int64)


def _predict_flat_forest(rows, arrays, prefix):
    rows = np.asarray(rows, dtype=np.float32)
    n_rows = rows.shape[0]
    if n_rows == 0:
        return np.zeros(0, dtype=np.float32)
    left = arrays[prefix + "__left"]
    right = arrays[prefix + "__right"]
    feature = arrays[prefix + "__feature"]
    threshold = arrays[prefix + "__threshold"]
    prob = arrays[prefix + "__prob"]
    offsets = arrays[prefix + "__offsets"]
    total = np.zeros(n_rows, dtype=np.float64)
    row_index = np.arange(n_rows, dtype=np.int64)
    n_trees = offsets.shape[0] - 1
    for tree_index in range(n_trees):
        nodes = np.full(n_rows, offsets[tree_index], dtype=np.int64)
        active = left[nodes] >= 0
        while active.any():
            current = nodes[active]
            f = feature[current]
            go_left = rows[row_index[active], f] <= threshold[current]
            nxt = np.where(go_left, left[current], right[current])
            nodes[active] = nxt
            active = left[nodes] >= 0
        total += prob[nodes]
    return (total / max(n_trees, 1)).astype(np.float32)


def export_histgb(model, prefix, arrays, meta):
    left_parts = []
    right_parts = []
    feature_parts = []
    threshold_parts = []
    value_parts = []
    missing_parts = []
    leaf_parts = []
    offsets = [0]
    cursor = 0
    for iteration in model._predictors:
        for predictor in iteration:
            nodes = predictor.nodes
            left = np.asarray(nodes["left"], dtype=np.int32)
            right = np.asarray(nodes["right"], dtype=np.int32)
            feature = np.asarray(nodes["feature_idx"], dtype=np.int32)
            threshold = np.asarray(nodes["num_threshold"], dtype=np.float64)
            value = np.asarray(nodes["value"], dtype=np.float64)
            missing = np.asarray(nodes["missing_go_to_left"], dtype=np.uint8)
            is_leaf = np.asarray(nodes["is_leaf"], dtype=bool)
            left = np.where(is_leaf, -1, left + cursor).astype(np.int32)
            right = np.where(is_leaf, -1, right + cursor).astype(np.int32)
            left_parts.append(left)
            right_parts.append(right)
            feature_parts.append(feature)
            threshold_parts.append(threshold)
            value_parts.append(value.astype(np.float32))
            missing_parts.append(missing)
            leaf_parts.append(is_leaf.astype(np.uint8))
            cursor += left.shape[0]
            offsets.append(cursor)
    arrays[prefix + "__left"] = np.concatenate(left_parts)
    arrays[prefix + "__right"] = np.concatenate(right_parts)
    arrays[prefix + "__feature"] = np.concatenate(feature_parts)
    arrays[prefix + "__threshold"] = np.concatenate(threshold_parts)
    arrays[prefix + "__value"] = np.concatenate(value_parts)
    arrays[prefix + "__missing"] = np.concatenate(missing_parts)
    arrays[prefix + "__leaf"] = np.concatenate(leaf_parts)
    arrays[prefix + "__offsets"] = np.asarray(offsets, dtype=np.int64)
    baseline = np.asarray(model._baseline_prediction, dtype=np.float64).reshape(-1)
    meta[prefix + "__baseline"] = float(baseline[0])


def _predict_histgb(rows, arrays, baseline, prefix):
    rows = np.asarray(rows, dtype=np.float32)
    n_rows = rows.shape[0]
    if n_rows == 0:
        return np.zeros(0, dtype=np.float32)
    left = arrays[prefix + "__left"]
    right = arrays[prefix + "__right"]
    feature = arrays[prefix + "__feature"]
    threshold = arrays[prefix + "__threshold"]
    value = arrays[prefix + "__value"]
    missing = arrays[prefix + "__missing"]
    leaf = arrays[prefix + "__leaf"]
    offsets = arrays[prefix + "__offsets"]
    total = np.full(n_rows, float(baseline), dtype=np.float64)
    row_index = np.arange(n_rows, dtype=np.int64)
    n_trees = offsets.shape[0] - 1
    for tree_index in range(n_trees):
        nodes = np.full(n_rows, offsets[tree_index], dtype=np.int64)
        active = leaf[nodes] == 0
        while active.any():
            current = nodes[active]
            rows_active = row_index[active]
            f = feature[current]
            x = rows[rows_active, f]
            is_missing = np.isnan(x)
            go_left = np.where(
                is_missing,
                missing[current] > 0,
                x <= threshold[current],
            )
            nxt = np.where(go_left, left[current], right[current])
            nodes[active] = nxt
            active = leaf[nodes] == 0
        total += value[nodes]
    return _sigmoid(total).astype(np.float32)


# ---------------------------------------------------------------------------
# VisionSequenceEngine pure NumPy forward pass.
# ---------------------------------------------------------------------------


def _conv1d_np(values, weight, bias, dilation=1):
    steps = values.shape[0]
    out_channels, _, kernel = weight.shape
    padding = dilation * (kernel - 1) // 2
    if steps == 0:
        return np.zeros((0, out_channels), dtype=np.float32)
    padded = np.pad(
        values, ((padding, padding), (0, 0)), mode="constant"
    ).astype(np.float32)
    output = np.tile(
        np.asarray(bias, dtype=np.float32).reshape(1, out_channels),
        (steps, 1),
    )
    for k in range(kernel):
        start = k * dilation
        output = output + padded[start:start + steps] @ weight[:, :, k].T.astype(
            np.float32
        )
    return output.astype(np.float32)


def _batchnorm_np(values, weight, bias, mean, variance, eps=1e-5):
    return (
        (values - mean.astype(np.float32))
        / np.sqrt(variance.astype(np.float32) + eps)
        * weight.astype(np.float32)
        + bias.astype(np.float32)
    ).astype(np.float32)


def _gru_np(values, weights, prefix, suffix="", reverse=False):
    raw_hh = weights[prefix + "weight_hh_l0" + suffix]
    hidden = raw_hh.shape[1]
    w_ih = weights[prefix + "weight_ih_l0" + suffix].T.astype(np.float32)
    w_hh = raw_hh.T.astype(np.float32)
    b_ih = weights[prefix + "bias_ih_l0" + suffix].astype(np.float32)
    b_hh = weights[prefix + "bias_hh_l0" + suffix].astype(np.float32)
    steps = values.shape[0]
    output = np.zeros((steps, hidden), dtype=np.float32)
    h = np.zeros(hidden, dtype=np.float32)
    gate_inputs = values @ w_ih + b_ih
    indices = range(steps - 1, -1, -1) if reverse else range(steps)
    for index in indices:
        gates_h = h @ w_hh + b_hh
        r = _sigmoid(gate_inputs[index, :hidden] + gates_h[:hidden])
        z = _sigmoid(
            gate_inputs[index, hidden:2 * hidden] + gates_h[hidden:2 * hidden]
        )
        n = np.tanh(
            gate_inputs[index, 2 * hidden:] + r * gates_h[2 * hidden:]
        )
        h = (1.0 - z) * n + z * h
        output[index] = h
    return output.astype(np.float32)


def numpy_vision_logits(weights, prefix, inputs, dilations=(1, 2, 4, 8, 16)):
    values = np.asarray(inputs, dtype=np.float32)
    if values.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    sequence = _conv1d_np(
        values,
        weights[_sanitize(prefix, "input_projection.weight")],
        weights[_sanitize(prefix, "input_projection.bias")],
        dilation=1,
    )
    for index, dilation in enumerate(dilations):
        block = "blocks.%d." % index
        if _sanitize(prefix, block + "conv.weight") not in weights:
            break
        hidden = _conv1d_np(
            sequence,
            weights[_sanitize(prefix, block + "conv.weight")],
            weights[_sanitize(prefix, block + "conv.bias")],
            dilation=dilation,
        )
        hidden = _batchnorm_np(
            hidden,
            weights[_sanitize(prefix, block + "norm.weight")],
            weights[_sanitize(prefix, block + "norm.bias")],
            weights[_sanitize(prefix, block + "norm.running_mean")],
            weights[_sanitize(prefix, block + "norm.running_var")],
        )
        sequence = sequence + _gelu(hidden)
    sequence = _layer_norm(
        sequence,
        weights[_sanitize(prefix, "norm.weight")],
        weights[_sanitize(prefix, "norm.bias")],
    )
    forward = _gru_np(sequence, weights, prefix + "__gru__", suffix="")
    reverse = _gru_np(
        sequence, weights, prefix + "__gru__", suffix="_reverse", reverse=True
    )
    sequence = np.concatenate([forward, reverse], axis=1)
    head_weight = weights[_sanitize(prefix, "head.weight")].reshape(-1)
    head_bias = float(weights[_sanitize(prefix, "head.bias")].reshape(-1)[0])
    return (sequence @ head_weight.astype(np.float32) + head_bias).astype(
        np.float32
    )


# ---------------------------------------------------------------------------
# ResTabNet pure NumPy forward pass.
# ---------------------------------------------------------------------------


def _export_torch_weights(prefix, state, arrays):
    for name, value in state.items():
        if "num_batches_tracked" in name:
            continue
        key = _sanitize(prefix, name)
        arrays[key] = np.asarray(value, dtype=np.float32)


def _predict_restabnet(rows, weights, prefix="restabnet"):
    scaled = transform_scaler(rows, weights, prefix=prefix + "__scaler")
    hidden = scaled @ weights[prefix + "__stem__0__weight"].T + weights[
        prefix + "__stem__0__bias"
    ]
    hidden = _layer_norm(
        hidden,
        weights[prefix + "__stem__1__weight"],
        weights[prefix + "__stem__1__bias"],
    )
    hidden = hidden * _sigmoid(hidden)
    for index in range(2):
        block = "%s__blocks__%d__block__" % (prefix, index)
        residual = hidden
        x = _layer_norm(
            hidden, weights[block + "0__weight"], weights[block + "0__bias"]
        )
        x = x @ weights[block + "1__weight"].T + weights[block + "1__bias"]
        x = x * _sigmoid(x)
        x = x @ weights[block + "4__weight"].T + weights[block + "4__bias"]
        x = _layer_norm(
            x, weights[block + "5__weight"], weights[block + "5__bias"]
        )
        hidden = residual + x
    logits = hidden @ weights[prefix + "__head__weight"].T + weights[
        prefix + "__head__bias"
    ]
    return _sigmoid(logits.reshape(-1)).astype(np.float32)


def _predict_linear(rows, weights, prefix="linear"):
    scaled = transform_scaler(rows, weights, prefix=prefix + "__scaler")
    logits = scaled @ weights[prefix + "__coef"].reshape(-1) + float(
        weights[prefix + "__intercept"].reshape(-1)[0]
    )
    return _sigmoid(logits).astype(np.float32)


# ---------------------------------------------------------------------------
# Base ensemble artifact loader.
# ---------------------------------------------------------------------------


class BaseArtifacts:
    """Loads and evaluates the exported 10-engine RedHanded base ensemble."""

    def __init__(self, weights_path, meta_path, boosters_dir):
        self.weights_path = weights_path
        self.meta_path = meta_path
        self.boosters_dir = boosters_dir
        with open(meta_path, "r") as handle:
            self.meta = json.load(handle)
        with np.load(weights_path, allow_pickle=False) as payload:
            self.weights = {key: payload[key] for key in payload.files}
        self.engine_names = list(self.meta["engine_names"])
        self.num_vision = int(self.meta.get("num_vision", 0))
        self.vision_dilations = tuple(
            int(value) for value in self.meta.get("vision_dilations", (1, 2, 4, 8, 16))
        )
        self.calibrators = [
            (float(item[0]), float(item[1]))
            for item in self.meta.get("calibrators", [])
        ]
        self.scalar_dim = int(self.meta["scalar_dim"])
        self.temporal_dim = int(self.meta["temporal_dim"])
        self.vision_dim = int(self.meta["vision_dim"])
        self.engine_weights = np.asarray(
            self.meta["engine_weights"], dtype=np.float64
        )
        self.meta_blend = float(self.meta.get("meta_blend", 0.15))
        self.meta_ranks = bool(self.meta.get("meta_ranks", True))
        self.boosters = {}
        self._load_boosters()

    def _load_boosters(self):
        import lightgbm as lgb

        spec = self.meta.get("boosters", {})
        for name, filename in spec.items():
            path = os.path.join(self.boosters_dir, filename)
            if not os.path.exists(path):
                raise FileNotFoundError("Missing booster %s" % path)
            if filename.endswith(".txt"):
                self.boosters[name] = lgb.Booster(model_file=path)
        if "xgboost" in self.meta.get("native_files", {}):
            import xgboost as xgb

            path = os.path.join(
                self.boosters_dir, self.meta["native_files"]["xgboost"]
            )
            booster = xgb.Booster()
            booster.load_model(path)
            self.boosters["xgboost"] = booster
        if "catboost" in self.meta.get("native_files", {}):
            from catboost import CatBoostClassifier

            path = os.path.join(
                self.boosters_dir, self.meta["native_files"]["catboost"]
            )
            model = CatBoostClassifier()
            model.load_model(path)
            self.boosters["catboost"] = model

    def gate_probability(self, summary):
        count = int(self.meta.get("num_gates", 0))
        if count <= 0:
            return 1.0
        row = np.asarray(summary, dtype=np.float32).reshape(1, -1)
        total = 0.0
        for index in range(count):
            total += float(
                self.boosters["gate_%d" % index].predict(row)[0]
            )
        return total / float(count)

    def vision_probabilities(self, tabular, embeddings):
        steps = tabular.shape[0]
        if steps == 0 or embeddings is None or embeddings.shape[0] == 0:
            return np.zeros(steps, dtype=np.float32)
        raw = np.asarray(embeddings, dtype=np.float32)
        if raw.shape[0] < steps:
            pad = np.zeros(
                (steps - raw.shape[0], raw.shape[1]), dtype=np.float32
            )
            raw = np.vstack([raw, pad])
        raw = raw[:steps]
        projected = (
            raw - self.weights["pca_mean"]
        ) @ self.weights["pca_components"].T
        projected = projected.astype(np.float32)
        drift = embedding_context(raw)
        scalars = tabular[:, : self.scalar_dim].astype(np.float32)
        center = self.weights["scalar_center"]
        scale = self.weights["scalar_scale"]
        scalars = ((scalars - center) / scale).astype(np.float32)
        temporal = np.concatenate(
            [
                tabular[:, self.scalar_dim:self.scalar_dim + self.temporal_dim - 4],
                drift,
            ],
            axis=1,
        ).astype(np.float32)
        inputs = np.concatenate([projected, scalars, temporal], axis=1).astype(
            np.float32
        )
        total = np.zeros(steps, dtype=np.float32)
        for index in range(self.num_vision):
            prefix = "vision%d" % index
            logits = numpy_vision_logits(
                self.weights,
                prefix,
                inputs,
                dilations=self.vision_dilations,
            )
            if index < len(self.calibrators):
                slope, intercept = self.calibrators[index]
                z = np.clip(logits.astype(np.float64) * slope + intercept, -30.0, 30.0)
                probability = 1.0 / (1.0 + np.exp(-z))
            else:
                probability = _sigmoid(logits)
            total += probability.astype(np.float32)
        return (total / max(self.num_vision, 1)).astype(np.float32)

    def engine_probabilities(self, tabular, vision):
        tabular = np.asarray(tabular, dtype=np.float32)
        rows = stack_matrix(tabular, vision)
        columns = []
        for name in self.engine_names:
            if name == "lgbm":
                probability = self.boosters["lgbm"].predict(rows)
            elif name == "lgbm_dart":
                probability = self.boosters["lgbm_dart"].predict(rows)
            elif name == "xgboost":
                import xgboost as xgb

                probability = self.boosters["xgboost"].predict(
                    xgb.DMatrix(rows)
                )
            elif name == "catboost":
                probability = self.boosters["catboost"].predict_proba(rows)[:, 1]
            elif name == "histgb":
                probability = _predict_histgb(
                    rows,
                    self.weights,
                    self.meta["histgb_baseline"],
                    "histgb",
                )
            elif name == "extratrees":
                probability = _predict_flat_forest(rows, self.weights, "extratrees")
            elif name == "randomforest":
                probability = _predict_flat_forest(rows, self.weights, "randomforest")
            elif name == "restabnet":
                probability = _predict_restabnet(rows, self.weights)
            elif name == "linear":
                probability = _predict_linear(rows, self.weights)
            else:
                probability = np.zeros(rows.shape[0], dtype=np.float32)
            columns.append(np.asarray(probability, dtype=np.float32))
        return np.stack(columns, axis=1).astype(np.float32)

    def meta_probability(self, engines, vision):
        from engine.ensemble10 import meta_matrix

        engines = np.asarray(engines, dtype=np.float32)
        steps = engines.shape[0]
        if steps == 0:
            return np.zeros(0, dtype=np.float32)
        vision = np.asarray(vision, dtype=np.float32).reshape(-1)
        offsets = np.asarray([0, steps], dtype=np.int64)
        features = meta_matrix(
            engines, vision, self.engine_weights, offsets, ranks=self.meta_ranks
        )
        boosted = np.asarray(self.boosters["meta"].predict(features), dtype=np.float64)
        scaled = transform_scaler(
            features, self.weights, prefix="meta_linear__scaler"
        )
        logits = scaled @ self.weights["meta_linear__coef"].reshape(-1) + float(
            self.weights["meta_linear__intercept"].reshape(-1)[0]
        )
        linear = _sigmoid(logits)
        mixed = self.meta_blend * linear + (1.0 - self.meta_blend) * boosted
        return np.clip(mixed, 1e-6, 1.0 - 1e-6).astype(np.float32)

    def predict_frame_probabilities(self, tabular, embeddings):
        vision = self.vision_probabilities(tabular, embeddings)
        engines = self.engine_probabilities(tabular, vision)
        meta = self.meta_probability(engines, vision)
        return {
            "vision": vision,
            "engines": engines,
            "meta": meta,
        }


def load_base_artifacts(base_dir):
    weights_path = os.path.join(base_dir, "redhanded_weights.npz")
    meta_path = os.path.join(base_dir, "redhanded_meta.json")
    boosters_dir = os.path.join(base_dir, "boosters")
    return BaseArtifacts(weights_path, meta_path, boosters_dir)
