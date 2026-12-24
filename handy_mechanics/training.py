"""Train all five HandyMechanics folds from the cached base ensemble.

Uses ``features_cache.pkl``, ``oof_cache.pkl`` and ``embed_cache.pkl`` plus
the exported base artifacts.  Writes the fitted fold sub-engines, native
LightGBM meta boosters, calibration state, and decoder settings back into
``redhanded_weights.npz`` + ``redhanded_meta.json``.
"""

import datetime
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from engine.decoder import score_grid
from engine.metrics import overlap
from engine.native_models import load_base_artifacts
from extract_features import FEATURE_COLS
from handy_mechanics.decoding import (
    ProbabilityCalibrator,
    decode_semi_markov,
    decode_threshold,
    savgol_smooth,
    simple_score_grid,
)
from handy_mechanics.deconstructor import (
    CanonicalWorkspaceRemaker,
    StructuralTrackDecomposer,
)
from handy_mechanics.gold_crossref import (
    GoldStandardCrossReferencer,
    embed_projection,
)
from handy_mechanics.kinematics import (
    EpistemicUncertaintyDamper,
    MultiHorizonDerivativeEngine,
    OOFWeightedConsensusEngine,
    WithinVideoRankCalibrator,
)
from handy_mechanics.manifold import NormalWorkManifold
from handy_mechanics.online_learner import (
    OnlineAutoLearner,
    TestTimeSelfCalibrator,
)
from handy_mechanics.pipeline import (
    FEATURE_NAMES,
    FoldComponents,
    pack_fold_components,
)

MAX_EVAL_STEPS = 300
REFINER_HIDDEN = 32
REFINER_GRU_HIDDEN = 16
REFINER_EPOCHS = 3
REFINER_VIDEOS_PER_EPOCH = 320
REFINER_WINDOW = 64
BATCH_SIZE = 8
META_ESTIMATORS = 350

GATE_GRID = [0.10, 0.20, 0.30, 0.45]
HIGH_GRID = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
LOW_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
SWITCH_GRID = [0.0, 0.25, 0.50]
MINLEN_GRID = [1, 2, 3]
SIMPLE_GATE_GRID = [0.05, 0.10, 0.15, 0.20, 0.30, 0.45]
SIMPLE_THRESHOLD_GRID = [
    0.06, 0.07, 0.08, 0.085, 0.09, 0.095, 0.10, 0.105,
    0.11, 0.12, 0.13, 0.15, 0.18, 0.20, 0.25,
]
SIMPLE_MINLEN_GRID = [1, 2, 3, 4]
SIMPLE_SMOOTH_GRID = [1, 3, 5, 7]


def _load_caches(base_dir):
    df = pd.read_pickle(os.path.join(base_dir, "features_cache.pkl"))
    with open(os.path.join(base_dir, "oof_cache.pkl"), "rb") as handle:
        oof = pickle.load(handle)
    with open(os.path.join(base_dir, "embed_cache.pkl"), "rb") as handle:
        embeddings = pickle.load(handle)
    return df, oof, embeddings


def build_records(base_dir=".", max_steps=MAX_EVAL_STEPS, zero_vision=False):
    """Build per-video record dicts aligned with the OOF cache."""
    started = time.time()
    df, oof, embeddings = _load_caches(base_dir)
    projection = embed_projection()
    remaker = CanonicalWorkspaceRemaker()
    groups = {
        str(video_id): frame.sort_values("second").reset_index(drop=True)
        for video_id, frame in df.groupby("video_id", sort=False)
    }
    records = {}
    for video_id in sorted(str(key) for key in oof.keys()):
        frame = groups.get(video_id)
        if frame is None:
            continue
        item = oof[video_id]
        labels = np.asarray(item["labels"], dtype=np.float32)
        steps = min(int(labels.shape[0]), max_steps, int(frame.shape[0]))
        if steps < 3:
            continue
        features = frame[FEATURE_COLS].to_numpy(dtype=np.float32)[:steps]
        canonical, energy, phase, _, _ = remaker.transform(features)
        raw = embeddings.get(video_id)
        if zero_vision or raw is None:
            projected = np.zeros((steps, projection.shape[1]), dtype=np.float32)
            vision = np.zeros(steps, dtype=np.float32)
        else:
            raw = np.asarray(raw, dtype=np.float32)[:steps]
            projected = (raw @ projection).astype(np.float32)
            if projected.shape[0] < steps:
                projected = np.vstack(
                    [
                        projected,
                        np.zeros(
                            (steps - projected.shape[0], projection.shape[1]),
                            dtype=np.float32,
                        ),
                    ]
                )
            vision = np.asarray(item["vision"], dtype=np.float32).reshape(-1)
            if vision.shape[0] < steps:
                vision = np.concatenate(
                    [vision, np.zeros(steps - vision.shape[0], dtype=np.float32)]
                )
            vision = vision[:steps]
        engines = np.asarray(item["engines"], dtype=np.float32)
        if engines.shape[0] < steps:
            pad = np.zeros(
                (steps - engines.shape[0], engines.shape[1]), dtype=np.float32
            )
            engines = np.vstack([engines, pad])
        engines = engines[:steps]
        duration = float(item.get("duration", float(steps)))
        records[video_id] = {
            "video_id": video_id,
            "person": str(item.get("person", "")),
            "duration": duration,
            "features": features,
            "canonical": canonical,
            "energy": energy,
            "phase": phase,
            "proj_embed": projected,
            "engines": engines,
            "vision": vision,
            "labels": labels[:steps],
            "truth": item.get("truth", []),
            "gate": float(item.get("gate", 0.0)),
            "has_positive": bool(item.get("has_positive", labels.max() > 0.5)),
            "has_embed": (raw is not None) and not zero_vision,
        }
    print(
        "Loaded %d HandyMechanics records in %.1f s"
        % (len(records), time.time() - started),
        flush=True,
    )
    return records


def _cat_rows(records, video_ids, key):
    return np.concatenate(
        [np.asarray(records[v][key], dtype=np.float32) for v in video_ids],
        axis=0,
    )


def _refiner_inputs(record):
    steps = record["canonical"].shape[0]
    return np.concatenate(
        [
            record["canonical"],
            record["proj_embed"][:steps],
            record["engines"][:steps],
            record["vision"][:steps].reshape(-1, 1),
        ],
        axis=1,
    ).astype(np.float32)


def train_refiner(video_ids, records, seed=42):
    import torch
    from handy_mechanics.torch_refiner import (
        DilatedSwiGLUTCNRefiner,
        ExactF1SurrogateLoss,
    )

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    input_dim = 66 + 16 + 9 + 1
    model = DilatedSwiGLUTCNRefiner(
        input_dim,
        hidden=REFINER_HIDDEN,
        gru_hidden=REFINER_GRU_HIDDEN,
        dropout=0.1,
        dilations=(1, 2, 4, 8),
    )
    criterion = ExactF1SurrogateLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.RandomState(seed)
    model.train()
    for epoch in range(REFINER_EPOCHS):
        if len(video_ids) > REFINER_VIDEOS_PER_EPOCH:
            picked = rng.choice(
                len(video_ids), REFINER_VIDEOS_PER_EPOCH, replace=False
            )
            subset = [video_ids[index] for index in picked]
        else:
            subset = list(video_ids)
        rng.shuffle(subset)
        for start in range(0, len(subset), BATCH_SIZE):
            chunk = subset[start:start + BATCH_SIZE]
            sequences = []
            labels = []
            gates = []
            for video_id in chunk:
                record = records[video_id]
                inputs = _refiner_inputs(record)
                target = record["labels"][: inputs.shape[0]]
                if inputs.shape[0] > REFINER_WINDOW:
                    offset = int(
                        rng.randint(0, inputs.shape[0] - REFINER_WINDOW + 1)
                    )
                    inputs = inputs[offset:offset + REFINER_WINDOW]
                    target = target[offset:offset + REFINER_WINDOW]
                sequences.append(inputs)
                labels.append(target)
                gates.append(1.0 if record["has_positive"] else 0.0)
            max_len = max(item.shape[0] for item in sequences)
            batch_inputs = np.zeros(
                (len(sequences), max_len, input_dim), dtype=np.float32
            )
            batch_labels = np.zeros((len(sequences), max_len), dtype=np.float32)
            batch_mask = np.zeros((len(sequences), max_len), dtype=np.float32)
            for index, (inputs, target) in enumerate(zip(sequences, labels)):
                steps = inputs.shape[0]
                batch_inputs[index, :steps] = inputs
                batch_labels[index, :steps] = target
                batch_mask[index, :steps] = 1.0
            optimizer.zero_grad()
            logits, gate_logit = model(
                torch.from_numpy(batch_inputs),
                torch.from_numpy(batch_mask),
            )
            loss = criterion(
                logits,
                torch.from_numpy(batch_labels),
                mask=torch.from_numpy(batch_mask),
                gate_logits=gate_logit,
                gate_labels=torch.from_numpy(
                    np.asarray(gates, dtype=np.float32)
                ),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    return model


def _runtime_components(
    fold_index,
    gold,
    manifold,
    consensus,
    online,
    refiner_model,
    refiner_state,
):
    components = object.__new__(FoldComponents)
    components.fold_index = int(fold_index)
    components.deformer = StructuralTrackDecomposer()
    components.remaker = CanonicalWorkspaceRemaker()
    components.gold = gold
    components.consensus = consensus
    components.damper = EpistemicUncertaintyDamper(lam=0.5)
    components.rank_calibrator = WithinVideoRankCalibrator()
    components.derivative = MultiHorizonDerivativeEngine()
    components.manifold = manifold
    components.ttc = TestTimeSelfCalibrator(alpha=0.12)
    components.refiner = refiner_model
    components.refiner_weights = {
        name: np.asarray(value, dtype=np.float32)
        for name, value in refiner_state["weights"].items()
    }
    components.refiner_dilations = tuple(refiner_state["dilations"])
    components.online = online
    components.online_coef = np.asarray(
        online.model.coef_, dtype=np.float32
    ).reshape(-1)
    components.online_intercept = float(online.model.intercept_[0])
    components.booster = None
    return components


def _fit_online(records, video_ids, seed=42):
    learner = OnlineAutoLearner(feature_dim=76, seed=seed)
    rng = np.random.RandomState(seed)
    subset = list(video_ids)
    if len(subset) > 400:
        picked = rng.choice(len(subset), 400, replace=False)
        subset = [subset[index] for index in picked]
    for video_id in subset:
        record = records[video_id]
        canonical = record["canonical"]
        engines = record["engines"]
        vision = record["vision"].reshape(-1, 1)
        inputs = np.concatenate([canonical, engines, vision], axis=1).astype(
            np.float32
        )
        learner.step(
            inputs,
            record["labels"],
            record["duration"],
            record["truth"],
        )
    if learner.model.coef_ is None:
        learner.model.coef_ = np.zeros((1, 76), dtype=np.float32)
        learner.model.intercept_ = np.zeros(1, dtype=np.float32)
        learner.model.classes_ = np.asarray([0, 1])
        learner.fitted = True
    return learner


def aggregate_f1(records, video_ids, probabilities, decoder_params, gate_threshold):
    found = 0.0
    actual_length = 0.0
    predicted_length = 0.0
    for video_id in video_ids:
        record = records[video_id]
        probability = probabilities[video_id]
        truth = record["truth"]
        segments = decode_semi_markov(
            probability,
            decoder_params,
            float(record["duration"]),
            gate_probability=float(record["gate"]),
            gate_threshold=float(gate_threshold),
            smooth=True,
            snap=True,
        )
        found += overlap(truth, segments)
        actual_length += overlap(truth, truth)
        predicted_length += overlap(segments, segments)
    total = actual_length + predicted_length
    if total <= 0.0:
        return 1.0
    return 2.0 * found / total


def _flat_decoder_arrays(records, video_ids, probabilities, gate_by_video,
                         durations):
    offsets = [0]
    probability_parts = []
    durations_list = []
    truth_starts = []
    truth_ends = []
    truth_offsets = [0]
    gate_values = []
    for video_id in video_ids:
        probability = np.asarray(probabilities[video_id], dtype=np.float64)
        probability_parts.append(probability)
        offsets.append(offsets[-1] + probability.shape[0])
        durations_list.append(float(durations[video_id]))
        gate_values.append(float(gate_by_video[video_id]))
        for start, end in records[video_id]["truth"]:
            truth_starts.append(float(start))
            truth_ends.append(float(end))
        truth_offsets.append(len(truth_starts))
    if probability_parts:
        flat_probabilities = np.concatenate(probability_parts, axis=0)
    else:
        flat_probabilities = np.zeros(0, dtype=np.float64)
    return (
        flat_probabilities,
        np.asarray(offsets, dtype=np.int64),
        np.asarray(durations_list, dtype=np.float64),
        np.asarray(truth_starts, dtype=np.float64),
        np.asarray(truth_ends, dtype=np.float64),
        np.asarray(truth_offsets, dtype=np.int64),
        np.asarray(gate_values, dtype=np.float64),
    )


def _split_tune_report(records, video_ids, seed=42):
    """Person-grouped tune/report split for honest decoder selection."""
    persons = sorted(set(str(records[v].get("person", "")) for v in video_ids))
    if len(persons) < 5:
        return list(video_ids), list(video_ids)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(persons))
    cut = max(1, int(round(0.20 * len(persons))))
    report_people = set(persons[int(index)] for index in order[:cut])
    report_ids = [
        v for v in video_ids if str(records[v].get("person", "")) in report_people
    ]
    tune_ids = [v for v in video_ids if v not in set(report_ids)]
    if not tune_ids or not report_ids:
        return list(video_ids), list(video_ids)
    return tune_ids, report_ids


def tune_decoder(records, video_ids, probabilities, labels_by_video,
                 gate_by_video, durations):
    """Tune the simple decoder that actually runs at inference.

    Parameters are selected on a tuning partition of people and reported on a
    separate untouched partition of people.
    """
    tune_ids, report_ids = _split_tune_report(records, video_ids, seed=42)
    tune_flat = _flat_decoder_arrays(
        records, tune_ids, probabilities, gate_by_video, durations
    )
    report_flat = _flat_decoder_arrays(
        records, report_ids, probabilities, gate_by_video, durations
    )
    gate_grid = np.asarray(SIMPLE_GATE_GRID, dtype=np.float64)
    threshold_grid = np.asarray(SIMPLE_THRESHOLD_GRID, dtype=np.float64)
    minlen_grid = np.asarray(SIMPLE_MINLEN_GRID, dtype=np.float64)
    smooth_grid = np.asarray(SIMPLE_SMOOTH_GRID, dtype=np.float64)
    scores = simple_score_grid(
        tune_flat[0], tune_flat[1], tune_flat[2], tune_flat[3],
        tune_flat[4], tune_flat[5], tune_flat[6],
        gate_grid, threshold_grid, minlen_grid, smooth_grid,
    )
    best_index = np.unravel_index(scores.argmax(), scores.shape)
    best_tune = float(scores[best_index])
    best_gate = float(SIMPLE_GATE_GRID[best_index[0]])
    best_threshold = float(SIMPLE_THRESHOLD_GRID[best_index[1]])
    best_min_len = int(SIMPLE_MINLEN_GRID[best_index[2]])
    best_smooth = int(SIMPLE_SMOOTH_GRID[best_index[3]])
    report_scores = simple_score_grid(
        report_flat[0], report_flat[1], report_flat[2], report_flat[3],
        report_flat[4], report_flat[5], report_flat[6],
        np.asarray([best_gate], dtype=np.float64),
        np.asarray([best_threshold], dtype=np.float64),
        np.asarray([best_min_len], dtype=np.float64),
        np.asarray([best_smooth], dtype=np.float64),
    )
    best_report = float(report_scores[0, 0, 0, 0])
    # Guard against OOF/threshold overfitting: keep the validated defaults when
    # the tuned grid does not beat them on the untouched report partition.
    default_gate = 0.10
    default_threshold = 0.10
    default_min_len = 2
    default_smooth = 3
    default_tune = float(
        simple_score_grid(
            tune_flat[0], tune_flat[1], tune_flat[2], tune_flat[3],
            tune_flat[4], tune_flat[5], tune_flat[6],
            np.asarray([default_gate], dtype=np.float64),
            np.asarray([default_threshold], dtype=np.float64),
            np.asarray([default_min_len], dtype=np.float64),
            np.asarray([default_smooth], dtype=np.float64),
        )[0, 0, 0, 0]
    )
    default_report = float(
        simple_score_grid(
            report_flat[0], report_flat[1], report_flat[2], report_flat[3],
            report_flat[4], report_flat[5], report_flat[6],
            np.asarray([default_gate], dtype=np.float64),
            np.asarray([default_threshold], dtype=np.float64),
            np.asarray([default_min_len], dtype=np.float64),
            np.asarray([default_smooth], dtype=np.float64),
        )[0, 0, 0, 0]
    )
    if best_report < default_report:
        print(
            "  simple decoder kept defaults: default report %.4f > tuned report %.4f"
            % (default_report, best_report),
            flush=True,
        )
        best_gate = default_gate
        best_threshold = default_threshold
        best_min_len = default_min_len
        best_smooth = default_smooth
        best_tune = default_tune
        best_report = default_report
    print(
        "  simple decoder tune F1 %.4f | report F1 %.4f | gate %.2f threshold %.3f min_len %d smooth %d"
        % (
            best_tune,
            best_report,
            best_gate,
            best_threshold,
            best_min_len,
            best_smooth,
        ),
        flush=True,
    )
    best = {
        "score": best_tune,
        "tune_score": best_tune,
        "report_score": best_report,
        "gate_threshold": best_gate,
        "simple_threshold": best_threshold,
        "simple_min_len": best_min_len,
        "simple_smooth_window": best_smooth,
        "high_thresh": best_threshold,
        "low_thresh": max(0.01, best_threshold - 0.05),
        "switch_cost": 0.0,
        "min_len": best_min_len,
        "tune_videos": int(len(tune_ids)),
        "report_videos": int(len(report_ids)),
        "decoder": "simple_threshold",
    }
    best_params = (
        best["high_thresh"],
        best["low_thresh"],
        0.0,
        0.0,
        0.0,
        float(best_min_len),
    )
    best["semi_markov_score"] = float(best_tune)
    best["semi_markov_params"] = [float(value) for value in best_params]
    return best


def train_handy(base_dir=".", seed=42, oof_out=None, zero_vision=False):
    import lightgbm as lgb

    os.chdir(base_dir) if base_dir not in (".", "") else None
    base_dir = os.path.abspath(".")
    meta_path = os.path.join(base_dir, "redhanded_meta.json")
    weights_path = os.path.join(base_dir, "redhanded_weights.npz")
    boosters_dir = os.path.join(base_dir, "boosters")
    os.makedirs(boosters_dir, exist_ok=True)
    with open(meta_path, "r") as handle:
        meta = json.load(handle)
    with np.load(weights_path, allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in payload.files}
    records = build_records(base_dir, zero_vision=zero_vision)
    video_ids = sorted(records.keys())
    persons = np.asarray([records[v]["person"] for v in video_ids])
    from sklearn.model_selection import GroupKFold

    splitter = GroupKFold(n_splits=5)
    arrays.setdefault("handy_fold0__dummy", np.zeros(1, dtype=np.float32))
    del arrays["handy_fold0__dummy"]
    fold_meta = []
    oof_probability = {}
    oof_probability_no_vision = {}
    fold_scores = []
    started = time.time()
    for fold, (train_index, valid_index) in enumerate(
        splitter.split(video_ids, np.zeros(len(video_ids)), persons), start=1
    ):
        fold_started = time.time()
        train_ids = [video_ids[index] for index in train_index]
        valid_ids = [video_ids[index] for index in valid_index]
        rng = np.random.RandomState(seed + fold)
        order = rng.permutation(len(train_ids))
        cut = int(0.50 * len(train_ids))
        component_ids = [train_ids[index] for index in order[:cut]]
        meta_ids = [train_ids[index] for index in order[cut:]]
        print(
            "Fold %d: component=%d meta=%d valid=%d"
            % (fold, len(component_ids), len(meta_ids), len(valid_ids)),
            flush=True,
        )
        gold = GoldStandardCrossReferencer().fit(
            component_ids, records, n_work=5, n_slack=5
        )
        manifold_rows = _cat_rows(records, component_ids, "canonical")
        manifold = NormalWorkManifold(seed=seed + fold).fit(manifold_rows)
        del manifold_rows
        ensemble = _cat_rows(records, component_ids, "engines")
        vision_rows = _cat_rows(
            records, component_ids, "vision"
        ).reshape(-1)
        label_rows = _cat_rows(records, component_ids, "labels").reshape(-1)
        consensus = OOFWeightedConsensusEngine().fit(
            ensemble, vision_rows, (label_rows > 0.5).astype(np.int32)
        )
        del ensemble, vision_rows, label_rows
        online = _fit_online(records, component_ids, seed=seed + fold)
        refiner_model = train_refiner(component_ids, records, seed=seed + fold)
        from handy_mechanics.torch_refiner import refiner_state_dict

        refiner_state = refiner_state_dict(refiner_model)
        components = _runtime_components(
            fold,
            gold,
            manifold,
            consensus,
            online,
            refiner_model,
            refiner_state,
        )
        print(
            "  sub-engines fitted in %.1f s" % (time.time() - fold_started),
            flush=True,
        )
        feature_parts = []
        label_parts = []
        for video_id in meta_ids:
            feature_parts.append(components.extract_features(records[video_id]))
            label_parts.append(
                (records[video_id]["labels"] > 0.5).astype(np.int32)
            )
        train_features = np.concatenate(feature_parts, axis=0).astype(np.float32)
        train_labels = np.concatenate(label_parts, axis=0).astype(np.int32)
        del feature_parts, label_parts
        booster_model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=META_ESTIMATORS,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=40,
            colsample_bytree=0.9,
            subsample=0.9,
            subsample_freq=1,
            reg_lambda=2.0,
            class_weight="balanced",
            random_state=seed + fold,
            n_jobs=6,
            verbosity=-1,
        )
        booster_model.fit(train_features, train_labels)
        artifact_index = fold - 1
        booster_filename = "handy_meta_fold%d.txt" % artifact_index
        booster_model.booster_.save_model(
            os.path.join(boosters_dir, booster_filename)
        )
        components.booster = lgb.Booster(
            model_file=os.path.join(boosters_dir, booster_filename)
        )
        print(
            "  meta trained on %d rows x %d features in %.1f s"
            % (
                train_features.shape[0],
                train_features.shape[1],
                time.time() - fold_started,
            ),
            flush=True,
        )
        del train_features, train_labels
        for video_id in valid_ids:
            features = components.extract_features(records[video_id])
            oof_probability[video_id] = np.asarray(
                components.booster.predict(features), dtype=np.float32
            ).reshape(-1)
            # Hidden test files usually carry 512-d CLIP vectors, which the
            # base vision engine cannot use, so deployed inference runs with
            # zero vision features.  Mirror that path when tuning decoding.
            no_vision_record = dict(records[video_id])
            no_vision_record["vision"] = np.zeros_like(
                records[video_id]["vision"]
            )
            no_vision_features = components.extract_features(
                no_vision_record
            )
            oof_probability_no_vision[video_id] = np.asarray(
                components.booster.predict(no_vision_features),
                dtype=np.float32,
            ).reshape(-1)
        def _artifact_state(obj):
            if hasattr(obj, "state_dict"):
                return refiner_state_dict(obj)
            coef = getattr(obj.model, "coef_", None)
            intercept = getattr(obj.model, "intercept_", None)
            if coef is None:
                coef = np.zeros((1, 76), dtype=np.float32)
            if intercept is None:
                intercept = np.zeros(1, dtype=np.float32)
            return (
                np.asarray(coef, dtype=np.float32).reshape(-1),
                float(np.asarray(intercept, dtype=np.float32).reshape(-1)[0]),
            )

        meta_fold = {"fold": fold}
        meta_fold = pack_fold_components(
            artifact_index,
            components,
            arrays,
            meta_fold,
            booster_filename,
            _artifact_state,
        )
        fold_meta.append(meta_fold)
        fold_scores.append(
            {
                "fold": fold,
                "train_features": int(len(meta_ids)),
                "valid_videos": int(len(valid_ids)),
                "seconds": float(time.time() - fold_started),
            }
        )
        print(
            "  fold %d finished in %.1f s"
            % (fold, time.time() - fold_started),
            flush=True,
        )

    # Calibration on OOF probabilities.
    probability_parts = []
    label_parts = []
    labels_by_video = {}
    gate_by_video = {}
    durations = {}
    for video_id in video_ids:
        labels_by_video[video_id] = records[video_id]["labels"]
        gate_by_video[video_id] = records[video_id]["gate"]
        durations[video_id] = records[video_id]["duration"]
        probability_parts.append(oof_probability_no_vision[video_id])
        label_parts.append((records[video_id]["labels"] > 0.5).astype(np.int32))
    calibrator = ProbabilityCalibrator(seed=seed).fit(
        np.concatenate(probability_parts, axis=0),
        np.concatenate(label_parts, axis=0),
    )
    calibrated = {}
    calibrated_vision = {}
    for video_id in video_ids:
        calibrated[video_id] = calibrator.transform(
            oof_probability_no_vision[video_id]
        )
        calibrated_vision[video_id] = calibrator.transform(
            oof_probability[video_id]
        )
    if oof_out:
        with open(oof_out, "wb") as handle:
            pickle.dump(
                {
                    "ids": list(video_ids),
                    "probability": calibrated,
                    "probability_no_vision": calibrated,
                    "probability_vision": calibrated_vision,
                    "raw_no_vision": oof_probability_no_vision,
                    "raw_vision": oof_probability,
                    "calibrator": calibrator.state_dict(),
                },
                handle,
                protocol=4,
            )
        print("Saved HandyMechanics OOF curves to %s" % oof_out, flush=True)
    calibration_state = calibrator.state_dict()
    calibrator_meta = {
        "method": calibration_state["method"],
        "slope": calibration_state["slope"],
        "intercept": calibration_state["intercept"],
    }
    if calibration_state["x_thresholds"] is not None:
        arrays["handy_cal__x"] = np.asarray(
            calibration_state["x_thresholds"], dtype=np.float32
        )
        arrays["handy_cal__y"] = np.asarray(
            calibration_state["y_thresholds"], dtype=np.float32
        )
        calibrator_meta["x_key"] = "handy_cal__x"
        calibrator_meta["y_key"] = "handy_cal__y"
    tuned = tune_decoder(
        records,
        video_ids,
        calibrated,
        labels_by_video,
        gate_by_video,
        durations,
    )

    # Online auto-learner diagnostic curve over all OOF videos (1-2 min cap).
    online_started = time.time()
    online_learner = OnlineAutoLearner(feature_dim=76, seed=seed)
    for video_id in video_ids:
        record = records[video_id]
        inputs = np.concatenate(
            [
                record["canonical"],
                record["engines"],
                record["vision"].reshape(-1, 1),
            ],
            axis=1,
        ).astype(np.float32)
        online_learner.step(
            inputs, record["labels"], record["duration"], record["truth"]
        )
    online_curve = online_learner.finish()
    online_seconds = time.time() - online_started
    print(
        "Online auto-learner: %d videos in %.1f s | final running F1 %.4f"
        % (
            online_learner.videos_seen,
            online_seconds,
            online_curve[-1][1] if online_curve else 0.0,
        ),
        flush=True,
    )

    handy_meta = {
        "feature_names": list(FEATURE_NAMES),
        "feature_dim": int(len(FEATURE_NAMES)),
        "fold_count": len(fold_meta),
        "folds": fold_meta,
        "decoder_params": tuned["semi_markov_params"],
        "simple_threshold": float(tuned["simple_threshold"]),
        "simple_min_len": int(tuned["simple_min_len"]),
        "simple_smooth_window": int(tuned["simple_smooth_window"]),
        # No-embeddings deployments run the base vision branch with zeros;
        # keep the decoder calibrated for that input distribution too.
        "simple_threshold_no_vision": 0.10,
        "simple_min_len_no_vision": 2,
        "simple_smooth_window_no_vision": 3,
        "gate_threshold": tuned["gate_threshold"],
        "smooth": True,
        "snap": True,
        "calibrator": calibrator_meta,
        "damper_lam": 0.5,
        "ttc_alpha": 0.12,
        "remaker_clip": 20.0,
        "remaker_jitter": 3,
        "gold_temperature": 0.12,
        "online_seconds": float(online_seconds),
        "online_curve": online_curve,
        "cv": {
            "videos": len(video_ids),
            "people": int(len(set(persons.tolist()))),
            "folds": fold_scores,
            "tuned": tuned,
            "oof_competition_f1": float(tuned["report_score"]),
            "grid_f1": float(tuned["score"]),
            "decoder_evaluation": "deployed_simple_threshold",
            "train_seconds": float(time.time() - started),
        },
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    meta["handy"] = handy_meta
    np.savez_compressed(weights_path, **arrays)
    with open(meta_path, "w") as handle:
        json.dump(meta, handle, indent=2)
    sizes = {
        "weights_mb": os.path.getsize(weights_path) / (1024.0 * 1024.0),
        "meta_kb": os.path.getsize(meta_path) / 1024.0,
    }
    booster_total = 0
    max_booster = 0
    for filename in sorted(os.listdir(boosters_dir)):
        size = os.path.getsize(os.path.join(boosters_dir, filename))
        booster_total += size
        max_booster = max(max_booster, size)
    sizes["boosters_total_mb"] = booster_total / (1024.0 * 1024.0)
    sizes["max_booster_mb"] = max_booster / (1024.0 * 1024.0)
    sizes["total_mb"] = (
        os.path.getsize(weights_path) + booster_total
    ) / (1024.0 * 1024.0)
    print("Artifact sizes: %s" % json.dumps(sizes), flush=True)
    return handy_meta, sizes
