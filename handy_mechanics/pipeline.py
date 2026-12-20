"""Deployment pipeline for the HandyMechanics 20 sub-engines.

All sub-engines run with NumPy and native boosters.  Torch is not imported.
"""

import json
import os

import numpy as np

from handy_mechanics.decoding import ProbabilityCalibrator, decode_semi_markov
from handy_mechanics.deconstructor import (
    CanonicalWorkspaceRemaker,
    StructuralTrackDecomposer,
)
from handy_mechanics.gold_crossref import GoldStandardCrossReferencer
from handy_mechanics.kinematics import (
    EpistemicUncertaintyDamper,
    MultiHorizonDerivativeEngine,
    OOFWeightedConsensusEngine,
    WithinVideoRankCalibrator,
)
from handy_mechanics.manifold import NormalWorkManifold
from handy_mechanics.neural_refiner import numpy_refiner_forward
from handy_mechanics.online_learner import TestTimeSelfCalibrator

FEATURE_NAMES = (
    ["engine_%d" % index for index in range(9)]
    + ["vision", "base_meta"]
    + ["consensus", "vision_calibrated", "tab_consensus"]
    + [
        "uncertainty_std",
        "uncertainty_spread",
        "uncertainty_damped",
        "uncertainty_std_roll7",
        "uncertainty_spread_roll7",
        "uncertainty_damped_clip",
    ]
    + ["rank_engine_%d" % index for index in range(9)]
    + ["rank_vision", "rank_consensus"]
    + ["z_engine_%d" % index for index in range(9)]
    + ["z_vision", "z_consensus"]
    + ["derivative_%d" % index for index in range(10)]
    + [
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
    + ["manifold_dist", "manifold_recon", "manifold_score"]
    + ["track_%d" % index for index in range(16)]
    + ["canonical_energy", "canonical_phase"]
    + ["ttc_probability", "online_probability"]
    + ["refiner_frame", "refiner_gate"]
)

FOLD_COUNT = 5


def _sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))).astype(
        np.float32
    )


def _sanitize(name):
    return name.replace(".", "__").replace("/", "__")


class FoldComponents:
    """One fold's fitted HandyMechanics sub-engines."""

    def __init__(self, fold_index, weights, meta):
        self.fold_index = int(fold_index)
        self.weights = weights
        self.meta = meta
        prefix = "handy_fold%d__" % self.fold_index

        # Sub-engines 1-4: deconstructor + canonical remaker.
        self.deformer = StructuralTrackDecomposer()
        self.remaker = CanonicalWorkspaceRemaker(
            clip=float(meta.get("remaker_clip", 20.0)),
            jitter=int(meta.get("remaker_jitter", 3)),
        )

        # Sub-engines 5-8: 10-gold-standard cross-referencer.
        gold_labels = np.asarray(weights[prefix + "gold__labels"], dtype=np.int32)
        canonical = np.asarray(weights[prefix + "gold__canonical"])
        projected = np.asarray(weights[prefix + "gold__proj"])
        windows = np.asarray(weights[prefix + "gold__windows"])
        templates = []
        gold_ids = meta.get("gold_video_ids", [])
        for index in range(gold_labels.shape[0]):
            templates.append(
                {
                    "video_id": str(
                        gold_ids[index] if index < len(gold_ids) else index
                    ),
                    "label": int(gold_labels[index]),
                    "canonical": canonical[index],
                    "proj_embed": projected[index],
                    "windows": windows[index],
                }
            )
        state = {
            "temperature": float(meta.get("gold_temperature", 0.12)),
            "labels": gold_labels,
            "templates": templates,
        }
        self.gold = GoldStandardCrossReferencer.from_state_dict(state)

        # Sub-engines 9-12: kinematics.
        self.consensus = OOFWeightedConsensusEngine.from_state_dict(
            {
                "tab_weights": np.asarray(
                    weights[prefix + "consensus__tab_weights"], dtype=np.float64
                ),
                "vision_weight": float(
                    weights[prefix + "consensus__vision_weight"].reshape(-1)[0]
                ),
                "vision_slope": float(
                    weights[prefix + "consensus__vision_slope"].reshape(-1)[0]
                ),
                "vision_intercept": float(
                    weights[prefix + "consensus__vision_intercept"].reshape(-1)[0]
                ),
            }
        )
        self.damper = EpistemicUncertaintyDamper(
            lam=float(meta.get("damper_lam", 0.5))
        )
        self.rank_calibrator = WithinVideoRankCalibrator()
        self.derivative = MultiHorizonDerivativeEngine()

        # Sub-engines 13-14: normal-work manifold.
        manifold_state = {
            "center": np.asarray(weights[prefix + "manifold__center"]),
            "scale": np.asarray(weights[prefix + "manifold__scale"]),
            "prototypes": np.asarray(weights[prefix + "manifold__prototypes"]),
            "dist_scale": float(
                weights[prefix + "manifold__dist_scale"].reshape(-1)[0]
            ),
            "recon_scale": float(
                weights[prefix + "manifold__recon_scale"].reshape(-1)[0]
            ),
            "hidden": int(meta.get("manifold_hidden", 64)),
            "bottleneck": int(meta.get("manifold_bottleneck", 8)),
            "input_dim": int(
                weights[prefix + "manifold__center"].shape[0]
            ),
            "ae_mean": np.asarray(weights[prefix + "manifold__ae_mean"]),
            "ae_components": np.asarray(
                weights[prefix + "manifold__ae_components"]
            ),
        }
        self.manifold = NormalWorkManifold.from_state_dict(manifold_state)

        # Sub-engines 15-16: pure NumPy refiner.
        weight_map = meta.get("refiner_weight_keys", {})
        self.refiner_weights = {
            name: np.asarray(weights[key], dtype=np.float32)
            for name, key in weight_map.items()
        }
        self.refiner_dilations = tuple(
            int(value) for value in meta.get("refiner_dilations", (1, 2, 4, 8))
        )
        self.online_coef = np.asarray(
            weights[prefix + "online__coef"], dtype=np.float32
        )
        self.online_intercept = float(
            weights[prefix + "online__intercept"].reshape(-1)[0]
        )

        # Sub-engine 18: test-time self-calibrator.
        self.ttc = TestTimeSelfCalibrator(alpha=float(meta.get("ttc_alpha", 0.12)))

        self.meta_weight = float(meta.get("meta_weight", 1.0))
        self.booster = None

    def attach_booster(self, booster):
        self.booster = booster
        return self

    def extract_features(self, record):
        features = np.asarray(record["features"], dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        steps = features.shape[0]
        if steps == 0:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        if record.get("canonical") is not None:
            canonical = np.asarray(record["canonical"], dtype=np.float32)[:steps]
            energy = np.asarray(record["energy"], dtype=np.float32)[:steps]
            phase = np.asarray(record["phase"], dtype=np.float32)[:steps]
        else:
            canonical, energy, phase, _, _ = self.remaker.transform(features)
        projected = np.asarray(record["proj_embed"], dtype=np.float32)
        if projected.ndim == 1:
            projected = projected.reshape(1, -1)
        if projected.shape[0] < steps:
            pad = np.zeros(
                (steps - projected.shape[0], projected.shape[1]),
                dtype=np.float32,
            )
            projected = np.vstack([projected, pad])
        projected = projected[:steps]
        engines = np.asarray(record["engines"], dtype=np.float32)
        if engines.ndim == 1:
            engines = engines.reshape(1, -1)
        if engines.shape[0] < steps:
            pad = np.zeros(
                (steps - engines.shape[0], engines.shape[1]),
                dtype=np.float32,
            )
            engines = np.vstack([engines, pad])
        engines = engines[:steps]
        vision = np.asarray(record["vision"], dtype=np.float32).reshape(-1)
        if vision.shape[0] < steps:
            vision = np.concatenate(
                [vision, np.zeros(steps - vision.shape[0], dtype=np.float32)]
            )
        vision = vision[:steps]
        base_meta = np.asarray(record["base_meta"], dtype=np.float32).reshape(-1)
        if base_meta.shape[0] < steps:
            base_meta = np.concatenate(
                [
                    base_meta,
                    np.zeros(steps - base_meta.shape[0], dtype=np.float32),
                ]
            )
        base_meta = base_meta[:steps]

        descriptor_record = {
            "canonical": canonical,
            "proj_embed": projected,
            "vision": vision,
            "engines": engines,
        }
        crossref = self.gold.transform(descriptor_record)
        consensus_output = self.consensus.transform(engines, vision)
        consensus_prob = consensus_output["consensus"]
        uncertainty = self.damper.transform(engines, vision, consensus_prob)
        ranks = self.rank_calibrator.transform(engines, vision)
        derivatives = self.derivative.transform(
            base_meta if base_meta.size else consensus_prob
        )
        manifold = self.manifold.transform(canonical)
        tracks = self.deformer.decompose(
            features, np.concatenate([engines, vision.reshape(-1, 1)], axis=1)
        )
        track_summary = self.deformer.summary_features(tracks)
        summary_block = np.tile(
            track_summary.reshape(1, -1), (steps, 1)
        ).astype(np.float32)
        ttc_probability = self.ttc.transform(base_meta, crossref)
        online_input = np.concatenate(
            [canonical, engines, vision.reshape(-1, 1)], axis=1
        ).astype(np.float32)
        online_probability = _sigmoid(
            online_input @ self.online_coef + self.online_intercept
        )
        refiner_input = np.concatenate(
            [
                canonical,
                projected,
                engines,
                vision.reshape(-1, 1),
                base_meta.reshape(-1, 1),
            ],
            axis=1,
        ).astype(np.float32)
        frame_probability, gate_probability = numpy_refiner_forward(
            self.refiner_weights,
            refiner_input,
            dilations=self.refiner_dilations,
        )
        if frame_probability.shape[0] < steps:
            frame_probability = np.concatenate(
                [
                    frame_probability,
                    np.zeros(
                        steps - frame_probability.shape[0], dtype=np.float32
                    ),
                ]
            )
        frame_probability = frame_probability[:steps]
        blocks = [
            engines,
            vision.reshape(-1, 1),
            base_meta.reshape(-1, 1),
            consensus_output["consensus"].reshape(-1, 1),
            consensus_output["vision_calibrated"].reshape(-1, 1),
            consensus_output["tab_consensus"].reshape(-1, 1),
            uncertainty,
            ranks,
            derivatives,
            crossref,
            manifold,
            summary_block,
            energy.reshape(-1, 1),
            phase.reshape(-1, 1),
            ttc_probability.reshape(-1, 1),
            online_probability.reshape(-1, 1),
            frame_probability.reshape(-1, 1),
            np.full((steps, 1), float(gate_probability), dtype=np.float32),
        ]
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def probability(self, record):
        features = self.extract_features(record)
        if features.shape[0] == 0 or self.booster is None:
            return np.zeros(features.shape[0], dtype=np.float32)
        return np.asarray(
            self.booster.predict(features), dtype=np.float32
        ).reshape(-1)


class HandyMechanicsPipeline:
    """Loads all five fold pipelines and decodes slacking intervals."""

    def __init__(self, base_dir):
        self.base_dir = base_dir
        self.weights_path = os.path.join(base_dir, "redhanded_weights.npz")
        self.meta_path = os.path.join(base_dir, "redhanded_meta.json")
        self.boosters_dir = os.path.join(base_dir, "boosters")
        with open(self.meta_path, "r") as handle:
            self.meta = json.load(handle)
        with np.load(self.weights_path, allow_pickle=False) as payload:
            self.weights = {key: payload[key] for key in payload.files}
        self.handy = self.meta.get("handy", {})
        self.fold_count = int(self.handy.get("fold_count", FOLD_COUNT))
        self.folds = []
        self._load_folds()
        self.calibrator = self._load_calibrator()
        self.decoder_params = tuple(
            float(value) for value in self.handy["decoder_params"]
        )
        self.gate_threshold = float(self.handy.get("gate_threshold", 0.0))
        self.smooth = bool(self.handy.get("smooth", True))
        self.snap = bool(self.handy.get("snap", True))
        self.expected_feature_dim = int(
            self.handy.get("feature_dim", len(FEATURE_NAMES))
        )

    def _load_folds(self):
        import lightgbm as lgb

        fold_meta = self.handy.get("folds", [])
        for index in range(self.fold_count):
            meta = fold_meta[index] if index < len(fold_meta) else {}
            prefix = "handy_fold%d__" % index
            merged = dict(meta)
            merged.setdefault(
                "refiner_weight_keys",
                {
                    key[len(prefix + "refiner__"):].replace("__", ".")
                    .replace("blocks_", "blocks.")
                    for key in self.weights
                    if key.startswith(prefix + "refiner__")
                },
            )
            # Rebuild the exact name -> npz key mapping from stored metadata.
            if "refiner_weight_keys" in meta:
                merged["refiner_weight_keys"] = meta["refiner_weight_keys"]
            components = FoldComponents(index, self.weights, merged)
            booster_path = os.path.join(
                self.boosters_dir, "handy_meta_fold%d.txt" % index
            )
            booster = lgb.Booster(model_file=booster_path)
            components.attach_booster(booster)
            self.folds.append(components)

    def _load_calibrator(self):
        state = self.handy.get("calibrator", {})
        loaded = {
            "method": state.get("method", "platt"),
            "slope": state.get("slope", 1.0),
            "intercept": state.get("intercept", 0.0),
            "x_thresholds": None,
            "y_thresholds": None,
        }
        x_key = state.get("x_key")
        y_key = state.get("y_key")
        if x_key and x_key in self.weights:
            loaded["x_thresholds"] = self.weights[x_key]
            loaded["y_thresholds"] = self.weights[y_key]
        return ProbabilityCalibrator.from_state_dict(loaded)

    def predict_probability(self, record):
        """Mean calibrated probability across the five fold pipelines."""
        probabilities = []
        for components in self.folds:
            probabilities.append(components.probability(record))
        if not probabilities:
            return np.zeros(
                len(record.get("features", [])), dtype=np.float32
            )
        stacked = np.stack(probabilities, axis=0)
        probability = stacked.mean(axis=0).astype(np.float32)
        return self.calibrator.transform(probability)

    def predict(self, record, gate_probability=None):
        duration = float(record.get("duration", 0.0))
        if duration <= 0 and len(record.get("features", [])) > 0:
            duration = float(len(record["features"]))
        if (
            gate_probability is not None
            and float(gate_probability) < self.gate_threshold
        ):
            return [], np.zeros(0, dtype=np.float32)
        probability = self.predict_probability(record)
        segments = decode_semi_markov(
            probability,
            self.decoder_params,
            duration,
            gate_probability=gate_probability,
            gate_threshold=self.gate_threshold,
            smooth=self.smooth,
            snap=self.snap,
        )
        return segments, probability


def pack_fold_components(fold_index, components, arrays, meta_fold,
                         booster_filename, state_fn):
    """Serialize one fold's fitted components into npz arrays + metadata."""
    prefix = "handy_fold%d__" % fold_index
    gold = components.gold
    labels = np.asarray(gold.labels, dtype=np.int32)
    canonical = []
    projected = []
    windows = []
    gold_ids = []
    for item in gold.templates:
        canonical.append(np.asarray(item["canonical"], dtype=np.float16))
        projected.append(np.asarray(item["proj_embed"], dtype=np.float16))
        windows.append(np.asarray(item["windows"], dtype=np.float16))
        gold_ids.append(str(item["video_id"]))
    arrays[prefix + "gold__labels"] = labels
    arrays[prefix + "gold__canonical"] = np.stack(canonical, axis=0)
    arrays[prefix + "gold__proj"] = np.stack(projected, axis=0)
    arrays[prefix + "gold__windows"] = np.stack(windows, axis=0)
    meta_fold["gold_video_ids"] = gold_ids
    meta_fold["gold_temperature"] = float(gold.temperature)

    consensus = components.consensus.state_dict()
    arrays[prefix + "consensus__tab_weights"] = np.asarray(
        consensus["tab_weights"], dtype=np.float64
    )
    arrays[prefix + "consensus__vision_weight"] = np.asarray(
        [consensus["vision_weight"]], dtype=np.float64
    )
    arrays[prefix + "consensus__vision_slope"] = np.asarray(
        [consensus["vision_slope"]], dtype=np.float64
    )
    arrays[prefix + "consensus__vision_intercept"] = np.asarray(
        [consensus["vision_intercept"]], dtype=np.float64
    )

    manifold = components.manifold.state_dict()
    for key in (
        "center",
        "scale",
        "prototypes",
        "dist_scale",
        "recon_scale",
        "ae_mean",
        "ae_components",
    ):
        arrays[prefix + "manifold__" + key] = np.asarray(
            manifold[key], dtype=np.float32
        )
    meta_fold["manifold_hidden"] = int(manifold["hidden"])
    meta_fold["manifold_bottleneck"] = int(manifold["bottleneck"])

    refiner_state = state_fn(components.refiner)
    weight_keys = {}
    for name, value in refiner_state["weights"].items():
        key = prefix + "refiner__" + _sanitize(name)
        arrays[key] = np.asarray(value, dtype=np.float32)
        weight_keys[name] = key
    meta_fold["refiner_weight_keys"] = weight_keys
    meta_fold["refiner_dilations"] = [
        int(value) for value in refiner_state.get("dilations", (1, 2, 4, 8))
    ]
    meta_fold["refiner_hidden"] = int(refiner_state.get("hidden", 0))
    meta_fold["refiner_gru_hidden"] = int(refiner_state.get("gru_hidden", 0))

    coef, intercept = state_fn(components.online)
    arrays[prefix + "online__coef"] = np.asarray(coef, dtype=np.float32)
    arrays[prefix + "online__intercept"] = np.asarray(
        [intercept], dtype=np.float32
    )
    meta_fold["booster"] = booster_filename
    return meta_fold
