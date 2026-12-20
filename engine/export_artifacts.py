"""Export the trained base ensemble to version-safe inference artifacts.

Outputs:
    redhanded_weights.npz   NumPy arrays for all non-booster weights
    redhanded_meta.json     Column names, calibrators, thresholds, metadata
    boosters/*.txt,.json,.cbm Native LightGBM / XGBoost / CatBoost models
"""

import json
import os

import joblib
import numpy as np

from engine.native_models import (
    export_forest,
    export_histgb,
    export_scaler,
    sanitize_key,
)


def export_base_artifacts(base_dir=".", model_path=None, torch_path=None):
    """Read model.joblib + redhanded_engine.pt and write pure artifacts."""
    import torch

    if model_path is None:
        model_path = os.path.join(base_dir, "model.joblib")
    if torch_path is None:
        torch_path = os.path.join(base_dir, "redhanded_engine.pt")
    boosters_dir = os.path.join(base_dir, "boosters")
    os.makedirs(boosters_dir, exist_ok=True)
    bundle = joblib.load(model_path)
    payload = torch.load(torch_path, map_location="cpu", weights_only=False)
    arrays = {}
    meta = {}

    arrays["pca_mean"] = np.asarray(payload["pca_mean"], dtype=np.float32)
    arrays["pca_components"] = np.asarray(
        payload["pca_components"], dtype=np.float32
    )
    arrays["scalar_center"] = np.asarray(
        payload["scalar_center"], dtype=np.float32
    )
    arrays["scalar_scale"] = np.asarray(
        payload["scalar_scale"], dtype=np.float32
    )

    for index, state in enumerate(payload["vision_states"]):
        prefix = "vision%d" % index
        for name, value in state.items():
            if "num_batches_tracked" in name:
                continue
            arrays[sanitize_key(prefix, name)] = (
                value.detach().cpu().numpy().astype(np.float32)
            )

    bank = bundle["engines"]
    names = list(bank.names)
    booster_files = {}

    bank.engines["lgbm"].booster_.save_model(
        os.path.join(boosters_dir, "lgbm.txt")
    )
    booster_files["lgbm"] = "lgbm.txt"
    bank.engines["lgbm_dart"].booster_.save_model(
        os.path.join(boosters_dir, "lgbm_dart.txt")
    )
    booster_files["lgbm_dart"] = "lgbm_dart.txt"
    bank.engines["xgboost"].save_model(
        os.path.join(boosters_dir, "xgboost.json")
    )
    bank.engines["catboost"].save_model(
        os.path.join(boosters_dir, "catboost.cbm")
    )
    export_histgb(bank.engines["histgb"], "histgb", arrays, meta)
    export_forest(bank.engines["extratrees"], "extratrees", arrays)
    export_forest(bank.engines["randomforest"], "randomforest", arrays)

    restabnet = bank.engines["restabnet"]
    for name, value in restabnet.model.state_dict().items():
        if "num_batches_tracked" in name:
            continue
        arrays[sanitize_key("restabnet", name)] = (
            value.detach().cpu().numpy().astype(np.float32)
        )
    export_scaler(restabnet.scaler, "restabnet__scaler", arrays)

    linear = bank.engines["linear"]
    export_scaler(linear.scaler, "linear__scaler", arrays)
    arrays["linear__coef"] = np.asarray(
        linear.model.coef_, dtype=np.float32
    )
    arrays["linear__intercept"] = np.asarray(
        linear.model.intercept_, dtype=np.float32
    )

    meta_model = bundle["meta"]
    meta_model.booster.booster_.save_model(os.path.join(boosters_dir, "meta.txt"))
    booster_files["meta"] = "meta.txt"
    export_scaler(
        meta_model.linear.named_steps["scale"], "meta_linear__scaler", arrays
    )
    logistic = meta_model.linear.named_steps["logistic"]
    arrays["meta_linear__coef"] = np.asarray(
        logistic.coef_, dtype=np.float32
    )
    arrays["meta_linear__intercept"] = np.asarray(
        logistic.intercept_, dtype=np.float32
    )

    gate_states = bundle.get("gate_states", [])
    for index, gate in enumerate(gate_states):
        filename = "gate_%d.txt" % index
        gate.booster_.save_model(os.path.join(boosters_dir, filename))
        booster_files["gate_%d" % index] = filename

    weights_path = os.path.join(base_dir, "redhanded_weights.npz")
    np.savez_compressed(weights_path, **arrays)

    meta_json = {
        "engine_names": names,
        "engine_weights": [float(value) for value in bundle["engine_weights"]],
        "meta_blend": float(meta_model.blend),
        "meta_ranks": True,
        "calibrators": [
            [float(slope), float(intercept)]
            for slope, intercept in (payload.get("calibrators") or [])
        ],
        "vision_dim": int(bundle["vision_dim"]),
        "vision_hidden": int(bundle["vision_hidden"]),
        "scalar_dim": int(payload["scalar_dim"]),
        "temporal_dim": int(payload["temporal_dim"]),
        "num_vision": len(payload["vision_states"]),
        "vision_dilations": [1, 2, 4, 8, 16],
        "histgb_baseline": float(meta["histgb__baseline"]),
        "boosters": booster_files,
        "native_files": {
            "xgboost": "xgboost.json",
            "catboost": "catboost.cbm",
        },
        "num_gates": len(gate_states),
        "tabular_cols": list(bundle["tabular_cols"]),
        "gate_threshold": float(bundle["gate_threshold"]),
        "high_thresh": float(bundle["high_thresh"]),
        "low_thresh": float(bundle["low_thresh"]),
        "switch_cost": float(bundle["switch_cost"]),
        "min_len": int(bundle["min_len"]),
        "decoder_params": [float(value) for value in bundle["decoder_params"]],
        "feature_version": int(bundle.get("feature_version", 5)),
        "trained_at": str(bundle.get("trained_at", "")),
        "cv_summary": bundle.get("cv_summary", {}),
    }
    meta_path = os.path.join(base_dir, "redhanded_meta.json")
    with open(meta_path, "w") as handle:
        json.dump(meta_json, handle, indent=2)
    total = os.path.getsize(weights_path)
    for root, _, files in os.walk(boosters_dir):
        for filename in files:
            total += os.path.getsize(os.path.join(root, filename))
    return {
        "weights_path": weights_path,
        "meta_path": meta_path,
        "boosters_dir": boosters_dir,
        "bytes": int(total),
        "arrays": len(arrays),
    }
