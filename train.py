"""End-to-end training for the RedHanded engine.

5-fold person-grouped training of ScreenNet + TemporalFlowNet, a Stage 0
early-exit gate, LightGBM/CatBoost experts, and a tuned hysteresis Viterbi
decoder scored with the duration-weighted competition F1.
"""

import argparse
import datetime
import itertools
import os
import pickle
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

from engine.decoder import decode_segments
from engine.metrics import overlap
from engine.router import build_gate, video_summary
from engine.screen_net import ScreenNet
from engine.temporal_net import TemporalFlowNet, focal_loss, soft_temporal_dice
from extract_features import FEATURE_COLS, TEMPORAL_COLS, screen_tensor

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

TABULAR_COLS = FEATURE_COLS + TEMPORAL_COLS + ["duration"]
SCREEN_DIM = 96
SCALAR_DIM = len(FEATURE_COLS)
TEMPORAL_DIM = len(TEMPORAL_COLS)
WINDOW = 32
MAX_EVAL_STEPS = 400

GATE_THRESHOLDS = [0.05, 0.15, 0.25, 0.35]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
HIGH_THRESHOLDS = [0.5, 0.6, 0.7, 0.8]
LOW_THRESHOLDS = [0.3, 0.4, 0.5]
SWITCH_COSTS = [0.0, 0.5, 1.0]
MIN_LENS = [1, 2, 3]


def truth_segments(labels, duration):
    segments = []
    index = 0
    while index < len(labels):
        if not labels[index]:
            index += 1
            continue
        end = index
        while end < len(labels) and labels[end]:
            end += 1
        segments.append([float(index), min(float(duration), float(end))])
        index = end
    return segments


def load_data(cache_path, screen_path):
    frame = pd.read_pickle(cache_path)
    with open(screen_path, "rb") as handle:
        screens = pickle.load(handle)
    data = {}
    for video_id, video_frame in frame.groupby("video_id", sort=False):
        video_id = str(video_id)
        video_frame = video_frame.sort_values("second").reset_index(drop=True)
        if video_id not in screens:
            continue
        thumbs = np.asarray(screens[video_id], dtype=np.uint8)
        steps = min(len(video_frame), thumbs.shape[0])
        if steps < 2:
            continue
        video_frame = video_frame.iloc[:steps]
        tabular = video_frame[TABULAR_COLS].to_numpy(dtype=np.float32)
        labels = video_frame["label"].to_numpy(dtype=np.float32)
        duration = float(video_frame["duration"].iloc[0])
        data[video_id] = {
            "person": str(video_frame["person"].iloc[0]),
            "duration": max(duration, float(steps)),
            "tabular": tabular,
            "screen": screen_tensor(thumbs[:steps]),
            "labels": labels,
            "truth": truth_segments(labels, duration),
            "summary": video_summary(
                tabular[:, :SCALAR_DIM],
                tabular[:, SCALAR_DIM:SCALAR_DIM + TEMPORAL_DIM],
                duration,
            ),
            "has_positive": bool(labels.max() > 0),
        }
    return data


class SequenceDataset(Dataset):
    def __init__(self, video_ids, data, window=None, seed=0):
        self.video_ids = list(video_ids)
        self.data = data
        self.window = window
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, index):
        video = self.data[self.video_ids[index]]
        screen = video["screen"]
        tabular = video["tabular"]
        labels = video["labels"]
        steps = min(screen.shape[0], MAX_EVAL_STEPS)
        start = 0
        if self.window and steps > self.window:
            start = int(self.rng.randint(0, steps - self.window))
            steps = self.window
        stop = start + steps
        return (
            torch.from_numpy(screen[start:stop]),
            torch.from_numpy(tabular[start:stop]),
            torch.from_numpy(labels[start:stop]),
        )


def collate(batch):
    lengths = [item[0].shape[0] for item in batch]
    max_len = max(lengths)
    screens = torch.zeros(len(batch), max_len, 6, SCREEN_DIM, SCREEN_DIM)
    tabular = torch.zeros(len(batch), max_len, batch[0][1].shape[1])
    labels = torch.zeros(len(batch), max_len)
    mask = torch.zeros(len(batch), max_len)
    for index, (screen, tab, label) in enumerate(batch):
        steps = screen.shape[0]
        screens[index, :steps] = screen
        tabular[index, :steps] = tab
        labels[index, :steps] = label
        mask[index, :steps] = 1.0
    return screens, tabular, labels, mask


def forward_batch(screen_net, temporal_net, screens, tabular, mask):
    batch, steps = screens.shape[0], screens.shape[1]
    flat = screens.reshape(batch * steps, 6, SCREEN_DIM, SCREEN_DIM)
    embeddings = screen_net(flat).reshape(batch, steps, -1)
    scalars = tabular[:, :, :SCALAR_DIM]
    temporal = tabular[:, :, SCALAR_DIM:SCALAR_DIM + TEMPORAL_DIM]
    return temporal_net(embeddings, scalars, temporal, mask=mask)


def train_neural(train_ids, data, epochs=6, seed=42, verbose=False):
    torch.manual_seed(seed)
    screen_net = ScreenNet(embed_dim=SCREEN_DIM)
    temporal_net = TemporalFlowNet(
        screen_dim=SCREEN_DIM, scalar_dim=SCALAR_DIM, hidden_dim=96
    )
    parameters = list(screen_net.parameters()) + list(temporal_net.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=2e-3, weight_decay=1e-4)
    dataset = SequenceDataset(train_ids, data, window=WINDOW, seed=seed)
    loader = DataLoader(
        dataset, batch_size=8, shuffle=True, collate_fn=collate, drop_last=False
    )
    screen_net.train()
    temporal_net.train()
    for epoch in range(epochs):
        total = 0.0
        for screens, tabular, labels, mask in loader:
            optimizer.zero_grad()
            logits = forward_batch(screen_net, temporal_net, screens, tabular, mask)
            loss = focal_loss(logits, labels, mask=mask) + soft_temporal_dice(
                logits, labels, mask=mask
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            optimizer.step()
            total += float(loss.detach())
        if verbose:
            print(
                "    neural epoch %d/%d loss %.4f"
                % (epoch + 1, epochs, total / max(len(loader), 1)),
                flush=True,
            )
    screen_net.eval()
    temporal_net.eval()
    return screen_net, temporal_net


def predict_neural(screen_net, temporal_net, video_ids, data, batch_size=8):
    probabilities = {}
    screen_net.eval()
    temporal_net.eval()
    with torch.no_grad():
        for start in range(0, len(video_ids), batch_size):
            chunk = video_ids[start:start + batch_size]
            batch = [
                (
                    torch.from_numpy(data[v]["screen"][:MAX_EVAL_STEPS]),
                    torch.from_numpy(data[v]["tabular"][:MAX_EVAL_STEPS]),
                    torch.zeros(data[v]["screen"][:MAX_EVAL_STEPS].shape[0]),
                )
                for v in chunk
            ]
            screens, tabular, labels, mask = collate(batch)
            logits = forward_batch(screen_net, temporal_net, screens, tabular, mask)
            probs = torch.sigmoid(logits).numpy()
            for index, video_id in enumerate(chunk):
                steps = data[video_id]["tabular"].shape[0]
                probabilities[video_id] = probs[index, :steps].astype(np.float32)
    return probabilities


def train_experts(train_ids, data):
    rows = np.concatenate([data[v]["tabular"] for v in train_ids], axis=0)
    labels = np.concatenate([data[v]["labels"] for v in train_ids], axis=0)
    labels = (labels > 0.5).astype(np.int32)
    lgbm = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=60,
        class_weight="balanced",
        reg_lambda=1.0,
        random_state=42,
        n_jobs=8,
        verbosity=-1,
    )
    lgbm.fit(rows, labels)
    cat = None
    if HAS_CATBOOST:
        cat = CatBoostClassifier(
            iterations=220,
            depth=6,
            learning_rate=0.06,
            loss_function="Logloss",
            random_seed=42,
            verbose=False,
            thread_count=8,
            auto_class_weights="Balanced",
            allow_writing_files=False,
        )
        cat.fit(rows, labels)
    return lgbm, cat


def expert_probabilities(lgbm, cat, data, video_ids):
    probabilities = {}
    for video_id in video_ids:
        rows = data[video_id]["tabular"]
        prob = lgbm.predict_proba(rows)[:, 1]
        if cat is not None:
            prob = 0.5 * prob + 0.5 * cat.predict_proba(rows)[:, 1]
        probabilities[video_id] = prob.astype(np.float32)
    return probabilities


def decode_all(probabilities_by_video, data, params):
    segments = {}
    for video_id, probabilities in probabilities_by_video.items():
        segments[video_id] = decode_segments(
            probabilities, params, data[video_id]["duration"]
        )
    return segments


def score_segments(segments, data, video_ids):
    found = 0.0
    actual_length = 0.0
    predicted_length = 0.0
    for video_id in video_ids:
        truth = data[video_id]["truth"]
        predicted = segments[video_id]
        found += overlap(truth, predicted)
        actual_length += overlap(truth, truth)
        predicted_length += overlap(predicted, predicted)
    total = actual_length + predicted_length
    if total <= 0.0:
        return 1.0
    return 2.0 * found / total


def tune_decoder(oof, data, video_ids, gate_probabilities):
    best = None
    started = time.time()
    for gate_threshold, alpha in itertools.product(GATE_THRESHOLDS, ALPHAS):
        blended = {}
        gated_out = 0
        for video_id in video_ids:
            gate_open = gate_probabilities[video_id] >= gate_threshold
            if not gate_open:
                gated_out += 1
                blended[video_id] = np.zeros_like(oof[video_id]["neural"])
                continue
            blended[video_id] = (
                alpha * oof[video_id]["neural"]
                + (1.0 - alpha) * oof[video_id]["expert"]
            ).astype(np.float32)
        for high, low, switch_cost, min_len in itertools.product(
            HIGH_THRESHOLDS, LOW_THRESHOLDS, SWITCH_COSTS, MIN_LENS
        ):
            params = (high, low, switch_cost, min_len)
            segments = decode_all(blended, data, params)
            score = score_segments(segments, data, video_ids)
            candidate = {
                "score": float(score),
                "gate_threshold": float(gate_threshold),
                "alpha": float(alpha),
                "high_thresh": float(high),
                "low_thresh": float(low),
                "switch_cost": float(switch_cost),
                "min_len": int(min_len),
                "gated_out": int(gated_out),
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate
    best["search_seconds"] = time.time() - started
    print(
        "Decoder search: %.1f s | best F1 %.4f at gate=%.2f alpha=%.2f high=%.2f low=%.2f switch=%.2f min_len=%d"
        % (
            best["search_seconds"],
            best["score"],
            best["gate_threshold"],
            best["alpha"],
            best["high_thresh"],
            best["low_thresh"],
            best["switch_cost"],
            best["min_len"],
        ),
        flush=True,
    )
    return best


def final_probabilities(blended, params, data, video_ids, gate_probabilities, gate_threshold):
    segments = {}
    for video_id in video_ids:
        if gate_probabilities[video_id] < gate_threshold:
            segments[video_id] = []
        else:
            segments[video_id] = decode_segments(
                blended[video_id], params, data[video_id]["duration"]
            )
    return segments


def train(args):
    data = load_data(args.cache, args.screen_cache)
    video_ids = sorted(data)
    persons = np.asarray([data[v]["person"] for v in video_ids])
    if len(video_ids) < 10:
        raise ValueError("Not enough videos with features: %d" % len(video_ids))
    print(
        "Videos: %d | People: %d | Rows: %d"
        % (
            len(video_ids),
            len(set(persons.tolist())),
            sum(data[v]["tabular"].shape[0] for v in video_ids),
        ),
        flush=True,
    )
    print("CatBoost expert: %s" % ("on" if HAS_CATBOOST else "unavailable"), flush=True)

    folds = min(5, len(set(persons.tolist())))
    splitter = GroupKFold(n_splits=folds)
    oof = {}
    gate_probabilities = {}
    fold_rows = []

    for fold, (train_index, valid_index) in enumerate(
        splitter.split(video_ids, np.zeros(len(video_ids)), persons), start=1
    ):
        train_ids = [video_ids[i] for i in train_index]
        valid_ids = [video_ids[i] for i in valid_index]
        print(
            "Fold %d: train=%d videos/%d people, valid=%d videos/%d people"
            % (
                fold,
                len(train_ids),
                len(set(data[v]["person"] for v in train_ids)),
                len(valid_ids),
                len(set(data[v]["person"] for v in valid_ids)),
            ),
            flush=True,
        )
        started = time.time()
        screen_net, temporal_net = train_neural(
            train_ids, data, epochs=args.epochs, seed=args.seed + fold
        )
        neural = predict_neural(screen_net, temporal_net, valid_ids, data)
        expert_acc = expert_probabilities(
            *train_experts(train_ids, data), data=data, video_ids=valid_ids
        )
        gate = build_gate(
            [data[v]["summary"] for v in train_ids],
            [1 if data[v]["has_positive"] else 0 for v in train_ids],
        )
        for video_id in valid_ids:
            oof[video_id] = {
                "neural": neural[video_id],
                "expert": expert_acc[video_id],
            }
            gate_probabilities[video_id] = float(
                gate.predict_proba([data[video_id]["summary"]])[0, 1]
            )
        fold_rows.append(
            {
                "fold": fold,
                "train_videos": len(train_ids),
                "valid_videos": len(valid_ids),
                "train_people": len(set(data[v]["person"] for v in train_ids)),
                "valid_people": len(set(data[v]["person"] for v in valid_ids)),
            }
        )
        print("  fold %d trained in %.1f s" % (fold, time.time() - started), flush=True)

    best = tune_decoder(oof, data, video_ids, gate_probabilities)
    params = (
        best["high_thresh"],
        best["low_thresh"],
        best["switch_cost"],
        best["min_len"],
    )
    blended = {}
    for video_id in video_ids:
        blended[video_id] = (
            best["alpha"] * oof[video_id]["neural"]
            + (1.0 - best["alpha"]) * oof[video_id]["expert"]
        ).astype(np.float32)
    segments = decode_all(blended, data, params)
    oof_score = score_segments(segments, data, video_ids)
    gated_segments = final_probabilities(
        blended, params, data, video_ids, gate_probabilities, best["gate_threshold"]
    )
    gated_score = score_segments(gated_segments, data, video_ids)

    negatives = [v for v in video_ids if not data[v]["has_positive"]]
    skipped_negatives = sum(
        1 for v in negatives if gate_probabilities[v] < best["gate_threshold"]
    )
    savings = 100.0 * skipped_negatives / max(len(negatives), 1)
    print(
        "OOF competition F1: %.4f (with gate %.4f)" % (oof_score, gated_score),
        flush=True,
    )
    print(
        "Stage 0 compute savings: %.1f%% of negative videos (+ %d/%d videos gated)"
        % (
            savings,
            sum(1 for v in video_ids if gate_probabilities[v] < best["gate_threshold"]),
            len(video_ids),
        ),
        flush=True,
    )

    # Final models on all cached data.
    screen_net, temporal_net = train_neural(
        video_ids, data, epochs=args.epochs + 2, seed=args.seed
    )
    lgbm, cat = train_experts(video_ids, data)
    gate = build_gate(
        [data[v]["summary"] for v in video_ids],
        [1 if data[v]["has_positive"] else 0 for v in video_ids],
    )

    bundle = {
        "screen_state": screen_net.state_dict(),
        "temporal_state": temporal_net.state_dict(),
        "screen_dim": SCREEN_DIM,
        "scalar_dim": SCALAR_DIM,
        "temporal_dim": TEMPORAL_DIM,
        "tabular_cols": TABULAR_COLS,
        "lgbm": lgbm,
        "catboost": cat,
        "gate": gate,
        "gate_threshold": best["gate_threshold"],
        "alpha": best["alpha"],
        "high_thresh": best["high_thresh"],
        "low_thresh": best["low_thresh"],
        "switch_cost": best["switch_cost"],
        "min_len": best["min_len"],
        "feature_version": 3,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "cv_summary": {
            "folds": fold_rows,
            "oof_f1": float(oof_score),
            "oof_f1_gated": float(gated_score),
            "stage0_savings_percent": float(savings),
            "videos": len(video_ids),
            "people": len(set(persons.tolist())),
            "tuned": best,
        },
    }
    joblib.dump(bundle, args.model_out, compress=3)
    torch.save(
        {
            "screen_state": screen_net.state_dict(),
            "temporal_state": temporal_net.state_dict(),
            "screen_dim": SCREEN_DIM,
            "scalar_dim": SCALAR_DIM,
            "temporal_dim": TEMPORAL_DIM,
        },
        args.torch_out,
    )
    total_mb = (
        os.path.getsize(args.model_out) + os.path.getsize(args.torch_out)
    ) / (1024.0 * 1024.0)
    print("Saved %s and %s (%.2f MB total)" % (args.model_out, args.torch_out, total_mb))
    return bundle


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the RedHanded engine")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--screen-cache", default="screen_cache.pkl")
    parser.add_argument("--model-out", default="model.joblib")
    parser.add_argument("--torch-out", default="redhanded_engine.pt")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
