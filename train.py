"""End-to-end training for the RedHanded engine.

5-fold person-grouped training of ScreenNet + TemporalFlowNet, a Stage 0
early-exit gate, and stacked LightGBM/CatBoost experts.  Out-of-fold
probabilities are cached so decoder tuning runs in about a second.
"""

import argparse
import datetime
import os
import pickle
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)

from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

from engine.decoder import decode_segments, score_grid
from engine.router import build_gate, video_summary
from engine.screen_net import ScreenNet
from engine.temporal_net import TemporalFlowNet, focal_loss, soft_temporal_dice
from extract_features import (
    FEATURE_COLS,
    SCREEN_SIZE,
    STACK_EXTRA_COLS,
    TEMPORAL_COLS,
    screen_tensor,
    stack_matrix,
)

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

TABULAR_COLS = FEATURE_COLS + TEMPORAL_COLS + ["duration"]
SCREEN_DIM = 96
SCALAR_DIM = len(FEATURE_COLS)
TEMPORAL_DIM = len(TEMPORAL_COLS)
WINDOW = 24
MAX_EVAL_STEPS = 300
NEURAL_VIDEOS_PER_EPOCH = 240
BATCH_SIZE = 2

GATE_GRID = [0.05, 0.15, 0.25]
HIGH_GRID = [0.5, 0.6, 0.7]
LOW_GRID = [0.3, 0.4]
SWITCH_GRID = [0.0, 0.5]
MINLEN_GRID = [1, 2]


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


def build_screen_memmap(screen_path, npy_path, index_path):
    """Write thumbnails to a memmapped array so training stays small in RAM."""
    with open(screen_path, "rb") as handle:
        screens = pickle.load(handle)
    total = int(sum(int(value.shape[0]) for value in screens.values()))
    array = np.lib.format.open_memmap(
        npy_path,
        mode="w+",
        dtype=np.uint8,
        shape=(total, SCREEN_SIZE, SCREEN_SIZE, 3),
    )
    index = {}
    position = 0
    for video_id in sorted(screens):
        value = np.asarray(screens[video_id], dtype=np.uint8)
        count = int(value.shape[0])
        array[position:position + count] = value
        index[video_id] = (position, count)
        position += count
    array.flush()
    del array
    del screens
    with open(index_path, "wb") as handle:
        pickle.dump(index, handle, protocol=4)
    print(
        "Screen memmap: %d videos, %.1f MB on disk"
        % (
            len(index),
            total * SCREEN_SIZE * SCREEN_SIZE * 3 / (1024.0 * 1024.0),
        ),
        flush=True,
    )
    return index


def load_screens(screen_path):
    npy_path = screen_path + ".npy"
    index_path = screen_path + ".index.pkl"
    if not (os.path.exists(npy_path) and os.path.exists(index_path)):
        index = build_screen_memmap(screen_path, npy_path, index_path)
    else:
        with open(index_path, "rb") as handle:
            index = pickle.load(handle)
    array = np.load(npy_path, mmap_mode="r")
    return array, index


def load_data(cache_path, screen_path):
    frame = pd.read_pickle(cache_path)
    screen_array, screen_index = load_screens(screen_path)
    data = {}
    for video_id, video_frame in frame.groupby("video_id", sort=False):
        video_id = str(video_id)
        video_frame = video_frame.sort_values("second").reset_index(drop=True)
        offset = -1
        thumb_steps = 0
        if video_id in screen_index:
            offset, thumb_steps = screen_index[video_id]
        steps = len(video_frame)
        if offset >= 0:
            steps = min(steps, int(thumb_steps))
        # Long videos are scored on their first MAX_EVAL_STEPS seconds so the
        # sequence models stay small in memory.
        steps = min(steps, MAX_EVAL_STEPS)
        if steps < 2:
            continue
        video_frame = video_frame.iloc[:steps]
        tabular = video_frame[TABULAR_COLS].to_numpy(dtype=np.float32)
        labels = video_frame["label"].to_numpy(dtype=np.float32)
        duration = min(float(video_frame["duration"].iloc[0]), float(steps))
        data[video_id] = {
            "person": str(video_frame["person"].iloc[0]),
            "duration": max(duration, float(steps)),
            "tabular": tabular,
            "thumbs": screen_array,
            "thumb_offset": int(offset),
            "thumb_steps": int(min(thumb_steps, steps)),
            "has_screen": offset >= 0,
            "labels": labels,
            "truth": truth_segments(labels, float(steps)),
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
        thumbs = video["thumbs"]
        tabular = video["tabular"]
        labels = video["labels"]
        steps = min(video["thumb_steps"], MAX_EVAL_STEPS)
        start = 0
        if self.window and steps > self.window:
            start = int(self.rng.randint(0, steps - self.window))
            steps = self.window
        stop = start + steps
        offset = video["thumb_offset"] + start
        # Screen tensors are built per window so memory stays small.
        screen = torch.from_numpy(screen_tensor(thumbs[offset:offset + steps]))
        return (
            screen,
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


def neural_video_ids(video_ids, data):
    return [v for v in video_ids if data[v].get("has_screen")]


def neural_or_zeros(video_ids, data, probabilities):
    """Neural probability per video; zeros where no screen thumbnails exist."""
    result = {}
    for video_id in video_ids:
        count = data[video_id]["labels"].shape[0]
        result[video_id] = probabilities.get(
            video_id, np.zeros(count, dtype=np.float32)
        )
    return result


def train_neural(train_ids, data, epochs=10, seed=42):
    torch.manual_seed(seed)
    screen_net = ScreenNet(embed_dim=SCREEN_DIM)
    temporal_net = TemporalFlowNet(
        screen_dim=SCREEN_DIM, scalar_dim=SCALAR_DIM, hidden_dim=96
    )
    parameters = list(screen_net.parameters()) + list(temporal_net.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    train_ids = neural_video_ids(train_ids, data)
    if not train_ids:
        raise ValueError("No videos have screen thumbnails")
    rng = np.random.RandomState(seed)
    screen_net.train()
    temporal_net.train()
    for epoch in range(epochs):
        if len(train_ids) > NEURAL_VIDEOS_PER_EPOCH:
            subset = rng.choice(
                train_ids, size=NEURAL_VIDEOS_PER_EPOCH, replace=False
            )
        else:
            subset = train_ids
        dataset = SequenceDataset(subset, data, window=WINDOW, seed=seed + epoch)
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate,
            drop_last=False,
        )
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
        scheduler.step()
    screen_net.eval()
    temporal_net.eval()
    return screen_net, temporal_net


def predict_neural(screen_nets, temporal_nets, video_ids, data, batch_size=1):
    """Mean probability over every member of the neural ensemble."""
    key = neural_video_ids(list(video_ids), data)
    probabilities = {video_id: np.zeros(len(data[video_id]["labels"]), dtype=np.float32)
                     for video_id in key}
    for screen_net, temporal_net in zip(screen_nets, temporal_nets):
        screen_net.eval()
        temporal_net.eval()
        with torch.no_grad():
            for start in range(0, len(key), batch_size):
                chunk = key[start:start + batch_size]
                batch = []
                for video_id in chunk:
                    video = data[video_id]
                    steps = min(video["thumb_steps"], MAX_EVAL_STEPS)
                    offset = video["thumb_offset"]
                    thumbs = video["thumbs"][offset:offset + steps]
                    batch.append(
                        (
                            torch.from_numpy(screen_tensor(thumbs)),
                            torch.from_numpy(
                                data[video_id]["tabular"][:steps]
                            ),
                            torch.zeros(steps),
                        )
                    )
                screens, tabular, labels, mask = collate(batch)
                logits = forward_batch(
                    screen_net, temporal_net, screens, tabular, mask
                )
                probs = torch.sigmoid(logits).numpy()
                for index, video_id in enumerate(chunk):
                    steps = min(
                        data[video_id]["tabular"].shape[0], MAX_EVAL_STEPS
                    )
                    if len(screen_nets) > 1:
                        probabilities[video_id] += probs[index, :steps] / len(
                            screen_nets
                        )
                    else:
                        probabilities[video_id] = probs[index, :steps]
    return probabilities


def make_experts():
    lgbm = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=60,
        class_weight="balanced",
        reg_lambda=1.0,
        random_state=42,
        n_jobs=8,
        verbosity=-1,
    )
    cat = None
    if HAS_CATBOOST:
        cat = CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            random_seed=42,
            verbose=False,
            thread_count=8,
            auto_class_weights="Balanced",
            allow_writing_files=False,
        )
    return lgbm, cat


def train_expert(train_ids, data, neural_probabilities):
    rows = np.concatenate(
        [
            stack_matrix(data[v]["tabular"], neural_probabilities[v])
            for v in train_ids
        ],
        axis=0,
    )
    labels = np.concatenate([data[v]["labels"] for v in train_ids], axis=0)
    labels = (labels > 0.5).astype(np.int32)
    lgbm, cat = make_experts()
    lgbm.fit(rows, labels)
    if cat is not None:
        cat.fit(rows, labels)
    return lgbm, cat


def expert_probabilities(lgbm, cat, video_ids, data, neural_probabilities):
    probabilities = {}
    for video_id in video_ids:
        rows = stack_matrix(data[video_id]["tabular"], neural_probabilities[video_id])
        prob = lgbm.predict_proba(rows)[:, 1]
        if cat is not None:
            prob = 0.5 * prob + 0.5 * cat.predict_proba(rows)[:, 1]
        probabilities[video_id] = prob.astype(np.float32)
    return probabilities


def save_oof(path, oof, data):
    payload = {}
    for video_id, item in oof.items():
        payload[video_id] = {
            "neural": np.asarray(item["neural"], dtype=np.float32),
            "expert": np.asarray(item["expert"], dtype=np.float32),
            "labels": np.asarray(data[video_id]["labels"], dtype=np.float32),
            "duration": float(data[video_id]["duration"]),
            "truth": data[video_id]["truth"],
            "gate": float(item["gate"]),
            "person": data[video_id]["person"],
            "has_positive": bool(data[video_id]["has_positive"]),
        }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=4)
    return payload


def tune_from_oof(path, alpha=0.0):
    """Sweep gate and decoder parameters on cached out-of-fold probabilities."""
    started = time.time()
    with open(path, "rb") as handle:
        oof = pickle.load(handle)

    video_ids = sorted(oof)
    probabilities = []
    offsets = [0]
    durations = []
    truth_starts = []
    truth_ends = []
    truth_offsets = [0]
    gate = []
    for video_id in video_ids:
        item = oof[video_id]
        blended = item["expert"]
        probabilities.append(np.asarray(blended, dtype=np.float64))
        offsets.append(offsets[-1] + blended.shape[0])
        durations.append(item["duration"])
        for start, end in item["truth"]:
            truth_starts.append(float(start))
            truth_ends.append(float(end))
        truth_offsets.append(len(truth_starts))
        gate.append(item["gate"])

    flat = np.concatenate(probabilities) if probabilities else np.zeros(0)
    scores = score_grid(
        flat,
        np.asarray(offsets, dtype=np.int64),
        np.asarray(durations, dtype=np.float64),
        np.asarray(truth_starts, dtype=np.float64),
        np.asarray(truth_ends, dtype=np.float64),
        np.asarray(truth_offsets, dtype=np.int64),
        np.asarray(gate, dtype=np.float64),
        np.asarray(GATE_GRID, dtype=np.float64),
        np.asarray(HIGH_GRID, dtype=np.float64),
        np.asarray(LOW_GRID, dtype=np.float64),
        np.asarray(SWITCH_GRID, dtype=np.float64),
        np.asarray(MINLEN_GRID, dtype=np.float64),
    )
    best_index = np.unravel_index(scores.argmax(), scores.shape)
    best = {
        "score": float(scores[best_index]),
        "gate_threshold": float(GATE_GRID[best_index[0]]),
        "high_thresh": float(HIGH_GRID[best_index[1]]),
        "low_thresh": float(LOW_GRID[best_index[2]]),
        "switch_cost": float(SWITCH_GRID[best_index[3]]),
        "min_len": int(MINLEN_GRID[best_index[4]]),
        "search_seconds": time.time() - started,
        "videos": len(video_ids),
    }
    print(
        "Tuned on %d cached OOF videos in %.2f s: F1 %.4f | gate %.2f high %.2f low %.2f switch %.2f min_len %d"
        % (
            best["videos"],
            best["search_seconds"],
            best["score"],
            best["gate_threshold"],
            best["high_thresh"],
            best["low_thresh"],
            best["switch_cost"],
            best["min_len"],
        ),
        flush=True,
    )
    return best


def gated_score(oof, params, gate_threshold):
    found = 0.0
    actual_length = 0.0
    predicted_length = 0.0
    savings = 0
    negatives = 0
    for video_id, item in oof.items():
        truth = item["truth"]
        predicted = []
        if item["gate"] >= gate_threshold:
            predicted = decode_segments(
                item["expert"], params, item["duration"]
            )
        elif not truth:
            savings += 1
        if not item["has_positive"]:
            negatives += 1
        actual = sum(end - start for start, end in truth)
        predicted_length += sum(end - start for start, end in predicted)
        actual_length += actual
        for start, end in predicted:
            for other_start, other_end in truth:
                found += max(
                    0.0, min(end, other_end) - max(start, other_start)
                )
    total = actual_length + predicted_length
    score = 1.0 if total <= 0.0 else 2.0 * found / total
    return score, 100.0 * savings / max(negatives, 1)


def train(args):
    data = load_data(args.cache, args.screen_cache)
    video_ids = sorted(data)
    persons = np.asarray([data[v]["person"] for v in video_ids])
    if len(video_ids) < 10:
        raise ValueError("Not enough videos with features: %d" % len(video_ids))
    print(
        "Videos: %d | People: %d | Rows: %d | Features: %d"
        % (
            len(video_ids),
            len(set(persons.tolist())),
            sum(data[v]["tabular"].shape[0] for v in video_ids),
            len(FEATURE_COLS),
        ),
        flush=True,
    )
    print("CatBoost expert: %s" % ("on" if HAS_CATBOOST else "unavailable"), flush=True)

    folds = min(5, len(set(persons.tolist())))
    splitter = GroupKFold(n_splits=folds)
    oof = {}
    screen_nets = []
    temporal_nets = []
    gates = []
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
        neural_train = predict_neural(
            [screen_net], [temporal_net], train_ids, data
        )
        neural_valid = predict_neural(
            [screen_net], [temporal_net], valid_ids, data
        )
        neural_train = neural_or_zeros(train_ids, data, neural_train)
        neural_valid = neural_or_zeros(valid_ids, data, neural_valid)
        lgbm, cat = train_expert(train_ids, data, neural_train)
        expert_valid = expert_probabilities(
            lgbm, cat, valid_ids, data, neural_valid
        )
        gate = build_gate(
            [data[v]["summary"] for v in train_ids],
            [1 if data[v]["has_positive"] else 0 for v in train_ids],
        )
        for video_id in valid_ids:
            oof[video_id] = {
                "neural": neural_valid[video_id],
                "expert": expert_valid[video_id],
                "gate": float(
                    gate.predict_proba([data[video_id]["summary"]])[0, 1]
                ),
            }
        screen_nets.append(screen_net)
        temporal_nets.append(temporal_net)
        gates.append(gate)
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
        save_oof(args.oof_cache, oof, data)

    save_oof(args.oof_cache, oof, data)
    best = tune_from_oof(args.oof_cache)
    params = (
        best["high_thresh"],
        best["low_thresh"],
        best["switch_cost"],
        best["min_len"],
    )
    with open(args.oof_cache, "rb") as handle:
        cached = pickle.load(handle)
    score, savings = gated_score(cached, params, best["gate_threshold"])
    print(
        "OOF competition F1 with gate: %.4f | Stage 0 savings: %.1f%% of negative videos"
        % (score, savings),
        flush=True,
    )

    all_neural = {}
    for video_id in video_ids:
        item = cached[video_id]
        all_neural[video_id] = item["neural"]
    started = time.time()
    lgbm, cat = train_expert(video_ids, data, all_neural)
    print("Final expert trained in %.1f s" % (time.time() - started), flush=True)

    gate_states = gates
    bundle = {
        "screen_states": [net.state_dict() for net in screen_nets],
        "temporal_states": [net.state_dict() for net in temporal_nets],
        "gate_states": gate_states,
        "screen_dim": SCREEN_DIM,
        "scalar_dim": SCALAR_DIM,
        "temporal_dim": TEMPORAL_DIM,
        "tabular_cols": TABULAR_COLS,
        "stack_cols": TABULAR_COLS + STACK_EXTRA_COLS,
        "lgbm": lgbm,
        "catboost": cat,
        "gate_threshold": best["gate_threshold"],
        "high_thresh": best["high_thresh"],
        "low_thresh": best["low_thresh"],
        "switch_cost": best["switch_cost"],
        "min_len": best["min_len"],
        "feature_version": 4,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "cv_summary": {
            "folds": fold_rows,
            "oof_f1": float(score),
            "stage0_savings_percent": float(savings),
            "videos": len(video_ids),
            "people": len(set(persons.tolist())),
            "tuned": best,
        },
    }
    joblib.dump(bundle, args.model_out, compress=3)
    torch.save(
        {
            "screen_states": [net.state_dict() for net in screen_nets],
            "temporal_states": [net.state_dict() for net in temporal_nets],
            "screen_dim": SCREEN_DIM,
            "scalar_dim": SCALAR_DIM,
            "temporal_dim": TEMPORAL_DIM,
        },
        args.torch_out,
    )
    total_mb = (
        os.path.getsize(args.model_out) + os.path.getsize(args.torch_out)
    ) / (1024.0 * 1024.0)
    print(
        "Saved %s and %s (%.2f MB total)"
        % (args.model_out, args.torch_out, total_mb)
    )
    return bundle


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the RedHanded engine")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--screen-cache", default="screen_cache.pkl")
    parser.add_argument("--oof-cache", default="oof_cache.pkl")
    parser.add_argument("--model-out", default="model.joblib")
    parser.add_argument("--torch-out", default="redhanded_engine.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
