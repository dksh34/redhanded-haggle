"""End-to-end training for the RedHanded 10-engine ensemble.

5-fold person-grouped training of ScreenNet + TemporalFlowNet (engine 10),
nine tabular engines (engines 1-9), a Stage 0 early-exit gate, and a level-2
meta-amplifier.  Out-of-fold probabilities are cached so decoder tuning runs
in about two seconds.
"""

import argparse
import datetime
import os
import pickle
import time

import joblib
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)

from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

from engine.decoder import score_grid
from engine.ensemble10 import (
    CONSENSUS_COLS,
    ENGINE_NAMES,
    HAS_CATBOOST,
    HAS_XGBOOST,
    TABULAR_ENGINE_NAMES,
    VISION_ENGINE,
    EngineBank,
    MetaAmplifier,
    engine_weights,
    meta_matrix,
)
from engine.router import build_gate, video_summary
from engine.screen_net import ScreenNet
from engine.temporal_net import TemporalFlowNet, focal_loss, soft_temporal_dice
from extract_features import (
    FEATURE_COLS,
    SCREEN_SIZE,
    STACK_EXTRA_COLS,
    TEMPORAL_COLS,
    enrich_context,
    screen_tensor,
    stack_matrix,
)

TABULAR_COLS = FEATURE_COLS + TEMPORAL_COLS + ["duration"]
SCREEN_DIM = 96
SCALAR_DIM = len(FEATURE_COLS)
TEMPORAL_DIM = len(TEMPORAL_COLS)
WINDOW = 24
MAX_EVAL_STEPS = 300
NEURAL_VIDEOS_PER_EPOCH = 240
BATCH_SIZE = 2

GATE_GRID = [0.03, 0.08, 0.15]
HIGH_GRID = [0.3, 0.4, 0.5, 0.6, 0.7]
LOW_GRID = [0.3, 0.4, 0.5, 0.6, 0.7]
SWITCH_GRID = [0.0, 0.1, 0.2, 0.4]
MINLEN_GRID = [1, 2, 3, 4]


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
        # Older caches may lack the 30 s / median-offset context columns.
        video_frame = enrich_context(video_frame.copy())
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


GRID_ARRAYS = (
    np.asarray(GATE_GRID, dtype=np.float64),
    np.asarray(HIGH_GRID, dtype=np.float64),
    np.asarray(LOW_GRID, dtype=np.float64),
    np.asarray(SWITCH_GRID, dtype=np.float64),
    np.asarray(MINLEN_GRID, dtype=np.float64),
)


def save_oof(path, oof, data):
    """Cache per-video engine matrices so tuning never retrains anything."""
    payload = {}
    for video_id, item in oof.items():
        payload[video_id] = {
            "engines": np.asarray(item["engines"], dtype=np.float32),
            "vision": np.asarray(item["vision"], dtype=np.float32),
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


def oof_arrays(cached, video_ids, data):
    """Flatten cached out-of-fold predictions into aligned numpy arrays."""
    offsets = [0]
    probabilities = []
    vision = []
    labels = []
    gate = []
    durations = []
    truth_starts = []
    truth_ends = []
    truth_offsets = [0]
    has_positive = []
    for video_id in video_ids:
        item = cached[video_id]
        engines = np.asarray(item["engines"], dtype=np.float64)
        probabilities.append(engines)
        vision.append(np.asarray(item["vision"], dtype=np.float64))
        offsets.append(offsets[-1] + engines.shape[0])
        labels.append(np.asarray(item["labels"], dtype=np.float64))
        gate.append(float(item["gate"]))
        durations.append(float(item["duration"]))
        has_positive.append(bool(item["has_positive"]))
        for start, end in item["truth"]:
            truth_starts.append(float(start))
            truth_ends.append(float(end))
        truth_offsets.append(len(truth_starts))
    return {
        "probabilities": np.concatenate(probabilities, axis=0),
        "vision": np.concatenate(vision, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "gate": np.asarray(gate, dtype=np.float64),
        "durations": np.asarray(durations, dtype=np.float64),
        "truth_starts": np.asarray(truth_starts, dtype=np.float64),
        "truth_ends": np.asarray(truth_ends, dtype=np.float64),
        "truth_offsets": np.asarray(truth_offsets, dtype=np.int64),
        "has_positive": has_positive,
    }


def tune_flat(flat, label="ensemble"):
    """Duration-weighted competition F1 over the decoder parameter grid."""
    started = time.time()
    scores = score_grid(
        flat["probabilities"],
        flat["offsets"],
        flat["durations"],
        flat["truth_starts"],
        flat["truth_ends"],
        flat["truth_offsets"],
        flat["gate"],
        GRID_ARRAYS[0],
        GRID_ARRAYS[1],
        GRID_ARRAYS[2],
        GRID_ARRAYS[3],
        GRID_ARRAYS[4],
    )
    best_index = np.unravel_index(scores.argmax(), scores.shape)
    best = {
        "engine": label,
        "score": float(scores[best_index]),
        "gate_threshold": float(GATE_GRID[best_index[0]]),
        "high_thresh": float(HIGH_GRID[best_index[1]]),
        "low_thresh": float(LOW_GRID[best_index[2]]),
        "switch_cost": float(SWITCH_GRID[best_index[3]]),
        "min_len": int(MINLEN_GRID[best_index[4]]),
        "search_seconds": time.time() - started,
        "videos": int(flat["offsets"].shape[0] - 1),
    }
    print(
        "  %-13s F1 %.4f | gate %.2f high %.2f low %.2f switch %.2f min_len %d | %.2f s"
        % (
            label,
            best["score"],
            best["gate_threshold"],
            best["high_thresh"],
            best["low_thresh"],
            best["switch_cost"],
            best["min_len"],
            best["search_seconds"],
        ),
        flush=True,
    )
    return best


def stage0_savings(flat, gate_threshold):
    negatives = 0
    saved = 0
    for index, positive in enumerate(flat["has_positive"]):
        if positive:
            continue
        negatives += 1
        if flat["gate"][index] < float(gate_threshold):
            saved += 1
    return 100.0 * saved / max(negatives, 1)


def row_index(offsets, indices):
    return np.concatenate(
        [np.arange(offsets[i], offsets[i + 1]) for i in indices]
    )


def stack_rows(video_ids, data, vision):
    rows = np.concatenate(
        [stack_matrix(data[v]["tabular"], vision[v]) for v in video_ids], axis=0
    )
    labels = np.concatenate(
        [np.asarray(data[v]["labels"] > 0.5, dtype=np.int32) for v in video_ids],
        axis=0,
    )
    return rows, labels


def train(args):
    started = time.time()
    data = load_data(args.cache, args.screen_cache)
    video_ids = sorted(data)
    persons = np.asarray([data[v]["person"] for v in video_ids])
    if len(video_ids) < 10:
        raise ValueError("Not enough videos with features: %d" % len(video_ids))
    print(
        "Videos: %d | People: %d | Rows: %d | Tabular features: %d"
        % (
            len(video_ids),
            len(set(persons.tolist())),
            sum(data[v]["tabular"].shape[0] for v in video_ids),
            len(FEATURE_COLS),
        ),
        flush=True,
    )
    print(
        "Engines: %d | XGBoost %s | CatBoost %s"
        % (
            len(ENGINE_NAMES),
            "on" if HAS_XGBOOST else "fallback",
            "on" if HAS_CATBOOST else "fallback",
        ),
        flush=True,
    )

    folds = min(5, len(set(persons.tolist())))
    splitter = GroupKFold(n_splits=folds)
    oof = {}
    screen_nets = []
    temporal_nets = []
    gates = []
    fold_rows = []
    engine_seconds = {}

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
        fold_started = time.time()
        screen_net, temporal_net = train_neural(
            train_ids, data, epochs=args.epochs, seed=args.seed + fold
        )
        neural_train = neural_or_zeros(
            train_ids, data, predict_neural([screen_net], [temporal_net], train_ids, data)
        )
        neural_valid = neural_or_zeros(
            valid_ids, data, predict_neural([screen_net], [temporal_net], valid_ids, data)
        )
        print("  vision nets trained in %.1f s" % (time.time() - fold_started), flush=True)
        rows_train, labels_train = stack_rows(train_ids, data, neural_train)
        bank = EngineBank(seed=args.seed + fold, threads=args.threads)
        bank.fit(rows_train, labels_train)
        for name, seconds in bank.train_seconds.items():
            engine_seconds.setdefault(name, []).append(seconds)
        for video_id in valid_ids:
            rows = stack_matrix(data[video_id]["tabular"], neural_valid[video_id])
            oof[video_id] = {
                "engines": bank.predict(rows),
                "vision": neural_valid[video_id],
            }
        del bank
        del rows_train
        gate = build_gate(
            [data[v]["summary"] for v in train_ids],
            [1 if data[v]["has_positive"] else 0 for v in train_ids],
        )
        for video_id in valid_ids:
            oof[video_id]["gate"] = float(
                gate.predict_proba([data[video_id]["summary"]])[0, 1]
            )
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
        print("  fold %d finished in %.1f s" % (fold, time.time() - fold_started), flush=True)
        save_oof(args.oof_cache, oof, data)

    save_oof(args.oof_cache, oof, data)
    with open(args.oof_cache, "rb") as handle:
        cached = pickle.load(handle)
    flat = oof_arrays(cached, video_ids, data)
    print("Tuning every engine on %d cached OOF videos" % len(video_ids), flush=True)
    engine_scores = []
    weights = engine_weights(flat["probabilities"], flat["labels"] > 0.5)
    for column, name in enumerate(TABULAR_ENGINE_NAMES):
        single = dict(flat)
        single["probabilities"] = np.ascontiguousarray(
            flat["probabilities"][:, column]
        )
        engine_scores.append(tune_flat(single, name))
    vision_flat = dict(flat)
    vision_flat["probabilities"] = np.ascontiguousarray(flat["vision"])
    engine_scores.append(tune_flat(vision_flat, VISION_ENGINE))

    features = meta_matrix(
        flat["probabilities"], flat["vision"], weights, flat["offsets"], ranks=True
    )
    print("Meta features: %d columns" % features.shape[1], flush=True)
    binary = (flat["labels"] > 0.5).astype(np.int32)
    meta_oof = np.zeros(features.shape[0], dtype=np.float32)
    for fold, (train_index, valid_index) in enumerate(
        splitter.split(video_ids, np.zeros(len(video_ids)), persons), start=1
    ):
        train_rows = row_index(flat["offsets"], train_index)
        valid_rows = row_index(flat["offsets"], valid_index)
        amplifier = MetaAmplifier(seed=args.seed + fold, threads=args.threads)
        amplifier.fit(features[train_rows], binary[train_rows])
        meta_oof[valid_rows] = amplifier.predict_proba(features[valid_rows])[:, 1]
        print(
            "  meta fold %d: train %d rows, valid %d rows"
            % (fold, train_rows.shape[0], valid_rows.shape[0]),
            flush=True,
        )
    ensemble_flat = dict(flat)
    ensemble_flat["probabilities"] = np.ascontiguousarray(meta_oof.astype(np.float64))
    best = tune_flat(ensemble_flat, "ensemble10")
    savings = stage0_savings(flat, best["gate_threshold"])
    print(
        "OOF competition F1 (10 engines): %.4f | Stage 0 savings: %.1f%% of negative videos"
        % (best["score"], savings),
        flush=True,
    )
    vision_map = {v: cached[v]["vision"] for v in video_ids}
    rows_all, labels_all = stack_rows(video_ids, data, vision_map)
    print("Training final 9-engine bank on all %d videos" % len(video_ids), flush=True)
    final_started = time.time()
    bank = EngineBank(seed=args.seed, threads=args.threads)
    bank.fit(rows_all, labels_all)
    print("Final engine bank trained in %.1f s" % (time.time() - final_started), flush=True)
    final_features = meta_matrix(
        flat["probabilities"], flat["vision"], weights, flat["offsets"], ranks=True
    )
    meta_model = MetaAmplifier(seed=args.seed, threads=args.threads)
    meta_model.fit(final_features, binary)
    params = (
        best["high_thresh"],
        best["low_thresh"],
        best["switch_cost"],
        best["min_len"],
    )
    bundle = {
        "screen_states": [net.state_dict() for net in screen_nets],
        "temporal_states": [net.state_dict() for net in temporal_nets],
        "gate_states": gates,
        "screen_dim": SCREEN_DIM,
        "scalar_dim": SCALAR_DIM,
        "temporal_dim": TEMPORAL_DIM,
        "tabular_cols": TABULAR_COLS,
        "stack_cols": TABULAR_COLS + STACK_EXTRA_COLS,
        "engines": bank,
        "engine_names": list(TABULAR_ENGINE_NAMES),
        "engine_weights": weights,
        "meta": meta_model,
        "meta_cols": list(CONSENSUS_COLS),
        "meta_feature_dim": int(final_features.shape[1]),
        "gate_threshold": best["gate_threshold"],
        "high_thresh": best["high_thresh"],
        "low_thresh": best["low_thresh"],
        "switch_cost": best["switch_cost"],
        "min_len": best["min_len"],
        "decoder_params": params,
        "feature_version": 5,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "cv_summary": {
            "folds": fold_rows,
            "engine_scores": engine_scores,
            "engine_weights": dict(
                zip(TABULAR_ENGINE_NAMES, [float(w) for w in weights])
            ),
            "engine_train_seconds": {
                name: float(np.mean(values)) for name, values in engine_seconds.items()
            },
            "oof_f1": float(best["score"]),
            "stage0_savings_percent": float(savings),
            "videos": len(video_ids),
            "people": len(set(persons.tolist())),
            "tuned": best,
            "train_seconds": time.time() - started,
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
        "Saved %s and %s (%.2f MB total, limit 95 MB)"
        % (args.model_out, args.torch_out, total_mb),
        flush=True,
    )
    print("Engine table:", flush=True)
    for row in engine_scores:
        print(
            "  %-13s F1 %.4f | gate %.2f high %.2f low %.2f switch %.2f min_len %d"
            % (
                row["engine"],
                row["score"],
                row["gate_threshold"],
                row["high_thresh"],
                row["low_thresh"],
                row["switch_cost"],
                row["min_len"],
            ),
            flush=True,
        )
    return bundle


def refresh(args):
    """Retrain only the meta-amplifier and decoder tuning from the OOF cache."""
    started = time.time()
    data = load_data(args.cache, args.screen_cache)
    video_ids = sorted(data)
    persons = np.asarray([data[v]["person"] for v in video_ids])
    with open(args.oof_cache, "rb") as handle:
        cached = pickle.load(handle)
    missing = [v for v in video_ids if v not in cached]
    if missing:
        raise ValueError("%d videos missing from the OOF cache" % len(missing))
    flat = oof_arrays(cached, video_ids, data)
    binary = (flat["labels"] > 0.5).astype(np.int32)
    weights = engine_weights(flat["probabilities"], binary)
    features = meta_matrix(
        flat["probabilities"], flat["vision"], weights, flat["offsets"], ranks=True
    )
    print(
        "Refresh: %d videos | %d rows | %d meta features"
        % (len(video_ids), features.shape[0], features.shape[1]),
        flush=True,
    )
    splitter = GroupKFold(n_splits=min(5, len(set(persons.tolist()))))
    meta_oof = np.zeros(features.shape[0], dtype=np.float32)
    for fold, (train_index, valid_index) in enumerate(
        splitter.split(video_ids, np.zeros(len(video_ids)), persons), start=1
    ):
        train_rows = row_index(flat["offsets"], train_index)
        valid_rows = row_index(flat["offsets"], valid_index)
        amplifier = MetaAmplifier(seed=args.seed + fold, threads=args.threads)
        amplifier.fit(features[train_rows], binary[train_rows])
        meta_oof[valid_rows] = amplifier.predict_proba(features[valid_rows])[:, 1]
    print("Tuning all engines with the current grid", flush=True)
    engine_scores = []
    for column, name in enumerate(TABULAR_ENGINE_NAMES):
        single = dict(flat)
        single["probabilities"] = np.ascontiguousarray(flat["probabilities"][:, column])
        engine_scores.append(tune_flat(single, name))
    vision_flat = dict(flat)
    vision_flat["probabilities"] = np.ascontiguousarray(flat["vision"])
    engine_scores.append(tune_flat(vision_flat, VISION_ENGINE))
    ensemble_flat = dict(flat)
    ensemble_flat["probabilities"] = np.ascontiguousarray(meta_oof.astype(np.float64))
    best = tune_flat(ensemble_flat, "ensemble10")
    savings = stage0_savings(flat, best["gate_threshold"])
    print(
        "Refreshed OOF competition F1: %.4f | Stage 0 savings: %.1f%%"
        % (best["score"], savings),
        flush=True,
    )
    bundle = joblib.load(args.model_out)
    bundle["meta"] = MetaAmplifier(seed=args.seed, threads=args.threads).fit(
        features, binary
    )
    bundle["engine_weights"] = weights
    bundle["meta_feature_dim"] = int(features.shape[1])
    bundle["gate_threshold"] = best["gate_threshold"]
    bundle["high_thresh"] = best["high_thresh"]
    bundle["low_thresh"] = best["low_thresh"]
    bundle["switch_cost"] = best["switch_cost"]
    bundle["min_len"] = best["min_len"]
    bundle["decoder_params"] = (
        best["high_thresh"],
        best["low_thresh"],
        best["switch_cost"],
        best["min_len"],
    )
    bundle["refreshed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    summary = bundle.get("cv_summary", {})
    summary.update(
        {
            "engine_scores": engine_scores,
            "engine_weights": dict(
                zip(TABULAR_ENGINE_NAMES, [float(w) for w in weights])
            ),
            "oof_f1": float(best["score"]),
            "stage0_savings_percent": float(savings),
            "tuned": best,
            "refresh_seconds": float(time.time() - started),
        }
    )
    bundle["cv_summary"] = summary
    joblib.dump(bundle, args.model_out, compress=3)
    total_mb = (
        os.path.getsize(args.model_out) + os.path.getsize(args.torch_out)
    ) / (1024.0 * 1024.0)
    print(
        "Saved %s in %.1f s (%.2f MB total with %s)"
        % (args.model_out, time.time() - started, total_mb, args.torch_out),
        flush=True,
    )
    print("Engine table:", flush=True)
    for row in engine_scores:
        print(
            "  %-13s F1 %.4f | gate %.2f high %.2f low %.2f switch %.2f min_len %d"
            % (
                row["engine"],
                row["score"],
                row["gate_threshold"],
                row["high_thresh"],
                row["low_thresh"],
                row["switch_cost"],
                row["min_len"],
            ),
            flush=True,
        )
    return bundle


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the RedHanded 10-engine ensemble")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--screen-cache", default="screen_cache.pkl")
    parser.add_argument("--oof-cache", default="oof_cache.pkl")
    parser.add_argument("--model-out", default="model.joblib")
    parser.add_argument("--torch-out", default="redhanded_engine.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--refresh-meta",
        action="store_true",
        help="Retrain only the meta-amplifier from the cached OOF predictions",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.refresh_meta:
        refresh(parsed)
    else:
        train(parsed)
