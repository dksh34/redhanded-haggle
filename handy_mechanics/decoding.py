"""Sub-engines 19-20: probability calibration and semi-Markov Viterbi."""

import numpy as np
from numba import njit
from scipy.signal import savgol_filter


def _logit(values):
    values = np.clip(np.asarray(values, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(values / (1.0 - values))


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def make_logistic_regression(alpha=1.0, **kwargs):
    """Build LogisticRegression compatible with sklearn <1.10 (C) and >=1.10 (alpha)."""
    import inspect
    from sklearn.linear_model import LogisticRegression

    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        kwargs["alpha"] = float(alpha)
    else:
        kwargs["C"] = 1.0 / float(alpha)
    return LogisticRegression(**kwargs)


class ProbabilityCalibrator:
    """Out-of-fold temperature (Platt) / isotonic probability calibration."""

    def __init__(self, seed=42):
        self.seed = int(seed)
        self.method = "platt"
        self.slope = 1.0
        self.intercept = 0.0
        self.x_thresholds = None
        self.y_thresholds = None

    def fit(self, probabilities, labels):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.metrics import log_loss

        probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        labels = np.asarray(labels, dtype=np.int32).reshape(-1)
        if probabilities.shape[0] == 0 or labels.min() == labels.max():
            return self
        rng = np.random.RandomState(self.seed)
        order = rng.permutation(probabilities.shape[0])
        cut = max(1, int(0.8 * probabilities.shape[0]))
        train_idx = order[:cut]
        valid_idx = order[cut:] if cut < probabilities.shape[0] else order[:cut]
        x_train = _logit(probabilities[train_idx]).reshape(-1, 1)
        y_train = labels[train_idx]
        if y_train.min() == y_train.max():
            return self
        x_valid = _logit(probabilities[valid_idx])
        y_valid = labels[valid_idx]
        platt = make_logistic_regression(alpha=1.0, max_iter=500, solver="lbfgs")
        platt.fit(x_train, y_train)
        slope = float(platt.coef_[0, 0])
        intercept = float(platt.intercept_[0])
        platt_prob = _sigmoid(slope * x_valid + intercept)
        try:
            platt_loss = float(log_loss(y_valid, platt_prob, labels=[0, 1]))
        except ValueError:
            platt_loss = 1e9
        isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        isotonic.fit(probabilities[train_idx], y_train)
        iso_prob = isotonic.predict(probabilities[valid_idx])
        try:
            iso_loss = float(log_loss(y_valid, np.clip(iso_prob, 1e-5, 1.0 - 1e-5), labels=[0, 1]))
        except ValueError:
            iso_loss = 1e9
        if iso_loss < platt_loss:
            self.method = "isotonic"
            isotonic.fit(probabilities, labels)
            self.x_thresholds = np.asarray(isotonic.X_thresholds_, dtype=np.float32)
            self.y_thresholds = np.asarray(isotonic.y_thresholds_, dtype=np.float32)
        else:
            self.method = "platt"
            platt.fit(_logit(probabilities).reshape(-1, 1), labels)
            self.slope = float(platt.coef_[0, 0])
            self.intercept = float(platt.intercept_[0])
        return self

    def transform(self, probabilities):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if self.method == "isotonic" and self.x_thresholds is not None:
            result = np.interp(
                probabilities.reshape(-1),
                self.x_thresholds.astype(np.float64),
                self.y_thresholds.astype(np.float64),
            )
            return np.clip(result, 0.0, 1.0).reshape(probabilities.shape).astype(np.float32)
        values = _sigmoid(self.slope * _logit(probabilities) + self.intercept)
        return values.astype(np.float32)

    def state_dict(self):
        return {
            "method": self.method,
            "slope": float(self.slope),
            "intercept": float(self.intercept),
            "x_thresholds": None if self.x_thresholds is None else self.x_thresholds.copy(),
            "y_thresholds": None if self.y_thresholds is None else self.y_thresholds.copy(),
        }

    @classmethod
    def from_state_dict(cls, state):
        instance = cls()
        instance.method = str(state.get("method", "platt"))
        instance.slope = float(state.get("slope", 1.0))
        instance.intercept = float(state.get("intercept", 0.0))
        if state.get("x_thresholds") is not None:
            instance.x_thresholds = np.asarray(state["x_thresholds"], dtype=np.float32)
            instance.y_thresholds = np.asarray(state["y_thresholds"], dtype=np.float32)
        return instance


def savgol_smooth(probability, window=7, poly=2):
    values = np.asarray(probability, dtype=np.float64).reshape(-1)
    steps = values.shape[0]
    if steps < 3:
        return values.astype(np.float32)
    chosen = int(min(window, steps if steps % 2 == 1 else steps - 1))
    if chosen < 3:
        return values.astype(np.float32)
    poly = int(min(poly, chosen - 1))
    smoothed = savgol_filter(values, chosen, poly, mode="interp")
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)


def hysteresis_smooth(probability, high, low):
    """Edge-preserving hysteresis filter over a smoothed probability stream."""
    values = np.asarray(probability, dtype=np.float64).reshape(-1)
    low = float(low)
    high = float(max(high, low + 0.05))
    state = False
    output = np.empty_like(values)
    for index in range(values.shape[0]):
        value = float(values[index])
        if not state and value >= high:
            state = True
        elif state and value <= low:
            state = False
        output[index] = value if state else min(value, low)
    return np.clip(output, 0.0, 1.0).astype(np.float32)


@njit(cache=True)
def semi_markov_viterbi(
    probabilities,
    high_thresh,
    low_thresh,
    entry_cost,
    exit_cost,
    duration_prior,
    min_len,
    duration,
):
    """Semi-Markov segment Viterbi with duration prior and hysteresis."""
    steps = probabilities.shape[0]
    if steps == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if high_thresh < low_thresh + 0.05:
        high_thresh = low_thresh + 0.05
    neg_inf = -1.0e15
    log_p = np.empty(steps, dtype=np.float64)
    log_q = np.empty(steps, dtype=np.float64)
    for index in range(steps):
        value = min(max(probabilities[index], 1e-5), 1.0 - 1e-5)
        log_p[index] = np.log(value)
        log_q[index] = np.log(1.0 - value)
    prefix_p = np.zeros(steps + 1, dtype=np.float64)
    for index in range(steps):
        prefix_p[index + 1] = prefix_p[index] + log_p[index]
    # First index where a low-threshold break stops a slacking segment.
    first_low = np.full(steps + 1, steps, dtype=np.int64)
    next_break = steps
    for index in range(steps - 1, -1, -1):
        if probabilities[index] < low_thresh:
            next_break = index
        first_low[index] = next_break
    best0 = np.full(steps + 1, neg_inf, dtype=np.float64)
    best1 = np.full(steps + 1, neg_inf, dtype=np.float64)
    back0 = np.zeros(steps + 1, dtype=np.int32)
    back1 = np.zeros(steps + 1, dtype=np.int64)
    best0[0] = 0.0
    for index in range(1, steps + 1):
        emission0 = log_q[index - 1]
        stay0 = best0[index - 1] + emission0
        from1 = best1[index - 1] - exit_cost + emission0
        if from1 > stay0:
            best0[index] = from1
            back0[index] = 1
        else:
            best0[index] = stay0
            back0[index] = 0
        if probabilities[index - 1] < low_thresh:
            continue
        end = index
        limit = first_low[0] if first_low[0] < end else end
        # Try every valid segment start with length >= min_len.
        for start in range(0, index - min_len + 1):
            length = index - start
            if start > 0:
                if probabilities[start] < high_thresh:
                    continue
            else:
                if probabilities[0] < high_thresh:
                    continue
            if first_low[start] < end:
                continue
            if best0[start] <= neg_inf * 0.5:
                continue
            candidate = (
                best0[start]
                - entry_cost
                - exit_cost
                + duration_prior * np.log(float(length))
                + (prefix_p[end] - prefix_p[start])
            )
            if candidate > best1[index]:
                best1[index] = candidate
                back1[index] = start
                if length >= min_len and start > -1:
                    pass
    mask = np.zeros(steps, dtype=np.bool_)
    state = 1 if best1[steps] > best0[steps] else 0
    position = steps
    while position > 0:
        if state == 1:
            start = int(back1[position])
            if start >= position:
                break
            for index in range(start, position):
                mask[index] = True
            position = start
            state = 0
        else:
            if back0[position] == 1:
                position -= 1
                state = 1
            else:
                position -= 1
                state = 0
    segments = []
    index = 0
    while index < steps:
        if not mask[index]:
            index += 1
            continue
        end = index
        while end < steps and mask[end]:
            end += 1
        start_value = min(max(float(index), 0.0), float(duration))
        stop_value = min(max(float(end), 0.0), float(duration))
        if stop_value > start_value:
            segments.append((start_value, stop_value))
        index = end
    output = np.zeros((len(segments), 2), dtype=np.float64)
    for row in range(len(segments)):
        output[row, 0] = segments[row][0]
        output[row, 1] = segments[row][1]
    return output


def snap_boundaries(segments, probabilities, duration, radius=1):
    """Snap each boundary by up to +/-1 s to the strongest local change point."""
    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    steps = values.shape[0]
    duration = float(duration)
    output = []
    for start, end in segments:
        snapped_start = float(start)
        snapped_end = float(end)
        if steps > 1:
            change = np.zeros(steps, dtype=np.float64)
            change[1:] = np.abs(values[1:] - values[:-1])
            if 0 < start < steps:
                lo = int(max(1, start - radius))
                hi = int(min(steps - 1, start + radius))
                if hi >= lo:
                    snapped_start = float(lo + int(np.argmax(change[lo:hi + 1])))
            if 0 < end < steps:
                lo = int(max(1, end - radius))
                hi = int(min(steps - 1, end + radius))
                if hi >= lo:
                    snapped_end = float(lo + int(np.argmax(change[lo:hi + 1])))
        snapped_start = min(max(snapped_start, 0.0), duration)
        snapped_end = min(max(snapped_end, 0.0), duration)
        if snapped_end <= snapped_start:
            snapped_start = min(max(float(start), 0.0), duration)
            snapped_end = min(max(float(end), 0.0), duration)
        if snapped_end > snapped_start:
            output.append([round(snapped_start, 3), round(snapped_end, 3)])
    return output


def moving_average_smooth(probability, window=3):
    """Centered moving average with edge replication (no boundary drop)."""
    values = np.asarray(probability, dtype=np.float64).reshape(-1)
    steps = values.shape[0]
    window = int(window)
    if steps < 2 or window < 2:
        return values.astype(np.float32)
    window = min(window, steps)
    half = window // 2
    padded = np.pad(values, (half, window - 1 - half), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    smoothed = np.convolve(padded, kernel, mode="valid")
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)


@njit(cache=True)
def _simple_video_score(
    probabilities, duration, threshold, min_len, smooth_window, starts, ends
):
    """Match decode_threshold and return (overlap, predicted_length)."""
    steps = probabilities.shape[0]
    if steps == 0:
        return 0.0, 0.0
    window = int(smooth_window)
    if window < 1:
        window = 1
    if window > steps:
        window = steps
    half = window // 2
    right = window - 1 - half
    limit = steps
    if duration > 0.0:
        ceil_duration = int(np.ceil(duration))
        if ceil_duration < limit:
            limit = ceil_duration
    found = 0.0
    predicted = 0.0
    index = 0
    while index < limit:
        # Centred mean with edge replication, matching moving_average_smooth.
        total = 0.0
        count = 0
        start_index = index - half
        stop_index = index + right
        for offset in range(start_index, stop_index + 1):
            position = offset
            if position < 0:
                position = 0
            elif position >= steps:
                position = steps - 1
            total += probabilities[position]
            count += 1
        value = total / count
        if value < threshold:
            index += 1
            continue
        end = index + 1
        while end < limit:
            total_end = 0.0
            count_end = 0
            for offset in range(end - half, end + right + 1):
                position = offset
                if position < 0:
                    position = 0
                elif position >= steps:
                    position = steps - 1
                total_end += probabilities[position]
                count_end += 1
            if total_end / count_end < threshold:
                break
            end += 1
        if end - index >= min_len:
            start_time = round(float(index), 3)
            end_time = float(end)
            if duration > 0.0 and end_time > duration:
                end_time = duration
            end_time = round(end_time, 3)
            if end_time > start_time:
                predicted += end_time - start_time
                for other in range(starts.shape[0]):
                    low_edge = start_time
                    high_edge = end_time
                    if starts[other] > low_edge:
                        low_edge = starts[other]
                    if ends[other] < high_edge:
                        high_edge = ends[other]
                    if high_edge > low_edge:
                        found += high_edge - low_edge
        index = end
    return found, predicted


@njit(cache=True)
def simple_score_grid(
    probabilities,
    video_offsets,
    durations,
    truth_starts,
    truth_ends,
    truth_offsets,
    gate_probabilities,
    gate_grid,
    threshold_grid,
    minlen_grid,
    smooth_grid,
):
    """Competition F1 grid for the deployed simple threshold decoder."""
    shape = (
        gate_grid.shape[0],
        threshold_grid.shape[0],
        minlen_grid.shape[0],
        smooth_grid.shape[0],
    )
    scores = np.zeros(shape, dtype=np.float64)
    videos = video_offsets.shape[0] - 1
    for a in range(shape[0]):
        gate_threshold = gate_grid[a]
        for b in range(shape[1]):
            threshold = threshold_grid[b]
            for c in range(shape[2]):
                min_len = int(minlen_grid[c])
                for d in range(shape[3]):
                    smooth_window = int(smooth_grid[d])
                    found = 0.0
                    predicted_length = 0.0
                    actual_length = 0.0
                    for video in range(videos):
                        start_offset = video_offsets[video]
                        stop_offset = video_offsets[video + 1]
                        starts = truth_starts[
                            truth_offsets[video]:truth_offsets[video + 1]
                        ]
                        ends = truth_ends[
                            truth_offsets[video]:truth_offsets[video + 1]
                        ]
                        for other in range(starts.shape[0]):
                            actual_length += ends[other] - starts[other]
                        if gate_probabilities[video] >= gate_threshold:
                            video_found, video_predicted = _simple_video_score(
                                probabilities[start_offset:stop_offset],
                                durations[video],
                                threshold,
                                min_len,
                                smooth_window,
                                starts,
                                ends,
                            )
                            found += video_found
                            predicted_length += video_predicted
                    total = actual_length + predicted_length
                    if total <= 0.0:
                        scores[a, b, c, d] = 1.0
                    else:
                        scores[a, b, c, d] = 2.0 * found / total
    return scores


def decode_threshold(probability, duration, threshold=0.10, min_len=2,
                     smooth_window=3):
    """Simple, stable decoder: smooth and threshold calibrated probabilities."""
    values = moving_average_smooth(probability, smooth_window).astype(
        np.float64
    )
    if values.shape[0] == 0:
        return []
    duration = float(duration)
    if duration <= 0:
        duration = float(values.shape[0])
    limit = min(values.shape[0], int(np.ceil(duration)))
    mask = values[:limit] >= float(threshold)
    segments = []
    index = 0
    while index < limit:
        if not mask[index]:
            index += 1
            continue
        end = index + 1
        while end < limit and mask[end]:
            end += 1
        if end - index >= int(min_len):
            start_time = float(index)
            end_time = min(float(end), duration)
            if end_time > start_time:
                segments.append([round(start_time, 3), round(end_time, 3)])
        index = end
    return segments


def decode_semi_markov(
    probability,
    params,
    duration,
    gate_probability=None,
    gate_threshold=0.0,
    smooth=True,
    snap=True,
):
    """Wrapper with hysteresis gap enforcement and boundary snapping."""
    values = np.asarray(probability, dtype=np.float64).reshape(-1)
    if values.shape[0] == 0:
        return []
    if gate_probability is not None and float(gate_probability) < float(gate_threshold):
        return []
    high, low, entry_cost, exit_cost, duration_prior, min_len = params
    high = float(high)
    low = float(low)
    if high < low + 0.05:
        high = low + 0.05
    if smooth:
        values = savgol_smooth(values, window=7, poly=2).astype(np.float64)
        values = hysteresis_smooth(values, high, low).astype(np.float64)
    segments = semi_markov_viterbi(
        np.ascontiguousarray(values),
        high,
        low,
        float(entry_cost),
        float(exit_cost),
        float(duration_prior),
        int(min_len),
        float(duration),
    )
    result = [[float(start), float(end)] for start, end in segments]
    if snap:
        result = snap_boundaries(result, values, duration, radius=1)
    return result
