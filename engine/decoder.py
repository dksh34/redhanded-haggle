"""Numba-compiled hysteresis Viterbi decoder."""

import numpy as np
from numba import njit


@njit(cache=True)
def viterbi_decode(probabilities, high_thresh, low_thresh, switch_cost, min_len, duration):
    steps = probabilities.shape[0]
    dp = np.zeros((steps, 2), dtype=np.float32)
    back = np.zeros((steps, 2), dtype=np.int32)
    dp[0, 0] = 0.0
    dp[0, 1] = np.log(max(probabilities[0], 1e-6)) - np.log(max(1.0 - probabilities[0], 1e-6))

    for index in range(1, steps):
        value = np.log(max(probabilities[index], 1e-6)) - np.log(max(1.0 - probabilities[index], 1e-6))
        stay0 = dp[index - 1, 0]
        switch1 = dp[index - 1, 0] - switch_cost
        if dp[index - 1, 1] - switch_cost > dp[index - 1, 0]:
            dp[index, 0] = dp[index - 1, 1] - switch_cost
            back[index, 0] = 1
        else:
            dp[index, 0] = stay0
            back[index, 0] = 0
        stay1 = dp[index - 1, 1] + value
        switch0 = dp[index - 1, 0] + value - switch_cost
        if switch0 > stay1:
            dp[index, 1] = switch0
            back[index, 1] = 0
        else:
            dp[index, 1] = stay1
            back[index, 1] = 1

    state = 1 if dp[steps - 1, 1] > dp[steps - 1, 0] else 0
    mask = np.zeros(steps, dtype=np.bool_)
    for index in range(steps - 1, -1, -1):
        mask[index] = state == 1
        state = back[index, state]

    for index in range(1, steps):
        if mask[index] and not mask[index - 1]:
            pass

    segments = []
    index = 0
    while index < steps:
        if not mask[index]:
            index += 1
            continue
        end = index
        while end < steps and mask[end]:
            end += 1
        if end - index >= min_len:
            start = min(float(index), float(duration))
            stop = min(float(end), float(duration))
            if stop > start:
                segments.append([round(start, 3), round(stop, 3)])
        index = end
    return segments
