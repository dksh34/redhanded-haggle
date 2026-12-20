"""Sub-engine 15-16: pure NumPy DilatedSwiGLU TCN + BiGRU refiner.

Torch training classes live in ``handy_mechanics.torch_refiner`` so this
module never imports torch.
"""

import numpy as np


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _rms_norm(values, weight, eps=1e-6):
    variance = (values * values).mean(axis=-1, keepdims=True)
    return values / np.sqrt(variance + eps) * weight


def _conv1d(values, weight, bias, dilation=1):
    """Conv1d over [T, C] matching torch weight layout [out, in, k]."""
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
        segment = padded[start:start + steps]
        output = output + segment @ weight[:, :, k].T.astype(np.float32)
    return output.astype(np.float32)


def _gru_forward(values, weights, suffix="", reverse=False):
    """Single-direction GRU matching PyTorch's gate order and math."""
    raw_hh = weights["gru.weight_hh_l0" + suffix]
    hidden = raw_hh.shape[1]
    w_ih = weights["gru.weight_ih_l0" + suffix].T.astype(np.float32)
    w_hh = raw_hh.T.astype(np.float32)
    b_ih = weights["gru.bias_ih_l0" + suffix].astype(np.float32)
    b_hh = weights["gru.bias_hh_l0" + suffix].astype(np.float32)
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


def numpy_refiner_forward(weights, inputs, dilations=(1, 2, 4, 8)):
    """Run the refiner forward pass with NumPy only.

    ``weights`` is the flat state-dict mapping from ``refiner_state_dict``.
    Returns ``(frame_probability, gate_probability)``.
    """
    values = np.asarray(inputs, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    steps = values.shape[0]
    if steps == 0:
        return np.zeros(0, dtype=np.float32), 0.0
    sequence = _conv1d(
        values,
        weights["input_projection.weight"],
        weights["input_projection.bias"],
        dilation=1,
    )
    block_index = 0
    dilation_values = list(dilations)
    while True:
        prefix = "blocks.%d." % block_index
        if prefix + "value.weight" not in weights:
            break
        dilation = (
            int(dilation_values[block_index])
            if block_index < len(dilation_values)
            else 1
        )
        hidden = _rms_norm(sequence, weights[prefix + "norm.weight"])
        value = _conv1d(
            hidden,
            weights[prefix + "value.weight"],
            weights[prefix + "value.bias"],
            dilation=dilation,
        )
        gate = _sigmoid(
            _conv1d(
                hidden,
                weights[prefix + "gate.weight"],
                weights[prefix + "gate.bias"],
                dilation=dilation,
            )
        )
        mixed = _conv1d(
            value * gate,
            weights[prefix + "out.weight"],
            weights[prefix + "out.bias"],
            dilation=1,
        )
        sequence = sequence + mixed
        block_index += 1
    sequence = _rms_norm(sequence, weights["norm.weight"])
    forward = _gru_forward(sequence, weights, suffix="")
    reverse = _gru_forward(sequence, weights, suffix="_reverse", reverse=True)
    sequence = np.concatenate([forward, reverse], axis=1)
    frame_logits = sequence @ weights["frame_head.weight"].reshape(-1).astype(
        np.float32
    ) + float(weights["frame_head.bias"].reshape(-1)[0])
    mean_pool = sequence.mean(axis=0)
    max_pool = sequence.max(axis=0)
    pooled = np.concatenate([mean_pool, max_pool])
    gate_logit = float(
        pooled @ weights["gate_head.weight"].reshape(-1).astype(np.float32)
        + float(weights["gate_head.bias"].reshape(-1)[0])
    )
    return _sigmoid(frame_logits).astype(np.float32), float(_sigmoid(gate_logit))
