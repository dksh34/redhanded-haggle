"""Sub-engine 15-16: DilatedSwiGLUTCNRefiner and ExactF1SurrogateLoss.

Training can use torch when it is available.  Inference uses the pure NumPy
forward pass below, so ``predict.py`` never imports torch.
"""

import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F

    HAS_TORCH = True
except Exception:  # pragma: no cover - torch is optional at inference
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

_Module = nn.Module if HAS_TORCH else object


class RMSNorm(_Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, inputs):
        variance = inputs.pow(2).mean(dim=-1, keepdim=True)
        normalised = inputs * torch.rsqrt(variance + self.eps)
        return normalised * self.weight


class DilatedSwiGLUBlock(_Module):
    def __init__(self, dim, dilation, dropout=0.1):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.value = nn.Conv1d(
            dim, dim, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.gate = nn.Conv1d(
            dim, dim, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.out = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs):
        hidden = self.norm(inputs.transpose(1, 2)).transpose(1, 2)
        value = self.value(hidden)
        gate = torch.sigmoid(self.gate(hidden))
        mixed = self.dropout(self.out(value * gate))
        return inputs + mixed


class DilatedSwiGLUTCNRefiner(_Module):
    """4-stage dilated SwiGLU conv + BiGRU + frame and video-gate heads."""

    def __init__(self, input_dim, hidden=80, gru_hidden=40, dropout=0.1,
                 dilations=(1, 2, 4, 8)):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.gru_hidden = int(gru_hidden)
        self.dilations = tuple(int(value) for value in dilations)
        self.input_projection = nn.Conv1d(input_dim, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                DilatedSwiGLUBlock(hidden, dilation, dropout=dropout)
                for dilation in self.dilations
            ]
        )
        self.norm = RMSNorm(hidden)
        self.gru = nn.GRU(
            hidden, gru_hidden, batch_first=True, bidirectional=True
        )
        self.frame_head = nn.Linear(gru_hidden * 2, 1)
        self.gate_head = nn.Linear(gru_hidden * 4, 1)

    def forward(self, inputs, mask=None):
        sequence = inputs.transpose(1, 2)
        sequence = self.input_projection(sequence)
        for block in self.blocks:
            sequence = block(sequence)
        sequence = self.norm(sequence.transpose(1, 2))
        sequence, _ = self.gru(sequence)
        frame_logits = self.frame_head(sequence).squeeze(-1)
        if mask is None:
            mask = torch.ones(
                sequence.shape[:2], dtype=sequence.dtype, device=sequence.device
            )
        weights = mask.unsqueeze(-1)
        mean_pool = (sequence * weights).sum(dim=1) / weights.sum(dim=1).clamp(
            min=1.0
        )
        masked = sequence.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
        max_pool = masked.max(dim=1).values
        gate_logit = self.gate_head(
            torch.cat([mean_pool, max_pool], dim=-1)
        ).squeeze(-1)
        return frame_logits, gate_logit


class ExactF1SurrogateLoss(_Module):
    """Focal BCE + differentiable soft duration-weighted F1 + TV penalty."""

    def __init__(self, gamma=2.0, focal_weight=1.0, dice_weight=1.0,
                 tv_weight=0.15):
        super().__init__()
        self.gamma = float(gamma)
        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.tv_weight = float(tv_weight)

    def forward(self, logits, labels, mask=None, gate_logits=None, gate_labels=None):
        if mask is None:
            mask = torch.ones_like(labels)
        probability = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(
            logits, labels, reduction="none"
        )
        p_t = probability
        focal = (
            torch.clamp(
                torch.log(p_t.clamp_min(1e-6)) * labels
                + torch.log((1.0 - p_t).clamp_min(1e-6)) * (1.0 - labels),
                min=-30.0,
            )
            * -1.0
            * ((1.0 - p_t) * labels + p_t * (1.0 - labels)).pow(self.gamma)
        )
        focal_loss = (focal * mask).sum() / mask.sum().clamp(min=1.0)
        soft_tp = (p_t * labels * mask).sum()
        soft_fp = (p_t * (1.0 - labels) * mask).sum()
        soft_fn = ((1.0 - p_t) * labels * mask).sum()
        soft_f1 = (2.0 * soft_tp + 1e-6) / (
            2.0 * soft_tp + soft_fp + soft_fn + 1e-6
        )
        if labels.shape[1] > 1:
            change = (labels[:, 1:] - labels[:, :-1]).abs()
            prob_change = (p_t[:, 1:] - p_t[:, :-1]).abs()
            pair_mask = mask[:, 1:] * mask[:, :-1]
            tv = (prob_change * (1.0 - change) * pair_mask).sum() / pair_mask.sum().clamp(
                min=1.0
            )
        else:
            tv = logits.sum() * 0.0
        loss = (
            self.focal_weight * focal_loss
            + self.dice_weight * (1.0 - soft_f1)
            + self.tv_weight * tv
        )
        if gate_logits is not None and gate_labels is not None:
            gate_loss = F.binary_cross_entropy_with_logits(
                gate_logits, gate_labels.float()
            )
            loss = loss + 0.5 * gate_loss
        return loss


def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def refiner_state_dict(model):
    state = {
        "input_dim": int(getattr(model, "input_dim", 0)),
        "hidden": int(getattr(model, "hidden", 80)),
        "gru_hidden": int(getattr(model, "gru_hidden", 40)),
        "dilations": [
            int(value) for value in getattr(model, "dilations", (1, 2, 4, 8))
        ],
        "weights": {},
    }
    for name, value in model.state_dict().items():
        state["weights"][name] = value.detach().cpu().numpy().astype("float32")
    return state


def refiner_from_state(state, input_dim=None):
    hidden = int(state.get("hidden", 80))
    gru_hidden = int(state.get("gru_hidden", 40))
    dilations = tuple(state.get("dilations", (1, 2, 4, 8)))
    dim = int(state.get("input_dim", input_dim or 0))
    model = DilatedSwiGLUTCNRefiner(
        dim, hidden=hidden, gru_hidden=gru_hidden, dilations=dilations
    )
    weights = {}
    for name, value in state["weights"].items():
        weights[name] = torch.from_numpy(np.asarray(value, dtype=np.float32))
    model.load_state_dict(weights)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Pure NumPy inference forward pass (no torch import at runtime).
# ---------------------------------------------------------------------------


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _rms_norm(values, weight, eps=1e-6):
    variance = (values * values).mean(axis=-1, keepdims=True)
    return values / np.sqrt(variance + eps) * weight


def _conv1d(values, weight, bias, dilation=1):
    """Conv1d over [T, C] matching torch weight layout [out, in, k]."""
    steps = values.shape[0]
    in_channels = values.shape[1]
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
    hidden = weights["weight_hh_l0" + suffix].shape[1]
    w_ih = weights["weight_ih_l0" + suffix].T.astype(np.float32)
    w_hh = weights["weight_hh_l0" + suffix].T.astype(np.float32)
    b_ih = weights["bias_ih_l0" + suffix].astype(np.float32)
    b_hh = weights["bias_hh_l0" + suffix].astype(np.float32)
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
            gate_inputs[index, 2 * hidden:]
            + r * gates_h[2 * hidden:]
        )
        h = (1.0 - z) * n + z * h
        output[index] = h
    return output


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
        dilation = int(dilation_values[block_index]) if block_index < len(
            dilation_values
        ) else 1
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
