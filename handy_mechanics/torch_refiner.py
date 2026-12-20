"""Torch-only refiner training classes (never imported by predict.py)."""

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, inputs):
        variance = inputs.pow(2).mean(dim=-1, keepdim=True)
        normalised = inputs * torch.rsqrt(variance + self.eps)
        return normalised * self.weight


class DilatedSwiGLUBlock(nn.Module):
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


class DilatedSwiGLUTCNRefiner(nn.Module):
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


class ExactF1SurrogateLoss(nn.Module):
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
        weights[name] = torch.from_numpy(
            __import__("numpy").asarray(value, dtype="float32")
        )
    model.load_state_dict(weights)
    model.eval()
    return model
