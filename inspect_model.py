"""Inspect the MobileNetV3 small backbone used by RedHandedNet.

Prints stage structure, channel dimensions, spatial strides, and parameter
counts before and after the selective-freezing surgery.
"""

import argparse
import os

import timm
import torch
from torch import nn

BACKBONE = "mobilenetv3_small_050.lamb_in1k"
HF_BACKBONE = "timm/mobilenetv3_small_050.lamb_in1k"
OUT_INDICES = (2, 3, 4)
FROZEN_PREFIXES = ("conv_stem", "bn1", "blocks.0", "blocks.1")


def count_parameters(module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def module_param_rows(model):
    rows = []
    for name, module in model.named_children():
        total, trainable = count_parameters(module)
        rows.append((name, module.__class__.__name__, total, trainable))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Inspect MobileNetV3 backbone")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--img-size", type=int, default=160)
    args = parser.parse_args()

    pretrained = not args.no_pretrained
    model = timm.create_model(
        BACKBONE,
        pretrained=pretrained,
        features_only=True,
        out_indices=OUT_INDICES,
    )
    model.eval()

    print("Backbone: %s" % BACKBONE)
    print("HF model id: %s" % HF_BACKBONE)
    print("Class: %s" % model.__class__.__name__)
    print("Pretrained: %s" % pretrained)
    print("Feature info channels: %s" % model.feature_info.channels())
    print("Feature info reductions: %s" % model.feature_info.reduction())

    print("\nTop-level children:")
    for name, cls_name, total, trainable in module_param_rows(model):
        print(
            "  %-16s %-28s params=%9d trainable=%9d"
            % (name, cls_name, total, trainable)
        )

    print("\nBlocks:")
    blocks = getattr(model, "blocks", None)
    if blocks is not None:
        for index, block in enumerate(blocks):
            total, trainable = count_parameters(block)
            print(
                "  blocks[%d] %-34s params=%8d trainable=%8d"
                % (index, block.__class__.__name__, total, trainable)
            )

    print("\nSelective freezing:")
    frozen_total = 0
    for name, parameter in model.named_parameters():
        should_freeze = any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in FROZEN_PREFIXES
        )
        parameter.requires_grad = not should_freeze
        if should_freeze:
            frozen_total += parameter.numel()

    total, trainable = count_parameters(model)
    print("  Frozen prefixes: %s" % (FROZEN_PREFIXES,))
    print("  Total parameters: %d" % total)
    print("  Frozen parameters: %d" % (total - trainable))
    print("  Trainable parameters: %d" % trainable)

    print("\nForward stage shapes at %dx%d:" % (args.img_size, args.img_size))
    captured = {}

    def hook(name):
        def inner(module, inputs, output):
            captured[name] = tuple(output.shape)
        return inner

    handles = []
    for name, module in model.named_children():
        handles.append(module.register_forward_hook(hook(name)))
    if blocks is not None:
        for index, block in enumerate(blocks):
            handles.append(block.register_forward_hook(hook("blocks.%d" % index)))
    dummy = torch.randn(1, 3, args.img_size, args.img_size)
    with torch.no_grad():
        outputs = model(dummy)
    for handle in handles:
        handle.remove()

    for name, shape in captured.items():
        if name in ("conv_stem", "bn1", "blocks") or name.startswith("blocks."):
            print("  %-12s %s" % (name, shape))
    for index, output in enumerate(outputs):
        print(
            "  out_indices[%d]=%d shape=%s"
            % (OUT_INDICES[index], OUT_INDICES[index], tuple(output.shape))
        )

    checkpoint_bytes = trainable * 4 + frozen_total * 4
    print("\nApproximate full-precision parameter bytes: %.2f MB" % (checkpoint_bytes / 1e6))


if __name__ == "__main__":
    main()
