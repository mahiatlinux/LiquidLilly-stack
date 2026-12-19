"""Weight-only INT8 for the merged LFM3 language model."""

import torch
from torch import nn
from torch.nn import functional as F

GROUP = 64


class Int8Linear(nn.Module):
    @torch.no_grad()
    def __init__(self, weight):
        super().__init__()
        rows, width = weight.shape
        groups = weight.float().reshape(rows, width // GROUP, GROUP)
        scale = groups.abs().amax(-1, keepdim=True) / 127
        scale.masked_fill_(scale == 0, 1)
        packed = (groups / scale).round().to(torch.int8)
        self.register_buffer("packed", packed.view(rows, width).contiguous())
        self.register_buffer("scale", scale.contiguous())

    def forward(self, x):
        rows, width = self.packed.shape
        if x.shape[-1] != width:
            raise ValueError("Unexpected projection input width")
        if x.is_cuda:
            from .cuda_int8 import linear

            return linear(x, self.packed, self.scale)
        weight = self.packed.view(rows, -1, GROUP) * self.scale
        return F.linear(x, weight.view(rows, width).to(x.dtype))


def quantize_language(model):
    """Replace large projections only, leaving the tied table and small gates intact."""
    for name, layer in model.named_children():
        if isinstance(layer, nn.Linear):
            if (
                layer.bias is None
                and layer.out_features >= 512
                and layer.in_features % GROUP == 0
            ):
                setattr(model, name, Int8Linear(layer.weight))
        else:
            quantize_language(layer)
