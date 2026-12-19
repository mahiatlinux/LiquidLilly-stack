"""Weight-only INT8 for the merged LFM3 language model."""

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

GROUP = 64


@triton.jit
def _matvec(
    x, weight, scale, out, width: tl.constexpr, block: tl.constexpr, group: tl.constexpr
):
    # One program per output channel. Keep the unscaled dot products in FP32.
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    a = tl.load(x + cols, cols < width, 0).to(tl.float32)
    b = tl.load(weight + row * width + cols, cols < width, 0).to(tl.float32)
    dots = tl.sum(tl.reshape(a * b, (block // group, group)), axis=1)
    groups = tl.arange(0, block // group)
    scales = tl.load(scale + row * (width // group) + groups, groups < width // group, 0)
    tl.store(out + row, tl.sum(dots * scales, axis=0))


@triton.jit
def _unpack(weight, scale, out, size, group: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.load(weight + idx, idx < size, 0).to(tl.float32)
    scales = tl.load(scale + idx // group, idx < size, 0)
    tl.store(out + idx, values * scales, idx < size)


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
        if not x.is_cuda:
            weight = self.packed.view(rows, -1, GROUP) * self.scale
            return F.linear(x, weight.view(rows, width).to(x.dtype))
        if x.numel() == width and x.is_contiguous():
            out = x.new_empty(*x.shape[:-1], rows)
            _matvec[(rows,)](
                x, self.packed, self.scale, out, width, triton.next_power_of_2(width), GROUP
            )
            return out
        # Prefill and interruption recovery reuse each projection across many
        # tokens. Unpack just this matrix into BF16 without a full FP32 copy.
        weight = x.new_empty(rows, width)
        size = rows * width
        block = 1024
        _unpack[(triton.cdiv(size, block),)](
            self.packed, self.scale, weight, size, GROUP, block
        )
        return F.linear(x, weight)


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
