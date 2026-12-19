"""Triton kernels for grouped INT8 language projections."""

import triton
import triton.language as tl
from torch.nn import functional as F

from .quantization import GROUP


@triton.jit
def _matvec(
    x, weight, scale, out, width: tl.constexpr, block: tl.constexpr, group: tl.constexpr
):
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


def linear(x, packed, scale):
    rows, width = packed.shape
    if x.numel() == width and x.is_contiguous():
        out = x.new_empty(*x.shape[:-1], rows)
        _matvec[(rows,)](x, packed, scale, out, width, triton.next_power_of_2(width), GROUP)
        return out
    weight = x.new_empty(rows, width)
    size = rows * width
    block = 1024
    _unpack[(triton.cdiv(size, block),)](packed, scale, weight, size, GROUP, block)
    return F.linear(x, weight)
