import pytest
import torch
from torch import nn
from torch.nn import functional as F

from liquidlilly.quantization import GROUP, Int8Linear, quantize_language


def test_group_precision_and_storage():
    rng = torch.Generator().manual_seed(42)
    weight = torch.randn(32, 3 * GROUP, generator=rng)
    weight[:, :GROUP] = 0
    weight[:, GROUP : 2 * GROUP] *= 1e-4
    layer = Int8Linear(weight)
    assert layer.packed.dtype == torch.int8
    assert sum(b.nbytes for b in layer.buffers()) < 0.55 * weight.bfloat16().nbytes
    assert not list(layer.parameters())
    restored = layer(torch.eye(weight.shape[1])).T
    error = (restored - weight).view(32, 3, GROUP).abs().amax(-1)
    maximum = weight.view(32, 3, GROUP).abs().amax(-1)
    assert torch.all(error <= maximum / 254 + 1e-8)


def test_only_large_bias_free_projections_are_replaced():
    table = nn.Embedding(512, GROUP)
    gate = nn.Linear(GROUP, 16, bias=False)
    biased = nn.Linear(GROUP, 512)
    projection = nn.Linear(GROUP, 512, bias=False)
    model = nn.ModuleList([table, gate, biased, nn.Sequential(projection)])
    quantize_language(model)
    assert list(model.children())[:3] == [table, gate, biased]
    assert isinstance(model[3][0], Int8Linear)
    x = torch.randn(1, 12, GROUP, generator=torch.Generator().manual_seed(1))
    expected = projection(x)
    assert (model[3](x) - expected).norm() < 0.01 * expected.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("width", [2048, 7680])
def test_cuda_single_token(width):
    rng = torch.Generator(device="cuda").manual_seed(42)
    layer = Int8Linear(torch.randn(512, width, generator=rng, device="cuda"))
    x = torch.randn(1, 1, width, generator=rng, device="cuda", dtype=torch.bfloat16)
    weight = (layer.packed.view(512, -1, GROUP) * layer.scale).view(512, width)
    expected = F.linear(x.float(), weight)
    result = layer(x)
    assert result.dtype == x.dtype
    assert (result.float() - expected).norm() < 0.004 * expected.norm()

    sequence = x.repeat(1, 12, 1)
    torch.testing.assert_close(layer(sequence), F.linear(sequence, weight.bfloat16()))
