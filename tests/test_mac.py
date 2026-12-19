import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from liquidlilly.quantization import GROUP, Int8Linear
from liquidlilly.yield_head import YieldHead

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Apple silicon")


@pytest.mark.parametrize("size", [1, 2, 12])
def test_signed_int8_projection(size):
    import mlx.core as mx

    from liquidlilly.mac.lfm import Weights

    rng = torch.Generator().manual_seed(123)
    layer = Int8Linear(torch.randn(512, GROUP * 4, generator=rng))
    module = torch.nn.Sequential(layer)
    weights = Weights(module)
    x = torch.randn(1, size, GROUP * 4, generator=rng)
    actual = weights.linear(mx.array(x), "0")
    np.testing.assert_allclose(np.array(actual), layer(x).numpy(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("frames", [1, 21, 37])
def test_interrupt_classifier_matches_torch(frames):
    import mlx.core as mx

    from liquidlilly.mac.frame import Policy

    torch.manual_seed(443)
    model = YieldHead(inputs=16, width=32, ff=64, heads=2).eval()
    history = torch.randn(1, frames, 48)
    with torch.no_grad():
        expected = model(*history.chunk(3, -1))[0, -1].item()
    assert Policy(model)(mx.array(history)).item() == pytest.approx(expected, abs=1e-5)


def test_slide_rebases_live_and_interruption_keys():
    import mlx.core as mx

    from liquidlilly.mac.lfm import Decode

    lm = Decode.__new__(Decode)
    lm.cfg = SimpleNamespace(layer_types=["conv", "full_attention"])
    lm.dim = 32
    lm.freqs = {"full_attention": mx.array([1.0] * 8 + [float("inf")] * 8)}
    values = mx.broadcast_to(
        mx.arange(20, dtype=mx.float32)[None, None, :, None], (1, 1, 20, 32)
    )
    keys = lm.rotate(values, "full_attention", 0)
    lm.token = mx.ones((1, 1, 32))
    lm.length = 14
    lm.states = [lm.token, (keys[:, :, :14], values[:, :, :14])]
    lm.mark()
    lm.states[1] = (keys, values)
    lm.length = 20
    lm.slide(4, 6)
    assert lm.length == 14 and lm.anchor[0] == 8
    for states, length in [(lm.states, 14), (lm.anchor[1], 8)]:
        k, v = states[1]
        expected = mx.concatenate([values[:, :, :4], values[:, :, 10 : length + 6]], 2)
        np.testing.assert_array_equal(np.array(v), np.array(expected))
        np.testing.assert_allclose(
            np.array(k), np.array(lm.rotate(expected, "full_attention", 0)), atol=1e-5
        )


def test_rewind_replays_audio_and_defers_only_the_last_pad():
    import mlx.core as mx

    from liquidlilly.mac import MacConversation
    from liquidlilly.mac.lfm import Decode

    call = MacConversation.__new__(MacConversation)
    call.graph = SimpleNamespace(io=SimpleNamespace(w={"inputs": mx.array([[-1.0]])}))
    call.pending = [mx.array([[[float(i)]]]) for i in range(4)]
    lm = Decode.__new__(Decode)
    lm.anchor = 9, [], mx.array([[[42.0]]])
    replay = []
    lm.run = replay.append
    lm.refresh_from(call.pad_history())
    assert replay[0].flatten().tolist() == [42, 0, -1, 2]
    assert lm.token.item() == -1


def test_vocoder_matches_torch_across_packet_boundaries(tmp_path):
    import mlx.core as mx
    from safetensors.torch import save_file

    from liquidlilly.caramel import Vocoder
    from liquidlilly.mac.voice import Vocoder as MacVocoder

    rng = torch.Generator().manual_seed(712)

    def weights(*shape):
        return torch.randn(*shape, generator=rng) * 0.2

    state = {
        "in0.w": weights(4, 3, 1),
        "in0.b": weights(4),
        "in1.w": weights(8, 1, 4),
        "in1.b": weights(8),
        "b0.sr_scale": torch.ones(1, 1, 8),
        "b0.sr_bias": weights(1, 1, 8),
        "b0.up_a": torch.ones(1, 1, 8),
        "b0.up_w": weights(4, 4, 8),
        "b0.up_b": weights(4),
        "out.a": torch.ones(1, 1, 4),
        "out.w": weights(1, 3, 4),
        "out.b": weights(1),
    }
    for j in range(3):
        p = f"b0.r{j}."
        state[p + "a0"] = torch.ones(1, 1, 4)
        state[p + "a2"] = torch.ones(1, 1, 4)
        state[p + "w1"] = weights(4, 3, 1)
        state[p + "b1"] = weights(4)
        state[p + "w3"] = weights(4, 1, 4)
        state[p + "b3"] = weights(4)
    path = tmp_path / "vocoder.safetensors"
    save_file(state, path)
    reference = Vocoder(path, [2], device="cpu")
    mac = MacVocoder(path, [2])
    for _ in range(4):
        patches = weights(2, 4, 4)
        expected = reference.decode(patches).numpy()
        actual = np.array(mac.decode(mx.array(patches))).flatten()
        np.testing.assert_allclose(actual, expected, atol=1e-5)
