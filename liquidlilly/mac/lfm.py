"""Streaming LFM2 hearing and LFM3 decoding on Apple silicon."""

import mlx.core as mx
import mlx.nn as nn
import torch

from ..quantization import GROUP

BF = mx.bfloat16


def grouped(packed, scale):
    w = (packed.view(mx.uint8) ^ 128).view(mx.uint32)
    s = scale.squeeze(-1)
    return w, s, -128 * s


class Weights:
    def __init__(self, module):
        self.w = {k: mx.array(v) for k, v in module.state_dict().items()}
        for name in list(self.w):
            if name.endswith(".packed"):
                key = name.removesuffix(".packed")
                self.w[key] = grouped(self.w.pop(name), self.w.pop(key + ".scale"))
        mx.eval(self.w)

    def linear(self, x, name):
        if name in self.w:
            return mx.quantized_matmul(x, *self.w[name], group_size=GROUP, bits=8).astype(
                x.dtype
            )
        out = x @ self.w[name + ".weight"].T
        bias = self.w.get(name + ".bias")
        return out if bias is None else out + bias

    def norm(self, x, name):
        return mx.fast.rms_norm(x, self.w[name + ".weight"], eps=1e-5)

    def layer_norm(self, x, name):
        return mx.fast.layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"], 1e-5)


class Lfm(Weights):
    def __init__(self, module, *, hearing=False):
        super().__init__(module)
        self.hearing = hearing
        self.cfg = cfg = module.config
        self.dim = cfg.hidden_size // cfg.num_attention_heads
        self.freqs = {}
        for kind in set(cfg.layer_types) - {"conv"}:
            attr = "inv_freq" if hearing else kind + "_inv_freq"
            inv = mx.array(getattr(module.rotary_emb, attr)).astype(mx.float32)
            self.freqs[kind] = mx.reciprocal(inv)
        self.reset()

    def reset(self):
        self.length = 0
        self.states = [None] * len(self.cfg.layer_types)

    def rotate(self, x, kind, offset):
        return mx.fast.rope(
            x,
            self.dim,
            traditional=False,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=self.freqs[kind],
        )

    def conv(self, x, name, state):
        b, c, v = mx.split(self.linear(x, name + "in_proj"), 3, axis=-1)
        w = self.w[name + "conv.weight"]
        span = w.shape[-1] - 1
        if state is None:
            state = mx.zeros((x.shape[0], span, x.shape[-1]), dtype=x.dtype)
        values = mx.concatenate([state, b * v], axis=1)
        y = mx.conv1d(values, w.transpose(0, 2, 1), groups=w.shape[0])
        return self.linear(c * y, name + "out_proj"), values[:, -span:]

    def attention(self, x, name, kind, state):
        batch, size, _ = x.shape

        def project(part):
            z = self.linear(x, name + part + "_proj")
            return z.reshape(batch, size, -1, self.dim).transpose(0, 2, 1, 3)

        norm = "_layernorm" if self.hearing else "_norm"
        q = self.rotate(self.norm(project("q"), name + "q" + norm), kind, self.length)
        k = self.rotate(self.norm(project("k"), name + "k" + norm), kind, self.length)
        v = project("v")
        if state is not None:
            k = mx.concatenate([state[0], k], axis=2)
            v = mx.concatenate([state[1], v], axis=2)
        if self.hearing:
            k, v = k[:, :, -self.window :], v[:, :, -self.window :]
        window = self.cfg.sliding_window if kind == "sliding_attention" else -1
        z = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.dim**-0.5, mask="causal", window_size=window
        ).transpose(0, 2, 1, 3)
        if not self.hearing:
            z = z * mx.sigmoid(self.linear(x, name + "gate_proj"))[..., None]
        out = name + ("out_proj" if self.hearing else "o_proj")
        return self.linear(z.reshape(batch, size, -1), out), (k, v)

    def run(self, x):
        for i, kind in enumerate(self.cfg.layer_types):
            p = f"layers.{i}."
            z = self.norm(x, p + "operator_norm")
            if kind == "conv":
                z, self.states[i] = self.conv(z, p + "conv.", self.states[i])
            else:
                z, self.states[i] = self.attention(z, p + "self_attn.", kind, self.states[i])
            x = x + (z if self.hearing else self.norm(z, p + "post_operator_norm"))
            z = self.norm(x, p + "ffn_norm")
            f = p + "feed_forward."
            z = nn.silu(self.linear(z, f + "w1")) * self.linear(z, f + "w3")
            z = self.linear(z, f + "w2")
            x = x + (z if self.hearing else self.norm(z, p + "post_ffn_norm"))
        self.length += x.shape[1]
        return self.norm(x[:, -1:], "embedding_norm")


class Hearing:
    def __init__(self, model, extractor):
        encoder = model.audio_encoder
        self.lfm = Lfm(encoder.lfm, hearing=True)
        self.lfm.window = encoder.config.sliding_window
        self.project = Weights(model.audio_projector)
        self.down = Weights(encoder.downsample)
        self.ext = extractor
        self.hann = torch.hann_window(extractor.win_length)
        self.filters = torch.from_numpy(extractor.mel_filters).float().T
        self.reset()

    def reset(self):
        self.lfm.reset()
        self.mels = None
        self.tail = torch.zeros(2, self.ext.n_fft - self.ext.hop_length)

    def __call__(self, samples):
        ext = self.ext
        pair = torch.cat((self.tail, samples), 1)
        self.tail = pair[:, -self.tail.shape[1] :]
        spectrum = torch.stft(
            pair,
            ext.n_fft,
            ext.hop_length,
            ext.win_length,
            self.hann,
            center=False,
            return_complex=True,
        )
        log = (self.filters @ spectrum.abs().square()).log10().clamp(min=ext.log_floor)
        mel = mx.array((log + ext.normalization_offset) / ext.normalization_divisor).astype(BF)
        x = mel if self.mels is None else mx.concatenate([self.mels, mel], -1)
        self.mels = mel
        x = x[..., None]
        w = self.down.w
        for suffix in ("in", "mid", "end"):
            p = "conv_" + suffix
            weight = w[p + ".weight"].transpose(0, 2, 3, 1)
            x = mx.conv2d(x, weight, stride=2, padding=1, groups=x.shape[-1]) + w[p + ".bias"]
            if suffix != "in":
                p = "lin_" + suffix
                x = x @ w[p + ".weight"][:, :, 0, 0].T + w[p + ".bias"]
            x = nn.silu(x)
        x = x[:, :, -1, :].transpose(0, 2, 1).reshape(2, 1, -1)
        x = x @ w["lin_out.weight"][:, :, 0].T + w["lin_out.bias"]
        p = self.project
        x = p.layer_norm(self.lfm.run(x), "layer_norm")
        return mx.split(p.linear(nn.gelu(p.linear(x, "linear_1")), "linear_2"), 2)


class Decode(Lfm):
    def __init__(self, module, capacity=4096):
        super().__init__(module)
        self.index = range(capacity)

    def prefill(self, prefix):
        self.reset()
        self.anchor = None
        self.token = None
        self.run(prefix)
        mx.eval(self.states)

    def mark(self):
        self.anchor = self.length, self.states.copy(), self.token

    def step(self, audio):
        x = audio if self.token is None else mx.concatenate((self.token, audio), axis=1)
        return self.run(x)

    def refresh_from(self, x):
        self.length, states, self.token = self.anchor
        self.states = states.copy()
        self.step(x[:, :-1])
        self.token = x[:, -1:]

    def slide(self, pinned, drop=512):
        def rebase(states):
            for i, kind in enumerate(self.cfg.layer_types):
                if kind != "conv":
                    k, v = states[i]
                    tail = k[:, :, pinned + drop :]
                    angle = -drop / self.freqs[kind]
                    a, b = mx.split(tail.astype(mx.float32), 2, axis=-1)
                    c, s = mx.cos(angle), mx.sin(angle)
                    tail = mx.concatenate([a * c - b * s, b * c + a * s], -1).astype(k.dtype)
                    states[i] = (
                        mx.concatenate([k[:, :, :pinned], tail], 2),
                        mx.concatenate([v[:, :, :pinned], v[:, :, pinned + drop :]], 2),
                    )

        self.length -= drop
        rebase(self.states)
        if self.anchor is not None:
            length, states, token = self.anchor
            if length >= pinned + drop:
                rebase(states)
                self.anchor = (length - drop, states, token)
            else:
                self.anchor = None
