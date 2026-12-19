"""Caramel-2 streaming inference for MLX. Adapted from Cloudy under Apache-2.0. See NOTICE."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from ..caramel import Caramel
from .lfm import BF


@mx.compile
def snake(x, a):
    return x + mx.square(mx.sin(a * x)) / (a + 1e-9)


class Vocoder:
    def __init__(self, path, rates):
        self.w = mx.load(str(path))
        self.rates = rates
        self.state = {}
        for i, rate in enumerate(rates):
            key = f"b{i}.up_w"
            w = self.w[key]
            self.w[key] = w.transpose(1, 0, 2).reshape(2 * rate * w.shape[0], -1)
        mx.eval(self.w)

    def conv(self, x, name, suffix="", dilation=1):
        weight = self.w[name + "w" + suffix]
        pad = (weight.shape[1] - 1) * dilation
        if pad:
            old = self.state.get(name)
            if old is None:
                old = mx.zeros((x.shape[0], pad, x.shape[2]), x.dtype)
            x = mx.concatenate([old, x], axis=1)
            self.state[name] = x[:, -pad:]
        groups = x.shape[-1] // weight.shape[-1]
        return (
            mx.conv1d(x, weight, dilation=dilation, groups=groups) + self.w[name + "b" + suffix]
        )

    def decode(self, patches):
        w = self.w
        x = self.conv(self.conv(patches.astype(mx.float32), "in0."), "in1.")
        for i, rate in enumerate(self.rates):
            b = f"b{i}."
            x = snake(x * w[b + "sr_scale"] + w[b + "sr_bias"], w[b + "up_a"])
            y = (x @ w[b + "up_w"].T).reshape(x.shape[0], x.shape[1], 2, rate, -1)
            prev = self.state.get(b, mx.zeros_like(y[:, :1, 1]))
            self.state[b] = y[:, -1:, 1]
            x = y[:, :, 0] + mx.concatenate([prev, y[:, :-1, 1]], axis=1)
            x = x.reshape(x.shape[0], -1, x.shape[-1]) + w[b + "up_b"]
            for j, dilation in enumerate((1, 3, 9)):
                r = f"{b}r{j}."
                y = self.conv(snake(x, w[r + "a0"]), r, "1", dilation)
                x = x + self.conv(snake(y, w[r + "a2"]), r, "3")
        return mx.tanh(self.conv(snake(x, w["out.a"]), "out."))[:, :, 0]


class MacCaramel(Caramel):
    @torch.no_grad()
    def __init__(
        self,
        root=Path("models/caramel"),
        steps=7,
        *,
        capacity=512,
        adapter=None,
        onset=False,
        cpu_embedding=False,
    ):
        cfg = self.load_weights(root, steps, "cpu", capacity, adapter, cpu_embedding)
        self.cache = {}
        self.onset = True if onset else None
        self.embedding = mx.array(self.embedding)
        self.w = {k: mx.array(v) for k, v in self.w.items()}
        self.schedule = [(mx.array(t), dt, scale) for t, dt, scale in self.schedule]
        self.reference = {}
        for name, key in ((self.base, "b"), (self.residual, "r")):
            k, v = (mx.array(self.voices["caramel-2-female." + key + s]) for s in "kv")
            for i in range(self.depth[name]):
                self.reference[name, i] = (k[i], v[i])
        self.offset = self.voices["caramel-2-female.bk"].shape[3]
        del self.voices
        b = cfg["backbone"]
        self.freqs = mx.array(b["rope_short_factor"]) * b["rope_theta"] ** (
            mx.arange(64) / 64.0
        )
        self.vocoder = Vocoder(root / "vocoder.safetensors", cfg["vocoder_rates"])
        mx.eval(
            self.w, self.freqs, self.embedding, list(self.reference.values()), self.schedule
        )

    def project(self, x, name):
        w = self.w[name + ".weight"]
        bias = self.w.get(name + ".bias")
        return x @ w.T if bias is None else mx.addmm(bias, x, w.T)

    def stack(self, x, name, start=None):
        batch, size, _ = x.shape

        def rotate(t):
            return mx.fast.rope(
                t,
                128,
                traditional=False,
                base=None,
                scale=1.0,
                offset=start or 0,
                freqs=self.freqs,
            )

        for i in range(self.depth[name]):
            p = f"{name}.layers.{i}."
            z = mx.fast.rms_norm(x, self.w[p + "input_layernorm.weight"], 1e-5)
            z = self.project(z, p + "self_attn.qkv").reshape(batch, size, 20, 128)
            q, k, v = mx.split(z.transpose(0, 2, 1, 3), [16, 18], axis=1)
            if name != self.residual:
                q, k = rotate(q), rotate(k)
            if start is not None:
                kc, vc = self.cache[name, i]
                k = mx.concatenate([kc[:, :, :start], k], axis=2)
                v = mx.concatenate([vc[:, :, :start], v], axis=2)
                self.cache[name, i] = k, v
            z = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=128**-0.5, mask="causal" if start is not None else None
            )
            x = x + self.project(
                z.transpose(0, 2, 1, 3).reshape(batch, size, -1), p + "self_attn.o_proj"
            )
            z = mx.fast.rms_norm(x, self.w[p + "post_attention_layernorm.weight"], 1e-5)
            g, u = mx.split(self.project(z, p + "mlp.gate_up"), 2, axis=-1)
            x = x + self.project(nn.silu(g) * u, p + "mlp.down_proj")
        return mx.fast.rms_norm(x, self.w[name + ".norm.weight"], 1e-5)

    def assimilate(self, speech, start):
        h = self.stack(speech, self.base, start)
        h = self.project(
            mx.round(mx.tanh(self.project(h, "fsq_layer.in_proj")) * 9) / 9,
            "fsq_layer.out_proj",
        )
        r = self.project(mx.concatenate([h, speech], -1), "fusion_concat_proj")
        self.h = h[:, -1:]
        self.res = self.stack(r, self.residual, start)[:, -1:]

    def prepare_previous(self, previous):
        if previous:
            self.cache = self.reference.copy()
            self.assimilate(mx.concatenate(previous, 1), self.offset)
            mx.async_eval(list(self.cache.values()))

    def condition(self, text, tone, history, *, previous=(), reuse_prompt=False):
        ids = self.tokens(text, tone)
        start = self.offset + len(previous)
        end = start + len(ids)
        self.position = end + len(history)
        if self.position >= self.capacity:
            raise ValueError("Caramel context exhausted")
        if not previous:
            self.cache = self.reference.copy()
        elif not reuse_prompt:
            self.prepare_previous(previous)
        h = self.stack(self.embedding[mx.array([ids])], self.base, start)
        r = self.project(mx.concatenate([h, mx.zeros_like(h)], -1), "fusion_concat_proj")
        self.h = h[:, -1:]
        self.res = self.stack(r, self.residual, start)[:, -1:]
        if history:
            self.assimilate(mx.concatenate(history, 1), end)
        mx.async_eval(self.h, self.res, list(self.cache.values()))
        return self.position

    def flow_patch(self, noise, delta):
        f = self.flow
        mu = mx.concatenate(
            [self.project(self.h, "lm_to_dit_proj"), self.project(self.res, "res_to_dit_proj")],
            1,
        )
        if delta is not None:
            mu = mu + mx.array(delta).astype(BF)
        mu = mx.concatenate([mu, mx.zeros_like(mu)])
        cond = self.project(self.cond, f + ".cond_proj")
        cond = mx.concatenate([cond, cond])
        x = noise
        for emb, dt, weight in self.schedule:
            z = self.project(x, f + ".in_proj")
            seq = mx.concatenate(
                [
                    mu,
                    mx.broadcast_to(emb, (mu.shape[0], 1, 1024)),
                    cond,
                    mx.concatenate([z, z]),
                ],
                1,
            )
            out = self.stack(seq, f + ".decoder")[:, -4:]
            pos, neg = mx.split(self.project(out, f + ".out_proj"), 2)
            n = neg.astype(mx.float32)
            scale = (pos.astype(mx.float32) * n).sum((1, 2), keepdims=True) / (
                mx.square(n).sum((1, 2), keepdims=True) + 1e-8
            )
            base = neg * scale.astype(BF)
            x = x - dt * (base + ((pos - base).astype(mx.float32) * weight).astype(BF))
        return x

    def start(self):
        self.vocoder.state.clear()
        self.cond = mx.zeros((1, 4, 64), BF)

    def render_patch(self, voice, delta=None):
        first = self.onset and not voice.history
        noise = mx.array(voice.noises[len(voice.history)])
        if first:
            noise = mx.concatenate([noise, mx.array(voice.alternate[0])])
            self.h, self.res, self.cond = (
                mx.repeat(t, 2, axis=0) for t in (self.h, self.res, self.cond)
            )
        x = self.flow_patch(noise, delta)
        wave = self.vocoder.decode(x)
        stop = self.project(nn.silu(self.project(self.h, "stop_proj")), "stop_head").argmax(-1)
        cls = mx.broadcast_to(self.w["feat_encoder.special_token"][:, 0], (x.shape[0], 1, 1024))
        z = self.stack(
            mx.concatenate([cls, self.project(x, "feat_encoder.in_proj")], 1), self.encoder
        )
        speech = self.project(z[:, :1], "enc_to_lm_proj")
        mx.eval(wave, stop, speech, x, self.vocoder.state)
        waves = np.array(wave)
        i = voice.select_onset(waves) if first else 0
        if first:
            if i:
                voice.noises = voice.alternate
            self.vocoder.state = {k: v[i : i + 1] for k, v in self.vocoder.state.items()}
        self.cond = x[i : i + 1]
        speech = speech[i : i + 1]
        self.assimilate(speech, voice.position)
        mx.async_eval(self.h, self.res, list(self.cache.values()))
        voice.history.append(speech)
        return waves[i], bool(stop[i].item())
