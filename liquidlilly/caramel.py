"""Caramel-2 for CUDA and MLX, adapted from Cloudy f44268e under Apache-2.0. See NOTICE."""

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from .precision import compute_dtype

STYLES = {
    "normal": "",
    "warm": "bright, friendly and engaged, speaking clearly at a natural pace",
    "bright": "bright, lively, friendly voice",
    "playful": "warm, upbeat and playful, smiling as she speaks",
    "gentle": "kind, gentle and sincere, speaking clearly",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
PAUSES = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
RATE = 48000


def snake(x, a):
    return x + (a * x).sin().square() / (a + 1e-9)


class Vocoder:
    """Causal decode with explicit history before each nonlinearity."""

    def __init__(self, path, rates, *, device="cuda"):
        self.rates = rates
        self.state = {}
        self.w = {}
        for key, value in load_file(path, device=device).items():
            if value.ndim == 3:
                value = (
                    value.permute(2, 0, 1) if key.endswith("up_w") else value.transpose(1, 2)
                )
            value = value.float()
            if value.ndim == 3 and value.stride() != (
                value.size(1) * value.size(2),
                value.size(2),
                1,
            ):
                # Degenerate strides (size-1 dims) send MIOpen to a naive kernel.
                clean = torch.empty_like(value, memory_format=torch.contiguous_format)
                value = clean.copy_(value)
            self.w[key] = value

    def reset(self):
        for x in self.state.values():
            x.zero_()

    def history(self, key, like):
        if key not in self.state:
            self.state[key] = torch.zeros_like(like, memory_format=torch.contiguous_format)
        return self.state[key]

    def conv(self, x, name, suffix="", dilation=1, stream=True):
        weight = self.w[name + "w" + suffix]
        bias = self.w[name + "b" + suffix]
        groups = x.size(1) // weight.size(1)
        pad = (weight.size(2) - 1) * dilation
        if pad and not stream:
            x = F.pad(x, (pad, 0))
        elif pad:
            old = self.history(name, x.new_empty(x.size(0), x.size(1), pad))
            x = torch.cat((old, x), dim=2)
            old.copy_(x[:, :, -pad:])
        if dilation == 1 and weight.size(2) == 1 and groups == 1:
            # 1x1 conv as GEMM: MIOpen picks naive_conv_ab_nonpacked_fwd otherwise.
            return F.linear(x.transpose(1, 2), weight.squeeze(2), bias).transpose(1, 2)
        return F.conv1d(x, weight, bias, dilation=dilation, groups=groups)

    def decode(self, patches, stream=True):
        w = self.w
        x = self.conv(
            self.conv(patches.transpose(1, 2).float(), "in0.", stream=stream),
            "in1.",
            stream=stream,
        )
        for i, rate in enumerate(self.rates):
            b = f"b{i}."
            x = snake(x * w[b + "sr_scale"] + w[b + "sr_bias"], w[b + "up_a"])
            y = F.conv_transpose1d(x, w[b + "up_w"], stride=rate)
            if stream:
                tail = self.history(b, y[:, :, -rate:])
                y[:, :, :rate].add_(tail)
                tail.copy_(y[:, :, -rate:])
            x = y[:, :, :-rate] + w[b + "up_b"][None, :, None]
            for j, dilation in enumerate((1, 3, 9)):
                r = f"{b}r{j}."
                y = self.conv(snake(x, w[r + "a0"]), r, "1", dilation, stream)
                x = x + self.conv(snake(y, w[r + "a2"]), r, "3", stream=stream)
        return self.conv(snake(x, w["out.a"]), "out.", stream=stream).tanh().flatten()


def fuse(w, prefix, parts, target):
    w[prefix + target + ".weight"] = torch.cat([w.pop(prefix + p + ".weight") for p in parts])


def rotate(x, rope):
    c, s = rope
    left, right = x.float().chunk(2, -1)
    return torch.cat((left * c - right * s, right * c + left * s), -1).to(x.dtype)


class Caramel:
    capacity = 512
    base = "base_lm"
    residual = "residual_lm"
    encoder = "feat_encoder.encoder"
    flow = "feat_decoder.estimator"

    @torch.no_grad()
    def __init__(
        self,
        root=Path("models/caramel"),
        steps=7,
        graph=True,
        *,
        device="cuda",
        capacity=512,
        adapter=None,
        onset=False,
        cpu_embedding=False,
    ):
        cfg = self.load_weights(root, steps, device, capacity, adapter, cpu_embedding)
        self.vocoder = Vocoder(
            root / "vocoder.safetensors", cfg["vocoder_rates"], device=device
        )
        b = cfg["backbone"]
        self.index = torch.arange(self.capacity, device=self.device)
        inv = b["rope_theta"] ** (-torch.arange(64, device=self.device) / 64.0) / torch.tensor(
            b["rope_short_factor"], device=self.device
        )
        freqs = self.index[:, None] * inv
        self.rope = torch.stack([freqs.cos(), freqs.sin()])
        self.allocate(graph)
        self.onset = None
        if onset:
            twin = copy.copy(self)
            twin.vocoder = copy.copy(self.vocoder)
            twin.vocoder.state = {}
            twin.allocate(graph, takes=2)
            self.onset = twin

    def load_weights(self, root, steps, device, capacity, adapter, cpu_embedding):
        self.device = device
        self.dtype = compute_dtype(device)
        self.capacity = capacity
        cfg = json.loads((root / "config.json").read_text())
        if not 512 <= self.capacity <= cfg["max_length"] or self.capacity % 512:
            raise ValueError("Caramel capacity must be a supported multiple of 512")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        weights = load_file(
            root / "model.safetensors", device="cpu" if cpu_embedding else device
        )
        self.embedding = weights.pop("base_lm.embed_tokens.weight").to(self.dtype)
        self.w = {k: v.to(device=device, dtype=self.dtype) for k, v in weights.items()}
        del weights
        self.voices = {
            k: v
            for k, v in load_file(root / "voices.safetensors", device=device).items()
            if k.startswith("caramel-2-female.")
        }
        b = cfg["backbone"]
        self.depth = {
            self.base: b["num_layers"],
            self.residual: b["residual_layers"],
            self.encoder: cfg["encoder"]["num_layers"],
            self.flow + ".decoder": cfg["flow"]["num_layers"],
        }
        for module, n in self.depth.items():
            for i in range(n):
                p = f"{module}.layers.{i}."
                fuse(self.w, p + "self_attn.", ["q_proj", "k_proj", "v_proj"], "qkv")
                fuse(self.w, p + "mlp.", ["gate_proj", "up_proj"], "gate_up")
        self.schedule = self.flow_schedule(steps)
        if adapter is not None:
            self.merge_voice(load_file(adapter, device=device))
        return cfg

    def allocate(self, graph, takes=1):
        self.speech = torch.zeros(takes, 1, 2048, device=self.device, dtype=self.dtype)
        self.cache = {
            key: torch.zeros(
                self.depth[key],
                2,
                takes,
                2,
                self.capacity,
                128,
                device=self.device,
                dtype=self.dtype,
            )
            for key in (self.base, self.residual)
        }
        self.h = torch.zeros_like(self.speech)
        self.res = torch.zeros_like(self.h)
        self.context = self.h.new_zeros(takes, 2, 1024)
        self.pos = torch.zeros(1, device=self.device, dtype=torch.long)
        self.cond = self.h.new_zeros(takes, 4, 64)
        self.noise = torch.zeros_like(self.cond)
        self.graph = None
        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.result = self.step()

    def merge_voice(self, adapter):
        """Merge the two rank-64 matrices into each adapted language projection."""
        for name, weight in self.w.items():
            if not name.startswith((self.base + ".", self.residual + ".")):
                continue
            if not name.endswith(".weight") or (
                ".self_attn." not in name and ".mlp." not in name
            ):
                continue
            key = "layers." + name.removesuffix(".weight").replace(".", "_")
            a = adapter.pop(key + ".0.weight")
            b = adapter.pop(key + ".1.weight")
            weight.add_((b @ a).to(weight.dtype))
        if adapter:
            raise ValueError(f"Unexpected voice adapter tensors: {list(adapter)[:3]}")

    def linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def norm(self, x, name):
        return F.rms_norm(x, (x.size(-1),), self.w[name + ".weight"], eps=1e-5)

    def stack(self, x, name, pos=None, count=None, reference=None):
        batch, size, _ = x.shape
        rope = mask = None
        if name != self.residual:
            rope = self.rope[:, :size] if pos is None else self.rope.index_select(1, pos)
        if pos is not None:
            mask = self.index[:count] <= pos[:, None]
        if reference is not None and pos is None:
            offset = reference[0].size(3)
            mask = self.index[: offset + size] <= self.index[offset : offset + size, None]
            if rope is not None:
                rope = self.rope[:, offset : offset + size]
        for i in range(self.depth[name]):
            p = f"{name}.layers.{i}."
            z = self.norm(x, p + "input_layernorm")
            q, k, v = (
                self.linear(z, p + "self_attn.qkv")
                .view(batch, size, 20, 128)
                .transpose(1, 2)
                .split((16, 2, 2), 1)
            )
            if rope is not None:
                q, k = rotate(q, rope), rotate(k, rope)
            if reference is not None:
                k = torch.cat((reference[0][i], k), dim=2)
                v = torch.cat((reference[1][i], v), dim=2)
            elif pos is not None:
                kc, vc = self.cache[name][i].unbind()
                kc.index_copy_(2, pos, k)
                vc.index_copy_(2, pos, v)
                k, v = kc[:, :, :count], vc[:, :, :count]
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            x = x + self.linear(
                z.transpose(1, 2).reshape(batch, size, -1), p + "self_attn.o_proj"
            )
            z = self.norm(x, p + "post_attention_layernorm")
            g, u = self.linear(z, p + "mlp.gate_up").chunk(2, -1)
            x = x + self.linear(F.silu(g) * u, p + "mlp.down_proj")
        return self.norm(x, name + ".norm")

    def flow_schedule(self, steps):
        if steps < 3:
            raise ValueError("Need at least three flow steps")
        t = np.linspace(1, 0, steps + 1, dtype=np.float32)
        t = t + (np.cos(math.pi / 2 * t) - 1 + t)

        def embed(val, name):
            name = self.flow + "." + name
            a = (
                1000
                * float(val)
                * np.exp(np.arange(512, dtype=np.float32) * (-math.log(10000) / 511))
            )
            x = torch.tensor(np.r_[np.sin(a), np.cos(a)], device=self.device, dtype=self.dtype)[
                None, None
            ]
            return self.linear(F.silu(self.linear(x, name + ".linear_1")), name + ".linear_2")

        delta = embed(0, "delta_time_mlp")
        skip = max(1, int((steps + 1) * 0.04))
        self.times = torch.tensor(t[skip:steps], device=self.device)
        return [
            (
                embed(t[j], "time_mlp") + delta,
                float(t[j] - t[j + 1]),
                1.25 + 0.275 * (1 - math.cos(math.pi * (j - skip) / max(1, steps - skip - 1))),
            )
            for j in range(skip, steps)
        ]

    def flow_patch(self, h, res, previous, noise, delta):
        """Integrate one speech patch using the frozen flow model."""
        f = self.flow
        mu = torch.cat(
            (self.linear(h, "lm_to_dit_proj"), self.linear(res, "res_to_dit_proj")), 1
        )
        mu = mu + delta.to(mu.dtype)
        mu = torch.cat((mu, torch.zeros_like(mu)))
        cond = self.linear(previous, f + ".cond_proj")
        cond = torch.cat((cond, cond))
        x = noise
        for emb, dt, weight in self.schedule:
            seq = torch.cat(
                (
                    mu,
                    emb.expand(x.size(0) * 2, -1, -1),
                    cond,
                    self.linear(x, f + ".in_proj").repeat(2, 1, 1),
                ),
                1,
            )
            out = self.stack(seq, f + ".decoder")[:, -4:]
            pos, neg = self.linear(out, f + ".out_proj").chunk(2, 0)
            scale = (pos.float() * neg.float()).sum((1, 2), keepdim=True) / (
                neg.float().square().sum((1, 2), keepdim=True) + 1e-8
            )
            base = neg * scale.to(self.dtype)
            x = x - dt * (base + ((pos - base).float() * weight).to(self.dtype))
        return x

    def step(self):
        x = self.flow_patch(self.h, self.res, self.cond, self.noise, self.context)
        self.cond.copy_(x)
        stop = self.linear(F.silu(self.linear(self.h, "stop_proj")), "stop_head").argmax(-1)
        cls = self.w["feat_encoder.special_token"][:, 0].expand(x.size(0), -1, -1)
        z = self.stack(
            torch.cat((cls, self.linear(x, "feat_encoder.in_proj")), 1), self.encoder
        )
        speech = self.linear(z[:, :1], "enc_to_lm_proj")
        self.speech.copy_(speech)
        self.assimilate(speech, self.pos, self.capacity)
        self.pos.add_(1)
        return self.vocoder.decode(x), stop

    def assimilate(self, speech, positions, count):
        h = self.stack(speech, self.base, positions, count)
        h = self.linear(
            (self.linear(h, "fsq_layer.in_proj").tanh() * 9).round() / 9,
            "fsq_layer.out_proj",
        )
        self.h.copy_(h[:, -1:])
        r = self.linear(torch.cat((h, speech), -1), "fusion_concat_proj")
        self.res.copy_(self.stack(r, self.residual, positions, count)[:, -1:])

    def tokens(self, text, tone):
        if not text.strip():
            raise ValueError("Empty utterance")
        text = (f"({STYLES[tone]})" if STYLES[tone] else "") + " ".join(text.split())
        ids = [1]
        for part in re.split(r"(<p:200>|<p:500>|<p:900>)", text):
            if part in PAUSES:
                ids.append(PAUSES[part])
            elif part.strip():
                ids.extend(self.tokenizer.encode(part.strip(), add_special_tokens=False).ids)
        ids.append(101)
        return ids

    @torch.no_grad()
    def prepare_previous(self, previous):
        """Set up the last played turn while waiting for a new utterance."""
        if not previous:
            return
        offset = self.voices["caramel-2-female.bk"].size(3)
        end = offset + len(previous)
        # The original voice reference remains at the start of both caches.
        self.assimilate(torch.cat(previous, 1), self.index[offset:end], end)

    @torch.no_grad()
    def condition(self, text, tone, history, *, previous=(), reuse_prompt=False):
        """Update linguistic KVs given the exact previously emitted speech embeddings.

        The vocoder, previous latent, noise position and emitted samples never rewind.
        Changing text length changes RoPE positions so the speech KVs must be rebased.
        """
        ids = self.tokens(text, tone)
        profile = "caramel-2-female."
        offset = self.voices[profile + "bk"].size(3)
        prompt_end = offset + len(previous)
        end = prompt_end + len(ids)
        n = end + len(history)
        if n >= self.capacity:
            raise ValueError("Caramel context exhausted")
        for name, key in ((self.base, "b"), (self.residual, "r")):
            for i, suffix in enumerate("kv"):
                self.cache[name][:, i, :, :, :offset].copy_(self.voices[profile + key + suffix])
        # A previous turn is a continuation prompt, never a partial rendition
        # of the new text. Its fixed prefix remains valid on every word update.
        if previous and not reuse_prompt:
            self.prepare_previous(previous)
        embed = F.embedding(
            torch.tensor([ids], device=self.embedding.device), self.embedding
        ).to(self.device)
        positions = self.index[prompt_end:end]
        h = self.stack(embed, self.base, positions, end)
        r = self.linear(torch.cat((h, torch.zeros_like(h)), -1), "fusion_concat_proj")
        self.h.copy_(h[:, -1:])
        self.res.copy_(self.stack(r, self.residual, positions, end)[:, -1:])
        if history:
            self.assimilate(torch.cat(history, 1), self.index[end:n], n)
        self.pos.fill_(n)
        return n

    def start(self):
        self.vocoder.reset()
        self.cond.zero_()
        self.context.zero_()

    def render_patch(self, voice, delta):
        if delta is None:
            self.context.zero_()
        else:
            self.context.copy_(delta)
        self.noise.copy_(voice.noises[len(voice.history)])
        if self.onset is not None and not voice.history:
            samples, stop = voice.best_onset()
        elif self.graph:
            self.graph.replay()
            samples, stop = self.result
        else:
            samples, stop = self.step()
        voice.history.append(self.speech.clone())
        wave = samples.cpu().numpy().copy()
        return wave, bool(stop.item())


class VoiceStream:
    """Exclusive session on one Caramel engine. Advance only for committed patches."""

    @torch.no_grad()
    def __init__(self, engine, text, tone="normal", seed=697, *, stable=0):
        self.stable = stable
        self.engine = engine
        self.history = []
        self.plan = None
        self.samples = 0
        # Preserve the reference noise prefix when allocating room for long turns.
        generator = torch.Generator(device=engine.device).manual_seed(seed)
        dtype = getattr(engine, "dtype", torch.bfloat16)
        self.noises = torch.cat(
            [
                torch.randn(
                    (512, 1, 4, 64), dtype=dtype, device=engine.device, generator=generator
                )
                for _ in range(engine.capacity // 512)
            ]
        )
        if getattr(engine, "onset", None) is not None:
            generator.manual_seed(seed + 1)
            self.alternate = torch.cat(
                [
                    torch.randn(
                        (512, 1, 4, 64), dtype=dtype, device=engine.device, generator=generator
                    )
                    for _ in range(engine.capacity // 512)
                ]
            )
        engine.start()
        self.update(text, tone)

    @torch.no_grad()
    def update(self, text, tone="normal"):
        if (
            self.plan is not None
            and len(self.history) < self.stable
            and tone == self.plan[1]
            and text.startswith(self.plan[0] + " ")
        ):
            return
        if (text, tone) != self.plan:
            self.position = self.engine.condition(text, tone, self.history)
            self.plan = (text, tone)

    @torch.no_grad()
    def advance(self, delta=None):
        e = self.engine
        if self.position >= e.capacity:
            raise ValueError("Caramel context exhausted")
        wave, stop = e.render_patch(self, delta)
        self.position += 1
        if not np.isfinite(wave).all():
            raise FloatingPointError("Non-finite Caramel audio")
        self.samples += len(wave)
        return wave, stop and len(self.history) >= 4

    def select_onset(self, waves):
        from .audio import fry_hnr

        scores = [h - 2 * f for h, f in map(fry_hnr, waves)]
        return int(np.argmax(scores))

    def best_onset(self):
        e = self.engine
        twin = e.onset
        twin.vocoder.reset()
        for name in ("h", "res", "pos", "cond", "context"):
            getattr(twin, name).copy_(getattr(e, name))
        for key, cache in twin.cache.items():
            cache[..., : self.position, :].copy_(e.cache[key][..., : self.position, :])
        twin.noise.copy_(torch.cat((e.noise, self.alternate[0])))
        if twin.graph:
            twin.graph.replay()
            samples, stop = twin.result
        else:
            samples, stop = twin.step()
        waves = samples.view(2, -1)
        i = self.select_onset(waves.cpu().numpy())
        if i:
            self.noises = self.alternate
        e.pos.copy_(twin.pos)
        for name in ("h", "res", "cond", "speech"):
            getattr(e, name).copy_(getattr(twin, name)[i : i + 1])
        for key, cache in e.cache.items():
            cache[:, :, :, :, self.position].copy_(
                twin.cache[key][:, :, i : i + 1, :, self.position]
            )
        for key, state in twin.vocoder.state.items():
            selected = state[i : i + 1]
            e.vocoder.history(key, selected).copy_(selected)
        return waves[i], stop[i]


class StreamingVoice(VoiceStream):
    """Rebase on new complete words, retaining the exact emitted acoustic prefix."""

    release = False

    def __init__(self, engine, text, tone, seed, previous=(), *, prepared=False):
        self.previous = tuple(previous[-8:])
        self.prepared = prepared
        self.waiting = False
        super().__init__(engine, text, tone, seed)

    @torch.no_grad()
    def update(self, text, tone="normal"):
        if (text, tone) != self.plan:
            self.position = self.engine.condition(
                text,
                tone,
                self.history,
                previous=self.previous,
                reuse_prompt=self.prepared or self.plan is not None,
            )
            self.plan = (text, tone)
            # The style instruction is never spoken. Counting it here buys a
            # one-word reply up to fifteen seconds of unintended continuation.
            self.cap = 6 * (len(self.engine.tokens(text, "normal")) - 1) + 10
            self.waiting = False
            self.release = False

    def patch(self, complete):
        if self.release:
            # A stop occasionally lands inside a loud final phone. Let the
            # causal decoder finish it on the next normal audio tick. Never
            # reopen the utterance or let a fresh word start after a pause.
            self.release = False
            wave, _ = self.advance()
            quiet = np.mean(wave.reshape(-1, 480) ** 2, axis=1) < 1e-5
            boundary = np.flatnonzero(quiet[:-1] & quiet[1:])
            end = (int(boundary[0]) + 2) * 480 if len(boundary) else len(wave)
            start = min(end - 960, 2400)
            wave[start:end] *= np.cos(np.linspace(0, np.pi / 2, end - start)) ** 2
            wave[end - 1 :] = 0
            return wave, True
        if self.waiting:
            return np.zeros(7680, np.float32), complete
        wave, ended = self.advance()
        if self.position >= self.engine.capacity:
            return wave, True
        if (
            ended
            and complete
            and len(self.history) < self.cap
            and np.mean(wave[-480:] ** 2) > 1e-4
        ):
            self.release = True
            return wave, False
        ended = ended or len(self.history) >= self.cap
        self.waiting = ended and not complete
        return wave, ended and complete
