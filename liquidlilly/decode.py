"""Fixed-storage continuation with HF StaticCache. Positions stay on the device."""

import copy

import torch
from transformers import StaticCache


def masks(pos, index, window):
    distance = pos[:, None] - index[None, :]
    valid = distance >= 0
    return {
        "conv": None,
        "full_attention": valid[None, None],
        "sliding_attention": (valid & (distance < window))[None, None],
    }


class Decode:
    @torch.no_grad()
    def __init__(self, language, capacity=4096):
        self.language = language
        cfg = copy.deepcopy(language.config)
        # Use full storage for the windowed heads. The explicit attention mask
        # enforces the original window even when graph replay crosses its end.
        cfg.layer_types = [
            "full_attention" if x == "sliding_attention" else x for x in cfg.layer_types
        ]
        self.cache = StaticCache(config=cfg, max_cache_len=capacity)
        self.index = torch.arange(capacity, device="cuda")
        self.window = cfg.sliding_window
        self.x = language.get_input_embeddings().weight.new_zeros(1, 1, cfg.hidden_size)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.prefill(self.x.expand(1, 12, -1).contiguous())
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.length = 0
        self.anchor = None

    def run(self, x, pos):
        out = self.language(
            inputs_embeds=x,
            past_key_values=self.cache,
            use_cache=True,
            position_ids=pos[None],
            attention_mask=masks(pos, self.index, self.window),
        )
        return out.last_hidden_state[:, -1]

    def prefill(self, x):
        if x.size(1) >= len(self.index):
            raise ValueError("Plan exceeds lexical cache")
        self.anchor = None
        self.cache.reset()
        self.length = x.size(1)
        return self.run(x, self.index[: self.length])

    def refresh_from(self, x):
        length, saved = self.anchor
        end = length + x.size(1)
        if end >= len(self.index):
            raise ValueError("Plan exceeds lexical cache")
        for dest, state in saved:
            dest.copy_(state)
        # The causal mask hides all obsolete keys past the current position.
        self.length = end
        return self.run(x, self.index[length:end])

    @torch.no_grad()
    def slide(self, pinned, drop=512):
        """Keep the header and first 64 pairs. Rebase retained RoPE keys in place."""
        if drop % 2 or drop <= 0 or pinned + drop >= self.length:
            raise ValueError("Invalid paired cache slide")
        end = self.length - drop
        cursors = set()
        for kind, layer in zip(
            self.language.config.layer_types, self.cache.layers, strict=True
        ):
            if kind == "conv":
                continue
            inv = getattr(self.language.rotary_emb, kind + "_inv_freq")
            angle = (-drop * inv.float()).repeat(2)
            key = layer.keys[:, :, pinned + drop : self.length].float()
            a, b = key.chunk(2, -1)
            layer.keys[:, :, pinned:end].copy_(
                key * angle.cos() + torch.cat((-b, a), -1) * angle.sin()
            )
            layer.values[:, :, pinned:end].copy_(
                layer.values[:, :, pinned + drop : self.length].clone()
            )
            layer.cumulative_length.sub_(drop)
            cursors.add(id(layer.cumulative_length))
        self.length = end
        # A turn can start before the slide and be interrupted after it.
        # Rebase its saved write cursors along with the live ones, leaving
        # the convolution tails at the start of the speculative turn intact.
        if self.anchor is not None:
            start, saved = self.anchor
            if start >= pinned + drop:
                for dest, state in saved:
                    if id(dest) in cursors:
                        state.sub_(drop)
                self.anchor = (start - drop, saved)
            else:
                self.anchor = None

    def mark(self):
        """Snapshot only the convolution tails and write cursors for speculative text."""
        saved = []
        for layer in self.cache.layers:
            if hasattr(layer, "conv_states"):
                saved.extend(
                    (t, t.clone()) for t in layer.conv_states.values() if t is not None
                )
            if hasattr(layer, "cumulative_length"):
                saved.append((layer.cumulative_length, layer.cumulative_length.clone()))
        self.anchor = (self.length, saved)
        return self.anchor

    def step(self):
        return self.run(self.x, self.cache.get_seq_length(2).reshape(1))


class FrameGraph:
    """Capture both decoder positions and the causal stop classifier in one launch."""

    @torch.no_grad()
    def __init__(self, decoder, io, policy, table):
        from .thinker import FIRST, IDS

        self.decoder, self.io, self.policy, self.table = decoder, io, policy, table
        self.m = torch.zeros_like(decoder.x)
        self.p = torch.zeros_like(decoder.x)
        self.bias = torch.zeros(FIRST + len(IDS), device=table.device)
        self.history = table.new_zeros(1, 37, 3 * table.size(1))
        self.slot = torch.zeros(1, device=table.device, dtype=torch.long)
        self.risk = self.bias.new_full((4,), -100)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = self.run()
        self.reset()

    def reset(self):
        self.history.zero_()
        self.risk.fill_(-100.0)
        self.frames = 0

    def run(self):
        from .yield_head import likelihood

        decoder = self.decoder
        a = self.io.listen(self.m, self.p)
        decoder.x.copy_(a)
        h = decoder.step()
        logits = self.io.scores(self.table, h)[0] + self.bias
        y = logits.argmax(-1)
        token = self.io.embed(self.table, y.view(1, 1))
        decoder.x.copy_(token)
        decoder.step()
        self.history.index_copy_(1, self.slot, torch.cat((self.m, self.p, h[:, None]), -1))
        risk = self.policy(*self.history.chunk(3, -1))[0].index_select(0, self.slot)
        self.risk.copy_(torch.cat((self.risk[1:], risk)))
        return a, token, torch.stack((y.float(), likelihood(self.risk)[-1]))

    def __call__(self, m, p, router, pad_bias):
        router.biases(self.bias, pad_bias)
        self.m.copy_(m)
        self.p.copy_(p)
        if self.frames >= 37:
            self.history[:, :-1].copy_(self.history[:, 1:].clone())
        self.slot.fill_(min(self.frames, 36))
        self.graph.replay()
        self.frames += 1
        self.decoder.length += 2
        a, token, result = self.result
        y, prob = result.tolist()
        return int(y), prob, a.clone(), token.clone()
