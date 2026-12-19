"""One paired audio and text step with the learned interruption classifier."""

import mlx.core as mx
import mlx.nn as nn
import torch

from ..thinker import CLOSE, FIRST, IDS, TEXT_END, THINK
from ..yield_head import likelihood
from .lfm import BF, Weights


class Policy(Weights):
    def __init__(self, module):
        super().__init__(module)
        self.depth = len(module.blocks)
        self.heads = module.blocks[0].self_attn.num_heads
        self.context = module.context

    def __call__(self, history):
        x = self.linear(history, "project") + self.w["positions"][: history.shape[1]]
        for i in range(self.depth):
            p = f"blocks.{i}."
            z = self.layer_norm(x, p + "norm1")
            a = p + "self_attn."
            qkv = z @ self.w[a + "in_proj_weight"].T + self.w[a + "in_proj_bias"]
            q, k, v = qkv.reshape(1, x.shape[1], 3, self.heads, -1).transpose(2, 0, 3, 1, 4)
            z = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=q.shape[-1] ** -0.5, mask="causal"
            )
            x = x + self.linear(z.transpose(0, 2, 1, 3).reshape(x.shape), a + "out_proj")
            z = self.layer_norm(x, p + "norm2")
            x = x + self.linear(nn.gelu(self.linear(z, p + "linear1")), p + "linear2")
        return self.linear(self.layer_norm(x[:, -1], "out.0"), "out.1").squeeze()


class Frame:
    def __init__(self, decoder, io, policy):
        self.decoder, self.io, self.policy = decoder, Weights(io), Policy(policy)
        self.table = decoder.w["embed_tokens.weight"]
        self.bias = torch.zeros(FIRST + len(IDS))
        self.risk = torch.empty(4)
        self.reset()

    def reset(self):
        self.history = None
        self.risk.fill_(-100)

    def __call__(self, m, p, router, pad_bias):
        io = self.io
        audio = m + io.linear(io.linear(p.astype(mx.float32), "gate.0"), "gate.1").astype(BF)
        h = self.decoder.step(audio)
        history = mx.concatenate(
            [mx.fast.layer_norm(t.astype(mx.float32), None, None, 1e-5) for t in (m, p, h)], -1
        ).astype(BF)
        if self.history is not None:
            history = mx.concatenate([self.history, history], 1)[:, -self.policy.context :]
        self.history = history
        risk = self.policy(history)
        masked = router.done or (not router.armed and not router.words)
        first = THINK if masked and router.thinking is None else 0
        logits = (h @ self.table[first : CLOSE + 1].T).flatten()
        controls = (h.astype(mx.float32) @ io.w["outputs"].T).astype(BF).flatten()
        bias = router.biases(self.bias, pad_bias)
        bias[TEXT_END:THINK] = -torch.inf
        bias[CLOSE + 1 : FIRST] = -torch.inf
        scores = mx.concatenate([mx.pad(logits, (0, FIRST - CLOSE - 1)), controls])
        y = mx.argmax(scores + mx.array(bias[first:]))
        mx.eval(y, risk, self.decoder.states, self.history, audio)
        y = y.item() + first
        token = self.table[y] if y < FIRST else io.w["inputs"][y - FIRST].astype(BF)
        self.decoder.token = token.reshape(1, 1, -1)
        self.risk = torch.cat((self.risk[1:], torch.tensor([risk.item()])))
        return y, likelihood(self.risk)[-1].item(), audio, self.decoder.token
