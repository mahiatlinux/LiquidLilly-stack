"""Causal interrupt classifier. Each prediction sees at most 37 hearing frames."""

import torch
from torch import nn
from torch.nn import functional as F


def likelihood(logits, size=4):
    log_survival = F.logsigmoid(-logits.float())
    return -torch.expm1(F.pad(log_survival, (size - 1, 0)).unfold(-1, size, 1).sum(-1))


class YieldHead(nn.Module):
    context = 37

    def __init__(self, inputs=2048, width=1024, ff=4224, heads=16, normalize=False):
        super().__init__()
        self.normalize = normalize
        self.project = nn.Linear(3 * inputs, width)
        self.positions = nn.Parameter(torch.randn(self.context, width) * 0.01)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, heads, ff, batch_first=True, norm_first=True, activation="gelu"
            )
            for _ in range(4)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.register_buffer(
            "mask",
            torch.ones(self.context, self.context, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def forward(self, m, p, h):
        if self.normalize:
            # The LM and hearing projector have very different output scales.
            # Keep each channel visible, even when the Thinker is writing.
            m, p, h = (F.layer_norm(t.float(), (t.shape[-1],)) for t in (m, p, h))
        n = h.size(1)
        if not 1 <= n <= self.context:
            raise ValueError("Expected 1 to 37 frames")
        x = (
            self.project(torch.cat((m, p, h), -1).to(self.project.weight.dtype))
            + self.positions[:n]
        )
        for block in self.blocks:
            x = block(x, src_mask=self.mask[:n, :n], is_causal=True)
        return self.out(x).squeeze(-1)
