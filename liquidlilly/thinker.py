"""Shared vocabulary, conditioning and tied base readout for frame-synchronous LFM3."""

import torch
from torch import nn
from torch.nn import functional as F

from .caramel import PAUSES, STYLES

PERSONA = (
    "You're LiquidLilly, chatting with a friend on a voice call. Be warm and curious. "
    "When greeted, open with two friendly sentences and an inviting question. "
    "Listen to their whole thought. Remember corrections and share an interesting detail of your own. "
    "Refer to the caller as you. Say numbers in words. Skip lists, introductions and generic offers of help."
)
# LFM3's tokenizer ends at 125032. Use spare rows of the 128000-row tied table.
FIRST = 125033
CONTROLS = ("<pad>", "<end>", "<bc>", *(f"<tone:{t}>" for t in STYLES), *PAUSES)
IDS = {s: FIRST + i for i, s in enumerate(CONTROLS)}
PAD, END, BC = list(IDS.values())[:3]
THINK, CLOSE = 124901, 124902
TONES = {IDS[f"<tone:{t}>"]: t for t in STYLES}
BREAKS = {IDS[p]: p for p in PAUSES}
TEXT_END = 124893


def header(tokenizer, persona=PERSONA):
    if len(tokenizer) > FIRST or tokenizer.encode(
        "<think></think>", add_special_tokens=False
    ) != [THINK, CLOSE]:
        raise ValueError("Unexpected LFM3 tokenizer")
    return tokenizer.encode(
        f"<|im_start|>system\n{persona}<|im_end|>\n", add_special_tokens=False
    )


def decode(tokenizer, ids):
    chunks, words = [], []
    for t in ids:
        if t in BREAKS:
            chunks.extend((tokenizer.decode(words), " " + BREAKS[t] + " "))
            words = []
        else:
            words.append(t)
    return "".join([*chunks, tokenizer.decode(words)]).strip()


class Interface(nn.Module):
    def __init__(self, table, rank=64):
        super().__init__()
        width = table.shape[-1]
        self.gate = nn.Sequential(
            nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False)
        )
        nn.init.zeros_(self.gate[-1].weight)
        rows = table.detach()[FIRST : FIRST + len(IDS)].float().clone()
        if len(rows) != len(IDS):
            raise ValueError("Missing reserved embedding rows")
        self.inputs = nn.Parameter(rows)
        self.outputs = nn.Parameter(rows.clone())
        self.to(table.device)

    def listen(self, m, p):
        return m + self.gate(p.to(self.gate[0].weight.dtype)).to(m.dtype)

    def embed(self, table, ids):
        special = F.embedding((ids - FIRST).clamp(0, len(IDS) - 1), self.inputs)
        return torch.where(
            (ids >= FIRST)[..., None], special.to(table.dtype), F.embedding(ids, table)
        )

    def scores(self, table, h):
        native = F.linear(h.to(table.dtype), table[: CLOSE + 1])
        # Mask unrelated special tokens and unused vocabulary without mutating logits.
        gap = native.new_full((*native.shape[:-1], FIRST - CLOSE - 1), -torch.inf)
        mask = native.new_full((*native.shape[:-1], THINK - TEXT_END), -torch.inf)
        return torch.cat(
            (
                native[..., :TEXT_END],
                mask,
                native[..., THINK:],
                gap,
                F.linear(h.to(self.outputs.dtype), self.outputs).to(native.dtype),
            ),
            -1,
        ).float()


def continuations(turn, words):
    if len(words) < 3:
        return set()
    suffix = tuple(words[-3:])
    return {turn[i] for i in range(3, len(turn)) if turn[i - 3 : i] == suffix}


def repeated(spoken, words):
    """Discount exact four-token repeats. Allow a strong cue to override the penalty."""
    return set().union(*(continuations(turn, words) for turn in (*spoken, tuple(words))))
