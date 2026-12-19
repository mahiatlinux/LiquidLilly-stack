"""LiquidLilly calls on Apple silicon."""

import mlx.core as mx

from ..conversation import Conversation
from ..thinker import header
from .frame import Frame
from .lfm import Decode, Hearing
from .voice import MacCaramel


class MacConversation(Conversation):
    backend = "mlx"
    torch_device = "cpu"
    engine_type = MacCaramel
    steps = 5
    buffer_packets = 16

    def initialize(self, base, ext, io, policy):
        self.capture = Hearing(base, ext)
        self.lm = Decode(base.language_model)
        self.graph = Frame(self.lm, io, policy)
        self.prefix = self.graph.table[mx.array(header(self.tok))][None]

    def pad_history(self):
        x = mx.concatenate(self.pending, 1)
        x[:, 1::2] = self.graph.io.w["inputs"][0].astype(x.dtype)
        return x

    def synchronize(self):
        mx.synchronize()
