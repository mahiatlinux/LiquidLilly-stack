"""Fixed-storage paired hearing with the original LFM3 frontend and left context."""

import torch
from transformers import StaticCache


class HearingGraph:
    """One 80 ms tick. Keep chronological attention keys with absolute RoPE positions."""

    @torch.no_grad()
    def __init__(self, model, extractor):
        self.encoder = encoder = model.audio_encoder
        self.project = model.audio_projector
        self.window = encoder.config.sliding_window
        self.cache = StaticCache(config=encoder.lfm.config, max_cache_len=self.window)
        self.extract = ext = extractor
        self.chunk = torch.zeros(2, 1280, device="cuda")
        self.tail = self.chunk.new_zeros(2, ext.n_fft - ext.hop_length)
        self.filters = torch.from_numpy(ext.mel_filters).to(self.chunk).T
        self.hann = torch.hann_window(ext.win_length, device="cuda")
        self.mels = torch.zeros(
            2, ext.feature_size, 8, device="cuda", dtype=encoder.downsample.conv_in.weight.dtype
        )
        self.index = torch.arange(self.window, device="cuda")
        self.frame = self.index[:1].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.run(first=True)
            for _ in range(3):
                self.run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = self.run()
        self.reset()

    def reset(self):
        self.cache.reset()
        self.tail.zero_()
        self.mels.zero_()
        self.frame.zero_()
        self.first = True

    def run(self, first=False):
        encoder = self.encoder
        ext = self.extract
        pair = torch.cat((self.tail, self.chunk), 1)
        self.tail.copy_(pair[:, -self.tail.shape[1] :])
        spectrum = torch.stft(
            pair,
            n_fft=ext.n_fft,
            hop_length=ext.hop_length,
            win_length=ext.win_length,
            window=self.hann,
            center=False,
            return_complex=True,
        )
        log = (self.filters @ spectrum.abs().square()).log10().clamp(min=ext.log_floor)
        mel = ((log + ext.normalization_offset) / ext.normalization_divisor).to(self.mels.dtype)
        # The first downsample uses the convolution's own zero padding.
        inputs = mel if first else torch.cat((self.mels, mel), -1)
        self.mels.copy_(mel)
        x = encoder.downsample(inputs).transpose(1, 2)[:, -1:]
        for layer in self.cache.layers:
            if not hasattr(layer, "keys"):
                continue
            if layer.keys is None:
                cfg = encoder.lfm.config
                dim = (
                    getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
                )
                shape = x.new_zeros(2, cfg.num_key_value_heads, 1, dim)
                layer.lazy_initialization(shape, shape)
            for view in (layer.keys, layer.values):
                view[:, :, :-1].copy_(view[:, :, 1:].clone())
            layer.cumulative_length.fill_(self.window - 1)
        valid = self.index >= self.window - 1 - self.frame
        encoded = encoder.lfm(
            inputs_embeds=x,
            attention_mask={"full_attention": valid[None, None, None], "conv": None},
            position_ids=self.frame[None],
            past_key_values=self.cache,
            use_cache=True,
            sliding_window=self.window,
        )
        self.frame.add_(1)
        return self.project(encoded.last_hidden_state).chunk(2, dim=0)

    @torch.no_grad()
    def __call__(self, samples):
        self.chunk.copy_(samples)
        if self.first:
            self.first = False
            return self.run(first=True)
        self.graph.replay()
        return self.result
