"""Build the short acknowledgment bank once with the original Caramel voice."""

from pathlib import Path

import numpy as np
import torch

from .caramel import Caramel, VoiceStream

PHRASES = ("Mm-hm.", "Yeah.", "Right.", "Okay.", "Oh nice!", "I see.")
# One selected take per phrase, in playback order.
SEEDS = {
    "normal": (698, 700, 697, 699, 698, 700),
    "warm": (697, 700, 700, 699, 700, 700),
    "gentle": (698, 700, 697, 697, 697, 700),
    "playful": (698, 700, 697, 699, 700, 699),
    "happy": (698, 697, 698, 700, 700, 699),
    "thinking": (698, 700, 697, 699, 700, 700),
}
MAC_SEEDS = {
    **SEEDS,
    "normal": (698, 700, 697, 699, 697, 700),
    "gentle": (698, 700, 697, 697, 699, 700),
    "happy": (697, 697, 698, 700, 700, 699),
}


@torch.inference_mode()
def render(engine_type=Caramel):
    engine = engine_type(steps=16)
    takes = MAC_SEEDS if engine.device == "cpu" else SEEDS
    for style, seeds in takes.items():
        for i, (text, seed) in enumerate(zip(PHRASES, seeds, strict=True)):
            voice = VoiceStream(engine, text, style, seed)
            packets = []
            # Cap generous enough for numerics across GPUs: the seed takes were
            # selected on bf16 hardware, and fp16/emulated-bf16 machines render
            # slightly longer clips (observed 27 patches on a Tesla T4).
            for _ in range(40):
                packet, done = voice.advance()
                packets.append(packet)
                if done:
                    break
            else:
                raise RuntimeError(f"Unfinished acknowledgment: {style} {i}")
            yield f"{style}-{i}", np.stack(packets)


def load_bank(path=Path("models/backchannels-v1.npz"), *, engine_type=Caramel):
    if not path.exists():
        print("Synthesizing short acknowledgments for first use…", flush=True)
        cache = path.with_suffix(".tmp.npz")
        np.savez(cache, **dict(render(engine_type)))
        cache.replace(path)
    with np.load(path, allow_pickle=False) as clips:
        bank = {style: [clips[f"{style}-{i}"] for i in range(len(PHRASES))] for style in SEEDS}
    for group in bank.values():
        for clip in group:
            if (
                clip.ndim != 2
                or clip.shape[1] != 7680
                or not len(clip)
                or not np.isfinite(clip).all()
            ):
                raise ValueError(f"Invalid acknowledgment cache. Remove {path} and restart.")
    return bank
