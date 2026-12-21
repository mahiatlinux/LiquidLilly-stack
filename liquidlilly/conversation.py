"""Full-duplex inference on the caller and the actual speaker return."""

import re
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .audio import CallLevel, CallPace, DuplexMicLevel, Resampler
from .backbone import load_backbone
from .backchannels import PHRASES, load_bank
from .caramel import Caramel, StreamingVoice
from .decode import Decode, FrameGraph
from .hearing import HearingGraph
from .precision import compute_dtype
from .thinker import BC, BREAKS, CLOSE, END, PAD, THINK, TONES, Interface, decode, header
from .yield_head import YieldHead


class Router:
    def __init__(self, tok, nonwords=None):
        self.tok = tok
        self.nonwords = nonwords
        self.spoken = []
        self.thinking = None
        self.tone = "normal"
        self.surfaces = {}
        self.clear()

    def clear(self):
        self.words = []
        self.done = False
        self.stalled = 0
        self.armed = False
        self.plan = ""

    def route(self, y):
        if self.thinking is not None:
            if y == CLOSE:
                self.thinking = None
            else:
                self.thinking += 1
            return
        if self.words and not self.done:
            self.stalled = self.stalled + 1 if y == PAD or y in TONES else 0
        if y == THINK:
            self.thinking = 0
        elif y in TONES:
            self.tone = TONES[y]
            self.armed = True
        elif y == PAD and not self.words:
            self.armed = False
        elif y == END:
            self.armed = False
            self.done = bool(self.plan)
            if not self.done:
                self.words.clear()
        elif y == BC:
            return "ack"
        elif y not in (PAD, CLOSE) and (self.words or y not in BREAKS):
            self.words.append(y)
            self.plan = decode(self.tok, self.words)
            # A style control between sentences can replace the space that
            # normally starts the following token. Restore it for Caramel
            # without changing any token in the Thinker's history.
            self.plan = re.sub(r"([!?]|[a-z]\.)(?=[A-Z])", r"\1 ", self.plan)
            self.plan = re.sub(r"([!?])\.$", r"\1", self.plan)

    def ready(self):
        if self.done or re.search(r"[.!?…]>?$|<p:\d+>$", self.plan):
            return self.plan
        return self.plan.rpartition(" ")[0].strip()

    def phrase_repeats(self):
        # Include the phrase boundary in a four-gram. Otherwise changing
        # punctuation alone defeats the penalty on short repeated replies.
        if len(self.words) < 2:
            return set()

        def key(token):
            if token not in self.surfaces:
                self.surfaces[token] = self.tok.decode([token]).strip().lower()
            return self.surfaces[token]

        def spans(ids):
            group = []
            for t in ids:
                if t in BREAKS or re.fullmatch(r"[.,!?:;…]+", key(t)):
                    yield group
                    group = []
                else:
                    group.append(t)
            yield group

        current = list(spans(self.words))
        fragment = current[-1]
        if len(fragment) != 2:
            return set()
        prior = [part for line in self.spoken for part in spans(line)]
        return {
            part[2]
            for part in [*prior, *current[:-1]]
            if len(part) >= 3 and list(map(key, part[:2])) == list(map(key, fragment))
        }

    def biases(self, z, pad_bias):
        from .thinker import repeated

        z.zero_()
        z[PAD] = pad_bias
        if self.thinking is not None:
            z[THINK] = -torch.inf
            z[PAD:] = -torch.inf
            if self.thinking >= 24:
                z[CLOSE] = 1e6
        else:
            z[CLOSE] = -torch.inf
            for token in repeated(self.spoken, self.words):
                z[token] = -4
            for token in self.phrase_repeats():
                z[token] = -10
            # Match the training grammar. A new sentence starts with its style,
            # so an isolated word fragment cannot start a reply while listening.
            if not self.words and not self.armed:
                z[:THINK] = -torch.inf
                z[END] = -torch.inf
                z[min(BREAKS) :] = -torch.inf
            elif not self.words and self.nonwords is not None:
                # A punctuation-only token cannot initiate spoken English.
                z.index_fill_(0, self.nonwords, -torch.inf)
                z[min(BREAKS) :] = -torch.inf
            elif self.words:
                last = self.words[-1]
                if last not in BREAKS and re.fullmatch(r"[.!?]+", self.tok.decode([last])):
                    z[last] = -torch.inf
            if self.done:
                z[:THINK] = -torch.inf
                z[PAD + 1 :] = -torch.inf
            elif len(self.words) >= 192 or (self.stalled >= 12 and self.words):
                z[END] = 1e6
        return z

    def select(self, z, bias):
        return int((z + self.biases(torch.empty_like(z), bias)).argmax().item())


def onset_seed(reply, stride=2):
    """Each Caramel onset draws two trajectories, starting at seed and seed + 1."""
    if stride not in (1, 2) or reply < 0:
        raise ValueError("Invalid onset sequence")
    return 697 + stride * reply


class Conversation:
    backend = "cuda"
    torch_device = "cuda"
    engine_type = Caramel
    steps = 12

    @torch.no_grad()
    def __init__(self, folder=Path("liquidlilly1"), *, quantize=None):
        if quantize not in (None, "int8"):
            raise ValueError(f"Unsupported quantization: {quantize}")
        self.pad_bias = -5.5
        self.pause_hold = 3
        self.threshold = 0.02
        device = self.torch_device
        self.bank = load_bank(engine_type=self.engine_type)
        policy = YieldHead(normalize=True)
        policy.load_state_dict(load_file(folder / "yield.safetensors"))
        policy.eval().to(device=device, dtype=compute_dtype(device))
        base, self.tok, ext = load_backbone(folder, quantize, device)
        self.nonwords = torch.tensor(
            [
                token
                for piece, token in self.tok.get_vocab().items()
                if token < THINK and not any(c.isalnum() for c in piece.strip("ĠĊĉ"))
            ],
            device=device,
            dtype=torch.long,
        )
        self.pace = CallPace()
        table = base.language_model.get_input_embeddings().weight
        io = Interface(table)
        io.load_state_dict(load_file(folder / "interface.safetensors"))
        self.initialize(base, ext, io.eval(), policy)
        del base, table
        self.engine = self.engine_type(
            steps=self.steps,
            adapter=folder / "voice.safetensors",
            onset=True,
            capacity=1024,
            cpu_embedding=quantize == "int8",
        )
        self.reset()

    def initialize(self, base, ext, io, policy):
        self.capture = HearingGraph(base, ext)
        self.io = io
        self.table = base.language_model.get_input_embeddings().weight
        self.prefix = self.table[torch.tensor(header(self.tok), device=self.torch_device)][None]
        self.lm = Decode(base.language_model)
        self.lm.prefill(self.prefix)
        self.graph = FrameGraph(self.lm, self.io, policy, self.table)

    def pad_history(self):
        x = torch.cat(self.pending, 1)
        x[:, 1::2] = self.io.inputs[0].to(x.dtype)
        return x

    def synchronize(self):
        torch.cuda.synchronize()

    @torch.no_grad()
    def reset(self):
        self.pace.clear()
        self.mic = DuplexMicLevel()
        self.level = CallLevel()
        self.resample = Resampler()
        self.capture.reset()
        self.router = Router(self.tok, self.nonwords)
        self.graph.reset()
        self.acks = deque()
        self.mic_activity = deque(maxlen=6)
        self.previous = []
        self.speech = None
        self.pending = []
        self.rewind = None
        self.final_credit = None
        self.tick = self.due = self.replies = self.ack_index = 0
        self.floor_until = 0
        self.strong_until = -1
        self.caption = None
        self.lm.prefill(self.prefix)

    @property
    def plan(self):
        return self.router.plan

    @property
    def active(self):
        return bool(self.router.words or self.speech)

    def cancel(self):
        self.pace.clear()
        # Keep the exact played audio, removing speculative words from the token stream.
        if self.pending and self.lm.anchor is not None:
            self.rewind = self.pad_history()
        self.final_credit = None
        self.pending.clear()
        self.speech = None
        self.acks.clear()
        self.previous = []
        self.router.clear()
        self.router.thinking = None
        self.graph.risk.fill_(-100.0)

    def reconcile(self):
        """Restore interrupted history after sending the fade, before predicting again."""
        if self.rewind is not None:
            self.lm.refresh_from(self.rewind)
            self.rewind = None

    def observe_caller(self, raw, caller):
        # The yield model was trained on frames 2 to 6 after a caller onset.
        # Restrict it to that context. A return-only spike or a single
        # quiet click must not erase a sentence in progress.
        active = self.mic.active
        if active and np.mean(caller**2) > 10 ** (-52 / 10):
            self.strong_until = self.tick + self.pause_hold
        if active:
            self.floor_until = self.tick + 4
        power = float(np.mean(raw**2)) if active else 0.0
        self.mic_activity.append(2 if power > 1e-4 else int(power > 1e-6))

    def patience(self):
        # A negative PAD bias can launch a reply on frame zero, before the
        # first sound. Only encourage an opening in a recent caller pause.
        # The Thinker still makes the actual decision on every frame.
        if not self.active:
            recent_pause = self.strong_until >= 0 and 0 < self.tick - self.strong_until <= 18
            if not recent_pause:
                return abs(self.pad_bias)
            # Short first turns lack prior conversational context. Give the
            # model a second chance to start only after sustained input and
            # a pause. This never selects the words or supplies a reply.
            if (
                self.replies == 0
                and self.tick - self.strong_until >= 2
                and sum(self.mic.activity) >= 2
            ):
                return self.pad_bias - 4.0
        return self.pad_bias

    def should_yield(self, prob, *, speaking=None):
        if speaking is None:
            speaking = self.speech is not None
        return speaking and prob > self.threshold and sum(self.mic_activity) >= 2

    def predict(self, m, p):
        self.reconcile()
        if self.lm.length + 2 >= len(self.lm.index):
            self.lm.slide(self.prefix.shape[1] + 128)
            if self.lm.anchor is None:
                self.pending.clear()
        if not self.pending:
            self.lm.mark()
        y, prob, a, token = self.graph(m, p, self.router, self.patience())
        cut = self.should_yield(prob)
        if (
            self.pending
            or self.active
            or ((y < THINK or y in TONES) and self.router.thinking is None)
        ):
            self.pending.extend((a, token))
        if not self.active and y == PAD:
            # An abandoned style choice is no longer a speculative reply.
            self.pending.clear()
        if cut:
            self.cancel()
            y = PAD
        return y, prob, cut

    def update(self):
        text = self.router.ready()
        if not text:
            return
        if self.speech is None:
            if len(text.split()) < 2 and not self.router.done:
                return
            self.speech = StreamingVoice(
                self.engine,
                text,
                self.router.tone,
                onset_seed(self.replies),
                self.previous,
                prepared=bool(self.previous),
            )
            self.mic_activity.clear()
            self.strong_until = -1
            self.graph.risk.fill_(-100.0)
            self.replies += 1
        else:
            self.speech.update(text, self.router.tone)

    @torch.no_grad()
    def step(self, pair, *, output_ready=True, playhead=None):
        start = time.perf_counter()
        self.tick += 1
        if (
            self.final_credit is not None
            and playhead is not None
            and playhead[0] >= self.final_credit
        ):
            self.commit()
        caller = self.mic(pair[0])
        self.observe_caller(pair[0], caller)
        tracks = self.resample(torch.from_numpy(np.stack((caller, pair[1]))))
        m, p = self.capture(tracks)
        y, _, cut = self.predict(m, p)
        action = self.router.route(y)
        if (
            action == "ack"
            and not self.active
            and self.tick <= self.floor_until
            and not self.acks
            and self.tick >= self.due
            and output_ready
        ):
            choices = self.bank.get(self.router.tone, self.bank["normal"])
            self.acks.extend(choices[self.ack_index % len(choices)])
            self.ack_index += 1
        self.caption = None
        out = None
        ended = False
        if not cut and self.final_credit is None:
            # Check the floor only at the start of a backchannel. A clip
            # lasts 4 to 8 packets, longer than the floor's four-frame hold.
            if not self.acks and (
                self.speech is None or self.tick < self.due or not output_ready
            ):
                self.update()
            if self.tick >= self.due and output_ready:
                if self.speech is not None:
                    complete = self.router.done and self.speech.plan == (
                        self.plan,
                        self.router.tone,
                    )
                    out, ended = self.pace.patch(self.speech, self.level, complete)
                    # Only expose the text already submitted to the voice. The
                    # planner can be several words ahead or still thinking.
                    words = re.sub(r"<p:\d+>", " ", self.speech.plan[0]).split()
                    self.caption = (self.replies, " ".join(words), ended)
                elif self.acks:
                    out = self.level(self.acks.popleft()) * np.float32(10 ** (-3 / 20))
                    text = PHRASES[(self.ack_index - 1) % len(PHRASES)]
                    self.caption = (-self.ack_index, text, not self.acks)
                if out is not None:
                    self.due = self.tick + 2
        self.synchronize()
        self.cut = cut
        self.elapsed_ms = (time.perf_counter() - start) * 1000
        if ended:
            if playhead is not None:
                self.final_credit = playhead[1] + 1
            else:
                self.commit()
        return self.tick <= self.floor_until, out

    def commit(self):
        self.pace.clear()
        self.previous = self.speech.history[-8:]
        self.engine.prepare_previous(self.previous)
        self.speech = None
        self.final_credit = None
        self.router.spoken.append(tuple(self.router.words))
        self.router.clear()
        self.pending.clear()

    @torch.no_grad()
    def warm(self):
        rng = np.random.default_rng(0)
        for _ in range(4):
            self.step(rng.normal(0, 0.015, (2, 3840)).astype(np.float32))
        voice = StreamingVoice(self.engine, "Good morning.", "warm", 697)
        self.level(voice.patch(False)[0])
        voice.update("Good morning. Welcome back.", "warm")
        self.level(voice.patch(True)[0])
        self.reset()
        self.synchronize()
