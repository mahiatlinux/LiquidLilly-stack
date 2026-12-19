from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from liquidlilly.audio import CallPace, DuplexMicLevel
from liquidlilly.caramel import StreamingVoice
from liquidlilly.conversation import Conversation, Router
from liquidlilly.thinker import BC, CLOSE, END, FIRST, IDS, PAD, THINK


class Codec:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()


def test_greedy_pad_patience_and_word_boundaries():
    router = Router(Codec())
    z = torch.zeros(FIRST + len(IDS))
    z[42] = 2
    assert router.select(z.clone(), 1) == PAD
    router.route(IDS["<tone:normal>"])
    assert router.select(z.clone(), 3) == PAD
    assert router.select(z.clone(), 1) == 42
    router.route(THINK)
    for _ in range(24):
        router.route(42)
    assert router.select(z, 0) == CLOSE
    router.route(CLOSE)
    for t in b"Here we g":
        router.route(t)
    assert router.ready() == "Here we"
    router.route(END)
    assert router.ready() == "Here we g"


def test_sentence_style_transition_preserves_words_and_text_history():
    router = Router(Codec())
    for token in [*b"Great!", IDS["<tone:warm>"], *b"How was it?.", END]:
        router.route(token)
    assert router.ready() == "Great! How was it?"
    assert router.tone == "warm"
    assert bytes(router.words) == b"Great!How was it?."


def test_only_loud_ends_get_one_bounded_release_packet():
    voice = StreamingVoice.__new__(StreamingVoice)
    voice.waiting = False
    voice.history = [None] * 6
    voice.cap = 8
    voice.position = 81
    voice.engine = SimpleNamespace(capacity=512)
    samples = np.full(7680, 0.1, np.float32)
    voice.advance = lambda: (samples.copy(), True)
    initial, done = voice.patch(True)
    assert not done and np.array_equal(initial, samples)
    samples[2400:3360] = 0
    tail, done = voice.patch(True)
    assert done and tail[0] == initial[-1] and not tail[3360:].any()
    samples[-480:] = 0
    assert voice.patch(True)[1]
    samples[:] = 0.1
    voice.cap = len(voice.history)
    assert voice.patch(True)[1]


def test_router_timeout_does_not_invent_a_reply():
    router = Router(Codec())
    z = torch.zeros(FIRST + len(IDS))
    z[PAD] = 2
    for _ in range(22):
        router.route(PAD)
    assert router.select(z, 0) == PAD
    for token in b"four":
        router.route(token)
    for _ in range(12):
        router.route(PAD)
    assert router.select(z, 0) == END
    router.route(END)
    assert router.done and router.ready() == "four"
    z[77] = 100
    assert router.select(z, 0) == PAD


def test_play_started_ack_to_completion_after_floor_expires(monkeypatch):
    call = Conversation.__new__(Conversation)
    call.pace = CallPace()
    call.tick = call.due = call.ack_index = 0
    call.floor_until = 1
    call.final_credit = call.speech = None
    call.router = Router(Codec())
    call.mic = DuplexMicLevel()
    call.mic_activity = deque(maxlen=6)
    call.acks = deque()
    call.bank = {"normal": [np.ones((7, 7680), np.float32)]}
    call.level = lambda x: x
    call.resample = lambda _: SimpleNamespace(cuda=lambda: None)
    call.capture = lambda _: (None, None)
    call.predict = lambda *_: (BC if call.tick == 1 else PAD, 0.0, False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    pair = np.zeros((2, 3840), dtype=np.float32)
    packets = [call.step(pair)[1] for _ in range(16)]
    assert [i for i, p in enumerate(packets) if p is not None] == list(range(0, 14, 2))
    assert not call.acks


def test_one_word_waits_for_continuation_but_a_finished_word_can_play(monkeypatch):
    call = Conversation.__new__(Conversation)
    call.pace = CallPace()
    call.speech = None
    call.router = Router(Codec())
    call.replies = 0
    call.engine = object()
    call.previous = []
    call.graph = SimpleNamespace(risk=torch.ones(4))
    call.mic_activity = deque([2])
    monkeypatch.setattr(
        "liquidlilly.conversation.StreamingVoice",
        lambda _, text, *args, **kw: SimpleNamespace(text=text),
    )
    for word in b"Hello!":
        call.router.route(word)
    call.update()
    assert call.speech is None
    call.router.route(END)
    call.update()
    assert call.speech.text == "Hello!"
    assert not call.mic_activity and call.strong_until == -1
    assert (call.graph.risk == -100).all()


def test_reply_waits_for_playback_and_cancel_discards_unheard_words():

    call = Conversation.__new__(Conversation)
    call.pace = CallPace()
    call.router = Router(Codec())
    call.router.route(IDS["<tone:gentle>"])
    for token in b"all done":
        call.router.route(token)
    call.router.route(END)
    call.final_credit = 7
    call.pending = [torch.randn((1, 1, 3)) for _ in range(4)]
    call.io = SimpleNamespace(inputs=torch.ones((1, 3)))
    call.graph = SimpleNamespace(risk=torch.ones(4))
    restored = []
    call.lm = SimpleNamespace(anchor=object(), refresh_from=restored.append)
    call.acks = deque()
    call.speech = SimpleNamespace(history=list(range(13)))
    call.cancel()
    assert call.final_credit is None and not call.router.spoken and not call.active
    assert not restored and not call.previous
    call.reconcile()
    call.reconcile()
    assert len(restored) == 1
    assert torch.all(restored[0][:, 1::2] == 1)
    call.speech = SimpleNamespace(history=list(range(13)))
    call.router.route(72)
    prepared = []
    call.engine = SimpleNamespace(prepare_previous=prepared.append)
    call.commit()
    assert prepared == [list(range(5, 13))]
    assert call.router.spoken == [(72,)] and call.previous == list(range(5, 13))


def test_paired_slide_keeps_speculative_rewind():
    from liquidlilly.decode import Decode

    lm = Decode.__new__(Decode)
    attention = SimpleNamespace(
        keys=torch.randn(1, 1, 22, 4),
        values=torch.randn(1, 1, 22, 4),
        cumulative_length=torch.tensor(14),
    )
    tail = torch.tensor([4.0])
    lm.language = SimpleNamespace(
        config=SimpleNamespace(layer_types=["conv", "full_attention"]),
        rotary_emb=SimpleNamespace(full_attention_inv_freq=torch.zeros(2)),
    )
    lm.cache = SimpleNamespace(layers=[SimpleNamespace(conv_states={"tail": tail}), attention])
    lm.length = 14
    lm.index = torch.arange(22)
    lm.mark()
    tail.add_(1)
    attention.cumulative_length.add_(6)
    lm.length += 6
    lm.slide(4, 6)
    assert lm.length == 14 and lm.anchor[0] == 8
    lm.run = lambda x, pos: pos
    positions = lm.refresh_from(torch.empty(1, 6, 1))
    assert positions.tolist() == list(range(8, 14))
    assert tail.item() == 4 and attention.cumulative_length.item() == 8


def test_stream_prompt_precedes_new_text_and_is_reused():
    seen = []

    def condition(text, tone, history, *, previous, reuse_prompt):
        seen.append((text, list(history), previous, reuse_prompt))
        return 50

    engine = SimpleNamespace(
        condition=condition,
        device="cpu",
        capacity=512,
        vocoder=SimpleNamespace(reset=lambda: None),
        context=torch.ones(1),
        cond=torch.ones(1),
        tokens=lambda text, tone: [1, 10, 101],
    )
    stream = StreamingVoice(engine, "Good", "warm", 123, list(range(12)))
    stream.history.append(99)
    stream.update("Good morning.", "warm")
    span = tuple(range(4, 12))
    assert seen == [("Good", [], span, False), ("Good morning.", [99], span, True)]


def test_no_punctuation_only_voice_or_duplicate_bang():
    router = Router(Codec(), torch.tensor([ord("!"), ord(".")]))
    router.route(IDS["<tone:happy>"])
    z = torch.zeros(FIRST + len(IDS))
    z[ord("!")] = 100
    z[ord("A")] = 25
    assert router.select(z, 0) == ord("A")
    router.route(ord("A"))
    assert router.select(z, 0) == ord("!")
    router.route(ord("!"))
    z[END] = 50
    assert router.select(z, 0) == END


def test_stream_prefix_keeps_prepared_continuation():
    reused = []

    def cond(*args, previous, reuse_prompt):
        reused.append((previous, reuse_prompt))
        return 44

    engine = SimpleNamespace(
        condition=cond,
        device="cpu",
        capacity=512,
        vocoder=SimpleNamespace(reset=lambda: None),
        context=torch.ones(1),
        cond=torch.ones(1),
        tokens=lambda text, tone: [1, 10, 101],
    )
    StreamingVoice(engine, "Stay here.", "gentle", 123, list(range(8)), prepared=True)
    assert reused == [(tuple(range(8)), True)]


def test_onset_candidates_do_not_recycle_the_previous_alternate():
    from liquidlilly.conversation import onset_seed

    seeds = [onset_seed(i) + take for i in range(100) for take in (0, 1)]
    assert seeds[:2] == [697, 698]
    assert len(set(seeds)) == len(seeds)
    assert onset_seed(1, 1) == 698
    with pytest.raises(ValueError):
        onset_seed(0, 0)


def test_onset_prefers_periodic_voice_to_silence():
    from liquidlilly.caramel import VoiceStream

    stream = VoiceStream.__new__(VoiceStream)
    quiet = np.zeros(7680, dtype=np.float32)
    tone = np.sin(2 * np.pi * 180 * np.arange(7680) / 48000).astype(np.float32) * 0.2
    assert stream.select_onset([quiet, tone]) == 1
    assert stream.select_onset([tone, quiet]) == 0
    assert stream.select_onset([quiet, quiet]) == 0


def test_startup_zeros_must_not_make_room_noise_hold_the_floor():

    rng = np.random.default_rng(725)
    for rms in (0.0014, 0.0022, 0.0035):
        mic = DuplexMicLevel()
        zeros = np.zeros(3840, np.float32)
        for _ in range(6):
            mic(zeros)
        assert mic.floor == -60
        for _ in range(25):
            room = rng.normal(0, rms, 3840).astype(np.float32)
            np.testing.assert_array_equal(room, mic(room))
            assert not mic.active
        click = room.copy()
        click[:240] += 0.07
        mic(click)
        assert not mic.active
        for _ in range(5):
            mic(room + 0.02)
            assert mic.active
        mic(room)
        assert not mic.active and sum(mic.activity) == 5


def test_startup_second_chance_only_during_first_pause():

    call = Conversation.__new__(Conversation)
    call.pace = CallPace()
    call.router = Router(Codec())
    call.speech = None
    call.mic = DuplexMicLevel()
    call.mic_activity = deque(maxlen=6)
    call.strong_until = -1
    call.replies = 0
    call.pause_hold = 3
    call.tick = 0
    call.pad_bias = -5.5

    def tick(level):
        call.tick += 1
        x = np.full(3840, level, np.float32)
        call.observe_caller(x, call.mic(x))
        return call.patience()

    assert all(tick(0) == 5.5 for _ in range(6))
    assert all(tick(0.002) == 5.5 for _ in range(8))
    assert all(tick(0.02) == 5.5 for _ in range(4))
    assert all(tick(0.002) == 5.5 for _ in range(3))
    assert tick(0.002) == -5.5
    assert tick(0.002) == -9.5
    call.replies = 1
    assert tick(0.002) == -5.5
    for _ in range(18):
        tick(0.002)
    assert call.patience() == 5.5
