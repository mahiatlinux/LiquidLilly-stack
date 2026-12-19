"""Stream the upstream voice EQ and level one immutable 160 ms patch at a time."""

import math
from collections import deque
from functools import cache

import numpy as np
import torch
import torchaudio
from scipy import ndimage, signal


class VoiceLevel:
    """No additional queued audio. Limit only against peaks in the current patch."""

    def __init__(self):
        # Cloudy's original 72 Hz cut and 1 dB presence filter, with persistent state.
        w = 2 * math.pi * 2700 / 48000
        a = 10**0.025
        alpha = math.sin(w) / 1.6
        mid = -2 * math.cos(w)
        presence = signal.tf2sos(
            [1 + alpha * a, mid, 1 - alpha * a], [1 + alpha / a, mid, 1 - alpha / a]
        )
        self.sos = np.vstack(
            (signal.butter(2, 72, "highpass", fs=48000, output="sos"), presence)
        )
        self.state = np.zeros((len(self.sos), 2))
        self.db = None
        self.tail = 0.0

    def __call__(self, samples):
        if samples.shape != (7680,) or not np.isfinite(samples).all():
            raise ValueError("Expected a finite 160 ms voice patch")
        x, self.state = signal.sosfilt(self.sos, samples, zi=self.state)
        blocks = x.reshape(-1, 48)
        power = np.mean(blocks**2, axis=1)
        active = power[power > 1.0e-5]
        # Ignore pauses and room tone. Make one slow gain adjustment per patch.
        if len(active) >= 15:
            target = np.clip(-21.5 - 10 * np.log10(active.mean()), -6, 15)
            if self.db is None:
                self.db = target
            end = self.db + np.clip((target - self.db) * 0.35, -2.5, 1.5)
        else:
            end = self.db if self.db is not None else 0.0
        begin = end if self.db is None else self.db
        if self.db is not None:
            self.db = end
        gain = np.linspace(begin, end, len(blocks))
        peaks = np.max(np.abs(blocks), axis=1)
        trim = np.minimum(0, 20 * np.log10(0.74 / np.maximum(peaks, 1e-8)) - gain)
        # The whole patch has already been generated. Use its local peak envelope
        # and keep the limiter's release into the following patch.
        trim = ndimage.minimum_filter1d(trim, 17, mode="nearest")
        trim = ndimage.gaussian_filter1d(trim, 2, mode="nearest", truncate=3)
        trim = np.minimum(trim, self.tail + np.arange(len(trim)) * 0.21)
        self.tail = trim[-1]
        db = np.interp(np.arange(len(x)) / 48, np.arange(len(trim)), gain + trim)
        return (x * 10 ** (db / 20)).astype(np.float32)


class CallLevel(VoiceLevel):
    def __init__(self):
        super().__init__()
        self.db = 1.5


class DuplexMicLevel:
    """Estimate room level on ungained samples, excluding empty browser startup frames."""

    def __init__(self):
        self.gain = 0.0
        self.floor = -60.0
        self.recent = deque(maxlen=200)
        self.active = False
        self.activity = deque(maxlen=12)

    def __call__(self, x):
        power = np.mean(x.reshape(8, 480) ** 2, axis=1)
        # A zero-filled worklet frame says nothing about the room. A low
        # quantile tracks steady sound without following the peaks of words.
        self.recent.extend(power[power > 1e-8])
        if self.recent:
            levels = np.asarray(self.recent)
            k = len(levels) // 5
            quiet = float(np.partition(levels, k)[k])
            self.floor = min(-48.0, 10 * math.log10(quiet))
        # A single impulse must not open the response window. Measure before
        # gain so that boosting a quiet speaker cannot also prolong a turn.
        threshold = max(-60.0, self.floor + 7.0)
        self.active = np.count_nonzero(power > 10 ** (threshold / 10)) >= 3
        self.activity.append(self.active)
        if self.active:
            db = 10 * math.log10(float(power.mean()) + 1e-12)
            self.gain += 0.04 * (np.clip(-33 - db, -6, 18) - self.gain)
        gain = self.gain if self.active else min(self.gain, 0.0)
        return np.clip(x * 10 ** (gain / 20), -1, 1).astype(np.float32)


class CallPace:
    """Pitch-preserving overlap-add on voiced regions, with fixed 160 ms wire packets.

    Match one or two pitch periods inside each 32 ms section. Leave noise,
    consonant bursts and silence alone. Work only on samples already synthesized.
    """

    packet = 7680
    overlap = 672
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap))).astype(np.float32)

    def __init__(self):
        self.clear()

    def clear(self):
        self.tail = np.empty(0, np.float32)
        self.closed = False

    def extend(self, frame):
        # Cross-fade back to a matching stretch of waveform before continuing.
        start = 640
        hi = 430
        lo = 142
        a = frame[start : start + self.overlap]
        power = float(a @ a)
        if power < len(a) * 1.0e-5:
            return frame
        b = frame[start - hi : start + self.overlap - lo]
        dots = np.correlate(b, a, mode="valid")
        energy = np.r_[0.0, np.cumsum(b * b, dtype=np.float64)]
        similarity = 2 * dots / (power + energy[self.overlap :] - energy[: -self.overlap])
        offset = int(
            np.argmax(similarity - 0.12 * np.abs(np.arange(len(dots)) - (hi - 306)) / 164)
        )
        if similarity[offset] < 0.42:
            return frame
        lag = hi - offset
        blend = a + self.ramp * (b[offset : offset + self.overlap] - a)
        return np.concatenate((frame[:start], blend, frame[start + self.overlap - lag :]))

    def patch(self, voice, level, complete):
        if not self.closed and len(self.tail) < self.packet:
            raw, self.closed = voice.patch(complete)
            wave = level(raw)
            self.tail = np.concatenate(
                [self.tail, *(self.extend(block) for block in wave.reshape(5, -1))]
            )
            if self.closed:
                # A quiet partial packet can be discarded only after an audible
                # ending has had space to decay. Never drop a voiced remainder.
                sound = np.flatnonzero(np.abs(self.tail) > 0.001)
                if len(sound):
                    n = max(
                        self.packet,
                        ((int(sound[-1]) + 1 + 3840 + self.packet - 1) // self.packet)
                        * self.packet,
                    )
                    if n < len(self.tail) and np.max(np.abs(self.tail[n:])) < 0.0002:
                        self.tail = self.tail[:n]
        block = self.tail[: self.packet]
        self.tail = self.tail[self.packet :]
        if len(block) < self.packet:
            block = np.pad(block, (0, self.packet - len(block)))
        return block, self.closed and len(self.tail) == 0


class Resampler:
    """Retain both sides of the sinc kernel. Shift by 24 samples to use only past audio."""

    def __init__(self):
        self.front = torchaudio.transforms.Resample(48000, 16000)
        assert self.front.width + 3 <= 24
        self.tail = torch.zeros(2, 48)

    def __call__(self, x):
        if x.ndim != 2 or x.shape[0] != 2 or x.size(1) % 3:
            raise ValueError("Expected aligned stereo at 48 kHz")
        y = torch.cat((self.tail, x), -1)
        self.tail = y[:, -48:].clone()
        return self.front(y)[:, 8:-8].contiguous()


RATE = 48000


@cache
def voice_filter(sr):

    return signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")


def fry_hnr(wav, sr=RATE):
    """Upstream Caramel take-scoring features: harmonic clarity and creaky-voice fraction."""

    sos_voice = voice_filter(sr)
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)
    band = signal.sosfilt(sos_voice, wav).astype(np.float32)
    n_f = (len(band) - win) // hop + 1
    if n_f < 4:
        return 0.0, 1.0
    frames = np.lib.stride_tricks.as_strided(
        band, shape=(n_f, win), strides=(band.strides[0] * hop, band.strides[0])
    )
    frms = np.sqrt(np.mean(frames * frames, axis=1))
    p90 = float(np.percentile(frms, 90)) + 1e-8
    voiced = frames[frms > max(0.012, 0.25 * p90)]
    if len(voiced) < 4:
        return 0.0, 1.0
    v = voiced - voiced.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(v, n=nfft, axis=1)
    ac = np.fft.irfft(spec.real**2 + spec.imag**2, n=nfft, axis=1)
    r = ac[:, lag_lo:lag_hi] / (ac[:, 0:1] + 1e-8)
    return float(np.median(r.max(axis=1))), float(np.mean(r.argmax(axis=1) + lag_lo > fry_lag))
