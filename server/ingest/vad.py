"""Voice activity detection: Silero VAD v6 (ONNX, CPU) plus a streaming segmenter.

- `SileroModel` wraps one ONNX session, shared by every session in the process.
- `SileroStream` keeps one audio stream's recurrent state and 64-sample context. It feeds
  the model exactly as silero-vad's own `OnnxWrapper` does: 512 new samples per call,
  with the previous call's last 64 samples prepended.
- `Segmenter` turns per-window probabilities into speech start/end decisions. It follows
  silero-vad's `VADIterator` (threshold with a lower exit threshold, a silence hangover
  before ending, padding) and adds `min_speech_ms`: speech must stay above the threshold
  that long before a start is declared, which filters clicks and coughs.
- `VadStage` is the asyncio stage: AudioIn in, SpeechStarted / SpeechEnded / VadLevel out.

One 512-sample window takes about 0.11 ms on one CPU thread (measured on the lab server),
so the stage runs inline in the event loop and yields every few windows during bursts.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from ..events import (
    SAMPLE_RATE,
    AudioIn,
    EventBus,
    SpeechEnded,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    VadLevel,
    now_ns,
)
from ..metrics.timing import JsonlSink

log = logging.getLogger("ingest.vad")

WINDOW = 512  # samples per model call at 16 kHz (32 ms)
CONTEXT = 64
LEVEL_EVERY = 3  # windows per VadLevel event (~100 ms)


class SileroModel:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        if not Path(path).is_file():
            raise FileNotFoundError(f"Silero VAD model not found at {path}. Run: make models")
        opts = ort.SessionOptions()
        # one thread: the model is tiny, and this host has 224 cores that onnxruntime
        # would otherwise spin up a pool for
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.path = Path(path)

    def stream(self) -> SileroStream:
        return SileroStream(self)


class SileroStream:
    _SR = np.array(SAMPLE_RATE, dtype=np.int64)

    def __init__(self, model: SileroModel) -> None:
        self.session = model.session
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 window in [-1, 1]."""
        x = np.concatenate([self.context, window]).astype(np.float32, copy=False)[None, :]
        out, self.state = self.session.run(None, {"input": x, "state": self.state, "sr": self._SR})
        self.context = x[0, -CONTEXT:].copy()
        return float(out[0, 0])

    def probs(self, audio: np.ndarray) -> np.ndarray:
        """Probabilities for a whole float32 signal (offline use: eval, tests)."""
        n = len(audio) // WINDOW
        return np.array([self(audio[i * WINDOW : (i + 1) * WINDOW]) for i in range(n)], dtype=np.float32)


@dataclass
class VadParams:
    threshold: float = 0.5
    neg_threshold: float | None = None  # exit threshold; default threshold - 0.15
    min_speech_ms: int = 64
    min_silence_ms: int = 200  # end-of-speech hangover
    speech_pad_ms: int = 30
    pause_ms: int = 64  # silence after which SpeechPaused fires (speculative reply start); < min_silence_ms

    @property
    def exit_threshold(self) -> float:
        return self.neg_threshold if self.neg_threshold is not None else max(self.threshold - 0.15, 0.01)


class Segmenter:
    """Streaming speech/silence decisions from per-window probabilities.

    `update(prob, window_end)` is called once per 512-sample window with the stream
    position just after that window. It returns at most one decision:
      ("start", start_sample, detect_sample)
      ("pause", start_sample, silence_start_sample, detect_sample)   once per silence, after pause_ms
      ("resume", detect_sample)                                      speech back after a pause
      ("end", start_sample, end_sample, detect_sample)
    """

    def __init__(self, params: VadParams | None = None, sample_rate: int = SAMPLE_RATE) -> None:
        self.p = params or VadParams()
        self.sr = sample_rate
        self.reset()

    def reset(self) -> None:
        self.speaking = False
        self.run_start: int | None = None  # first window of the current above-threshold run
        self.temp_end: int | None = None  # where the current silence began (while speaking)
        self.seg_start = 0
        self.last_end = 0
        self.paused = False

    def _samples(self, ms: int) -> int:
        return int(self.sr * ms / 1000)

    def set_params(self, params: VadParams) -> None:
        self.p = params

    def update(self, prob: float, window_end: int) -> tuple | None:
        p = self.p
        window_start = window_end - WINDOW
        pad = self._samples(p.speech_pad_ms)
        if not self.speaking:
            if prob >= p.threshold:
                if self.run_start is None:
                    self.run_start = window_start
                if window_end - self.run_start >= max(self._samples(p.min_speech_ms), WINDOW):
                    self.speaking = True
                    self.temp_end = None
                    self.seg_start = max(self.last_end, self.run_start - pad)
                    self.run_start = None
                    return ("start", self.seg_start, window_end)
            else:
                self.run_start = None
            return None

        if prob >= p.threshold:
            self.temp_end = None
            if self.paused:
                self.paused = False
                return ("resume", window_end)
        elif prob < p.exit_threshold:
            if self.temp_end is None:
                self.temp_end = window_start
            silence = window_end - self.temp_end
            if silence >= self._samples(p.min_silence_ms):
                end = min(self.temp_end + pad, window_end)
                self.speaking = False
                self.temp_end = None
                self.paused = False
                self.last_end = end
                return ("end", self.seg_start, end, window_end)
            if not self.paused and silence >= self._samples(p.pause_ms):
                self.paused = True
                return ("pause", self.seg_start, self.temp_end, window_end)
        return None


def segments_from_probs(probs: np.ndarray, params: VadParams) -> list[dict]:
    """Run the segmenter over precomputed probabilities (offline eval)."""
    seg = Segmenter(params)
    out: list[dict] = []
    for i, pr in enumerate(probs):
        d = seg.update(float(pr), (i + 1) * WINDOW)
        if d and d[0] == "start":
            out.append({"start": d[1], "start_detect": d[2], "end": None, "end_detect": None})
        elif d and d[0] == "end":
            out[-1].update(end=d[2], end_detect=d[3])
    if out and out[-1]["end"] is None:  # still speaking at the end of the signal
        out[-1].update(end=len(probs) * WINDOW, end_detect=None)
    return out


class VadStage:
    """AudioIn -> SpeechStarted / SpeechEnded / VadLevel."""

    def __init__(
        self, bus: EventBus, model: SileroModel, params: VadParams, sink: JsonlSink | None = None
    ) -> None:
        self.bus = bus
        self.sub = bus.subscribe(AudioIn, name="vad", maxsize=2048)  # ~65 s of 32 ms chunks
        self.stream = model.stream()
        self.seg = Segmenter(params)
        self.sink = sink
        self.pos = 0  # stream samples consumed into windows
        self.windows = 0
        self.speech_segments = 0
        self._buf = np.zeros(0, dtype=np.float32)

    def set_params(self, params: VadParams) -> None:
        self.seg.set_params(params)
        if self.sink:
            self.sink.write("vad_params", **asdict(params))

    async def run(self) -> None:
        level_max = 0.0
        async for ev in self.sub:
            assert isinstance(ev, AudioIn)
            x = np.frombuffer(ev.pcm, dtype="<i2").astype(np.float32) / 32768.0
            self._buf = np.concatenate([self._buf, x]) if len(self._buf) else x
            done = 0
            while len(self._buf) - done >= WINDOW:
                prob = self.stream(self._buf[done : done + WINDOW])
                done += WINDOW
                self.pos += WINDOW
                self.windows += 1
                level_max = max(level_max, prob)
                decision = self.seg.update(prob, self.pos)
                if decision is not None:
                    self._emit(decision, prob, ev.t_ns)
                if self.windows % LEVEL_EVERY == 0:
                    self.bus.publish(
                        VadLevel(sample=self.pos, prob=round(level_max, 3), speaking=self.seg.speaking)
                    )
                    level_max = 0.0
                if self.windows % 16 == 0:
                    await asyncio.sleep(0)  # a resend burst must not hog the loop
            self._buf = self._buf[done:]

    def _emit(self, d: tuple, prob: float, arrival_ns: int) -> None:
        lag_ms = (now_ns() - arrival_ns) / 1e6
        if d[0] == "start":
            ev = SpeechStarted(
                start_sample=d[1], detect_sample=d[2], prob=round(prob, 3), lag_ms=round(lag_ms, 3)
            )
        elif d[0] == "pause":
            ev = SpeechPaused(
                start_sample=d[1], pause_sample=d[2], detect_sample=d[3], lag_ms=round(lag_ms, 3)
            )
        elif d[0] == "resume":
            ev = SpeechResumed(detect_sample=d[1])
        else:
            self.speech_segments += 1
            ev = SpeechEnded(start_sample=d[1], end_sample=d[2], detect_sample=d[3], lag_ms=round(lag_ms, 3))
        self.bus.publish(ev)
        if self.sink:
            data = {f.name: getattr(ev, f.name) for f in fields(ev) if f.name != "t_ns"}
            self.sink.write(type(ev).__name__, t_ns=ev.t_ns, **data)
