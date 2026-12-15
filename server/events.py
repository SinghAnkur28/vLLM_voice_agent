"""Typed events and the per-session event bus.

Stages never call each other: they publish events here and read the ones they subscribed
to from their own bounded queue. The bus is per session (one conversation), lives in one
asyncio loop, and `publish` never blocks, so a slow consumer can't stall the transport.

Drop policy when a subscriber's queue is full: the oldest queued event is dropped and
counted. Audio subscribers get queues big enough (about a minute) that this should never
happen; if it does, `dropped` shows it in the session stats.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

log = logging.getLogger("events")

SAMPLE_RATE = 16000


def now_ns() -> int:
    return time.monotonic_ns()


@dataclass(slots=True, kw_only=True)
class Event:
    t_ns: int = field(default_factory=now_ns)  # server monotonic time when the event was made


# ---------------------------------------------------------------- transport -> stages
@dataclass(slots=True, kw_only=True)
class AudioIn(Event):
    """PCM16 LE mono 16 kHz. `sample0` is the stream position of the first sample.

    The stream timeline has no holes: if chunks are missing (sequence gap that resume
    could not fill), the session publishes zero-filled chunks with `filled=True`.
    """

    seq: int
    client_ts: float
    sample0: int
    pcm: bytes
    filled: bool = False

    @property
    def samples(self) -> int:
        return len(self.pcm) // 2


@dataclass(slots=True, kw_only=True)
class VideoIn(Event):
    seq: int
    client_ts: float
    jpeg: bytes


# ---------------------------------------------------------------- VAD
@dataclass(slots=True, kw_only=True)
class SpeechStarted(Event):
    start_sample: int  # where speech starts (padded back by speech_pad_ms)
    detect_sample: int  # stream position when the VAD decided
    prob: float
    lag_ms: float  # server processing delay: deciding chunk's arrival -> this event


@dataclass(slots=True, kw_only=True)
class SpeechEnded(Event):
    start_sample: int
    end_sample: int  # where speech ends (padded forward by speech_pad_ms)
    detect_sample: int  # stream position when the VAD decided (end + hangover)
    lag_ms: float


@dataclass(slots=True, kw_only=True)
class SpeechPaused(Event):
    """Silence has lasted pause_ms inside a speech segment: a reply may start speculatively."""

    start_sample: int  # segment start
    pause_sample: int  # where the silence began
    detect_sample: int
    lag_ms: float


@dataclass(slots=True, kw_only=True)
class SpeechResumed(Event):
    """Speech came back after a SpeechPaused, before the segment ended."""

    detect_sample: int


@dataclass(slots=True, kw_only=True)
class VadLevel(Event):
    """Max speech probability over the last ~100 ms, for the client's meter."""

    sample: int
    prob: float
    speaking: bool


# ---------------------------------------------------------------- visual
@dataclass(slots=True, kw_only=True)
class KeyframeAdded(Event):
    frame_id: int  # client video seq
    client_ts: float
    reason: str  # first | change | unsettled | heartbeat
    score: float  # change vs the previous keyframe (fraction of thumbnail pixels)
    thumb_jpeg: bytes = b""  # ~160 px preview for the client


@dataclass(slots=True, kw_only=True)
class VisualSelection(Event):
    """The frames that would go to the VLM for the turn that just ended (oldest first)."""

    frame_ids: list[int]
    ages_s: list[float]  # seconds before the latest frame
    image_tokens: int
    frames_seen: int
    select_ms: float
    speech_end_sample: int


# ---------------------------------------------------------------- recording
@dataclass(slots=True, kw_only=True)
class RecordCommand(Event):
    action: str  # "start" | "stop"
    clip_id: str = ""
    notes: str = ""


@dataclass(slots=True, kw_only=True)
class RecordingState(Event):
    active: bool
    clip_id: str
    path: str = ""
    duration_s: float = 0.0
    frames: int = 0
    turns: int = 0
    error: str = ""


# ---------------------------------------------------------------- bus
class Subscription:
    def __init__(self, bus: EventBus, types: tuple[type[Event], ...], name: str, maxsize: int) -> None:
        self.bus = bus
        self.types = types
        self.name = name
        self.maxsize = maxsize
        self.q: asyncio.Queue[Event | None] = asyncio.Queue()
        self.dropped = 0
        self.max_depth = 0

    def offer(self, ev: Event | None) -> None:
        if ev is not None and self.q.qsize() >= self.maxsize:
            self.q.get_nowait()
            self.dropped += 1
            if self.dropped in (1, 10, 100) or self.dropped % 1000 == 0:
                log.warning(
                    "subscriber %s full (%d): dropped %d events", self.name, self.maxsize, self.dropped
                )
        self.q.put_nowait(ev)
        self.max_depth = max(self.max_depth, self.q.qsize())

    async def get(self) -> Event | None:
        """Next event, or None once the bus is closed and the queue is drained."""
        return await self.q.get()

    def __aiter__(self) -> Subscription:
        return self

    async def __anext__(self) -> Event:
        ev = await self.q.get()
        if ev is None:
            raise StopAsyncIteration
        return ev

    @property
    def depth(self) -> int:
        return self.q.qsize()

    def close(self) -> None:
        self.bus.unsubscribe(self)


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[type[Event], list[Subscription]] = defaultdict(list)
        self._all: list[Subscription] = []
        self.published: Counter[str] = Counter()
        self.closed = False

    def subscribe(self, *types: type[Event], name: str, maxsize: int = 1024) -> Subscription:
        sub = Subscription(self, types, name, maxsize)
        for t in types:
            self._subs[t].append(sub)
        self._all.append(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        for t in sub.types:
            if sub in self._subs[t]:
                self._subs[t].remove(sub)
        if sub in self._all:
            self._all.remove(sub)

    def publish(self, ev: Event) -> None:
        if self.closed:
            return
        self.published[type(ev).__name__] += 1
        for sub in self._subs.get(type(ev), ()):
            sub.offer(ev)

    def close(self) -> None:
        """Stop accepting events; each subscriber gets None after its queued events."""
        if self.closed:
            return
        self.closed = True
        for sub in self._all:
            sub.offer(None)

    def depths(self) -> dict[str, dict[str, int]]:
        return {s.name: {"depth": s.depth, "max": s.max_depth, "dropped": s.dropped} for s in self._all}
