"""Record mode: save exactly what the server receives as a replayable clip.

    data/clips/<clip_id>/audio.wav          PCM16 mono 16 kHz (zero-filled where chunks were lost)
    data/clips/<clip_id>/frames/NNNNNN_MMMMMMM.jpg   frame index, ms from clip start
    data/clips/<clip_id>/clip.json          labels (schema in docs/DATA_PLAN.md)

Speech turns in clip.json are pre-filled from the live VAD (`label_status: "vad_auto"`);
correct them by hand before using the clip as ground truth.

Timing: clip time 0 is the first recorded audio sample. Frames are placed with the
client's clock: the first audio chunk's client_ts marks the end of its 32 ms of audio.

Start and stop arrive as RecordCommand events on the bus, so everything published before
the command is handled before it (the bus keeps order per subscriber).
"""

from __future__ import annotations

import json
import logging
import re
import time
import wave
from collections.abc import Callable
from pathlib import Path

from ..events import (
    SAMPLE_RATE,
    AudioIn,
    EventBus,
    RecordCommand,
    RecordingState,
    SpeechEnded,
    SpeechStarted,
    VideoIn,
)

log = logging.getLogger("ingest.recorder")

CLIP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class Recorder:
    def __init__(self, bus: EventBus, clips_dir: Path, meta: Callable[[], dict] | None = None) -> None:
        self.bus = bus
        self.clips_dir = Path(clips_dir)
        self.meta = meta or dict
        self.sub = bus.subscribe(
            AudioIn, VideoIn, SpeechStarted, SpeechEnded, RecordCommand, name="recorder", maxsize=4096
        )
        self.active = False
        self.speech_start: int | None = None  # open VAD segment, tracked even when not recording
        self._reset()

    def _reset(self) -> None:
        self.clip_id = ""
        self.dir: Path | None = None
        self.wav: wave.Wave_write | None = None
        self.notes = ""
        self.sample0: int | None = None
        self.samples = 0
        self.filled = 0
        self.anchor_ms: float | None = None
        self.frames = 0
        self.segments: list[tuple[int, int | None]] = []
        self.started_wall = 0.0

    async def run(self) -> None:
        while True:
            ev = await self.sub.get()
            if ev is None:
                break
            try:
                self.handle(ev)
            except OSError as e:  # disk full, permissions: stop recording, keep the session alive
                log.exception("recording failed")
                self._abort(str(e))
        if self.active:
            self._finish()

    # ---------------------------------------------------------------- events
    def handle(self, ev) -> None:
        if isinstance(ev, RecordCommand):
            if ev.action == "start":
                self._start(ev.clip_id, ev.notes)
            elif ev.action == "stop" and self.active:
                self._finish()
        elif isinstance(ev, SpeechStarted):
            self.speech_start = ev.start_sample
            if self.active:
                self.segments.append((ev.start_sample, None))
        elif isinstance(ev, SpeechEnded):
            self.speech_start = None
            if self.active:
                if self.segments and self.segments[-1][1] is None:
                    self.segments[-1] = (self.segments[-1][0], ev.end_sample)
                else:  # speech began before recording started
                    self.segments.append((ev.start_sample, ev.end_sample))
        elif not self.active:
            return
        elif isinstance(ev, AudioIn):
            if self.sample0 is None:
                self.sample0 = ev.sample0
                self.anchor_ms = ev.client_ts - 1000 * ev.samples / SAMPLE_RATE
                if self.speech_start is not None:
                    self.segments.append((self.speech_start, None))
            self.wav.writeframesraw(ev.pcm)
            self.samples += ev.samples
            if ev.filled:
                self.filled += ev.samples
        elif isinstance(ev, VideoIn):
            if self.anchor_ms is None:
                return  # no audio yet, so no timeline to place the frame on
            ms = round(ev.client_ts - self.anchor_ms)
            if ms < 0:
                return
            (self.dir / "frames" / f"{self.frames:06d}_{ms:07d}.jpg").write_bytes(ev.jpeg)
            self.frames += 1

    # ---------------------------------------------------------------- start / stop
    def _start(self, clip_id: str, notes: str) -> None:
        if self.active:
            self._publish(error=f"already recording {self.clip_id}")
            return
        clip_id = clip_id.strip() or time.strftime("rec_%Y%m%d_%H%M%S")
        if not CLIP_ID_RE.match(clip_id):
            self._publish(error="clip name: letters, digits, _ and - only (max 64)", clip_id=clip_id)
            return
        d = self.clips_dir / clip_id
        if d.exists():
            self._publish(error=f"clip {clip_id} already exists", clip_id=clip_id)
            return
        (d / "frames").mkdir(parents=True)
        self._reset()
        self.clip_id, self.dir, self.notes = clip_id, d, notes
        self.wav = wave.open(str(d / "audio.wav"), "wb")  # noqa: SIM115 (open until the clip stops)
        self.wav.setnchannels(1)
        self.wav.setsampwidth(2)
        self.wav.setframerate(SAMPLE_RATE)
        self.started_wall = time.time()
        self.active = True
        log.info("recording %s", d)
        self._publish()

    def _finish(self) -> None:
        self.wav.close()
        duration_ms = 1000 * self.samples / SAMPLE_RATE
        turns = []
        for start, end in self.segments:
            open_end = end is None
            s_ms = max(0.0, (start - (self.sample0 or 0)) * 1000 / SAMPLE_RATE)
            e_ms = (
                duration_ms
                if open_end
                else min(duration_ms, (end - (self.sample0 or 0)) * 1000 / SAMPLE_RATE)
            )
            if e_ms <= s_ms:
                continue
            turn = {
                "speech_start_ms": round(s_ms),
                "speech_end_ms": round(e_ms),
                "question": "",
                "expected_keywords": [],
                "visual_event_ms": None,
            }
            if open_end:
                turn["open_end"] = True  # recording stopped before the VAD saw the end
            turns.append(turn)
        fps = self.frames / (duration_ms / 1000) if duration_ms > 0 else 0.0
        clip = {
            "clip_id": self.clip_id,
            "source": "recorded",
            "fps": round(fps, 2),
            "turns": turns,
            "noise": "",
            "notes": self.notes,
            "label_status": "vad_auto",
            "recording": {
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self.started_wall)),
                "duration_s": round(duration_ms / 1000, 3),
                "audio_samples": self.samples,
                "zero_filled_samples": self.filled,
                "frames": self.frames,
                **self.meta(),
            },
        }
        (self.dir / "clip.json").write_text(json.dumps(clip, indent=2) + "\n")
        log.info(
            "saved %s: %.1f s, %d frames, %d turns", self.dir, duration_ms / 1000, self.frames, len(turns)
        )
        self.active = False
        self._publish(duration_s=round(duration_ms / 1000, 2), frames=self.frames, turns=len(turns))
        self._reset()

    def _abort(self, error: str) -> None:
        if self.wav is not None:
            try:
                self.wav.close()
            except OSError:
                pass
        clip_id = self.clip_id
        self.active = False
        self._reset()
        self._publish(error=f"recording stopped: {error}", clip_id=clip_id)

    def _publish(self, error: str = "", clip_id: str | None = None, **kw) -> None:
        cid = clip_id if clip_id is not None else self.clip_id
        path = str(self.dir.relative_to(self.clips_dir.parent.parent)) if self.dir else ""
        self.bus.publish(RecordingState(active=self.active, clip_id=cid, path=path, error=error, **kw))
