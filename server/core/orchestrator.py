"""Turn orchestrator: the only component that starts, commits or cancels a reply.

Flow of one turn (all stages overlap; timestamps in `Turn.t`):

    SpeechPaused (64 ms of silence)        -> start a *speculative* turn on the audio so far:
                                              ASR | frame selection -> VLM stream -> clause chunker
                                              -> TTS -> 40 ms PCM frames (held back)
    SpeechResumed (user kept talking)      -> cancel it (counted as a restart)
    SpeechEnded (hangover elapsed)         -> commit: send the held audio, stream the rest
    SpeechEnded without a speculative turn -> start a committed turn directly
    SpeechStarted while a reply is being
      generated or played (barge-in)       -> cancel generation and TTS, tell the client to
                                              flush its playback buffer, cut the reply in the
                                              history to what was actually heard

With `play_before_commit` the held audio is released as soon as it exists, which skips
the end-of-speech wait but may talk over a user who only paused; barge-in then stops it.

The orchestrator reads the visual buffer directly (`VisualStage.select_now`): selection is
a read of shared state at turn time, and round-tripping it through the bus would only add
latency. Everything else arrives as events.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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
from ..inference.chunker import ClauseChunker, clean_for_speech
from ..inference.vlm import build_messages
from ..metrics.timing import JsonlSink
from ..transport.protocol import MsgType, pack

if TYPE_CHECKING:
    from ..inference.asr import ASR
    from ..inference.tts import TTS
    from ..inference.vlm import VLM
    from ..ingest.frames import VisualStage

log = logging.getLogger("core.orchestrator")

# Backchannels and hesitations: ASR turns rustling, breathing or a murmur into these. They are not
# questions, so they get no reply (and do not fill the history).
FILLERS = frozenset(
    [
        "yeah",
        "yes",
        "yep",
        "yup",
        "no",
        "nope",
        "mm",
        "mmm",
        "mhm",
        "mm-hmm",
        "hmm",
        "hm",
        "um",
        "umm",
        "uh",
        "uhh",
        "uh-huh",
        "ah",
        "oh",
        "huh",
        "okay",
        "ok",
        "so",
        "right",
        "well",
    ]
)


def is_filler(text: str) -> bool:
    """True for a transcript that is only fillers, or a single word that is not a question."""
    words = re.findall(r"[a-z][a-z'-]*", text.lower())
    if not words or all(w in FILLERS for w in words):
        return True
    return len(words) == 1 and not text.rstrip().endswith("?")


@dataclass
class TurnParams:
    speculative: bool = True
    play_before_commit: bool = False
    barge_in: bool = True
    history_turns: int = 10  # user+assistant pairs kept
    out_frame_ms: int = 40
    first_max_words: int = 6
    pad_ms: int = 30  # audio kept after the detected end of speech for ASR
    # echo guard: while a reply plays, speech counts as a barge-in only if the mic is within
    # this many dB of the loudest recent reply audio (None = off). Residual echo after the
    # browser's echo cancellation is typically 20-40 dB down; a person talking is not.
    echo_guard_db: float | None = -12.0
    echo_window_ms: int = (
        1000  # how far back to look for the loudest reply audio (delay, pauses between clauses)
    )


@dataclass
class Turn:
    id: int
    start_sample: int
    end_sample: int
    speculative: bool
    committed: bool = False
    state: str = "running"  # running | done | cancelled | failed
    t: dict[str, int] = field(default_factory=dict)
    transcript: str = ""
    clauses: list[tuple[str, int]] = field(default_factory=list)  # (text, samples at the TTS rate)
    held: list[bytes] = field(default_factory=list)
    frames_sent: int = 0
    samples_sent: int = 0
    audio_started: bool = False
    images: int = 0
    image_tokens: int = 0
    error: str = ""
    task: asyncio.Task | None = None

    def text(self) -> str:
        return " ".join(c for c, _ in self.clauses)


class AudioRing:
    """The last `max_s` seconds of the session's 16 kHz audio, addressed by stream sample."""

    def __init__(self, max_s: float = 120.0) -> None:
        self.buf = np.zeros(int(max_s * SAMPLE_RATE), dtype=np.int16)
        self.end = 0  # stream position just after the newest sample

    def append(self, sample0: int, pcm: bytes) -> None:
        x = np.frombuffer(pcm, dtype="<i2")
        n, cap = len(x), len(self.buf)
        if n >= cap:
            x, sample0, n = x[-cap:], sample0 + n - cap, cap
        i = sample0 % cap
        k = min(n, cap - i)
        self.buf[i : i + k] = x[:k]
        self.buf[: n - k] = x[k:]
        self.end = max(self.end, sample0 + n)

    def slice(self, a: int, b: int) -> np.ndarray:
        cap = len(self.buf)
        a, b = max(a, self.end - cap, 0), min(b, self.end)
        if b <= a:
            return np.zeros(0, dtype=np.int16)
        idx = np.arange(a, b) % cap
        return self.buf[idx]


class Orchestrator:
    def __init__(
        self,
        bus: EventBus,
        out,  # session OutQueue
        asr: ASR,
        vlm: VLM,
        tts: TTS,
        visual: VisualStage,
        params: TurnParams | None = None,
        sink: JsonlSink | None = None,
    ) -> None:
        self.bus, self.out = bus, out
        self.asr, self.vlm, self.tts, self.visual = asr, vlm, tts, visual
        self.p = params or TurnParams()
        self.sink = sink
        self.sub = bus.subscribe(
            AudioIn,
            SpeechStarted,
            SpeechPaused,
            SpeechResumed,
            SpeechEnded,
            VadLevel,
            name="orchestrator",
            maxsize=4096,
        )
        # far-end (reply) loudness on the playback timeline, 10 ms frames, for the echo guard
        self.far_t0_ns = 0
        self.far_rms: list[float] = []
        self.barge_candidate: SpeechStarted | None = None
        self.last_echo_check: dict = {}
        self.echo_segment: int | None = None  # start sample of a speech segment judged to be echo
        self.audio = AudioRing()
        self.history: list[dict] = []
        self.turn: Turn | None = None  # the current speculative or committed turn
        self.reply: Turn | None = (
            None  # the last committed turn: generating, or its audio may still be playing
        )
        self.next_id = 1
        self.playing_until_ns = 0  # estimate of when the client finishes playing the last reply
        self.stats = {
            "turns": 0,
            "speculative_starts": 0,
            "restarts": 0,
            "barge_ins": 0,
            "echo_rejects": 0,
            "empty_transcripts": 0,
            "filler_transcripts": 0,
            "failures": 0,
        }
        self.last_turn_metrics: dict | None = None
        self.pending_truncation: dict[int, Turn] = {}

    # ---------------------------------------------------------------- events
    async def run(self) -> None:
        try:
            async for ev in self.sub:
                if isinstance(ev, AudioIn):
                    self.audio.append(ev.sample0, ev.pcm)
                    if self.barge_candidate is not None:  # re-check the echo guard every 32 ms chunk
                        self._recheck(ev.sample0 + ev.samples, speaking=True)
                elif isinstance(ev, SpeechPaused):
                    self._on_pause(ev)
                elif isinstance(ev, SpeechResumed):
                    self._on_resume(ev)
                elif isinstance(ev, SpeechEnded):
                    self._on_end(ev)
                elif isinstance(ev, SpeechStarted):
                    self._on_start(ev)
                elif isinstance(ev, VadLevel):
                    self._on_level(ev)
        finally:
            if self.turn is not None:
                self._cancel(self.turn, "session_closed")

    def _on_pause(self, ev: SpeechPaused) -> None:
        if not self.p.speculative or ev.start_sample == self.echo_segment:
            return
        if self.turn is not None and not self.turn.committed:
            self._cancel(self.turn, "superseded")
        end = ev.pause_sample + int(self.p.pad_ms * SAMPLE_RATE / 1000)
        turn = self._start_turn(ev.start_sample, end, speculative=True)
        turn.t["pause"] = ev.t_ns
        self.stats["speculative_starts"] += 1

    def _on_resume(self, ev: SpeechResumed) -> None:
        t = self.turn
        if t is not None and t.speculative and not t.committed:
            self._cancel(t, "resumed")
            self.stats["restarts"] += 1

    def _on_end(self, ev: SpeechEnded) -> None:
        if ev.start_sample == self.echo_segment:  # the agent hearing itself: not a turn
            self.echo_segment = None
            self.barge_candidate = None
            return
        t = self.turn
        # a speculative turn still standing means no speech came back since its pause: same silence
        if t is not None and t.speculative and not t.committed and t.state in ("running", "done"):
            t.t["end"] = ev.t_ns
            self._commit(t)
            return
        if t is not None and not t.committed:
            self._cancel(t, "superseded")
        turn = self._start_turn(ev.start_sample, ev.end_sample, speculative=False)
        turn.t["end"] = ev.t_ns
        self._commit(turn)

    def _on_start(self, ev: SpeechStarted) -> None:
        t = self.reply
        if t is None or not self.p.barge_in:
            return
        generating = t.state == "running"
        playing = now_ns() < self.playing_until_ns
        if not (generating or playing):
            return
        if playing and not self._louder_than_echo(ev.detect_sample):
            self.stats["echo_rejects"] += 1
            self.barge_candidate = ev  # keep checking while this speech segment lasts
            self.echo_segment = ev.start_sample
            return
        self._barge_in(t, ev, generating)

    def _on_level(self, ev: VadLevel) -> None:
        if self.barge_candidate is not None:
            self._recheck(ev.sample, ev.speaking)

    def _recheck(self, sample: int, speaking: bool) -> None:
        """Speech that started as echo can turn into a real interruption mid-segment."""
        cand = self.barge_candidate
        t = self.reply
        if not speaking or t is None or now_ns() >= self.playing_until_ns:
            self.barge_candidate = None
            return
        if self._louder_than_echo(sample):
            self.barge_candidate = None
            self.echo_segment = None  # a real person after all: this segment becomes a turn
            self._barge_in(t, cand, t.state == "running", decided_ns=now_ns())

    def _louder_than_echo(self, sample: int) -> bool:
        """Double-talk check: mic level over the last 100 ms vs the loudest reply audio lately."""
        if self.p.echo_guard_db is None or not self.far_rms:
            self.last_echo_check = {"guard": "off" if self.p.echo_guard_db is None else "no reply audio"}
            return True
        mic = self.audio.slice(sample - SAMPLE_RATE // 10, sample).astype(np.float32) / 32768
        mic_rms = float(np.sqrt(np.mean(mic**2))) if len(mic) else 0.0
        pos = int((now_ns() - self.far_t0_ns) / 1e7)  # playback position in 10 ms frames
        lo = max(0, pos - self.p.echo_window_ms // 10)
        far = max(self.far_rms[lo : pos + 1] or [0.0])
        ok = far == 0.0 or mic_rms >= far * 10 ** (self.p.echo_guard_db / 20)
        self.last_echo_check = {
            "mic_db": round(20 * np.log10(mic_rms + 1e-9), 1),
            "reply_db": round(20 * np.log10(far + 1e-9), 1),
            "pos_ms": pos * 10,
            "reply_ms": len(self.far_rms) * 10,
            "passed": ok,
        }
        return ok

    # ---------------------------------------------------------------- turn control
    def _start_turn(self, start: int, end: int, speculative: bool) -> Turn:
        turn = Turn(id=self.next_id, start_sample=start, end_sample=end, speculative=speculative)
        self.next_id += 1
        turn.t["start"] = now_ns()
        turn.task = asyncio.create_task(self._run_turn(turn), name=f"turn-{turn.id}")
        self.turn = turn
        return turn

    def _commit(self, t: Turn) -> None:
        t.committed = True
        self.reply = t
        t.t["commit"] = now_ns()
        self.stats["turns"] += 1
        for frame in t.held:
            self._send_frame(t, frame)
        t.held.clear()

    def _cancel(self, t: Turn, reason: str) -> None:
        if t.state == "running":
            t.state = "cancelled"
            t.error = reason
            if t.task is not None:
                t.task.cancel()
        if self.turn is t:
            self.turn = None
        if t.committed:
            self._finish(t)

    def _barge_in(self, t: Turn, ev: SpeechStarted, generating: bool, decided_ns: int | None = None) -> None:
        """decided_ns: when the decision was made, if later than ev (echo guard re-check)."""
        t0 = now_ns()
        decided = decided_ns or ev.t_ns
        self.stats["barge_ins"] += 1
        t.t["barge_in"] = decided
        self.out.put(json.dumps({"type": "flush", "turn": t.id, "reason": "barge_in", "server_ns": now_ns()}))
        t.t["flush_sent"] = now_ns()
        if generating:
            self._cancel(t, "barge_in")  # cancels VLM stream and TTS; closes the turn
        self.playing_until_ns = 0
        self.reply = None
        self.barge_candidate = None
        self.pending_truncation[t.id] = t
        msg = {
            "turn": t.id,
            "vad_lag_ms": ev.lag_ms,
            "cancel_ms": round((now_ns() - t0) / 1e6, 3),
            "speech_start_sample": ev.start_sample,
            "detect_sample": ev.detect_sample,
            "generation_running": generating,
            "server_ns": decided,
            "rechecked": decided_ns is not None,
            "echo_check": self.last_echo_check,
        }
        self._send_json({"type": "barge_in", **msg})
        if self.sink:
            self.sink.write("barge_in", **msg)

    def on_client_playback(self, msg: dict) -> None:
        """Client acks: {"event": "started"|"flushed"|"drained", "turn", "played_ms"}."""
        tid = msg.get("turn")
        if msg.get("event") == "flushed" and tid in self.pending_truncation:
            t = self.pending_truncation.pop(tid)
            self._truncate_history(t, float(msg.get("played_ms") or 0))
        if self.sink:
            self.sink.write("playback", **{k: v for k, v in msg.items() if k != "type"})

    # ---------------------------------------------------------------- the turn itself
    async def _run_turn(self, t: Turn) -> None:
        clauses: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(t, clauses), name=f"tts-{t.id}")
        try:
            pcm = self.audio.slice(t.start_sample, t.end_sample)
            t.t["asr_start"] = now_ns()
            selection = asyncio.create_task(self.visual.select_now(t.end_sample))
            t.transcript = (await self.asr.transcribe(pcm)).strip()
            t.t["asr_end"] = now_ns()
            images = await selection
            t.t["images_ready"] = now_ns()
            t.images = len(images)
            t.image_tokens = sum(tok for _, _, tok in images)
            if not any(ch.isalpha() for ch in t.transcript):
                self.stats["empty_transcripts"] += 1
                t.state = "done"
                t.error = "empty_transcript"
                return
            if is_filler(t.transcript):
                self.stats["filler_transcripts"] += 1
                t.state = "done"
                t.error = "filler"
                return
            self._send_json(
                {
                    "type": "turn",
                    "event": "transcript",
                    "turn": t.id,
                    "text": t.transcript,
                    "committed": t.committed,
                }
            )
            messages = build_messages(self._history(), t.transcript, [(jpg, age) for jpg, age, _ in images])
            chunker = ClauseChunker(first_max_words=self.p.first_max_words)
            t.t["vlm_request"] = now_ns()
            async for tok in self.vlm.stream(messages):
                if "vlm_first_token" not in t.t:
                    t.t["vlm_first_token"] = now_ns()
                for piece in chunker.push(tok):
                    await self._queue_clause(t, clauses, piece)
            t.t["vlm_done"] = now_ns()
            for piece in chunker.flush():
                await self._queue_clause(t, clauses, piece)
            await clauses.put(None)
            await speaker
            t.state = "done"
        except asyncio.CancelledError:
            speaker.cancel()
            raise
        except Exception as e:
            log.exception("turn %d failed", t.id)
            t.state, t.error = "failed", f"{type(e).__name__}: {e}"[:300]
            self.stats["failures"] += 1
            speaker.cancel()
            self._send_json({"type": "turn", "event": "error", "turn": t.id, "error": t.error})
        finally:
            t.t["done"] = now_ns()
            if t.state != "cancelled":
                if not t.committed:  # finished before the user's end was confirmed: wait for the commit
                    while not t.committed and self.turn is t:
                        await asyncio.sleep(0.01)
                if t.committed:
                    self._finish(t)
                if self.turn is t:
                    self.turn = None

    async def _queue_clause(self, t: Turn, q: asyncio.Queue, piece: str) -> None:
        piece = clean_for_speech(piece)
        if piece:
            if "first_clause" not in t.t:
                t.t["first_clause"] = now_ns()
            await q.put(piece)

    async def _speak(self, t: Turn, q: asyncio.Queue) -> None:
        rate = self.tts.sample_rate
        frame_n = int(rate * self.p.out_frame_ms / 1000)
        while (piece := await q.get()) is not None:
            if "tts_first_start" not in t.t:
                t.t["tts_first_start"] = now_ns()
            wav = await self.tts.synthesize(piece)
            if "tts_first_end" not in t.t:
                t.t["tts_first_end"] = now_ns()
            pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2")
            t.clauses.append((piece, len(pcm)))
            self._send_json({"type": "turn", "event": "text", "turn": t.id, "text": piece})
            if not t.audio_started:
                t.audio_started = True
                speech_end = t.end_sample - int(self.p.pad_ms * SAMPLE_RATE / 1000)
                self._send_json(
                    {
                        "type": "turn",
                        "event": "audio_start",
                        "turn": t.id,
                        "sample_rate": rate,
                        "speech_end_sample": speech_end,
                    }
                )
            for i in range(0, len(pcm), frame_n):
                chunk = pcm[i : i + frame_n].tobytes()
                frame = pack(
                    MsgType.AUDIO_OUT, ((t.id & 0xFFF) << 20) | (t.frames_sent & 0xFFFFF), 0.0, chunk
                )
                t.frames_sent += 1
                if t.committed or self.p.play_before_commit:
                    self._send_frame(t, frame)
                else:
                    t.held.append(frame)
            await asyncio.sleep(0)

    def _send_frame(self, t: Turn, frame: bytes) -> None:
        if "first_audio_sent" not in t.t:
            t.t["first_audio_sent"] = now_ns()
        n = (len(frame) - 13) // 2
        t.samples_sent += n
        now = now_ns()
        if now >= self.playing_until_ns:  # playback (re)starts now: new far-end timeline
            self.far_t0_ns, self.far_rms = now, []
        self.playing_until_ns = max(self.playing_until_ns, now) + int(n / self.tts.sample_rate * 1e9)
        pcm = np.frombuffer(frame[13:], dtype="<i2").astype(np.float32) / 32768
        hop = self.tts.sample_rate // 100
        self.far_rms += [float(np.sqrt(np.mean(pcm[i : i + hop] ** 2))) for i in range(0, len(pcm), hop)]
        self.out.put(frame)

    def _send_json(self, obj: dict) -> None:
        self.out.put(json.dumps(obj, separators=(",", ":")))

    # ---------------------------------------------------------------- history and metrics
    def _history(self) -> list[dict]:
        return self.history[-2 * self.p.history_turns :]

    def _finish(self, t: Turn) -> None:
        if getattr(t, "_finished", False):
            return
        t._finished = True  # type: ignore[attr-defined]
        if t.transcript and t.state != "failed":
            self.history.append({"role": "user", "content": t.transcript})
            if t.clauses:
                self.history.append({"role": "assistant", "content": t.text()})
        self._send_json({"type": "turn", "event": "done", "turn": t.id, "state": t.state, "error": t.error})
        m = self.metrics(t)
        self.last_turn_metrics = m
        self._send_json({"type": "turn_metrics", **m})
        if self.sink:
            self.sink.write("turn", **m)

    def _truncate_history(self, t: Turn, played_ms: float) -> None:
        """Replace the interrupted reply in the history by the part the user heard."""
        heard_samples = played_ms / 1000 * self.tts.sample_rate
        words, acc = [], 0
        for text, n in t.clauses:
            if acc + n <= heard_samples:
                words.append(text)
            else:
                frac = max(0.0, (heard_samples - acc) / n)
                part = text.split()
                words.append(" ".join(part[: int(len(part) * frac)]))
                break
            acc += n
        heard = " ".join(w for w in words if w).strip()
        for msg in reversed(self.history):
            if msg["role"] == "assistant" and msg["content"] == t.text():
                msg["content"] = (heard + " …") if heard else "…"
                break
        if self.sink:
            self.sink.write("history_truncated", turn=t.id, played_ms=played_ms, heard=heard, full=t.text())

    def metrics(self, t: Turn) -> dict:
        def ms(a: str, b: str) -> float | None:
            return round((t.t[b] - t.t[a]) / 1e6, 1) if a in t.t and b in t.t else None

        return {
            "turn": t.id,
            "state": t.state,
            "error": t.error,
            "speculative": t.speculative,
            "start_sample": t.start_sample,
            "end_sample": t.end_sample,
            "transcript": t.transcript,
            "reply": t.text(),
            "images": t.images,
            "image_tokens": t.image_tokens,
            "audio_s": round(t.samples_sent / self.tts.sample_rate, 2),
            "t_ns": dict(t.t),
            "asr_ms": ms("asr_start", "asr_end"),
            "vlm_ttft_ms": ms("vlm_request", "vlm_first_token"),
            "first_clause_ms": ms("vlm_first_token", "first_clause"),
            "tts_first_ms": ms("tts_first_start", "tts_first_end"),
            "start_to_first_audio_ms": ms("start", "first_audio_sent"),
            "commit_to_first_audio_ms": ms("commit", "first_audio_sent"),
            "wall": time.strftime("%H:%M:%S"),
        }

    def summary(self) -> dict:
        return {**self.stats, "history_messages": len(self.history)}
