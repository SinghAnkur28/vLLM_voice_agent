"""Sessions: one per conversation, kept alive across WebSocket reconnects.

A Session owns the event bus, the stages (VAD, recorder), the outbound queue and the
audio timeline. A WebSocket connection *attaches* to a session; when it drops, the
session keeps running for `resume_grace_s` so the client can reconnect with the same
session id and resend the audio the server missed (the hello tells it `last_audio_seq`).

Audio timeline rules (what keeps "never drop audio" checkable):
- a chunk with seq <= last_audio_seq is a duplicate (resend overlap): dropped, counted
- a jump in seq is a gap: the missing chunks are published as zero-filled AudioIn
  (filled=True), so sample positions downstream stay aligned with the client's clock
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..events import (
    SAMPLE_RATE,
    AudioIn,
    EventBus,
    KeyframeAdded,
    RecordCommand,
    RecordingState,
    SpeechEnded,
    SpeechStarted,
    VadLevel,
    VideoIn,
    VisualSelection,
    now_ns,
)
from ..ingest.frames import GateParams, SelectParams, VisualStage
from ..ingest.recorder import Recorder
from ..ingest.vad import SileroModel, VadParams, VadStage
from ..metrics.timing import JsonlSink, run_info
from ..transport.protocol import Frame, MsgType, pack
from .orchestrator import Orchestrator, TurnParams

if TYPE_CHECKING:
    from ..config import Settings

log = logging.getLogger("core.session")

STATS_INTERVAL_S = 1.0
MAX_CHUNK_BYTES = 2 * SAMPLE_RATE  # 1 s of PCM16; real chunks are 1024 bytes
MAX_FILL_S = 60.0  # never zero-fill more than this for one gap


class Attachable(Protocol):
    def replaced(self) -> None: ...


class OutQueue:
    """Outbound messages for one client.

    `droppable` items (meters, stats) are shed once the queue holds `soft` items, so they
    never delay audio or events. Everything else is kept up to `hard` items.
    """

    def __init__(self, soft: int = 64, hard: int = 4096) -> None:
        self.soft, self.hard = soft, hard
        self._q: deque[bytes | str] = deque()
        self._ready = asyncio.Event()
        self.dropped = 0
        self.max_depth = 0

    def put(self, item: bytes | str, droppable: bool = False) -> bool:
        if droppable and len(self._q) >= self.soft:
            self.dropped += 1
            return False
        if len(self._q) >= self.hard:
            self._q.popleft()
            self.dropped += 1
        self._q.append(item)
        self.max_depth = max(self.max_depth, len(self._q))
        self._ready.set()
        return True

    def push_front(self, item: bytes | str) -> None:
        self._q.appendleft(item)
        self._ready.set()

    async def get(self) -> bytes | str:
        while not self._q:
            self._ready.clear()
            await self._ready.wait()
        return self._q.popleft()

    def __len__(self) -> int:
        return len(self._q)


def dumps(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":"))


class Session:
    def __init__(
        self, settings: Settings, vad_model: SileroModel, sid: str | None = None, models: dict | None = None
    ) -> None:
        self.id = sid or uuid.uuid4().hex[:12]
        self.settings = settings
        self.t0_ns = now_ns()
        self.created_wall = time.time()
        self.bus = EventBus()
        self.out = OutQueue()
        self.conn: Attachable | None = None
        self.detached_ns: int | None = self.t0_ns
        self.closed = False
        self.echo = False
        self.client_info: dict[str, Any] = {}

        # audio timeline and counters
        self.last_audio_seq: int | None = None
        self.sample_pos = 0
        self.c = {
            "audio_frames": 0,
            "audio_bytes": 0,
            "audio_seq_gaps": 0,
            "filled_chunks": 0,
            "dup_chunks": 0,
            "video_frames": 0,
            "video_bytes": 0,
            "bad_frames": 0,
            "echoed": 0,
            "attaches": 0,
            "stalls": 0,
        }

        log_dir: Path | None = settings.session_log_dir
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.sink = JsonlSink(log_dir / f"{stamp}_{self.id}.jsonl" if log_dir else None)
        self.vad_params = VadParams(
            threshold=settings.vad_threshold,
            min_speech_ms=settings.vad_min_speech_ms,
            min_silence_ms=settings.vad_min_silence_ms,
            speech_pad_ms=settings.vad_speech_pad_ms,
        )
        self.sink.write("run", session=self.id, vad=asdict(self.vad_params), **run_info())

        self.vad = VadStage(self.bus, vad_model, self.vad_params, self.sink)
        self.recorder = Recorder(self.bus, settings.clips_dir, meta=self._clip_meta)
        self.visual = VisualStage(
            self.bus,
            GateParams(change_thr=settings.frame_change_thr, heartbeat_s=settings.frame_heartbeat_s),
            SelectParams(
                budget=settings.frame_budget,
                max_age_s=settings.frame_max_age_s,
                same_state_thr=settings.frame_change_thr,
            ),
            buffer_size=settings.keyframe_buffer,
            sink=self.sink,
        )
        self.to_client = self.bus.subscribe(
            SpeechStarted,
            SpeechEnded,
            VadLevel,
            RecordingState,
            KeyframeAdded,
            VisualSelection,
            name="client",
            maxsize=512,
        )
        self.orchestrator: Orchestrator | None = None
        if models:
            self.visual.auto_select = False
            self.orchestrator = Orchestrator(
                self.bus,
                self.out,
                models["asr"],
                models["vlm"],
                models["tts"],
                self.visual,
                TurnParams(
                    speculative=settings.speculative,
                    play_before_commit=settings.play_before_commit,
                    barge_in=settings.barge_in,
                    first_max_words=settings.first_clause_words,
                    echo_guard_db=settings.echo_guard_db,
                    pad_ms=settings.vad_speech_pad_ms,
                ),
                sink=self.sink,
            )
        self.tasks = [
            asyncio.create_task(self.vad.run(), name=f"vad-{self.id}"),
            asyncio.create_task(self.visual.run(), name=f"vis-{self.id}"),
            asyncio.create_task(self.recorder.run(), name=f"rec-{self.id}"),
            asyncio.create_task(self._forward(), name=f"fwd-{self.id}"),
        ]
        if self.orchestrator is not None:
            self.tasks.append(asyncio.create_task(self.orchestrator.run(), name=f"orch-{self.id}"))
        self.stats_task = asyncio.create_task(self._stats(), name=f"stats-{self.id}")

    # ---------------------------------------------------------------- attach / detach
    def attach(self, conn: Attachable) -> dict:
        resumed = self.c["attaches"] > 0
        if self.conn is not None and self.conn is not conn:
            old = self.conn
            self.conn = None
            old.replaced()
        self.conn = conn
        self.detached_ns = None
        self.c["attaches"] += 1
        self.sink.write("attach", resumed=resumed, last_audio_seq=self.last_audio_seq)
        return {
            "type": "hello",
            "session": self.id,
            "resumed": resumed,
            "last_audio_seq": self.last_audio_seq,
            "server_ns": now_ns(),
            "echo": self.echo,
            "vad": asdict(self.vad_params),
            "resume_grace_s": self.settings.resume_grace_s,
        }

    def detach(self, conn: Attachable, reason: str) -> None:
        if self.conn is conn:
            self.conn = None
            self.detached_ns = now_ns()
            if reason == "stalled":
                self.c["stalls"] += 1
            self.sink.write("detach", reason=reason, last_audio_seq=self.last_audio_seq)
            log.info(
                "session %s detached (%s); kept for %.0f s", self.id, reason, self.settings.resume_grace_s
            )

    def expired(self, now: int) -> bool:
        return self.detached_ns is not None and now - self.detached_ns > self.settings.resume_grace_s * 1e9

    # ---------------------------------------------------------------- inbound
    def on_frame(self, f: Frame) -> None:
        if f.type is MsgType.AUDIO_IN:
            self._on_audio(f)
        elif f.type is MsgType.VIDEO_IN:
            self.c["video_frames"] += 1
            self.c["video_bytes"] += len(f.payload)
            self.bus.publish(VideoIn(seq=f.seq, client_ts=f.client_ts, jpeg=f.payload))
        else:
            self.c["bad_frames"] += 1

    def _on_audio(self, f: Frame) -> None:
        n = len(f.payload)
        if n == 0 or n % 2 or n > MAX_CHUNK_BYTES:
            self.c["bad_frames"] += 1
            return
        last = self.last_audio_seq
        if last is not None and f.seq <= last:
            self.c["dup_chunks"] += 1
            return
        if last is not None and f.seq > last + 1:
            missing = f.seq - last - 1
            self.c["audio_seq_gaps"] += missing
            chunk_ms = 1000 * (n // 2) / SAMPLE_RATE
            fill = min(missing, int(MAX_FILL_S * 1000 / chunk_ms))
            self.sink.write("audio_gap", after_seq=last, missing=missing, filled=fill)
            silence = bytes(n)
            for i in range(missing - fill, missing):
                self._publish_audio(
                    last + 1 + i, f.client_ts - (missing - i) * chunk_ms, silence, filled=True
                )
            self.c["filled_chunks"] += fill
        self.c["audio_frames"] += 1
        self.c["audio_bytes"] += n
        self._publish_audio(f.seq, f.client_ts, f.payload, filled=False)
        if self.echo and self.conn is not None:
            self.out.put(pack(MsgType.AUDIO_OUT, f.seq, f.client_ts, f.payload))
            self.c["echoed"] += 1

    def _publish_audio(self, seq: int, client_ts: float, pcm: bytes, filled: bool) -> None:
        self.bus.publish(
            AudioIn(seq=seq, client_ts=client_ts, sample0=self.sample_pos, pcm=pcm, filled=filled)
        )
        self.sample_pos += len(pcm) // 2
        self.last_audio_seq = seq

    def on_text(self, msg: dict) -> str | None:
        """Handle a control message. Returns "bye" when the client ends the session."""
        kind = msg.get("type")
        if kind == "ping":
            self.out.put(dumps({"type": "pong", "t": msg.get("t"), "server_ns": now_ns()}))
        elif kind == "hello":
            self.client_info = {k: msg.get(k) for k in ("ua", "sample_rate") if k in msg}
            log.info("session %s client: %s", self.id, self.client_info)
        elif kind == "config":
            self._config(msg)
        elif kind == "record":
            action = msg.get("action")
            if action in ("start", "stop"):
                self.bus.publish(
                    RecordCommand(
                        action=action,
                        clip_id=str(msg.get("clip_id", ""))[:200],
                        notes=str(msg.get("notes", ""))[:500],
                    )
                )
        elif kind == "playback":
            if self.orchestrator is not None:
                self.orchestrator.on_client_playback(msg)
        elif kind in ("client_event", "client_stats"):
            data = {k: v for k, v in msg.items() if k != "type"}
            self.sink.write(kind, **data)
        elif kind == "bye":
            return "bye"
        else:
            log.debug("session %s: unknown message type %r", self.id, kind)
        return None

    def _config(self, msg: dict) -> None:
        if "echo" in msg:
            self.echo = bool(msg["echo"])
        vad = msg.get("vad")
        if isinstance(vad, dict):
            p = self.vad_params
            for key, lo, hi in (
                ("threshold", 0.05, 0.95),
                ("min_silence_ms", 32, 3000),
                ("min_speech_ms", 0, 1000),
            ):
                if key in vad:
                    try:
                        val = type(getattr(p, key))(vad[key])
                    except (TypeError, ValueError):
                        continue
                    setattr(p, key, min(hi, max(lo, val)))
            self.vad.set_params(p)
        self.out.put(dumps({"type": "config", "echo": self.echo, "vad": asdict(self.vad_params)}))

    # ---------------------------------------------------------------- outbound
    async def _forward(self) -> None:
        async for ev in self.to_client:
            if isinstance(ev, VadLevel):
                if self.conn is not None:
                    self.out.put(dumps({"type": "vadp", "p": ev.prob, "s": ev.speaking}), droppable=True)
            elif isinstance(ev, SpeechStarted):
                self.out.put(
                    dumps(
                        {
                            "type": "vad",
                            "event": "start",
                            "start_sample": ev.start_sample,
                            "detect_sample": ev.detect_sample,
                            "prob": ev.prob,
                            "lag_ms": ev.lag_ms,
                            "server_ns": ev.t_ns,
                        }
                    )
                )
            elif isinstance(ev, SpeechEnded):
                self.out.put(
                    dumps(
                        {
                            "type": "vad",
                            "event": "end",
                            "start_sample": ev.start_sample,
                            "end_sample": ev.end_sample,
                            "detect_sample": ev.detect_sample,
                            "duration_ms": round((ev.end_sample - ev.start_sample) * 1000 / SAMPLE_RATE),
                            "lag_ms": ev.lag_ms,
                            "server_ns": ev.t_ns,
                        }
                    )
                )
            elif isinstance(ev, RecordingState):
                self.out.put(
                    dumps({"type": "record", **{k: v for k, v in asdict(ev).items() if k != "t_ns"}})
                )
                self.sink.write("recording", **{k: v for k, v in asdict(ev).items() if k != "t_ns"})
            elif isinstance(ev, KeyframeAdded):
                self.out.put(
                    dumps(
                        {
                            "type": "keyframe",
                            "frame_id": ev.frame_id,
                            "client_ts": ev.client_ts,
                            "reason": ev.reason,
                            "score": ev.score,
                            "thumb": base64.b64encode(ev.thumb_jpeg).decode(),
                        }
                    )
                )
            elif isinstance(ev, VisualSelection):
                self.out.put(
                    dumps({"type": "selection", **{k: v for k, v in asdict(ev).items() if k != "t_ns"}})
                )

    def summary(self) -> dict:
        return {
            "session": self.id,
            "uptime_s": round((now_ns() - self.t0_ns) / 1e9, 1),
            **self.c,
            "last_audio_seq": self.last_audio_seq,
            "echo": self.echo,
            "vad_segments": self.vad.speech_segments,
            "recording": self.recorder.active,
            "visual": self.visual.summary(),
            "pipeline": self.orchestrator.summary() if self.orchestrator else None,
            "out_depth": len(self.out),
            "out_dropped": self.out.dropped,
            "queues": self.bus.depths(),
        }

    async def _stats(self) -> None:
        while True:
            await asyncio.sleep(STATS_INTERVAL_S)
            s = self.summary()
            if self.conn is not None:
                self.out.put(dumps({"type": "stats", **s}), droppable=True)
            self.sink.write("stats", **s)
            self.sink.flush()

    # ---------------------------------------------------------------- close
    async def close(self, reason: str) -> None:
        if self.closed:
            return
        self.closed = True
        self.stats_task.cancel()
        self.bus.close()  # stages drain their queues, then stop; the recorder finalizes its clip
        done, pending = await asyncio.wait(self.tasks, timeout=5.0)
        for t in pending:
            t.cancel()
        for t in done:
            if not t.cancelled() and t.exception() is not None:
                log.error("session %s task %s failed: %r", self.id, t.get_name(), t.exception())
        with contextlib.suppress(asyncio.CancelledError):
            await self.stats_task
        summary = self.summary()
        self.sink.write("session_closed", reason=reason, **summary)
        self.sink.close()
        log.info(
            "session %s closed (%s): %s", self.id, reason, {k: v for k, v in summary.items() if k != "queues"}
        )

    def _clip_meta(self) -> dict:
        return {
            "session": self.id,
            "client": self.client_info,
            "vad": asdict(self.vad_params),
            "git": run_info()["git"],
        }


def _socket_alive(path: str) -> bool:
    """True if something accepts connections on the Unix socket (a stale file left by a dead worker doesn't)."""
    import socket

    if not Path(path).exists():
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        try:
            sock.connect(path)
            return True
        except OSError:
            return False


def load_models(settings: Settings) -> dict | None:
    """ASR, TTS and the VLM client, shared by all sessions (None: pipeline off)."""
    if not settings.pipeline:
        return None
    from ..inference import asr, tts, vlm

    a = asr.FakeASR() if settings.asr_provider == "fake" else asr.ParakeetASR(threads=settings.cpu_threads)
    tts_sock = settings.tts_socket
    if settings.tts_provider == "fake":
        t = tts.FakeTTS()
    elif settings.tts_provider == "kokoro_gpu" or (
        settings.tts_provider == "auto" and _socket_alive(tts_sock)
    ):
        t = tts.KokoroWorkerTTS(tts_sock, voice=settings.tts_voice)
    else:
        t = tts.KokoroTTS(voice=settings.tts_voice, threads=settings.cpu_threads)
    if settings.vlm_provider == "fake":
        v = vlm.FakeVLM()
    else:
        v = vlm.OpenAICompatVLM(
            settings.vlm_base_url,
            settings.vlm_model,
            settings.vlm_key(),
            settings.vlm_max_tokens,
            extra_body=json.loads(settings.vlm_extra_body) if settings.vlm_extra_body else None,
        )
    log.info("pipeline: ASR %s, VLM %s, TTS %s", a.name, v.name, t.name)
    return {"asr": a, "tts": t, "vlm": v}


class SessionManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.vad_model = SileroModel(settings.vad_model_path)
        self.models = load_models(settings)
        self.sessions: dict[str, Session] = {}
        self._reaper: asyncio.Task | None = None

    def start(self) -> None:
        self._reaper = asyncio.create_task(self._reap(), name="session-reaper")

    def resume_or_create(self, sid: str | None) -> Session:
        s = self.sessions.get(sid) if sid else None
        if s is None or s.closed:
            s = Session(self.settings, self.vad_model, models=self.models)
            self.sessions[s.id] = s
            log.info("session %s created", s.id)
        return s

    async def close(self, s: Session, reason: str) -> None:
        self.sessions.pop(s.id, None)
        await s.close(reason)

    async def _reap(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            now = now_ns()
            for s in [s for s in self.sessions.values() if s.expired(now)]:
                await self.close(s, "expired")

    async def shutdown(self) -> None:
        if self._reaper:
            self._reaper.cancel()
        for s in list(self.sessions.values()):
            await self.close(s, "server_shutdown")
