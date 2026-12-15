"""Replay audio through the real WebSocket endpoint, the way the browser client does.

Used by the transport robustness test and the VAD benchmark, and runnable by hand:

    python -m bench.replay_client data/clips/<id>/audio.wav            # prints server events
    python -m bench.replay_client in.wav --speed 4 --out events.jsonl

It implements the same robustness rules as client/app.js: a resend ring of the last
10.2 s of audio chunks, reconnect with backoff using the same session id, resend after
the server's hello, and a 3 s receive watchdog. It can also break the connection on
purpose: `drop()` aborts the TCP connection (RST), `blackhole(s)` stops all traffic in
both directions for s seconds without closing anything, like a hung SSH tunnel.

The server and this client run on the same host, so `time.monotonic_ns()` is one clock
for both, and server event timestamps (`server_ns`) can be compared with send times.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
import wave
from collections import deque
from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect, unix_connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.transport.protocol import HEADER, HEADER_SIZE, MsgType, pack

SR = 16000
CHUNK = 512
RESEND_MAX = 320  # 10.2 s, as in client/app.js
STALL_MS = 3000
BACKOFF_MS = [0, 250, 500, 1000, 2000, 4000]


def now_ns() -> int:
    return time.monotonic_ns()


def read_token() -> str:
    tok = os.environ.get("APP_TOKEN", "")
    env = ROOT / ".env"
    if not tok and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("APP_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip("'\"")
    if not tok:
        raise SystemExit("APP_TOKEN not set (in the environment or .env)")
    return tok


def read_wav(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise SystemExit(f"{path}: need 16 kHz mono PCM16")
        return w.readframes(w.getnframes())


class ReplayClient:
    def __init__(self, url: str, token: str, *, verbose: bool = False) -> None:
        self.url, self.token, self.verbose = url, token, verbose
        self.session: str | None = None
        self.ws: ClientConnection | None = None
        self.ready = False  # hello handled and resend done: live chunks may go out
        self.closing = False
        self.reconnecting = False
        self.blackhole_until = 0
        self.lock = asyncio.Lock()
        self.ring: deque[tuple[int, bytes]] = deque(maxlen=RESEND_MAX)
        self.pending: list[tuple[int, bytes]] = []  # written during a blackhole: TCP would deliver them later
        self.echo_rtt_ms: list[tuple[int, float]] = []  # (seq, ms) for echoed chunks
        self.turn_audio: dict[int, dict] = {}  # reply audio per turn: first arrival, samples (24 kHz), frames
        self.flushed_turns: set[int] = set()
        self.keep_audio = False
        self.seq = 0
        self.sent_ns: dict[int, int] = {}  # seq -> first time it went onto a socket
        self.events: list[dict] = []  # every JSON message from the server, with recv_ns
        self.reconnects: list[dict] = []
        self.hellos: list[dict] = []
        self.binary_in = 0
        self.last_rx = now_ns()
        self._hello: asyncio.Future | None = None
        self._tasks: list[asyncio.Task] = []
        self.waiters: list[tuple[callable, asyncio.Future]] = []

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        await self._connect()
        self._tasks.append(asyncio.create_task(self._watchdog()))

    async def close(self, bye: bool = True) -> None:
        self.closing = True
        for t in self._tasks:
            t.cancel()
        if self.ws is not None:
            with contextlib.suppress(Exception):
                if bye:
                    await self.ws.send(json.dumps({"type": "bye"}))
                await self.ws.close()

    def log(self, msg: str) -> None:
        if self.verbose:
            print(f"[replay] {msg}", file=sys.stderr)

    async def _connect(self) -> None:
        q = {"token": self.token}
        if self.session:
            q["session"] = self.session
        opts = {"max_size": None, "compression": None, "ping_interval": None, "open_timeout": 5}
        if self.url.startswith("unix:"):  # app on a Unix socket (benchmark jobs)
            ws = await unix_connect(
                self.url.removeprefix("unix:"), f"ws://localhost/ws?{urlencode(q)}", **opts
            )
        else:
            ws = await connect(f"{self.url}?{urlencode(q)}", **opts)
        self._hello = asyncio.get_running_loop().create_future()
        self.ws = ws
        self.last_rx = now_ns()
        self._tasks.append(asyncio.create_task(self._reader(ws)))
        hello = await asyncio.wait_for(self._hello, timeout=5)
        async with self.lock:
            # send what the server has not seen: after a resume everything past its
            # last_audio_seq, for a new session the whole ring (as client/app.js does)
            resumed = hello["resumed"] and hello["session"] == self.session
            last = hello["last_audio_seq"] if resumed and hello["last_audio_seq"] is not None else -1
            resent = 0
            for seq, buf in list(self.ring):
                if seq > last:
                    await ws.send(buf)
                    self.sent_ns.setdefault(seq, now_ns())
                    resent += 1
            self.pending.clear()  # covered by the resend
            self.session = hello["session"]
            self.ready = True
        hello["_resent"] = resent
        self.hellos.append(hello)

    async def _reader(self, ws: ClientConnection) -> None:
        try:
            async for msg in ws:
                if now_ns() < self.blackhole_until:
                    continue  # lost in the blackhole
                self.last_rx = now_ns()
                if isinstance(msg, bytes):
                    self.binary_in += 1
                    self._on_binary(msg)
                    continue
                m = json.loads(msg)
                m["recv_ns"] = self.last_rx
                if m.get("type") == "hello" and self._hello and not self._hello.done():
                    self._hello.set_result(m)
                if m.get("type") == "flush":
                    self.flushed_turns.add(m["turn"])
                if m.get("type") not in ("vadp", "pong"):
                    self.events.append(m)
                for pred, fut in list(self.waiters):
                    if not fut.done() and pred(m):
                        fut.set_result(m)
        except ConnectionClosed:
            pass
        finally:
            if ws is self.ws and not self.closing:
                asyncio.create_task(self._reconnect("closed"))

    def _on_binary(self, msg: bytes) -> None:
        if msg[0] == MsgType.AUDIO_OUT and len(msg) >= HEADER_SIZE:
            _, seq, ts = HEADER.unpack_from(msg)
            turn = seq >> 20
            if turn == 0:  # echo of our own audio
                self.echo_rtt_ms.append((seq, now_ns() / 1e6 - ts))
                return
            if turn in self.flushed_turns:
                return  # in flight when the client was told to stop
            n = (len(msg) - HEADER_SIZE) // 2
            self.turn_audio.setdefault(turn, {"first_ns": now_ns(), "samples": 0, "frames": []})
            self.turn_audio[turn]["samples"] += n
            if self.keep_audio:
                self.turn_audio[turn]["frames"].append(msg[HEADER_SIZE:])

    async def _watchdog(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            if self.ready and not self.reconnecting and now_ns() - self.last_rx > STALL_MS * 1e6:
                asyncio.create_task(self._reconnect("stall"))

    async def _reconnect(self, why: str) -> None:
        if self.reconnecting or self.closing:
            return
        self.reconnecting = True
        self.ready = False
        drop_ns = now_ns()
        old, self.ws = self.ws, None
        self.log(f"connection lost ({why}); reconnecting")
        while now_ns() < self.blackhole_until:  # no network: nothing gets through, not even an RST
            await asyncio.sleep(0.05)
        if old is not None:
            with contextlib.suppress(Exception):
                old.transport.abort()
        attempts = 0
        while not self.closing:
            await asyncio.sleep(BACKOFF_MS[min(attempts, len(BACKOFF_MS) - 1)] / 1000)
            attempts += 1
            try:
                await self._connect()
                break
            except (OSError, InvalidHandshake, ConnectionClosed, TimeoutError) as e:
                self.log(f"reconnect attempt {attempts} failed: {e!r}")
        h = self.hellos[-1]
        rec = {"why": why, "drop_ns": drop_ns, "ms": (now_ns() - drop_ns) / 1e6, "attempts": attempts}
        rec.update(resumed=h["resumed"], resent=h["_resent"], last_audio_seq=h["last_audio_seq"])
        self.reconnects.append(rec)
        self.log(f"reconnected in {rec['ms']:.0f} ms, resumed={h['resumed']}, resent {h['_resent']} chunks")
        with contextlib.suppress(Exception):
            await self.send_json(
                {
                    "type": "client_event",
                    "name": "reconnected",
                    "reconnect_ms": rec["ms"],
                    "resent": rec["resent"],
                }
            )
        self.reconnecting = False

    # ---------------------------------------------------------------- sending
    async def send_audio(self, pcm: bytes) -> int:
        seq = self.seq
        self.seq += 1
        buf = pack(MsgType.AUDIO_IN, seq, now_ns() / 1e6, pcm)
        self.ring.append((seq, buf))
        if not self.ready:
            return seq  # reconnecting: the resend after the hello covers it
        if now_ns() < self.blackhole_until:
            self.pending.append((seq, buf))
            return seq
        async with self.lock:
            if self.ready and self.ws is not None:
                with contextlib.suppress(ConnectionClosed):
                    for pseq, pbuf in self.pending:  # the path is back: TCP delivers in order
                        await self.ws.send(pbuf)
                        self.sent_ns.setdefault(pseq, now_ns())
                    self.pending.clear()
                    await self.ws.send(buf)
                    self.sent_ns.setdefault(seq, now_ns())
        return seq

    async def send_video(self, jpeg: bytes, seq: int) -> bool:
        if not self.ready or now_ns() < self.blackhole_until or self.ws is None:
            return False
        async with self.lock:
            with contextlib.suppress(ConnectionClosed):
                await self.ws.send(pack(MsgType.VIDEO_IN, seq, now_ns() / 1e6, jpeg))
                return True
        return False

    async def send_json(self, obj: dict) -> None:
        if self.ws is not None:
            async with self.lock:
                await self.ws.send(json.dumps(obj))

    async def wait_for(self, pred, timeout: float = 10.0) -> dict:
        for m in self.events:
            if pred(m):
                return m
        fut = asyncio.get_running_loop().create_future()
        self.waiters.append((pred, fut))
        try:
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.waiters.remove((pred, fut))

    # ---------------------------------------------------------------- faults
    def drop(self) -> None:
        """Abort the TCP connection now (the server sees a reset)."""
        if self.ws is not None:
            self.ws.transport.abort()

    def blackhole(self, seconds: float) -> None:
        """Nothing in or out for `seconds`; sockets stay open, as with a hung tunnel."""
        self.blackhole_until = now_ns() + int(seconds * 1e9)

    # ---------------------------------------------------------------- streaming
    async def stream(self, pcm: bytes, speed: float = 1.0, on_chunk=None) -> None:
        """Send pcm in 512-sample chunks, paced at `speed` x real time (0 = as fast as possible)."""
        n = len(pcm) // (2 * CHUNK)
        t0 = now_ns()
        for k in range(n):
            if speed > 0:
                due = t0 + int((k + 1) * CHUNK / SR * 1e9 / speed)  # a chunk exists once it is fully captured
                delay = (due - now_ns()) / 1e9
                if delay > 0:
                    await asyncio.sleep(delay)
            await self.send_audio(pcm[k * 2 * CHUNK : (k + 1) * 2 * CHUNK])
            if on_chunk is not None:
                await on_chunk(k)


async def _replay(a: argparse.Namespace, pcm: bytes) -> ReplayClient:
    c = ReplayClient(a.url, read_token(), verbose=True)
    await c.start()
    await c.stream(pcm, speed=a.speed)
    await asyncio.sleep(1.0)  # let the last VAD decision arrive
    await c.close()
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", help="16 kHz mono PCM16 WAV")
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--speed", type=float, default=1.0, help="x real time; 0 = as fast as possible")
    ap.add_argument("--out", default="-", help="write server events as JSONL here")
    a = ap.parse_args()
    pcm = read_wav(Path(a.wav))
    c = asyncio.run(_replay(a, pcm))
    lines = "".join(json.dumps(e) + "\n" for e in c.events)
    if a.out == "-":
        sys.stdout.write(lines)
    else:
        Path(a.out).write_text(lines)
    vad = [e for e in c.events if e.get("type") == "vad"]
    print(
        f"[replay] session {c.session}: {len(pcm) // 2 / SR:.1f} s sent, {len(vad)} VAD events",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
