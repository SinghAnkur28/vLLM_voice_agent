"""WebSocket endpoint: authentication, session resume, stall detection.

    /ws?token=<APP_TOKEN>[&session=<id>]

One Connection per socket. It attaches to a Session (new, or the one named by `session`
if it is still alive), sends the hello first, then runs three tasks:
- receiver: frames and JSON from the client into the session
- sender: the session's outbound queue onto the socket (one writer, so frames never interleave)
- watchdog: if nothing arrives for `stall_timeout_s` the connection is declared dead.
  The client streams audio every 32 ms and pings every second, so silence on the socket
  means the path is broken even if TCP hasn't noticed (an SSH tunnel can hang for minutes).

When the connection ends for any reason the session is only detached; the client can
reconnect with the same id within `resume_grace_s` and continue where it left off.

Close codes: 1008 bad token, 4001 replaced by a newer connection, 4002 stalled.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets

from fastapi import APIRouter, WebSocket, status
from starlette.websockets import WebSocketDisconnect, WebSocketState

from ..core.session import Session, SessionManager, dumps
from ..events import now_ns
from .protocol import ProtocolError, unpack

log = logging.getLogger("transport.ws")
router = APIRouter()

CLOSE_REPLACED = 4001
CLOSE_STALLED = 4002


@router.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    settings = ws.app.state.settings
    token = ws.query_params.get("token", "")
    if not secrets.compare_digest(token.encode(), settings.app_token.encode()):
        log.warning("rejected /ws connection from %s: bad token", ws.client)
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    manager: SessionManager = ws.app.state.sessions
    await ws.accept()
    session = manager.resume_or_create(ws.query_params.get("session") or None)
    conn = Connection(ws, session, settings.stall_timeout_s)
    log.info("connection from %s -> session %s", ws.client, session.id)
    reason = await conn.run()
    if reason == "bye":
        await manager.close(session, "bye")


class Connection:
    def __init__(self, ws: WebSocket, session: Session, stall_timeout_s: float) -> None:
        self.ws = ws
        self.session = session
        self.stall_ns = int(stall_timeout_s * 1e9)
        self.last_rx_ns = now_ns()
        self.reason = "closed"
        self._recv: asyncio.Task | None = None

    def replaced(self) -> None:
        """A newer connection took over the session: stop this one."""
        self.reason = "replaced"
        if self._recv is not None:
            self._recv.cancel()

    async def run(self) -> str:
        hello = self.session.attach(self)
        try:
            await self.ws.send_text(dumps(hello))
        except (WebSocketDisconnect, RuntimeError):
            self.session.detach(self, "send_failed")
            return "send_failed"
        self._recv = asyncio.create_task(self._receiver(), name=f"ws-recv-{self.session.id}")
        sender = asyncio.create_task(self._sender(), name=f"ws-send-{self.session.id}")
        watchdog = asyncio.create_task(self._watchdog(), name=f"ws-dog-{self.session.id}")
        try:
            await asyncio.wait({self._recv, watchdog, sender}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (self._recv, sender, watchdog):
                t.cancel()
            for t in (self._recv, sender, watchdog):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
            self.session.detach(self, self.reason)
            code = {"replaced": CLOSE_REPLACED, "stalled": CLOSE_STALLED}.get(self.reason)
            if code and self.ws.application_state is WebSocketState.CONNECTED:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self.ws.close(code=code), timeout=1.0)
        return self.reason

    async def _receiver(self) -> None:
        s = self.session
        while True:
            try:
                msg = await self.ws.receive()
            except (WebSocketDisconnect, RuntimeError):
                self.reason = "disconnected"
                return
            if msg["type"] == "websocket.disconnect":
                self.reason = "disconnected"
                return
            self.last_rx_ns = now_ns()
            if msg.get("bytes") is not None:
                try:
                    frame = unpack(msg["bytes"])
                except ProtocolError as e:
                    s.c["bad_frames"] += 1
                    log.debug("session %s: %s", s.id, e)
                    continue
                s.on_frame(frame)
            elif msg.get("text") is not None:
                try:
                    obj = json.loads(msg["text"])
                except json.JSONDecodeError:
                    s.c["bad_frames"] += 1
                    continue
                if not isinstance(obj, dict):
                    s.c["bad_frames"] += 1
                    continue
                if s.on_text(obj) == "bye":
                    self.reason = "bye"
                    return

    async def _sender(self) -> None:
        s = self.session
        while True:
            item = await s.out.get()
            if s.conn is not self:  # detached or replaced while waiting: leave it for the next connection
                s.out.push_front(item)
                return
            try:
                if isinstance(item, bytes):
                    await self.ws.send_bytes(item)
                else:
                    await self.ws.send_text(item)
            except (WebSocketDisconnect, RuntimeError, OSError):
                self.reason = "send_failed"
                return

    async def _watchdog(self) -> None:
        while True:
            await asyncio.sleep(min(0.25, self.stall_ns / 4e9))
            if now_ns() - self.last_rx_ns > self.stall_ns:
                self.reason = "stalled"
                log.info(
                    "session %s: nothing received for %.1f s, dropping the connection",
                    self.session.id,
                    self.stall_ns / 1e9,
                )
                return
