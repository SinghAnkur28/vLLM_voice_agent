"""Binary WebSocket frame format shared with client/app.js.

Every binary frame is a 13-byte little-endian header followed by the payload:

    [type u8][seq u32][client_ts f64 ms][payload]

client_ts is the client's performance.now() when the frame was produced. The server
copies it into frames it sends back (echo, and later TTS audio tied to a request),
so the client can measure round trips on its own clock.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

HEADER = struct.Struct("<BId")
HEADER_SIZE = HEADER.size  # 13


class MsgType(IntEnum):
    AUDIO_IN = 1  # PCM16 mono 16 kHz, client -> server
    VIDEO_IN = 2  # JPEG, client -> server
    AUDIO_OUT = 3  # PCM16 mono, server -> client


@dataclass(frozen=True, slots=True)
class Frame:
    type: MsgType
    seq: int
    client_ts: float
    payload: bytes


class ProtocolError(ValueError):
    pass


def pack(msg_type: MsgType, seq: int, client_ts: float, payload: bytes) -> bytes:
    return HEADER.pack(int(msg_type), seq & 0xFFFFFFFF, float(client_ts)) + payload


def unpack(buf: bytes) -> Frame:
    if len(buf) < HEADER_SIZE:
        raise ProtocolError(f"frame too short: {len(buf)} bytes")
    t, seq, ts = HEADER.unpack_from(buf)
    try:
        msg_type = MsgType(t)
    except ValueError:
        raise ProtocolError(f"unknown frame type {t}") from None
    return Frame(msg_type, seq, ts, bytes(buf[HEADER_SIZE:]))
