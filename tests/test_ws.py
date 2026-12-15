import json
import time
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.app import create_app
from server.transport.protocol import HEADER_SIZE, MsgType, ProtocolError, pack, unpack
from tests.conftest import TOKEN, chunks, make_settings, recv_json, recv_until, speech_pcm, with_silence

URL = f"/ws?token={TOKEN}"


def audio(seq, pcm=b"\x01\x00" * 512, ts=None):
    return pack(MsgType.AUDIO_IN, seq, 1000.0 + 32 * seq if ts is None else ts, pcm)


def stats_where(ws, pred):
    return recv_until(ws, lambda m: m.get("json", {}).get("type") == "stats" and pred(m["json"]))["json"]


# ---------------------------------------------------------------- protocol / http
def test_protocol_roundtrip():
    payload = bytes(range(256)) * 4
    f = unpack(pack(MsgType.AUDIO_IN, 2**32 + 5, 1234.5, payload))
    assert (f.type, f.seq, f.client_ts, f.payload) == (MsgType.AUDIO_IN, 5, 1234.5, payload)
    assert HEADER_SIZE == 13


@pytest.mark.parametrize("bad", [b"", b"\x01\x00", bytes([99]) + bytes(12)])
def test_protocol_rejects_bad_frames(bad):
    with pytest.raises(ProtocolError):
        unpack(bad)


def test_index_and_health(client):
    assert client.get("/healthz").json() == {"ok": True}
    r = client.get("/")
    assert r.status_code == 200 and "Voice agent" in r.text
    assert client.get("/static/worklets/capture.js").status_code == 200


def test_rejects_wrong_token(client):
    with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect("/ws?token=wrong"):
        pass
    assert e.value.code == 1008


# ---------------------------------------------------------------- audio path
def test_echo_ping_gaps_duplicates_and_bad_frames(client):
    with client.websocket_connect(URL) as ws:
        hello = recv_json(ws, "hello")
        assert hello["resumed"] is False and hello["last_audio_seq"] is None and hello["echo"] is False
        ws.send_text(json.dumps({"type": "config", "echo": True}))
        assert recv_json(ws, "config")["echo"] is True

        for seq in range(5):
            ws.send_bytes(audio(seq, bytes([seq]) * 1024))
        for seq in range(5):
            f = unpack(recv_until(ws, lambda m: m.get("bytes") is not None)["bytes"])
            assert (f.type, f.seq, f.payload) == (MsgType.AUDIO_OUT, seq, bytes([seq]) * 1024)

        ws.send_text(json.dumps({"type": "ping", "t": 42.0}))
        pong = recv_json(ws, "pong")
        assert pong["t"] == 42.0 and pong["server_ns"] > 0

        ws.send_bytes(audio(3))  # duplicate (a resend overlap)
        ws.send_bytes(audio(9))  # 5..8 missing -> zero-filled
        ws.send_bytes(audio(10, b"\x00" * 3))  # odd length: bad
        ws.send_bytes(pack(MsgType.VIDEO_IN, 0, 0.0, b"\xff\xd8jpeg"))
        ws.send_text("not json")
        s = stats_where(ws, lambda s: s["video_frames"] == 1)
        assert s["audio_frames"] == 6
        assert s["audio_seq_gaps"] == 4 and s["filled_chunks"] == 4
        assert s["dup_chunks"] == 1
        assert s["bad_frames"] == 2
        assert s["last_audio_seq"] == 9
        assert s["echoed"] == 6


def test_vad_events_over_websocket(client):
    pcm = with_silence(speech_pcm(), 1.0, 1.0)
    with client.websocket_connect(URL) as ws:
        recv_json(ws, "hello")
        for seq, c in enumerate(chunks(pcm)):
            ws.send_bytes(audio(seq, c))
        start = recv_json(ws, "vad", event="start")
        end = recv_json(ws, "vad", event="end")
    assert 1.45 <= start["start_sample"] / 16000 <= 1.6
    assert 3.77 <= end["end_sample"] / 16000 <= 3.97
    assert end["detect_sample"] > end["end_sample"]
    assert end["lag_ms"] < 50


# ---------------------------------------------------------------- resume / stall
def test_resume_continues_the_session(client):
    with client.websocket_connect(URL) as ws:
        sid = recv_json(ws, "hello")["session"]
        for seq in range(10):
            ws.send_bytes(audio(seq))
        stats_where(ws, lambda s: s["last_audio_seq"] == 9)

    with client.websocket_connect(f"{URL}&session={sid}") as ws:
        hello = recv_json(ws, "hello")
        assert hello["session"] == sid and hello["resumed"] is True and hello["last_audio_seq"] == 9
        for seq in range(8, 20):  # client resends from its buffer; 8 and 9 overlap
            ws.send_bytes(audio(seq))
        s = stats_where(ws, lambda s: s["last_audio_seq"] == 19)
        assert s["audio_seq_gaps"] == 0 and s["dup_chunks"] == 2 and s["attaches"] == 2


def test_unknown_session_id_starts_a_new_one(client):
    with client.websocket_connect(f"{URL}&session=doesnotexist") as ws:
        hello = recv_json(ws, "hello")
        assert hello["resumed"] is False and hello["session"] != "doesnotexist"


def test_new_connection_replaces_a_stale_one(client):
    with client.websocket_connect(URL) as old:
        sid = recv_json(old, "hello")["session"]
        with client.websocket_connect(f"{URL}&session={sid}") as new:
            assert recv_json(new, "hello")["resumed"] is True
            closed = recv_until(old, lambda m: m["type"] == "websocket.close")
            assert closed["code"] == 4001


def test_stalled_connection_is_dropped_and_resumable(tmp_path):
    settings = make_settings(tmp_path, stall_timeout_s=0.5, resume_grace_s=5.0)
    with TestClient(create_app(settings)) as client:
        with client.websocket_connect(URL) as ws:
            sid = recv_json(ws, "hello")["session"]
            ws.send_bytes(audio(0))
            t0 = time.monotonic()
            closed = recv_until(ws, lambda m: m["type"] == "websocket.close")  # we send nothing more
            waited = time.monotonic() - t0
        assert closed["code"] == 4002 and 0.4 <= waited <= 1.5
        with client.websocket_connect(f"{URL}&session={sid}") as ws:
            hello = recv_json(ws, "hello")
            assert hello["resumed"] is True and hello["last_audio_seq"] == 0


def test_session_expires_after_grace(tmp_path):
    settings = make_settings(tmp_path, resume_grace_s=0.3)
    with TestClient(create_app(settings)) as client:
        with client.websocket_connect(URL) as ws:
            sid = recv_json(ws, "hello")["session"]
        time.sleep(1.2)
        with client.websocket_connect(f"{URL}&session={sid}") as ws:
            assert recv_json(ws, "hello")["session"] != sid
    logs = list((tmp_path / "sessions").glob(f"*_{sid}.jsonl"))
    assert len(logs) == 1
    kinds = [json.loads(line)["kind"] for line in logs[0].read_text().splitlines()]
    assert kinds[0] == "run" and kinds[-1] == "session_closed"


# ---------------------------------------------------------------- recording
def test_record_clip(client, settings):
    pcm = with_silence(speech_pcm(), 0.5, 0.8)
    with client.websocket_connect(URL) as ws:
        recv_json(ws, "hello")
        ws.send_text(
            json.dumps({"type": "record", "action": "start", "clip_id": "unit_clip", "notes": "test"})
        )
        assert recv_json(ws, "record")["active"] is True
        for seq, c in enumerate(chunks(pcm)):
            ws.send_bytes(audio(seq, c, ts=1000.0 + 32 * (seq + 1)))
            if seq % 15 == 0:  # ~2 fps of "video"
                ws.send_bytes(pack(MsgType.VIDEO_IN, seq // 15, 1000.0 + 32 * (seq + 1), b"\xff\xd8frame"))
        recv_json(ws, "vad", event="end")
        ws.send_text(json.dumps({"type": "record", "action": "stop"}))
        done = recv_json(ws, "record", active=False)
    assert done["error"] == "" and done["turns"] == 1
    d = settings.clips_dir / "unit_clip"
    with wave.open(str(d / "audio.wav")) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        got = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    n = len(pcm) // 512 * 512
    assert np.array_equal(got, pcm[:n])  # bit-exact
    frames = sorted(p.name for p in (d / "frames").glob("*.jpg"))
    assert len(frames) == done["frames"] > 0
    assert frames[0] == "000000_0000032.jpg"  # first frame sent with the first chunk: 32 ms into the clip
    clip = json.loads((d / "clip.json").read_text())
    assert clip["source"] == "recorded" and clip["label_status"] == "vad_auto" and clip["notes"] == "test"
    (turn,) = clip["turns"]
    assert 950 <= turn["speech_start_ms"] <= 1100 and 3250 <= turn["speech_end_ms"] <= 3450


@pytest.mark.parametrize("clip_id", ["../escape", "a/b", "x" * 65])
def test_record_rejects_bad_clip_ids(client, settings, clip_id):
    with client.websocket_connect(URL) as ws:
        recv_json(ws, "hello")
        ws.send_text(json.dumps({"type": "record", "action": "start", "clip_id": clip_id}))
        state = recv_json(ws, "record")
    assert state["active"] is False and state["error"]
    assert not settings.clips_dir.exists() or not any(settings.clips_dir.iterdir())
