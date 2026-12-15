import json

import numpy as np
from fastapi.testclient import TestClient

from server.app import create_app
from server.core.orchestrator import AudioRing
from server.inference.chunker import ClauseChunker, clean_for_speech
from server.transport.protocol import MsgType, pack, unpack
from tests.conftest import TOKEN, chunks, make_settings, recv_json, recv_until, speech_pcm, with_silence

URL = f"/ws?token={TOKEN}"


def stream(ws, pcm, seq0=0):
    for i, c in enumerate(chunks(pcm)):
        ws.send_bytes(pack(MsgType.AUDIO_IN, seq0 + i, 1000.0 + 32 * (seq0 + i), c))
    return seq0 + len(pcm) // 512


# ---------------------------------------------------------------- units
def test_chunker_first_clause_short_then_sentences():
    c = ClauseChunker(first_max_words=6)
    out = []
    for tok in [
        "Sure,",
        "that's",
        "a",
        "red",
        "mug.",
        "It",
        "has",
        "a",
        "white",
        "handle",
        "and",
        "a",
        "small",
        "chip",
        "on",
        "the",
        "rim.",
        "Nice!",
    ]:
        out += c.push(tok + " ")
    out += c.flush()
    assert out[0] == "Sure,"
    assert out[1:] == ["that's a red mug.", "It has a white handle and a small chip on the rim.", "Nice!"]


def test_chunker_cuts_long_first_clause_by_words():
    c = ClauseChunker(first_max_words=4)
    out = []
    for tok in ["I", "can", "see", "a", "blue", "card", "with", "three", "dots", "on", "it"]:
        out += c.push(tok + " ")
    assert out[0] == "I can see a"


def test_clean_for_speech():
    assert clean_for_speech("**Sure!** It's a `mug` 😀") == "Sure! It's a mug"


def test_audio_ring_wraps_and_slices():
    r = AudioRing(max_s=1.0)
    x = np.arange(40000, dtype=np.int16)
    for i in range(0, 40000, 1000):
        r.append(i, x[i : i + 1000].tobytes())
    assert np.array_equal(r.slice(30000, 30010), x[30000:30010])
    assert len(r.slice(0, 100)) == 0  # older than the buffer


# ---------------------------------------------------------------- over the websocket (fake models)
def test_turn_end_to_end_speculative(client):
    pcm = with_silence(speech_pcm(), 0.5, 1.0)
    with client.websocket_connect(URL) as ws:
        recv_json(ws, "hello")
        stream(ws, pcm)
        tr = recv_json(ws, "turn", event="transcript")
        start = recv_json(ws, "turn", event="audio_start")
        frame = unpack(recv_until(ws, lambda m: m.get("bytes") is not None)["bytes"])
        metrics = recv_json(ws, "turn_metrics")
    assert tr["text"] == "what am I holding" and start["sample_rate"] == 24000
    assert frame.type is MsgType.AUDIO_OUT and frame.seq >> 20 == tr["turn"]
    assert metrics["state"] == "done" and metrics["speculative"] is True
    assert metrics["reply"].startswith("You're holding a card.")
    t = metrics["t_ns"]
    assert t["pause"] < t["asr_start"] <= t["asr_end"] < t["vlm_first_token"] < t["first_audio_sent"]
    assert t["commit"] <= t["first_audio_sent"]  # audio held until the end of speech is confirmed


def test_short_pause_restarts_the_speculative_turn(client):
    s = speech_pcm()[int(0.55 * 16000) : int(2.82 * 16000)]  # the spoken part (the file opens with silence)
    gap = np.zeros(int(0.12 * 16000), dtype=np.int16)  # > pause_ms (64) but < hangover (200)
    pcm = with_silence(np.concatenate([s, gap, s]), 0.5, 1.0)
    with client.websocket_connect(URL) as ws:
        recv_json(ws, "hello")
        stream(ws, pcm)
        metrics = recv_json(ws, "turn_metrics")
        stats = recv_until(
            ws, lambda m: m.get("json", {}).get("type") == "stats" and m["json"]["pipeline"]["turns"] >= 1
        )["json"]
    p = stats["pipeline"]
    assert p["restarts"] >= 1 and p["turns"] == 1
    assert metrics["start_sample"] < 16000  # the committed turn covers both halves of the utterance


def test_barge_in_flushes_and_truncates_history(tmp_path):
    settings = make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client, client.websocket_connect(URL) as ws:
        recv_json(ws, "hello")
        seq = stream(ws, with_silence(speech_pcm(), 0.5, 0.6))
        start = recv_json(ws, "turn", event="audio_start")
        seq = stream(ws, with_silence(speech_pcm(), 0.0, 0.6), seq0=seq)  # the user talks over the reply
        flush = recv_json(ws, "flush")
        bi = recv_json(ws, "barge_in")
        ws.send_text(
            json.dumps({"type": "playback", "event": "flushed", "turn": flush["turn"], "played_ms": 120})
        )
        recv_json(ws, "turn", event="transcript")  # the interrupting utterance becomes the next turn
        ws.send_text(json.dumps({"type": "ping", "t": 1}))
        recv_json(ws, "pong")
    assert flush["turn"] == start["turn"] and bi["turn"] == start["turn"]
    logs = list((tmp_path / "sessions").glob("*.jsonl"))
    recs = [json.loads(line) for line in logs[0].read_text().splitlines()]
    trunc = [r for r in recs if r["kind"] == "history_truncated"]
    assert trunc and trunc[0]["played_ms"] == 120 and len(trunc[0]["heard"]) < len(trunc[0]["full"])


def test_noise_only_transcript_gets_no_reply(tmp_path):
    settings = make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        client.app.state.sessions.models["asr"].text = ""  # the recogniser hears nothing
        with client.websocket_connect(URL) as ws:
            recv_json(ws, "hello")
            stream(ws, with_silence(speech_pcm(), 0.5, 0.8))
            m = recv_json(ws, "turn_metrics")
    assert m["error"] == "empty_transcript" and m["audio_s"] == 0


def test_filler_transcript_gets_no_reply(tmp_path):
    settings = make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        client.app.state.sessions.models["asr"].text = "Mm-hmm."  # a murmur, not a question
        with client.websocket_connect(URL) as ws:
            recv_json(ws, "hello")
            stream(ws, with_silence(speech_pcm(), 0.5, 0.8))
            m = recv_json(ws, "turn_metrics")
    assert m["error"] == "filler" and m["audio_s"] == 0


def test_is_filler():
    from server.core.orchestrator import is_filler

    for text in ["Yeah.", "Mm-hmm.", "Um", "uh, okay", "attempts.", ""]:
        assert is_filler(text), text
    for text in ["Hello?", "What do you see?", "What colour was the water bottle?", "Describe it"]:
        assert not is_filler(text), text


def test_history_carries_across_turns(tmp_path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as client:
        vlm = client.app.state.sessions.models["vlm"]
        with client.websocket_connect(URL) as ws:
            recv_json(ws, "hello")
            seq = stream(ws, with_silence(speech_pcm(), 0.5, 1.0))
            recv_json(ws, "turn_metrics")
            stream(ws, with_silence(speech_pcm(), 0.2, 1.0), seq0=seq)
            m2 = recv_until(
                ws, lambda m: m.get("json", {}).get("type") == "turn_metrics" and m["json"]["turn"] > 1
            )["json"]
    msgs = vlm.last_messages
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user"], roles
    assert msgs[1]["content"] == "what am I holding" and msgs[2]["content"].startswith(
        "You're holding a card"
    )
    assert m2["state"] == "done"
