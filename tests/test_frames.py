import io
import json

import numpy as np
import pytest
from PIL import Image

from bench.visual_set import plan_episode, render_episode
from server.ingest.frames import (
    Frame,
    FrameGate,
    GateParams,
    KeyframeBuffer,
    SelectParams,
    change,
    make_thumb,
    qwen_vl_image_tokens,
    resize_jpeg,
    select_frames,
    uniform_frames,
)
from server.transport.protocol import MsgType, pack
from tests.conftest import TOKEN, chunks, recv_json, recv_until, speech_pcm, with_silence


@pytest.fixture(scope="module")
def episode():
    """A rendered 30 s episode at the client's 2 fps (seed chosen to have 4 cards)."""
    ep, scene, rng = plan_episode("t", 1003)
    ep.fps = 2
    jpegs = render_episode(ep, scene, rng, None)
    frames = [
        Frame(id=f["i"], t_ms=float(f["t_ms"]), thumb=make_thumb(j), jpeg=j)
        for f, j in zip(ep.frames, jpegs, strict=True)
    ]
    return ep, frames


def jpeg_of(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def test_change_ignores_exposure_and_small_motion_but_not_new_content():
    rng = np.random.default_rng(0)
    base = np.clip(rng.normal(128, 40, (480, 640, 3)).repeat(1, 0), 0, 255)
    base = np.asarray(Image.fromarray(base.astype(np.uint8)).resize((64, 48)).resize((640, 480)), dtype=float)
    a = make_thumb(jpeg_of(base))
    assert change(a, make_thumb(jpeg_of(base * 0.7))) < 0.01  # lights dimmed
    assert change(a, make_thumb(jpeg_of(np.roll(base, 10, axis=1)))) < 0.02  # 10 px shift (sway)
    card = base.copy()
    card[150:330, 380:620] = 250
    card[200:280, 420:580] = 10
    assert change(a, make_thumb(jpeg_of(card))) > 0.06


def test_gate_keeps_every_card_and_few_frames(episode):
    ep, frames = episode
    gate, kept = FrameGate(GateParams()), []
    for f in frames:
        if gate.feed(f):
            kept.append(f)
    shown = {ep.frames[f.id]["card"] for f in kept} - {None}
    assert shown == {c.id for c in ep.cards}
    assert len(kept) <= 0.25 * len(frames)
    assert kept[0].reason == "first"


def test_selection_budget_order_and_coverage(episode):
    ep, frames = episode
    gate, buf = FrameGate(GateParams()), KeyframeBuffer(8)
    for f in frames:
        buf.latest = f
        if gate.feed(f):
            buf.add_keyframe(f)
    now = frames[-1].t_ms
    assert [f.id for f in select_frames(buf, now, SelectParams(budget=1))] == [frames[-1].id]
    sel = select_frames(buf, now, SelectParams(budget=len(ep.cards)))
    assert sel[-1] is frames[-1] and len(sel) <= len(ep.cards)
    assert [f.t_ms for f in sel] == sorted(f.t_ms for f in sel)
    shown = {ep.frames[f.id]["card"] for f in sel}
    assert {c.id for c in ep.cards} <= shown  # one image per card: the latest plus every earlier card
    uni = uniform_frames(frames, now, 4, 60)
    assert len(uni) == 4 and uni[-1] is frames[-1]


def test_image_tokens_and_resize():
    assert qwen_vl_image_tokens(448, 336) == 140  # 14 x 10 patches of 32 px
    jpg, w, h = resize_jpeg(jpeg_of(np.full((480, 640, 3), 128.0)))
    assert (w, h) == (448, 336) and Image.open(io.BytesIO(jpg)).size == (448, 336)


def test_keyframes_and_selection_over_websocket(client, episode):
    _, frames = episode
    pcm = with_silence(speech_pcm(), 0.5, 1.0)
    audio = list(chunks(pcm))
    with client.websocket_connect(f"/ws?token={TOKEN}") as ws:
        recv_json(ws, "hello")
        for f in frames:
            ws.send_bytes(pack(MsgType.VIDEO_IN, f.id, f.t_ms, f.jpeg))
        first = recv_json(ws, "keyframe")
        assert first["reason"] == "first" and first["thumb"]
        # frames arrive in real time in practice; here, let the server catch up before the audio
        recv_until(
            ws,
            lambda m: (
                m.get("json", {}).get("type") == "stats" and m["json"]["visual"]["frames_in"] == len(frames)
            ),
        )
        for seq, c in enumerate(audio):
            ws.send_bytes(pack(MsgType.AUDIO_IN, seq, 1000.0 + 32 * seq, c))
        sel = recv_json(ws, "selection")
        stats = recv_json(ws, "stats")
    assert sel["frame_ids"][-1] == frames[-1].id
    budget = client.app.state.settings.frame_budget
    assert 1 <= len(sel["frame_ids"]) <= budget and sel["image_tokens"] == 140 * len(sel["frame_ids"])
    assert stats["visual"]["frames_in"] == len(frames) and 0 < stats["visual"]["keyframes"] < len(frames)
    json.dumps(sel)
