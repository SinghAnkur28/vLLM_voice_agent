import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.config import Settings

TOKEN = "test-token"
DATA = Path(__file__).parent / "data"
SPEECH_WAV = DATA / "speech_8297-275154-0013.wav"


def make_settings(tmp_path, **kw) -> Settings:
    s = Settings(
        app_token=TOKEN,
        clips_dir=tmp_path / "clips",
        session_log_dir=tmp_path / "sessions",
        asr_provider="fake",
        tts_provider="fake",
        vlm_provider="fake",
        _env_file=None,
    )
    if not s.vad_model_path.exists():
        pytest.skip("Silero model missing: run `make models`")
    for k, v in kw.items():
        setattr(s, k, v)
    return s


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path, stall_timeout_s=2.0, resume_grace_s=3.0)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def speech_pcm() -> np.ndarray:
    with wave.open(str(SPEECH_WAV)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def with_silence(pcm: np.ndarray, before_s: float, after_s: float, noise: float = 30.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    pre = (rng.standard_normal(int(before_s * 16000)) * noise).astype("<i2")
    post = (rng.standard_normal(int(after_s * 16000)) * noise).astype("<i2")
    return np.concatenate([pre, pcm, post])


def chunks(pcm: np.ndarray, n: int = 512):
    for i in range(0, len(pcm) - n + 1, n):
        yield pcm[i : i + n].tobytes()


def recv_until(ws, pred, limit=2000):
    """Receive messages until pred(msg_dict) is true; JSON text is decoded into msg['json']."""
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("text") is not None:
            msg["json"] = json.loads(msg["text"])
        if pred(msg):
            return msg
        if msg["type"] == "websocket.close":
            raise AssertionError(f"socket closed ({msg.get('code')}) before the expected message")
    raise AssertionError("expected message not received")


def recv_json(ws, kind, **match):
    def ok(m):
        j = m.get("json")
        return j is not None and j.get("type") == kind and all(j.get(k) == v for k, v in match.items())

    return recv_until(ws, ok)["json"]
