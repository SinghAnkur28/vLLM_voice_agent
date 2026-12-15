"""Text-to-speech adapters.

`KokoroTTS`: Kokoro-82M v1.0 (Apache-2.0) as ONNX (onnx-community export), run with
onnxruntime on CPU, 24 kHz output. Text is turned into phonemes by misaki (Apache-2.0),
Kokoro's own G2P, *without* its espeak-ng fallback: the `kokoro-onnx` package and
misaki's fallback pull in phonemizer and espeak-ng, which are GPL-3. Words missing from
misaki's lexicon are spelled out letter by letter instead.

Measured on the lab server (16 threads): G2P 2-4 ms per clause; synthesis of 1.3 s of
audio in ~170 ms, 2 s in ~250 ms. Kokoro is not autoregressive, so a clause is synthesised
in one call: the orchestrator keeps the first clause short.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import numpy as np

from .asr import model_dir

log = logging.getLogger("inference.tts")

KOKORO_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
KOKORO_REV = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
MAX_TOKENS = 510  # the model's context, also the size of each voice's style table


class TTS(Protocol):
    name: str
    sample_rate: int

    async def synthesize(self, text: str) -> np.ndarray: ...  # float32 mono in [-1, 1]


class KokoroG2P:
    """Text -> Kokoro token ids with misaki (no espeak fallback; unknown words spelled out)."""

    def __init__(self) -> None:
        from misaki import en

        path = model_dir(KOKORO_REPO, KOKORO_REV, ["tokenizer.json"])
        self.vocab: dict[str, int] = json.loads((path / "tokenizer.json").read_text())["model"]["vocab"]
        self.g2p = en.G2P(trf=False, british=False, fallback=None)

    def phonemes(self, text: str) -> str:
        ps, tokens = self.g2p(text)
        if any(t.phonemes is None for t in tokens or []):  # out-of-lexicon words: spell them
            parts = []
            for t in tokens:
                if t.phonemes is None and re.fullmatch(r"[A-Za-z]+", t.text):
                    parts.append(self.g2p(" ".join(t.text.upper()))[0])
                else:
                    parts.append(t.phonemes or "")
                parts.append(" " if t.whitespace else "")
            ps = "".join(parts)
        return ps

    def ids(self, text: str) -> list[int]:
        return [self.vocab[p] for p in self.phonemes(text) if p in self.vocab][: MAX_TOKENS - 2]


class KokoroTTS:
    """Kokoro ONNX on CPU (onnxruntime)."""

    name = "kokoro-82m-v1.0-onnx-cpu"
    sample_rate = 24000

    def __init__(self, voice: str = "af_heart", threads: int = 16, speed: float = 1.0) -> None:
        import onnxruntime as ort

        path = model_dir(
            KOKORO_REPO,
            KOKORO_REV,
            ["config.json", "tokenizer.json", "onnx/model.onnx", f"voices/{voice}.bin"],
        )
        self.g2p = KokoroG2P()
        self.voice = np.fromfile(path / "voices" / f"{voice}.bin", dtype=np.float32).reshape(-1, 1, 256)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "onnx/model.onnx"), so, providers=["CPUExecutionProvider"]
        )
        self.speed = speed
        self.voice_name = voice
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="tts")
        for text in ("Hello.", "Sure, that's a red mug.", "I can see a card with three black dots on it."):
            self._run(text)  # warm-up: onnxruntime is slower the first time it sees a size
        log.info("TTS ready: %s voice %s (%d threads)", self.name, voice, threads)

    def phonemes(self, text: str) -> str:
        return self.g2p.phonemes(text)

    def _run(self, text: str) -> np.ndarray:
        ids = self.g2p.ids(text)
        if not ids:
            return np.zeros(0, dtype=np.float32)
        feed = {
            "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
            "style": self.voice[len(ids)],
            "speed": np.array([self.speed], dtype=np.float32),
        }
        return self.session.run(None, feed)[0][0].astype(np.float32)

    async def synthesize(self, text: str) -> np.ndarray:
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._run, text)


class KokoroWorkerTTS:
    """Kokoro on the GPU, in scripts/speech_worker.py, reached over a Unix socket.

    G2P runs here; the worker only runs the network. Requests on the connection are
    answered in order, so one lock serialises them (concurrent turns queue).
    """

    name = "kokoro-82m-v1.0-gpu-worker"
    sample_rate = 24000

    def __init__(self, socket_path: str, voice: str = "af_heart", speed: float = 1.0) -> None:
        self.socket_path, self.voice_name, self.speed = socket_path, voice, speed
        self.g2p = KokoroG2P()
        self.lock = asyncio.Lock()
        self.conn: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None
        log.info("TTS: %s at unix:%s voice %s", self.name, socket_path, voice)

    def phonemes(self, text: str) -> str:
        return self.g2p.phonemes(text)

    async def synthesize(self, text: str) -> np.ndarray:
        ids = self.g2p.ids(text)
        if not ids:
            return np.zeros(0, dtype=np.float32)
        req = (json.dumps({"ids": ids, "voice": self.voice_name, "speed": self.speed}) + "\n").encode()
        async with self.lock:
            for attempt in (1, 2):  # reconnect once if the worker restarted
                try:
                    if self.conn is None:
                        self.conn = await asyncio.open_unix_connection(self.socket_path)
                    reader, writer = self.conn
                    writer.write(req)
                    await writer.drain()
                    n = struct.unpack("<I", await reader.readexactly(4))[0]
                    pcm = await reader.readexactly(n)
                    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                except (OSError, asyncio.IncompleteReadError):
                    self.conn = None
                    if attempt == 2:
                        raise
                except asyncio.CancelledError:
                    # a cancelled turn leaves a reply in flight on this connection: drop it
                    if self.conn is not None:
                        self.conn[1].close()
                        self.conn = None
                    raise
        raise RuntimeError("unreachable")


class FakeTTS:
    """For tests: 50 ms of a quiet tone per word, after a fixed delay."""

    name = "fake"
    sample_rate = 24000

    def __init__(self, delay_s: float = 0.01) -> None:
        self.delay_s = delay_s

    async def synthesize(self, text: str) -> np.ndarray:
        await asyncio.sleep(self.delay_s)
        n = int(0.05 * self.sample_rate) * max(1, len(text.split()))
        return (0.1 * np.sin(np.arange(n) * 2 * np.pi * 220 / self.sample_rate)).astype(np.float32)
