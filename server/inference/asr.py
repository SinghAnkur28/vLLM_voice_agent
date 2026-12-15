"""Speech recognition adapters.

`ParakeetASR`: NVIDIA Parakeet-TDT-0.6B-v2 (CC-BY-4.0), int8 ONNX export, run with
onnx-asr (MIT) on CPU. Measured on the lab server (16 threads): 3 s of speech in ~110 ms,
9 s in ~240 ms, matching the reference transcripts. The orchestrator starts recognition
when the VAD first sees silence, so most of this is hidden behind the end-of-speech wait.

Calls run in a dedicated single-thread executor: onnxruntime releases the GIL, the event
loop stays free, and concurrent sessions queue instead of oversubscribing the CPU.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger("inference.asr")

PARAKEET_REPO = "istupakov/parakeet-tdt-0.6b-v2-onnx"
PARAKEET_REV = "109a6cdeeff6c99d6d0e487ae24cffdef58c3d84"
PARAKEET_FILES = ["config.json", "vocab.txt", "nemo128.onnx", "*.int8.onnx"]


class ASR(Protocol):
    name: str

    async def transcribe(self, pcm16: np.ndarray) -> str: ...


def model_dir(repo: str, rev: str, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=rev, allow_patterns=patterns))


class ParakeetASR:
    name = "parakeet-tdt-0.6b-v2-int8-onnx"

    def __init__(self, threads: int = 16) -> None:
        import onnx_asr
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        path = model_dir(PARAKEET_REPO, PARAKEET_REV, PARAKEET_FILES)
        self.model = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v2",
            path=str(path),
            quantization="int8",
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="asr")
        self.model.recognize(np.zeros(16000, dtype=np.float32))  # warm-up
        log.info("ASR ready: %s (%d threads)", self.name, threads)

    def _run(self, pcm16: np.ndarray) -> str:
        if len(pcm16) < 1600:  # under 0.1 s: nothing to recognise
            return ""
        return str(self.model.recognize(pcm16.astype(np.float32) / 32768.0)).strip()

    async def transcribe(self, pcm16: np.ndarray) -> str:
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._run, pcm16)


class FakeASR:
    """For tests: returns a fixed transcript after a fixed delay."""

    name = "fake"

    def __init__(self, text: str = "what am I holding", delay_s: float = 0.01) -> None:
        self.text, self.delay_s = text, delay_s

    async def transcribe(self, pcm16: np.ndarray) -> str:
        await asyncio.sleep(self.delay_s)
        return self.text if len(pcm16) else ""
