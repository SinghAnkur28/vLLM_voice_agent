"""GPU speech worker: Kokoro-82M TTS on the GPU, served on a Unix socket.

Runs in .venv-vllm (PyTorch for ROCm), inside the same Slurm allocation as the VLM:

    .venv-vllm/bin/python scripts/speech_worker.py [--socket .cache/run/tts.sock]

The app does text -> phonemes -> token ids itself (misaki, in .venv) and sends ids; this
process only runs the network, so it needs no G2P and no GPL code. Protocol, one request
per line, any number per connection, answered in order:

    -> {"ids": [int, ...], "voice": "af_heart", "speed": 1.0}\\n
    <- uint32 little-endian byte count, then that many bytes of PCM16 mono at 24 kHz

Kokoro on CPU (onnxruntime, 16 threads) needs ~180-350 ms for a short clause, the largest
single stage of the reply; on one MI300X this is a few tens of ms.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
# MIOpen's default "find" mode benchmarks every new convolution shape (each new text
# length) on first use, which costs hundreds of ms; FAST uses its heuristics instead.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch
from huggingface_hub import hf_hub_download

KOKORO_REPO, KOKORO_REV = "hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987"
VOICES_REPO, VOICES_REV = "onnx-community/Kokoro-82M-v1.0-ONNX", "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
log = logging.getLogger("speech_worker")
FRAME_BUCKET = 32  # audio frames (25 ms each): lengths are padded to a multiple of this


class KokoroGPU:
    def __init__(self, device: str) -> None:
        from kokoro_model import KModel

        cfg = hf_hub_download(KOKORO_REPO, "config.json", revision=KOKORO_REV)
        pth = hf_hub_download(KOKORO_REPO, "kokoro-v1_0.pth", revision=KOKORO_REV)
        self.model = KModel(repo_id=KOKORO_REPO, config=cfg, model=pth).to(device).eval()
        self.device = device
        self.voices: dict[str, torch.Tensor] = {}

    def voice(self, name: str) -> torch.Tensor:
        if name not in self.voices:
            path = hf_hub_download(VOICES_REPO, f"voices/{name}.bin", revision=VOICES_REV)
            arr = np.fromfile(path, dtype=np.float32).reshape(-1, 1, 256)
            self.voices[name] = torch.from_numpy(arr).to(self.device)
        return self.voices[name]

    @torch.inference_mode()
    def synth(self, ids: list[int], voice: str, speed: float, force_frames: int | None = None) -> bytes:
        """Kokoro's forward pass with the audio length padded to a multiple of FRAME_BUCKET.

        MIOpen compiles kernels for every new input size it sees: ~1.2 s per new length in
        the decoder (the stages whose size is the number of audio frames). Padding the last
        token's duration (the end-of-text boundary token: silence) makes the decoder see a
        few sizes only, all prepared by warm_up(); the padding is trimmed off the audio.
        """
        m = self.model
        ids = ids[:508]
        input_ids = torch.tensor([[0, *ids, 0]], dtype=torch.long, device=self.device)
        ref_s = self.voice(voice)[len(ids)]
        n = input_ids.shape[1]
        lengths = torch.full((1,), n, device=self.device, dtype=torch.long)
        mask = torch.gt(torch.arange(n, device=self.device).unsqueeze(0) + 1, lengths.unsqueeze(1))
        bert = m.bert(input_ids, attention_mask=(~mask).int())
        d_en = m.bert_encoder(bert).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = m.predictor.text_encoder(d_en, s, lengths, mask)
        x, _ = m.predictor.lstm(d)
        duration = torch.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1) / speed
        pred = torch.round(duration).clamp(min=1).long().view(-1)
        if force_frames:  # warm-up: exactly this many frames, spread over the tokens
            pred = torch.full_like(pred, max(1, force_frames // n))
            pred[-1] += force_frames - int(pred.sum())
        true_frames = int(pred.sum())
        frames = force_frames or -(-true_frames // FRAME_BUCKET) * FRAME_BUCKET
        pred[-1] += frames - true_frames  # the padding is trailing silence after the boundary token
        idx = torch.repeat_interleave(torch.arange(n, device=self.device), pred)
        aln = torch.zeros((n, frames), device=self.device)
        aln[idx, torch.arange(frames, device=self.device)] = 1
        aln = aln.unsqueeze(0)
        en = d.transpose(-1, -2) @ aln
        f0, noise = m.predictor.F0Ntrain(en, s)
        t_en = m.text_encoder(input_ids, lengths, mask)
        audio = m.decoder(t_en @ aln, f0, noise, ref_s[:, :128]).squeeze()
        keep = round(audio.shape[-1] * true_frames / frames)  # samples per frame are constant
        x = audio[:keep].float().clamp(-1, 1).cpu().numpy()
        return (x * 32767).astype("<i2").tobytes()

    def warm_up(self, max_frames: int = 1024) -> None:
        """Run every padded audio length once so no request pays for kernel compilation."""
        ids = [16 + i % 40 for i in range(12)]  # any ids below the vocab size (178)
        t0 = time.time()
        for frames in range(FRAME_BUCKET, max_frames + 1, FRAME_BUCKET):
            self.synth(ids, "af_heart", 1.0, force_frames=frames)
        log.info(
            "warmed %d audio lengths up to %d frames in %.1f s",
            max_frames // FRAME_BUCKET,
            max_frames,
            time.time() - t0,
        )


async def main_async(a: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tts = KokoroGPU(device)
    tts.warm_up()
    log.info("Kokoro ready on %s in %.1f s", device, time.time() - t0)
    pool = ThreadPoolExecutor(1)
    loop = asyncio.get_running_loop()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while line := await reader.readline():
                req = json.loads(line)
                t = time.perf_counter()
                pcm = await loop.run_in_executor(
                    pool, tts.synth, req["ids"], req.get("voice", "af_heart"), float(req.get("speed", 1.0))
                )
                writer.write(struct.pack("<I", len(pcm)) + pcm)
                await writer.drain()
                log.debug(
                    "synth %d ids -> %.2f s audio in %.1f ms",
                    len(req["ids"]),
                    len(pcm) / 48000,
                    (time.perf_counter() - t) * 1000,
                )
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            writer.close()

    sock = Path(a.socket)
    sock.parent.mkdir(parents=True, exist_ok=True)
    sock.parent.chmod(0o700)
    sock.unlink(missing_ok=True)
    server = await asyncio.start_unix_server(handle, path=str(sock))
    log.info("listening on unix:%s", sock)
    async with server:
        await server.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", default=str(ROOT / ".cache/run/tts.sock"))
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
