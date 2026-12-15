# Real-time multimodal voice agent (sub-500 ms video-to-speech)

**Demo video:** [Google Drive](https://drive.google.com/file/d/128e4quvAsQUl_FiAVnO-txmDCfBxV0qR/view?usp=sharing) · **Report:** [`docs/REPORT.md`](docs/REPORT.md) (PDF: [`docs/REPORT.pdf`](docs/REPORT.pdf))

A browser streams webcam video and microphone audio to a Python server over a WebSocket. The server detects speech, transcribes it, picks the few video frames that matter, asks a vision-language model about them, and streams synthesised speech back clause by clause. Talking over the agent stops it.

Everything runs on our own pipeline (VAD → ASR → frame selection → VLM → clause chunker → TTS), one asyncio process plus model servers, so every stage can be measured and overlapped. Design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Measurements and decisions: [`docs/REPORT.md`](docs/REPORT.md).

## Results

| Metric | Target | Result | Details |
|---|---|---|---|
| **TTFAB p50 / p95, Qwen3-VL-8B + Kokoro on one MI300X (GPU verified free)** | < 500 ms | **473 / 560 ms, 78 % of runs under 500 ms** (an earlier run on a busy host: 692 / 832 ms) | [report §6.3](docs/REPORT.md) |
| **TTFAB, GPU: Qwen3-VL-2B + Kokoro on one MI300X** | < 500 ms | **371 / 413 ms (p50 / p95), all 12 runs under 500 ms while the stages ran at normal speed**; the next 28 runs slowed down for reasons not yet established (658 ms / 2.7 s); clean rerun in progress | [report §6.3](docs/REPORT.md) |
| TTFAB p50 / p95, CPU speech path (VLM replaced by a 20 ms fake) | < 500 ms | 491 / 588 ms (55 % under 500 ms): TTS on CPU (250–310 ms per first clause) is the bottleneck | [report §6.3](docs/REPORT.md) |
| Barge-in: speech onset → client told to stop, p50 / p95 | < 150 ms | 72 / 114 ms, all 30 under 150 ms (44 / 117 ms with −25 dB echo present); dominated by the VAD's 64 ms minimum speech | [report §7](docs/REPORT.md) |
| False barge-ins from the agent's own voice (−25 dB echo) | 0 | 0 over 42 s of reply audio (about 4 per reply without the echo guard) | [report §7](docs/REPORT.md) |
| Visual-verbal accuracy (reply names the card), hosted Gemini 3.5 Flash-Lite | – | 80 %: current card 100 %, previous card 60 % (3 images per turn; now 4 by default) | [report §6.3](docs/REPORT.md) |
| TTFAB p50 / p95, hosted Gemini (no GPU) | – | 2.6 / 4.1 s: the API's first token alone takes ~2 s from this server | [report §6.3](docs/REPORT.md) |
| Visual-verbal accuracy, Qwen3-VL-8B on GPU (end to end, spoken questions) | – | 80 %: current card 100 %, previous card 60 % | [report §6.3](docs/REPORT.md) |
| VAD precision / recall, 7 noise conditions | – | 0.97–0.99 / 0.88–0.99, no missed turns; fails with other people talking | [report §4.3](docs/REPORT.md) |
| Audio lost across connection drops < 10 s | 0 | 0, bit-identical recording; VAD decisions unchanged | [report §4.2](docs/REPORT.md) |
| Frames sent to the VLM | – | 12 % of frames kept. Qwen3-VL-8B: 4 keyframes (582 tokens) 80 %, the same as all 60 frames (8,980 tokens, 9× slower first token), vs 46 % for 4 uniform frames. Qwen3-VL-2B: 69 % vs 51 % vs 52 % | [report §5](docs/REPORT.md) |

All numbers come from scripts in `bench/` and are stored in `results/*.json` with the git commit, host and configuration. TTFAB is measured from the true end of the user's speech (known exactly for synthesised questions) to the first byte of reply audio at the client, over the real WebSocket; see the report for the definition and the per-stage breakdown.

## How it works

```
browser                               server (asyncio)
 mic → AudioWorklet → 16 kHz PCM ──►  transport (resume, resend, stall watchdog)
 webcam → 2 fps JPEG ─────────────►    ├─ VAD (Silero) ─ SpeechPaused / SpeechEnded / SpeechStarted
                                       ├─ frame gate → keyframe buffer (12 % of frames kept)
                                       └─ orchestrator: at the first pause, speculatively
                                            ASR (Parakeet) ∥ frame selection
                                            → VLM stream (Qwen3-VL on vLLM) → clause chunker
                                            → TTS (Kokoro) → 40 ms frames, held until the end
 AudioWorklet playback ◄─────────────        of speech is confirmed, then streamed
   immediate flush on barge-in ◄──────  barge-in: cancel VLM + TTS, flush client, cut history
```

- **Speculative start:** the reply starts after 64 ms of silence, while the VAD is still waiting 200 ms to confirm the end of the turn; if the user keeps talking it is cancelled and restarted.
- **Visual buffering:** a motion-tolerant change detector keeps ~12 % of frames; at turn time the latest frame plus the most recent and the oldest distinct scenes go to the VLM (3 images ≈ 420 tokens instead of 60 frames ≈ 8,400).
- **Barge-in:** 64 ms of user speech during a reply cancels generation and TTS and flushes the browser's audio buffer; an echo guard (double-talk check against the reply's own level) keeps the agent from interrupting itself.
- **Robust transport:** sessions survive reconnects; the client resends up to 10 s of audio the server missed; dead connections are detected from the stream (5 s server, 3 s client) because SSH tunnels can hang without closing.

## Quick start

### A. Docker (any machine)

```bash
cp .env.example .env                      # set APP_TOKEN; for a hosted VLM also VLM_BASE_URL, VLM_MODEL, VLM_API_KEY
docker compose up --build                 # app only: VAD/ASR/TTS on CPU, VLM from .env
docker compose --profile gpu up --build   # + vLLM (Qwen3-VL-2B) and GPU TTS on an NVIDIA GPU
```
Open `http://localhost:8000/?token=<APP_TOKEN>` in Chrome (camera and microphone need `localhost` or HTTPS). AMD GPUs: add `-f docker/compose.rocm.yml`. The Docker files were written for this submission but could not be built on the development server (no Docker access there); the local setup below is the tested path.

Hosted VLM example (no GPU at all), in `.env`:
```
VLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
VLM_MODEL=gemini-3.5-flash-lite
VLM_API_KEY=...
```
Expect a higher TTFAB from network round trips to the API (see the report).

### B. Local (Linux, no root)

```bash
make setup                # uv in ./.cache/bin, .env, .venv (Python 3.12), VAD + ASR + TTS models (~1.3 GB)
source scripts/env.sh     # in every new shell: caches in ./.cache, activates .venv
make run                  # app on 127.0.0.1:8000; prints the URL with the token
```
Without a VLM server the app still runs: `VLM_PROVIDER=fake make run` gives canned replies (useful to check audio, VAD and barge-in), or point `VLM_BASE_URL` at any OpenAI-compatible endpoint. On a remote server, forward port 8000 (VS Code: Ports → Forward a Port) and open `http://localhost:8000`.

### C. Full local pipeline on a GPU (as benchmarked: AMD MI300X, ROCm, Slurm)

```bash
make vllm-venv            # .venv-vllm: vLLM 0.35 + PyTorch for ROCm (gfx942 kernels only)
make stack                # one Slurm GPU: vLLM (Unix socket) + Kokoro on the GPU + the app on :8000
VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct make stack
```
The VLM and the speech worker listen on Unix sockets in `.cache/run/` (private to the user), so no extra TCP ports are opened on the shared host. NVIDIA: the same scripts work with a CUDA build of vLLM in `.venv-vllm`.

### D. One NVIDIA GPU: Linux, or Windows with WSL2

On Windows, install WSL2 once from an administrator PowerShell (`wsl --install -d Ubuntu-24.04`, then reboot if asked) and use the Ubuntu terminal for the rest; the normal Windows NVIDIA driver serves WSL2 too (version 580 or newer). Clone into the Linux home folder, not under `/mnt/c`.
```bash
sudo apt update && sudo apt install -y build-essential git curl
git clone https://github.com/SinghAnkur28/vLLM_voice_agent.git && cd vLLM_voice_agent
bash scripts/setup_nvidia.sh     # ~12 GB of downloads: app env, speech models, vLLM 0.35 + PyTorch (CUDA), Qwen3-VL-2B
bash scripts/start_nvidia.sh     # vLLM + Kokoro on the GPU + the app; prints http://localhost:8000/?token=...
```
Open the printed URL in Chrome (on Windows, Chrome on Windows reaches the WSL2 app through `localhost`). A 12 GB card runs the 2B model; the 8B model needs about 24 GB (`VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct` for both scripts). This path was written for the submission's demo and has not been benchmarked; the numbers in the report are from the MI300X.

## Using the page

Press **Start**, allow camera and microphone, hold something up and ask about it. The page shows the transcript and the reply as captions, the keyframes the server kept (outlined: the ones sent with the last question), the time from the end of your speech to the first reply audio, the per-stage server timings, and live VAD and connection stats. Talk over a reply to interrupt it. Under **Developer tools**, **Record** saves a replayable clip (`data/clips/<id>/`) and **Simulate drop** tests reconnects. Use headphones or rely on the browser's echo cancellation.

## Reproducing the benchmarks

```bash
make test                       # unit + WebSocket tests (fake models, real VAD)
make vad-data && make vad-eval  # VAD accuracy, delays, parameter sweep         -> results/vad_eval.json
make transport-test             # drops, hung network, long outage, video flood  -> results/transport_test.json   (needs make run)
make visual-eval                # frame gate + selection vs baselines, VLM step on one Slurm GPU -> results/visual_gate.json, visual_eval.json
make bench                      # TTFAB, accuracy, barge-in, echo for Qwen3-VL-2B and 8B (Slurm batch job) -> results/turn_eval_*.json
make bench-cpu                  # the same against a running app (e.g. VLM_PROVIDER=fake: CPU speech path only)
```
Test data is generated, not downloaded (except LibriSpeech for the VAD): synthetic webcam episodes with cards held up (`bench/visual_set.py`) and spoken questions synthesised with Kokoro in voices other than the agent's, so the true end of speech is known to the sample. Clips you record yourself can be scored with `python -m bench.vad_eval --clips data/clips/<id>` and replayed with `python -m bench.replay_client`.

## Configuration

All settings are environment variables (or `.env`); defaults in `server/config.py`.

| Setting | Default | Meaning |
|---|---|---|
| `APP_TOKEN` | random per start | shared secret for the WebSocket (the host is shared) |
| `VLM_PROVIDER` / `VLM_BASE_URL` / `VLM_MODEL` / `VLM_API_KEY` | `openai` / local vLLM socket / `Qwen/Qwen3-VL-2B-Instruct` / – | any OpenAI-compatible streaming endpoint; `fake` for canned replies |
| `TTS_PROVIDER` | `auto` | GPU speech worker if its socket exists, else Kokoro ONNX on CPU |
| `ASR_PROVIDER` | `parakeet` | Parakeet-TDT-0.6B-v2 int8 ONNX on CPU |
| `VAD_MIN_SILENCE_MS` | 200 | end-of-turn silence; shorter = faster but more mid-sentence cut-offs |
| `VAD_MIN_SPEECH_MS` | 64 | speech needed to start a segment or a barge-in; filters clicks |
| `SPECULATIVE` / `PLAY_BEFORE_COMMIT` | true / false | start replies at the first pause / play them before the end is confirmed |
| `ECHO_GUARD_DB` | −12 | barge-in needs mic level within this of the reply's |
| `FRAME_BUDGET` | 4 | images per turn sent to the VLM |
| `STALL_TIMEOUT_S` / `RESUME_GRACE_S` | 5 / 30 | dead-connection detection / how long a session waits for a reconnect |

## Repository layout

`server/` the app (transport, VAD, frames, orchestrator, model adapters) · `client/` the browser page and AudioWorklets · `bench/` benchmarks and test-data generators · `scripts/` setup, model servers, Slurm jobs · `vendor/kokoro_model/` Kokoro network code · `docker/` · `docs/` architecture and report · `tests/`. Details in `docs/ARCHITECTURE.md` §10.

## Third-party models, code and data

| | License | Use |
|---|---|---|
| Silero VAD v6.3 | MIT | VAD (ONNX model from the `silero-vad` wheel) |
| NVIDIA Parakeet-TDT-0.6B-v2 (int8 ONNX export by istupakov) | CC-BY-4.0 | ASR, via onnx-asr (MIT) |
| Qwen3-VL-2B/8B-Instruct | Apache-2.0 | VLM, served with vLLM (Apache-2.0) |
| Kokoro-82M v1.0 (hexgrad; ONNX export by onnx-community) | Apache-2.0 | TTS; network code vendored in `vendor/kokoro_model/` |
| misaki | Apache-2.0 | text → phonemes, installed **without** its espeak-ng fallback (GPL) |
| spaCy + en_core_web_sm | MIT | used by misaki |
| LibriSpeech (Panayotov et al., ICASSP 2015) | CC-BY-4.0 | VAD benchmark, one test fixture |

No GPL code is installed or called: `kokoro-onnx`, `phonemizer` and espeak-ng were avoided on purpose.

## Report and demo video

[`docs/REPORT.md`](docs/REPORT.md). Demo video: [Google Drive](https://drive.google.com/file/d/128e4quvAsQUl_FiAVnO-txmDCfBxV0qR/view?usp=sharing)
