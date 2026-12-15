# Architecture and plan

This is the design agreed during planning. Change it if measurements say otherwise, and note why in `docs/REPORT.md`.

## 1. Overview

```
 Laptop (Chrome)                                   Lab server  (asyncio, one process to start)
 ┌──────────────────────────┐   WebSocket over    ┌───────────────────────────────────────────────┐
 │ mic → AudioWorklet (16k) │   VS Code port fwd  │ transport ──► AudioChunk ──► VAD ──► ASR       │
 │ webcam → canvas → JPEG   │ ──────────────────► │           └─► VideoFrame ─► frame gate ─►      │
 │                          │                     │                               keyframe buffer  │
 │ playback queue (Worklet) │ ◄────────────────── │                    │            │              │
 │ latency overlay          │   audio chunks +    │                    ▼            ▼              │
 │ record mode              │   control msgs      │              turn orchestrator (state, history,│
 └──────────────────────────┘                     │                 turn ids, cancellation)        │
                                                  │                    │                           │
                                                  │                    ▼                           │
                                                  │  VLM (streamed tokens) → clause chunker → TTS  │
                                                  │                    (streamed audio) ──► transport│
                                                  └───────────────────────────────────────────────┘
```

Rules for the design:
- Each box is an **independent asyncio task**.
- **Stages never call each other.** They publish and consume typed events.
- The **orchestrator is the only component that starts or cancels a turn.**
- Model stages are **adapters**: one interface each for `ASR`, `VLM` and `TTS`, with local and hosted implementations chosen by config.

## 2. Events

| Event | Producer | Payload (besides `turn_id`, `t_ns`) |
|---|---|---|
| `AudioIn` | transport | PCM16 mono 16 kHz, 20–32 ms per chunk, client seq + client timestamp |
| `VideoIn` | transport | JPEG bytes, client timestamp |
| `SpeechStarted` / `SpeechEnded` | VAD | speech probability, start/end sample index, decision sample index, processing lag |
| `SpeechPaused` / `SpeechResumed` | VAD | 64 ms of silence inside a segment (a reply may start speculatively) / speech came back before the end |
| `VadLevel` | VAD | max speech probability over ~100 ms (client meter) |
| `RecordCommand` / `RecordingState` | session / recorder | start/stop a clip; clip path, duration, frames, turns |
| `TranscriptPartial` / `TranscriptFinal` | ASR | text, stability |
| `KeyframeAdded` | frame gate | frame id, change score |
| `TurnStarted` | orchestrator | user text, selected frame ids |
| `LLMToken` | VLM | token text |
| `TextChunk` | chunker | clause to synthesize |
| `AudioOut` | TTS | PCM chunk (16 or 24 kHz), chunk index |
| `PlaybackStarted` / `PlaybackStopped` | client ack | client timestamp |
| `Interrupt` | orchestrator | reason, `turn_id` cancelled |
| `TurnCompleted` | orchestrator | played text (truncated on barge-in) |
| `Metric` | any stage | name, value, labels |

## 3. Wire protocol (WebSocket)

- **Text frames:** JSON control messages.
  - client → server: `hello`, `config` (echo, VAD), `record`, `ping`, `playback` (acks: `started` with the browser-measured TTFAB, `flushed` with how much of the reply was heard), `client_stats`, `bye`
  - server → client: `hello` (session id, last audio seq for resume), `pong`, `stats` (1 s), `vad`/`vadp`, `keyframe`, `selection`, `turn` (`transcript`, `audio_start` with sample rate and the end-of-speech sample, `text` per clause, `done`, `error`), `turn_metrics`, `flush` and `barge_in`, `record`
- **Binary frames:** a small header plus the payload: `[type u8][seq u32][client_ts f64 ms][payload]`.
  - Audio in: PCM16, 16 kHz mono, 20–32 ms per frame. Silero VAD wants 512-sample chunks at 16 kHz.
  - Video in: JPEG, longest side about 640 px, quality about 70, 2–5 fps. Downscale in the browser to save bandwidth.
  - Audio out: PCM16 at 24 kHz (Kokoro) in 40 ms frames; `seq = turn_id << 20 | frame_index`, so the client can drop frames of a reply it was told to flush while they were in flight (turn 0 = echo). The client plays them through an AudioWorklet ring buffer with an **immediate flush** and no prebuffer for replies (they arrive faster than real time).
- **Robustness (this is scored).** Implemented in Phase 1; tested by `bench/transport_test.py`.
  - **Sessions outlive connections.** `/ws?token=…&session=<id>` reattaches to a live session. A dropped connection only detaches; the session (VAD state, recording, later the conversation) waits `RESUME_GRACE_S` (30 s) for the client.
  - **No audio lost on short outages.** The client keeps the last 10.2 s of audio chunks. The server's hello on reconnect says which audio seq it has; the client resends everything after it before any new chunk. The server drops duplicates (seq ≤ last). A real gap (outage longer than the buffer) is filled with zero chunks and counted, so the audio timeline and every sample position downstream stay aligned.
  - **Dead paths are detected from the stream, not TCP.** An SSH tunnel can hang for minutes without closing. The server drops a connection after `STALL_TIMEOUT_S` (5 s) with no message (code 4002); the client gives up after 3 s with no message (the server sends stats every second) and reconnects with backoff (0, 250, 500 ms … 4 s). A newer connection to the same session replaces the old one (code 4001).
  - **Bounded queues with explicit drop policy.** Bus subscribers have bounded queues that drop the oldest event and count it (audio queues hold about a minute, so this shouldn't happen). The outbound queue sheds droppable messages (VAD meter, stats) first and never audio or events. The client skips video frames while the socket is backed up or disconnected; it never buffers video.
  - **Metrics.** Each session writes `results/raw/sessions/<time>_<id>.jsonl`: VAD events, attach/detach with reasons, gaps, client reconnect reports, and once a second the counters and every queue's depth, max depth and drops.
- **Clock:** estimate the client/server clock offset from ping/pong exchanges. In the replay harness the client is a Python process, so the benchmark uses a single clock.

## 4. Latency budget (planned; measured numbers in docs/REPORT.md §6)

| Step | Target | How |
|---|---|---|
| End of speech → VAD fires | 150–250 ms | Tune the silence hangover. Optionally a semantic end-of-turn check on the partial transcript. |
| ASR final | ≈ 0–50 ms | Streaming ASR, so the text is already there at end of speech |
| VLM time to first token | 150–300 ms | Image already selected and encoded; short prompt; warm connection or loaded model |
| First clause → first TTS chunk | 75–150 ms | Flush at the first clause; persistent TTS stream; small first chunk |
| Transport | 20–50 ms | Laptop ↔ server RTT; measure it |

Added up, these often pass 500 ms if each step waits for the previous one, so the steps have to overlap:

- **Start the VLM early.** Send the VLM request on the stable partial transcript as soon as the VAD sees silence begin, before the hangover finishes. If the user keeps talking, cancel it and restart. Count how often this happens.
- **Keep the visual context ready before the turn ends.** That means the selected keyframes, already resized and encoded (and, for a local VLM, ideally with the image encoder's output cached).
- **Instruct the model to open with a short first clause**, and send text to TTS at the first `,` `.` `?` `!` or after about 6–8 words.
- **Warm everything up at startup:** a dummy VLM call, a dummy TTS call, and model weights resident in GPU memory.

**Implemented** (`server/core/orchestrator.py`): at `SpeechPaused` (64 ms of silence) the orchestrator starts a speculative turn on the audio so far: ASR and frame selection in parallel, then the VLM stream, the clause chunker (first piece cut at the first clause mark or after 6 words) and TTS. Its audio is held until `SpeechEnded` confirms the end (200 ms hangover), then sent at once; `SpeechResumed` cancels it. `PLAY_BEFORE_COMMIT=true` releases audio as soon as it exists (lower latency, may talk over a user who only paused; barge-in then stops it).

**Defining TTFAB.** Primary: from the ground-truth end of user speech (from the clip labels) to the first audio byte arriving at the client. Also report: from the VAD end-of-speech event to the first byte. Write the definition in the report and README.

## 5. Visual buffering (Phase 2)

Implemented in `server/ingest/frames.py` (`VisualStage` on the bus); measured by `bench/visual_eval.py` (results in `docs/REPORT.md` §5).

1. **Client:** captures at 2 fps by default (1/2/5 selectable), longest side 640 px, JPEG quality 70. Frames are skipped, never queued, when the socket is backed up or disconnected.
2. **Thumbnail:** each frame is decoded at reduced size (libjpeg DCT scaling, about 0.7 ms) to 64×48 grey, normalised to zero mean and fixed contrast, so exposure changes and dimming lights cancel out.
3. **Change score:** the fraction of thumbnail pixels with no match within 24 grey levels anywhere in a 5×5 neighbourhood of the other thumbnail (±20 px of the real frame). Sway, nods and hand jitter find a match; new content doesn't. A plain pixel difference counted a swaying person as a new scene 5 times per 30 s.
4. **Gate:** a frame becomes a keyframe when it differs from the last keyframe by more than 0.06 and has settled (differs from the previous frame by under 0.01), so the card is kept in focus, not mid-motion. A change that never settles is kept after 1.5 s; one that reverts before settling (a hand passing) is dropped. A heartbeat keyframe every 10 s keeps the buffer current.
5. **Buffer:** the last 8 distinct keyframes, each already resized for the VLM (longest side 448 px, about 140 image tokens for Qwen3-VL). A keyframe that repeats an older one replaces it and inherits its repeat count. Two frames repeat when the thumbnail barely changed *and* the region that made each a keyframe looks the same at 160×120 with a small alignment search. Thumbnails alone can't tell two white cards held in the same spot apart.
6. **Selection at turn end:** the latest frame, plus up to M−1 keyframes. The current state's keyframe and repeats of the latest frame are skipped. States seen once come before recurring ones (a recurring state is background, like the person alone between cards). The order is the most recent, then the oldest in the window, then by recency. A still scene costs one image. Default M = 3.
7. **Baselines** for the benchmark: the latest frame only; M frames evenly spaced over the window; every frame in the window.
8. **Optional, not done:** a background captioner keeping a text "visual memory". Phase 3 sends the selected images; vLLM's multimodal cache already skips the encoder for keyframes sent in earlier turns.

Metrics:
- frames received / keyframes kept / images sent per turn; image tokens per turn
- card recall (each shown object has a keyframe) and redundant keyframes, on synthetic episodes with exact ground truth
- coverage (the selection contains what the question needs) and VLM answer accuracy vs image tokens, for each strategy and budget
- VLM time to first token per strategy

## 6. Barge-in (Phase 4)

Implemented in `server/core/orchestrator.py` and `client/app.js`; measured by `bench/turn_eval.py bargein|echo`.

1. While a committed reply is being generated, or its audio is still playing (the server tracks the playback timeline from what it sent), a `SpeechStarted` from the VAD (≥ 64 ms of speech) is a barge-in candidate.
2. **Echo guard (double-talk check).** The agent's own voice must not interrupt it. Browser echo cancellation is the first line; the server adds a level check: the mic's level over the last 100 ms must be within `ECHO_GUARD_DB` (−12 dB) of the loudest reply audio played in the last second. Residual echo after browser AEC is typically 20–40 dB down, a person talking is not. A segment that fails the check is re-checked every 32 ms chunk while it lasts (speech that starts over the echo still gets through) and, if it never passes, never becomes a turn (the agent doesn't answer itself).
3. On barge-in, at once: send `flush` to the client (it zeroes the AudioWorklet buffer on the next 2.7 ms render quantum and drops frames of that turn still in flight), cancel the turn's task (closing the VLM HTTP stream, which aborts the vLLM request, and the TTS call), and log the timings.
4. The client acks `flushed` with how many ms of the reply it played; the assistant message in the history is cut to the clauses (and the share of the last clause) heard, ending in "…".
5. **Cancellation time** in the benchmark: true onset of the interrupting speech → `flush` received by the client (same host); add the laptop's one-way network delay for the browser.
6. **Trade-off:** `VAD_MIN_SPEECH_MS` (64) is the floor of the cancellation time and filters clicks; see the VAD sweep (report §4.3) for false starts vs start delay.

## 7. Conversation context

- Keep a rolling history of user and assistant text (assistant turns cut short on barge-in), plus the visual memory captions.
- Send images only for the current turn, unless the question refers to the past ("what was I holding before?"). In that case, include the caption or the stored keyframe.
- Keep the system prompt short. Ask for brief, spoken-style answers that open with a short clause.

## 8. Model plan

**Check current options before choosing.** These were written from memory in Dec 2026. The "Chosen" row was filled in from the server's hardware survey (summarized in §8.1 and in `docs/REPORT.md` §2); check each license against Topcoder's Usable Code Rules (avoid non-commercial weights and code).

| Stage | Local candidates | Hosted candidates |
|---|---|---|
| VAD | Silero VAD (CPU, ONNX) | — |
| ASR (streaming) | faster-whisper (CTranslate2) with a streaming wrapper; NVIDIA Parakeet/Canary-style streaming models | Deepgram streaming, other streaming STT APIs |
| VLM | Small open VLMs (Qwen-VL family 3B–8B, InternVL, SmolVLM-class) served with vLLM or SGLang (needs compute capability ≥ 7.0) or llama.cpp | GPT-4o-mini-class, Gemini Flash-class (streaming, image input) |
| TTS (streaming) | Kokoro, Piper (CPU) | Cartesia, ElevenLabs (low-latency models), Deepgram Aura |
| Baseline (report only) | — | OpenAI Realtime or Gemini Live, as an end-to-end comparison |

What to run locally, by GPU tier (from the system report):
- **40 GB or more, recent architecture (A100, H100, L40S, A6000 48 GB, …):** everything local is realistic. ASR, a 7B-class VLM in vLLM and TTS together on one GPU.
- **About 24 GB (3090, 4090, A5000, L4 24 GB):** local ASR, a 3B–7B VLM (quantized: AWQ or FP8) and local TTS. A hosted VLM is the fallback.
- **About 16 GB or less, or compute capability below 7.0:** hosted VLM. Local VAD, possibly local ASR and TTS.
- **No usable GPU:** hosted for everything except VAD.

### 8.1 Chosen plan (approved by the user 2026-12-13)

**Hardware facts that drive this** (from a survey of the lab server, 2026-12-13):
- The server has 8× **AMD Instinct MI300X** (gfx942, 192 GB each). They are **ROCm, not CUDA**.
- The kernel driver is amdgpu 6.8.5 (ROCm 6.2 era), with `/opt/rocm-6.2.4`. We cannot upgrade it.
- GPUs are reached through **Slurm**: `srun`/`sbatch --gres=gpu:1`. This account is limited to 2 GPUs and 2 jobs, and each job to 24 h.
- One GPU is far more than the whole pipeline needs (about 45 GB of 192 GB).
- Disk: the 200 GB user quota is the real limit. About 68 GB was free at the start of 2026-12-13 and 47 GB after Phase 0. The gfx942-only vLLM venv shares files with the uv cache, about 17 GB together.
- Network: the server is in India. Hosted APIs whose models run in the US pay a round trip of about 200–300 ms per hop, so the **local path is the one that can reach < 500 ms**. The hosted path is for reproducibility.

**Primary path: local, on one MI300X**

| Stage | Choice | Runs on | Expected latency (estimate, to be measured) | Memory | License |
|---|---|---|---|---|---|
| VAD | Silero VAD v6, ONNX via onnxruntime | CPU | < 1 ms per 32 ms chunk, plus a tunable end-of-speech hangover (start at 200 ms) | ~2 MB | MIT |
| ASR | NVIDIA Parakeet-TDT-0.6B-v2 (English). Partials come from re-decoding the growing utterance every ~250 ms; a final decode runs on VAD end | GPU, PyTorch ROCm + NeMo | final transcript ~20–40 ms after VAD end (5 s of audio decodes in ~10–20 ms) | ~2–3 GB | CC-BY-4.0 (attribution in README) |
| VLM | Qwen3-VL-8B-Instruct, BF16 (the non-thinking variant) | GPU. A separate vLLM process in `.venv-vllm`, exposing an OpenAI-compatible streaming endpoint. Verified in Phase 0 (see below). | TTFT ~80–150 ms with 1–2 images at ~448 px (~200–260 image tokens each) and a short history; ~80–120 tok/s decode | 17 GB weights; KV cache capped so the total is ≤ ~40 GB | Apache-2.0 |
| TTS | Kokoro-82M (`kokoro` package), synthesizing clause by clause | GPU, PyTorch ROCm; CPU fallback | first audio ~40–80 ms for a 6–8 word first clause | ~1 GB | Apache-2.0 for weights and code. Its G2P falls back to espeak-ng (GPL-3.0) for unknown words, which needs a license check; alternatively disable the fallback |

**Expected TTFAB (local):**

| | VAD hangover | ASR final | VLM TTFT | first clause (~6 tokens) | TTS first chunk | transport + client buffer | Total |
|---|---|---|---|---|---|---|---|
| Serial (each step waits for the previous one) | 200 | 30 | 120 | 60 | 60 | 40 | ≈ 510 ms |
| Speculative start (§4) | ASR final and VLM begin about 100 ms into the silence and overlap the hangover | | | | | | ≈ 300–450 ms |

These figures are estimates, not measurements. Phase 3 replaces them with measurements.

**Hosted path: for reproducibility without our GPU, and as a fallback**

| Stage | Choice | Expected latency | Key |
|---|---|---|---|
| VAD | Silero (local CPU, same as above) | | none |
| ASR | ElevenLabs Scribe v2 Realtime (WebSocket) | ~130–230 ms after end of speech (Artificial Analysis and independent tests) | `ELEVENLABS_API_KEY` |
| VLM | Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`, GA, thinking minimal) | TTFT ~300–600 ms from here; to be measured | `GEMINI_API_KEY` |
| TTS | ElevenLabs Flash v2.5 (WebSocket streaming) | ~180 ms median time to first audio (independent test) | `ELEVENLABS_API_KEY` |
| Baseline (report only) | Gemini Live API, end-to-end speech-to-speech | n/a | `GEMINI_API_KEY` |

From this server the expected hosted TTFAB is ≈ 0.9–1.3 s. It will miss 500 ms. Say so in the report.

ElevenLabs is chosen because one key covers ASR and TTS, its API edge is 30 ms from the server, and independent tests rank it fastest. Deepgram's endpoint is about 295 ms away from here. Cartesia (Ink-2 + Sonic) is the second choice.

**Alternatives to A/B in Phase 3** (to show the latency and accuracy trade-off in the report):
- VLM:
  - Qwen3-VL-4B-Instruct (faster, ~9 GB)
  - Gemma 4 E4B (Apache-2.0 since April 2026)
  - Qwen3.5-9B (Apache-2.0). It uses hybrid linear attention, so check that its kernels run on ROCm, and turn thinking off.
- ASR:
  - Nemotron streaming 0.6B (true cache-aware streaming; NVIDIA Open Model License)
  - Parakeet ONNX on CPU via `onnx-asr` (a path that needs no GPU)
- TTS:
  - Qwen3-TTS-12Hz-0.6B (Apache-2.0). Qwen reports ~97 ms first packet; it needs vLLM-Omni for that speed.
  - Cartesia Sonic (hosted)

**Inference engine on this server (Phase 0 findings, 2026-12-13).**
- Current vLLM ROCm wheels are built for ROCm 10.1 and Python 3.14, but our kernel driver is amdgpu 6.8.5 (ROCm 6.2 era). The ROCm 10.1 user space shipped in the wheels **works on this driver**, with two fixes:
  1. **Install the gfx942 device packages.** The generic torch wheel has no MI300X kernels and fails with `hipErrorInvalidKernelFile`. The vLLM wheel requires device packages for all nine AMD architectures, 40+ GB. `scripts/install_vllm_rocm.sh` installs vLLM with `--no-deps`, plus its dependency list filtered to gfx942, which comes to about 17 GB.
  2. **Pass `enable_extensible_kv_cache=False`.** vLLM probes GPU virtual-memory mapping (`hipMemSetAccess`), and on this driver the probe hangs forever in an ioctl. Python fault-handler stacks located it in `vllm/utils/vmm_driver.py`. Classic profiling-based KV cache sizing works.
- Measured on one MI300X (`scripts/smoke_vllm.py`, vLLM 0.35.0, torch 2.13.0+rocm10.1.0, offline API):

  | | |
  |---|---|
  | Model | Qwen3-VL-2B-Instruct |
  | Prompt | 240 tokens: one 448 px image plus system prompt and question |
  | TTFT, new image | p50 41 ms |
  | TTFT, repeated image (encoder cached) | p50 19 ms |
  | Decode | ~318 tok/s |
  | Answer | correct |
  | Startup with compile | 63–102 s |

  Raw PyTorch: 632 TFLOPS bf16 GEMM, 6 µs kernel launch.
- Fallback if a future vLLM breaks: llama.cpp built against `/opt/rocm-6.2.4`, which matches the driver. cmake and hipBLAS/rocBLAS are present. It would sit behind the same OpenAI-compatible adapter.

**Portability.** Reviewers will most likely have NVIDIA GPUs or none. Everything above except the ROCm wheels also runs on CUDA (vLLM, NeMo, Kokoro). The hosted path needs no GPU.

**Chosen (as built, Phase 3):** VAD Silero v6.3 (ONNX, CPU) | ASR Parakeet-TDT-0.6B-v2 int8 ONNX via onnx-asr on CPU (16 threads, ~110–180 ms per question; NeMo for the GPU would add a heavy install for little gain since ASR runs during the end-of-speech wait) | VLM Qwen3-VL-2B or -8B-Instruct via vLLM 0.35 (`.venv-vllm`) on a Unix socket | TTS Kokoro-82M: on the GPU in `scripts/speech_worker.py` (PyTorch, vendored model code) when it runs, else ONNX on CPU (~180–350 ms per first clause, measured) | G2P misaki without the GPL espeak fallback | GPU: one MI300X allocated by Slurm, shared by vLLM and the speech worker (`make stack`).

## 9. Benchmarks and metrics (results in `results/*.json`; raw logs in `results/raw/`)

- **TTFAB:** p50/p90/p95/p99, mean, stdev over ≥ 30 runs per configuration, with per-stage stacked bars (VAD wait, ASR final, VLM TTFT, first clause, TTS first chunk, transport).
- **Barge-in:** cancellation time distribution, false barge-in rate, history truncation correctness.
- **VAD:** frame-level precision, recall and F1 against labeled segments, plus end-of-speech detection delay.
- **Visual:** frames in / kept / sent, tokens per turn, accuracy for each strategy.
- **Transport:** reconnect test (kill the socket mid-turn), dropped frames, queue depth over time.
- **System:** GPU memory and utilization during runs, CPU load.
- Each run records git commit, config, hardware and RTT, so the results can be reproduced.

## 10. Repository layout

```
server/
  app.py  __main__.py  config.py    FastAPI app (static client, /ws, /healthz), settings from .env
  events.py                         typed events + per-session bus (bounded queues, drop oldest)
  transport/protocol.py  ws.py      13-byte binary header; auth, session resume, stall watchdog
  core/session.py                   session: bus, stages, outbound queue, audio timeline; model loading
  core/orchestrator.py              turns: speculative start, commit, barge-in, echo guard, history, metrics
  ingest/vad.py  recorder.py  frames.py   Silero VAD + segmenter; record mode; frame gate + keyframes + selection
  inference/asr.py  vlm.py  tts.py  chunker.py   adapters (local + fake; OpenAI-compatible VLM), clause chunker
  metrics/timing.py                 JSONL sink with git commit and host
client/  index.html  app.js  style.css  worklets/{capture,playback}.js
bench/   replay_client.py  transport_test.py  vad_eval.py  visual_set.py  visual_eval.py  turn_eval.py
scripts/ env.sh  fetch_assets.py  serve_vlm.sh  speech_worker.py  run_stack.sh  vlm_answer.py  slurm/*.sbatch  ...
vendor/kokoro_model/                Kokoro network code (Apache-2.0), used by the GPU speech worker
docker/Dockerfile  docker-compose.yml  docker/compose.rocm.yml
tests/   unit and WebSocket tests (fake models; real Silero VAD)
results/ benchmark summaries (*.json); raw logs and per-session JSONL in results/raw/ (gitignored)
data/    recorded clips and generated eval sets (gitignored)
```
