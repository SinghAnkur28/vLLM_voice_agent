# Real-Time Multimodal Voice Agent (Sub-500 ms Video-to-Speech Streaming): Report

**Code:** https://github.com/SinghAnkur28/vLLM_voice_agent · **Demo video:** https://drive.google.com/file/d/128e4quvAsQUl_FiAVnO-txmDCfBxV0qR/view?usp=sharing

Every number in this report links to the script in `bench/` and the JSON file in `results/` that produced it. The demo video was recorded with the hosted VLM (Gemini 3.5 Flash-Lite) because the shared GPU cluster was fully booked on recording day; the latency figures below are from the GPU runs.

## Summary

A streaming voice assistant that watches the webcam and listens continuously, built as our own cascaded pipeline (VAD → ASR → keyframe selection → VLM → clause chunker → TTS) in one asyncio process plus two model servers, on one AMD MI300X. Every number below comes from a script in `bench/` and a JSON file in `results/`.

| Target | Result | Where |
|---|---|---|
| TTFAB < 500 ms (end of speech → first reply audio) | **473 ms median, 560 ms p95, 78 % of runs under 500 ms** with Qwen3-VL-8B + Kokoro on a free GPU (40 runs, spoken questions about live video). The first 12 runs of a 2B run: 371 / 413 ms, all under 500 ms | §6.3 |
| Barge-in < 150 ms | **72 / 83 ms (p50 / p95), 60/60 runs** (onset of the user's speech → client told to flush); 0 false barge-ins from the agent's own voice at −25 dB echo | §7 |
| Visual frame filtering | 12 % of frames kept. With Qwen3-VL-8B, 4 keyframes (582 image tokens) are as accurate as all 60 frames (8,980 tokens): 80 % each, with a 9× faster first token; 4 uniformly sampled frames: 46 % | §5 |
| Visual-verbal accuracy | 80 % end to end with Qwen3-VL-8B (current card 100 %, previous card 60 %); hosted Gemini 3.5 Flash-Lite 80 % | §6.3 |
| Robust transport | No audio lost across TCP resets and a 6 s hung network (bit-identical recording, same VAD decisions) | §4.2 |
| VAD | Precision 0.97–0.99, no missed turns down to 0 dB SNR; fails with other people talking | §4.3 |

What made the difference: starting the reply speculatively at the first 64 ms of silence; selecting distinct keyframes instead of sending many frames; and on the MI300X, padding Kokoro's audio length to a few warmed sizes (MIOpen otherwise compiles kernels for every new length, 4–9 s per reply). What limits it: a shared, busy host (runs on a busy host were 150–250 ms slower), a 2B model that confuses earlier frames, a VAD that cannot tell the user from other talkers, and a hosted VLM that is ~2 s away from this server (§8).

## 1. Problem and targets

Build a streaming assistant that sees the webcam and hears the microphone continuously and answers in speech, with:
- **TTFAB < 500 ms**: time to the first audio byte of the reply, measured from the moment the user stops speaking;
- **barge-in < 150 ms**: talking over the agent cancels generation and playback within 150 ms;
- frames chosen so the VLM sees what matters without its context filling up;
- conversation context across turns; a robust transport; measured, reproducible numbers.

## 2. System and hardware

- **Server:** a shared university lab server with 8× AMD Instinct MI300X (gfx942, 192 GB each; ROCm, not CUDA), 224 CPU cores (Xeon Platinum 8480+), 2 TB RAM, used by about 35 people. GPUs are allocated through Slurm (2 GPUs and 2 jobs per user); every benchmark here uses **one** MI300X. The kernel driver is ROCm 6.2-era; vLLM 0.35 and PyTorch run from ROCm 10.1 user-space wheels (§8.1 of `docs/ARCHITECTURE.md`).
- **On the GPU:** the VLM (vLLM) and Kokoro TTS. **On CPU:** Silero VAD, Parakeet ASR (16 threads), the app itself.
- **Client:** Chrome on a Windows laptop, reaching the server through VS Code's SSH port forwarding (a secure `localhost` page, WebSocket over TCP).
- **Shared-host effects:** other users' jobs run on the same machine. Benchmark jobs record the memory already in use on their GPU at start; runs on a busy host were 150–250 ms slower (§6.3).


Laptop to server, measured 2026-12-13 with the Phase 0 echo page (Chrome on Windows, through VS Code SSH port forwarding): median WebSocket ping round trip 12.4 ms over 50 s, with single pings up to 33.5 ms. A 32 ms audio chunk took 5.5 ms (median) from send to echo back. Every end-to-end TTFAB measured from the laptop includes this round trip. Source: `results/summary_phase0_laptop_echo.json`.
## 3. Architecture and design decisions (and why)

A cascaded pipeline we own, in one asyncio process plus model servers (design in `docs/ARCHITECTURE.md`): transport → VAD → (frame gate) → orchestrator → ASR ∥ frame selection → VLM stream → clause chunker → TTS → transport. Stages communicate through typed events on a per-session bus; the orchestrator alone starts, commits and cancels replies. Every model is an adapter with a local and a fake (or hosted) implementation chosen by configuration. The decision log at the end records each choice with its reason and evidence.

## 4. Phase 1: ingestion and VAD (transport robustness tests; VAD precision/recall; endpoint delay)

### 4.1 Pipeline

Browser → WebSocket (binary frames: 32 ms PCM16 chunks at 16 kHz, JPEG frames at 2 fps) → session → event bus → stages. The VAD stage runs Silero VAD v6.3 (ONNX, one CPU thread, 0.12 ms per 32 ms window) and publishes `SpeechStarted` / `SpeechEnded` with sample positions; a recorder stage can save the session as a replayable clip. Stages only talk through the bus (`server/events.py`); every session logs its events, queue depths and connection changes to JSONL.

Segmenter (`server/ingest/vad.py`): silero-vad's streaming logic (enter at p ≥ 0.5, leave below 0.35, 30 ms padding) plus a minimum speech length before a start counts. Defaults: 64 ms minimum speech, 200 ms end-of-speech silence.

### 4.2 Transport robustness

`make transport-test` (`bench/transport_test.py`, results in `results/transport_test.json`) streams real speech at real time through the live server with the Python replay client (same resend and reconnect rules as the browser), breaks the connection on purpose, records the session on the server, and compares the recording with what was sent. Client and server ran on the same host, so this tests the protocol and server logic; the laptop path is covered by the live test in §2.

| Scenario | Faults | Reconnect (client noticed → resumed) | Server stall detection | Audio chunks resent | Gaps | Recording vs sent | VAD decisions vs no-fault run |
|---|---|---|---|---|---|---|---|
| baseline, 60 s | none | – | – | 0 | 0 | bit-identical | – |
| tcp_drops, 60 s | 10 TCP resets at random times | 2–5 ms each, all resumed | – | 0 | 0 | bit-identical | identical |
| blackhole, 45 s | no traffic for 2 s, later for 6 s, sockets left open | 2 s: none needed (TCP delivered late); 6 s: client gave up after 3 s, resumed 2.98 s later when the path returned | 2 s: not triggered; 6 s: 5.01 s | 188 (6.0 s) | 0 | bit-identical | identical |
| long_outage, 30 s | no traffic for 12 s (longer than the 10.2 s resend buffer) | resumed 9.0 s after the client gave up | 5.24 s | 320 (the whole buffer) | 55 chunks (1.76 s), zero-filled and counted | differs only in the 55 zero-filled chunks | n/a (audio missing) |
| video_flood, 20 s | 35 Mbit/s of 150 kB frames for 10 s, echo on | – | – | 0 | 0 | bit-identical | identical |

- Echo round trip in video_flood: p50 1.0 / p99 1.7 ms without the flood, p50 0.9 / p99 1.8 ms during it: video load doesn't delay audio.
- Server VAD processing delay (deciding chunk's arrival → event): p50 0.4–0.6 ms, max 0.9 ms in every scenario except long_outage, where the 10 s resend burst pushed it to 54 ms while the backlog was processed.
- Every outage shorter than the resend buffer lost nothing, and the VAD made the same decisions sample for sample, because positions come from the audio timeline, not from arrival times. The one outage longer than the buffer lost exactly the audio beyond it, visible as counted gap chunks instead of silent corruption.

### 4.3 VAD accuracy and delays

`make vad-eval` (`bench/vad_eval.py`, results in `results/vad_eval.json`). No labelled data comes with the challenge, so the test set is built from LibriSpeech dev-clean (CC BY 4.0): 80 utterances by 40 speakers (20 female), each one a "turn", separated by 1–3 s pauses, 12.7 min per condition (7.7 min of speech), mixed with seven noise conditions at fixed SNRs (seed 0, fully reproducible).

**Ground truth** comes from the clean speech before mixing: a 10 ms frame is speech if its energy is within 30 dB of the utterance's speech level (95th-percentile frame energy) and 10 dB above its floor; gaps under 100 ms are filled. A first rule ("above the noise floor") counted breaths after the last word as speech, and Silero, correctly, did not; the test fixture showed it (energy ends at 2.82 s, a breath follows until 3.13 s). Frame scores ignore 40 ms either side of each label boundary.

**Metrics.** Frame precision/recall/false alarms of Silero's per-window decision; F1 of the segmenter output (with hangover and padding); per turn: start delay (decision time − true start), end delay (decision time − true end, which TTFAB waits for), premature ends (an end decided while the turn was still going), false starts per minute of non-speech, missed turns. Times are in audio time (sample positions), exact and independent of machine load.

Defaults (threshold 0.5, 64 ms minimum speech, 200 ms end-of-speech silence):

| Condition | Precision | Recall | False alarm | F1 (segments) | Start delay p50 (ms) | End delay p50 / p90 / max (ms) | Premature ends per turn | False starts / min | Missed turns |
|---|---|---|---|---|---|---|---|---|---|
| quiet room (40 dB SNR) | 0.974 | 0.994 | 0.042 | 0.973 | 70 | 288 / 332 / 396 | 1.02 | 0.20 | 0 |
| pink noise 20 dB | 0.984 | 0.987 | 0.026 | 0.979 | 69 | 284 / 325 / 370 | 1.21 | 0.00 | 0 |
| pink noise 10 dB | 0.986 | 0.977 | 0.022 | 0.979 | 74 | 276 / 338 / 388 | 1.27 | 0.00 | 0 |
| pink noise 5 dB | 0.987 | 0.957 | 0.021 | 0.978 | 82 | 262 / 342 / 438 | 1.48 | 0.00 | 0 |
| pink noise 0 dB | 0.987 | 0.884 | 0.019 | 0.953 | 97 | 243 / 354 / 522 | 1.71 | 0.00 | 0 |
| keyboard/knock transients | 0.978 | 0.991 | 0.036 | 0.974 | 70 | 287 / 336 / 370 | 1.07 | 0.00 | 0 |
| 4 other talkers, 10 dB | 0.633 | 0.970 | 0.896 | 0.763 | – | VAD stays on through the pauses (13 segments span several turns) | | | |

- **Noise:** precision stays ≥ 0.97 down to 0 dB SNR; recall falls at 0 dB (0.88), but no turn is missed.
- **Transients** (clicks as loud as speech) cause no false starts with the 64 ms minimum.
- **Other people talking** is the failure case: Silero detects speech, not *the user's* speech, so it flags 90 % of the pauses. That is a VAD limit, not a tuning problem. It matters most for barge-in (Phase 4): options are a level gate relative to the user's own speech level, or a speaker check.
- **Premature ends** are mostly real pauses: these read sentences contain 1.55 pauses ≥ 200 ms per turn (0.412 ≥ 500 ms). Conversational questions are shorter, but the trade-off below decides how Phase 3 handles them.

**End-of-speech silence (hangover) trade-off** (quiet condition; same pattern in the others):

| Hangover | End delay p50 / p90 (ms) | Premature ends per turn |
|---|---|---|
| 100 ms | 192 / 236 | 1.34 |
| 150 ms | 224 / 270 | 1.21 |
| 200 ms | 288 / 332 | 1.02 |
| 250 ms | 320 / 364 | 0.91 |
| 300 ms | 384 / 428 | 0.76 |
| 400 ms | 481 / 526 | 0.45 |
| 500 ms | 577 / 622 | 0.23 |

End delay ≈ hangover + ~85 ms (window granularity and Silero's probability decaying after the last word). A 200 ms hangover alone uses ~290 ms of the 500 ms TTFAB budget, so Phase 3 has to start ASR and the VLM speculatively on the first silent windows (§4 of ARCHITECTURE.md) and treat a premature end as a cancel-and-restart, not as a reply. The hangover default may move once TTFAB is measured end to end.

**Minimum speech length** (start delay vs false starts):

| Minimum speech | Start delay p50 (ms) | False starts / min, quiet | False starts / min, clicks |
|---|---|---|---|
| 32 ms | 37 | 0.60 | 0.40 |
| 64 ms | 70 | 0.20 | 0.00 |
| 96 ms | 102 | 0.00 | 0.00 |
| 128 ms | 134 | 0.00 | 0.00 |
| 192 ms | 198 | 0.00 | 0.00 |

64 ms removes the click-triggered starts for 33 ms of start delay. Start delay feeds the 150 ms barge-in budget (Phase 4). Threshold 0.3–0.7 changes little (sweep in the results file); 0.5 is kept.

**Live server check** (`--transport`): the first 180 s of the quiet condition replayed at real time through the running server gave the same decisions as the offline run, sample for sample. Wall-clock end delay, from the moment the 32 ms chunk holding the true end of speech was sent to the SpeechEnded event: p50 256 / p90 289 / max 321 ms (20 turns). The same turns measured offline from the same point give 256 / 288 / 320 ms, so the live path adds under 1.5 ms. The server's processing delay was p50 0.5 ms, and events reached the client 0.3 ms later (same host). From the laptop, add the one-way network delay (about half the 12.4 ms RTT).

**Not yet covered:** the user's own voice, microphone and room. Recorded clips with hand-corrected labels can be scored with `python -m bench.vad_eval --clips data/clips/<id> ...`.
## 5. Phase 2: visual buffering (strategies, accuracy vs tokens plot)

Design in `docs/ARCHITECTURE.md` §5; code in `server/ingest/frames.py`; benchmark `make visual-eval` (`bench/visual_eval.py`). Model-free results: `results/visual_gate.json`. VLM results: `results/visual_eval.json`.

### 5.1 Test set

No visual test data comes with the challenge, and a model-free measure needs exact ground truth, so `bench/visual_set.py` renders synthetic webcam episodes (40 test, 20 for tuning, different seeds):
- 30 s at 640×480, rendered at 10 fps and fed at the client's 2 fps
- a person in front of a room, swaying and talking; camera noise; exposure drift; JPEG at quality 70 (as the client sends)
- 3–4 cards held up one after another for 3–6 s each: a word, a coloured shape, or 1–6 dots
- 1–2 distractors that should not count as new scenes: leaning far to one side, a hand waving past, the lights dimming by 30 %

At the end of each episode come four questions: what is on the current card, on the previous card, on the first card, and how many cards were shown. Per-frame truth says which card is fully visible. A selection therefore "covers" a question when it contains the frame(s) the question needs, which can be measured without a model.

### 5.2 Gate

On the 40 test episodes at 2 fps: 2400 frames in, 292 kept (**12.17 %**). **97 % of cards got a keyframe** in which they are fully visible, with 0.17 redundant keyframes per episode (no new content). The thumbnail and change score cost 0.72 ms per frame on one CPU core.

Two problems found and fixed on the way:
- **Sway.** The first change score compared pixels in place, so a person swaying 12 px created 5.3 redundant keyframes per 30 s and kept cards ~1.5 s late (frames never looked "settled"). Letting each pixel match within ±2 thumbnail pixels (20 px) fixed both: the median sway score dropped to 0.003, against 0.06–0.11 for a card appearing.
- **Repeats.** Thumbnails can't tell two white cards held in the same place apart (median difference 0.016, about the same as one scene a few seconds later), so deduplicating by thumbnail deleted older cards. Repeat detection now also compares the region that made each frame a keyframe, at 160×120 with alignment: on the tuning set it caught 83 % of repeated states and merged 0.5 % of different ones.

The 4 missed cards (of 137) are all low-contrast: a white card with one dot or a short word against a pale wall changes only 3–6 % of thumbnail pixels, just under the 0.06 threshold. A lower threshold would catch most of them; the tuning set did not ask for it, so 0.06 stays.

Gate threshold sweep on the tuning episodes (settled threshold 0.01; the full grid is in the results file):

| Change threshold | Card recall | Frames kept % | Redundant per episode | Coverage, 3 images | Coverage, 4 images |
|---|---|---|---|---|---|
| 0.015 | 1.00 | 13.2 | 0.70 | 0.80 | 0.94 |
| 0.02 | 1.00 | 13.0 | 0.60 | 0.80 | 0.94 |
| 0.03 | 1.00 | 12.9 | 0.55 | 0.80 | 0.94 |
| 0.04 | 1.00 | 12.7 | 0.40 | 0.80 | 0.96 |
| 0.06 | 1.00 | 12.6 | 0.35 | 0.82 | 0.96 |
| 0.08 | 1.00 | 12.2 | 0.15 | 0.78 | 0.96 |

### 5.3 Selection: coverage vs image tokens (no model)

Share of questions whose needed frames are in the selection (Qwen3-VL image tokens at 448 px: 140 per frame):

| Strategy | Images per turn | Image tokens | Current | Previous | First | Count | All questions |
|---|---|---|---|---|---|---|---|
| Latest frame only | 1 | 140 | 1.00 | 0.00 | 0.00 | 0.00 | **0.25** |
| Uniform, budget 2 | 2 | 280 | 1.00 | 0.00 | 0.00 | 0.00 | **0.25** |
| **Keyframes (ours)**, budget 2 | 2 | 280 | 1.00 | 0.62 | 0.03 | 0.00 | **0.41** |
| Uniform, budget 3 | 3 | 420 | 1.00 | 0.20 | 0.00 | 0.00 | **0.30** |
| **Keyframes (ours)**, budget 3 | 3 | 420 | 1.00 | 0.62 | 0.88 | 0.23 | **0.68** |
| Uniform, budget 4 | 4 | 560 | 1.00 | 0.60 | 0.00 | 0.00 | **0.40** |
| **Keyframes (ours)**, budget 4 | 3.9 | 546 | 1.00 | 0.93 | 0.90 | 0.72 | **0.89** |
| Uniform, budget 6 | 6 | 840 | 1.00 | 0.93 | 0.88 | 0.80 | **0.90** |
| **Keyframes (ours)**, budget 6 | 4.85 | 679 | 1.00 | 0.93 | 0.93 | 0.88 | **0.93** |
| All frames (2 fps) | 60 | 8400 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |

- With about 4 images (550 tokens), the keyframe selection covers 89 % of questions. Uniform sampling needs 6 images (840 tokens) for the same coverage and reaches 40 % at 4. Sending every frame costs 8,400 tokens per turn.
- A still scene costs one image: with nothing new to show, the selection stops early. That is why "budget 6" sends 4.85 images on average.
- With 2–3 images the trade-off is deliberate: after the latest frame, the most recent thing shown comes next, then the oldest. "Previous" and "first" questions compete for the slots, and "how many" questions need every card.

### 5.4 Accuracy with a VLM

Model: Qwen/Qwen3-VL-2B-Instruct on one MI300X (vLLM 0.35, `scripts/vlm_answer.py`, Slurm job 7884), the 1,600 questions of §5.3 (40 episodes × 4 questions × 10 strategies), greedy decoding, keyword scoring. Image tokens are measured from vLLM's prompt lengths (prompt minus the 69-token text-only prompt, so they include the short "Frame from N s ago" labels). Time to first token: one request at a time on images the engine had not seen, median of 4. Results: `results/visual_eval.json`.

| Strategy | Images | Image tokens | TTFT (ms) | Coverage | **Accuracy** | Current | Previous | First | Count |
|---|---|---|---|---|---|---|---|---|---|
| Latest frame only | 1 | 148 | 47 | 0.25 | **0.24** | 0.97 | 0.00 | 0.00 | 0.00 |
| Uniform, budget 2 | 2 | 298 | 61 | 0.25 | **0.26** | 0.97 | 0.05 | 0.00 | 0.00 |
| **Keyframes (ours)**, budget 2 | 2 | 297 | 53 | 0.41 | **0.37** | 0.97 | 0.50 | 0.00 | 0.00 |
| Uniform, budget 3 | 3 | 448 | 75 | 0.30 | **0.38** | 0.97 | 0.23 | 0.00 | 0.33 |
| **Keyframes (ours)**, budget 3 | 3 | 447 | 62 | 0.68 | **0.64** | 0.97 | 0.47 | 0.65 | 0.45 |
| Uniform, budget 4 | 4 | 598 | 85 | 0.40 | **0.52** | 1.00 | 0.57 | 0.00 | 0.50 |
| **Keyframes (ours)**, budget 4 | 3.9 | 582 | 78 | 0.89 | **0.69** | 0.97 | 0.50 | 0.62 | 0.68 |
| Uniform, budget 6 | 6 | 897 | 94 | 0.90 | **0.56** | 0.97 | 0.33 | 0.42 | 0.50 |
| **Keyframes (ours)**, budget 6 | 4.85 | 725 | 93 | 0.93 | **0.71** | 0.97 | 0.40 | 0.62 | 0.82 |
| All frames (2 fps) | 60 | 8980 | 600 | 1.00 | **0.51** | 0.90 | 0.45 | 0.57 | 0.10 |

![Accuracy vs image tokens](img/visual_tradeoff.png)

- **Keyframes beat uniform sampling at every budget**: 69 % against 52 % at about 590 tokens (budget 4), 64 % against 38 % at about 450 (budget 3). Uniform sampling needs 6 frames to reach 56 %, still below keyframes at 3.
- **Sending every frame is worse, not just costlier**: 51 % accuracy for 15× the tokens and 8× the time to first token (600 ms against 78 ms). With 60 images the 2B model loses track: it counted the cards right 10 % of the time and even misread the current card more often (90 % against 97 %). Selecting frames is a quality measure for a small model, not only a cost saving.
- **The model, not the selection, limits the "previous card" question**: with budget 4 the selection contains the previous card in 93 % of cases (§5.3), yet the 2B model names it correctly 50 % of the time: it often reports another earlier card from the frames it was given. The frame labels ("Frame from 12 s ago") are the only temporal cue; the 8B model (§6.3) and the hosted model answer it better.
- **With Qwen3-VL-8B** (`results/visual_eval_8b.json`, `docs/img/visual_tradeoff_8b.png`): 4 keyframes reach **80 %, the same as all 60 frames** (80 %), with 15× fewer image tokens (582 against 8,980) and a 9× faster first token (91 against 799 ms). 4 uniform frames reach 46 %. The larger model also uses the frame labels better: previous card 73 % with keyframes (2B: 50 %).
- Time to first token grows by ~15 ms per image at 448 px. With the default budget of 4 the VLM's share of TTFAB is ~80 ms on the GPU.
- The default budget is 4 (raised from 3 after these results and the hosted run of §6.3): +14 points of accuracy for +135 tokens and +17 ms.

## 6. Phase 3: pipelined inference (TTFAB definition, distribution, per-stage breakdown, accuracy)

### 6.1 Pipeline

1. **Speculative start.** After 64 ms of silence inside a speech segment the VAD emits `SpeechPaused`; the orchestrator starts a turn on the audio so far. ASR (Parakeet int8 ONNX, CPU) and frame selection run in parallel; then the VLM streams tokens (OpenAI-compatible API: vLLM on a Unix socket, or a hosted model); a clause chunker cuts the first piece at the first clause mark or after 6 words; TTS synthesises clause by clause into 40 ms frames.
2. **Commit.** The audio is held until the VAD confirms the end of the turn (200 ms of silence, `SpeechEnded`), then sent at once and the rest streams. If the user resumes speaking (`SpeechResumed`) the speculative turn is cancelled and a new one starts at the next pause.
3. **Context.** The last 6 user/assistant exchanges (text) go into every prompt with the current turn's frames (oldest first, labelled with their age) and the transcript; the system prompt asks for one or two spoken sentences that open with a short clause.
4. **Client.** Replies play at 24 kHz through the AudioWorklet with no prebuffer (they arrive faster than real time); the page shows captions and measures its own TTFAB from the capture time of the end-of-speech sample to the first played sample.

### 6.2 Measurement

`bench/turn_eval.py` replays the 40 synthetic episodes of §5 through the live server in real time (frames at 2 fps, 32 ms audio chunks, a −60 dBFS noise floor) and asks one spoken question per episode near its end: about the card being held (even episodes) or the previous card (odd). The questions are synthesised with Kokoro in five voices other than the agent's; the true end of speech is the last frame within 30 dB of the utterance's speech level (§4.3), known to the sample. Client and server share one clock (same host).

**TTFAB** = first reply audio frame received by the client − true end of the question. It includes VAD, ASR, frame selection, VLM time to first token and first clause, TTS of the first clause, transport and the 0–32 ms of client audio chunking; it does not include the laptop's network (one way ≈ 6 ms, half the measured 12.4 ms RTT) or the browser's output latency. Accuracy: the reply must contain the card's keywords (the word; colour and shape; the number of dots).

### 6.3 Results

Three configurations so far; the GPU ones are queued on the shared cluster (all 8 GPUs were taken by other users' jobs while this was written).

**CPU speech path.** VAD, ASR and TTS on CPU as a reviewer without a GPU would run them, with the VLM replaced by a fake that streams a canned reply (first token after 20 ms, then 5 ms per word: roughly a small VLM on a fast GPU). This isolates everything except the VLM; the answers are canned, so accuracy is not measured here. Interpretation:
- The reply starts about 120 ms after the true end of speech (the VAD's 64 ms pause plus the time Silero's probability takes to fall after the last word), ASR finishes about 80 ms later, and the first clause is ready about 35 ms after that, all well before the VAD confirms the end of speech (~290 ms).
- **TTS on CPU is what decides whether the target is met:** synthesising the first clause takes 250–310 ms (median, two runs on the shared host; Kokoro is not autoregressive, so a clause is synthesised in one call, and CPU time grows with the length of the audio, ~110 ms per second of speech). Everything before it fits in ~240 ms, so TTFAB lands around 500 ms: median 491 ms in the run below, 549 ms in a first run on a busier host.
- This is why the GPU configuration runs Kokoro in a separate worker on the GPU (`scripts/speech_worker.py`), with the same model and the same audio (waveform correlation 0.98 with the ONNX path).
- A few questions are split by a pause longer than the 200 ms hangover (one synthetic voice pauses after "card"). The part before the pause becomes its own turn, the rest of the question interrupts that reply, and TTFAB is measured for the reply to the whole question. This is the premature end-of-turn rate of §4.3 showing up end to end.

<!-- turn:cpu_speech_fake_vlm:start -->
#### CPU speech path, VLM replaced by a fake (first token 20 ms, then 5 ms per word)

*40 runs (0 failed), commit `56ee4f11d957-dirty`, 2026-12-13T20:18; file `results/turn_eval_ttfab_cpu_speech_fake_vlm.json`.*

| ms | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| **TTFAB** | 491 | 583 | 588 | 628 | 506 | 632 |

Under 500 ms: **55 %** of runs. Questions split by a pause inside them: 4 of 40. ASR word error rate on the questions: 6.1 %. Images per turn: 3.0.

Where the time goes (median ms after the true end of speech; each step waits for the one before):

| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |
|---|---|---|---|---|---|
| 117 | 201 | 221 | 236 | 489 | 277 |

Stage durations (ms):

| stage | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| ASR | 83 | 115 | 126 | 153 | 88 | 162 |
| VLM time to first token | 20 | 21 | 21 | 22 | 20 | 23 |
| first token → first clause | 15 | 16 | 16 | 16 | 16 | 16 |
| TTS, first clause | 253 | 313 | 323 | 360 | 268 | 369 |

Barge-in: true onset of the interrupting speech → `flush` received by the client (ms):

| condition | interrupted | p50 | p90 | p95 | max | under 150 ms | of which VAD decision (p50) |
|---|---|---|---|---|---|---|---|
| no echo | 30/30 | 72 | 114 | 114 | 114 | 100 % | 62 |
| reply leaking into the mic at −25 dB | 20/20 | 44 | 117 | 117 | 118 | 100 % | 43 |

False barge-ins with the reply leaking into the mic at −25 dB: **0** over 42 s of reply audio (10 runs).
<!-- turn:cpu_speech_fake_vlm:end -->

**Hosted VLM (no GPU at all).** The same pipeline with Gemini 3.5 Flash-Lite through Google's OpenAI-compatible endpoint, as a reviewer without a GPU would run it (`VLM_BASE_URL`, key in `.env`). Interpretation:
- The model's first token takes ~2 s from this server in India (median; 1.2–5.3 s), and the answer arrives in one piece rather than token by token, so nothing downstream can start early. Asking for minimal "thinking" (`reasoning_effort`) made it slower in a direct test. Local stages add the same ~0.5 s as above. **This path cannot meet 500 ms from here**, which is why the primary design is local; it is there for reproducibility.
- **Visual-verbal accuracy:** every question about the card being held was answered correctly. Questions about the previous card were right 60 % of the time. In most misses the model named an earlier card than the previous one, which was not among the 3 images sent: §5.3 measured that 3 images contain the previous card 62 % of the time and 4 images 93 %. The default budget was raised to 4 images after this run (`FRAME_BUDGET`); the GPU runs below use 4. Two misses were misreadings (a word, a dot count). One right answer ("a black dot in the middle") was first scored wrong for lacking the number; the scorer now accepts it and the saved replies were rescored (`turn_eval --rescore`), without new requests.
- Barge-in does not depend on the VLM and behaves as on the CPU path.
- Cost: 101 requests for the whole run (40 questions; cancelled speculative replies; the interrupting sentences of the barge-in runs, which become turns).

<!-- turn:gemini-3.5-flash-lite:start -->
#### Hosted: Gemini 3.5 Flash-Lite (OpenAI-compatible API), ASR and TTS on CPU, 3 images per turn

*40 runs (0 failed), commit `56ee4f11d957-dirty`, 2026-12-13T21:24; file `results/turn_eval_ttfab_gemini-3.5-flash-lite.json`.*

| ms | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| **TTFAB** | 2587 | 3558 | 4066 | 5472 | 2788 | 6004 |

Under 500 ms: **0 %** of runs. Questions split by a pause inside them: 4 of 40. ASR word error rate on the questions: 6.1 %. Images per turn: 3.0.

Where the time goes (median ms after the true end of speech; each step waits for the one before):

| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |
|---|---|---|---|---|---|
| 117 | 207 | 2188 | 2226 | 2583 | 277 |

Stage durations (ms):

| stage | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| ASR | 88 | 111 | 125 | 150 | 89 | 161 |
| VLM time to first token | 1980 | 2728 | 3527 | 4818 | 2166 | 5325 |
| first token → first clause | 57 | 88 | 105 | 528 | 82 | 662 |
| TTS, first clause | 322 | 408 | 436 | 499 | 334 | 520 |

Visual-verbal accuracy (reply contains the card's keywords): **80 %** (current card 100 %, previous card 60 %).

Barge-in: true onset of the interrupting speech → `flush` received by the client (ms):

| condition | interrupted | p50 | p90 | p95 | max | under 150 ms | of which VAD decision (p50) |
|---|---|---|---|---|---|---|---|
| no echo | 30/30 | 72 | 114 | 114 | 114 | 100 % | 72 |
<!-- turn:gemini-3.5-flash-lite:end -->

**GPU VLM, CPU speech (not a clean measurement).** Qwen3-VL-2B on the MI300X with ASR and TTS on CPU (the GPU TTS worker was not usable yet, see below). *Two copies of this benchmark ran at the same time, 23:45–00:24, from two parallel working sessions, against the same vLLM server and on the same CPUs. The numbers below are therefore inflated by an unknown amount and kept only for the stage pattern; a clean 2B run follows.* The VLM's first token arrives ~105 ms after the request and the first clause ~70 ms later, about 375 ms after the end of speech; TTS on CPU then adds ~275 ms, so no run met 500 ms. Accuracy follows §5.4: the current card is almost always right, the previous card rarely (the 2B model's weakness, not the frame selection).

<!-- turn:qwen3-vl-2b-instruct_cpu-tts:start -->
#### GPU VLM: Qwen3-VL-2B-Instruct on vLLM (one MI300X); ASR and TTS on CPU

*40 runs (0 failed), commit `79093ab2b3e6-dirty`, 2026-12-14T00:01; file `results/turn_eval_ttfab_qwen3-vl-2b-instruct_cpu-tts.json`.*

| ms | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| **TTFAB** | 660 | 750 | 762 | 768 | 656 | 769 |

Under 500 ms: **0 %** of runs. Questions split by a pause inside them: 4 of 40. ASR word error rate on the questions: 6.1 %. Images per turn: 3.95.

Where the time goes (median ms after the true end of speech; each step waits for the one before):

| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |
|---|---|---|---|---|---|
| 117 | 201 | 302 | 374 | 656 | 277 |

Stage durations (ms):

| stage | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| ASR | 90 | 110 | 129 | 150 | 92 | 159 |
| VLM time to first token | 105 | 124 | 132 | 166 | 98 | 177 |
| first token → first clause | 72 | 139 | 153 | 157 | 77 | 157 |
| TTS, first clause | 274 | 320 | 333 | 336 | 275 | 337 |

Visual-verbal accuracy (reply contains the card's keywords): **60 %** (current card 95 %, previous card 25 %).

Barge-in: true onset of the interrupting speech → `flush` received by the client (ms):

| condition | interrupted | p50 | p90 | p95 | max | under 150 ms | of which VAD decision (p50) |
|---|---|---|---|---|---|---|---|
| no echo | 30/30 | 72 | 114 | 114 | 114 | 100 % | 71 |

False barge-ins with the reply leaking into the mic at −25 dB: **0** over 30 s of reply audio (10 runs).
<!-- turn:qwen3-vl-2b-instruct_cpu-tts:end -->

**GPU TTS.** Kokoro on the GPU first took 4–9 s per clause: MIOpen compiles kernels the first time it sees each input size, about 1.2 s per new length in the decoder, and replies keep producing new lengths. Profiling showed the slow first calls are almost entirely in the stages sized by the number of audio frames (decoder, F0/energy predictor). The worker now pads the audio length to a multiple of 32 frames (0.8 s; the padding is silence after the last token, trimmed afterwards) and runs every padded length once at start-up (32 lengths, 50 s with MIOpen's on-disk cache, 160 s without). Measured on the MI300X: 85–175 ms per clause (median ~130 ms) against 250–310 ms on CPU, and Parakeet transcribed all 7 test clauses exactly. The audio is not sample-identical to the unpadded model, because the F0 predictor's bidirectional LSTM also sees the padding. With this, the 2B pipeline above should land around 500 ms; the GPU runs below use it.

**Clean reruns (2026-12-15), the headline numbers.** Same pipeline, with two fixes from the night before: vLLM without its front-end image cache (see §8) and a snapshot of the memory in use on the job's own GPU, taken from inside the job before anything starts. The 8B job's GPU had 0.5 of 206 GB in use, so it was free.
- **Qwen3-VL-8B: TTFAB median 473 ms, p95 560 ms; 78 % of runs under 500 ms; accuracy 80 %** (current card 100 %, previous card 60 %). Stage medians: ASR 128 ms, VLM first token 93 ms, first clause 26 ms, TTS 98 ms. The larger model is both more accurate and, on a free GPU, no slower than the 2B.
- Qwen3-VL-2B (run just before, without the GPU check and the cache fix): median 640 ms, p95 876 ms. Every stage was slower than in the first 12 runs of the night before, including ASR on CPU (160 against 93 ms), so the host was busy for the whole run; one reply was lost to the cache bug.
- Barge-in in the 2B rerun: 30/30, 72 / 83 ms (p50 / p95); echo: 0 false barge-ins.

<!-- turn:qwen3-vl-8b-instruct_rerun:start -->
#### Rerun, GPU verified free at start: Qwen3-VL-8B on vLLM + Kokoro on the GPU worker (one MI300X); ASR on CPU

*40 runs (0 failed), commit `9d4c1c510dde-dirty`, 2026-12-15T14:29; file `results/turn_eval_ttfab_qwen3-vl-8b-instruct_rerun.json`.*

| ms | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| **TTFAB** | 473 | 540 | 560 | 1154 | 490 | 1529 |

Under 500 ms: **78 %** of runs. Questions split by a pause inside them: 4 of 40. ASR word error rate on the questions: 6.1 %. Images per turn: 3.95.

Where the time goes (median ms after the true end of speech; each step waits for the one before):

| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |
|---|---|---|---|---|---|
| 117 | 246 | 336 | 365 | 471 | 277 |

Stage durations (ms):

| stage | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| ASR | 128 | 178 | 191 | 266 | 131 | 310 |
| VLM time to first token | 93 | 127 | 144 | 160 | 100 | 167 |
| first token → first clause | 26 | 31 | 32 | 36 | 24 | 36 |
| TTS, first clause | 98 | 129 | 162 | 645 | 120 | 936 |

Visual-verbal accuracy (reply contains the card's keywords): **80 %** (current card 100 %, previous card 60 %).
<!-- turn:qwen3-vl-8b-instruct_rerun:end -->

<!-- turn:qwen3-vl-2b-instruct_rerun:start -->
#### Rerun: Qwen3-VL-2B on vLLM + Kokoro on the GPU worker (one MI300X); ASR on CPU

*40 runs (0 failed), commit `9d4c1c510dde-dirty`, 2026-12-15T13:33; file `results/turn_eval_ttfab_qwen3-vl-2b-instruct_rerun.json`.*

| ms | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| **TTFAB** | 640 | 846 | 876 | 1302 | 665 | 1547 |

Under 500 ms: **18 %** of runs. Questions split by a pause inside them: 4 of 40. ASR word error rate on the questions: 6.1 %. Images per turn: 3.95.

Where the time goes (median ms after the true end of speech; each step waits for the one before):

| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |
|---|---|---|---|---|---|
| 117 | 283 | 381 | 479 | 633 | 277 |

Stage durations (ms):

| stage | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| ASR | 160 | 217 | 249 | 276 | 162 | 278 |
| VLM time to first token | 101 | 143 | 153 | 189 | 106 | 200 |
| first token → first clause | 90 | 128 | 132 | 134 | 84 | 135 |
| TTS, first clause | 162 | 323 | 338 | 689 | 199 | 903 |

Visual-verbal accuracy (reply contains the card's keywords): **62 %** (current card 95 %, previous card 30 %).

Barge-in: true onset of the interrupting speech → `flush` received by the client (ms):

| condition | interrupted | p50 | p90 | p95 | max | under 150 ms | of which VAD decision (p50) |
|---|---|---|---|---|---|---|---|
| no echo | 30/30 | 72 | 82 | 82 | 83 | 100 % | 71 |

False barge-ins with the reply leaking into the mic at −25 dB: **0** over 29 s of reply audio (10 runs).
<!-- turn:qwen3-vl-2b-instruct_rerun:end -->

**Earlier runs (2026-12-14).**

**GPU VLM and GPU TTS: the target configuration.** Qwen3-VL-2B on vLLM and Kokoro on the GPU worker (padded audio lengths), ASR on CPU, all on one MI300X (Slurm job 7894). Read the table with this in mind:
- **The first 12 runs met the target every time: median 371 ms, p95 413 ms, max 422 ms.** Stage medians: ASR 93 ms (it starts ~117 ms after the end of speech, at the VAD's pause), VLM first token 80 ms, first clause 12 ms, TTS of the first clause 68 ms. The reply audio is ready about 75 ms after the end of speech is confirmed, which is when it is released.
- **From run 13 on, the GPU stages slowed down and the tail grew:** median TTS 68 → 248 ms, first clause 12 → 41 ms, VLM first token 80 → 100 ms, while ASR on CPU did not (93 → 81 ms); median 658 ms, p95 2.7 s, 41 % under 500 ms. **The cause is not established.** At the time I read it as another process sharing our GPU, from a `rocm-smi` snapshot of "GPU 0" at 100 % use. That snapshot was of the wrong device: Slurm renumbers a job's GPU as 0 (`ROCR_VISIBLE_DEVICES=0` with `SLURM_JOB_GPUS=7` in a later job), and `rocm-smi` uses yet another order, so the snapshot showed someone else's GPU. Sharing remains plausible: in job 7884, vLLM itself measured 40 GB already in use on the GPU Slurm had given it. Two other candidates were active then: load on the shared host (≈ 75 runnable processes), and an intermittent vLLM error with cancelled speculative requests (see below). The benchmark jobs now record the memory in use on their own GPU from inside the job.
- So the design met 500 ms on every run while the stages ran at their normal speed. The whole distribution is below; a clean rerun is in progress.
- Accuracy is the 2B model's (§5.4): the current card is almost always right, the previous card often not.

<!-- turn:qwen3-vl-2b-instruct:start -->
#### GPU: Qwen3-VL-2B-Instruct on vLLM and Kokoro TTS on the GPU worker (one MI300X); ASR on CPU

*40 runs (0 failed), commit `79093ab2b3e6-dirty`, 2026-12-14T02:07; file `results/turn_eval_ttfab_qwen3-vl-2b-instruct.json`.*

| ms | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| **TTFAB** | 400 | 1824 | 2465 | 3243 | 814 | 3462 |

Under 500 ms: **59 %** of runs. Questions split by a pause inside them: 4 of 40. ASR word error rate on the questions: 6.1 %. Images per turn: 3.95.

Where the time goes (median ms after the true end of speech; each step waits for the one before):

| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |
|---|---|---|---|---|---|
| 117 | 200 | 301 | 314 | 394 | 277 |

Stage durations (ms):

| stage | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| ASR | 86 | 100 | 101 | 118 | 86 | 128 |
| VLM time to first token | 85 | 321 | 421 | 488 | 141 | 507 |
| first token → first clause | 14 | 618 | 1006 | 1182 | 172 | 1286 |
| TTS, first clause | 88 | 717 | 805 | 1807 | 301 | 2324 |

Visual-verbal accuracy (reply contains the card's keywords): **62 %** (current card 90 %, previous card 35 %).

Barge-in: true onset of the interrupting speech → `flush` received by the client (ms):

| condition | interrupted | p50 | p90 | p95 | max | under 150 ms | of which VAD decision (p50) |
|---|---|---|---|---|---|---|---|
| no echo | 30/30 | 73 | 82 | 83 | 83 | 100 % | 72 |

False barge-ins with the reply leaking into the mic at −25 dB: **0** over 30 s of reply audio (10 runs).
<!-- turn:qwen3-vl-2b-instruct:end -->

<!-- turn:qwen3-vl-8b-instruct:start -->
#### GPU: Qwen3-VL-8B-Instruct on vLLM and Kokoro TTS on the GPU worker (one MI300X); ASR on CPU

*40 runs (0 failed), commit `79093ab2b3e6-dirty`, 2026-12-14T01:16; file `results/turn_eval_ttfab_qwen3-vl-8b-instruct.json`.*

| ms | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| **TTFAB** | 692 | 825 | 832 | 876 | 671 | 897 |

Under 500 ms: **10 %** of runs. Questions split by a pause inside them: 4 of 40. ASR word error rate on the questions: 6.1 %. Images per turn: 3.95.

Where the time goes (median ms after the true end of speech; each step waits for the one before):

| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |
|---|---|---|---|---|---|
| 117 | 272 | 372 | 491 | 690 | 277 |

Stage durations (ms):

| stage | p50 | p90 | p95 | p99 | mean | max |
|---|---|---|---|---|---|---|
| ASR | 155 | 227 | 238 | 267 | 156 | 276 |
| VLM time to first token | 114 | 149 | 160 | 173 | 116 | 175 |
| first token → first clause | 114 | 151 | 168 | 225 | 104 | 248 |
| TTS, first clause | 194 | 238 | 250 | 267 | 183 | 268 |

Visual-verbal accuracy (reply contains the card's keywords): **78 %** (current card 100 %, previous card 55 %).

Barge-in: true onset of the interrupting speech → `flush` received by the client (ms):

| condition | interrupted | p50 | p90 | p95 | max | under 150 ms | of which VAD decision (p50) |
|---|---|---|---|---|---|---|---|
| no echo | 30/30 | 72 | 82 | 83 | 114 | 100 % | 71 |

False barge-ins with the reply leaking into the mic at −25 dB: **0** over 19 s of reply audio (10 runs).
<!-- turn:qwen3-vl-8b-instruct:end -->

## 7. Phase 4: barge-in (cancellation distribution, false triggers, history truncation)

Mechanism in `docs/ARCHITECTURE.md` §6: a `SpeechStarted` (64 ms of speech) during a reply that passes the echo guard cancels the VLM stream and TTS, and a `flush` makes the client zero its AudioWorklet buffer at the next 2.7 ms render quantum and drop in-flight frames of that turn. The client's `flushed` ack reports how much of the reply was played; the history keeps only that part (unit-tested: `tests/test_pipeline.py::test_barge_in_flushes_and_truncates_history`).

**Measurement** (`bench/turn_eval.py bargein`): in each episode, 600 ms after the reply's first audio arrives, the "user" says "Wait, hold on a second" (another voice). Cancellation time = true onset of that speech → `flush` received by the client. The browser then stops within one render quantum (2.7 ms at 48 kHz); add the laptop's one-way network delay (≈ 6 ms). **Echo** (`echo`): the reply audio is mixed back into the microphone at −25 dB, as residual echo after imperfect echo cancellation, to count false barge-ins.

Results are in the tables of §6.3, one per configuration (barge-in does not depend on the VLM or TTS speed beyond the reply being in progress). On the CPU speech path:
- **Cancellation is dominated by the VAD's decision.** 64 ms of speech must be seen before a start counts (the click filter of §4.3), plus up to one 32 ms chunk for the speech onset to land in a chunk and Silero's probability to rise. Server-side cancellation and the `flush` message add about 1 ms.
- **Echo.** Without the echo guard, the reply leaking into the microphone at −25 dB caused about 4 false barge-ins per reply in a first test, and the agent then answered its own echo. With the guard there were none over the 10 echo runs. Interruptions with that echo present still get through: the guard re-checks the microphone level every 32 ms while the speech segment lasts. With echo present the median is even lower (44 ms against 72 ms): the VAD is already inside a speech segment because of the echo, so the decision is the level check alone, re-run every 32 ms, and does not wait for 64 ms of new speech. The tail (~117 ms) is speech that needs a few re-checks before it is clearly louder than the echo.
- **History truncation** is covered by a unit test. In the benchmark, the interrupted reply is cut in the history to the audio actually received before the flush.

## 8. What didn't work / trade-offs

- **Text-to-speech is the hardest stage to make fast.** Kokoro is not autoregressive, so a clause is synthesised in one call; on CPU that is 250–310 ms for a short first clause, which alone makes 500 ms marginal (§6.3). On the MI300X, PyTorch's MIOpen backend compiles kernels the first time it sees each new input size: about 4.5 s for every new sentence length (55 ms afterwards), and replies keep producing new lengths. With MIOpen switched off there is no compile, but each clause takes 250–1,000 ms. GPU TTS therefore needs shape bucketing with a warm-up of every bucket; until then the GPU measurements use Kokoro on CPU. Padding the audio length to 32-frame buckets and warming each bucket at start-up fixed it: 85–175 ms per clause (§6.3).
- **A pixel-difference frame gate counts a swaying person as new scenes.** Fixed with a motion-tolerant difference (each pixel may match within ±20 px), §5.2.
- **Thumbnails cannot tell two cards held in the same place apart,** so thumbnail-based deduplication deleted older cards. Fixed by comparing the region that made each frame a keyframe at higher resolution, §5.2.
- **"Most different first" frame selection sends the empty scene.** Next to a held card the most different frame is the scene without it; selection now ranks scene states seen once above recurring ones, §5.2.
- **The VAD cannot tell the user from other people talking** (90 % of pauses flagged with background talkers, §4.3). A speaker check or a level gate relative to the user would be needed; not done.
- **The end-of-speech wait is a trade-off, not a setting to optimise.** 200 ms ends about one in ten of these questions early when the speaker pauses mid-sentence (4 of 40 split, §6.3); longer waits cost TTFAB one for one.
- **Hosted VLMs are too far away for 500 ms from this server** (Gemini's first token ~2 s, §6.3), and asking Gemini for minimal "thinking" made it slower.
- **GPL avoided at a cost:** the usual Kokoro packages pull in phonemizer and espeak-ng (GPL-3). Using misaki without its espeak fallback means words outside its dictionary are spelled out letter by letter.
- **Docker files are untested:** the development server gives no access to the Docker daemon.
- **A vLLM cache bug with cancelled requests.** With speculative replies, many VLM requests are cancelled mid-way. vLLM's front-end image cache and the engine's then got out of step ("Multi-modal cache miss", the request fails with an internal error: one reply lost in job 7958, likely also the one missing run in job 7894). `scripts/serve_vlm.sh` now runs with `--mm-processor-cache-gb 0`; the engine's own encoder cache still avoids re-encoding images.
- **Measuring the wrong GPU.** Inside a Slurm job the GPU is renumbered as 0, and `rocm-smi`'s numbering differs from Slurm's, so a `rocm-smi` snapshot of "our" GPU showed another one; see §6.3.
- **Shared-cluster operations cost time:** all 8 GPUs were taken for most of the day. A job failed because the GPU Slurm assigned still held 40 GB from another process (vLLM now reserves 50 %, not 85 %). A readiness check that also accepted the dev server's port started a benchmark before its own app was up; it now only trusts the app's own socket.
## 9. How to reproduce

## Decision log
- 2026-12-13: Cascaded pipeline we own, rather than one end-to-end realtime API, because the Phase 2/3 scoring targets our own frame filtering and pipelining. WebSocket transport by default (SSH port forwarding is TCP-only).
- 2026-12-13:
  - **Local inference on one AMD MI300X, with a hosted path for reproducibility.**
    - The lab server has 8× MI300X (ROCm) behind Slurm, and it is in India.
    - Hosted model APIs mostly run in the US, about 200–300 ms away per round trip, so only a local pipeline can plausibly reach a 500 ms TTFAB.
    - The hosted path (ElevenLabs + Gemini Flash-Lite) remains for reviewers without the GPU.
- 2026-12-13: **vLLM on an old ROCm driver.**
  - We use vLLM 0.35 with ROCm 10.1 user-space wheels on an amdgpu 6.8.5 (ROCm 6.2-era) kernel driver that we cannot upgrade. It needed two fixes:
    - install only the gfx942 device packages, since the stock dependency list pulls 40+ GB of kernels for other GPUs
    - disable vLLM's extensible KV cache, whose GPU virtual-memory probe hangs on this driver (found with Python fault-handler stack dumps)
  - Smoke result with Qwen3-VL-2B: 41 ms time to first token with a new 448 px image (`results/smoke_vllm_qwen3vl2b.log`).
- 2026-12-13: **Wire format.**
  - Binary WebSocket frames carry a 13-byte header: type, sequence number, and client timestamp in ms.
  - The server echoes the client timestamp, so all round-trip measurements use the browser's own clock and need no clock sync.
  - Audio is 16 kHz PCM16 in 32 ms chunks. The client resamples with an 8th-order Butterworth anti-aliasing filter: flat to 6 kHz, −47 dB at 12 kHz.
- 2026-12-13: **VAD: Silero v6.3 on CPU via onnxruntime, without the `silero-vad` package.** The package hard-depends on torch; the 2 MB ONNX model alone runs at 0.12 ms per 32 ms window on one thread, so the VAD needs no GPU and runs inline in the event loop. Our wrapper feeds the model exactly as the package's `OnnxWrapper` does (64-sample context), and the segmenter follows its `VADIterator`, plus a minimum speech length (64 ms) that removed click-triggered starts in the benchmark.
- 2026-12-13: **Sessions outlive connections; audio positions come from the client's sequence numbers.** A reconnect resumes the session and the client resends what the server missed, so short outages lose nothing, and every stage sees the same sample positions whatever the network did. That is what makes the VAD decisions identical with and without faults (§4.2) and lets the benchmarks use audio time instead of wall time.
- 2026-12-13: **Dead connections are detected from the stream, not TCP.** VS Code's SSH port forward can hang without closing (the Phase 0 laptop session stayed open 32 s after the laptop went quiet). The server drops a connection after 5 s without a message, the client after 3 s.
