# Test data plan

No data comes with the challenge. We make a small labeled clip set and replay it through the real transport, so every benchmark can be reproduced.

## How to record

1. **Record mode in our own browser client (preferred).** A button saves exactly what the server receives:
   - `audio.wav`: PCM16 mono 16 kHz
   - `frames/000123_<ms>.jpg`: each frame named with its timestamp from clip start
   - `clip.json`: labels (schema below)

   The server writes these into `data/clips/<clip_id>/`. Replaying them reproduces a live session exactly.

   Implemented in Phase 1 (Record button on the page). The audio is bit-identical to what the client sent, including across reconnects (checked by `make transport-test`). `clip.json` comes with the speech turns pre-filled from the live VAD and `"label_status": "vad_auto"`; after correcting the times and adding the question and keywords by hand, set it to `"manual"`. Replay with `python -m bench.replay_client data/clips/<clip_id>/audio.wav`; score the VAD on your own clips with `python -m bench.vad_eval --clips data/clips/<id> ...`.
2. **Converting an existing recording** (phone or OBS): `scripts/convert_clip.sh in.mp4 <clip_id>` (to be written) uses ffmpeg to extract 16 kHz mono audio and frames at the client fps:
   `ffmpeg -i in.mp4 -ac 1 -ar 16000 -c:a pcm_s16le audio.wav` and `ffmpeg -i in.mp4 -vf fps=5,scale=640:-2 frames/%06d.jpg`
3. **Synthetic utterances for exact timing.** Generate the spoken questions with TTS and mix them over real webcam footage and room noise at known offsets. That gives exact speech start and end times for the VAD and TTFAB ground truth. Mixing real and synthetic clips is fine. Label which is which.

## What to record (about 15–25 clips, 10–30 s each)

| Category | Example | Tests |
|---|---|---|
| Object ID | Hold up a mug: "What am I holding?" / "What colour is it?" | visual grounding |
| Counting / reading | "How many fingers?" / read a word written on paper | fine visual detail |
| Scene change | Swap objects or walk away mid-clip, then ask | frame gate keeps the change |
| Follow-ups | "And what about now?" / "What was I holding before?" | context across turns |
| Noise | fan, music, another person talking | VAD precision |
| Quick back-and-forth | short questions with short pauses | endpointing |
| Barge-in | no separate recording needed: the harness injects a second utterance N ms after the agent starts talking | cancellation time |

## Label schema (`clip.json`)

```json
{
  "clip_id": "obj_mug_01",
  "source": "recorded | synthetic | converted",
  "fps": 5,
  "turns": [
    {
      "speech_start_ms": 1200,
      "speech_end_ms": 2650,
      "question": "What am I holding?",
      "expected_keywords": ["mug", "cup"],
      "visual_event_ms": 900
    }
  ],
  "noise": "none | fan | music | speech",
  "notes": ""
}
```

Speech times for recorded clips: run the VAD to get rough segments, then correct them by hand (an Audacity label track works), or use synthetic clips for exact times.

## Scoring answers

- **Keyword match** against `expected_keywords` (case-insensitive, with synonyms).
- Optional: an LLM judge with a fixed rubric for open answers. Fix the judge model and prompt, and report both.
- Report accuracy for each frame-selection strategy and each model configuration.

## Storage

- `data/clips/` is gitignored because of its size. `data/manifest.json` (list of clips and their checksums) is committed.
- To let reviewers reproduce the benchmarks, provide a download link or a small sample subset in the repo (keep it under about 50 MB).
- Don't put identifiable third parties in the clips you share. Your own face and voice are fine if you're comfortable with that.
