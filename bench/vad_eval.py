"""VAD benchmark: precision/recall, detection delays, premature end-of-turn, false starts.

    make vad-eval                       # synthetic set from LibriSpeech, all conditions + sweep
    python -m bench.vad_eval --transport # also replay one condition through the live server
    python -m bench.vad_eval --clips data/clips/*   # your own recorded, hand-labelled clips

Test streams (deterministic, seed 0). 80 LibriSpeech dev-clean utterances (2 per speaker,
40 speakers, 20 female), each one a "turn", separated by 1.0-3.0 s pauses, then mixed with:

  quiet       pink noise at 40 dB SNR (a quiet room)
  pink_20/10/5/0   pink noise (fan, road) at 20/10/5/0 dB SNR
  babble_10   4 overlapping other talkers at 10 dB SNR (people talking nearby)
  clicks      quiet room plus 2 transients per second (keyboard, knocks) as loud as speech

SNR is against the active speech level. Ground truth comes from the clean speech before
mixing: a 10 ms frame is speech if its energy is within 30 dB of the utterance's speech
level (95th percentile frame energy) and 10 dB above its noise floor; gaps under 100 ms are
filled, islands under 30 ms removed. A turn runs from its first to its last speech frame.

Metrics:
  frame P/R/F1 (raw)   Silero's per-window decision (prob >= threshold) against the frame
                       labels, ignoring 40 ms either side of each label boundary
  frame P/R/F1 (seg)   the same for the segmenter output (hangover and padding included)
  start delay          SpeechStarted decision time - true turn start
  end delay            SpeechEnded decision time - true turn end (this is what TTFAB waits for)
  premature ends       SpeechEnded fired while the turn was still going (a pause longer than
                       the hangover): the agent would answer mid-sentence
  false starts / min   segments that overlap no turn, per minute of non-speech
  missed turns         turns no segment overlaps

Times are in audio time (sample positions), which is exact and independent of load.
--transport checks that the live server makes the same decisions and measures the
wall-clock delays on top.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.config import Settings
from server.ingest.vad import WINDOW, SileroModel, VadParams, segments_from_probs
from server.metrics.timing import run_info

SR = 16000
FRAME = 160  # 10 ms label frames
DATASET = ROOT / ".cache/datasets/librispeech_dev_clean_subset"
CONDITIONS = ["quiet", "pink_20", "pink_10", "pink_5", "pink_0", "babble_10", "clicks"]
COLLAR_MS = 40


# ---------------------------------------------------------------- ground truth
def speech_frames(x: np.ndarray) -> np.ndarray:
    """Boolean speech mask per 10 ms frame of a clean utterance (see module doc)."""
    n = len(x) // FRAME
    e = 10 * np.log10(np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1e-12)
    ref, floor = np.percentile(e, 95), np.percentile(e, 10)
    m = e > max(ref - 30, floor + 10)
    m = _fill_short(m, value=False, max_len=10)  # gaps < 100 ms -> speech
    m = _fill_short(m, value=True, max_len=3)  # islands < 30 ms -> silence
    return m


def _fill_short(m: np.ndarray, value: bool, max_len: int) -> np.ndarray:
    m = m.copy()
    i, n = 0, len(m)
    while i < n:
        if m[i] == value:
            j = i
            while j < n and m[j] == value:
                j += 1
            inner = i > 0 and j < n  # only runs bounded on both sides
            if inner and j - i < max_len:
                m[i:j] = not value
            i = j
        else:
            i += 1
    return m


# ---------------------------------------------------------------- test streams
def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    f = np.fft.rfft(white)
    k = np.arange(len(f))
    k[0] = 1
    pink = np.fft.irfft(f / np.sqrt(k), n)
    return pink / np.std(pink)


def clicks(n: int, rng: np.random.Generator, per_s: float = 2.0) -> np.ndarray:
    out = np.zeros(n)
    t = 0
    while True:
        t += int(rng.exponential(SR / per_s))
        if t >= n:
            return out
        dur = int(rng.uniform(0.005, 0.06) * SR)
        burst = rng.standard_normal(dur) * np.exp(-np.arange(dur) / (dur / 4))
        amp = 10 ** (rng.uniform(-20, -6) / 20)
        out[t : t + dur] += amp * burst[: n - t] / np.max(np.abs(burst))


def build_streams(seed: int = 0) -> tuple[dict[str, np.ndarray], dict]:
    import soundfile as sf

    if not (DATASET / "manifest.json").exists():
        raise SystemExit("LibriSpeech subset missing: run `make vad-data`")
    utts = json.loads((DATASET / "manifest.json").read_text())["utterances"]
    by_spk: dict[str, list[dict]] = {}
    for u in sorted(utts, key=lambda u: u["id"]):
        by_spk.setdefault(u["speaker"], []).append(u)
    target = [u for spk in sorted(by_spk) for u in by_spk[spk][:2]]
    babble_pool = [by_spk[spk][2] for spk in sorted(by_spk) if len(by_spk[spk]) > 2]
    rng = np.random.default_rng(seed)
    rng.shuffle(target)

    load = lambda u: sf.read(DATASET / f"{u['id']}.flac", dtype="float32")[0]
    parts, labels, turns, pos = [], [], [], 0
    for u in target:
        gap = int(rng.uniform(1.0, 3.0) * SR) // FRAME * FRAME
        x = load(u)
        x = x[: len(x) // FRAME * FRAME]
        m = speech_frames(x)
        parts += [np.zeros(gap, np.float32), x]
        labels += [np.zeros(gap // FRAME, bool), m]
        idx = np.flatnonzero(m)
        turns.append(
            {"id": u["id"], "start": pos + gap + idx[0] * FRAME, "end": pos + gap + (idx[-1] + 1) * FRAME}
        )
        pos += gap + len(x)
    tail = SR * 2
    parts.append(np.zeros(tail, np.float32))
    labels.append(np.zeros(tail // FRAME, bool))
    clean = np.concatenate(parts)
    lab = np.concatenate(labels)
    n = len(clean)
    p_speech = np.mean(clean[: len(lab) * FRAME].reshape(-1, FRAME)[lab] ** 2)

    def scaled(noise: np.ndarray, snr_db: float) -> np.ndarray:
        return noise * np.sqrt(p_speech / np.mean(noise**2) / 10 ** (snr_db / 10))

    floor = scaled(pink_noise(n, rng), 40)
    babble = np.zeros(n)
    for _ in range(4):
        seq = np.concatenate([load(babble_pool[i]) for i in rng.permutation(len(babble_pool))])
        reps = int(np.ceil(n / len(seq))) + 1
        seq = np.tile(seq, reps)
        off = int(rng.integers(0, len(seq) - n))
        babble += seq[off : off + n]
    streams = {
        "quiet": clean + floor,
        "pink_20": clean + scaled(pink_noise(n, rng), 20),
        "pink_10": clean + scaled(pink_noise(n, rng), 10),
        "pink_5": clean + scaled(pink_noise(n, rng), 5),
        "pink_0": clean + scaled(pink_noise(n, rng), 0),
        "babble_10": clean + floor + scaled(babble, 10),
        "clicks": clean + floor + clicks(n, rng),
    }
    streams = {k: np.clip(v, -1, 1).astype(np.float32) for k, v in streams.items()}
    pauses = []
    for t in turns:
        inner = lab[t["start"] // FRAME : t["end"] // FRAME]
        run = 0
        for v in inner:
            if not v:
                run += 1
            elif run:
                pauses.append(run * 10)
                run = 0
    meta = {
        "internal_pauses_per_turn": {
            f">={ms}ms": round(sum(1 for x in pauses if x >= ms) / len(turns), 3)
            for ms in (100, 200, 300, 500, 800)
        },
        "utterances": len(target),
        "speakers": len({u["speaker"] for u in target}),
        "female_speakers": len({u["speaker"] for u in target if u["gender"] == "F"}),
        "duration_s": round(n / SR, 1),
        "speech_s": round(lab.sum() * FRAME / SR, 1),
        "labels": lab,
        "turns": turns,
    }
    return streams, meta


# ---------------------------------------------------------------- scoring
def window_to_frames(win_mask: np.ndarray, n_frames: int) -> np.ndarray:
    per = WINDOW // FRAME  # 3.2 frames per window
    idx = np.minimum((np.arange(n_frames) * FRAME + FRAME // 2) // WINDOW, len(win_mask) - 1)
    del per
    return win_mask[idx]


def segs_to_frames(segs: list[dict], n_frames: int) -> np.ndarray:
    m = np.zeros(n_frames, bool)
    for s in segs:
        m[s["start"] // FRAME : -(-s["end"] // FRAME)] = True
    return m


def prf(pred: np.ndarray, truth: np.ndarray, collar_frames: int) -> dict:
    keep = np.ones(len(truth), bool)
    edges = np.flatnonzero(np.diff(truth.astype(np.int8))) + 1
    for e in edges:
        keep[max(0, e - collar_frames) : e + collar_frames] = False
    p, t = pred[keep], truth[keep]
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))
    tn = int(np.sum(~p & ~t))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fa = fp / (fp + tn) if fp + tn else 0.0  # share of non-speech flagged as speech
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_alarm": round(fa, 4),
    }


def turn_metrics(segs: list[dict], turns: list[dict], total_samples: int, speech_samples: int) -> dict:
    start_d, end_d, premature, missed = [], [], 0, 0
    used = set()
    for t in turns:
        ov = [i for i, s in enumerate(segs) if s["start"] < t["end"] and s["end"] > t["start"]]
        if not ov:
            missed += 1
            continue
        used.update(ov)
        first, last = segs[ov[0]], segs[ov[-1]]
        start_d.append((first["start_detect"] - t["start"]) / SR * 1000)
        if last["end_detect"] is not None:
            end_d.append((last["end_detect"] - t["end"]) / SR * 1000)
        # every end decided before the turn's true end is a premature end-of-turn
        premature += sum(
            1 for i in ov if segs[i]["end_detect"] is not None and segs[i]["end_detect"] < t["end"]
        )
    false_starts = [s for i, s in enumerate(segs) if i not in used]
    nonspeech_min = (total_samples - speech_samples) / SR / 60
    q = lambda xs, p: round(float(np.percentile(xs, p)), 1) if xs else None
    return {
        "turns": len(turns),
        "missed_turns": missed,
        "premature_ends": premature,
        "premature_end_rate": round(premature / len(turns), 4),
        "false_starts": len(false_starts),
        "false_starts_per_min": round(len(false_starts) / nonspeech_min, 3),
        "start_delay_ms": {"p50": q(start_d, 50), "p90": q(start_d, 90), "max": q(start_d, 100)},
        "end_delay_ms": {"p50": q(end_d, 50), "p90": q(end_d, 90), "p99": q(end_d, 99), "max": q(end_d, 100)},
    }


def evaluate(probs: np.ndarray, params: VadParams, labels: np.ndarray, turns: list[dict], n: int) -> dict:
    segs = segments_from_probs(probs, params)
    raw = window_to_frames(probs >= params.threshold, len(labels))
    seg = segs_to_frames(segs, len(labels))
    collar = COLLAR_MS // 10
    speech_samples = int(labels.sum()) * FRAME
    tm = turn_metrics(segs, turns, n, speech_samples)
    # a segment spanning several turns means the VAD stayed on through the pauses (background
    # talkers): per-turn delays are then meaningless
    merged = sum(
        1 for s in segs if sum(1 for t in turns if s["start"] < t["end"] and s["end"] > t["start"]) > 1
    )
    tm["segments_spanning_turns"] = merged
    tm["turn_metrics_valid"] = merged <= 0.1 * len(turns)
    return {"frame_raw": prf(raw, labels, collar), "frame_seg": prf(seg, labels, collar), **tm}


def sweep(probs_by_cond: dict[str, np.ndarray], meta: dict, base: VadParams, conds: list[str]) -> list[dict]:
    rows = []
    grid = [("min_silence_ms", v) for v in (100, 150, 200, 250, 300, 400, 500)]
    grid += [("threshold", v) for v in (0.3, 0.4, 0.5, 0.6, 0.7)]
    grid += [("min_speech_ms", v) for v in (32, 64, 96, 128, 192)]
    for key, val in grid:
        p = replace(base, **{key: val})
        for c in conds:
            m = evaluate(probs_by_cond[c], p, meta["labels"], meta["turns"], len(probs_by_cond[c]) * WINDOW)
            rows.append(
                {
                    "vary": key,
                    "value": val,
                    "condition": c,
                    "end_delay_p50": m["end_delay_ms"]["p50"],
                    "end_delay_p90": m["end_delay_ms"]["p90"],
                    "start_delay_p50": m["start_delay_ms"]["p50"],
                    "premature_end_rate": m["premature_end_rate"],
                    "false_starts_per_min": m["false_starts_per_min"],
                    "missed_turns": m["missed_turns"],
                    "f1_seg": m["frame_seg"]["f1"],
                    "f1_raw": m["frame_raw"]["f1"],
                }
            )
    return rows


# ---------------------------------------------------------------- live server check
async def transport_check(audio: np.ndarray, params: VadParams, turns: list[dict], seconds: float) -> dict:
    from bench.replay_client import ReplayClient, read_token

    n = int(seconds * SR) // WINDOW * WINDOW
    pcm = (np.clip(audio[:n], -1, 1) * 32767).astype("<i2").tobytes()
    c = ReplayClient("ws://127.0.0.1:8000/ws", read_token())
    await c.start()
    await c.send_json(
        {
            "type": "config",
            "vad": {
                "min_silence_ms": params.min_silence_ms,
                "threshold": params.threshold,
                "min_speech_ms": params.min_speech_ms,
            },
        }
    )
    await c.stream(pcm, speed=1.0)
    await asyncio.sleep(1.5)
    await c.close()
    ends = [e for e in c.events if e.get("type") == "vad" and e.get("event") == "end"]
    starts = [e for e in c.events if e.get("type") == "vad" and e.get("event") == "start"]
    wall_end, deliver = [], []
    for t in turns:
        if t["end"] >= n - SR:
            break
        # same rule as the offline metric: the last segment overlapping the turn ends it
        ov = [e for e in ends if e["start_sample"] < t["end"] and e["end_sample"] > t["start"]]
        e = ov[-1] if ov else None
        seq = t["end"] // WINDOW  # chunk that completes the true end of speech
        if e and seq in c.sent_ns:
            wall_end.append((e["server_ns"] - c.sent_ns[seq]) / 1e6)
            deliver.append((e["recv_ns"] - e["server_ns"]) / 1e6)
    q = lambda xs, p: round(float(np.percentile(xs, p)), 1) if xs else None
    return {
        "seconds": round(n / SR, 1),
        "starts": [e["start_sample"] for e in starts],
        "ends": [(e["start_sample"], e["end_sample"], e["detect_sample"]) for e in ends],
        "server_lag_ms_p50": q([e["lag_ms"] for e in starts + ends], 50),
        "server_lag_ms_max": q([e["lag_ms"] for e in starts + ends], 100),
        "wall_end_delay_ms": {
            "p50": q(wall_end, 50),
            "p90": q(wall_end, 90),
            "max": q(wall_end, 100),
            "n": len(wall_end),
        },
        "event_delivery_ms_p50": q(deliver, 50),
    }


# ---------------------------------------------------------------- own clips
def eval_clips(paths: list[str], model: SileroModel, params: VadParams) -> list[dict]:
    import soundfile as sf

    out = []
    for p in map(Path, paths):
        clip = json.loads((p / "clip.json").read_text())
        x, sr = sf.read(p / "audio.wav", dtype="float32")
        assert sr == SR
        turns = [
            {"start": int(t["speech_start_ms"] * 16), "end": int(t["speech_end_ms"] * 16)}
            for t in clip["turns"]
        ]
        nf = len(x) // FRAME
        labels = np.zeros(nf, bool)
        for t in turns:
            labels[t["start"] // FRAME : t["end"] // FRAME] = True
        probs = model.stream().probs(x)
        m = evaluate(probs, params, labels, turns, len(probs) * WINDOW)
        out.append(
            {
                "clip": clip["clip_id"],
                "label_status": clip.get("label_status"),
                "noise": clip.get("noise"),
                **m,
            }
        )
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument(
        "--transport",
        action="store_true",
        help="also replay 'quiet' through the live server (needs make run)",
    )
    ap.add_argument("--transport-seconds", type=float, default=180.0)
    ap.add_argument("--clips", nargs="*", help="evaluate recorded clips (data/clips/<id>) instead")
    ap.add_argument("--out", default=str(ROOT / "results/vad_eval.json"))
    a = ap.parse_args()

    settings = Settings()
    params = VadParams(
        threshold=settings.vad_threshold,
        min_speech_ms=settings.vad_min_speech_ms,
        min_silence_ms=settings.vad_min_silence_ms,
        speech_pad_ms=settings.vad_speech_pad_ms,
    )
    model = SileroModel(settings.vad_model_path)
    info = run_info(
        model=settings.vad_model_path.name, params=asdict(params), when=time.strftime("%Y-%m-%dT%H:%M:%S%z")
    )

    if a.clips:
        res = {"run": info, "clips": eval_clips(a.clips, model, params)}
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        for r in res["clips"]:
            print(
                f"{r['clip']}: F1 {r['frame_seg']['f1']}, end delay p50 {r['end_delay_ms']['p50']} ms, premature {r['premature_ends']}"
            )
        return

    t0 = time.time()
    streams, meta = build_streams(a.seed)
    print(
        f"[vad] built {len(streams)} streams of {meta['duration_s']} s ({meta['speech_s']} s speech) in {time.time() - t0:.1f} s",
        file=sys.stderr,
    )
    probs = {}
    for c in CONDITIONS:
        t1 = time.time()
        probs[c] = model.stream().probs(streams[c])
        print(
            f"[vad] {c}: {len(probs[c])} windows, {1e3 * (time.time() - t1) / len(probs[c]):.3f} ms/window",
            file=sys.stderr,
        )

    results = {
        c: evaluate(probs[c], params, meta["labels"], meta["turns"], len(probs[c]) * WINDOW)
        for c in CONDITIONS
    }
    out = {
        "run": info,
        "dataset": {k: v for k, v in meta.items() if k not in ("labels", "turns")},
        "collar_ms": COLLAR_MS,
        "conditions": results,
    }
    if not a.no_sweep:
        out["sweep"] = sweep(probs, meta, params, ["quiet", "pink_10", "babble_10", "clicks"])
    if a.transport:
        tc = asyncio.run(transport_check(streams["quiet"], params, meta["turns"], a.transport_seconds))
        n = int(tc["seconds"] * SR)
        offline = [
            s
            for s in segments_from_probs(probs["quiet"][: n // WINDOW], params)
            if s["end_detect"] is not None
        ]
        tc["identical_to_offline"] = [(s["start"], s["end"], s["end_detect"]) for s in offline] == [
            tuple(e) for e in tc["ends"]
        ]
        tc.pop("starts")
        tc.pop("ends")
        out["transport_check"] = tc

    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"\ninternal pauses per turn in the labels: {meta['internal_pauses_per_turn']}")
    hdr = f"{'condition':<10} {'P(raw)':>7} {'R(raw)':>7} {'FA(raw)':>7} {'F1(seg)':>8} {'start p50':>9} {'end p50':>8} {'end p90':>8} {'premat.':>8} {'FS/min':>7} {'missed':>6}"
    print(hdr)
    for c, r in results.items():
        fr = r["frame_raw"]
        head = f"{c:<10} {fr['precision']:>7.3f} {fr['recall']:>7.3f} {fr['false_alarm']:>7.3f} {r['frame_seg']['f1']:>8.3f} "
        if not r["turn_metrics_valid"]:
            print(
                head
                + f"  VAD stays on through pauses ({r['segments_spanning_turns']} segments span several turns)"
            )
            continue
        print(
            head
            + f"{r['start_delay_ms']['p50']:>9} {r['end_delay_ms']['p50']:>8} {r['end_delay_ms']['p90']:>8} "
            f"{r['premature_end_rate']:>8.3f} {r['false_starts_per_min']:>7.2f} {r['missed_turns']:>6}"
        )
    if "transport_check" in out:
        print(f"\ntransport: {json.dumps(out['transport_check'])}")
    print(f"\n[vad] wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
