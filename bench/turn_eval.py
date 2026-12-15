"""End-to-end turn benchmark: TTFAB, per-stage breakdown, visual-verbal accuracy, barge-in.

    make bench                 # needs the app (make run) and the VLM server (scripts/serve_vlm.sh)
    python -m bench.turn_eval ttfab   [--episodes 40]
    python -m bench.turn_eval bargein [--episodes 30] [--delay-ms 600]
    python -m bench.turn_eval echo    [--episodes 10] [--echo-db -25]

Each run replays one synthetic episode (bench/visual_set.py) through the live server in
real time, like the browser does: webcam frames at 2 fps, microphone audio in 32 ms
chunks with a quiet room-noise floor, and one spoken question near the end of the episode.
The questions are synthesised with Kokoro in voices different from the agent's, so the
true end of speech is known to the sample:

  episodes 0, 2, 4 ...   about the card being held now   ("What does this card say?")
  episodes 1, 3, 5 ...   about the previous card          ("What was on the card before this one?")

Client and server run on the same host, so one monotonic clock covers both.

ttfab    TTFAB = first reply audio byte received - true end of the question, plus the
         server's per-stage timestamps (VAD pause/end, ASR, VLM first token, first clause,
         TTS) and keyword accuracy of the reply against the card. Add the laptop's one-way
         network delay (~6 ms, half the measured RTT) for the browser path.
bargein  after the reply's first audio arrives, the "user" says "Wait, hold on" N ms later;
         cancellation time = true onset of that speech -> flush message at the client, and
         the server's breakdown (VAD start decision, cancel).
echo     the reply audio is mixed back into the microphone at a given level (imperfect
         echo cancellation); counts false barge-ins.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.replay_client import CHUNK, SR, ReplayClient, now_ns, read_token
from bench.visual_set import NUMBER_WORDS
from server.metrics.timing import run_info

DATA = ROOT / "data/visual_eval"
QDIR = ROOT / "data/turn_eval/questions"
USER_VOICES = ["am_michael", "bf_emma", "am_adam", "af_bella", "bm_george"]
CURRENT_Q = {
    "word": "What does this card say?",
    "shape": "What shape and colour is on this card?",
    "dots": "How many dots are on this card?",
}
PREVIOUS_Q = "What was on the card I showed you before this one?"
INTERRUPT = "Wait, hold on a second."
FPS = 2.0


# ---------------------------------------------------------------- spoken questions
def _resample_24k_16k(x: np.ndarray) -> np.ndarray:
    n = int(len(x) * 2 / 3)
    return np.interp(np.arange(n) * 1.5, np.arange(len(x)), x).astype(np.float32)


def speech_bounds(x: np.ndarray) -> tuple[int, int]:
    """First and last sample of speech by frame energy (same rule as bench/vad_eval.py)."""
    from bench.vad_eval import FRAME, speech_frames

    m = speech_frames(x)
    idx = np.flatnonzero(m)
    return int(idx[0] * FRAME), int((idx[-1] + 1) * FRAME)


def question_audio(text: str, voice: str) -> tuple[np.ndarray, int, int]:
    """16 kHz float speech for `text` in `voice` (cached), with its speech start/end samples."""
    QDIR.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"[^a-z0-9]+", "_", f"{voice}_{text}".lower()).strip("_")
    wav = QDIR / f"{key}.wav"
    if not wav.exists():
        from server.inference.tts import KokoroTTS

        tts = _TTS_CACHE.setdefault(voice, KokoroTTS(voice=voice))
        x = _resample_24k_16k(tts._run(text))
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    with wave.open(str(wav)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    a, b = speech_bounds(x)
    return x, a, b


_TTS_CACHE: dict = {}


# ---------------------------------------------------------------- scoring
def keywords_ok(answer: str, groups: list[list[str]]) -> bool:
    words = set(re.findall(r"[a-z0-9]+", answer.lower()))
    return all(any(k in words for k in g) for g in groups)


def card_keywords(card: dict) -> list[list[str]]:
    if card["kind"] == "dots":
        n = card["value"]["n"]
        # "a black dot in the middle" is a right answer for one dot ("dot" singular; "dots" is another word)
        return [[str(n), NUMBER_WORDS[n], *(["single", "dot"] if n == 1 else [])]]
    return card["keywords"]


def rescore(path: Path) -> dict:
    """Recompute correctness and the summary of a saved ttfab run from its replies (no new requests)."""
    d = json.loads(path.read_text())
    eps = {
        f"ep{k:03d}": json.loads((DATA / f"ep{k:03d}" / "episode.json").read_text())
        for k in range(100)
        if (DATA / f"ep{k:03d}").exists()
    }
    for r in d["runs"]:
        if "reply" not in r:
            continue
        ep = eps[r["episode"]]
        cards = ep["cards"]
        target = cards[-2] if r["kind"] == "previous" else cards[-1]
        r["correct"] = keywords_ok(r["reply"], card_keywords(target))
    d["summary"] = summarize(d["runs"], "ttfab")
    d["run"]["rescored"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    path.write_text(json.dumps(d, indent=1) + "\n")
    return d["summary"]


# ---------------------------------------------------------------- one run
async def run_episode(
    k: int,
    mode: str,
    url: str,
    token: str,
    delay_ms: float,
    echo_db: float | None,
    verbose: bool,
    tail_s: float = 6.0,
) -> dict:
    d = DATA / f"ep{k:03d}"
    ep = json.loads((d / "episode.json").read_text())
    step = round(ep["fps"] / FPS)
    files = sorted((d / "frames").glob("*.jpg"))[::step]
    frame_t = [f["t_ms"] / 1000 for f in ep["frames"][::step]]
    cards = ep["cards"]
    last = cards[-1]
    ask_previous = k % 2 == 1 and len(cards) > 1 and mode == "ttfab"
    if ask_previous:
        text, target = PREVIOUS_Q, cards[-2]
    else:
        text, target = CURRENT_Q[last["kind"]], last
    voice = USER_VOICES[k % len(USER_VOICES)]
    q, qa, qb = question_audio(text, voice)
    # the question ends 2.5 s before the episode does, while the last card has been up for a while
    q_end_t = ep["duration_s"] - 2.5
    q_start_sample = int(q_end_t * SR) - qb
    if q_start_sample / SR + qa / SR < last["t_in"] + 1.0:
        q_start_sample = int((last["t_in"] + 1.0) * SR) - qa
    total_s = q_start_sample / SR + len(q) / SR + tail_s
    n = int(total_s * SR) // CHUNK * CHUNK
    rng = np.random.default_rng(k)
    track = rng.normal(0, 10 ** (-60 / 20), n).astype(np.float32)  # quiet room, -60 dBFS
    track[q_start_sample : q_start_sample + len(q)] += q[: max(0, n - q_start_sample)]
    true_end = q_start_sample + qb
    overlays: list[tuple[int, np.ndarray]] = []  # injected later (barge-in, echo)

    c = ReplayClient(url, token, verbose=verbose)
    c.keep_audio = echo_db is not None
    await c.start()
    t0 = now_ns()

    async def video() -> None:
        jpegs = [f.read_bytes() for f in files]
        i = 0
        while True:
            t = (now_ns() - t0) / 1e9
            idx = min(i, len(jpegs) - 1)
            due = frame_t[idx] if i < len(jpegs) else frame_t[-1] + (i - len(jpegs) + 1) / FPS
            if t >= due:
                await c.send_video(jpegs[idx], i)
                i += 1
            await asyncio.sleep(0.02)

    vtask = asyncio.create_task(video())
    interrupt_at: list[int] = []
    echo_pos = {"turn": None, "sample": 0}
    chunk_pos = {"k": 0}

    async def on_chunk(kk: int) -> None:
        chunk_pos["k"] = kk
        pos = (kk + 1) * CHUNK
        if mode == "bargein" and not interrupt_at and c.turn_audio:
            first = min(v["first_ns"] for v in c.turn_audio.values())
            if now_ns() - first >= delay_ms * 1e6:
                x, a, _ = question_audio(INTERRUPT, USER_VOICES[(k + 2) % len(USER_VOICES)])
                start = pos + CHUNK  # the next chunk to be captured
                overlays.append((start, x))
                interrupt_at.append(start + a)  # true speech onset

    def chunk_audio(kk: int) -> bytes:
        a, b = kk * CHUNK, (kk + 1) * CHUNK
        x = track[a:b].copy()
        for start, o in overlays:
            lo, hi = max(a, start), min(b, start + len(o))
            if lo < hi:
                x[lo - a : hi - a] += o[lo - start : hi - start]
        if echo_db is not None and c.turn_audio:  # the agent's voice leaking back into the mic
            turn = max(c.turn_audio)
            frames = c.turn_audio[turn]["frames"]
            if frames and turn not in c.flushed_turns:  # a flushed reply stops playing
                pcm = np.frombuffer(b"".join(frames), dtype="<i2").astype(np.float32) / 32768
                y = _resample_24k_16k(pcm)
                if echo_pos["turn"] != turn:
                    echo_pos.update(turn=turn, sample=0)
                s0 = echo_pos["sample"]
                seg = y[s0 : s0 + CHUNK]
                x[: len(seg)] += seg * 10 ** (echo_db / 20)
                echo_pos["sample"] += CHUNK
        return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()

    # stream with dynamic overlays: like ReplayClient.stream, but audio is built per chunk
    for kk in range(n // CHUNK):
        due = t0 + int((kk + 1) * CHUNK / SR * 1e9)
        delay = (due - now_ns()) / 1e9
        if delay > 0:
            await asyncio.sleep(delay)
        await c.send_audio(chunk_audio(kk))
        await on_chunk(kk)
    await asyncio.sleep(1.0)
    vtask.cancel()
    await c.close()

    metrics = [e for e in c.events if e.get("type") == "turn_metrics"]
    res: dict = {
        "episode": ep["id"],
        "voice": voice,
        "question": text,
        "kind": "previous" if ask_previous else "current",
    }
    res["target"] = target["kind"] + ":" + json.dumps(target["value"])
    true_end_ns = t0 + int(true_end / SR * 1e9)
    # the turn that answered the question: the first committed turn
    answered = [m for m in metrics if m["state"] in ("done", "cancelled") and m["transcript"]]
    if not answered:
        res["error"] = "no reply" + (f" ({metrics[0]['error']})" if metrics else "")
        return res
    # the reply to the whole question: the first turn that reaches its true end (a pause inside
    # the question longer than the VAD hangover splits it; the part before the pause is a
    # separate turn whose reply the rest of the question then interrupts)
    whole = [t for t in answered if t["end_sample"] >= true_end - SR * 3 // 10]
    m = whole[0] if whole else answered[-1]
    res["split_question"] = sum(
        1
        for t in answered
        if t["end_sample"] < true_end - SR * 3 // 10 and t["start_sample"] >= q_start_sample - SR
    )
    tid = m["turn"]
    first = c.turn_audio.get(tid, {}).get("first_ns")
    tn = m["t_ns"]

    def rel(key: str) -> float | None:
        return round((tn[key] - true_end_ns) / 1e6, 1) if key in tn else None

    res.update(
        turn=tid,
        transcript=m["transcript"],
        reply=m["reply"],
        correct=keywords_ok(m["reply"], card_keywords(target)) if mode == "ttfab" else None,
        ttfab_ms=round((first - true_end_ns) / 1e6, 1) if first else None,
        speculative=m["speculative"],
        images=m["images"],
        image_tokens=m["image_tokens"],
        # server events relative to the true end of speech
        at_pause_ms=rel("pause"),
        at_end_ms=rel("end"),
        at_asr_start_ms=rel("asr_start"),
        at_asr_end_ms=rel("asr_end"),
        at_vlm_first_ms=rel("vlm_first_token"),
        at_first_clause_ms=rel("first_clause"),
        at_tts_end_ms=rel("tts_first_end"),
        at_commit_ms=rel("commit"),
        at_first_audio_sent_ms=rel("first_audio_sent"),
        asr_ms=m["asr_ms"],
        vlm_ttft_ms=m["vlm_ttft_ms"],
        first_clause_ms=m["first_clause_ms"],
        tts_first_ms=m["tts_first_ms"],
    )
    if mode == "bargein":
        flush = next((e for e in c.events if e.get("type") == "flush" and e["turn"] == tid), None)
        bi = next((e for e in c.events if e.get("type") == "barge_in" and e["turn"] == tid), None)
        res["interrupted"] = bool(flush)
        if interrupt_at and flush:
            onset_ns = t0 + int(interrupt_at[0] / SR * 1e9)
            res["cancel_ms"] = round((flush["recv_ns"] - onset_ns) / 1e6, 1)  # onset -> client told to stop
            res["vad_detect_ms"] = round((bi["server_ns"] - onset_ns) / 1e6, 1) if bi else None
            res["generation_running"] = bi.get("generation_running") if bi else None
            res["flush_delivery_ms"] = round((flush["recv_ns"] - flush["server_ns"]) / 1e6, 2)
            got = c.turn_audio.get(tid, {}).get("samples", 0)
            res["reply_audio_received_s"] = round(got / 24000, 2)
    if mode == "echo":
        res["false_barge_ins"] = sum(1 for e in c.events if e.get("type") == "barge_in")
        res["reply_audio_s"] = m["audio_s"]
    return res


def summarize(rows: list[dict], mode: str) -> dict:
    ok = [r for r in rows if "error" not in r]

    def dist(key: str, rs=ok) -> dict | None:
        xs = [r[key] for r in rs if r.get(key) is not None]
        if not xs:
            return None
        return {
            "n": len(xs),
            "p50": round(float(np.percentile(xs, 50)), 1),
            "p90": round(float(np.percentile(xs, 90)), 1),
            "p95": round(float(np.percentile(xs, 95)), 1),
            "p99": round(float(np.percentile(xs, 99)), 1),
            "mean": round(float(np.mean(xs)), 1),
            "std": round(float(np.std(xs)), 1),
            "max": round(float(np.max(xs)), 1),
        }

    out = {"runs": len(rows), "failed": len(rows) - len(ok)}
    if mode == "ttfab":
        out["ttfab_ms"] = dist("ttfab_ms")
        out["under_500ms"] = (
            round(float(np.mean([r["ttfab_ms"] < 500 for r in ok if r.get("ttfab_ms") is not None])), 3)
            if ok
            else None
        )
        for key in (
            "at_pause_ms",
            "at_asr_end_ms",
            "at_vlm_first_ms",
            "at_first_clause_ms",
            "at_tts_end_ms",
            "at_commit_ms",
            "asr_ms",
            "vlm_ttft_ms",
            "first_clause_ms",
            "tts_first_ms",
        ):
            out[key] = dist(key)
        for kind in ("current", "previous"):
            rs = [r for r in ok if r["kind"] == kind]
            out[f"accuracy_{kind}"] = round(float(np.mean([r["correct"] for r in rs])), 3) if rs else None
        out["accuracy"] = round(float(np.mean([r["correct"] for r in ok])), 3) if ok else None
        out["asr_exact"] = (
            round(
                float(
                    np.mean(
                        [
                            r["transcript"].lower().strip(" .?!") == r["question"].lower().strip(" .?!")
                            for r in ok
                        ]
                    )
                ),
                3,
            )
            if ok
            else None
        )
        out["images_per_turn"] = round(float(np.mean([r["images"] for r in ok])), 2) if ok else None
        out["split_questions"] = sum(1 for r in ok if r.get("split_question"))
    elif mode == "bargein":
        out["interrupted"] = sum(1 for r in ok if r.get("interrupted"))
        out["cancel_ms"] = dist("cancel_ms")
        out["vad_detect_ms"] = dist("vad_detect_ms")
        out["flush_delivery_ms"] = dist("flush_delivery_ms")
        out["under_150ms"] = (
            round(float(np.mean([r["cancel_ms"] < 150 for r in ok if r.get("cancel_ms") is not None])), 3)
            if ok
            else None
        )
    else:
        total_audio = sum(r.get("reply_audio_s", 0) for r in ok)
        fb = sum(r.get("false_barge_ins", 0) for r in ok)
        out.update(
            false_barge_ins=fb,
            reply_audio_s=round(total_audio, 1),
            per_min_of_reply_audio=round(fb / max(total_audio, 1e-6) * 60, 2),
        )
    return out


async def main_async(a: argparse.Namespace) -> dict:
    token = read_token()
    rows = []
    for k in range(a.start, a.start + a.episodes):
        try:
            echo = a.echo_db if a.mode == "echo" or (a.mode == "bargein" and a.barge_echo) else None
            r = await run_episode(k, a.mode, a.url, token, a.delay_ms, echo, a.verbose, a.tail_s)
        except Exception as e:  # noqa: BLE001  record and continue
            r = {"episode": f"ep{k:03d}", "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
        brief = {
            key: r.get(key)
            for key in ("episode", "ttfab_ms", "correct", "cancel_ms", "false_barge_ins", "error", "reply")
            if key in r
        }
        print(f"[turn_eval] {json.dumps(brief)[:300]}", file=sys.stderr, flush=True)
    return {
        "run": run_info(mode=a.mode, url=a.url, when=time.strftime("%Y-%m-%dT%H:%M:%S%z"), label=a.label),
        "summary": summarize(rows, a.mode),
        "runs": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["ttfab", "bargein", "echo"])
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument(
        "--delay-ms",
        type=float,
        default=600.0,
        help="bargein: interrupt this long after the reply's first audio",
    )
    ap.add_argument(
        "--echo-db", type=float, default=-25.0, help="echo: level of the reply leaking into the mic"
    )
    ap.add_argument(
        "--barge-echo", action="store_true", help="bargein: also leak the reply into the mic at --echo-db"
    )
    ap.add_argument(
        "--tail-s",
        type=float,
        default=6.0,
        help="keep streaming this long after the question (slow hosted VLMs)",
    )
    ap.add_argument("--label", default="", help="free text stored with the results (model, config)")
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--rescore", default="", help="recompute accuracy of a saved ttfab results file and exit")
    a = ap.parse_args()
    if a.rescore:
        s = rescore(Path(a.rescore))
        print(json.dumps({k: s[k] for k in ("accuracy", "accuracy_current", "accuracy_previous")}))
        return
    if not (DATA / f"ep{a.start + a.episodes - 1:03d}" / "episode.json").exists():
        raise SystemExit("episodes missing: run `python -m bench.visual_eval gate` first (it generates them)")
    out = asyncio.run(main_async(a))
    path = Path(a.out or ROOT / f"results/turn_eval_{a.mode}{'_' + a.label if a.label else ''}.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
    print(f"[turn_eval] wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
