"""Render the end-to-end results into docs/REPORT.md.

    python -m bench.report_tables cpu_speech_fake_vlm          # tables for one configuration label
    python -m bench.report_tables qwen3-vl-2b-instruct ...

For each label, reads results/turn_eval_{ttfab,bargein,echo}_<label>.json (and
results/turn_eval_bargein_<label>_with_echo.json if present) and replaces the block
between `<!-- turn:<label>:start -->` and `<!-- turn:<label>:end -->` in the report (the
block is appended to section 6 if missing). The text around the blocks is written by
hand; the numbers only come from here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/REPORT.md"

TITLES = {
    "cpu_speech_fake_vlm": "CPU speech path, VLM replaced by a fake (first token 20 ms, then 5 ms per word)",
    "gemini-3.5-flash-lite": "Hosted: Gemini 3.5 Flash-Lite (OpenAI-compatible API), ASR and TTS on CPU, 3 images per turn",
    "qwen3-vl-8b-instruct_rerun": "Rerun, GPU verified free at start: Qwen3-VL-8B on vLLM + Kokoro on the GPU worker (one MI300X); ASR on CPU",
    "qwen3-vl-2b-instruct_rerun": "Rerun: Qwen3-VL-2B on vLLM + Kokoro on the GPU worker (one MI300X); ASR on CPU",
    "qwen3-vl-2b-instruct_cpu-tts": "GPU VLM: Qwen3-VL-2B-Instruct on vLLM (one MI300X); ASR and TTS on CPU",
    "qwen3-vl-8b-instruct_cpu-tts": "GPU VLM: Qwen3-VL-8B-Instruct on vLLM (one MI300X); ASR and TTS on CPU",
    "qwen3-vl-2b-instruct": "GPU: Qwen3-VL-2B-Instruct on vLLM and Kokoro TTS on the GPU worker (one MI300X); ASR on CPU",
    "qwen3-vl-8b-instruct": "GPU: Qwen3-VL-8B-Instruct on vLLM and Kokoro TTS on the GPU worker (one MI300X); ASR on CPU",
}


def load(name: str) -> dict | None:
    p = ROOT / f"results/{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(x, nd: int = 0) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def dist_row(label: str, d: dict | None) -> str:
    if not d:
        return f"| {label} | – | – | – | – | – | – |"
    return f"| {label} | {f(d['p50'])} | {f(d['p90'])} | {f(d['p95'])} | {f(d['p99'])} | {f(d['mean'])} | {f(d['max'])} |"


def _words(text: str) -> list[str]:
    text = text.lower().replace("colour", "color")
    return re.findall(r"[a-z0-9']+", text)


def wer(rows: list[dict]) -> float | None:
    """Word error rate of the transcripts against the spoken questions (edit distance on words)."""
    errs = n = 0
    for r in rows:
        ref, hyp = _words(r.get("question", "")), _words(r.get("transcript", ""))
        if not ref or "transcript" not in r:
            continue
        d = list(range(len(hyp) + 1))
        for i, rw in enumerate(ref, 1):
            prev, d[0] = d[0], i
            for j, hw in enumerate(hyp, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
        errs += d[len(hyp)]
        n += len(ref)
    return errs / n if n else None


def block(label: str) -> str:
    t, b = load(f"turn_eval_ttfab_{label}"), load(f"turn_eval_bargein_{label}")
    be, e = load(f"turn_eval_bargein_{label}_with_echo"), load(f"turn_eval_echo_{label}")
    out = [f"#### {TITLES.get(label, label)}", ""]
    if t:
        s, run = t["summary"], t["run"]
        out += [
            f"*{s['runs']} runs ({s['failed']} failed), commit `{run['git']}`, {run['when'][:16]}; file `results/turn_eval_ttfab_{label}.json`.*",
            "",
            "| ms | p50 | p90 | p95 | p99 | mean | max |",
            "|---|---|---|---|---|---|---|",
            dist_row("**TTFAB**", s["ttfab_ms"]),
            "",
            (
                f"Under 500 ms: **{100 * s['under_500ms']:.0f} %** of runs. "
                f"Questions split by a pause inside them: {s.get('split_questions', '–')} of {s['runs']}. "
                f"ASR word error rate on the questions: {100 * (wer(t['runs']) or 0):.1f} %. "
                f"Images per turn: {s['images_per_turn']}."
            ),
            "",
            "Where the time goes (median ms after the true end of speech; each step waits for the one before):",
            "",
            "| pause detected | ASR done | VLM first token | first clause ready | first clause synthesised | end of speech confirmed |",
            "|---|---|---|---|---|---|",
            "| "
            + " | ".join(
                f((s.get(k) or {}).get("p50"))
                for k in (
                    "at_pause_ms",
                    "at_asr_end_ms",
                    "at_vlm_first_ms",
                    "at_first_clause_ms",
                    "at_tts_end_ms",
                    "at_commit_ms",
                )
            )
            + " |",
            "",
            "Stage durations (ms):",
            "",
            "| stage | p50 | p90 | p95 | p99 | mean | max |",
            "|---|---|---|---|---|---|---|",
            dist_row("ASR", s.get("asr_ms")),
            dist_row("VLM time to first token", s.get("vlm_ttft_ms")),
            dist_row("first token → first clause", s.get("first_clause_ms")),
            dist_row("TTS, first clause", s.get("tts_first_ms")),
            "",
        ]
        if "fake" not in label:
            out += [
                (
                    f"Visual-verbal accuracy (reply contains the card's keywords): **{100 * s['accuracy']:.0f} %** "
                    f"(current card {100 * s['accuracy_current']:.0f} %, previous card {100 * s['accuracy_previous']:.0f} %)."
                ),
                "",
            ]
    rows = []
    for name, d in (("no echo", b), ("reply leaking into the mic at −25 dB", be)):
        if d:
            s = d["summary"]
            c = s["cancel_ms"] or {}
            # time of the barge-in decision; older runs logged the echo-rejected start instead
            v = s.get("vad_detect_ms") or {}
            if v.get("p50") is not None and v["p50"] < 0:
                v = {}
            rows.append(
                f"| {name} | {s['interrupted']}/{s['runs']} | {f(c.get('p50'))} | {f(c.get('p90'))} | {f(c.get('p95'))} | {f(c.get('max'))} | "
                f"{f(100 * s['under_150ms'] if s['under_150ms'] is not None else None)} % | {f(v.get('p50'))} |"
            )
    if rows:
        out += [
            "Barge-in: true onset of the interrupting speech → `flush` received by the client (ms):",
            "",
            "| condition | interrupted | p50 | p90 | p95 | max | under 150 ms | of which VAD decision (p50) |",
            "|---|---|---|---|---|---|---|---|",
            *rows,
            "",
        ]
    if e:
        s = e["summary"]
        out += [
            f"False barge-ins with the reply leaking into the mic at −25 dB: **{s['false_barge_ins']}** over {s['reply_audio_s']:.0f} s of reply audio ({s['runs']} runs).",
            "",
        ]
    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    labels = sys.argv[1:] or ["cpu_speech_fake_vlm"]
    text = REPORT.read_text()
    for label in labels:
        start, end = f"<!-- turn:{label}:start -->", f"<!-- turn:{label}:end -->"
        body = f"{start}\n{block(label)}{end}"
        if start in text:
            a, b = text.index(start), text.index(end) + len(end)
            text = text[:a] + body + text[b:]
        else:
            raise SystemExit(f"marker {start} not in {REPORT}: place it where the block should go")
        print(f"updated {label}")
    REPORT.write_text(text)


if __name__ == "__main__":
    main()
