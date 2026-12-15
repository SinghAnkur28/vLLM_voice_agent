"""Transport robustness test: break the WebSocket on purpose and check nothing is lost.

    make transport-test          (needs the server running: make run)

Scenarios, each in a fresh session, streaming real speech (LibriSpeech) at real time:

  baseline     no faults
  tcp_drops    the TCP connection is aborted (RST) 10 times at random moments
  blackhole    all traffic stops for 2 s and for 6 s without any close (a hung SSH tunnel)
  long_outage  traffic stops for 12 s, longer than the client's 10.2 s resend buffer
  video_flood  echo on, plus 30 fps of 150 kB frames for 10 s, to check that audio
               latency doesn't suffer from video load

For each scenario the session records a clip on the server, and the test compares it to
what was sent: with resume and resend, the server's audio must be bit-identical to the
source, and the VAD must make exactly the same decisions as in the fault-free baseline.
long_outage is the deliberate exception: the part beyond the resend buffer is lost and
must show up as zero-filled gap chunks, not as silent corruption.

The client is the Python replay client on the same host, so this tests the server and
protocol logic, not the laptop's network. Results: results/transport_test.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.replay_client import CHUNK, SR, ReplayClient, now_ns, read_token
from server.config import Settings
from server.metrics.timing import run_info

DATASET = ROOT / ".cache/datasets/librispeech_dev_clean_subset"
FIXTURE = ROOT / "tests/data/speech_8297-275154-0013.wav"


def speech_stream(seconds: float, seed: int = 0) -> bytes:
    """Utterances from the LibriSpeech subset with 0.8-2.5 s pauses, quiet noise floor."""
    import soundfile as sf

    rng = np.random.default_rng(seed)
    if (DATASET / "manifest.json").exists():
        utts = json.loads((DATASET / "manifest.json").read_text())["utterances"]
        order = rng.permutation(len(utts))
        load = lambda i: sf.read(DATASET / f"{utts[i]['id']}.flac", dtype="int16")[0]
    else:  # no dataset: loop the test fixture
        order = np.zeros(1000, dtype=int)
        load = lambda i: sf.read(FIXTURE, dtype="int16")[0]
    parts, n = [], 0
    target = int(seconds * SR)
    for i in order:
        gap = np.zeros(int(rng.uniform(0.8, 2.5) * SR), dtype=np.int16)
        parts += [gap, load(i)]
        n += len(gap) + len(parts[-1])
        if n >= target:
            break
    x = np.concatenate(parts)[:target].astype(np.int32)
    x += rng.normal(0, 20, len(x)).astype(np.int32)  # about -64 dBFS room noise
    return np.clip(x, -32768, 32767).astype("<i2").tobytes()


def pctl(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 2) if xs else None


def session_log(sid: str, log_dir: Path) -> list[dict]:
    files = sorted(log_dir.glob(f"*_{sid}.jsonl"))
    return [json.loads(line) for f in files for line in f.read_text().splitlines()]


async def run_scenario(
    name: str, url: str, token: str, pcm: bytes, clips_dir: Path, log_dir: Path, seed: int
) -> dict:
    rng = random.Random(seed)
    c = ReplayClient(url, token)
    await c.start()
    clip_id = f"tt_{time.strftime('%H%M%S')}_{name}"
    await c.send_json({"type": "record", "action": "start", "clip_id": clip_id})
    await c.wait_for(lambda m: m.get("type") == "record" and m.get("active"))
    if name == "video_flood":
        await c.send_json({"type": "config", "echo": True})

    n_chunks = len(pcm) // (2 * CHUNK)
    faults: list[dict] = []
    plan: dict[int, tuple] = {}
    cps = SR / CHUNK  # chunks per second
    if name == "tcp_drops":
        times = sorted(rng.sample(range(int(3 * cps), n_chunks - int(3 * cps), int(4 * cps)), 10))
        plan = {k: ("drop",) for k in times}
    elif name == "blackhole":
        plan = {int(10 * cps): ("blackhole", 2.0), int(25 * cps): ("blackhole", 6.0)}
    elif name == "long_outage":
        plan = {int(6 * cps): ("blackhole", 12.0)}

    flood_frame = bytes(150_000)
    flood = {"seq": 0, "task": None}

    async def flood_video() -> None:
        while True:
            await c.send_video(flood_frame, flood["seq"])
            flood["seq"] += 1
            await asyncio.sleep(1 / 30)

    async def on_chunk(k: int) -> None:
        if k in plan:
            kind, *arg = plan[k]
            faults.append(
                {
                    "kind": kind,
                    "at_chunk": k,
                    "at_s": round(k / cps, 2),
                    "arg": arg[0] if arg else None,
                    "t_ns": now_ns(),
                }
            )
            if kind == "drop":
                c.drop()
            else:
                c.blackhole(arg[0])
        if name == "video_flood" and k == int(5 * cps):
            flood["task"] = asyncio.create_task(flood_video())
        if name == "video_flood" and k == int(15 * cps) and flood["task"]:
            flood["task"].cancel()

    t0 = now_ns()
    await c.stream(pcm, speed=1.0, on_chunk=on_chunk)
    while c.reconnecting or not c.ready:
        await asyncio.sleep(0.05)
    await asyncio.sleep(1.0)  # let trailing VAD decisions arrive
    await c.send_json({"type": "record", "action": "stop"})
    rec = await c.wait_for(
        lambda m: m.get("type") == "record" and not m.get("active") and m.get("clip_id") == clip_id, 15
    )
    stats = await c.wait_for(
        lambda m: m.get("type") == "stats" and m.get("last_audio_seq") == n_chunks - 1, 10
    )
    wall_s = (now_ns() - t0) / 1e9
    sid = c.session
    await c.close()
    await asyncio.sleep(0.5)

    # what the server recorded vs what we sent
    clip_dir = clips_dir / clip_id
    with wave.open(str(clip_dir / "audio.wav")) as w:
        got = w.readframes(w.getnframes())
    sent = pcm[: n_chunks * 2 * CHUNK]
    got_a, sent_a = np.frombuffer(got, "<i2"), np.frombuffer(sent, "<i2")
    same_len = len(got_a) == len(sent_a)
    mismatched = int(np.count_nonzero(got_a != sent_a)) if same_len else None
    zero_filled = json.loads((clip_dir / "clip.json").read_text())["recording"]["zero_filled_samples"]
    shutil.rmtree(clip_dir)  # test output only

    log = session_log(sid, log_dir)
    detaches = [e for e in log if e["kind"] == "detach"]
    stall_detect = []
    for f in faults:
        if f["kind"] == "blackhole":
            # a stall detach belongs to this blackhole only if it happened during it
            until = f["t_ns"] + int((f["arg"] + 1.0) * 1e9)
            d = next(
                (e for e in detaches if e["reason"] == "stalled" and f["t_ns"] < e["t_ns"] < until), None
            )
            stall_detect.append(
                {
                    "blackhole_s": f["arg"],
                    "server_detected_after_s": round((d["t_ns"] - f["t_ns"]) / 1e9, 2) if d else None,
                }
            )
    vad_ends = [
        (e["start_sample"], e["end_sample"])
        for e in c.events
        if e.get("type") == "vad" and e.get("event") == "end"
    ]
    vad_lag = [e["lag_ms"] for e in c.events if e.get("type") == "vad"]
    rtts = [ms for _, ms in c.echo_rtt_ms]
    flood_lo, flood_hi = 5 * cps, 15 * cps
    res = {
        "scenario": name,
        "session": sid,
        "audio_s": round(n_chunks * CHUNK / SR, 1),
        "wall_s": round(wall_s, 1),
        "faults": [{k: v for k, v in f.items() if k != "t_ns"} for f in faults],
        "reconnects": len(c.reconnects),
        "reconnect_ms": [round(r["ms"]) for r in c.reconnects],  # client noticed the loss -> session resumed
        "reconnect_ms_p50": pctl([r["ms"] for r in c.reconnects], 50),
        "reconnect_ms_max": round(max((r["ms"] for r in c.reconnects), default=0)),
        "all_resumed": all(r["resumed"] for r in c.reconnects),
        "chunks_resent": sum(r["resent"] for r in c.reconnects),
        "server_stall_detect_s": stall_detect,
        "server": {
            k: stats[k]
            for k in (
                "audio_frames",
                "audio_seq_gaps",
                "filled_chunks",
                "dup_chunks",
                "bad_frames",
                "attaches",
                "stalls",
                "video_frames",
            )
        },
        "recording": {
            "same_length": same_len,
            "samples_mismatched": mismatched,
            "zero_filled_samples": zero_filled,
            "frames": rec.get("frames"),
        },
        "vad_segments": len(vad_ends),
        "vad_ends": vad_ends,
        "vad_lag_ms_p50": pctl(vad_lag, 50),
        "vad_lag_ms_max": round(max(vad_lag), 2) if vad_lag else None,
    }
    if rtts:
        in_flood = [ms for seq, ms in c.echo_rtt_ms if flood_lo <= seq < flood_hi]
        outside = [ms for seq, ms in c.echo_rtt_ms if not flood_lo <= seq < flood_hi]
        res["echo_rtt_ms"] = {
            "no_flood_p50": pctl(outside, 50),
            "no_flood_p99": pctl(outside, 99),
            "flood_p50": pctl(in_flood, 50),
            "flood_p99": pctl(in_flood, 99),
            "flood_frames_sent": flood["seq"],
            "flood_mbit_s": round(flood["seq"] * len(flood_frame) * 8 / 10 / 1e6, 1),
        }
    return res


async def main_async(a: argparse.Namespace) -> dict:
    settings = Settings()
    token = read_token()
    lengths = {"baseline": 60, "tcp_drops": 60, "blackhole": 45, "long_outage": 30, "video_flood": 20}
    names = a.only or list(lengths)
    master = speech_stream(60.0, seed=a.seed)
    results = []
    for name in names:
        pcm = master[: int(lengths[name] * SR) * 2]
        print(f"[transport] {name}: {lengths[name]} s of audio ...", file=sys.stderr, flush=True)
        r = await run_scenario(name, a.url, token, pcm, settings.clips_dir, settings.session_log_dir, a.seed)
        results.append(r)
        print(
            f"[transport] {name}: reconnects {r['reconnects']} {r['reconnect_ms']} ms, gaps {r['server']['audio_seq_gaps']}, "
            f"mismatched samples {r['recording']['samples_mismatched']}, VAD segments {r['vad_segments']}",
            file=sys.stderr,
            flush=True,
        )
    by = {r["scenario"]: r for r in results}
    if "baseline" in by:
        base = by["baseline"]["vad_ends"]
        for r in results:
            # compare segments that end well before this scenario's (possibly shorter) stream ends
            cut = (r["audio_s"] - 1.0) * SR
            mine = [e for e in r["vad_ends"] if e[1] < cut]
            ref = [e for e in base if e[1] < cut]
            r["vad_identical_to_baseline"] = mine == ref if r["scenario"] != "long_outage" else None
    return {
        "run": run_info(url=a.url, seed=a.seed, when=time.strftime("%Y-%m-%dT%H:%M:%S%z")),
        "scenarios": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--only", nargs="*", choices=["baseline", "tcp_drops", "blackhole", "long_outage", "video_flood"]
    )
    ap.add_argument("--out", default=str(ROOT / "results/transport_test.json"))
    a = ap.parse_args()
    out = asyncio.run(main_async(a))
    for r in out["scenarios"]:
        r.pop("vad_ends")
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"[transport] wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
