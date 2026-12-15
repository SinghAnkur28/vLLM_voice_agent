import asyncio

import numpy as np
import pytest

from server.config import Settings
from server.events import AudioIn, EventBus, SpeechEnded, SpeechStarted
from server.ingest.vad import WINDOW, Segmenter, SileroModel, VadParams, VadStage, segments_from_probs
from tests.conftest import speech_pcm, with_silence


def run_probs(probs, params=None, kinds=("start", "end")):
    seg = Segmenter(params or VadParams())
    return [(i, d) for i, p in enumerate(probs) if (d := seg.update(p, (i + 1) * WINDOW)) and d[0] in kinds]


def test_segmenter_pause_and_resume():
    # speech, 3 silent windows (96 ms > pause_ms 64), speech again, then a long silence
    probs = [0.9] * 10 + [0.0] * 3 + [0.9] * 5 + [0.0] * 12
    kinds = ("start", "pause", "resume", "end")
    out = [d for _, d in run_probs(probs, kinds=kinds)]
    assert [d[0] for d in out] == ["start", "pause", "resume", "pause", "end"]
    assert out[1] == ("pause", 0, 10 * WINDOW, 12 * WINDOW)  # silence began at window 10; 2 windows = 64 ms
    assert out[3][2] == 18 * WINDOW and out[4][2] == 18 * WINDOW + 480


def test_segmenter_ignores_one_window_click():
    assert run_probs([0.0] * 10 + [0.95] + [0.0] * 10) == []


def test_segmenter_start_end_positions():
    probs = [0.0] * 10 + [0.9] * 20 + [0.0] * 12
    out = run_probs(probs)  # defaults: min_speech 64 ms (2 windows), hangover 200 ms, pad 30 ms
    (i1, start), (i2, end) = out
    assert start == ("start", 10 * WINDOW - 480, 12 * WINDOW)
    # silence starts at window 30 (sample 15360); the end fires on the first window that
    # completes >= 3200 samples of silence: window 36 ends at 18944
    assert end == ("end", 10 * WINDOW - 480, 30 * WINDOW + 480, 37 * WINDOW)
    assert (i1, i2) == (11, 36)


def test_segmenter_hysteresis_keeps_speech_between_thresholds():
    # 0.4 is below the start threshold (0.5) but above the exit threshold (0.35)
    probs = [0.9] * 5 + [0.4] * 20 + [0.0] * 10
    out = run_probs(probs)
    assert [d[0] for _, d in out] == ["start", "end"]
    assert out[1][1][2] == 25 * WINDOW + 480  # silence counted from the first window below 0.35


@pytest.fixture(scope="module")
def model():
    s = Settings(_env_file=None)
    if not s.vad_model_path.exists():
        pytest.skip("Silero model missing: run `make models`")
    return SileroModel(s.vad_model_path)


def test_silero_finds_the_utterance(model):
    pcm = with_silence(speech_pcm(), 1.0, 1.5)
    x = pcm.astype(np.float32) / 32768
    segs = segments_from_probs(model.stream().probs(x), VadParams())
    assert len(segs) == 1, segs
    start_s, end_s = segs[0]["start"] / 16000, segs[0]["end"] / 16000
    # by energy (frames within 30 dB of the speech level), speech in the fixture runs from
    # 0.55 s to 2.82 s; it opens with silence and ends with a quiet breath
    assert 1.55 - 0.1 <= start_s <= 1.55 + 0.05, start_s
    assert 3.82 - 0.05 <= end_s <= 3.82 + 0.15, end_s
    assert segs[0]["end_detect"] is not None


def test_stage_with_odd_chunk_sizes_matches_offline(model):
    pcm = with_silence(speech_pcm(), 1.0, 1.5)
    offline = segments_from_probs(model.stream().probs(pcm.astype(np.float32) / 32768), VadParams())

    async def main():
        bus = EventBus()
        stage = VadStage(bus, model, VadParams())
        sub = bus.subscribe(SpeechStarted, SpeechEnded, name="t")
        task = asyncio.create_task(stage.run())
        rng = np.random.default_rng(1)
        pos = 0
        while pos < len(pcm):
            n = int(rng.integers(100, 1500))
            part = pcm[pos : pos + n]
            bus.publish(AudioIn(seq=0, client_ts=0.0, sample0=pos, pcm=part.tobytes()))
            pos += len(part)
        await asyncio.sleep(0.5)
        bus.close()
        await task
        return [e async for e in sub]

    events = asyncio.run(main())
    starts = [e.start_sample for e in events if isinstance(e, SpeechStarted)]
    ends = [(e.start_sample, e.end_sample, e.detect_sample) for e in events if isinstance(e, SpeechEnded)]
    assert starts == [s["start"] for s in offline]
    assert ends == [(s["start"], s["end"], s["end_detect"]) for s in offline]
    assert all(e.lag_ms >= 0 for e in events)
