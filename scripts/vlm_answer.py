"""Answer the visual-benchmark questions with a local VLM (vLLM offline API, one GPU).

Runs in .venv-vllm, inside a Slurm allocation:

    srun --gres=gpu:1 ... .venv-vllm/bin/python scripts/vlm_answer.py \
        --requests results/raw/visual_eval/requests.jsonl --out results/raw/visual_eval

Two passes:
1. timing: for each strategy, a few requests from episodes no other strategy has used yet
   in this process, one at a time with max_tokens=1, so every image goes through the
   vision encoder (no multimodal cache hits). Gives time to first token vs image count.
2. answers: every request in one batch, greedy decoding, up to 48 tokens.

Writes answers.jsonl (id, answer, prompt_tokens) and timing.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    "You are a voice assistant looking through the user's webcam during a live call. "
    "You get frames from the last seconds, oldest first, each labelled with how long ago it was captured. "
    "Answer the question in one short sentence."
)


def messages(req: dict) -> list[dict]:
    content: list[dict] = []
    for im in req["images"]:
        label = "Current frame:" if im["age_s"] < 0.25 else f"Frame from {im['age_s']:.0f} s ago:"
        data = base64.b64encode((ROOT / im["path"]).read_bytes()).decode()
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    content.append({"type": "text", "text": req["question"]})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(ROOT / "results/raw/visual_eval/requests.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/raw/visual_eval"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--timing-per-strategy", type=int, default=4)
    ap.add_argument("--gpu-util", type=float, default=0.5, help="share of GPU memory vLLM may reserve")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    reqs = [json.loads(line) for line in Path(a.requests).read_text().splitlines()]
    max_images = max(len(r["images"]) for r in reqs)
    t0 = time.time()
    llm = LLM(
        model=a.model,
        max_model_len=a.max_model_len,
        limit_mm_per_prompt={"image": max_images},
        enable_extensible_kv_cache=False,  # its GPU virtual-memory probe hangs on this driver (docs/REPORT.md)
        # 0.5: the GPU Slurm hands out may still hold memory from other processes (job 7874
        # failed with 0.85 when 40 of 192 GB were in use); the 2B/8B models need far less
        gpu_memory_utilization=a.gpu_util,
        seed=0,
    )
    load_s = time.time() - t0
    print(f"model loaded in {load_s:.0f} s", flush=True)

    one = SamplingParams(max_tokens=1, temperature=0.0)
    # text-only prompt length: lets the scorer turn prompt tokens into image tokens
    text_only = llm.chat(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": reqs[0]["question"]}]},
        ],
        one,
        use_tqdm=False,
    )
    text_only_tokens = len(text_only[0].prompt_token_ids)
    warm = next(r for r in reqs if r["strategy"] == "latest")
    llm.chat(messages(warm), one, use_tqdm=False)  # warm-up (compile, first allocation)

    # 1. timing on episodes not seen yet by this process
    strategies = sorted({r["strategy"] for r in reqs})
    episodes = sorted({r["episode"] for r in reqs} - {warm["episode"]})
    random.Random(0).shuffle(episodes)
    ttft: dict[str, dict] = {}
    for s in strategies:
        times = []
        for _ in range(a.timing_per_strategy):
            if not episodes:
                break
            ep = episodes.pop()
            r = next(r for r in reqs if r["strategy"] == s and r["episode"] == ep)
            t = time.perf_counter()
            llm.chat(messages(r), one, use_tqdm=False)
            times.append((time.perf_counter() - t) * 1000)
        if times:
            ttft[s] = {"p50": round(statistics.median(times), 1), "n": len(times), "images": len(r["images"])}
            print(f"TTFT {s:<11} {ttft[s]}", flush=True)

    # 2. all answers in one batch
    t = time.time()
    outs = llm.chat(
        [messages(r) for r in reqs], SamplingParams(max_tokens=48, temperature=0.0), use_tqdm=True
    )
    batch_s = time.time() - t
    out_dir = Path(a.out)
    with (out_dir / "answers.jsonl").open("w") as f:
        for r, o in zip(reqs, outs, strict=True):
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "answer": o.outputs[0].text.strip(),
                        "prompt_tokens": len(o.prompt_token_ids),
                    }
                )
                + "\n"
            )
    (out_dir / "timing.json").write_text(
        json.dumps(
            {
                "model": a.model,
                "load_s": round(load_s, 1),
                "text_only_prompt_tokens": text_only_tokens,
                "ttft_ms": ttft,
                "batch_s": round(batch_s, 1),
                "requests": len(reqs),
                "note": "TTFT: one request at a time, max_tokens=1, images not seen before by this process",
            },
            indent=1,
        )
        + "\n"
    )
    print(f"answered {len(reqs)} requests in {batch_s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
