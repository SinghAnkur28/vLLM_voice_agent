"""vLLM smoke test on one GPU, using the offline API (opens no port).

Run inside a Slurm allocation with the vLLM venv, e.g.
    srun --gres=gpu:1 --time=00:20:00 --cpus-per-task=16 --mem=64G \
        .venv-vllm/bin/python scripts/smoke_vllm.py --model Qwen/Qwen3-VL-2B-Instruct

Measures, with one ~448 px image and a short question:
  - prefill + first token time ("TTFT") with a new image each run (image encoder runs every time)
  - the same with a repeated image (vLLM's multimodal/prefix cache can skip the encoder)
  - decode speed in tokens/s
and prints the model's answer so it can be checked against what is drawn in the image.
"""

from __future__ import annotations

import argparse
import base64
import io
import random
import statistics
import time


def make_image(word: str, color: str, size: int = 448, seed: int = 0):
    from PIL import Image, ImageDraw, ImageFont

    rnd = random.Random(seed)
    img = Image.new(
        "RGB", (size, size), (rnd.randint(200, 255), rnd.randint(200, 255), rnd.randint(200, 255))
    )
    d = ImageDraw.Draw(img)
    d.ellipse((40, 40, 200, 200), fill=color)
    try:
        font = ImageFont.load_default(size=72)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    d.text((40, 260), word, fill="black", font=font)
    # sprinkle noise so each seed gives a different image (defeats the multimodal cache)
    for _ in range(200):
        x, y = rnd.randrange(size), rnd.randrange(size)
        d.point((x, y), fill=(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)))
    return img


def data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def messages(img, question: str):
    return [
        {"role": "system", "content": "You are a voice assistant. Answer in one short spoken sentence."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url(img)}},
                {"type": "text", "text": question},
            ],
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--gpu-mem", type=float, default=0.25, help="fraction of GPU memory vLLM may use")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()

    import torch
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        limit_mm_per_prompt={"image": 2},
        enforce_eager=args.enforce_eager,
        # The extensible KV cache probes GPU virtual-memory mapping (hipMemSetAccess). With
        # the ROCm 10.1 runtime on this server's older amdgpu 6.8.5 driver, that probe hangs
        # forever in an ioctl. Classic profiling-based KV cache sizing works fine.
        enable_extensible_kv_cache=False,
    )
    load_s = time.perf_counter() - t0
    first = SamplingParams(max_tokens=1, temperature=0.0)
    q = "What shape and what word do you see, and what colour is the shape?"

    llm.chat(messages(make_image("WARM", "blue", seed=999), q), first, use_tqdm=False)  # warm-up

    def ttft(img) -> float:
        t = time.perf_counter()
        llm.chat(messages(img, q), first, use_tqdm=False)
        return (time.perf_counter() - t) * 1000

    fresh = [ttft(make_image("MUG", "red", seed=i)) for i in range(args.runs)]
    same_img = make_image("MUG", "red", seed=12345)
    ttft(same_img)
    cached = [ttft(same_img) for _ in range(args.runs)]

    t = time.perf_counter()
    out = llm.chat(
        messages(make_image("MUG", "red", seed=777), q),
        SamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True),
        use_tqdm=False,
    )
    gen_s = time.perf_counter() - t
    n_tok = len(out[0].outputs[0].token_ids)
    answer = (
        llm.chat(
            messages(make_image("MUG", "red", seed=4242), q),
            SamplingParams(max_tokens=40, temperature=0.0),
            use_tqdm=False,
        )[0]
        .outputs[0]
        .text
    )
    prompt_tokens = len(out[0].prompt_token_ids)

    def fmt(xs):
        return f"p50 {statistics.median(xs):.1f} ms, min {min(xs):.1f}, max {max(xs):.1f}"

    print("\n========== vLLM smoke test ==========")
    print(f"model           {args.model}")
    print(f"device          {torch.cuda.get_device_name(0)}  (torch {torch.__version__})")
    print(f"load + compile  {load_s:.1f} s")
    print(f"prompt tokens   {prompt_tokens} (1 image ~448 px + system + question)")
    print(f"TTFT new image  {fmt(fresh)}")
    print(f"TTFT same image {fmt(cached)}")
    print(
        f"decode          {n_tok} tokens in {gen_s * 1000:.0f} ms incl. prefill -> ~{n_tok / gen_s:.0f} tok/s"
    )
    print(f"answer          {answer.strip()!r}  (drawn: red circle, word MUG)")
    print()


if __name__ == "__main__":
    main()
