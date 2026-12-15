"""GPU smoke test for a PyTorch ROCm (or CUDA) install. Run inside a Slurm allocation:

srun --gres=gpu:1 --time=00:05:00 --cpus-per-task=8 --mem=32G <venv>/bin/python scripts/smoke_gpu.py
"""

import sys
import time

import torch


def bench(fn, n: int) -> float:
    """Mean seconds per call, after warm-up (the first call of a shape loads/tunes kernels)."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


print(
    "python",
    sys.version.split()[0],
    "| torch",
    torch.__version__,
    "| hip",
    torch.version.hip,
    "| cuda",
    torch.version.cuda,
)
print("available", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
if not torch.cuda.is_available():
    sys.exit(2)
p = torch.cuda.get_device_properties(0)
print(
    "device", p.name, "| arch", getattr(p, "gcnArchName", "?"), "| memory GiB", round(p.total_memory / 2**30)
)

d = torch.device("cuda")
a = torch.randn(8192, 8192, device=d, dtype=torch.bfloat16)
print(f"bf16 GEMM 8192^3:           {2 * 8192**3 / bench(lambda: a @ a, 50) / 1e12:.0f} TFLOPS")
q = torch.randn(1, 32, 2048, 128, device=d, dtype=torch.bfloat16)
sdpa = torch.nn.functional.scaled_dot_product_attention
print(f"SDPA causal 2048x32x128:    {bench(lambda: sdpa(q, q, q, is_causal=True), 20) * 1e3:.2f} ms")
x = torch.randn(1, 4096, device=d, dtype=torch.bfloat16)
w = torch.randn(4096, 4096, device=d, dtype=torch.bfloat16)
print(f"GEMV 1x4096 @ 4096x4096:    {bench(lambda: x @ w, 2000) * 1e6:.1f} us")
print(f"elementwise add (launch):   {bench(lambda: x + x, 2000) * 1e6:.1f} us")
print("OK")
