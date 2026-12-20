"""
Compile & Benchmark Pascal sm_61 DP4A (INT8 -> FP32) Training Kernels vs PyTorch FP32!
Runs cleanly on GTX 1070 (cuda:1) OR Tesla P40 (cuda:0) so you can benchmark without disturbing
an active job on the other GPU.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from pascal_dp4a import load_pascal_dp4a_ext
from pascal_dp4a.dp4a_linear import Dp4aFrozenLinear


def bench_ms(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile & benchmark sm_61 DP4A kernels")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index (default 0)")
    args = parser.parse_args()

    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    print(f"Benchmarking on cuda:{args.device} = {torch.cuda.get_device_name(dev)} (sm_{torch.cuda.get_device_capability(dev)[0]}{torch.cuda.get_device_capability(dev)[1]})")

    t0 = time.perf_counter()
    ext = load_pascal_dp4a_ext(verbose=False)
    print(f"Loaded/compiled pascal_dp4a_ext in {time.perf_counter() - t0:.1f}s!\n")

    # 1. Benchmark Linear Forward + Backward (Qwen3.5-4B / 9B typical hidden/MLP shapes)
    shapes = [
        (1024, 2560, 2560, "Attn Proj (Seq=1024, 2560->2560)"),
        (2048, 2560, 9216, "MLP Gate/Up (Seq=2048, 2560->9216)"),
        (2048, 9216, 2560, "MLP Down (Seq=2048, 9216->2560)"),
        (2048, 4096, 12288, "Qwen3.5-9B MLP (Seq=2048, 4096->12288)"),
    ]

    print(f"{'Shape':<40} | {'FP32 ms':>8} | {'cuB+vec4':>8} | {'GP102-128':>9} | {'Speedup':>7} | {'CosSim':>8} | {'GradCos':>8}")
    print("-" * 105)

    for M, K, N, label in shapes:
        lin = nn.Linear(K, N, bias=True, device=dev, dtype=torch.float32)
        lin.weight.requires_grad_(False)
        lin.bias.requires_grad_(False)

        dp4a_cub = Dp4aFrozenLinear(lin, use_cublas=True).to(dev)
        dp4a_cus = Dp4aFrozenLinear(lin, use_cublas=False).to(dev)

        x = torch.randn(M, K, device=dev, dtype=torch.float32, requires_grad=True)
        dy = torch.randn(M, N, device=dev, dtype=torch.float32)

        # Numerical accuracy check (forward + backward dX)
        y_ref = lin(x)
        dx_ref = torch.autograd.grad(y_ref, x, dy, retain_graph=False)[0]

        y_cub = dp4a_cub(x)
        dx_cub = torch.autograd.grad(y_cub, x, dy, retain_graph=False)[0]

        y_cus = dp4a_cus(x)
        cos_fwd = F.cosine_similarity(y_ref.flatten(), y_cub.flatten(), dim=0).item()
        cos_bwd = F.cosine_similarity(dx_ref.flatten(), dx_cub.flatten(), dim=0).item()
        cos_cus = F.cosine_similarity(y_ref.flatten(), y_cus.flatten(), dim=0).item()
        assert cos_fwd > 0.999 and cos_bwd > 0.999 and cos_cus > 0.999, f"Accuracy check failed: {cos_fwd}, {cos_bwd}, {cos_cus}"

        # Timing Forward + Backward (simulating LoRA frozen base fwd+bwd)
        def run_fp32():
            x.grad = None
            out = lin(x)
            out.backward(dy)

        def run_cub():
            x.grad = None
            out = dp4a_cub(x)
            out.backward(dy)

        def run_cus():
            x.grad = None
            out = dp4a_cus(x)
            out.backward(dy)

        ms_fp32 = bench_ms(run_fp32, warmup=5, iters=15)
        ms_cub = bench_ms(run_cub, warmup=5, iters=15)
        ms_cus = bench_ms(run_cus, warmup=5, iters=15)
        best_dp4a = min(ms_cub, ms_cus)
        speedup = ms_fp32 / best_dp4a
        print(
            f"{label:<40} | {ms_fp32:8.2f} | {ms_cub:8.2f} | {ms_cus:9.2f} | {speedup:6.2f}x | {cos_fwd:8.5f} | {cos_bwd:8.5f}"
        )

    # 2. Benchmark Fused Single-Kernel Pascal DP4A SageAttention-2 (BOTH QK^T + PV on DP4A!)
    print("\n--- Fused Pascal GP102 DP4A SageAttention-2 Forward (B=1, H=16, D=128, causal=True) ---")
    for S in (1024, 2048, 4096):
        B, H, D = 1, 16, 128
        Q = torch.randn(B, H, S, D, device=dev, dtype=torch.float32)
        K = torch.randn(B, H, S, D, device=dev, dtype=torch.float32)
        V = torch.randn(B, H, S, D, device=dev, dtype=torch.float32)
        sm_scale = 1.0 / math.sqrt(D)

        o_ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        o_dp4a = ext.dp4a_sage_attn_tiled_fwd(Q, K, V, sm_scale, True)
        cos_attn = F.cosine_similarity(o_ref.flatten(), o_dp4a.flatten(), dim=0).item()
        ms_sdpa = bench_ms(lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True), warmup=5, iters=12)
        ms_sage = bench_ms(lambda: ext.dp4a_sage_attn_tiled_fwd(Q, K, V, sm_scale, True), warmup=5, iters=12)
        print(
            f"S={S:4d} | PyTorch SDPA FP32: {ms_sdpa:7.2f} ms | GP102 DP4A SageAttn2: {ms_sage:7.2f} ms "
            f"| Speedup: {ms_sdpa/ms_sage:5.2f}x | CosSim: {cos_attn:.5f}"
        )

    # 3. Benchmark GP102 Fused Causal Conv1D + SiLU (Qwen3.5 DeltaNet layer: B=1, C=4096, L=2048, W=4)
    print("\n--- GP102 Fused Causal Conv1D + SiLU Fwd (B=1, C=4096, L=2048, W=4) ---")
    cx = torch.randn(1, 4096, 2048, device=dev, dtype=torch.float32)
    cw = torch.randn(4096, 4, device=dev, dtype=torch.float32)
    cb = torch.randn(4096, device=dev, dtype=torch.float32)

    def ref_conv1d_silu():
        y = F.conv1d(F.pad(cx, (3, 0)), cw.unsqueeze(1), cb, groups=4096)
        return F.silu(y)

    c_ref = ref_conv1d_silu()
    c_gp102 = ext.causal_conv1d_silu_fwd(cx, cw, cb)
    max_diff = (c_ref - c_gp102).abs().max().item()
    ms_cref = bench_ms(ref_conv1d_silu, warmup=5, iters=20)
    ms_cgp = bench_ms(lambda: ext.causal_conv1d_silu_fwd(cx, cw, cb), warmup=5, iters=20)
    print(f"PyTorch F.conv1d+SiLU: {ms_cref:.2f} ms | GP102 Fused Kernel: {ms_cgp:.2f} ms | Speedup: {ms_cref/ms_cgp:.2f}x | MaxDiff: {max_diff:.2e}")


if __name__ == "__main__":
    main()
