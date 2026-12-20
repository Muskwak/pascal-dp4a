"""
Accuracy Verification & Pascal sm_61 Speed Benchmark for our Custom Flash-Linear-Attention
(Gated DeltaNet Forward + Backward + Single-Token Decode + Causal Conv1D Update) Kernels
against HuggingFace Qwen3.5 PyTorch Reference Implementations.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pascal_dp4a.fla_ops import (
    gp102_causal_conv1d_update_wrapper,
    gp102_gated_delta_rule,
    load_pascal_fla_ext,
)


def bench(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=1, help="CUDA device index (1=GTX 1070 while P40 is busy)")
    args = parser.parse_args()

    dev = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(dev)
    print(f"Benchmarking Pascal sm_61 FLA on {dev}: {torch.cuda.get_device_name(dev)}", flush=True)

    print("Compiling pascal_fla_ext (sm_61)...", flush=True)
    load_pascal_fla_ext(verbose=False)
    print("Compiled successfully!\n", flush=True)

    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        causal_conv1d_update as hf_conv_update,
        torch_chunk_gated_delta_rule as hf_chunk_gdr,
        torch_recurrent_gated_delta_rule as hf_rec_gdr,
    )

    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # 1. Exact Forward + Backward Numerical Verification (Qwen3.5-4B GVA!)
    #    H_k=16, H_v=32, D_k=128, D_v=128, T=96 (non-multiple of 64!)
    # ------------------------------------------------------------------
    B, T, Hk, Hv, D = 2, 96, 16, 32, 128
    q0 = torch.randn(B, T, Hk, D, device=dev, dtype=torch.float32)
    k0 = torch.randn(B, T, Hk, D, device=dev, dtype=torch.float32)
    v0 = torch.randn(B, T, Hv, D, device=dev, dtype=torch.float32)
    g0 = -F.softplus(torch.randn(B, T, Hv, device=dev, dtype=torch.float32) - 1.5)
    b0 = torch.sigmoid(torch.randn(B, T, Hv, device=dev, dtype=torch.float32))
    s0 = torch.randn(B, Hv, D, D, device=dev, dtype=torch.float32) * 0.1
    do = torch.randn(B, T, Hv, D, device=dev, dtype=torch.float32)
    dfs = torch.randn(B, Hv, D, D, device=dev, dtype=torch.float32) * 0.1

    def _run_pair(fn, with_init: bool):
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        g = g0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        st = s0.clone().requires_grad_(True) if with_init else None
        out, fs = fn(q, k, v, g, b, initial_state=st, output_final_state=True, use_qk_l2norm_in_kernel=True)
        loss = (out * do).sum() + (fs * dfs).sum()
        loss.backward()
        return out.detach(), fs.detach(), [q.grad, k.grad, v.grad, g.grad, b.grad, st.grad if st is not None else None]

    out_ref, fs_ref, grads_ref = _run_pair(hf_chunk_gdr, with_init=True)
    out_pas, fs_pas, grads_pas = _run_pair(gp102_gated_delta_rule, with_init=True)

    print("=== 1. EXACT NUMERICAL ACCURACY (T=96, Hk=16, Hv=32, D=128, L2Norm + InitState + FinalState) ===")
    print(f"  Fwd Out MaxDiff:   {(out_ref - out_pas).abs().max().item():.2e}  CosSim={F.cosine_similarity(out_ref.flatten(), out_pas.flatten(), dim=0).item():.6f}")
    print(f"  FinalState MaxDiff:{(fs_ref - fs_pas).abs().max().item():.2e}  CosSim={F.cosine_similarity(fs_ref.flatten(), fs_pas.flatten(), dim=0).item():.6f}")
    for nm, gr, gp in zip(["dQ", "dK", "dV", "dG", "dBeta", "dInitState"], grads_ref, grads_pas):
        md = (gr - gp).abs().max().item()
        cs = F.cosine_similarity(gr.flatten(), gp.flatten(), dim=0).item()
        print(f"  Bwd {nm:10s} MaxDiff={md:.2e}  CosSim={cs:.6f}")

    # Also test hard-forget-gate fallback (g = -12.0!)
    g_hard = g0.clone()
    g_hard[:, 20, :] = -12.0
    q1 = q0.clone().requires_grad_(True)
    k1 = k0.clone().requires_grad_(True)
    v1 = v0.clone().requires_grad_(True)
    gh1 = g_hard.clone().requires_grad_(True)
    b1 = b0.clone().requires_grad_(True)
    o_r, _ = hf_chunk_gdr(q1, k1, v1, gh1, b1, use_qk_l2norm_in_kernel=True)
    (o_r * do).sum().backward()
    q2 = q0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    gh2 = g_hard.clone().requires_grad_(True)
    b2 = b0.clone().requires_grad_(True)
    o_p, _ = gp102_gated_delta_rule(q2, k2, v2, gh2, b2, use_qk_l2norm_in_kernel=True)
    (o_p * do).sum().backward()
    print(f"  Hard-Reset (g=-12) Fwd MaxDiff={(o_r - o_p).abs().max().item():.2e}  dQ CosSim={F.cosine_similarity(q1.grad.flatten(), q2.grad.flatten(), dim=0).item():.6f}  dG CosSim={F.cosine_similarity(gh1.grad.flatten(), gh2.grad.flatten(), dim=0).item():.6f}")

    # Test single-token causal_conv1d_update accuracy & speed
    Bc, Cc, Wc = 8, 8192, 4
    xc = torch.randn(Bc, Cc, 1, device=dev)
    st_r = torch.randn(Bc, Cc, Wc, device=dev)
    st_p = st_r.clone()
    wc = torch.randn(Cc, Wc, device=dev)
    y_cr = hf_conv_update(xc, st_r, wc, None, activation="silu")
    y_cp = gp102_causal_conv1d_update_wrapper(xc, st_p, wc, None, activation="silu")
    print(f"  Conv1D Update MaxDiff={(y_cr - y_cp).abs().max().item():.2e}  StateMaxDiff={(st_r - st_p).abs().max().item():.2e}\n")

    # ------------------------------------------------------------------
    # 2. Speed Benchmarks on Real Qwen3.5-4B Shapes!
    # ------------------------------------------------------------------
    print("=== 2. SPEED BENCHMARK: Qwen3.5-4B Gated DeltaNet (Hk=16, Hv=32, D=128) ===")
    print(f"{'Workload':34s} {'PyTorch Ref (ms)':>16s} {'Pascal FLA (ms)':>16s} {'Speedup':>10s}")
    print("-" * 80)

    # (a) Single-token cached decode (T=1, B=1 and B=8)
    for bd in (1, 4, 8):
        qd = torch.randn(bd, 1, Hk, D, device=dev)
        kd = torch.randn(bd, 1, Hk, D, device=dev)
        vd = torch.randn(bd, 1, Hv, D, device=dev)
        gd = -F.softplus(torch.randn(bd, 1, Hv, device=dev))
        btd = torch.sigmoid(torch.randn(bd, 1, Hv, device=dev))
        std = torch.randn(bd, Hv, D, D, device=dev) * 0.1
        t_ref = bench(lambda: hf_rec_gdr(qd, kd, vd, gd, btd, initial_state=std, output_final_state=True, use_qk_l2norm_in_kernel=True), warmup=5, iters=30)
        t_pas = bench(lambda: gp102_gated_delta_rule(qd, kd, vd, gd, btd, initial_state=std, output_final_state=True, use_qk_l2norm_in_kernel=True), warmup=5, iters=30)
        print(f"{f'Decode T=1, B={bd} (Fwd)':34s} {t_ref:16.3f} {t_pas:16.3f} {t_ref/t_pas:9.2f}x")

    # (b) Conv1D decode update (B=8, C=8192, W=4)
    t_cr = bench(lambda: hf_conv_update(xc, st_r, wc, None, activation="silu"), warmup=10, iters=50)
    t_cp = bench(lambda: gp102_causal_conv1d_update_wrapper(xc, st_p, wc, None, activation="silu"), warmup=10, iters=50)
    print(f"{'Conv1D Decode Update (B=8,C=8192)':34s} {t_cr:16.3f} {t_cp:16.3f} {t_cr/t_cp:9.2f}x")

    # (c) Prefill / Embedding Forward (B=8 T=384, B=4 T=512, B=2 T=1024, B=1 T=2048)
    for bp, tp in [(8, 384), (4, 512), (2, 1024), (1, 2048)]:
        qp = torch.randn(bp, tp, Hk, D, device=dev)
        kp = torch.randn(bp, tp, Hk, D, device=dev)
        vp = torch.randn(bp, tp, Hv, D, device=dev)
        gp_t = -F.softplus(torch.randn(bp, tp, Hv, device=dev))
        btp = torch.sigmoid(torch.randn(bp, tp, Hv, device=dev))
        with torch.no_grad():
            t_ref = bench(lambda: hf_chunk_gdr(qp, kp, vp, gp_t, btp, use_qk_l2norm_in_kernel=True), warmup=3, iters=10)
            t_pas = bench(lambda: gp102_gated_delta_rule(qp, kp, vp, gp_t, btp, use_qk_l2norm_in_kernel=True), warmup=3, iters=10)
        print(f"{f'Prefill/Embed B={bp}, T={tp} (Fwd)':34s} {t_ref:16.3f} {t_pas:16.3f} {t_ref/t_pas:9.2f}x")

    # (d) Training Fwd + Bwd (B=4 T=384, B=1 T=1024)
    for bt_b, tt_b in [(4, 384), (1, 1024)]:
        qt = torch.randn(bt_b, tt_b, Hk, D, device=dev, requires_grad=True)
        kt = torch.randn(bt_b, tt_b, Hk, D, device=dev, requires_grad=True)
        vt = torch.randn(bt_b, tt_b, Hv, D, device=dev, requires_grad=True)
        gt = (-F.softplus(torch.randn(bt_b, tt_b, Hv, device=dev))).detach().requires_grad_(True)
        btt = torch.sigmoid(torch.randn(bt_b, tt_b, Hv, device=dev)).detach().requires_grad_(True)
        dot = torch.randn(bt_b, tt_b, Hv, D, device=dev)

        def _fb(fn):
            qt.grad = kt.grad = vt.grad = gt.grad = btt.grad = None
            o, _ = fn(qt, kt, vt, gt, btt, use_qk_l2norm_in_kernel=True)
            o.backward(dot)

        t_ref = bench(lambda: _fb(hf_chunk_gdr), warmup=2, iters=6)
        t_pas = bench(lambda: _fb(gp102_gated_delta_rule), warmup=2, iters=6)
        print(f"{f'Train Fwd+Bwd B={bt_b}, T={tt_b}':34s} {t_ref:16.3f} {t_pas:16.3f} {t_ref/t_pas:9.2f}x")


if __name__ == "__main__":
    main()
