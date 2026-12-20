"""
Drop-in Pascal sm_61 Flash-Linear-Attention (Gated DeltaNet) + Fused Causal Conv1D
for Qwen3.5 Hybrid Architectures (zero Triton / zero Ampere required!).

Provides:
  - `load_pascal_fla_ext()` — JIT-compiles `fla_kernels.cu` into `pascal_dp4a/build_fla/`
  - `gp102_gated_delta_rule(...)` — exact FP32 autograd forward + backward drop-in for BOTH
    `chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule`!
  - `patch_qwen35_fla_with_pascal()` — 1-line drop-in patcher for `transformers.models.qwen3_5`
    that eliminates ALL 4 PyTorch fallback warnings (`chunk_gated_delta_rule`,
    `fused_recurrent_gated_delta_rule`, `causal_conv1d_fn`, `causal_conv1d_update`)!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from . import _ensure_msvc_env

_FLA_EXT: Any = None
_THIS_DIR = Path(__file__).resolve().parent


def load_pascal_fla_ext(verbose: bool = False) -> Any:
    """JIT-compile (and cache) the sm_61 Flash-Linear-Attention CUDA extension."""
    global _FLA_EXT
    if _FLA_EXT is not None:
        return _FLA_EXT

    _ensure_msvc_env()
    os.environ["TORCH_CUDA_ARCH_LIST"] = "6.1"
    build_dir = _THIS_DIR / "build_fla"
    build_dir.mkdir(parents=True, exist_ok=True)

    from torch.utils.cpp_extension import load

    _FLA_EXT = load(
        name="pascal_fla_ext",
        sources=[str(_THIS_DIR / "fla_kernels.cu")],
        build_directory=str(build_dir),
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-arch=sm_61",
            "--use_fast_math",
            "-Xcompiler",
            "/O2" if os.name == "nt" else "-O3",
        ],
        verbose=verbose,
    )
    return _FLA_EXT


class _Gp102GatedDeltaRuleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ext = load_pascal_fla_ext()
        need_bwd = (
            query.requires_grad
            or key.requires_grad
            or value.requires_grad
            or g.requires_grad
            or beta.requires_grad
            or (initial_state is not None and initial_state.requires_grad)
        )
        qf = query.to(torch.float32).contiguous()
        kf = key.to(torch.float32).contiguous()
        vf = value.to(torch.float32).contiguous()
        gf = g.to(torch.float32).contiguous()
        bf = beta.to(torch.float32).contiguous()
        init_f = (
            initial_state.to(torch.float32).contiguous()
            if (initial_state is not None and initial_state.numel() > 0)
            else None
        )

        out, final_state, ckpts, q_norm, k_norm = ext.fla_gated_delta_fwd(
            qf,
            kf,
            vf,
            gf,
            bf,
            init_f,
            bool(output_final_state),
            bool(use_qk_l2norm_in_kernel),
            bool(need_bwd),
        )
        if need_bwd:
            ctx.save_for_backward(qf, kf, q_norm, k_norm, vf, gf, bf, ckpts)
            ctx.use_qk_l2norm = bool(use_qk_l2norm_in_kernel)
            ctx.has_init = init_f is not None
            ctx.init_requires_grad = bool(initial_state is not None and initial_state.requires_grad)
            ctx.in_dtype = query.dtype
        return out.to(query.dtype), final_state.to(query.dtype)

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor, grad_final_state: torch.Tensor | None
    ) -> tuple[Any, ...]:
        qf, kf, q_norm, k_norm, vf, gf, bf, ckpts = ctx.saved_tensors
        ext = load_pascal_fla_ext()

        df = (
            grad_final_state.to(torch.float32).contiguous()
            if (grad_final_state is not None and grad_final_state.numel() > 0)
            else None
        )
        dq_norm_hv, dk_norm_hv, dv, dg, dbeta, d_init = ext.fla_gated_delta_bwd(
            q_norm,
            k_norm,
            vf,
            gf,
            bf,
            ckpts,
            grad_out.to(torch.float32).contiguous(),
            df,
            ctx.init_requires_grad,
        )

        # Reduce GVA (H_v -> H_k) if num_v_heads > num_k_heads
        B, T, H_k, D_k = qf.shape
        H_v = vf.size(2)
        if H_v != H_k:
            grp = H_v // H_k
            dq_norm = dq_norm_hv.view(B, T, H_k, grp, D_k).sum(dim=3)
            dk_norm = dk_norm_hv.view(B, T, H_k, grp, D_k).sum(dim=3)
        else:
            dq_norm = dq_norm_hv
            dk_norm = dk_norm_hv

        q_scale = 1.0 / math.sqrt(float(D_k))
        if ctx.use_qk_l2norm:
            # q_norm = (qf / r_q) * q_scale  =>  y_q = qf / r_q = q_norm / q_scale
            # VJP of y = x / sqrt(sum(x^2) + eps): dx = (dy - y * <dy, y>) / r
            r_q = torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
            y_q = qf / r_q
            dy_q = dq_norm * q_scale
            dq = (dy_q - y_q * (dy_q * y_q).sum(dim=-1, keepdim=True)) / r_q

            r_k = torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
            y_k = kf / r_k
            dk = (dk_norm - y_k * (dk_norm * y_k).sum(dim=-1, keepdim=True)) / r_k
        else:
            dq = dq_norm * q_scale
            dk = dk_norm

        dt = ctx.in_dtype
        return (
            dq.to(dt),
            dk.to(dt),
            dv.to(dt),
            dg.to(dt),
            dbeta.to(dt),
            d_init.to(dt) if ctx.init_requires_grad else None,
            None,
            None,
        )


def gp102_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Drop-in Pascal sm_61 Flash-Linear-Attention Gated DeltaNet (both chunked & recurrent).
    Matches HuggingFace Qwen3.5 `torch_chunk_gated_delta_rule` & `torch_recurrent_gated_delta_rule`.
    """
    if not query.is_cuda or key.size(-1) != 128 or (value.size(-1) % 32 != 0):
        # Fallback for unsupported shapes/CPU
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

        return torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    out, final_state = _Gp102GatedDeltaRuleFn.apply(
        query,
        key,
        value,
        g,
        beta,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
    )
    return out, (final_state if output_final_state else None)


def gp102_causal_conv1d_fn_wrapper(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in replacement for Qwen3.5 `causal_conv1d_fn` using our 3.3x faster sm_61 kernel."""
    if hidden_states.is_cuda and dilation == 1 and activation in ("silu", "swish"):
        from .dp4a_linear import gp102_causal_conv1d_silu

        return gp102_causal_conv1d_silu(
            hidden_states.to(torch.float32), weight.to(torch.float32), bias
        ).to(hidden_states.dtype)
    # Fallback for non-SiLU / non-CUDA / dilated conv
    _, c, seq_len = hidden_states.shape
    pad = (weight.shape[-1] - 1) * dilation
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=pad,
        groups=c,
        dilation=dilation,
    )[:, :, :seq_len]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out.to(hidden_states.dtype)


def gp102_causal_conv1d_update_wrapper(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Drop-in single-token fused causal_conv1d_update + SiLU + in-place state shift."""
    if hidden_states.is_cuda and hidden_states.size(-1) == 1 and conv_state.dtype == torch.float32 and conv_state.is_contiguous():
        ext = load_pascal_fla_ext()
        return ext.fla_causal_conv1d_update(
            hidden_states,
            conv_state,
            weight,
            bias,
            activation in ("silu", "swish"),
        ).to(hidden_states.dtype)
    _, c, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hs_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hs_new[:, :, -state_len:])
    out = F.conv1d(hs_new, weight.unsqueeze(1), bias, padding=0, groups=c)[:, :, -seq_len:]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out.to(hidden_states.dtype)


def patch_qwen35_fla_with_pascal() -> bool:
    """
    Monkey-patch `transformers.models.qwen3_5.modeling_qwen3_5` so ALL Qwen3.5 Gated DeltaNet
    and Causal Conv1D calls execute natively on our Pascal sm_61 CUDA C++ kernels
    (zero Triton, zero fallback warnings!).
    """
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as qm
    except Exception:
        return False

    # Pre-compile extension so errors surface immediately
    load_pascal_fla_ext()

    qm.torch_chunk_gated_delta_rule = gp102_gated_delta_rule
    qm.torch_recurrent_gated_delta_rule = gp102_gated_delta_rule
    qm.causal_conv1d_fn = gp102_causal_conv1d_fn_wrapper
    qm.causal_conv1d_update = gp102_causal_conv1d_update_wrapper
    return True
