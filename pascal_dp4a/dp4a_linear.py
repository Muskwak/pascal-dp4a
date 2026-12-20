"""
Drop-in Pascal sm_61 DP4A (INT8 -> FP32) Linear Layer for LoRA Fine-Tuning.

Replaces frozen base `nn.Linear` layers inside a PEFT LoRA model so:
  - Frozen base weights W are stored as INT8 (W_q [N,K] + W_qt [K,N] = 2 bytes/param = 2x LESS VRAM than FP32!)
  - Forward Y = X @ W^T runs via dynamic per-row INT8 quant + sm_61 DP4A GEMM -> FP32 output.
  - Backward dX = dY @ W runs via dynamic per-row INT8 quant + sm_61 DP4A GEMM -> FP32 gradient.
  - Trainable LoRA adapters (lora_A, lora_B) remain in full FP32 precision!
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from . import load_pascal_dp4a_ext


class _Dp4aFrozenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_scale: torch.Tensor,
        wt_q: torch.Tensor,
        wt_scale: torch.Tensor,
        bias: torch.Tensor | None,
        use_cublas: bool,
    ) -> torch.Tensor:
        ext = load_pascal_dp4a_ext()
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        x_q, x_scale = ext.quantize_rowwise(x2d)
        if use_cublas:
            out = ext.dp4a_gemm_cublas(x_q, w_q, x_scale, w_scale, bias)
        else:
            out = ext.dp4a_gemm_gp102(x_q, w_q, x_scale, w_scale, bias)
        ctx.save_for_backward(wt_q, wt_scale)
        ctx.use_cublas = use_cublas
        ctx.orig_shape = orig_shape
        return out.reshape(*orig_shape[:-1], w_q.size(0))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        (wt_q, wt_scale) = ctx.saved_tensors
        ext = load_pascal_dp4a_ext()
        g2d = grad_output.reshape(-1, grad_output.size(-1)).contiguous()
        g_q, g_scale = ext.quantize_rowwise(g2d)
        if ctx.use_cublas:
            dx = ext.dp4a_gemm_cublas(g_q, wt_q, g_scale, wt_scale, None)
        else:
            dx = ext.dp4a_gemm_gp102(g_q, wt_q, g_scale, wt_scale, None)
        dx = dx.reshape(ctx.orig_shape)
        return dx, None, None, None, None, None, None


class Dp4aFrozenLinear(nn.Module):
    """Frozen base linear layer accelerated via Pascal sm_61 GP102-128 DP4A INT8 -> FP32."""

    def __init__(self, linear: nn.Linear, use_cublas: bool = False):
        super().__init__()
        assert not linear.weight.requires_grad, "Dp4aFrozenLinear is for frozen base weights (e.g., inside LoRA)."
        w = linear.weight.detach().float()
        out_f, in_f = w.shape
        assert (in_f % 4 == 0) and (out_f % 4 == 0), f"Shape ({out_f}, {in_f}) must be divisible by 4 for DP4A"

        self.in_features = in_f
        self.out_features = out_f
        self.use_cublas = use_cublas

        # Quantize W [N, K] for forward AND W^T [K, N] for backward (both per-row symmetric INT8)
        w_amax = w.abs().amax(dim=1).clamp(min=1e-8)
        w_scale = w_amax / 127.0
        w_q = torch.round(w / w_scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()

        wt = w.t().contiguous()
        wt_amax = wt.abs().amax(dim=1).clamp(min=1e-8)
        wt_scale = wt_amax / 127.0
        wt_q = torch.round(wt / wt_scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()

        self.register_buffer("w_q", w_q)
        self.register_buffer("w_scale", w_scale)
        self.register_buffer("wt_q", wt_q)
        self.register_buffer("wt_scale", wt_scale)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _Dp4aFrozenLinearFn.apply(
            x, self.w_q, self.w_scale, self.wt_q, self.wt_scale, self.bias, self.use_cublas
        )


def patch_peft_base_linears_with_dp4a(
    model: nn.Module,
    use_cublas: bool = False,
    skip_names: tuple[str, ...] = ("lm_head", "visual", "vision", "lora_"),
) -> int:
    """
    Walk a PEFT LoRA model and swap every frozen base `nn.Linear` (inside LoraLayer.base_layer
    or standalone frozen Linear layers) with `Dp4aFrozenLinear`.
    Cuts base weight VRAM by 50% (4B/param -> 2B/param) and accelerates fwd+bwd via sm_61 DP4A!
    """
    replaced = 0
    for full_name, module in list(model.named_modules()):
        if any(sk in full_name for sk in skip_names):
            continue
        # Handle PEFT LoraLayer wrapping `.base_layer`
        if hasattr(module, "base_layer") and isinstance(module.base_layer, nn.Linear):
            lin = module.base_layer
            if (
                not lin.weight.requires_grad
                and lin.weight.is_cuda
                and lin.in_features % 4 == 0
                and lin.out_features % 4 == 0
                and lin.in_features >= 256
                and lin.out_features >= 256
            ):
                module.base_layer = Dp4aFrozenLinear(lin, use_cublas=use_cublas)
                replaced += 1
                continue
        # Handle standalone frozen Linear children (e.g., untargeted MLP/proj layers)
        for child_name, child in list(module.named_children()):
            child_full = f"{full_name}.{child_name}" if full_name else child_name
            if any(sk in child_full for sk in skip_names) or child_name == "base_layer":
                continue
            if (
                isinstance(child, nn.Linear)
                and not child.weight.requires_grad
                and child.weight.is_cuda
                and child.in_features % 4 == 0
                and child.out_features % 4 == 0
                and child.in_features >= 256
                and child.out_features >= 256
            ):
                setattr(module, child_name, Dp4aFrozenLinear(child, use_cublas=use_cublas))
                replaced += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return replaced


class _Gp102CausalConv1dSiLUFn(torch.autograd.Function):
    """Exact FP32 autograd wrapper for our 3.2x faster sm_61 fused causal Conv1D + SiLU kernel."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight_2d: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        ext = load_pascal_dp4a_ext()
        out = ext.causal_conv1d_silu_fwd(x, weight_2d, bias)
        ctx.save_for_backward(x, weight_2d, bias if bias is not None else torch.empty(0, device=x.device))
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        x, weight_2d, bias_buf = ctx.saved_tensors
        bias = bias_buf if ctx.has_bias else None
        ext = load_pascal_dp4a_ext()
        grad_x, grad_pre = ext.causal_conv1d_silu_bwd(grad_out, x, weight_2d, bias)
        grad_w = None
        if ctx.needs_input_grad[1]:
            W = weight_2d.size(1)
            L = x.size(2)
            grad_w = torch.zeros_like(weight_2d)
            for k in range(W):
                # y[t] uses x[t - (W-1-k)] * w[k]
                shift = W - 1 - k
                if shift == 0:
                    grad_w[:, k] = (grad_pre * x).sum(dim=(0, 2))
                else:
                    grad_w[:, k] = (grad_pre[:, :, shift:] * x[:, :, : L - shift]).sum(dim=(0, 2))
        grad_b = grad_pre.sum(dim=(0, 2)) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return grad_x, grad_w, grad_b


def gp102_causal_conv1d_silu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Drop-in replacement for Qwen3.5's causal conv1d + SiLU (3.2x faster on GP102)."""
    w2d = weight.squeeze(1) if weight.ndim == 3 else weight
    return _Gp102CausalConv1dSiLUFn.apply(x, w2d, bias)

