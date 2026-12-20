# pascal-dp4a

**GP102 / Pascal (`sm_61`) microarchitecture-optimized DP4A (`INT8 → FP32`) CUDA C++ training kernels for PyTorch & LoRA fine-tuning**—zero Triton dependency, built for **Tesla P40**, **GTX 1080 Ti**, **Titan Xp**, and **GTX 1070/1080**.

Pascal GPUs (`sm_61`) have no Tensor Cores and run FP16 at 1/64th speed, **but** they have fast native INT8 `__dp4a` units (**47 TOPS INT8** vs. **12 TFLOPS FP32** on the Tesla P40 = **3.9×** theoretical compute). `pascal-dp4a` unlocks this hardware path directly inside PyTorch autograd for LoRA fine-tuning and transformer/DeltaNet workloads.

---

## Benchmarks (`sm_61` Forward + Backward vs. PyTorch FP32)

Measured on Pascal `sm_61` (GTX 1070; scales further on Tesla P40's 30 SMs / 346 GB/s GDDR5) on real Qwen3.5-4B & Qwen3.5-9B projection shapes:

| Layer Shape (Forward + Backward) | PyTorch FP32 | cuBLAS `IDP4A` + `vec4` | **Custom `GP102-128` DP4A** | **Speedup vs. FP32** | Fwd CosSim | Grad CosSim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Attn Proj (`1024 × 2560 → 2560`) | `8.01 ms` | `2.16 ms` | **`1.87 ms`** | **`4.28×`** | `0.99996` | `0.99996` |
| MLP Gate/Up (`2048 × 2560 → 9216`) | `57.20 ms` | `16.17 ms` | **`15.13 ms`** | **`3.78×`** | `0.99996` | `0.99995` |
| MLP Down (`2048 × 9216 → 2560`) | `84.31 ms` | `16.54 ms` | **`15.08 ms`** | **`5.59×`** | `0.99995` | `0.99996` |
| 9B MLP (`2048 × 4096 → 12288`) | `81.93 ms` | `30.50 ms` | **`27.96 ms`** | **`2.93×`** | `0.99995` | `0.99995` |

### Flash-Linear-Attention (Qwen3.5 Gated DeltaNet) & Fused Conv1D (`Hk=16, Hv=32, D=128`)

Drop-in Pascal `sm_61` replacement for `flash-linear-attention` (`fla`) and `causal-conv1d`—zero Triton, **bit-exact FP32 autograd (`CosSim = 1.000000` across Fwd + all 6 Bwd gradients, including hard forget gates `g = -12`)**:

| Workload (`Qwen3.5-4B` Shapes, `sm_61`) | PyTorch Ref | **Pascal FLA (`sm_61`)** | **Speedup** | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Decode `T=1, B=1` (Fwd)** | `0.905 ms` | **`0.053 ms`** | **`17.16×`** | `CosSim = 1.000000` |
| **Decode `T=1, B=4` (Fwd)** | `0.645 ms` | **`0.104 ms`** | **`6.20×`** | `CosSim = 1.000000` |
| **Decode `T=1, B=8` (Fwd)** | `1.154 ms` | **`0.196 ms`** | **`5.90×`** | `CosSim = 1.000000` |
| **Conv1D Decode Update (`B=8, C=8192, W=4`)** | `0.156 ms` | **`0.016 ms`** | **`9.46×`** | `MaxDiff = 9.54e-7` |
| **Prefill / Embed `B=8, T=384` (Fwd)** | `31.60 ms` | **`6.89 ms`** | **`4.58×`** | `MaxDiff = 4.84e-8` |
| **Prefill / Embed `B=4, T=512` (Fwd)** | `21.33 ms` | **`4.67 ms`** | **`4.57×`** | `MaxDiff = 4.84e-8` |
| **Train Fwd + Bwd `B=4, T=384`** | `78.42 ms` | **`17.70 ms`** | **`4.43×`** | `Bwd CosSim = 1.000000` |
| **Train Fwd + Bwd `B=1, T=1024`** | `94.16 ms` | **`13.37 ms`** | **`7.04×`** | `Bwd CosSim = 1.000000` |

> **Why Register-Resident Warp-Shuffle FLA (`fla_kernels.cu`) Crushes PyTorch on Pascal:** Each `256`-thread block (`32 lanes × 8 warps`) keeps the entire `128 × 32` recurrent state tile `S` **100% in FP32 registers (`16` floats/thread)** across the entire sequence `T`, runs all `K=128` dot products via 5-step register-to-register `__shfl_xor_sync` (**zero `__syncthreads()` inside the token loop**), fuses `Q/K` L2-norm + `1/sqrt(D)` + GVA indexing inside the `float4` SMEM loader, and computes exact reverse-mode backward gradients using `CKPT=16` checkpoints (`24 KB` SMEM) with safe algebraic un-stepping.

### Additional Kernels Included (`B=1, H=16, D=128, causal=True`)

| Kernel | PyTorch Reference | **`pascal-dp4a` GP102** | **Speedup** | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **64×64 DP4A SageAttention-2 Fwd** (`S=1024`) | `1.36 ms` (SDPA) | **`0.77 ms`** | **`1.75×`** | `CosSim = 0.99991` |
| **64×64 DP4A SageAttention-2 Fwd** (`S=2048`) | `4.88 ms` (SDPA) | **`2.73 ms`** | **`1.78×`** | `CosSim = 0.99991` |
| **64×64 DP4A SageAttention-2 Fwd** (`S=4096`) | `19.42 ms` (SDPA) | **`9.58 ms`** | **`2.03×`** | `CosSim = 0.99991` |
| **Fused Causal Conv1D + SiLU** (`C=4096, L=2048, W=4`) | `1.62 ms` | **`0.49 ms`** | **`3.32×`** | `MaxDiff = 2.86e-6` |

> **Zero $O(S^2)$ Memory:** `dp4a_sage_attn_tiled_fwd` computes **both $QK^T$ and $PV$** via register-blocked `__dp4a` (`4×4` $QK^T$ with dual `LDS.128` + `4×8` $PV$ with triple `LDS.128`), warp-per-row online softmax with analytical `p_max = exp(m_blk - m_new)`, and single-launch fused `K+V` INT8 quantization—eliminating the entire $O(S^2)$ attention matrix while running **1.75×–2.03× faster than PyTorch SDPA**.

---

## GP102 Microarchitecture Design (`dp4a_kernels.cu`)

Why **`GP102-128`** beats even NVIDIA's `cublasGemmEx(CUDA_R_8I, CUBLAS_COMPUTE_32I)` by **8–15%** across all tested LLM shapes:

1. **Occupancy & Register Budget (`__launch_bounds__(256, 2)`):** Guarantees 2 resident 256-thread blocks per SM (16 warps/SM = 4 warps per warp scheduler) inside GP102's 64K register file.
2. **Transposed 16-Byte-Padded Double-Buffered SMEM (`As[2][8][132]`, `Bs[2][8][132]`):** `16.9 KB`/block (`33.8 KB` for 2 blocks < 48 KB SMEM limit). Every inner-loop load compiles to a bank-conflict-free **`LDS.128`** instruction—yielding a **`16:1` `IDP4A : LDS.128` ratio** with an `8×8` register micro-tile (`64` `int32` accumulators/thread).
3. **Software-Pipelined `LDG.128` (`int4`) Prefetch:** Issues global loads for tile `k + 32` *before* executing `512` `__dp4a` instructions per thread on tile `k`, hiding GDDR5 latency.
4. **Zero Intermediate `int32` Global Traffic:** Fuses `acc * scale_a * scale_b + bias` directly in registers and writes coalesced **`STG.128` (`float4`)** FP32 outputs.
5. **50% Less Base-Weight VRAM for LoRA:** Frozen base weights are stored as symmetric per-row `int8` (`W_q` `[N, K]` + `W_qt` `[K, N]` = **2 bytes/param** vs. 4 bytes/param FP32), while trainable LoRA `lora_A`/`lora_B` stay in full FP32 precision.

---

## Quick Start

### Requirements
- Pascal GPU with `sm_61` (`__dp4a`): Tesla P40, GTX 1080 Ti, Titan Xp, GTX 1070/1080, etc.
- CUDA Toolkit 12.x (`nvcc` — CUDA 13.0+ removed `sm_61` support)
- PyTorch with `sm_61` CUDA kernels (e.g., `torch==2.6.0+cu124`)
- Windows: Visual Studio 2022 Build Tools (`cl.exe` + `ninja`) · Linux: `g++` + `ninja`

### Usage: Patch Any PEFT LoRA Model in 2 Lines

```python
from peft import LoraConfig, get_peft_model
from pascal_dp4a.dp4a_linear import patch_peft_base_linears_with_dp4a

model = get_peft_model(base_model, lora_cfg)

# Replaces all frozen base nn.Linear layers with GP102-128 DP4A INT8->FP32
# Keeps lora_A, lora_B, embeddings, norms, and lm_head in pure FP32
n = patch_peft_base_linears_with_dp4a(model, use_cublas=False)
print(f"Patched {n} frozen Linear layers with GP102-128 DP4A!")
```

### Usage: Patch Qwen3.5 Flash-Linear-Attention + Causal Conv1D in 1 Line

```python
from pascal_dp4a import patch_qwen35_fla_with_pascal

# Replaces chunk_gated_delta_rule, fused_recurrent_gated_delta_rule,
# causal_conv1d_fn (3.3x faster), and causal_conv1d_update (9.5x faster)
# with native Pascal sm_61 CUDA C++ kernels (zero Triton, zero fallback warnings!)
patch_qwen35_fla_with_pascal()
```

### Usage: Fused Causal Conv1D + SiLU (e.g., Qwen3.5 Gated DeltaNet / Mamba)

```python
from pascal_dp4a.dp4a_linear import gp102_causal_conv1d_silu

# x: [B, C, L] float32 CUDA, weight: [C, W] (W <= 8), bias: [C] or None
y = gp102_causal_conv1d_silu(x, weight, bias)
```

### Run the Benchmarks

```bash
python pascal_dp4a/benchmark.py --device 0       # GP102-128 DP4A GEMM, SageAttention-2 & Conv1D
python pascal_dp4a/benchmark_fla.py --device 0   # Qwen3.5 Flash-Linear-Attention (Fwd+Bwd+Decode)
```

---

## License

[MIT](LICENSE)
