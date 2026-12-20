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

### Additional Kernels Included

| Kernel | PyTorch Reference | `pascal-dp4a` | Speedup | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Fused Causal Conv1D + SiLU** (`C=4096, L=2048, W=4`) | `1.63 ms` | **`0.51 ms`** | **`3.20×`** | `MaxDiff = 2.86e-6` |
| **32×32 SMEM-Tiled DP4A SageAttention Fwd** (`S=1024, D=128`) | `1.32 ms` (SDPA) | `5.70 ms` | `0.23×` (prototype) | `CosSim = 0.99997` |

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

### Usage: Fused Causal Conv1D + SiLU (e.g., Qwen3.5 Gated DeltaNet / Mamba)

```python
from pascal_dp4a.dp4a_linear import gp102_causal_conv1d_silu

# x: [B, C, L] float32 CUDA, weight: [C, W] (W <= 8), bias: [C] or None
y = gp102_causal_conv1d_silu(x, weight, bias)
```

### Run the Benchmark

```bash
python pascal_dp4a/benchmark.py --device 0
```

---

## License

[MIT](LICENSE)
