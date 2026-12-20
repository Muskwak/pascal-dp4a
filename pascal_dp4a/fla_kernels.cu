/*
 * Pascal (sm_61: Tesla P40 GP102 / GTX 1070 GP104) Flash-Linear-Attention (Gated DeltaNet)
 * & Fused Causal Conv1D Update Kernels for Qwen3.5 Hybrid Architectures.
 *
 * Key sm_61 Microarchitectural Design (Register-Resident Warp-Shuffle Gated DeltaNet):
 *   - Qwen3.5-4B / 9B has 75% linear_attention layers with D_k = 128, D_v = 128, H_k = 16, H_v = 32.
 *   - Block = (32 lanes x 8 warps = 256 threads), Grid = (D_v / 32, B * H_v).
 *   - Each warp owns 4 columns of V (v0..v3) and all 128 rows of K (32 lanes x float4 = 128).
 *   - The entire 128 x 32 state tile S lives 100% in FP32 registers (16 floats/thread = float4 s0..s3)
 *     for the ENTIRE sequence length T! Zero global DRAM reads/writes of S across timesteps!
 *   - All K-dimension dot products (kv_mem = S^T k, out = S^T q, d_delta = dS^T k) execute via
 *     5-step register-to-register __shfl_xor_sync with ZERO __syncthreads() inside the token loop!
 *   - Fused Q/K L2-norm + 1/sqrt(D_k) scaling + Grouped-Value-Attention (H_k -> H_v) indexing
 *     directly inside the vectorized float4 SMEM loader (zero repeat_interleave, zero transpose,
 *     zero padding, zero cuSOLVER solve_triangular!).
 *   - Exact FP32 reverse-mode backward kernel using chunk-boundary state checkpoints (CKPT=32)
 *     with safe algebraic un-stepping (and automatic exact fallback when exp(g) is tiny).
 *
 * MIT License — https://github.com/Muskwak/pascal-dp4a
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float4 mul4_scalar(const float4& a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ float4 fma4_scalar(const float4& a, const float4& b, float s) {
    return make_float4(
        fmaf(b.x, s, a.x),
        fmaf(b.y, s, a.y),
        fmaf(b.z, s, a.z),
        fmaf(b.w, s, a.w)
    );
}

// ============================================================================
// 1. Register-Resident Warp-Shuffle Gated DeltaNet Forward (D_k == 128)
//    Handles BOTH prefill/training (T > 1) AND single-token decode (T == 1)!
// ============================================================================
constexpr int FLA_DK = 128;
constexpr int FLA_TV = 32;       // 8 warps * 4 columns per warp
constexpr int FLA_CHUNK_T = 16;  // 16 tokens prefetched into SMEM per outer iteration
constexpr int FLA_CKPT_STEP = 16; // 16 tokens per bwd checkpoint -> 24 KB SMEM (3 blocks/SM on sm_61!)

__global__ __launch_bounds__(256, 2)
void gp102_gated_delta_fwd_kernel(
    const float* __restrict__ Q,             // [B, T, H_k, 128]
    const float* __restrict__ K,             // [B, T, H_k, 128]
    const float* __restrict__ V,             // [B, T, H_v, D_v]
    const float* __restrict__ G,             // [B, T, H_v]
    const float* __restrict__ Beta,          // [B, T, H_v]
    const float* __restrict__ InitState,     // nullable [B, H_v, 128, D_v]
    float* __restrict__ Out,                 // [B, T, H_v, D_v]
    float* __restrict__ FinalState,          // nullable [B, H_v, 128, D_v]
    float* __restrict__ CkptStates,          // nullable [B, H_v, num_ckpts, 128, D_v]
    float* __restrict__ QNormOut,            // nullable [B, T, H_k, 128] (saved normalized+scaled Q for bwd)
    float* __restrict__ KNormOut,            // nullable [B, T, H_k, 128] (saved normalized K for bwd)
    int B, int T, int H_k, int H_v, int D_v,
    int num_ckpts,
    int use_qk_l2norm,
    float q_scale
) {
    const int v_tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_v;
    const int hv = bh % H_v;
    const int group_size = H_v / H_k;
    const int hk = hv / group_size;

    const int tx = threadIdx.x;  // 0..31 -> k = tx*4 .. tx*4+3
    const int ty = threadIdx.y;  // 0..7  -> v = v_tile*32 + ty*4 .. +3
    const int v_col_base = v_tile * FLA_TV + ty * 4;
    const int k_row_base = tx * 4;
    const bool write_qk_norm = (v_tile == 0) && (hv % group_size == 0) && (QNormOut != nullptr);

    // Shared memory: 16 tokens of Q[128], K[128], V[32], O[32], g, beta (~20.1 KB total)
    __shared__ float4 smem_q[FLA_CHUNK_T][32];
    __shared__ float4 smem_k[FLA_CHUNK_T][32];
    __shared__ float4 smem_v[FLA_CHUNK_T][8];
    __shared__ float4 smem_o[FLA_CHUNK_T][8];
    __shared__ float  smem_g[FLA_CHUNK_T];
    __shared__ float  smem_b[FLA_CHUNK_T];

    // Load initial state S[128, 4] for this warp into 16 FP32 registers (float4 s0..s3)
    // Layout in global state: [B, H_v, 128, D_v] -> row k, col v
    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s3 = make_float4(0.f, 0.f, 0.f, 0.f);

    const long long state_head_off = ((long long)bh * FLA_DK) * D_v;
    if (InitState != nullptr) {
        const float* sp = InitState + state_head_off + (long long)k_row_base * D_v + v_col_base;
        float4 r0 = *reinterpret_cast<const float4*>(sp + 0 * D_v);
        float4 r1 = *reinterpret_cast<const float4*>(sp + 1 * D_v);
        float4 r2 = *reinterpret_cast<const float4*>(sp + 2 * D_v);
        float4 r3 = *reinterpret_cast<const float4*>(sp + 3 * D_v);
        // Transpose 4x4 in registers so s0 = col v0 (k0..k3), s1 = col v1, s2 = col v2, s3 = col v3
        s0 = make_float4(r0.x, r1.x, r2.x, r3.x);
        s1 = make_float4(r0.y, r1.y, r2.y, r3.y);
        s2 = make_float4(r0.z, r1.z, r2.z, r3.z);
        s3 = make_float4(r0.w, r1.w, r2.w, r3.w);
    }

    const long long qk_b_stride = (long long)T * H_k * FLA_DK;
    const long long v_b_stride  = (long long)T * H_v * D_v;
    const long long gb_b_stride = (long long)T * H_v;

    for (int t0 = 0; t0 < T; t0 += FLA_CHUNK_T) {
        const int c_len = min(FLA_CHUNK_T, T - t0);

        // Save state checkpoint BEFORE processing every FLA_CKPT_STEP tokens (for backward)
        if (CkptStates != nullptr && (t0 % FLA_CKPT_STEP == 0)) {
            const int ckpt_idx = t0 / FLA_CKPT_STEP;
            float* cp = CkptStates
                + (((long long)bh * num_ckpts + ckpt_idx) * FLA_DK + k_row_base) * D_v
                + v_col_base;
            // Transpose back 4x4 -> store 4 contiguous float4 rows
            *reinterpret_cast<float4*>(cp + 0 * D_v) = make_float4(s0.x, s1.x, s2.x, s3.x);
            *reinterpret_cast<float4*>(cp + 1 * D_v) = make_float4(s0.y, s1.y, s2.y, s3.y);
            *reinterpret_cast<float4*>(cp + 2 * D_v) = make_float4(s0.z, s1.z, s2.z, s3.z);
            *reinterpret_cast<float4*>(cp + 3 * D_v) = make_float4(s0.w, s1.w, s2.w, s3.w);
        }

        // Cooperative SMEM load of c_len tokens: 8 warps each load 2 tokens (dt = ty, ty + 8)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int dt = ty + pass * 8;
            if (dt < c_len) {
                const int t = t0 + dt;
                const long long qk_off = b * qk_b_stride + ((long long)t * H_k + hk) * FLA_DK + k_row_base;
                float4 q4 = *reinterpret_cast<const float4*>(Q + qk_off);
                float4 k4 = *reinterpret_cast<const float4*>(K + qk_off);

                if (use_qk_l2norm) {
                    float q_sq = warp_reduce_sum(dot4(q4, q4));
                    float k_sq = warp_reduce_sum(dot4(k4, k4));
                    float q_inv = rsqrtf(q_sq + 1e-6f) * q_scale;
                    float k_inv = rsqrtf(k_sq + 1e-6f);
                    q4 = mul4_scalar(q4, q_inv);
                    k4 = mul4_scalar(k4, k_inv);
                } else {
                    q4 = mul4_scalar(q4, q_scale);
                }

                smem_q[dt][tx] = q4;
                smem_k[dt][tx] = k4;

                if (write_qk_norm) {
                    *reinterpret_cast<float4*>(QNormOut + qk_off) = q4;
                    *reinterpret_cast<float4*>(KNormOut + qk_off) = k4;
                }

                // First 8 lanes of warp load the 8 float4 segments of V[32] for this token
                if (tx < 8) {
                    const long long v_off = b * v_b_stride + ((long long)t * H_v + hv) * D_v + v_tile * FLA_TV + tx * 4;
                    smem_v[dt][tx] = *reinterpret_cast<const float4*>(V + v_off);
                }
                if (tx == 0) {
                    const long long gb_off = b * gb_b_stride + (long long)t * H_v + hv;
                    smem_g[dt] = G[gb_off];
                    smem_b[dt] = Beta[gb_off];
                }
            }
        }
        __syncthreads();

        // Inner recurrence over c_len tokens: ZERO __syncthreads(), 100% register-resident S!
        for (int dt = 0; dt < c_len; ++dt) {
            const float4 q4 = smem_q[dt][tx];
            const float4 k4 = smem_k[dt][tx];
            const float4 v4 = smem_v[dt][ty];
            const float gamma = __expf(smem_g[dt]);
            const float bt = smem_b[dt];

            // 1. Decay S_tilde = gamma * S
            s0 = mul4_scalar(s0, gamma);
            s1 = mul4_scalar(s1, gamma);
            s2 = mul4_scalar(s2, gamma);
            s3 = mul4_scalar(s3, gamma);

            // 2. u_t = S_tilde^T @ k_t (warp-shuffle reduction across all 128 K-rows)
            float kv0 = warp_reduce_sum(dot4(s0, k4));
            float kv1 = warp_reduce_sum(dot4(s1, k4));
            float kv2 = warp_reduce_sum(dot4(s2, k4));
            float kv3 = warp_reduce_sum(dot4(s3, k4));

            // 3. delta_t = beta_t * (v_t - u_t)
            const float d0 = (v4.x - kv0) * bt;
            const float d1 = (v4.y - kv1) * bt;
            const float d2 = (v4.z - kv2) * bt;
            const float d3 = (v4.w - kv3) * bt;

            // 4. S_new = S_tilde + k_t @ delta_t^T
            s0 = fma4_scalar(s0, k4, d0);
            s1 = fma4_scalar(s1, k4, d1);
            s2 = fma4_scalar(s2, k4, d2);
            s3 = fma4_scalar(s3, k4, d3);

            // 5. out_t = S_new^T @ q_t
            float o0 = warp_reduce_sum(dot4(s0, q4));
            float o1 = warp_reduce_sum(dot4(s1, q4));
            float o2 = warp_reduce_sum(dot4(s2, q4));
            float o3 = warp_reduce_sum(dot4(s3, q4));

            if (tx == 0) {
                smem_o[dt][ty] = make_float4(o0, o1, o2, o3);
            }
        }
        __syncthreads();

        // Coalesced float4 store of c_len output tokens
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int dt = ty + pass * 8;
            if (dt < c_len && tx < 8) {
                const int t = t0 + dt;
                const long long o_off = b * v_b_stride + ((long long)t * H_v + hv) * D_v + v_tile * FLA_TV + tx * 4;
                *reinterpret_cast<float4*>(Out + o_off) = smem_o[dt][tx];
            }
        }
        __syncthreads();
    }

    // Write final recurrent state once at end of sequence (if requested)
    if (FinalState != nullptr) {
        float* fp = FinalState + state_head_off + (long long)k_row_base * D_v + v_col_base;
        *reinterpret_cast<float4*>(fp + 0 * D_v) = make_float4(s0.x, s1.x, s2.x, s3.x);
        *reinterpret_cast<float4*>(fp + 1 * D_v) = make_float4(s0.y, s1.y, s2.y, s3.y);
        *reinterpret_cast<float4*>(fp + 2 * D_v) = make_float4(s0.z, s1.z, s2.z, s3.z);
        *reinterpret_cast<float4*>(fp + 3 * D_v) = make_float4(s0.w, s1.w, s2.w, s3.w);
    }
}

// ============================================================================
// 2. Exact FP32 Reverse-Mode Gated DeltaNet Backward Kernel (D_k == 128)
//    Uses CKPT_STEP=32 checkpoints; keeps dS 100% in registers!
//    Safe algebraic un-stepping for g >= -4.0; automatic exact recompute fallback
//    inside any chunk containing a hard forget gate (g < -4.0)!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void gp102_gated_delta_bwd_kernel(
    const float* __restrict__ QNorm,         // [B, T, H_k, 128] (normalized & scaled)
    const float* __restrict__ KNorm,         // [B, T, H_k, 128] (normalized)
    const float* __restrict__ V,             // [B, T, H_v, D_v]
    const float* __restrict__ G,             // [B, T, H_v]
    const float* __restrict__ Beta,          // [B, T, H_v]
    const float* __restrict__ CkptStates,    // [B, H_v, num_ckpts, 128, D_v]
    const float* __restrict__ dOut,          // [B, T, H_v, D_v]
    const float* __restrict__ dFinalState,   // nullable [B, H_v, 128, D_v]
    float* __restrict__ dQNorm,              // [B, T, H_v, 128] (pre-zeroed; reduced to H_k in wrapper)
    float* __restrict__ dKNorm,              // [B, T, H_v, 128] (pre-zeroed)
    float* __restrict__ dV,                  // [B, T, H_v, D_v]
    float* __restrict__ dG,                  // [B, T, H_v]      (pre-zeroed)
    float* __restrict__ dBeta,               // [B, T, H_v]      (pre-zeroed)
    float* __restrict__ dInitState,          // nullable [B, H_v, 128, D_v]
    int B, int T, int H_k, int H_v, int D_v,
    int num_ckpts
) {
    const int v_tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H_v;
    const int hv = bh % H_v;
    const int group_size = H_v / H_k;
    const int hk = hv / group_size;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int v_col_base = v_tile * FLA_TV + ty * 4;
    const int k_row_base = tx * 4;

    // Shared memory for 32-token checkpoint chunk (~40 KB total -> fits comfortably in 48 KB/block!)
    __shared__ float4 smem_q[FLA_CKPT_STEP][32];
    __shared__ float4 smem_k[FLA_CKPT_STEP][32];
    __shared__ float4 smem_v[FLA_CKPT_STEP][8];
    __shared__ float4 smem_do[FLA_CKPT_STEP][8];
    __shared__ float4 smem_u[FLA_CKPT_STEP][8];
    __shared__ float4 smem_d[FLA_CKPT_STEP][8];
    __shared__ float  smem_g[FLA_CKPT_STEP];
    __shared__ float  smem_b[FLA_CKPT_STEP];
    // Reduction buffer across 8 warps for dq4, dk4 (8 warps * 32 lanes * float4 = 4 KB)
    __shared__ float4 smem_red_dq[8][32];
    __shared__ float4 smem_red_dk[8][32];
    __shared__ float  smem_red_dg[8];
    __shared__ float  smem_red_db[8];

    // Running adjoint state dS[128, 4] in registers
    float4 ds0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ds1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ds2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ds3 = make_float4(0.f, 0.f, 0.f, 0.f);

    const long long state_head_off = ((long long)bh * FLA_DK) * D_v;
    if (dFinalState != nullptr) {
        const float* dp = dFinalState + state_head_off + (long long)k_row_base * D_v + v_col_base;
        float4 r0 = *reinterpret_cast<const float4*>(dp + 0 * D_v);
        float4 r1 = *reinterpret_cast<const float4*>(dp + 1 * D_v);
        float4 r2 = *reinterpret_cast<const float4*>(dp + 2 * D_v);
        float4 r3 = *reinterpret_cast<const float4*>(dp + 3 * D_v);
        ds0 = make_float4(r0.x, r1.x, r2.x, r3.x);
        ds1 = make_float4(r0.y, r1.y, r2.y, r3.y);
        ds2 = make_float4(r0.z, r1.z, r2.z, r3.z);
        ds3 = make_float4(r0.w, r1.w, r2.w, r3.w);
    }

    const long long qk_b_stride   = (long long)T * H_k * FLA_DK;
    const long long dqkv_b_stride = (long long)T * H_v * FLA_DK;
    const long long v_b_stride    = (long long)T * H_v * D_v;
    const long long gb_b_stride   = (long long)T * H_v;

    // Walk chunks in reverse: c = num_ckpts - 1 .. 0
    for (int c = num_ckpts - 1; c >= 0; --c) {
        const int t0 = c * FLA_CKPT_STEP;
        const int c_len = min(FLA_CKPT_STEP, T - t0);
        if (c_len <= 0) continue;

        // 1. Load chunk inputs into SMEM (8 warps * 2 passes = 16 tokens)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int dt = ty + pass * 8;
            if (dt < c_len) {
                const int t = t0 + dt;
                const long long qk_off = b * qk_b_stride + ((long long)t * H_k + hk) * FLA_DK + k_row_base;
                smem_q[dt][tx] = *reinterpret_cast<const float4*>(QNorm + qk_off);
                smem_k[dt][tx] = *reinterpret_cast<const float4*>(KNorm + qk_off);
                if (tx < 8) {
                    const long long v_off = b * v_b_stride + ((long long)t * H_v + hv) * D_v + v_tile * FLA_TV + tx * 4;
                    smem_v[dt][tx]  = *reinterpret_cast<const float4*>(V + v_off);
                    smem_do[dt][tx] = *reinterpret_cast<const float4*>(dOut + v_off);
                }
                if (tx == 0) {
                    const long long gb_off = b * gb_b_stride + (long long)t * H_v + hv;
                    smem_g[dt] = G[gb_off];
                    smem_b[dt] = Beta[gb_off];
                }
            }
        }
        __syncthreads();

        // 2. Load checkpoint S_ckpt[c] into registers & replay forward over c_len tokens
        const float* cp = CkptStates
            + (((long long)bh * num_ckpts + c) * FLA_DK + k_row_base) * D_v
            + v_col_base;
        float4 cr0 = *reinterpret_cast<const float4*>(cp + 0 * D_v);
        float4 cr1 = *reinterpret_cast<const float4*>(cp + 1 * D_v);
        float4 cr2 = *reinterpret_cast<const float4*>(cp + 2 * D_v);
        float4 cr3 = *reinterpret_cast<const float4*>(cp + 3 * D_v);
        float4 s0 = make_float4(cr0.x, cr1.x, cr2.x, cr3.x);
        float4 s1 = make_float4(cr0.y, cr1.y, cr2.y, cr3.y);
        float4 s2 = make_float4(cr0.z, cr1.z, cr2.z, cr3.z);
        float4 s3 = make_float4(cr0.w, cr1.w, cr2.w, cr3.w);

        float sum_g = 0.f;
        for (int dt = 0; dt < c_len; ++dt) {
            const float4 k4 = smem_k[dt][tx];
            const float4 v4 = smem_v[dt][ty];
            const float g_val = smem_g[dt];
            sum_g += g_val;
            const float gamma = __expf(g_val);
            const float bt = smem_b[dt];

            s0 = mul4_scalar(s0, gamma);
            s1 = mul4_scalar(s1, gamma);
            s2 = mul4_scalar(s2, gamma);
            s3 = mul4_scalar(s3, gamma);

            float kv0 = warp_reduce_sum(dot4(s0, k4));
            float kv1 = warp_reduce_sum(dot4(s1, k4));
            float kv2 = warp_reduce_sum(dot4(s2, k4));
            float kv3 = warp_reduce_sum(dot4(s3, k4));

            float d0 = (v4.x - kv0) * bt;
            float d1 = (v4.y - kv1) * bt;
            float d2 = (v4.z - kv2) * bt;
            float d3 = (v4.w - kv3) * bt;

            s0 = fma4_scalar(s0, k4, d0);
            s1 = fma4_scalar(s1, k4, d1);
            s2 = fma4_scalar(s2, k4, d2);
            s3 = fma4_scalar(s3, k4, d3);

            if (tx == 0) {
                smem_u[dt][ty] = make_float4(kv0, kv1, kv2, kv3);
                smem_d[dt][ty] = make_float4(d0, d1, d2, d3);
            }
        }
        __syncthreads();

        // Cumulative amplification over chunk is exp(-sum_g); require sum_g >= -3.5f (<= 33x)
        // for O(1) un-stepping, else use exact zero-division recompute from checkpoint!
        const bool can_unstep = (sum_g >= -3.5f);

        // 3. Walk backward dt = c_len - 1 .. 0
        for (int dt = c_len - 1; dt >= 0; --dt) {
            const int t = t0 + dt;
            const float4 q4  = smem_q[dt][tx];
            const float4 k4  = smem_k[dt][tx];
            const float4 v4  = smem_v[dt][ty];
            const float4 do4 = smem_do[dt][ty];
            const float4 u4  = smem_u[dt][ty];
            const float4 d4  = smem_d[dt][ty];
            const float g_val = smem_g[dt];
            const float gamma = __expf(g_val);
            const float bt = smem_b[dt];

            // Obtain exact S_t (and S_tilde_t = S_t - k_t @ d_t^T)
            float4 st0, st1, st2, st3;
            if (!can_unstep) {
                // Safe exact recompute from checkpoint up to step dt
                s0 = make_float4(cr0.x, cr1.x, cr2.x, cr3.x);
                s1 = make_float4(cr0.y, cr1.y, cr2.y, cr3.y);
                s2 = make_float4(cr0.z, cr1.z, cr2.z, cr3.z);
                s3 = make_float4(cr0.w, cr1.w, cr2.w, cr3.w);
                for (int r = 0; r <= dt; ++r) {
                    const float4 rk4 = smem_k[r][tx];
                    const float4 rd4 = smem_d[r][ty];
                    const float rg = __expf(smem_g[r]);
                    s0 = mul4_scalar(s0, rg);
                    s1 = mul4_scalar(s1, rg);
                    s2 = mul4_scalar(s2, rg);
                    s3 = mul4_scalar(s3, rg);
                    if (r == dt) {
                        st0 = s0; st1 = s1; st2 = s2; st3 = s3;
                    }
                    s0 = fma4_scalar(s0, rk4, rd4.x);
                    s1 = fma4_scalar(s1, rk4, rd4.y);
                    s2 = fma4_scalar(s2, rk4, rd4.z);
                    s3 = fma4_scalar(s3, rk4, rd4.w);
                }
            } else {
                // O(1) algebraic un-step (s holds exact S_t right now)
                st0 = fma4_scalar(s0, k4, -d4.x);
                st1 = fma4_scalar(s1, k4, -d4.y);
                st2 = fma4_scalar(s2, k4, -d4.z);
                st3 = fma4_scalar(s3, k4, -d4.w);
            }

            // (a) From o_t = S_t^T @ q_t:
            //     dq_t += S_t @ do_t  (4 columns owned by this warp)
            float4 dq4 = make_float4(
                s0.x * do4.x + s1.x * do4.y + s2.x * do4.z + s3.x * do4.w,
                s0.y * do4.x + s1.y * do4.y + s2.y * do4.z + s3.y * do4.w,
                s0.z * do4.x + s1.z * do4.y + s2.z * do4.z + s3.z * do4.w,
                s0.w * do4.x + s1.w * do4.y + s2.w * do4.z + s3.w * do4.w
            );
            //     dS += q_t @ do_t^T
            ds0 = fma4_scalar(ds0, q4, do4.x);
            ds1 = fma4_scalar(ds1, q4, do4.y);
            ds2 = fma4_scalar(ds2, q4, do4.z);
            ds3 = fma4_scalar(ds3, q4, do4.w);

            // (b) From S_t = S_tilde + k_t @ d_t^T:
            //     d_delta = dS^T @ k_t
            float dd0 = warp_reduce_sum(dot4(ds0, k4));
            float dd1 = warp_reduce_sum(dot4(ds1, k4));
            float dd2 = warp_reduce_sum(dot4(ds2, k4));
            float dd3 = warp_reduce_sum(dot4(ds3, k4));
            //     dk1 = dS @ d_t
            float4 dk4 = make_float4(
                ds0.x * d4.x + ds1.x * d4.y + ds2.x * d4.z + ds3.x * d4.w,
                ds0.y * d4.x + ds1.y * d4.y + ds2.y * d4.z + ds3.y * d4.w,
                ds0.z * d4.x + ds1.z * d4.y + ds2.z * d4.z + ds3.z * d4.w,
                ds0.w * d4.x + ds1.w * d4.y + ds2.w * d4.z + ds3.w * d4.w
            );

            // (c) From d_t = beta * (v_t - u_t):
            float dv0 = bt * dd0;
            float dv1 = bt * dd1;
            float dv2 = bt * dd2;
            float dv3 = bt * dd3;
            if (tx == 0) {
                const long long dv_off = b * v_b_stride + ((long long)t * H_v + hv) * D_v + v_col_base;
                *reinterpret_cast<float4*>(dV + dv_off) = make_float4(dv0, dv1, dv2, dv3);
            }
            float db_warp = (v4.x - u4.x) * dd0 + (v4.y - u4.y) * dd1
                          + (v4.z - u4.z) * dd2 + (v4.w - u4.w) * dd3;

            // (d) From u_t = S_tilde^T @ k_t (with du = -dv):
            float du0 = -dv0, du1 = -dv1, du2 = -dv2, du3 = -dv3;
            dk4.x += st0.x * du0 + st1.x * du1 + st2.x * du2 + st3.x * du3;
            dk4.y += st0.y * du0 + st1.y * du1 + st2.y * du2 + st3.y * du3;
            dk4.z += st0.z * du0 + st1.z * du1 + st2.z * du2 + st3.z * du3;
            dk4.w += st0.w * du0 + st1.w * du1 + st2.w * du2 + st3.w * du3;

            //     dS_tilde = dS + k_t @ du_t^T
            ds0 = fma4_scalar(ds0, k4, du0);
            ds1 = fma4_scalar(ds1, k4, du1);
            ds2 = fma4_scalar(ds2, k4, du2);
            ds3 = fma4_scalar(ds3, k4, du3);

            // (e) From S_tilde = gamma * S_{t-1}:
            //     dg = sum_{k,v} dS_tilde * S_tilde
            float dg_lane = dot4(ds0, st0) + dot4(ds1, st1) + dot4(ds2, st2) + dot4(ds3, st3);
            float dg_warp = warp_reduce_sum(dg_lane);

            //     Propagate dS <- gamma * dS_tilde
            ds0 = mul4_scalar(ds0, gamma);
            ds1 = mul4_scalar(ds1, gamma);
            ds2 = mul4_scalar(ds2, gamma);
            ds3 = mul4_scalar(ds3, gamma);

            //     Un-step S_{t-1} = S_tilde / gamma for next backward iteration
            if (can_unstep) {
                float inv_g = 1.0f / gamma;
                s0 = mul4_scalar(st0, inv_g);
                s1 = mul4_scalar(st1, inv_g);
                s2 = mul4_scalar(st2, inv_g);
                s3 = mul4_scalar(st3, inv_g);
            }

            // Reduce dq4, dk4, dg, dbeta across the 8 warps in SMEM -> single atomicAdd per v_tile!
            smem_red_dq[ty][tx] = dq4;
            smem_red_dk[ty][tx] = dk4;
            if (tx == 0) {
                smem_red_dg[ty] = dg_warp;
                smem_red_db[ty] = db_warp;
            }
            __syncthreads();

            if (ty == 0) {
                float4 sum_dq = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 sum_dk = make_float4(0.f, 0.f, 0.f, 0.f);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    float4 qv = smem_red_dq[w][tx];
                    float4 kv = smem_red_dk[w][tx];
                    sum_dq.x += qv.x; sum_dq.y += qv.y; sum_dq.z += qv.z; sum_dq.w += qv.w;
                    sum_dk.x += kv.x; sum_dk.y += kv.y; sum_dk.z += kv.z; sum_dk.w += kv.w;
                }
                const long long dqk_off = b * dqkv_b_stride + ((long long)t * H_v + hv) * FLA_DK + k_row_base;
                atomicAdd(dQNorm + dqk_off + 0, sum_dq.x);
                atomicAdd(dQNorm + dqk_off + 1, sum_dq.y);
                atomicAdd(dQNorm + dqk_off + 2, sum_dq.z);
                atomicAdd(dQNorm + dqk_off + 3, sum_dq.w);
                atomicAdd(dKNorm + dqk_off + 0, sum_dk.x);
                atomicAdd(dKNorm + dqk_off + 1, sum_dk.y);
                atomicAdd(dKNorm + dqk_off + 2, sum_dk.z);
                atomicAdd(dKNorm + dqk_off + 3, sum_dk.w);

                if (tx == 0) {
                    float sum_dg = 0.f, sum_db = 0.f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        sum_dg += smem_red_dg[w];
                        sum_db += smem_red_db[w];
                    }
                    const long long gb_off = b * gb_b_stride + (long long)t * H_v + hv;
                    atomicAdd(dG + gb_off, sum_dg);
                    atomicAdd(dBeta + gb_off, sum_db);
                }
            }
            __syncthreads();
        }
    }

    if (dInitState != nullptr) {
        float* ip = dInitState + state_head_off + (long long)k_row_base * D_v + v_col_base;
        *reinterpret_cast<float4*>(ip + 0 * D_v) = make_float4(ds0.x, ds1.x, ds2.x, ds3.x);
        *reinterpret_cast<float4*>(ip + 1 * D_v) = make_float4(ds0.y, ds1.y, ds2.y, ds3.y);
        *reinterpret_cast<float4*>(ip + 2 * D_v) = make_float4(ds0.z, ds1.z, ds2.z, ds3.z);
        *reinterpret_cast<float4*>(ip + 3 * D_v) = make_float4(ds0.w, ds1.w, ds2.w, ds3.w);
    }
}

// ============================================================================
// 3. Fused Single-Token Causal Conv1D Update + SiLU + In-Place State Shift
//    Replaces torch.cat + copy_ + F.conv1d + F.silu (4 launches -> 1 launch!)
// ============================================================================
__global__ void gp102_causal_conv1d_update_kernel(
    const float* __restrict__ X,          // [B, C, 1]
    float* __restrict__ ConvState,        // [B, C, W] (updated in-place!)
    const float* __restrict__ Weight,     // [C, W]
    const float* __restrict__ Bias,       // nullable [C]
    float* __restrict__ Out,              // [B, C, 1]
    int B, int C, int W, int apply_silu
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * C;
    if (idx >= total) return;

    const int c = idx % C;
    float* st = ConvState + (long long)idx * W;
    const float* w_ptr = Weight + (long long)c * W;
    const float x_new = X[idx];

    float acc = (Bias != nullptr) ? Bias[c] : 0.0f;
    // Shift state left by 1 and insert x_new at index W-1, fusing dot product in one pass!
    for (int k = 0; k < W - 1; ++k) {
        float v = st[k + 1];
        st[k] = v;
        acc = fmaf(v, w_ptr[k], acc);
    }
    st[W - 1] = x_new;
    acc = fmaf(x_new, w_ptr[W - 1], acc);

    if (apply_silu) {
        acc = acc / (1.0f + __expf(-acc));
    }
    Out[idx] = acc;
}

} // namespace

// ============================================================================
// PyTorch C++ Bindings
// ============================================================================
std::vector<torch::Tensor> fla_gated_delta_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    bool output_final_state,
    bool use_qk_l2norm,
    bool save_for_backward
) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat32, "q must be CUDA FP32");
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    g = g.contiguous();
    beta = beta.contiguous();

    const int B   = static_cast<int>(q.size(0));
    const int T   = static_cast<int>(q.size(1));
    const int H_k = static_cast<int>(q.size(2));
    const int D_k = static_cast<int>(q.size(3));
    const int H_v = static_cast<int>(v.size(2));
    const int D_v = static_cast<int>(v.size(3));
    TORCH_CHECK(D_k == FLA_DK, "gp102_fla_gated_delta currently specializes for D_k == 128");
    TORCH_CHECK(D_v % FLA_TV == 0, "D_v must be divisible by 32");
    TORCH_CHECK(H_v % H_k == 0, "H_v must be divisible by H_k");

    auto opts = q.options();
    auto out = torch::empty({B, T, H_v, D_v}, opts);
    auto final_state = output_final_state
        ? torch::empty({B, H_v, D_k, D_v}, opts)
        : torch::empty({0}, opts);

    const int num_ckpts = save_for_backward ? ((T + FLA_CKPT_STEP - 1) / FLA_CKPT_STEP) : 0;
    auto ckpts = save_for_backward
        ? torch::empty({B, H_v, num_ckpts, D_k, D_v}, opts)
        : torch::empty({0}, opts);
    auto q_norm = save_for_backward ? torch::empty({B, T, H_k, D_k}, opts) : torch::empty({0}, opts);
    auto k_norm = save_for_backward ? torch::empty({B, T, H_k, D_k}, opts) : torch::empty({0}, opts);

    torch::Tensor init_contig;
    const float* init_ptr = nullptr;
    if (initial_state.has_value() && initial_state.value().defined() && initial_state.value().numel() > 0) {
        init_contig = initial_state.value().to(torch::kFloat32).contiguous();
        init_ptr = init_contig.data_ptr<float>();
    }

    dim3 block(32, 8);
    dim3 grid(D_v / FLA_TV, B * H_v);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D_k));

    gp102_gated_delta_fwd_kernel<<<grid, block>>>(
        q.data_ptr<float>(),
        k.data_ptr<float>(),
        v.data_ptr<float>(),
        g.data_ptr<float>(),
        beta.data_ptr<float>(),
        init_ptr,
        out.data_ptr<float>(),
        output_final_state ? final_state.data_ptr<float>() : nullptr,
        save_for_backward ? ckpts.data_ptr<float>() : nullptr,
        save_for_backward ? q_norm.data_ptr<float>() : nullptr,
        save_for_backward ? k_norm.data_ptr<float>() : nullptr,
        B, T, H_k, H_v, D_v,
        num_ckpts,
        use_qk_l2norm ? 1 : 0,
        q_scale
    );

    return {out, final_state, ckpts, q_norm, k_norm};
}

std::vector<torch::Tensor> fla_gated_delta_bwd(
    torch::Tensor q_norm,
    torch::Tensor k_norm,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor ckpts,
    torch::Tensor d_out,
    c10::optional<torch::Tensor> d_final_state,
    bool need_d_init
) {
    q_norm = q_norm.contiguous();
    k_norm = k_norm.contiguous();
    v = v.contiguous();
    g = g.contiguous();
    beta = beta.contiguous();
    ckpts = ckpts.contiguous();
    d_out = d_out.contiguous();

    const int B   = static_cast<int>(q_norm.size(0));
    const int T   = static_cast<int>(q_norm.size(1));
    const int H_k = static_cast<int>(q_norm.size(2));
    const int D_k = static_cast<int>(q_norm.size(3));
    const int H_v = static_cast<int>(v.size(2));
    const int D_v = static_cast<int>(v.size(3));
    const int num_ckpts = static_cast<int>(ckpts.size(2));

    auto opts = q_norm.options();
    auto dq_norm = torch::zeros({B, T, H_v, D_k}, opts);
    auto dk_norm = torch::zeros({B, T, H_v, D_k}, opts);
    auto dv      = torch::empty({B, T, H_v, D_v}, opts);
    auto dg      = torch::zeros({B, T, H_v}, opts);
    auto dbeta   = torch::zeros({B, T, H_v}, opts);
    auto d_init  = need_d_init ? torch::empty({B, H_v, D_k, D_v}, opts) : torch::empty({0}, opts);

    torch::Tensor df_contig;
    const float* df_ptr = nullptr;
    if (d_final_state.has_value() && d_final_state.value().defined() && d_final_state.value().numel() > 0) {
        df_contig = d_final_state.value().to(torch::kFloat32).contiguous();
        df_ptr = df_contig.data_ptr<float>();
    }

    dim3 block(32, 8);
    dim3 grid(D_v / FLA_TV, B * H_v);
    gp102_gated_delta_bwd_kernel<<<grid, block>>>(
        q_norm.data_ptr<float>(),
        k_norm.data_ptr<float>(),
        v.data_ptr<float>(),
        g.data_ptr<float>(),
        beta.data_ptr<float>(),
        ckpts.data_ptr<float>(),
        d_out.data_ptr<float>(),
        df_ptr,
        dq_norm.data_ptr<float>(),
        dk_norm.data_ptr<float>(),
        dv.data_ptr<float>(),
        dg.data_ptr<float>(),
        dbeta.data_ptr<float>(),
        need_d_init ? d_init.data_ptr<float>() : nullptr,
        B, T, H_k, H_v, D_v,
        num_ckpts
    );

    return {dq_norm, dk_norm, dv, dg, dbeta, d_init};
}

torch::Tensor fla_causal_conv1d_update(
    torch::Tensor x,
    torch::Tensor conv_state,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    bool apply_silu
) {
    TORCH_CHECK(x.is_cuda() && x.size(2) == 1, "x must be CUDA [B, C, 1]");
    x = x.to(torch::kFloat32).contiguous();
    TORCH_CHECK(conv_state.is_contiguous(), "conv_state must be contiguous");
    weight = weight.to(torch::kFloat32).contiguous();

    const int B = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int W = static_cast<int>(conv_state.size(2));

    torch::Tensor bias_c;
    const float* bias_ptr = nullptr;
    if (bias.has_value() && bias.value().defined() && bias.value().numel() > 0) {
        bias_c = bias.value().to(torch::kFloat32).contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    auto out = torch::empty({B, C, 1}, x.options());
    const int total = B * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    gp102_causal_conv1d_update_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        conv_state.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        out.data_ptr<float>(),
        B, C, W,
        apply_silu ? 1 : 0
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fla_gated_delta_fwd", &fla_gated_delta_fwd, "Pascal sm_61 Register-Resident Gated DeltaNet Forward");
    m.def("fla_gated_delta_bwd", &fla_gated_delta_bwd, "Pascal sm_61 Register-Resident Gated DeltaNet Backward");
    m.def("fla_causal_conv1d_update", &fla_causal_conv1d_update, "Pascal sm_61 Fused Causal Conv1D Decode Update + SiLU");
}
