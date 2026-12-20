#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdint>

// ============================================================================
// GP102 / Tesla P40 (sm_61) Microarchitecture-Optimized DP4A Training Kernels
//
// Hardware target (Tesla P40 / GP102, sm_61):
//   - 30 SMs, 128 CUDA cores/SM, 4 warp schedulers/SM, 64K regs/SM, 96KB smem/SM
//   - Peak INT8 __dp4a: 47 TOPS (3.9x FP32's 12 TFLOPS)
//   - 346 GB/s GDDR5 -> ridge point ~136 INT8 OPS/byte
//   - Uses 128-bit LDG.128 / LDS.128 / STG.128 + double-buffered 128x128x32 tiles
//     with 8x8 register micro-tiles (16:1 IDP4A-to-LDS.128 ratio!)
// ============================================================================

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ int8_t quant_clip_i8(float v) {
    int q = __float2int_rn(v);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

// ----------------------------------------------------------------------------
// Kernel 1: Vectorized Per-Row Dynamic Symmetric Quantizer (FP32 -> INT8)
// float4 (128-bit) loads, char4 stores, 256 threads/row.
// ----------------------------------------------------------------------------
__global__ void quantize_rowwise_fp32_to_int8_kernel(
    const float* __restrict__ inp,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    const float* row_in = inp + static_cast<int64_t>(row) * K;
    int8_t* row_out = out_q + static_cast<int64_t>(row) * K;

    float local_max = 0.0f;
    int K4 = K >> 2;
    const float4* row_in4 = reinterpret_cast<const float4*>(row_in);
    for (int i = threadIdx.x; i < K4; i += blockDim.x) {
        float4 v = __ldg(row_in4 + i);
        local_max = fmaxf(local_max, fabsf(v.x));
        local_max = fmaxf(local_max, fabsf(v.y));
        local_max = fmaxf(local_max, fabsf(v.z));
        local_max = fmaxf(local_max, fabsf(v.w));
    }
    for (int i = (K4 << 2) + threadIdx.x; i < K; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(row_in[i]));
    }

    __shared__ float smem_max[8];
    float wmax = warp_reduce_max(local_max);
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) smem_max[warp_id] = wmax;
    __syncthreads();

    float row_max = 0.0f;
    if (warp_id == 0) {
        float v = (lane < 8) ? smem_max[lane] : 0.0f;
        row_max = warp_reduce_max(v);
        if (lane == 0) {
            smem_max[0] = row_max;
            out_scale[row] = (row_max > 1e-8f) ? (row_max / 127.0f) : 1.0f;
        }
    }
    __syncthreads();

    row_max = smem_max[0];
    float inv_scale = (row_max > 1e-8f) ? (127.0f / row_max) : 0.0f;

    char4* row_out4 = reinterpret_cast<char4*>(row_out);
    for (int i = threadIdx.x; i < K4; i += blockDim.x) {
        float4 v = __ldg(row_in4 + i);
        char4 q;
        q.x = quant_clip_i8(v.x * inv_scale);
        q.y = quant_clip_i8(v.y * inv_scale);
        q.z = quant_clip_i8(v.z * inv_scale);
        q.w = quant_clip_i8(v.w * inv_scale);
        row_out4[i] = q;
    }
    for (int i = (K4 << 2) + threadIdx.x; i < K; i += blockDim.x) {
        row_out[i] = quant_clip_i8(row_in[i] * inv_scale);
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: GP102-Tuned 128x128x32 Double-Buffered DP4A GEMM + Fused FP32 Epilogue
//
// Microarchitecture optimizations for Tesla P40 (sm_61):
//   - __launch_bounds__(256, 2): guarantees 2 resident blocks/SM (16 warps/SM)
//   - Transposed SMEM: As[2][8][132] & Bs[2][8][132] -> 16-byte aligned LDS.128!
//   - 128-bit int4 global prefetch (LDG.128) overlapped with 512 __dp4a/thread
//   - 8x8 register micro-tile split into two 4-wide chunks -> 16:1 DP4A:LDS.128!
//   - Fused FP32 dequant + bias epilogue using 128-bit float4 coalesced stores!
//   - Zero intermediate int32 global memory buffer!
// Requires K % 16 == 0 (always true for LLM dims: 256, 1024, 2560, 4096, 9216, 12288).
// ----------------------------------------------------------------------------
constexpr int G_BM = 128;
constexpr int G_BN = 128;
constexpr int G_BK_W = 8;   // 8 int32 words = 32 int8 elements per K-tile
constexpr int G_SMEM_PAD = 4; // +4 int32 = +16B -> keeps LDS.128 16-byte aligned!

__global__ void __launch_bounds__(256, 2) dp4a_gemm_gp102_128x128_kernel(
    const int32_t* __restrict__ A_p, // [M, K_words]
    const int32_t* __restrict__ B_p, // [N, K_words]
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ bias,
    float* __restrict__ C,           // [M, N]
    int M,
    int N,
    int K_words
) {
    // Double-buffered transposed SMEM: 2 * 8 * 132 * 4B = 8,448 B each (16.9 KB total -> 2 blocks/SM!)
    __shared__ __align__(16) int32_t As[2][G_BK_W][G_BM + G_SMEM_PAD];
    __shared__ __align__(16) int32_t Bs[2][G_BK_W][G_BN + G_SMEM_PAD];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = (ty << 4) | tx; // 0..255

    const int block_m = blockIdx.y * G_BM;
    const int block_n = blockIdx.x * G_BN;

    // 256 threads load 128 rows x 8 int32 words = 256 int4 (128-bit) loads -> 1 int4 load/thread per matrix!
    const int load_row = tid >> 1;        // 0..127
    const int load_w0  = (tid & 1) << 2;  // 0 or 4 (4 contiguous int32 words = 1 int4)

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0;
        }
    }

    auto load_tile_to_regs = [&](int k0, int4& ra, int4& rb) {
        int gk = k0 + load_w0;
        int gm = block_m + load_row;
        int gn = block_n + load_row;
        if (gm < M && gk + 3 < K_words) {
            ra = __ldg(reinterpret_cast<const int4*>(A_p + static_cast<int64_t>(gm) * K_words + gk));
        } else {
            int32_t t[4] = {0, 0, 0, 0};
            if (gm < M) {
                for (int u = 0; u < 4; ++u)
                    if (gk + u < K_words) t[u] = A_p[static_cast<int64_t>(gm) * K_words + gk + u];
            }
            ra = make_int4(t[0], t[1], t[2], t[3]);
        }
        if (gn < N && gk + 3 < K_words) {
            rb = __ldg(reinterpret_cast<const int4*>(B_p + static_cast<int64_t>(gn) * K_words + gk));
        } else {
            int32_t t[4] = {0, 0, 0, 0};
            if (gn < N) {
                for (int u = 0; u < 4; ++u)
                    if (gk + u < K_words) t[u] = B_p[static_cast<int64_t>(gn) * K_words + gk + u];
            }
            rb = make_int4(t[0], t[1], t[2], t[3]);
        }
    };

    auto store_regs_to_smem = [&](int stage, const int4& ra, const int4& rb) {
        As[stage][load_w0 + 0][load_row] = ra.x;
        As[stage][load_w0 + 1][load_row] = ra.y;
        As[stage][load_w0 + 2][load_row] = ra.z;
        As[stage][load_w0 + 3][load_row] = ra.w;
        Bs[stage][load_w0 + 0][load_row] = rb.x;
        Bs[stage][load_w0 + 1][load_row] = rb.y;
        Bs[stage][load_w0 + 2][load_row] = rb.z;
        Bs[stage][load_w0 + 3][load_row] = rb.w;
    };

    // Prologue: load first K-tile into smem stage 0
    int4 pf_a, pf_b;
    load_tile_to_regs(0, pf_a, pf_b);
    store_regs_to_smem(0, pf_a, pf_b);
    __syncthreads();

    int stage = 0;
    const int row_base_0 = ty * 4;
    const int row_base_1 = ty * 4 + 64;
    const int col_base_0 = tx * 4;
    const int col_base_1 = tx * 4 + 64;

    for (int k0 = 0; k0 < K_words; k0 += G_BK_W) {
        int next_k0 = k0 + G_BK_W;
        if (next_k0 < K_words) {
            // Software pipeline: issue global LDG.128 for next tile BEFORE DP4A compute!
            load_tile_to_regs(next_k0, pf_a, pf_b);
        }

        // Compute 8 K-words from current smem stage using 128-bit LDS.128 loads
        #pragma unroll
        for (int kk = 0; kk < G_BK_W; ++kk) {
            int4 a0 = *reinterpret_cast<const int4*>(&As[stage][kk][row_base_0]);
            int4 a1 = *reinterpret_cast<const int4*>(&As[stage][kk][row_base_1]);
            int4 b0 = *reinterpret_cast<const int4*>(&Bs[stage][kk][col_base_0]);
            int4 b1 = *reinterpret_cast<const int4*>(&Bs[stage][kk][col_base_1]);

            int32_t av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            int32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = __dp4a(av[i], bv[j], acc[i][j]);
                }
            }
        }

        if (next_k0 < K_words) {
            stage ^= 1;
            store_regs_to_smem(stage, pf_a, pf_b);
            __syncthreads();
        }
    }

    // Fused FP32 dequantize + optional bias epilogue with coalesced float4 stores!
    float sa[8], sb[8], bi[8];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int r0 = block_m + row_base_0 + q;
        int r1 = block_m + row_base_1 + q;
        int c0 = block_n + col_base_0 + q;
        int c1 = block_n + col_base_1 + q;
        sa[q]     = (r0 < M) ? scale_a[r0] : 0.0f;
        sa[q + 4] = (r1 < M) ? scale_a[r1] : 0.0f;
        sb[q]     = (c0 < N) ? scale_b[c0] : 0.0f;
        sb[q + 4] = (c1 < N) ? scale_b[c1] : 0.0f;
        bi[q]     = (bias != nullptr && c0 < N) ? bias[c0] : 0.0f;
        bi[q + 4] = (bias != nullptr && c1 < N) ? bias[c1] : 0.0f;
    }

    const int c0_start = block_n + col_base_0;
    const int c1_start = block_n + col_base_1;
    const bool vec_c0 = ((c0_start + 3) < N) && ((N & 3) == 0);
    const bool vec_c1 = ((c1_start + 3) < N) && ((N & 3) == 0);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = block_m + ((i < 4) ? (row_base_0 + i) : (row_base_1 + i - 4));
        if (r >= M) continue;
        float* c_row = C + static_cast<int64_t>(r) * N;
        float s_row = sa[i];

        if (vec_c0) {
            float4 out0 = make_float4(
                static_cast<float>(acc[i][0]) * (s_row * sb[0]) + bi[0],
                static_cast<float>(acc[i][1]) * (s_row * sb[1]) + bi[1],
                static_cast<float>(acc[i][2]) * (s_row * sb[2]) + bi[2],
                static_cast<float>(acc[i][3]) * (s_row * sb[3]) + bi[3]
            );
            *reinterpret_cast<float4*>(c_row + c0_start) = out0;
        } else {
            for (int j = 0; j < 4; ++j)
                if (c0_start + j < N)
                    c_row[c0_start + j] = static_cast<float>(acc[i][j]) * (s_row * sb[j]) + bi[j];
        }

        if (vec_c1) {
            float4 out1 = make_float4(
                static_cast<float>(acc[i][4]) * (s_row * sb[4]) + bi[4],
                static_cast<float>(acc[i][5]) * (s_row * sb[5]) + bi[5],
                static_cast<float>(acc[i][6]) * (s_row * sb[6]) + bi[6],
                static_cast<float>(acc[i][7]) * (s_row * sb[7]) + bi[7]
            );
            *reinterpret_cast<float4*>(c_row + c1_start) = out1;
        } else {
            for (int j = 0; j < 4; ++j)
                if (c1_start + j < N)
                    c_row[c1_start + j] = static_cast<float>(acc[i][j + 4]) * (s_row * sb[j + 4]) + bi[j + 4];
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: Vectorized 128-bit INT32 -> FP32 Dequantize + Bias Epilogue
// Saturates GP102's 346 GB/s GDDR5 bus using int4 loads & float4 stores!
// ----------------------------------------------------------------------------
__global__ void dequant_i32_to_fp32_vec4_kernel(
    const int32_t* __restrict__ C_i32,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const float* __restrict__ bias,
    float* __restrict__ C_fp32,
    int M,
    int N
) {
    int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int N4 = N >> 2;
    if (row >= M || col4 >= N4) return;

    int64_t row_off = static_cast<int64_t>(row) * N4 + col4;
    int4 vi = __ldg(reinterpret_cast<const int4*>(C_i32) + row_off);
    float4 sb = __ldg(reinterpret_cast<const float4*>(scale_b) + col4);
    float sa = scale_a[row];
    float4 bi = (bias != nullptr) ? __ldg(reinterpret_cast<const float4*>(bias) + col4)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float4 out = make_float4(
        static_cast<float>(vi.x) * (sa * sb.x) + bi.x,
        static_cast<float>(vi.y) * (sa * sb.y) + bi.y,
        static_cast<float>(vi.z) * (sa * sb.z) + bi.z,
        static_cast<float>(vi.w) * (sa * sb.w) + bi.w
    );
    reinterpret_cast<float4*>(C_fp32)[row_off] = out;
}

// ----------------------------------------------------------------------------
// Helper Kernel: Single-Launch Fused K (per-row) + V (per-64-tile per-col) INT8 Quantizer
// Input K, V: [BH, Sk, 128] (fp32)
//   -> K_q: [BH, Sk, 32] (int32 packed 4xint8), K_sc: [BH, Sk]
//   -> V_q: [BH, num_tiles, 16, 128] (int32 packed 4xint8 along 64-key tile), V_sc: [BH, num_tiles, 128]
// Single kernel launch (O(Sk)), cutting K+V global memory traffic inside attention by 4x!
// ----------------------------------------------------------------------------
constexpr int SA2_BR = 64;
constexpr int SA2_BC = 64;
constexpr int SA2_D = 128;
constexpr int SA2_D4 = SA2_D / 4;   // 32 int32 words
constexpr int SA2_BC4 = SA2_BC / 4; // 16 int32 words

__global__ void quantize_kv_tiles_d128_kernel(
    const float* __restrict__ K,     // [BH, Sk, 128]
    const float* __restrict__ V,     // [BH, Sk, 128]
    int32_t* __restrict__ K_q,       // [BH, Sk, 32]
    float* __restrict__ K_sc,        // [BH, Sk]
    int32_t* __restrict__ V_q,       // [BH, num_tiles, 16, 128]
    float* __restrict__ V_sc,        // [BH, num_tiles, 128]
    int Sk,
    int num_tiles
) {
    // Grid: (num_tiles, BH), Block: 256 threads
    // 1. K quantization: 64 rows x 4 threads/row (each thread handles 32 floats = 8 float4)
    const int bh = blockIdx.y;
    const int tile = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int kb = tile * SA2_BC;

    {
        int kr = tid >> 2;      // 0..63
        int ksub = tid & 3;     // 0..3
        int kg = kb + kr;
        if (kg < Sk) {
            const float4* k4 = reinterpret_cast<const float4*>(
                K + (static_cast<int64_t>(bh) * Sk + kg) * SA2_D + ksub * 32
            );
            float kf[32];
            float lmax = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float4 v = __ldg(k4 + u);
                kf[u * 4 + 0] = v.x; lmax = fmaxf(lmax, fabsf(v.x));
                kf[u * 4 + 1] = v.y; lmax = fmaxf(lmax, fabsf(v.y));
                kf[u * 4 + 2] = v.z; lmax = fmaxf(lmax, fabsf(v.z));
                kf[u * 4 + 3] = v.w; lmax = fmaxf(lmax, fabsf(v.w));
            }
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, 1));
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, 2));
            float inv_sc = (lmax > 1e-8f) ? (127.0f / lmax) : 0.0f;
            if (ksub == 0) K_sc[static_cast<int64_t>(bh) * Sk + kg] = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;

            int32_t* kq_out = K_q + (static_cast<int64_t>(bh) * Sk + kg) * SA2_D4 + ksub * 8;
            int32_t packed[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                char4 k4b;
                k4b.x = quant_clip_i8(kf[w * 4 + 0] * inv_sc);
                k4b.y = quant_clip_i8(kf[w * 4 + 1] * inv_sc);
                k4b.z = quant_clip_i8(kf[w * 4 + 2] * inv_sc);
                k4b.w = quant_clip_i8(kf[w * 4 + 3] * inv_sc);
                packed[w] = *reinterpret_cast<int32_t*>(&k4b);
            }
            *reinterpret_cast<int4*>(kq_out + 0) = make_int4(packed[0], packed[1], packed[2], packed[3]);
            *reinterpret_cast<int4*>(kq_out + 4) = make_int4(packed[4], packed[5], packed[6], packed[7]);
        }
    }

    // 2. V quantization: 128 cols x 2 halves (each thread handles 32 keys of 1 col)
    __shared__ float v_half_max[2][SA2_D];
    {
        int c = tid & 127;     // 0..127 (100% coalesced across all warps!)
        int half = tid >> 7;   // 0 (keys 0..31) or 1 (keys 32..63)
        int k_start = kb + half * 32;
        const float* v_base = V + static_cast<int64_t>(bh) * Sk * SA2_D + c;

        float vf[32];
        float lmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int kg = k_start + j;
            float val = (kg < Sk) ? __ldg(v_base + static_cast<int64_t>(kg) * SA2_D) : 0.0f;
            vf[j] = val;
            lmax = fmaxf(lmax, fabsf(val));
        }
        v_half_max[half][c] = lmax;
        __syncthreads();
        float cmax = fmaxf(v_half_max[0][c], v_half_max[1][c]);
        float inv_sc = (cmax > 1e-8f) ? (127.0f / cmax) : 0.0f;

        int64_t tile_idx = static_cast<int64_t>(bh) * num_tiles + tile;
        if (half == 0) V_sc[tile_idx * SA2_D + c] = (cmax > 1e-8f) ? (cmax / 127.0f) : 0.0f;
        int32_t* vq_base = V_q + tile_idx * (SA2_BC4 * SA2_D) + (half * 8) * SA2_D + c;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            char4 v4b;
            v4b.x = quant_clip_i8(vf[w * 4 + 0] * inv_sc);
            v4b.y = quant_clip_i8(vf[w * 4 + 1] * inv_sc);
            v4b.z = quant_clip_i8(vf[w * 4 + 2] * inv_sc);
            v4b.w = quant_clip_i8(vf[w * 4 + 3] * inv_sc);
            vq_base[w * SA2_D] = *reinterpret_cast<int32_t*>(&v4b);
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 4: GP102-Tuned 64x64 Pascal DP4A SageAttention-2 (BOTH QK^T + PV on DP4A!)
//
// Microarchitecture optimizations:
//   - Br=64 x Bc=64 tile -> halves barriers/softmax/rescales & doubles QK^T intensity!
//   - Q quantized on-the-fly ONCE per block; K+V pre-quantized in 1 fused launch!
//   - Phase 1 (QK^T): 4x4 micro-tile using TWO LDS.128 loads per 16 __dp4a (8:1 ratio!)
//   - Softmax: 1 warp per row processing 2 keys/lane (64 keys), analytical p_max = exp(m_blk - m_new)
//   - Phase 2 (PV): 4x8 micro-tile using THREE LDS.128 loads per 32 __dp4a (10.7:1 ratio!)
//   - 35.2 KB overlapped SMEM (< 48 KB on GP102/GP104).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1) dp4a_sage_attn_v2_d128_fwd_kernel(
    const float* __restrict__ Q,       // [BH, Sq, 128] (quantized ONCE on entry!)
    const int32_t* __restrict__ K_p,   // [BH, Sk, 32]
    const int32_t* __restrict__ V_p,   // [BH, num_tiles, 16, 128]
    const float* __restrict__ K_sc,    // [BH, Sk]
    const float* __restrict__ V_sc,    // [BH, num_tiles, 128]
    float* __restrict__ O,             // [BH, Sq, 128]
    int Sq,
    int Sk,
    int num_tiles,
    float sm_scale,
    bool causal
) {
    __shared__ __align__(16) int32_t Q_s[SA2_D4][SA2_BR + 4];      // 32 * 68 * 4B = 8,704 B
    __shared__ __align__(16) union {
        int32_t K_s[SA2_D4][SA2_BC + 4];                           // 32 * 68 * 4B = 8,704 B
        int32_t P_s[SA2_BC4][SA2_BR + 4];                          // 16 * 68 * 4B = 4,352 B
    } u_kp;
    __shared__ __align__(16) union {
        float   S_s[SA2_BR][SA2_BC + 1];                           // 64 * 65 * 4B = 16,640 B
        int32_t V_s[SA2_BC4][SA2_D + 4];                           // 16 * 132 * 4B = 8,448 B
    } u_sv;

    __shared__ float Q_sc_s[SA2_BR];
    __shared__ float K_sc_s[SA2_BC];
    __shared__ float P_sc_s[SA2_BR];
    __shared__ float V_sc_s[SA2_D];
    __shared__ float M_s[SA2_BR];
    __shared__ float L_s[SA2_BR];
    __shared__ float Alpha_s[SA2_BR];

    const int bh = blockIdx.y;
    const int q_block = blockIdx.x * SA2_BR;
    const int tid = threadIdx.x; // 0..255
    const int ty = tid >> 4;     // 0..15 -> 4 rows/thread
    const int tx = tid & 15;     // 0..15 -> 4 keys (Phase 1) or 8 dims (Phase 2)

    if (tid < SA2_BR) {
        M_s[tid] = -1e30f;
        L_s[tid] = 0.0f;
    }

    // Quantize Q [64, 128] on the fly ONCE -> transposed Q_s[32][64] (no external Q quant launch!)
    {
        int qr = tid >> 2;      // 0..63
        int qsub = tid & 3;     // 0..3 (32 floats = 8 float4)
        int qg = q_block + qr;
        float qf[32];
        float lmax = 0.0f;
        if (qg < Sq) {
            const float4* q4 = reinterpret_cast<const float4*>(
                Q + (static_cast<int64_t>(bh) * Sq + qg) * SA2_D + qsub * 32
            );
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float4 v = __ldg(q4 + u);
                qf[u * 4 + 0] = v.x; lmax = fmaxf(lmax, fabsf(v.x));
                qf[u * 4 + 1] = v.y; lmax = fmaxf(lmax, fabsf(v.y));
                qf[u * 4 + 2] = v.z; lmax = fmaxf(lmax, fabsf(v.z));
                qf[u * 4 + 3] = v.w; lmax = fmaxf(lmax, fabsf(v.w));
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 32; ++u) qf[u] = 0.0f;
        }
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, 1));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, 2));
        float inv_sc = (lmax > 1e-8f) ? (127.0f / lmax) : 0.0f;
        if (qsub == 0) Q_sc_s[qr] = ((lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f) * sm_scale;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            char4 q4b;
            q4b.x = quant_clip_i8(qf[w * 4 + 0] * inv_sc);
            q4b.y = quant_clip_i8(qf[w * 4 + 1] * inv_sc);
            q4b.z = quant_clip_i8(qf[w * 4 + 2] * inv_sc);
            q4b.w = quant_clip_i8(qf[w * 4 + 3] * inv_sc);
            Q_s[qsub * 8 + w][qr] = *reinterpret_cast<int32_t*>(&q4b);
        }
    }
    __syncthreads();

    float o_acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_acc[i][j] = 0.0f;

    const int k_max = causal ? min(Sk, q_block + SA2_BR) : Sk;
    const int tile_end = (k_max + SA2_BC - 1) / SA2_BC;
    const int32_t* k_base = K_p + static_cast<int64_t>(bh) * Sk * SA2_D4;
    const float* ksc_base = K_sc + static_cast<int64_t>(bh) * Sk;
    const int32_t* v_base = V_p + static_cast<int64_t>(bh) * num_tiles * (SA2_BC4 * SA2_D);
    const float* vsc_base = V_sc + static_cast<int64_t>(bh) * num_tiles * SA2_D;

    for (int tile = 0; tile < tile_end; ++tile) {
        int kb = tile * SA2_BC;

        // ---- Step 1: Fast LDG.128 load of K [64, 32] -> transposed K_s[32][64] (2 int4/thread!) ----
        {
            int kr = tid >> 2;        // 0..63
            int kw = (tid & 3) * 8;   // 0, 8, 16, 24
            int kg = kb + kr;
            if (kg < Sk) {
                const int4* kp4 = reinterpret_cast<const int4*>(k_base + static_cast<int64_t>(kg) * SA2_D4 + kw);
                int4 v0 = __ldg(kp4);
                int4 v1 = __ldg(kp4 + 1);
                u_kp.K_s[kw + 0][kr] = v0.x; u_kp.K_s[kw + 1][kr] = v0.y; u_kp.K_s[kw + 2][kr] = v0.z; u_kp.K_s[kw + 3][kr] = v0.w;
                u_kp.K_s[kw + 4][kr] = v1.x; u_kp.K_s[kw + 5][kr] = v1.y; u_kp.K_s[kw + 6][kr] = v1.z; u_kp.K_s[kw + 7][kr] = v1.w;
                if ((tid & 3) == 0) K_sc_s[kr] = ksc_base[kg];
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) u_kp.K_s[kw + u][kr] = 0;
                if ((tid & 3) == 0) K_sc_s[kr] = 0.0f;
            }
        }
        __syncthreads();

        // ---- Step 2: Phase 1 QK^T via TWO LDS.128 + 4x4 Register-Blocked DP4A (512 DP4A/thread, 8:1!) ----
        {
            int32_t s_acc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) s_acc[i][j] = 0;

            const int r0 = ty * 4;
            const int c0 = tx * 4;
            #pragma unroll 8
            for (int w = 0; w < SA2_D4; ++w) {
                int4 qv = *reinterpret_cast<const int4*>(&Q_s[w][r0]);       // 1 LDS.128!
                int4 kv = *reinterpret_cast<const int4*>(&u_kp.K_s[w][c0]);  // 1 LDS.128!
                int32_t qa[4] = {qv.x, qv.y, qv.z, qv.w};
                int32_t ka[4] = {kv.x, kv.y, kv.z, kv.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s_acc[i][j] = __dp4a(qa[i], ka[j], s_acc[i][j]);
                    }
                }
            }
            float4 ksv = *reinterpret_cast<const float4*>(&K_sc_s[c0]);
            float ks[4] = {ksv.x, ksv.y, ksv.z, ksv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float qs = Q_sc_s[r0 + i];
                u_sv.S_s[r0 + i][c0 + 0] = static_cast<float>(s_acc[i][0]) * (qs * ks[0]);
                u_sv.S_s[r0 + i][c0 + 1] = static_cast<float>(s_acc[i][1]) * (qs * ks[1]);
                u_sv.S_s[r0 + i][c0 + 2] = static_cast<float>(s_acc[i][2]) * (qs * ks[2]);
                u_sv.S_s[r0 + i][c0 + 3] = static_cast<float>(s_acc[i][3]) * (qs * ks[3]);
            }
        }
        __syncthreads();

        // ---- Step 3: Warp-Per-Row Softmax over 64 Keys (2 keys/lane!) + Analytical p_max ----
        {
            const int warp_id = tid >> 5; // 0..7
            const int lane = tid & 31;    // 0..31 -> handles keys (lane) and (lane + 32)
            const int kg0 = kb + lane;
            const int kg1 = kb + lane + 32;

            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                int r = warp_id * 8 + rr;
                int qg = q_block + r;
                float s0 = u_sv.S_s[r][lane];
                float s1 = u_sv.S_s[r][lane + 32];
                if (kg0 >= Sk || (causal && kg0 > qg)) s0 = -1e30f;
                if (kg1 >= Sk || (causal && kg1 > qg)) s1 = -1e30f;

                float m_blk = fmaxf(s0, s1);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    m_blk = fmaxf(m_blk, __shfl_xor_sync(0xffffffff, m_blk, off));

                float m_old = M_s[r];
                float m_new = fmaxf(m_old, m_blk);
                float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                float p0 = (s0 > -1e29f) ? __expf(s0 - m_new) : 0.0f;
                float p1 = (s1 > -1e29f) ? __expf(s1 - m_new) : 0.0f;

                float l_blk = p0 + p1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    l_blk += __shfl_xor_sync(0xffffffff, l_blk, off);

                // Analytical block max of p: saves an entire 5-shuffle warp reduction!
                float p_max = (m_blk > -1e29f) ? __expf(m_blk - m_new) : 0.0f;
                float inv_psc = (p_max > 1e-8f) ? (127.0f / p_max) : 0.0f;

                if (lane == 0) {
                    M_s[r] = m_new;
                    L_s[r] = L_s[r] * alpha + l_blk;
                    Alpha_s[r] = alpha;
                    P_sc_s[r] = (p_max > 1e-8f) ? (p_max / 127.0f) : 0.0f;
                }

                // Pack keys 0..31 into P_s[0..7][r] and keys 32..63 into P_s[8..15][r]
                int32_t q0 = static_cast<int32_t>(quant_clip_i8(p0 * inv_psc)) & 0xFF;
                int32_t q0_1 = __shfl_down_sync(0xffffffff, q0, 1);
                int32_t q0_2 = __shfl_down_sync(0xffffffff, q0, 2);
                int32_t q0_3 = __shfl_down_sync(0xffffffff, q0, 3);
                int32_t q1 = static_cast<int32_t>(quant_clip_i8(p1 * inv_psc)) & 0xFF;
                int32_t q1_1 = __shfl_down_sync(0xffffffff, q1, 1);
                int32_t q1_2 = __shfl_down_sync(0xffffffff, q1, 2);
                int32_t q1_3 = __shfl_down_sync(0xffffffff, q1, 3);
                if ((lane & 3) == 0) {
                    u_kp.P_s[(lane >> 2) + 0][r] = q0 | (q0_1 << 8) | (q0_2 << 16) | (q0_3 << 24);
                    u_kp.P_s[(lane >> 2) + 8][r] = q1 | (q1_1 << 8) | (q1_2 << 16) | (q1_3 << 24);
                }
            }
        }
        __syncthreads();

        // ---- Step 4: Fast LDG.128 load of V_p[tile, 16, 128] -> V_s[16][128] (2 int4/thread!) ----
        {
            int kw0 = tid >> 5;       // 0..7
            int d4 = (tid & 31) * 4;  // 0, 4, ..., 124
            const int32_t* vt_base = v_base + static_cast<int64_t>(tile) * (SA2_BC4 * SA2_D);
            *reinterpret_cast<int4*>(&u_sv.V_s[kw0 + 0][d4]) = __ldg(reinterpret_cast<const int4*>(vt_base + (kw0 + 0) * SA2_D + d4));
            *reinterpret_cast<int4*>(&u_sv.V_s[kw0 + 8][d4]) = __ldg(reinterpret_cast<const int4*>(vt_base + (kw0 + 8) * SA2_D + d4));
            if (tid < SA2_D) {
                V_sc_s[tid] = __ldg(vsc_base + static_cast<int64_t>(tile) * SA2_D + tid);
            }
        }
        __syncthreads();

        // ---- Step 5: Phase 2 PV via LDS.128 + 4x8 Register-Blocked DP4A (512 DP4A/thread!) ----
        {
            const int r0 = ty * 4;
            const int d0 = tx * 8;

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = Alpha_s[r0 + i];
                #pragma unroll
                for (int j = 0; j < 8; ++j) o_acc[i][j] *= a;
            }

            int32_t pv[4][8];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) pv[i][j] = 0;

            #pragma unroll 8
            for (int kw = 0; kw < SA2_BC4; ++kw) {
                int4 p4 = *reinterpret_cast<const int4*>(&u_kp.P_s[kw][r0]);
                int4 v0 = *reinterpret_cast<const int4*>(&u_sv.V_s[kw][d0 + 0]);
                int4 v1 = *reinterpret_cast<const int4*>(&u_sv.V_s[kw][d0 + 4]);
                int32_t pa[4] = {p4.x, p4.y, p4.z, p4.w};
                int32_t va[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        pv[i][j] = __dp4a(pa[i], va[j], pv[i][j]);
                    }
                }
            }

            float4 vs0 = *reinterpret_cast<const float4*>(&V_sc_s[d0 + 0]);
            float4 vs1 = *reinterpret_cast<const float4*>(&V_sc_s[d0 + 4]);
            float vsc[8] = {vs0.x, vs0.y, vs0.z, vs0.w, vs1.x, vs1.y, vs1.z, vs1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float psc = P_sc_s[r0 + i];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_acc[i][j] += static_cast<float>(pv[i][j]) * (psc * vsc[j]);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = ty * 4;
    const int d0 = tx * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int qg = q_block + r0 + i;
        if (qg >= Sq) continue;
        float inv_l = (L_s[r0 + i] > 0.0f) ? (1.0f / L_s[r0 + i]) : 0.0f;
        float* o_row = O + (static_cast<int64_t>(bh) * Sq + qg) * SA2_D + d0;
        *reinterpret_cast<float4*>(o_row + 0) = make_float4(
            o_acc[i][0] * inv_l, o_acc[i][1] * inv_l, o_acc[i][2] * inv_l, o_acc[i][3] * inv_l
        );
        *reinterpret_cast<float4*>(o_row + 4) = make_float4(
            o_acc[i][4] * inv_l, o_acc[i][5] * inv_l, o_acc[i][6] * inv_l, o_acc[i][7] * inv_l
        );
    }
}

// ----------------------------------------------------------------------------
// Kernel 5: Native Pascal sm_61 Fused Causal Conv1D (width <= 8) + SiLU Fwd & Bwd
// Directly replaces the slow PyTorch fallback in Qwen3.5 Gated DeltaNet layers!
// Input x: [B, C, L], weight: [C, W], bias: [C] (nullable)
// ----------------------------------------------------------------------------
__global__ void causal_conv1d_silu_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B,
    int C,
    int L,
    int W
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int bc = blockIdx.y;
    if (t >= L || bc >= B * C) return;
    int c = bc % C;

    const float* x_row = x + static_cast<int64_t>(bc) * L;
    const float* w_row = weight + static_cast<int64_t>(c) * W;

    float acc = (bias != nullptr) ? bias[c] : 0.0f;
    // Causal conv: y[t] = sum_{k=0..W-1} w[W-1-k] * x[t - k]
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k >= W) break;
        int idx = t - k;
        if (idx >= 0) {
            acc += x_row[idx] * w_row[W - 1 - k];
        }
    }
    // Fused SiLU: acc * sigmoid(acc)
    float sig = 1.0f / (1.0f + expf(-acc));
    out[static_cast<int64_t>(bc) * L + t] = acc * sig;
}

__global__ void causal_conv1d_silu_bwd_dx_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ grad_x,
    float* __restrict__ grad_pre, // dL/d(pre_silu) saved for dw/db reduction
    int B,
    int C,
    int L,
    int W
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int bc = blockIdx.y;
    if (t >= L || bc >= B * C) return;
    int c = bc % C;

    const float* x_row = x + static_cast<int64_t>(bc) * L;
    const float* w_row = weight + static_cast<int64_t>(c) * W;

    // Recompute pre-SiLU value at t
    float pre = (bias != nullptr) ? bias[c] : 0.0f;
    for (int k = 0; k < W; ++k) {
        int idx = t - k;
        if (idx >= 0) pre += x_row[idx] * w_row[W - 1 - k];
    }
    float sig = 1.0f / (1.0f + expf(-pre));
    float dsilu = sig * (1.0f + pre * (1.0f - sig));
    grad_pre[static_cast<int64_t>(bc) * L + t] = grad_out[static_cast<int64_t>(bc) * L + t] * dsilu;
}

__global__ void causal_conv1d_bwd_gather_dx_kernel(
    const float* __restrict__ grad_pre,
    const float* __restrict__ weight,
    float* __restrict__ grad_x,
    int B,
    int C,
    int L,
    int W
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int bc = blockIdx.y;
    if (t >= L || bc >= B * C) return;
    int c = bc % C;

    const float* gp_row = grad_pre + static_cast<int64_t>(bc) * L;
    const float* w_row = weight + static_cast<int64_t>(c) * W;

    float dx = 0.0f;
    for (int k = 0; k < W; ++k) {
        int out_t = t + k;
        if (out_t < L) {
            dx += gp_row[out_t] * w_row[W - 1 - k];
        }
    }
    grad_x[static_cast<int64_t>(bc) * L + t] = dx;
}

// ============================================================================
// C++ PyTorch Bindings
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor> quantize_rowwise_cuda(torch::Tensor inp) {
    TORCH_CHECK(inp.is_cuda() && inp.scalar_type() == torch::kFloat32, "inp must be CUDA float32");
    inp = inp.contiguous();
    int64_t K = inp.size(-1);
    int64_t M = inp.numel() / K;

    auto out_q = torch::empty_like(inp, inp.options().dtype(torch::kInt8));
    auto scale_shape = inp.sizes().vec();
    scale_shape.pop_back();
    auto out_scale = torch::empty(scale_shape, inp.options().dtype(torch::kFloat32));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    quantize_rowwise_fp32_to_int8_kernel<<<static_cast<int>(M), 256, 0, stream>>>(
        inp.data_ptr<float>(),
        out_q.data_ptr<int8_t>(),
        out_scale.data_ptr<float>(),
        static_cast<int>(M),
        static_cast<int>(K)
    );
    return {out_q, out_scale};
}

torch::Tensor dp4a_gemm_gp102_cuda(
    torch::Tensor A_q,
    torch::Tensor B_q,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    c10::optional<torch::Tensor> bias_opt
) {
    TORCH_CHECK(A_q.is_cuda() && B_q.is_cuda(), "Must be CUDA");
    A_q = A_q.contiguous();
    B_q = B_q.contiguous();
    scale_a = scale_a.contiguous();
    scale_b = scale_b.contiguous();

    int M = static_cast<int>(A_q.size(0));
    int K = static_cast<int>(A_q.size(1));
    int N = static_cast<int>(B_q.size(0));
    TORCH_CHECK(B_q.size(1) == K && (K % 4 == 0), "K must match and be divisible by 4");

    auto C = torch::empty({M, N}, scale_a.options().dtype(torch::kFloat32));
    const float* bias_ptr = nullptr;
    torch::Tensor bias_c;
    if (bias_opt.has_value() && bias_opt.value().defined()) {
        bias_c = bias_opt.value().contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    dim3 block(16, 16);
    dim3 grid((N + G_BN - 1) / G_BN, (M + G_BM - 1) / G_BM);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    dp4a_gemm_gp102_128x128_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int32_t*>(A_q.data_ptr<int8_t>()),
        reinterpret_cast<const int32_t*>(B_q.data_ptr<int8_t>()),
        scale_a.data_ptr<float>(),
        scale_b.data_ptr<float>(),
        bias_ptr,
        C.data_ptr<float>(),
        M,
        N,
        K >> 2
    );
    return C;
}

torch::Tensor dp4a_gemm_cublas_cuda(
    torch::Tensor A_q,
    torch::Tensor B_q,
    torch::Tensor scale_a,
    torch::Tensor scale_b,
    c10::optional<torch::Tensor> bias_opt
) {
    TORCH_CHECK(A_q.is_cuda() && B_q.is_cuda(), "Must be CUDA");
    A_q = A_q.contiguous();
    B_q = B_q.contiguous();
    scale_a = scale_a.contiguous();
    scale_b = scale_b.contiguous();

    int M = static_cast<int>(A_q.size(0));
    int K = static_cast<int>(A_q.size(1));
    int N = static_cast<int>(B_q.size(0));
    TORCH_CHECK(B_q.size(1) == K && (K % 4 == 0) && (N % 4 == 0), "K and N must be divisible by 4");

    auto C_i32 = torch::empty({M, N}, A_q.options().dtype(torch::kInt32));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    int32_t alpha = 1;
    int32_t beta = 0;

    cublasStatus_t stat = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B_q.data_ptr<int8_t>(), CUDA_R_8I, K,
        A_q.data_ptr<int8_t>(), CUDA_R_8I, K,
        &beta,
        C_i32.data_ptr<int32_t>(), CUDA_R_32I, N,
        CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT
    );
    TORCH_CHECK(stat == CUBLAS_STATUS_SUCCESS, "cublasGemmEx(IDP4A) failed: ", int(stat));

    auto C_fp32 = torch::empty({M, N}, scale_a.options().dtype(torch::kFloat32));
    const float* bias_ptr = nullptr;
    torch::Tensor bias_c;
    if (bias_opt.has_value() && bias_opt.value().defined()) {
        bias_c = bias_opt.value().contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    int N4 = N >> 2;
    dim3 block(32, 8);
    dim3 grid((N4 + 31) / 32, (M + 7) / 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dequant_i32_to_fp32_vec4_kernel<<<grid, block, 0, stream>>>(
        C_i32.data_ptr<int32_t>(),
        scale_a.data_ptr<float>(),
        scale_b.data_ptr<float>(),
        bias_ptr,
        C_fp32.data_ptr<float>(),
        M,
        N
    );
    return C_fp32;
}

torch::Tensor dp4a_sage_attn_tiled_fwd_cuda(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    float sm_scale,
    bool causal
) {
    TORCH_CHECK(Q.is_cuda() && Q.size(3) == 128, "Pascal DP4A SageAttention-2 requires CUDA float32 with head_dim=128");
    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();

    int64_t B = Q.size(0), H = Q.size(1), Sq = Q.size(2), Sk = K.size(2);
    int64_t BH = B * H;
    int num_tiles = static_cast<int>((Sk + SA2_BC - 1) / SA2_BC);

    auto Q_flat = Q.view({BH, Sq, 128});
    auto K_flat = K.view({BH, Sk, 128});
    auto V_flat = V.view({BH, Sk, 128});

    // Single fused launch quantizes both K (per-row) & V (per-64-tile per-col) ONCE!
    auto K_q = torch::empty({BH, Sk, SA2_D4}, Q.options().dtype(torch::kInt32));
    auto K_sc = torch::empty({BH, Sk}, Q.options().dtype(torch::kFloat32));
    auto V_q = torch::empty({BH, num_tiles, SA2_BC4, 128}, Q.options().dtype(torch::kInt32));
    auto V_sc = torch::empty({BH, num_tiles, 128}, Q.options().dtype(torch::kFloat32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    quantize_kv_tiles_d128_kernel<<<dim3(num_tiles, static_cast<int>(BH)), 256, 0, stream>>>(
        K_flat.data_ptr<float>(),
        V_flat.data_ptr<float>(),
        K_q.data_ptr<int32_t>(),
        K_sc.data_ptr<float>(),
        V_q.data_ptr<int32_t>(),
        V_sc.data_ptr<float>(),
        static_cast<int>(Sk),
        num_tiles
    );

    auto O_flat = torch::empty_like(Q_flat);
    dim3 block(256);
    dim3 grid((static_cast<int>(Sq) + SA2_BR - 1) / SA2_BR, static_cast<int>(BH));

    dp4a_sage_attn_v2_d128_fwd_kernel<<<grid, block, 0, stream>>>(
        Q_flat.data_ptr<float>(),
        K_q.data_ptr<int32_t>(),
        V_q.data_ptr<int32_t>(),
        K_sc.data_ptr<float>(),
        V_sc.data_ptr<float>(),
        O_flat.data_ptr<float>(),
        static_cast<int>(Sq),
        static_cast<int>(Sk),
        num_tiles,
        sm_scale,
        causal
    );
    return O_flat.view({B, H, Sq, 128});
}

torch::Tensor causal_conv1d_silu_fwd_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "Must be CUDA");
    x = x.contiguous();
    weight = weight.contiguous();
    int B = static_cast<int>(x.size(0));
    int C = static_cast<int>(x.size(1));
    int L = static_cast<int>(x.size(2));
    int W = static_cast<int>(weight.size(1));
    TORCH_CHECK(W <= 8, "Supported kernel width <= 8");

    auto out = torch::empty_like(x);
    const float* bias_ptr = nullptr;
    torch::Tensor bias_c;
    if (bias_opt.has_value() && bias_opt.value().defined()) {
        bias_c = bias_opt.value().contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    dim3 block(256);
    dim3 grid((L + 255) / 256, B * C);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    causal_conv1d_silu_fwd_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        out.data_ptr<float>(),
        B, C, L, W
    );
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> causal_conv1d_silu_bwd_cuda(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt
) {
    grad_out = grad_out.contiguous();
    x = x.contiguous();
    weight = weight.contiguous();
    int B = static_cast<int>(x.size(0));
    int C = static_cast<int>(x.size(1));
    int L = static_cast<int>(x.size(2));
    int W = static_cast<int>(weight.size(1));

    auto grad_pre = torch::empty_like(x);
    auto grad_x = torch::empty_like(x);
    const float* bias_ptr = nullptr;
    torch::Tensor bias_c;
    if (bias_opt.has_value() && bias_opt.value().defined()) {
        bias_c = bias_opt.value().contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    dim3 block(256);
    dim3 grid((L + 255) / 256, B * C);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    causal_conv1d_silu_bwd_dx_kernel<<<grid, block, 0, stream>>>(
        grad_out.data_ptr<float>(),
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        grad_x.data_ptr<float>(),
        grad_pre.data_ptr<float>(),
        B, C, L, W
    );
    causal_conv1d_bwd_gather_dx_kernel<<<grid, block, 0, stream>>>(
        grad_pre.data_ptr<float>(),
        weight.data_ptr<float>(),
        grad_x.data_ptr<float>(),
        B, C, L, W
    );
    return {grad_x, grad_pre};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_rowwise", &quantize_rowwise_cuda, "Vectorized per-row FP32->INT8 quantizer");
    m.def("dp4a_gemm_gp102", &dp4a_gemm_gp102_cuda, "GP102 128x128x32 double-buffered LDS.128 fused DP4A GEMM");
    m.def("dp4a_gemm_cublas", &dp4a_gemm_cublas_cuda, "cuBLAS IDP4A GEMM + vectorized 128-bit dequant");
    m.def("dp4a_sage_attn_tiled_fwd", &dp4a_sage_attn_tiled_fwd_cuda, "32x32 SMEM-tiled Pascal DP4A SageAttention forward (D=128)");
    m.def("causal_conv1d_silu_fwd", &causal_conv1d_silu_fwd_cuda, "Fused GP102 causal Conv1D + SiLU forward");
    m.def("causal_conv1d_silu_bwd", &causal_conv1d_silu_bwd_cuda, "Fused GP102 causal Conv1D + SiLU backward");
}
