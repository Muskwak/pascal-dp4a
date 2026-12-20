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
// Kernel 4: Shared-Memory Tiled (32x32) Pascal DP4A SageAttention Forward
// Tiles Bc=32 keys & values into GP102 shared memory (32x fewer global K/V reads!),
// computes QK^T via __dp4a, online FP32 softmax, and tiled PV accumulation.
// Optimized for head_dim D = 128 (standard for Qwen3.5 / Llama / Qwen3).
// ----------------------------------------------------------------------------
constexpr int SA_BR = 32;
constexpr int SA_BC = 32;
constexpr int SA_D = 128;
constexpr int SA_D4 = SA_D / 4; // 32 int32 words per head

__global__ void __launch_bounds__(128, 2) dp4a_sage_attn_tiled_d128_fwd_kernel(
    const int32_t* __restrict__ Q_p,     // [BH, Sq, 32]
    const int32_t* __restrict__ K_p,     // [BH, Sk, 32]
    const float* __restrict__ V,         // [BH, Sk, 128]
    const float* __restrict__ Q_scale,   // [BH, Sq]
    const float* __restrict__ K_scale,   // [BH, Sk]
    float* __restrict__ O,               // [BH, Sq, 128]
    int Sq,
    int Sk,
    float sm_scale,
    bool causal
) {
    // 4 warps (128 threads): each warp processes 8 query rows (total 32 query rows per block)
    //Wait: 1 warp = 32 threads; let's assign 1 thread per query row? Better: 128 threads = 4 warps,
    // each warp owns 8 queries, or 1 block = 128 threads owning 32 queries (4 threads per query)!
    // Even cleaner & faster on GP102: 32 threads = 1 warp handles 1 query? No, 128 threads = 32 queries x 4 threads!
    // Actually: 1 thread per query row (32 threads) would only be 1 warp.
    // 4 threads per query row across 32 queries = 128 threads (4 warps):
    //   - Each thread holds 8 int32 words of Q (8*4=32 dims) and 32 FP32 output elems of O!
    //   - 4-thread butterfly reduction (__shfl_xor_sync with mask 1, 2) takes ONLY 2 shuffles!
    __shared__ int32_t K_s[SA_BC][SA_D4 + 1]; // 32 * 33 * 4B = 4.2 KB
    __shared__ float   V_s[SA_BC][SA_D + 1];  // 32 * 129 * 4B = 16.5 KB
    __shared__ float   Ksc_s[SA_BC];

    const int bh = blockIdx.y;
    const int q_block = blockIdx.x * SA_BR;
    const int tid = threadIdx.x; // 0..127
    const int q_local = tid >> 2; // 0..31
    const int sub = tid & 3;      // 0..3 (4 threads cooperate per query row)
    const int q_idx = q_block + q_local;
    const bool q_valid = (q_idx < Sq);

    // Load Q row slice into registers (8 int32 words per thread = 32 int8 dims)
    int32_t q_reg[8];
    float q_sc = 0.0f;
    if (q_valid) {
        const int32_t* q_row = Q_p + (static_cast<int64_t>(bh) * Sq + q_idx) * SA_D4;
        const int4* q4 = reinterpret_cast<const int4*>(q_row + sub * 8);
        int4 v0 = __ldg(q4);
        int4 v1 = __ldg(q4 + 1);
        q_reg[0] = v0.x; q_reg[1] = v0.y; q_reg[2] = v0.z; q_reg[3] = v0.w;
        q_reg[4] = v1.x; q_reg[5] = v1.y; q_reg[6] = v1.z; q_reg[7] = v1.w;
        q_sc = Q_scale[static_cast<int64_t>(bh) * Sq + q_idx] * sm_scale;
    }

    float o_acc[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) o_acc[d] = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    const int k_max = causal ? min(Sk, q_block + SA_BR) : Sk;
    const int32_t* k_base = K_p + static_cast<int64_t>(bh) * Sk * SA_D4;
    const float* v_base = V + static_cast<int64_t>(bh) * Sk * SA_D;
    const float* ksc_base = K_scale + static_cast<int64_t>(bh) * Sk;

    for (int kb = 0; kb < k_max; kb += SA_BC) {
        // Cooperative load of K_s[32][32] (128 threads * 8 int32 = 1024 int32 words = full tile!)
        int k_r = tid >> 2;
        int k_g = kb + k_r;
        int k_w = (tid & 3) * 8;
        if (k_g < Sk) {
            const int4* kp4 = reinterpret_cast<const int4*>(k_base + static_cast<int64_t>(k_g) * SA_D4 + k_w);
            int4 kv0 = __ldg(kp4);
            int4 kv1 = __ldg(kp4 + 1);
            K_s[k_r][k_w + 0] = kv0.x; K_s[k_r][k_w + 1] = kv0.y;
            K_s[k_r][k_w + 2] = kv0.z; K_s[k_r][k_w + 3] = kv0.w;
            K_s[k_r][k_w + 4] = kv1.x; K_s[k_r][k_w + 5] = kv1.y;
            K_s[k_r][k_w + 6] = kv1.z; K_s[k_r][k_w + 7] = kv1.w;
            if ((tid & 3) == 0) Ksc_s[k_r] = ksc_base[k_g];
        } else {
            for (int u = 0; u < 8; ++u) K_s[k_r][k_w + u] = 0;
            if ((tid & 3) == 0) Ksc_s[k_r] = 0.0f;
        }

        // Cooperative load of V_s[32][128] (128 threads * 32 floats = 4096 floats = full tile!)
        int v_c = (tid & 3) * 32;
        if (k_g < Sk) {
            const float4* vp4 = reinterpret_cast<const float4*>(v_base + static_cast<int64_t>(k_g) * SA_D + v_c);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float4 vf = __ldg(vp4 + u);
                V_s[k_r][v_c + u * 4 + 0] = vf.x;
                V_s[k_r][v_c + u * 4 + 1] = vf.y;
                V_s[k_r][v_c + u * 4 + 2] = vf.z;
                V_s[k_r][v_c + u * 4 + 3] = vf.w;
            }
        }
        __syncthreads();

        if (q_valid) {
            int j_end = min(SA_BC, Sk - kb);
            if (causal) j_end = min(j_end, q_idx - kb + 1);
            int d_off = sub * 32;

            for (int j = 0; j < j_end; ++j) {
                int32_t dot = 0;
                const int32_t* kr = &K_s[j][sub * 8];
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    dot = __dp4a(q_reg[w], kr[w], dot);
                }
                // 4-thread butterfly sum reduction (only 2 warp shuffles!)
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);

                float score = static_cast<float>(dot) * (q_sc * Ksc_s[j]);
                float m_new = fmaxf(m_i, score);
                float alpha = expf(m_i - m_new);
                float p = expf(score - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                const float* vr = &V_s[j][d_off];
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    o_acc[d] = o_acc[d] * alpha + p * vr[d];
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* o_row = O + (static_cast<int64_t>(bh) * Sq + q_idx) * SA_D + sub * 32;
        float4* o4 = reinterpret_cast<float4*>(o_row);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            o4[u] = make_float4(
                o_acc[u * 4 + 0] * inv_l,
                o_acc[u * 4 + 1] * inv_l,
                o_acc[u * 4 + 2] * inv_l,
                o_acc[u * 4 + 3] * inv_l
            );
        }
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
    TORCH_CHECK(Q.is_cuda() && Q.size(3) == 128, "Tiled Pascal SageAttention requires CUDA float32 with head_dim=128");
    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();

    int64_t B = Q.size(0), H = Q.size(1), Sq = Q.size(2), Sk = K.size(2);
    auto Q_flat = Q.view({B * H, Sq, 128});
    auto K_flat = K.view({B * H, Sk, 128});
    auto V_flat = V.view({B * H, Sk, 128});

    auto [Q_q, Q_sc] = quantize_rowwise_cuda(Q_flat);
    auto [K_q, K_sc] = quantize_rowwise_cuda(K_flat);
    auto O_flat = torch::empty_like(Q_flat);

    dim3 block(128);
    dim3 grid((static_cast<int>(Sq) + SA_BR - 1) / SA_BR, static_cast<int>(B * H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    dp4a_sage_attn_tiled_d128_fwd_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int32_t*>(Q_q.data_ptr<int8_t>()),
        reinterpret_cast<const int32_t*>(K_q.data_ptr<int8_t>()),
        V_flat.data_ptr<float>(),
        Q_sc.data_ptr<float>(),
        K_sc.data_ptr<float>(),
        O_flat.data_ptr<float>(),
        static_cast<int>(Sq),
        static_cast<int>(Sk),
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
