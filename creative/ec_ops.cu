// ec_ops.cu — Unified High-Throughput Native PTX Ampere+ Operator Core
// Zero cuBLAS, zero ggml, zero external ML libraries.
// Implements:
//   1. 3-tier BF16 GEMM:
//        - Fast vectorized BF16 GEMV (M <= 4)
//        - Double-buffered cp.async BM=128xBN=128xBK=32 L2-swizzled TensorCore BF16 GEMM
//        - Safe BM=64xBN=64xBK=32 BF16 TensorCore fallback
//   2. Native BF16 TensorCore FlashAttention-2 (D=64 & D=128, self/cross/GQA/sliding-window)
//   3. Zero-sync GPU-resident SiLU + Wan 2.2 FasterCache CFG/Euler + TRELLIS.2 x0-rescale Euler

#include "ec_ops.h"
#include "ec_ptx_common.cuh"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

// Shared PTX aliases (implemented once in ec_ptx_common.cuh)
#define ops_mma_bf16          ec_mma_bf16
#define ops_mma_s8            ec_mma_s8
#define ops_cp_async_16       ec_cp_async_16
#define ops_cp_async_commit   ec_cp_async_commit
#define ops_cp_async_wait     ec_cp_async_wait
#define ops_ldmatrix_x4       ec_ldmatrix_x4
#define ops_ldmatrix_x2_trans ec_ldmatrix_x2_trans
#define ops_swiz64_b          ec_swiz64_b
#define ops_swiz32_bf16       ec_swiz32_h
#define ops_f32_to_bf16       ec_f32_to_bf16_rn
#define ops_pack_bf16x2       ec_pack_bf16x2
#define ops_bf16_to_f32       ec_bf16_to_f32_rn
#define ops_warp_sum_f        ec_warp_sum_f
#define ops_warp_sum_d        ec_warp_sum_d64
#define ops_warp_max_f        ec_warp_max_f

// ===========================================================================
// 1A. Tier A: Fast Vectorized BF16 GEMV (M <= 4, 16B aligned, K % 8 == 0)
// ===========================================================================
__global__ void __launch_bounds__(128) k_ops_gemv_bf16(
    const uint16_t *__restrict__ X, const uint16_t *__restrict__ W,
    const float *__restrict__ bias,
    float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint16_t *wr = W + (long)n * K;
  const int k8 = K >> 3;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = ((const uint4 *)wr)[i];
    const uint16_t *wb = (const uint16_t *)&wv;
    float wf[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) wf[j] = ops_bf16_to_f32(wb[j]);

    #pragma unroll
    for (int m = 0; m < 4; m++) {
      if (m < M) {
        const uint4 xv = ((const uint4 *)(X + (long)m * K))[i];
        const uint16_t *xb = (const uint16_t *)&xv;
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[m] = fmaf(ops_bf16_to_f32(xb[j]), wf[j], acc[m]);
      }
    }
  }

  const float b = bias ? bias[n] : 0.0f;
  #pragma unroll
  for (int m = 0; m < 4; m++) {
    if (m < M) {
      float sum = ops_warp_sum_f(acc[m]);
      if (lane == 0) {
        float v = sum + b;
        if (Y_f32)  Y_f32[(long)m * N + n]  = v;
        if (Y_bf16) Y_bf16[(long)m * N + n] = ops_f32_to_bf16(v);
      }
    }
  }
}

// ===========================================================================
// 1B. Tier B: High-Throughput Double-Buffered cp.async BM=128xBN=128xBK=32
//     L2-Swizzled BF16 TensorCore GEMM (8 warps / 256 threads, 40 KB smem)
//     Each warp computes 32x64 = 2x8 MMA tiles (m16n8k16), bank-conflict-free!
// ===========================================================================
__global__ void __launch_bounds__(256, 2) k_ops_gemm_bf16_128(
    const uint16_t *__restrict__ X, const uint16_t *__restrict__ W,
    const float *__restrict__ bias,
    float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 32, STRIDE = 40; // 80B/row -> 32/32 bank-conflict-free
  __shared__ __align__(16) uint16_t sX[2][BM * STRIDE];
  __shared__ __align__(16) uint16_t sW[2][BN * STRIDE];

  // L2-friendly CTA rasterization swizzle (8-row M-tile strips across N)
  const int n_tiles = gridDim.x;
  const int m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int wm   = (warp >> 1) * 32; // 0, 32, 64, 96
  const int wn   = (warp & 1)  * 64; // 0, 64

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  // Precompute thread's 2 cooperative uint4 load coordinates (256 threads * 2 = 512 uint4s = 128x32 bf16)
  const int r0 = (tid) >> 2,         c0 = (tid & 3) * 8;
  const int r1 = (tid + 256) >> 2,   c1 = ((tid + 256) & 3) * 8;
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int gn0 = n0 + r0, gn1 = n0 + r1;

  // Prologue: async load stage 0 (kb = 0)
  {
    const int px0 = (gm0 < M) && (c0 < K);
    const int px1 = (gm1 < M) && (c1 < K);
    const int pw0 = (gn0 < N) && (c0 < K);
    const int pw1 = (gn1 < N) && (c1 < K);
    ops_cp_async_16(sX[0] + r0 * STRIDE + c0, px0 ? (X + (long)gm0 * K + c0) : X, px0);
    ops_cp_async_16(sX[0] + r1 * STRIDE + c1, px1 ? (X + (long)gm1 * K + c1) : X, px1);
    ops_cp_async_16(sW[0] + r0 * STRIDE + c0, pw0 ? (W + (long)gn0 * K + c0) : W, pw0);
    ops_cp_async_16(sW[0] + r1 * STRIDE + c1, pw1 ? (W + (long)gn1 * K + c1) : W, pw1);
    ops_cp_async_commit();
  }

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK;
    const int has_next = (k_next < K);
    const int nxt = cur ^ 1;

    if (has_next) {
      const int px0 = (gm0 < M) && (k_next + c0 < K);
      const int px1 = (gm1 < M) && (k_next + c1 < K);
      const int pw0 = (gn0 < N) && (k_next + c0 < K);
      const int pw1 = (gn1 < N) && (k_next + c1 < K);
      ops_cp_async_16(sX[nxt] + r0 * STRIDE + c0, px0 ? (X + (long)gm0 * K + k_next + c0) : X, px0);
      ops_cp_async_16(sX[nxt] + r1 * STRIDE + c1, px1 ? (X + (long)gm1 * K + k_next + c1) : X, px1);
      ops_cp_async_16(sW[nxt] + r0 * STRIDE + c0, pw0 ? (W + (long)gn0 * K + k_next + c0) : W, pw0);
      ops_cp_async_16(sW[nxt] + r1 * STRIDE + c1, pw1 ? (W + (long)gn1 * K + k_next + c1) : W, pw1);
      ops_cp_async_commit();
      ops_cp_async_wait<1>();
    } else {
      ops_cp_async_wait<0>();
    }
    __syncthreads();

    const uint16_t *curX = sX[cur];
    const uint16_t *curW = sW[cur];

    // 2 K-substeps of 16 -> 32 MMAs per warp
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int ko = ks * 16;
      uint32_t a_frag[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        const uint16_t *xr0 = curX + (wm + mi * 16 + g) * STRIDE + ko;
        const uint16_t *xr8 = xr0 + 8 * STRIDE;
        a_frag[mi][0] = *(const uint32_t *)(xr0 + 2 * t);
        a_frag[mi][1] = *(const uint32_t *)(xr8 + 2 * t);
        a_frag[mi][2] = *(const uint32_t *)(xr0 + 8 + 2 * t);
        a_frag[mi][3] = *(const uint32_t *)(xr8 + 8 + 2 * t);
      }
      #pragma unroll
      for (int ni = 0; ni < 8; ni++) {
        const uint16_t *wr = curW + (wn + ni * 8 + g) * STRIDE + ko;
        const uint32_t b0 = *(const uint32_t *)(wr + 2 * t);
        const uint32_t b1 = *(const uint32_t *)(wr + 8 + 2 * t);
        ops_mma_bf16(acc[0][ni], a_frag[0], b0, b1);
        ops_mma_bf16(acc[1][ni], a_frag[1], b0, b1);
      }
    }
    __syncthreads();
    cur = nxt;
  }

  // Vectorized store (2 adjacent output columns per lane -> float2 / uint32_t!)
  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const float v0 = acc[mi][ni][2 * h8 + 0] + b0;
        const float v1 = acc[mi][ni][2 * h8 + 1] + b1;
        const long off = (long)r * N + col;
        if (col1_ok && ((N & 1) == 0)) {
          if (Y_f32)  *(float2 *)(Y_f32 + off) = make_float2(v0, v1);
          if (Y_bf16) *(uint32_t *)(Y_bf16 + off) = ops_pack_bf16x2(v0, v1);
        } else {
          if (Y_f32) {
            Y_f32[off] = v0;
            if (col1_ok) Y_f32[off + 1] = v1;
          }
          if (Y_bf16) {
            Y_bf16[off] = ops_f32_to_bf16(v0);
            if (col1_ok) Y_bf16[off + 1] = ops_f32_to_bf16(v1);
          }
        }
      }
    }
  }
}

// ===========================================================================
// 1C. Tier C: Safe BM=64xBN=64xBK=32 BF16 TensorCore GEMM (any M, N, K)
// ===========================================================================
__global__ void __launch_bounds__(128) k_ops_gemm_bf16_64(
    const uint16_t *__restrict__ X, const uint16_t *__restrict__ W,
    const float *__restrict__ bias,
    float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int M, int N, int K) {
  constexpr int BM = 64, BN = 64, BK = 32, STRIDE = 40;
  __shared__ __align__(16) uint16_t sX[BM * STRIDE];
  __shared__ __align__(16) uint16_t sW[BN * STRIDE];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int wm = (warp >> 1) * 32;
  const int wn = (warp & 1) * 32;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const bool fast_k = ((K & 7) == 0) && ((((uintptr_t)X | (uintptr_t)W) & 15) == 0);
  for (int kb = 0; kb < K; kb += BK) {
    if (fast_k && (kb + BK <= K)) {
      #pragma unroll
      for (int iter = 0; iter < 2; iter++) {
        const int idx = threadIdx.x + iter * 128;
        const int r = idx >> 2;
        const int c = (idx & 3) * 8;
        uint4 vx = make_uint4(0, 0, 0, 0);
        if (m0 + r < M) vx = *(const uint4 *)(X + (long)(m0 + r) * K + kb + c);
        *(uint4 *)(sX + r * STRIDE + c) = vx;
        uint4 vw = make_uint4(0, 0, 0, 0);
        if (n0 + r < N) vw = *(const uint4 *)(W + (long)(n0 + r) * K + kb + c);
        *(uint4 *)(sW + r * STRIDE + c) = vw;
      }
    } else {
      for (int idx = threadIdx.x; idx < BM * BK; idx += 128) {
        const int r = idx / BK, c = idx % BK;
        sX[r * STRIDE + c] = (m0 + r < M && kb + c < K) ? X[(long)(m0 + r) * K + kb + c] : 0;
        sW[r * STRIDE + c] = (n0 + r < N && kb + c < K) ? W[(long)(n0 + r) * K + kb + c] : 0;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int ko = ks * 16;
      uint32_t a_frag[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        const uint16_t *xr0 = sX + (wm + mi * 16 + g) * STRIDE + ko;
        const uint16_t *xr8 = xr0 + 8 * STRIDE;
        a_frag[mi][0] = *(const uint32_t *)(xr0 + 2 * t);
        a_frag[mi][1] = *(const uint32_t *)(xr8 + 2 * t);
        a_frag[mi][2] = *(const uint32_t *)(xr0 + 8 + 2 * t);
        a_frag[mi][3] = *(const uint32_t *)(xr8 + 8 + 2 * t);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        const uint16_t *wr = sW + (wn + ni * 8 + g) * STRIDE + ko;
        const uint32_t b0 = *(const uint32_t *)(wr + 2 * t);
        const uint32_t b1 = *(const uint32_t *)(wr + 8 + 2 * t);
        ops_mma_bf16(acc[0][ni], a_frag[0], b0, b1);
        ops_mma_bf16(acc[1][ni], a_frag[1], b0, b1);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int r = m0 + wm + mi * 16 + g + 8 * (e >> 1);
        const int c = n0 + wn + ni * 8 + 2 * t + (e & 1);
        if (r < M && c < N) {
          float v = acc[mi][ni][e] + (bias ? bias[c] : 0.0f);
          if (Y_f32)  Y_f32[(long)r * N + c]  = v;
          if (Y_bf16) Y_bf16[(long)r * N + c] = ops_f32_to_bf16(v);
        }
      }
    }
  }
}

extern "C" int ec_ops_gemm_bf16(
    const uint16_t *X, const uint16_t *W, const float *bias,
    float *Y_f32, uint16_t *Y_bf16,
    int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return -1;
  static int s_carveout_set = 0;
  if (!s_carveout_set) {
    cudaFuncSetAttribute(k_ops_gemm_bf16_128,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    s_carveout_set = 1;
  }

  const int aligned16 = ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0) && ((K & 7) == 0);
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  if (M <= 4 && aligned16) {
    k_ops_gemv_bf16<<<(N + 3) / 4, 128, 0, stream>>>(X, W, bias, Y_f32, Y_bf16, M, N, K);
  } else if (M >= 64 && N >= 64 && aligned16 && tiles128 >= 48) {
    dim3 grd((N + 127) / 128, (M + 127) / 128);
    k_ops_gemm_bf16_128<<<grd, 256, 0, stream>>>(X, W, bias, Y_f32, Y_bf16, M, N, K);
  } else {
    dim3 grd((N + 63) / 64, (M + 63) / 64);
    k_ops_gemm_bf16_64<<<grd, 128, 0, stream>>>(X, W, bias, Y_f32, Y_bf16, M, N, K);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 2. Unified Native BF16 TensorCore FlashAttention-2 (D = 64 or 128)
//    Supports arbitrary Lq != Lkv, GQA (Hq / Hkv), and optional sliding window.
//    Zero FP16 65504 overflow! Direct BF16 Q/K/V -> direct BF16/F32 output!
// ===========================================================================
template <int D>
__global__ void __launch_bounds__(128) k_ops_fa2_bf16(
    const uint16_t *__restrict__ Q,
    const uint16_t *__restrict__ K,
    const uint16_t *__restrict__ V,
    float *__restrict__ O_f32,
    uint16_t *__restrict__ O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int gqa_ratio, float scale, int window) {
  constexpr int KC = D / 16;  // 4 for D=64, 8 for D=128
  constexpr int DT = D / 8;   // 8 for D=64, 16 for D=128
  constexpr int LK = D + 8;   // conflict-free K stride
  constexpr int LV = 72;      // conflict-free transposed V stride (64 + 8)
  __shared__ __align__(16) uint16_t sK[64 * LK];
  __shared__ __align__(16) uint16_t sVt[D * LV];

  const int hh   = blockIdx.y;
  const int hkv  = hh / gqa_ratio;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int qr   = blockIdx.x * 64 + warp * 16;
  const int E    = Hq * D;

  const uint16_t *qg = Q + (long)hh  * Lq_pad  * D;
  const uint16_t *kg = K + (long)hkv * Lkv_pad * D;
  const uint16_t *vg = V + (long)hkv * Lkv_pad * D;

  const int q0 = qr + g;
  const int q1 = qr + g + 8;
  const int r0 = (q0 < Lq) ? q0 : (Lq - 1);
  const int r8 = (q1 < Lq) ? q1 : (Lq - 1);

  // Compute block-level & lane-level KV bounds for optional symmetric sliding window
  int kb_start = 0, kb_end = Lkv;
  int wlo0 = 0, whi0 = Lkv - 1;
  int wlo1 = 0, whi1 = Lkv - 1;
  if (window > 0) {
    int blk_q_min = blockIdx.x * 64;
    int blk_q_max = blk_q_min + 63;
    if (blk_q_max >= Lq) blk_q_max = Lq - 1;
    kb_start = blk_q_min - window;
    if (kb_start < 0) kb_start = 0;
    kb_start &= ~63; // align to 64
    kb_end = blk_q_max + window + 1;
    if (kb_end > Lkv) kb_end = Lkv;

    wlo0 = q0 - window; if (wlo0 < 0) wlo0 = 0;
    whi0 = q0 + window; if (whi0 >= Lkv) whi0 = Lkv - 1;
    wlo1 = q1 - window; if (wlo1 < 0) wlo1 = 0;
    whi1 = q1 + window; if (whi1 >= Lkv) whi1 = Lkv - 1;
  }

  // Load Q fragments into registers once for the entire KV sweep
  uint32_t qa[KC][4];
  {
    const uint16_t *q0p = qg + (long)r0 * D;
    const uint16_t *q8p = qg + (long)r8 * D;
    #pragma unroll
    for (int kc = 0; kc < KC; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0p + kc * 16 + 2 * t);
      qa[kc][1] = *(const uint32_t *)(q8p + kc * 16 + 2 * t);
      qa[kc][2] = *(const uint32_t *)(q0p + kc * 16 + 8 + 2 * t);
      qa[kc][3] = *(const uint32_t *)(q8p + kc * 16 + 8 + 2 * t);
    }
  }

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;

  for (int kb = kb_start; kb < kb_end; kb += 64) {
    __syncthreads();
    for (int i = threadIdx.x; i < 64 * DT; i += 128) {
      const int r = i / DT, c = (i % DT) * 8;
      uint4 kv_val = make_uint4(0, 0, 0, 0), vv_val = make_uint4(0, 0, 0, 0);
      if (kb + r < Lkv) {
        kv_val = *(const uint4 *)(kg + (long)(kb + r) * D + c);
        vv_val = *(const uint4 *)(vg + (long)(kb + r) * D + c);
      }
      *(uint4 *)(sK + r * LK + c) = kv_val;
      const uint16_t *vv = (const uint16_t *)&vv_val;
      #pragma unroll
      for (int j = 0; j < 8; j++) sVt[(c + j) * LV + r] = vv[j];
    }
    __syncthreads();

    float s[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
      const uint16_t *kr = sK + (nt * 8 + g) * LK + 2 * t;
      #pragma unroll
      for (int kc = 0; kc < KC; kc++) {
        ops_mma_bf16(s[nt], qa[kc], *(const uint32_t *)(kr + kc * 16), *(const uint32_t *)(kr + kc * 16 + 8));
      }
    }

    const float scale_l2 = scale * 1.44269504088896340736f;
    float mx0 = -INFINITY, mx1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        const int kidx = kb + nt * 8 + 2 * t + j;
        const bool ok0 = (kidx >= wlo0 && kidx <= whi0);
        const bool ok1 = (kidx >= wlo1 && kidx <= whi1);
        s[nt][j]     = ok0 ? (s[nt][j]     * scale_l2) : -INFINITY;
        s[nt][2 + j] = ok1 ? (s[nt][2 + j] * scale_l2) : -INFINITY;
        mx0 = fmaxf(mx0, s[nt][j]);
        mx1 = fmaxf(mx1, s[nt][2 + j]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float Mn0 = fmaxf(M0, mx0), Mn1 = fmaxf(M1, mx1);
    const float ms0 = (Mn0 > -1e30f) ? exp2f(M0 - Mn0) : 0.0f;
    const float ms1 = (Mn1 > -1e30f) ? exp2f(M1 - Mn1) : 0.0f;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        s[nt][j]     = (s[nt][j]     > -1e30f) ? exp2f(s[nt][j]     - Mn0) : 0.0f;
        s[nt][2 + j] = (s[nt][2 + j] > -1e30f) ? exp2f(s[nt][2 + j] - Mn1) : 0.0f;
        sum0 += s[nt][j];
        sum1 += s[nt][2 + j];
      }
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

    l0 = l0 * ms0 + sum0; l1 = l1 * ms1 + sum1;
    M0 = Mn0; M1 = Mn1;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      o[dt][0] *= ms0; o[dt][1] *= ms0;
      o[dt][2] *= ms1; o[dt][3] *= ms1;
    }

    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
      const uint32_t pa[4] = {
        ops_pack_bf16x2(s[2 * kc][0],     s[2 * kc][1]),
        ops_pack_bf16x2(s[2 * kc][2],     s[2 * kc][3]),
        ops_pack_bf16x2(s[2 * kc + 1][0], s[2 * kc + 1][1]),
        ops_pack_bf16x2(s[2 * kc + 1][2], s[2 * kc + 1][3]),
      };
      #pragma unroll
      for (int dt = 0; dt < DT; dt++) {
        const uint16_t *vr = sVt + (dt * 8 + g) * LV + kc * 16 + 2 * t;
        ops_mma_bf16(o[dt], pa, *(const uint32_t *)vr, *(const uint32_t *)(vr + 8));
      }
    }
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int h8 = 0; h8 < 2; h8++) {
    const int q = qr + g + 8 * h8;
    if (q >= Lq) continue;
    const float inv = h8 ? inv1 : inv0;
    float    *df = O_f32  ? (O_f32  + (long)q * E + hh * D) : nullptr;
    uint16_t *db = O_bf16 ? (O_bf16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * h8]     * inv;
      const float v1 = o[dt][2 * h8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      if (df) *(float2 *)(df + col)   = make_float2(v0, v1);
      if (db) *(uint32_t *)(db + col) = ops_pack_bf16x2(v0, v1);
    }
  }
}

// High-Throughput BM=128 (8-warp) Overlapped cp.async + ldmatrix.x4 + ldmatrix.trans + exp2f BF16 FA2 (D=128)
__global__ void __launch_bounds__(256) k_ops_fa2_bf16_d128_bm128(
    const uint16_t *__restrict__ Q,
    const uint16_t *__restrict__ K,
    const uint16_t *__restrict__ V,
    float *__restrict__ O_f32,
    uint16_t *__restrict__ O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int gqa_ratio, float scale, int window) {
  constexpr int D = 128, KC = 8, DT = 16, LK = 136, LV = 136;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint16_t *sK0 = (uint16_t *)smem_raw;
  uint16_t *sK1 = sK0 + 64 * LK;
  uint16_t *sV  = sK1 + 64 * LK;

  const int hh   = blockIdx.y;
  const int hkv  = hh / gqa_ratio;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int qr   = blockIdx.x * 128 + warp * 16;
  const int E    = Hq * D;

  const uint16_t *qg = Q + (long)hh  * Lq_pad  * D;
  const uint16_t *kg = K + (long)hkv * Lkv_pad * D;
  const uint16_t *vg = V + (long)hkv * Lkv_pad * D;

  const int q0 = qr + g;
  const int q1 = qr + g + 8;
  const int r0 = (q0 < Lq) ? q0 : (Lq - 1);
  const int r8 = (q1 < Lq) ? q1 : (Lq - 1);

  int kb_start = 0, kb_end = Lkv;
  int wlo0 = 0, whi0 = Lkv - 1;
  int wlo1 = 0, whi1 = Lkv - 1;
  if (window > 0) {
    int blk_q_min = blockIdx.x * 128;
    int blk_q_max = blk_q_min + 127;
    if (blk_q_max >= Lq) blk_q_max = Lq - 1;
    kb_start = blk_q_min - window;
    if (kb_start < 0) kb_start = 0;
    kb_start &= ~63;
    kb_end = blk_q_max + window + 1;
    if (kb_end > Lkv) kb_end = Lkv;
    wlo0 = q0 - window; if (wlo0 < 0) wlo0 = 0;
    whi0 = q0 + window; if (whi0 >= Lkv) whi0 = Lkv - 1;
    wlo1 = q1 - window; if (wlo1 < 0) wlo1 = 0;
    whi1 = q1 + window; if (whi1 >= Lkv) whi1 = Lkv - 1;
  }

  uint32_t qa[KC][4];
  {
    const uint16_t *q0p = qg + (long)r0 * D;
    const uint16_t *q8p = qg + (long)r8 * D;
    #pragma unroll
    for (int kc = 0; kc < KC; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0p + kc * 16 + 2 * t);
      qa[kc][1] = *(const uint32_t *)(q8p + kc * 16 + 2 * t);
      qa[kc][2] = *(const uint32_t *)(q0p + kc * 16 + 8 + 2 * t);
      qa[kc][3] = *(const uint32_t *)(q8p + kc * 16 + 8 + 2 * t);
    }
  }

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;
  const float scale_l2 = scale * 1.44269504088896340736f;

  // Prologue: async load K[kb_start] into sK0
  if (kb_start < kb_end) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const int idx = tid + i * 256;
      const int r = idx >> 4, c = (idx & 15) * 8;
      const int pk = (kb_start + r < Lkv);
      ops_cp_async_16(sK0 + r * LK + c, pk ? (kg + (long)(kb_start + r) * D + c) : kg, pk);
    }
    ops_cp_async_commit();
    ops_cp_async_wait<0>();
    __syncthreads();
  }

  int cur = 0;
  for (int kb = kb_start; kb < kb_end; kb += 64) {
    uint16_t *curK = cur ? sK1 : sK0;
    uint16_t *nxtK = cur ? sK0 : sK1;

    // 1. Issue async load of V[kb] in background while computing Q @ K^T + softmax!
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const int idx = tid + i * 256;
      const int r = idx >> 4, c = (idx & 15) * 8;
      const int pv = (kb + r < Lkv);
      ops_cp_async_16(sV + r * LV + c, pv ? (vg + (long)(kb + r) * D + c) : vg, pv);
    }
    ops_cp_async_commit();

    // 2. Q @ K^T via ldmatrix.x4 (loads 2 N-tiles per instruction, zero bank conflicts!)
    float s[8][4];
    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = 2 * np + 1;
      s[nt0][0] = s[nt0][1] = s[nt0][2] = s[nt0][3] = 0.0f;
      s[nt1][0] = s[nt1][1] = s[nt1][2] = s[nt1][3] = 0.0f;
      const int b_row = (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      const int c_off = (mat_id & 1) * 8;
      #pragma unroll
      for (int kc = 0; kc < KC; kc++) {
        uint32_t kb_f[4];
        ops_ldmatrix_x4(kb_f, curK + b_row * LK + kc * 16 + c_off);
        ops_mma_bf16(s[nt0], qa[kc], kb_f[0], kb_f[1]);
        ops_mma_bf16(s[nt1], qa[kc], kb_f[2], kb_f[3]);
      }
    }

    // 3. Fast base-2 online softmax
    float mx0 = -INFINITY, mx1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        const int kidx = kb + nt * 8 + 2 * t + j;
        const bool ok0 = (kidx >= wlo0 && kidx <= whi0);
        const bool ok1 = (kidx >= wlo1 && kidx <= whi1);
        s[nt][j]     = ok0 ? (s[nt][j]     * scale_l2) : -INFINITY;
        s[nt][2 + j] = ok1 ? (s[nt][2 + j] * scale_l2) : -INFINITY;
        mx0 = fmaxf(mx0, s[nt][j]);
        mx1 = fmaxf(mx1, s[nt][2 + j]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float Mn0 = fmaxf(M0, mx0), Mn1 = fmaxf(M1, mx1);
    const float ms0 = (Mn0 > -1e30f) ? exp2f(M0 - Mn0) : 0.0f;
    const float ms1 = (Mn1 > -1e30f) ? exp2f(M1 - Mn1) : 0.0f;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        s[nt][j]     = (s[nt][j]     > -1e30f) ? exp2f(s[nt][j]     - Mn0) : 0.0f;
        s[nt][2 + j] = (s[nt][2 + j] > -1e30f) ? exp2f(s[nt][2 + j] - Mn1) : 0.0f;
        sum0 += s[nt][j];
        sum1 += s[nt][2 + j];
      }
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

    l0 = l0 * ms0 + sum0; l1 = l1 * ms1 + sum1;
    M0 = Mn0; M1 = Mn1;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      o[dt][0] *= ms0; o[dt][1] *= ms0;
      o[dt][2] *= ms1; o[dt][3] *= ms1;
    }

    // 4. Wait for V[kb] to arrive
    ops_cp_async_wait<0>();
    __syncthreads();

    // 5. Issue async load of K[kb+64] in background while computing P @ V!
    const int k_next = kb + 64;
    const int has_next = (k_next < kb_end);
    if (has_next) {
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        const int idx = tid + i * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        const int pk = (k_next + r < Lkv);
        ops_cp_async_16(nxtK + r * LK + c, pk ? (kg + (long)(k_next + r) * D + c) : kg, pk);
      }
      ops_cp_async_commit();
    }

    // 6. P @ V via hardware ldmatrix.m8n8.x2.trans
    const int ldm_r = lane & 15;
    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
      const uint32_t pa[4] = {
        ops_pack_bf16x2(s[2 * kc][0],     s[2 * kc][1]),
        ops_pack_bf16x2(s[2 * kc][2],     s[2 * kc][3]),
        ops_pack_bf16x2(s[2 * kc + 1][0], s[2 * kc + 1][1]),
        ops_pack_bf16x2(s[2 * kc + 1][2], s[2 * kc + 1][3]),
      };
      const uint16_t *v_row = sV + (kc * 16 + ldm_r) * LV;
      #pragma unroll
      for (int dt = 0; dt < DT; dt++) {
        uint32_t vb0, vb1;
        ops_ldmatrix_x2_trans(vb0, vb1, v_row + dt * 8);
        ops_mma_bf16(o[dt], pa, vb0, vb1);
      }
    }

    if (has_next) {
      ops_cp_async_wait<0>();
      __syncthreads();
    }
    cur ^= 1;
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int h8 = 0; h8 < 2; h8++) {
    const int q = qr + g + 8 * h8;
    if (q >= Lq) continue;
    const float inv = h8 ? inv1 : inv0;
    float    *df = O_f32  ? (O_f32  + (long)q * E + hh * D) : nullptr;
    uint16_t *db = O_bf16 ? (O_bf16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * h8]     * inv;
      const float v1 = o[dt][2 * h8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      if (df) *(float2 *)(df + col)   = make_float2(v0, v1);
      if (db) *(uint32_t *)(db + col) = ops_pack_bf16x2(v0, v1);
    }
  }
}

extern "C" int ec_ops_fa2_bf16(
    const uint16_t *Q, const uint16_t *K, const uint16_t *V,
    float *O_f32, uint16_t *O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int Hkv, int D, float scale, int window,
    cudaStream_t stream) {
  if (Lq <= 0 || Lkv <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return -1;
  const int gqa_ratio = Hq / Hkv;
  if (D == 64) {
    dim3 grd((Lq + 63) / 64, Hq);
    k_ops_fa2_bf16<64><<<grd, 128, 0, stream>>>(
        Q, K, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, gqa_ratio, scale, window);
  } else if (D == 128) {
    static int s_fa2_smem_set = 0;
    constexpr size_t FA2_SMEM = (size_t)(3 * 64 * 136) * sizeof(uint16_t); // 52,224 B
    if (!s_fa2_smem_set) {
      cudaFuncSetAttribute(k_ops_fa2_bf16_d128_bm128, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)FA2_SMEM);
      s_fa2_smem_set = 1;
    }
    const int aligned16 = ((((uintptr_t)K | (uintptr_t)V) & 15u) == 0);
    if (aligned16 && Lq >= 64) {
      dim3 grd((Lq + 127) / 128, Hq);
      k_ops_fa2_bf16_d128_bm128<<<grd, 256, FA2_SMEM, stream>>>(
          Q, K, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, gqa_ratio, scale, window);
    } else {
      dim3 grd((Lq + 63) / 64, Hq);
      k_ops_fa2_bf16<128><<<grd, 128, 0, stream>>>(
          Q, K, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, gqa_ratio, scale, window);
    }
  } else {
    return -2;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 3. GPU-Resident SiLU + Wan 2.2 CFG/FasterCache Euler + TRELLIS.2 x0-Rescale Euler
// ===========================================================================

__global__ void k_ops_silu_f32_to_bf16(const float *__restrict__ src, uint16_t *__restrict__ dst, long n) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float x = src[i];
    dst[i] = ops_f32_to_bf16(x / (1.0f + expf(-x)));
  }
}

extern "C" int ec_ops_silu_f32_to_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream) {
  if (n <= 0) return -1;
  k_ops_silu_f32_to_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_ops_wan_cfg_euler(
    float *__restrict__ xt, const float *__restrict__ vp, const float *__restrict__ vn,
    float *__restrict__ delta_cache, long n, float dt, float cfg_scale, int mode) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v;
  if (mode == 0) {
    v = vp[i];
  } else if (mode == 1) {
    const float d = vp[i] - vn[i];
    if (delta_cache) delta_cache[i] = d;
    v = vn[i] + cfg_scale * d;
  } else {
    // FasterCache delta reuse: vn + cfg * (vp - vn) == vp + (cfg - 1) * delta
    v = vp[i] + (cfg_scale - 1.0f) * delta_cache[i];
  }
  xt[i] -= dt * v;
}

extern "C" int ec_ops_wan_cfg_euler(
    float *xt, const float *vp, const float *vn, float *delta_cache,
    long n, float dt, float cfg_scale, int mode, cudaStream_t stream) {
  if (n <= 0) return -1;
  k_ops_wan_cfg_euler<<<(int)((n + 255) / 256), 256, 0, stream>>>(
      xt, vp, vn, delta_cache, n, dt, cfg_scale, mode);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_ops_trellis_euler_nocfg(
    float *__restrict__ xt, const float *__restrict__ vp, int n, float dt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) xt[i] -= dt * vp[i];
}

// Single-CTA exact double-precision x0-space variance rescale + Euler step (TRELLIS.2 N*8 = 32768)
__global__ void k_ops_trellis_cfg_rescale_euler(
    float *__restrict__ xt, const float *__restrict__ vp, const float *__restrict__ vn,
    int n, float dt, float a, float b, float cfg_scale, float rescale) {
  __shared__ double sm_p[16], sm_c[16];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw = blockDim.x >> 5;

  // Pass 1: means of x0_p and x0_c in double precision
  double mp = 0.0, mc = 0.0;
  for (int i = tid; i < n; i += blockDim.x) {
    const float x = xt[i], p = vp[i], u = vn[i];
    const float vc = cfg_scale * p + (1.0f - cfg_scale) * u;
    mp += (double)(a * x - b * p);
    mc += (double)(a * x - b * vc);
  }
  mp = ops_warp_sum_d(mp);
  mc = ops_warp_sum_d(mc);
  if (lane == 0) { sm_p[warp] = mp; sm_c[warp] = mc; }
  __syncthreads();
  if (tid < 32) {
    double bp = (tid < nw) ? sm_p[tid] : 0.0;
    double bc = (tid < nw) ? sm_c[tid] : 0.0;
    bp = ops_warp_sum_d(bp);
    bc = ops_warp_sum_d(bc);
    if (tid == 0) {
      sm_p[0] = bp / (double)n;
      sm_c[0] = bc / (double)n;
    }
  }
  __syncthreads();
  const double mean_p = sm_p[0], mean_c = sm_c[0];

  // Pass 2: variances of x0_p and x0_c
  double vp_acc = 0.0, vc_acc = 0.0;
  for (int i = tid; i < n; i += blockDim.x) {
    const float x = xt[i], p = vp[i], u = vn[i];
    const float vc = cfg_scale * p + (1.0f - cfg_scale) * u;
    const double dp = (double)(a * x - b * p) - mean_p;
    const double dc = (double)(a * x - b * vc) - mean_c;
    vp_acc += dp * dp;
    vc_acc += dc * dc;
  }
  vp_acc = ops_warp_sum_d(vp_acc);
  vc_acc = ops_warp_sum_d(vc_acc);
  if (lane == 0) { sm_p[warp] = vp_acc; sm_c[warp] = vc_acc; }
  __syncthreads();
  if (tid < 32) {
    double bp = (tid < nw) ? sm_p[tid] : 0.0;
    double bc = (tid < nw) ? sm_c[tid] : 0.0;
    bp = ops_warp_sum_d(bp);
    bc = ops_warp_sum_d(bc);
    if (tid == 0) {
      sm_p[0] = sqrt(bp / (double)n + 1e-12) / sqrt(bc / (double)n + 1e-12);
    }
  }
  __syncthreads();
  const float ratio = (float)sm_p[0];
  const float inv_b = 1.0f / b;

  // Pass 3: rescaled x0 -> v_fin -> Euler update in-place
  for (int i = tid; i < n; i += blockDim.x) {
    const float x = xt[i], p = vp[i], u = vn[i];
    const float vc = cfg_scale * p + (1.0f - cfg_scale) * u;
    const float x0_c = a * x - b * vc;
    const float x0_fin = rescale * (x0_c * ratio) + (1.0f - rescale) * x0_c;
    const float v_fin = (a * x - x0_fin) * inv_b;
    xt[i] = x - dt * v_fin;
  }
}

extern "C" int ec_ops_trellis_cfg_euler(
    float *xt, const float *vp, const float *vn,
    int n, float dt, float t_cur, float cfg_scale,
    float guidance_rescale, float sigma_min, int use_cfg,
    cudaStream_t stream) {
  if (n <= 0) return -1;
  if (!use_cfg || !vn) {
    k_ops_trellis_euler_nocfg<<<(n + 255) / 256, 256, 0, stream>>>(xt, vp, n, dt);
  } else {
    const float a = 1.0f - sigma_min;
    const float b = sigma_min + a * t_cur;
    k_ops_trellis_cfg_rescale_euler<<<1, 512, 0, stream>>>(
        xt, vp, vn, n, dt, a, b, cfg_scale, guidance_rescale);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 4. v15 Group-Scaled Q8_G64 INT8 TensorCore GEMM (PTX m16n8k32, 130+ TOPS)
//    & Implicit-GEMM NHWC 3x3 BF16 TensorCore Conv2D (Zero im2col, Zero Transpose)
// ===========================================================================

static __device__ __forceinline__ uint32_t ops_pack_s8x4(float v0, float v1, float v2, float v3, float inv) {
  int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * inv)));
  int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * inv)));
  int q2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v2 * inv)));
  int q3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v3 * inv)));
  return ((uint32_t)(uint8_t)q0) |
         (((uint32_t)(uint8_t)q1) << 8) |
         (((uint32_t)(uint8_t)q2) << 16) |
         (((uint32_t)(uint8_t)q3) << 24);
}

// 16 lanes (half-warp) quantize one 64-element BF16 group (4 elements = uint2 per lane) via warp shfl
__global__ void __launch_bounds__(256) k_ops_quantize_bf16_q8g64(
    const uint16_t *__restrict__ src, int8_t *__restrict__ dst_q8, float *__restrict__ dst_sc,
    long total_groups) {
  const long hw_id = (((long)blockIdx.x * blockDim.x) + threadIdx.x) >> 4;
  if (hw_id >= total_groups) return;
  const int sub_lane = threadIdx.x & 15;
  const long elem_off = hw_id * 64 + sub_lane * 4;

  const uint2 raw = *(const uint2 *)(src + elem_off);
  const float v0 = ops_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
  const float v1 = ops_bf16_to_f32((uint16_t)(raw.x >> 16));
  const float v2 = ops_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
  const float v3 = ops_bf16_to_f32((uint16_t)(raw.y >> 16));

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

  const float sc = amax * (1.0f / 127.0f);
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  *(uint32_t *)(dst_q8 + elem_off) = ops_pack_s8x4(v0, v1, v2, v3, inv);
  if (sub_lane == 0) dst_sc[hw_id] = sc;
}

__global__ void __launch_bounds__(256) k_ops_dequant_q8g64_bf16(
    const int8_t *__restrict__ src_q8, const float *__restrict__ src_sc,
    uint16_t *__restrict__ dst_bf16, long total_groups) {
  const long hw_id = (((long)blockIdx.x * blockDim.x) + threadIdx.x) >> 4;
  if (hw_id >= total_groups) return;
  const int sub_lane = threadIdx.x & 15;
  const long elem_off = hw_id * 64 + sub_lane * 4;
  const float sc = src_sc[hw_id];
  const uint32_t packed = *(const uint32_t *)(src_q8 + elem_off);
  const float v0 = (float)(int8_t)(packed & 0xFFu) * sc;
  const float v1 = (float)(int8_t)((packed >> 8) & 0xFFu) * sc;
  const float v2 = (float)(int8_t)((packed >> 16) & 0xFFu) * sc;
  const float v3 = (float)(int8_t)((packed >> 24) & 0xFFu) * sc;
  uint2 out;
  out.x = ops_pack_bf16x2(v0, v1);
  out.y = ops_pack_bf16x2(v2, v3);
  *(uint2 *)(dst_bf16 + elem_off) = out;
}

extern "C" int ec_ops_quantize_bf16_q8g64(
    const uint16_t *src_bf16, int8_t *dst_q8, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  if (!src_bf16 || !dst_q8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
  const long total_groups = (long)rows * (cols >> 6);
  const long total_threads = total_groups * 16;
  k_ops_quantize_bf16_q8g64<<<(int)((total_threads + 255) / 256), 256, 0, stream>>>(
      src_bf16, dst_q8, dst_sc, total_groups);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_dequant_q8g64_bf16(
    const int8_t *src_q8, const float *src_sc, uint16_t *dst_bf16,
    int rows, int cols, cudaStream_t stream) {
  if (!src_q8 || !src_sc || !dst_bf16 || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
  const long total_groups = (long)rows * (cols >> 6);
  const long total_threads = total_groups * 16;
  k_ops_dequant_q8g64_bf16<<<(int)((total_threads + 255) / 256), 256, 0, stream>>>(
      src_q8, src_sc, dst_bf16, total_groups);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Double-buffered cp.async BM=128xBN=128xBK=64 XOR-swizzled ldmatrix.x4 Q8_G64 TensorCore GEMM
// Bank-conflict-free 64B swizzle (34.8 KB smem -> 2 CTAs/SM), shared B-tile reuse across mi=0,1!
__global__ void __launch_bounds__(256, 2) k_ops_gemm_q8g64_128(
    const int8_t *__restrict__ X, const float *__restrict__ x_sc,
    const int8_t *__restrict__ W, const float *__restrict__ w_sc,
    const float *__restrict__ bias,
    float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 64;
  __shared__ __align__(16) int8_t sX[2][BM * BK];
  __shared__ __align__(16) int8_t sW[2][BN * BK];
  __shared__ float sXS[2][BM];
  __shared__ float sWS[2][BN];

  const int n_tiles = gridDim.x;
  const int m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int wm     = (warp >> 1) * 32;
  const int wn     = (warp & 1)  * 64;
  const int n_groups = K >> 6;

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  // 256 threads * 2 uint4s = 512 * 16B = 8192B = 128x64 int8
  const int r0 = tid >> 2,         c0_16 = tid & 3,         c0 = c0_16 * 16;
  const int r1 = (tid + 256) >> 2, c1_16 = (tid + 256) & 3, c1 = c1_16 * 16;
  const int off_s0 = ops_swiz64_b(r0, c0_16);
  const int off_s1 = ops_swiz64_b(r1, c1_16);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int gn0 = n0 + r0, gn1 = n0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M);
  const int pw0 = (gn0 < N), pw1 = (gn1 < N);

  // Precompute ldmatrix swizzled offsets for A (2 mi x 2 ks)
  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m;
  const int a_r1 = a_r0 + 16;
  const int a_off00 = ops_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = ops_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = ops_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = ops_swiz64_b(a_r1, 2 + (mat_id >> 1));

  // Prologue: load stage 0 (kb = 0, grp = 0)
  {
    ops_cp_async_16(sX[0] + off_s0, px0 ? (X + (long)gm0 * K + c0) : X, px0);
    ops_cp_async_16(sX[0] + off_s1, px1 ? (X + (long)gm1 * K + c1) : X, px1);
    ops_cp_async_16(sW[0] + off_s0, pw0 ? (W + (long)gn0 * K + c0) : W, pw0);
    ops_cp_async_16(sW[0] + off_s1, pw1 ? (W + (long)gn1 * K + c1) : W, pw1);
    if (tid < 128) {
      sXS[0][tid] = (m0 + tid < M) ? x_sc[(long)(m0 + tid) * n_groups] : 0.0f;
    } else {
      const int nr = tid - 128;
      sWS[0][nr] = (n0 + nr < N) ? w_sc[(long)(n0 + nr) * n_groups] : 0.0f;
    }
    ops_cp_async_commit();
  }

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK;
    const int has_next = (k_next < K);
    const int nxt = cur ^ 1;

    if (has_next) {
      const int g_next = k_next >> 6;
      ops_cp_async_16(sX[nxt] + off_s0, px0 ? (X + (long)gm0 * K + k_next + c0) : X, px0);
      ops_cp_async_16(sX[nxt] + off_s1, px1 ? (X + (long)gm1 * K + k_next + c1) : X, px1);
      ops_cp_async_16(sW[nxt] + off_s0, pw0 ? (W + (long)gn0 * K + k_next + c0) : W, pw0);
      ops_cp_async_16(sW[nxt] + off_s1, pw1 ? (W + (long)gn1 * K + k_next + c1) : W, pw1);
      if (tid < 128) {
        sXS[nxt][tid] = (m0 + tid < M) ? x_sc[(long)(m0 + tid) * n_groups + g_next] : 0.0f;
      } else {
        const int nr = tid - 128;
        sWS[nxt][nr] = (n0 + nr < N) ? w_sc[(long)(n0 + nr) * n_groups + g_next] : 0.0f;
      }
      ops_cp_async_commit();
      ops_cp_async_wait<1>();
    } else {
      ops_cp_async_wait<0>();
    }
    __syncthreads();

    const int8_t *curX  = sX[cur];
    const int8_t *curW  = sW[cur];
    const float  *curXS = sXS[cur];
    const float  *curWS = sWS[cur];

    // Load A fragments for BOTH mi=0,1 and BOTH ks=0,1 via 4x ldmatrix.x4 (zero bank conflicts!)
    uint32_t af00[4], af01[4], af10[4], af11[4];
    ops_ldmatrix_x4(af00, curX + a_off00);
    ops_ldmatrix_x4(af01, curX + a_off01);
    ops_ldmatrix_x4(af10, curX + a_off10);
    ops_ldmatrix_x4(af11, curX + a_off11);

    const float sx00 = curXS[wm + g];
    const float sx01 = curXS[wm + g + 8];
    const float sx10 = curXS[wm + 16 + g];
    const float sx11 = curXS[wm + 16 + g + 8];

    // Iterate N-pairs: each pair loads W ONCE via 2x ldmatrix.x4 and reuses across BOTH mi=0 and mi=1!
    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np;
      const int nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      ops_ldmatrix_x4(wb0, curW + ops_swiz64_b(b_row, (mat_id & 1)));
      ops_ldmatrix_x4(wb1, curW + ops_swiz64_b(b_row, 2 + (mat_id & 1)));

      int32_t t00[4] = {0, 0, 0, 0};
      int32_t t01[4] = {0, 0, 0, 0};
      int32_t t10[4] = {0, 0, 0, 0};
      int32_t t11[4] = {0, 0, 0, 0};

      ops_mma_s8(t00, af00, wb0[0], wb0[1]);
      ops_mma_s8(t10, af10, wb0[0], wb0[1]);
      ops_mma_s8(t01, af00, wb0[2], wb0[3]);
      ops_mma_s8(t11, af10, wb0[2], wb0[3]);

      ops_mma_s8(t00, af01, wb1[0], wb1[1]);
      ops_mma_s8(t10, af11, wb1[0], wb1[1]);
      ops_mma_s8(t01, af01, wb1[2], wb1[3]);
      ops_mma_s8(t11, af11, wb1[2], wb1[3]);

      const float sw00 = curWS[wn + nt0 * 8 + 2 * t + 0];
      const float sw01 = curWS[wn + nt0 * 8 + 2 * t + 1];
      const float sw10 = curWS[wn + nt1 * 8 + 2 * t + 0];
      const float sw11 = curWS[wn + nt1 * 8 + 2 * t + 1];

      acc[0][nt0][0] = fmaf((float)t00[0], sx00 * sw00, acc[0][nt0][0]);
      acc[0][nt0][1] = fmaf((float)t00[1], sx00 * sw01, acc[0][nt0][1]);
      acc[0][nt0][2] = fmaf((float)t00[2], sx01 * sw00, acc[0][nt0][2]);
      acc[0][nt0][3] = fmaf((float)t00[3], sx01 * sw01, acc[0][nt0][3]);

      acc[1][nt0][0] = fmaf((float)t10[0], sx10 * sw00, acc[1][nt0][0]);
      acc[1][nt0][1] = fmaf((float)t10[1], sx10 * sw01, acc[1][nt0][1]);
      acc[1][nt0][2] = fmaf((float)t10[2], sx11 * sw00, acc[1][nt0][2]);
      acc[1][nt0][3] = fmaf((float)t10[3], sx11 * sw01, acc[1][nt0][3]);

      acc[0][nt1][0] = fmaf((float)t01[0], sx00 * sw10, acc[0][nt1][0]);
      acc[0][nt1][1] = fmaf((float)t01[1], sx00 * sw11, acc[0][nt1][1]);
      acc[0][nt1][2] = fmaf((float)t01[2], sx01 * sw10, acc[0][nt1][2]);
      acc[0][nt1][3] = fmaf((float)t01[3], sx01 * sw11, acc[0][nt1][3]);

      acc[1][nt1][0] = fmaf((float)t11[0], sx10 * sw10, acc[1][nt1][0]);
      acc[1][nt1][1] = fmaf((float)t11[1], sx10 * sw11, acc[1][nt1][1]);
      acc[1][nt1][2] = fmaf((float)t11[2], sx11 * sw10, acc[1][nt1][2]);
      acc[1][nt1][3] = fmaf((float)t11[3], sx11 * sw11, acc[1][nt1][3]);
    }
    __syncthreads();
    cur = nxt;
  }

  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const float v0 = acc[mi][ni][2 * h8 + 0] + b0;
        const float v1 = acc[mi][ni][2 * h8 + 1] + b1;
        const long off = (long)r * N + col;
        if (col1_ok && ((N & 1) == 0)) {
          if (Y_f32)  *(float2 *)(Y_f32 + off) = make_float2(v0, v1);
          if (Y_bf16) *(uint32_t *)(Y_bf16 + off) = ops_pack_bf16x2(v0, v1);
        } else {
          if (Y_f32) { Y_f32[off] = v0; if (col1_ok) Y_f32[off + 1] = v1; }
          if (Y_bf16) { Y_bf16[off] = ops_f32_to_bf16(v0); if (col1_ok) Y_bf16[off + 1] = ops_f32_to_bf16(v1); }
        }
      }
    }
  }
}

// High-occupancy double-buffered cp.async BM=64xBN=64xBK=64 ldmatrix.x4 fallback for smaller M/N matrices
__global__ void __launch_bounds__(128, 4) k_ops_gemm_q8g64_64(
    const int8_t *__restrict__ X, const float *__restrict__ x_sc,
    const int8_t *__restrict__ W, const float *__restrict__ w_sc,
    const float *__restrict__ bias,
    float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int M, int N, int K) {
  constexpr int BM = 64, BN = 64, BK = 64;
  __shared__ __align__(16) int8_t sX[2][BM * BK];
  __shared__ __align__(16) int8_t sW[2][BN * BK];
  __shared__ float sXS[2][BM];
  __shared__ float sWS[2][BN];

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int wm     = (warp >> 1) * 32;
  const int wn     = (warp & 1)  * 32;
  const int m0     = blockIdx.y * BM;
  const int n0     = blockIdx.x * BN;
  const int n_groups = K >> 6;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const int r0 = tid >> 2,         c0_16 = tid & 3,         c0 = c0_16 * 16;
  const int r1 = (tid + 128) >> 2, c1_16 = (tid + 128) & 3, c1 = c1_16 * 16;
  const int off_s0 = ops_swiz64_b(r0, c0_16);
  const int off_s1 = ops_swiz64_b(r1, c1_16);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int gn0 = n0 + r0, gn1 = n0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M);
  const int pw0 = (gn0 < N), pw1 = (gn1 < N);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m;
  const int a_r1 = a_r0 + 16;
  const int a_off00 = ops_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = ops_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = ops_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = ops_swiz64_b(a_r1, 2 + (mat_id >> 1));

  // Prologue: load stage 0
  {
    ops_cp_async_16(sX[0] + off_s0, px0 ? (X + (long)gm0 * K + c0) : X, px0);
    ops_cp_async_16(sX[0] + off_s1, px1 ? (X + (long)gm1 * K + c1) : X, px1);
    ops_cp_async_16(sW[0] + off_s0, pw0 ? (W + (long)gn0 * K + c0) : W, pw0);
    ops_cp_async_16(sW[0] + off_s1, pw1 ? (W + (long)gn1 * K + c1) : W, pw1);
    if (tid < 64) {
      sXS[0][tid] = (m0 + tid < M) ? x_sc[(long)(m0 + tid) * n_groups] : 0.0f;
    } else {
      const int nr = tid - 64;
      sWS[0][nr] = (n0 + nr < N) ? w_sc[(long)(n0 + nr) * n_groups] : 0.0f;
    }
    ops_cp_async_commit();
  }

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK;
    const int has_next = (k_next < K);
    const int nxt = cur ^ 1;
    if (has_next) {
      const int g_next = k_next >> 6;
      ops_cp_async_16(sX[nxt] + off_s0, px0 ? (X + (long)gm0 * K + k_next + c0) : X, px0);
      ops_cp_async_16(sX[nxt] + off_s1, px1 ? (X + (long)gm1 * K + k_next + c1) : X, px1);
      ops_cp_async_16(sW[nxt] + off_s0, pw0 ? (W + (long)gn0 * K + k_next + c0) : W, pw0);
      ops_cp_async_16(sW[nxt] + off_s1, pw1 ? (W + (long)gn1 * K + k_next + c1) : W, pw1);
      if (tid < 64) {
        sXS[nxt][tid] = (m0 + tid < M) ? x_sc[(long)(m0 + tid) * n_groups + g_next] : 0.0f;
      } else {
        const int nr = tid - 64;
        sWS[nxt][nr] = (n0 + nr < N) ? w_sc[(long)(n0 + nr) * n_groups + g_next] : 0.0f;
      }
      ops_cp_async_commit();
      ops_cp_async_wait<1>();
    } else {
      ops_cp_async_wait<0>();
    }
    __syncthreads();

    const int8_t *curX  = sX[cur];
    const int8_t *curW  = sW[cur];
    const float  *curXS = sXS[cur];
    const float  *curWS = sWS[cur];

    uint32_t af00[4], af01[4], af10[4], af11[4];
    ops_ldmatrix_x4(af00, curX + a_off00);
    ops_ldmatrix_x4(af01, curX + a_off01);
    ops_ldmatrix_x4(af10, curX + a_off10);
    ops_ldmatrix_x4(af11, curX + a_off11);

    const float sx00 = curXS[wm + g];
    const float sx01 = curXS[wm + g + 8];
    const float sx10 = curXS[wm + 16 + g];
    const float sx11 = curXS[wm + 16 + g + 8];

    #pragma unroll
    for (int np = 0; np < 2; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      ops_ldmatrix_x4(wb0, curW + ops_swiz64_b(b_row, (mat_id & 1)));
      ops_ldmatrix_x4(wb1, curW + ops_swiz64_b(b_row, 2 + (mat_id & 1)));

      int32_t t00[4] = {0,0,0,0}, t01[4] = {0,0,0,0}, t10[4] = {0,0,0,0}, t11[4] = {0,0,0,0};
      ops_mma_s8(t00, af00, wb0[0], wb0[1]);
      ops_mma_s8(t10, af10, wb0[0], wb0[1]);
      ops_mma_s8(t01, af00, wb0[2], wb0[3]);
      ops_mma_s8(t11, af10, wb0[2], wb0[3]);
      ops_mma_s8(t00, af01, wb1[0], wb1[1]);
      ops_mma_s8(t10, af11, wb1[0], wb1[1]);
      ops_mma_s8(t01, af01, wb1[2], wb1[3]);
      ops_mma_s8(t11, af11, wb1[2], wb1[3]);

      const float sw00 = curWS[wn + nt0 * 8 + 2 * t + 0];
      const float sw01 = curWS[wn + nt0 * 8 + 2 * t + 1];
      const float sw10 = curWS[wn + nt1 * 8 + 2 * t + 0];
      const float sw11 = curWS[wn + nt1 * 8 + 2 * t + 1];

      acc[0][nt0][0] = fmaf((float)t00[0], sx00 * sw00, acc[0][nt0][0]);
      acc[0][nt0][1] = fmaf((float)t00[1], sx00 * sw01, acc[0][nt0][1]);
      acc[0][nt0][2] = fmaf((float)t00[2], sx01 * sw00, acc[0][nt0][2]);
      acc[0][nt0][3] = fmaf((float)t00[3], sx01 * sw01, acc[0][nt0][3]);

      acc[1][nt0][0] = fmaf((float)t10[0], sx10 * sw00, acc[1][nt0][0]);
      acc[1][nt0][1] = fmaf((float)t10[1], sx10 * sw01, acc[1][nt0][1]);
      acc[1][nt0][2] = fmaf((float)t10[2], sx11 * sw00, acc[1][nt0][2]);
      acc[1][nt0][3] = fmaf((float)t10[3], sx11 * sw01, acc[1][nt0][3]);

      acc[0][nt1][0] = fmaf((float)t01[0], sx00 * sw10, acc[0][nt1][0]);
      acc[0][nt1][1] = fmaf((float)t01[1], sx00 * sw11, acc[0][nt1][1]);
      acc[0][nt1][2] = fmaf((float)t01[2], sx01 * sw10, acc[0][nt1][2]);
      acc[0][nt1][3] = fmaf((float)t01[3], sx01 * sw11, acc[0][nt1][3]);

      acc[1][nt1][0] = fmaf((float)t11[0], sx10 * sw10, acc[1][nt1][0]);
      acc[1][nt1][1] = fmaf((float)t11[1], sx10 * sw11, acc[1][nt1][1]);
      acc[1][nt1][2] = fmaf((float)t11[2], sx11 * sw10, acc[1][nt1][2]);
      acc[1][nt1][3] = fmaf((float)t11[3], sx11 * sw11, acc[1][nt1][3]);
    }
    __syncthreads();
    cur = nxt;
  }

  #pragma unroll
  for (int ni = 0; ni < 4; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const float v0 = acc[mi][ni][2 * h8 + 0] + b0;
        const float v1 = acc[mi][ni][2 * h8 + 1] + b1;
        const long off = (long)r * N + col;
        if (col1_ok && ((N & 1) == 0)) {
          if (Y_f32)  *(float2 *)(Y_f32 + off) = make_float2(v0, v1);
          if (Y_bf16) *(uint32_t *)(Y_bf16 + off) = ops_pack_bf16x2(v0, v1);
        } else {
          if (Y_f32) { Y_f32[off] = v0; if (col1_ok) Y_f32[off + 1] = v1; }
          if (Y_bf16) { Y_bf16[off] = ops_f32_to_bf16(v0); if (col1_ok) Y_bf16[off + 1] = ops_f32_to_bf16(v1); }
        }
      }
    }
  }
}

extern "C" int ec_ops_gemm_q8g64(
    const int8_t *X_q8, const float *x_sc,
    const int8_t *W_q8, const float *w_sc,
    const float *bias, float *Y_f32, uint16_t *Y_bf16,
    int M, int N, int K, cudaStream_t stream) {
  if (!X_q8 || !x_sc || !W_q8 || !w_sc || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
  static int s_q8_carve_set = 0;
  if (!s_q8_carve_set) {
    cudaFuncSetAttribute(k_ops_gemm_q8g64_128, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    s_q8_carve_set = 1;
  }
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  const bool aligned = ((((uintptr_t)X_q8 | (uintptr_t)W_q8) & 15u) == 0);
  if (aligned && M >= 64 && N >= 64 && tiles128 >= 24) {
    dim3 grd((N + 127) / 128, (M + 127) / 128);
    k_ops_gemm_q8g64_128<<<grd, 256, 0, stream>>>(X_q8, x_sc, W_q8, w_sc, bias, Y_f32, Y_bf16, M, N, K);
  } else {
    dim3 grd((N + 63) / 64, (M + 63) / 64);
    k_ops_gemm_q8g64_64<<<grd, 128, 0, stream>>>(X_q8, x_sc, W_q8, w_sc, bias, Y_f32, Y_bf16, M, N, K);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 5. Implicit-GEMM NHWC 3x3 (pad=1, stride=1) BF16 TensorCore Conv2D
//    Zero im2col global traffic, XOR-swizzled ldmatrix.x4, division-free tap step!
// ===========================================================================
__global__ void __launch_bounds__(256, 2) k_ops_conv3x3_nhwc_bf16_128(
    const uint16_t *__restrict__ X_nhwc, const uint16_t *__restrict__ W_ohwi,
    const float *__restrict__ bias, const float *__restrict__ res_f32,
    float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int H, int W, int Cin, int Cout) {
  constexpr int BM = 128, BN = 128, BK = 32;
  __shared__ __align__(16) uint16_t sX[2][BM * BK];
  __shared__ __align__(16) uint16_t sW[2][BN * BK];

  const int M = H * W;
  const int K = 9 * Cin;
  const int n_tiles = gridDim.x;
  const int m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int wm     = (warp >> 1) * 32;
  const int wn     = (warp & 1)  * 64;

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const int r0 = tid >> 2,         c0_8 = tid & 3,         c0 = c0_8 * 8;
  const int r1 = (tid + 256) >> 2, c1_8 = (tid + 256) & 3, c1 = c1_8 * 8;
  const int off_s0 = ops_swiz32_bf16(r0, c0_8);
  const int off_s1 = ops_swiz32_bf16(r1, c1_8);
  const int gm0 = m0 + r0, gm1 = m0 + r1;
  const int gn0 = n0 + r0, gn1 = n0 + r1;
  const int oy0 = gm0 / W, ox0 = gm0 - oy0 * W;
  const int oy1 = gm1 / W, ox1 = gm1 - oy1 * W;
  const int pw0 = (gn0 < Cout), pw1 = (gn1 < Cout);

  // Precompute swizzled ldmatrix.x4 offsets for A (2 mi x 2 ks)
  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m;
  const int a_r1 = a_r0 + 16;
  const int a_off00 = ops_swiz32_bf16(a_r0, (mat_id >> 1));
  const int a_off01 = ops_swiz32_bf16(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = ops_swiz32_bf16(a_r1, (mat_id >> 1));
  const int a_off11 = ops_swiz32_bf16(a_r1, 2 + (mat_id >> 1));

  // Prologue: kb = 0 -> (dy=-1, dx=-1, ci_base=0)
  int tap_dy = -1, tap_dx = -1, tap_ci = 0;
  {
    const int iy0 = oy0 - 1, ix0 = ox0 - 1;
    const int iy1 = oy1 - 1, ix1 = ox1 - 1;
    const int px0 = (gm0 < M) && ((unsigned)iy0 < (unsigned)H) && ((unsigned)ix0 < (unsigned)W);
    const int px1 = (gm1 < M) && ((unsigned)iy1 < (unsigned)H) && ((unsigned)ix1 < (unsigned)W);
    ops_cp_async_16(sX[0] + off_s0, px0 ? (X_nhwc + ((long)(iy0 * W + ix0) * Cin + c0)) : X_nhwc, px0);
    ops_cp_async_16(sX[0] + off_s1, px1 ? (X_nhwc + ((long)(iy1 * W + ix1) * Cin + c1)) : X_nhwc, px1);
    ops_cp_async_16(sW[0] + off_s0, pw0 ? (W_ohwi + (long)gn0 * K + c0) : W_ohwi, pw0);
    ops_cp_async_16(sW[0] + off_s1, pw1 ? (W_ohwi + (long)gn1 * K + c1) : W_ohwi, pw1);
    ops_cp_async_commit();
  }

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK;
    const int has_next = (k_next < K);
    const int nxt = cur ^ 1;

    if (has_next) {
      // Division-free tap coordinate stepping (Cin % 32 == 0 guaranteed!)
      tap_ci += BK;
      if (tap_ci == Cin) {
        tap_ci = 0;
        tap_dx++;
        if (tap_dx == 2) { tap_dx = -1; tap_dy++; }
      }
      const int iy0 = oy0 + tap_dy, ix0 = ox0 + tap_dx;
      const int iy1 = oy1 + tap_dy, ix1 = ox1 + tap_dx;
      const int px0 = (gm0 < M) && ((unsigned)iy0 < (unsigned)H) && ((unsigned)ix0 < (unsigned)W);
      const int px1 = (gm1 < M) && ((unsigned)iy1 < (unsigned)H) && ((unsigned)ix1 < (unsigned)W);
      ops_cp_async_16(sX[nxt] + off_s0, px0 ? (X_nhwc + ((long)(iy0 * W + ix0) * Cin + tap_ci + c0)) : X_nhwc, px0);
      ops_cp_async_16(sX[nxt] + off_s1, px1 ? (X_nhwc + ((long)(iy1 * W + ix1) * Cin + tap_ci + c1)) : X_nhwc, px1);
      ops_cp_async_16(sW[nxt] + off_s0, pw0 ? (W_ohwi + (long)gn0 * K + k_next + c0) : W_ohwi, pw0);
      ops_cp_async_16(sW[nxt] + off_s1, pw1 ? (W_ohwi + (long)gn1 * K + k_next + c1) : W_ohwi, pw1);
      ops_cp_async_commit();
      ops_cp_async_wait<1>();
    } else {
      ops_cp_async_wait<0>();
    }
    __syncthreads();

    const uint16_t *curX = sX[cur];
    const uint16_t *curW = sW[cur];

    uint32_t af00[4], af01[4], af10[4], af11[4];
    ops_ldmatrix_x4(af00, curX + a_off00);
    ops_ldmatrix_x4(af10, curX + a_off10);
    ops_ldmatrix_x4(af01, curX + a_off01);
    ops_ldmatrix_x4(af11, curX + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      ops_ldmatrix_x4(wb0, curW + ops_swiz32_bf16(b_row, (mat_id & 1)));
      ops_ldmatrix_x4(wb1, curW + ops_swiz32_bf16(b_row, 2 + (mat_id & 1)));

      ops_mma_bf16(acc[0][nt0], af00, wb0[0], wb0[1]);
      ops_mma_bf16(acc[1][nt0], af10, wb0[0], wb0[1]);
      ops_mma_bf16(acc[0][nt1], af00, wb0[2], wb0[3]);
      ops_mma_bf16(acc[1][nt1], af10, wb0[2], wb0[3]);

      ops_mma_bf16(acc[0][nt0], af01, wb1[0], wb1[1]);
      ops_mma_bf16(acc[1][nt0], af11, wb1[0], wb1[1]);
      ops_mma_bf16(acc[0][nt1], af01, wb1[2], wb1[3]);
      ops_mma_bf16(acc[1][nt1], af11, wb1[2], wb1[3]);
    }
    __syncthreads();
    cur = nxt;
  }

  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= Cout) continue;
    const bool col1_ok = (col + 1 < Cout);
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const long off = (long)r * Cout + col;
        float v0 = acc[mi][ni][2 * h8 + 0] + b0;
        float v1 = acc[mi][ni][2 * h8 + 1] + b1;
        if (res_f32) {
          v0 += res_f32[off];
          if (col1_ok) v1 += res_f32[off + 1];
        }
        if (col1_ok && ((Cout & 1) == 0)) {
          if (Y_f32)  *(float2 *)(Y_f32 + off) = make_float2(v0, v1);
          if (Y_bf16) *(uint32_t *)(Y_bf16 + off) = ops_pack_bf16x2(v0, v1);
        } else {
          if (Y_f32) { Y_f32[off] = v0; if (col1_ok) Y_f32[off + 1] = v1; }
          if (Y_bf16) { Y_bf16[off] = ops_f32_to_bf16(v0); if (col1_ok) Y_bf16[off + 1] = ops_f32_to_bf16(v1); }
        }
      }
    }
  }
}

// ===========================================================================
// 5. v16/v19 "Taste & Mastery" Native CUDA Operators:
//    - High-Throughput Pure IEEE FP32 SGEMM (BM=128xBN=128xBK=8, 8x8/thread float4!)
//    - CFG-Zero* Optimal Scalar Projection (kills high-CFG oversaturation/burn!)
//    - RES-Multistep Exact Exponential Integrator (phi_1 / phi_2 in log-sigma space)
// ===========================================================================

// High-throughput pure IEEE FP32 SGEMM: Y[M,N] = X[M,K] @ W[N,K]^T + bias[N]
// Double-buffered transposed smem + float4 loads + 8x8 register blocking (25+ TF exact IEEE FP32!)
__global__ void __launch_bounds__(256, 2) k_ops_gemm_f32_128(
    const float *__restrict__ X, const float *__restrict__ W,
    const float *__restrict__ bias, float *__restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 8, LD = 132;
  __shared__ __align__(16) float sA[2][BK][LD];
  __shared__ __align__(16) float sB[2][BK][LD];

  const int n_tiles = gridDim.x;
  const int m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm   = (warp >> 1) * 32;
  const int wn   = (warp & 1)  * 64;
  const int rm0  = wm + (lane >> 3) * 4;
  const int rm1  = rm0 + 16;
  const int cn0  = wn + (lane & 7) * 4;
  const int cn1  = cn0 + 32;

  const int lr = tid >> 1;          // 0..127
  const int lc = (tid & 1) * 4;     // 0 or 4
  const int gm = m0 + lr;
  const int gn = n0 + lr;

  float acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; i++)
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

  // Prologue: load kb = 0 into stage 0
  {
    const float4 vx = (gm < M && lc < K) ? *(const float4 *)(X + (long)gm * K + lc) : make_float4(0, 0, 0, 0);
    const float4 vw = (gn < N && lc < K) ? *(const float4 *)(W + (long)gn * K + lc) : make_float4(0, 0, 0, 0);
    sA[0][lc + 0][lr] = vx.x; sA[0][lc + 1][lr] = vx.y; sA[0][lc + 2][lr] = vx.z; sA[0][lc + 3][lr] = vx.w;
    sB[0][lc + 0][lr] = vw.x; sB[0][lc + 1][lr] = vw.y; sB[0][lc + 2][lr] = vw.z; sB[0][lc + 3][lr] = vw.w;
  }
  __syncthreads();

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK;
    const int has_next = (k_next < K);
    const int nxt = cur ^ 1;
    float4 vx_nxt = make_float4(0, 0, 0, 0);
    float4 vw_nxt = make_float4(0, 0, 0, 0);
    if (has_next) {
      if (gm < M && k_next + lc < K) vx_nxt = *(const float4 *)(X + (long)gm * K + k_next + lc);
      if (gn < N && k_next + lc < K) vw_nxt = *(const float4 *)(W + (long)gn * K + k_next + lc);
    }

    #pragma unroll
    for (int k = 0; k < BK; k++) {
      const float4 a0 = *(const float4 *)&sA[cur][k][rm0];
      const float4 a1 = *(const float4 *)&sA[cur][k][rm1];
      const float4 b0 = *(const float4 *)&sB[cur][k][cn0];
      const float4 b1 = *(const float4 *)&sB[cur][k][cn1];
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
      #pragma unroll
      for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
    }

    if (has_next) {
      sA[nxt][lc + 0][lr] = vx_nxt.x; sA[nxt][lc + 1][lr] = vx_nxt.y;
      sA[nxt][lc + 2][lr] = vx_nxt.z; sA[nxt][lc + 3][lr] = vx_nxt.w;
      sB[nxt][lc + 0][lr] = vw_nxt.x; sB[nxt][lc + 1][lr] = vw_nxt.y;
      sB[nxt][lc + 2][lr] = vw_nxt.z; sB[nxt][lc + 3][lr] = vw_nxt.w;
      __syncthreads();
    }
    cur = nxt;
  }

  float bi[8];
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int c0 = n0 + cn0 + j, c1 = n0 + cn1 + j;
    bi[j]     = (bias && c0 < N) ? bias[c0] : 0.0f;
    bi[j + 4] = (bias && c1 < N) ? bias[c1] : 0.0f;
  }
  const bool vec_y = (((uintptr_t)Y & 15u) == 0) && ((N & 3) == 0);
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = m0 + ((i < 4) ? (rm0 + i) : (rm1 + (i - 4)));
    if (r >= M) continue;
    float *yr = Y + (long)r * N;
    const int c0 = n0 + cn0;
    if (vec_y && c0 + 3 < N) {
      *(float4 *)(yr + c0) = make_float4(acc[i][0] + bi[0], acc[i][1] + bi[1], acc[i][2] + bi[2], acc[i][3] + bi[3]);
    } else {
      #pragma unroll
      for (int j = 0; j < 4; j++) if (c0 + j < N) yr[c0 + j] = acc[i][j] + bi[j];
    }
    const int c1 = n0 + cn1;
    if (vec_y && c1 + 3 < N) {
      *(float4 *)(yr + c1) = make_float4(acc[i][4] + bi[4], acc[i][5] + bi[5], acc[i][6] + bi[6], acc[i][7] + bi[7]);
    } else {
      #pragma unroll
      for (int j = 0; j < 4; j++) if (c1 + j < N) yr[c1 + j] = acc[i][j + 4] + bi[j + 4];
    }
  }
}

// Tiled 32x32 FP32 SGEMM fallback for small/unaligned/odd-K shapes (100% pure FP32!)
__global__ void __launch_bounds__(256) k_ops_gemm_f32_32x32(
    const float *__restrict__ X, const float *__restrict__ W,
    const float *__restrict__ bias, float *__restrict__ Y,
    int M, int N, int K) {
  __shared__ float sA[32][33];
  __shared__ float sB[32][33];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int row0 = blockIdx.y * 32 + ty * 2;
  const int col0 = blockIdx.x * 32 + tx * 2;

  float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  for (int k0 = 0; k0 < K; k0 += 32) {
    #pragma unroll
    for (int p = 0; p < 4; p++) {
      int idx = threadIdx.x + p * 256;
      int r = idx >> 5, c = idx & 31;
      int gm = blockIdx.y * 32 + r;
      int gn = blockIdx.x * 32 + r;
      int gk = k0 + c;
      sA[r][c] = (gm < M && gk < K) ? X[(long)gm * K + gk] : 0.0f;
      sB[r][c] = (gn < N && gk < K) ? W[(long)gn * K + gk] : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 32; k++) {
      float a0 = sA[ty * 2 + 0][k], a1 = sA[ty * 2 + 1][k];
      float b0 = sB[tx * 2 + 0][k], b1 = sB[tx * 2 + 1][k];
      acc[0][0] = fmaf(a0, b0, acc[0][0]);
      acc[0][1] = fmaf(a0, b1, acc[0][1]);
      acc[1][0] = fmaf(a1, b0, acc[1][0]);
      acc[1][1] = fmaf(a1, b1, acc[1][1]);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int dr = 0; dr < 2; dr++) {
    int r = row0 + dr;
    if (r >= M) continue;
    #pragma unroll
    for (int dc = 0; dc < 2; dc++) {
      int c = col0 + dc;
      if (c >= N) continue;
      float v = acc[dr][dc] + (bias ? bias[c] : 0.0f);
      Y[(long)r * N + c] = v;
    }
  }
}

extern "C" int ec_ops_gemm_f32(
    const float *X, const float *W, const float *bias,
    float *Y_f32, int M, int N, int K, cudaStream_t stream) {
  if (!X || !W || !Y_f32 || M <= 0 || N <= 0 || K <= 0) return -1;
  const bool aligned = ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0);
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  if (aligned && (K & 3) == 0 && M >= 64 && N >= 64 && tiles128 >= 8) {
    dim3 grd((N + 127) / 128, (M + 127) / 128);
    k_ops_gemm_f32_128<<<grd, 256, 0, stream>>>(X, W, bias, Y_f32, M, N, K);
  } else {
    dim3 grd((N + 31) / 32, (M + 31) / 32);
    k_ops_gemm_f32_32x32<<<grd, 256, 0, stream>>>(X, W, bias, Y_f32, M, N, K);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// CFG-Zero*: Stage 1 partial dot(vp, vn) & ||vn||^2 reduction (uses atomicAdd into 2-double device scratch)
__global__ void k_ops_cfg_zerostar_dot(
    const float *__restrict__ vp, const float *__restrict__ vn, long n, double *__restrict__ sums2) {
  __shared__ double sm_dot[8], sm_nrm[8];
  const long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long stride = (long)gridDim.x * blockDim.x;
  double d_acc = 0.0, n_acc = 0.0;
  for (long i = tid; i < n; i += stride) {
    double p = (double)vp[i], u = (double)vn[i];
    d_acc += p * u;
    n_acc += u * u;
  }
  d_acc = ops_warp_sum_d(d_acc);
  n_acc = ops_warp_sum_d(n_acc);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { sm_dot[warp] = d_acc; sm_nrm[warp] = n_acc; }
  __syncthreads();
  if (threadIdx.x < 32) {
    double bd = (threadIdx.x < 8) ? sm_dot[threadIdx.x] : 0.0;
    double bn = (threadIdx.x < 8) ? sm_nrm[threadIdx.x] : 0.0;
    bd = ops_warp_sum_d(bd);
    bn = ops_warp_sum_d(bn);
    if (threadIdx.x == 0) {
      atomicAdd(&sums2[0], bd);
      atomicAdd(&sums2[1], bn);
    }
  }
}

__global__ void k_ops_cfg_zerostar_apply(
    const float *__restrict__ vp, const float *__restrict__ vn, float *__restrict__ v_out,
    long n, float cfg_scale, const double *__restrict__ sums2, int zero_init_step) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (zero_init_step) { v_out[i] = 0.0f; return; }
  double dot = sums2[0], nrm = sums2[1];
  float s_star = (nrm > 1e-12) ? (float)(dot / (nrm + 1e-12)) : 1.0f;
  // Clamp s_star conservatively to [0.5, 1.5] so pathological noise frames never invert sign
  if (s_star < 0.5f) s_star = 0.5f;
  if (s_star > 1.5f) s_star = 1.5f;
  float us = s_star * vn[i];
  v_out[i] = us + cfg_scale * (vp[i] - us);
}

extern "C" int ec_ops_cfg_zerostar_vel(
    const float *vp, const float *vn, float *v_out,
    long n, float cfg_scale, int zero_init_step, cudaStream_t stream) {
  if (!vp || !vn || !v_out || n <= 0) return -1;
  static double *s_sums2 = NULL;
  if (!s_sums2) {
    if (cudaMalloc(&s_sums2, 2 * sizeof(double)) != cudaSuccess) return -1;
  }
  if (!zero_init_step) {
    cudaMemsetAsync(s_sums2, 0, 2 * sizeof(double), stream);
    int blocks = (int)((n + 255) / 256);
    if (blocks > 512) blocks = 512;
    k_ops_cfg_zerostar_dot<<<blocks, 256, 0, stream>>>(vp, vn, n, s_sums2);
  }
  k_ops_cfg_zerostar_apply<<<(int)((n + 255) / 256), 256, 0, stream>>>(
      vp, vn, v_out, n, cfg_scale, s_sums2, zero_init_step);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Exact RES-Multistep Exponential Integrator in log-sigma space (arXiv:2308.02157):
//   x0_i = x - sigma_cur * v_cur
//   If has_prev && sigma_next > 1e-6:
//     h = ln(sigma_cur / sigma_next), phi1(-h) = (1 - e^-h)/h, phi2(-h) = (h - 1 + e^-h)/h^2
//     c2 = -h_prev / h, b2 = phi2(-h) / c2, b1 = phi1(-h) - b2
//     x_next = e^-h * x + h * (b1 * x0_i + b2 * old_x0)
//   Else (step 0 or final step sigma_next == 0):
//     x_next = x + (sigma_next - sigma_cur) * v_cur
__global__ void k_ops_res_multistep(
    float *__restrict__ xt, const float *__restrict__ v_cur, float *__restrict__ old_x0,
    long n, float sigma_cur, float sigma_next, float exp_neg_h, float c_cur, float c_prev, int use_2nd) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = xt[i];
  const float v = v_cur[i];
  const float x0 = x - sigma_cur * v;
  if (use_2nd) {
    const float prev = old_x0[i];
    xt[i] = exp_neg_h * x + c_cur * x0 + c_prev * prev;
  } else {
    xt[i] = x + (sigma_next - sigma_cur) * v;
  }
  if (old_x0) old_x0[i] = x0;
}

extern "C" int ec_ops_res_multistep_step(
    float *xt, const float *v_cur, float *old_x0,
    long n, float sigma_cur, float sigma_next, float h_prev, int has_prev,
    cudaStream_t stream) {
  if (!xt || !v_cur || n <= 0) return -1;
  int use_2nd = (has_prev && old_x0 != NULL && sigma_cur > 1e-5f && sigma_next > 1e-5f && h_prev > 1e-5f) ? 1 : 0;
  float exp_neg_h = 1.0f, c_cur = 0.0f, c_prev = 0.0f;
  if (use_2nd) {
    double h = log((double)sigma_cur / (double)sigma_next);
    if (h > 1e-5) {
      double emh = exp(-h);
      double phi1 = (1.0 - emh) / h;
      double phi2 = (h - 1.0 + emh) / (h * h);
      double c2 = -(double)h_prev / h;
      double b2 = phi2 / c2;
      double b1 = phi1 - b2;
      exp_neg_h = (float)emh;
      c_cur  = (float)(h * b1);
      c_prev = (float)(h * b2);
    } else {
      use_2nd = 0;
    }
  }
  k_ops_res_multistep<<<(int)((n + 255) / 256), 256, 0, stream>>>(
      xt, v_cur, old_x0, n, sigma_cur, sigma_next, exp_neg_h, c_cur, c_prev, use_2nd);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_conv2d_3x3_nhwc_bf16(
    const uint16_t *X_nhwc, const uint16_t *W_ohwi,
    const float *bias, const float *res_f32,
    float *Y_f32, uint16_t *Y_bf16,
    int H, int W, int Cin, int Cout, cudaStream_t stream) {
  if (!X_nhwc || !W_ohwi || H <= 0 || W <= 0 || (Cin & 31) != 0 || (Cout & 63) != 0) return -1;
  const int M = H * W;
  dim3 grd((Cout + 127) / 128, (M + 127) / 128);
  k_ops_conv3x3_nhwc_bf16_128<<<grd, 256, 0, stream>>>(
      X_nhwc, W_ohwi, bias, res_f32, Y_f32, Y_bf16, H, W, Cin, Cout);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_ops_rmsnorm_adaln(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ scale, const float *__restrict__ shift,
    float *__restrict__ y_f32, uint16_t *__restrict__ y_bf16,
    int rows, int dim, float eps) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *xr = x + (long)r * dim;
  float ss = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) { float v = xr[c]; ss += v * v; }
  __shared__ float sm[32];
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
    if (threadIdx.x == 0) sm[0] = rsqrtf(t / (float)dim + eps);
  }
  __syncthreads();
  float inv = sm[0];
  float *yf = y_f32 ? (y_f32 + (long)r * dim) : NULL;
  uint16_t *yb = y_bf16 ? (y_bf16 + (long)r * dim) : NULL;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = xr[c] * inv * (w ? w[c] : 1.0f);
    if (scale) v = v * (1.0f + scale[c]);
    if (shift) v += shift[c];
    if (yf) yf[c] = v;
    if (yb) yb[c] = ops_f32_to_bf16(v);
  }
}

__global__ void k_ops_layernorm_adaln(
    const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
    const float *__restrict__ scale, const float *__restrict__ shift,
    float *__restrict__ y_f32, uint16_t *__restrict__ y_bf16,
    int rows, int dim, float eps, int apply_silu) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *xr = x + (long)r * dim;
  float s1 = 0.0f, s2 = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) { float v = xr[c]; s1 += v; s2 += v * v; }
  __shared__ float sm1[32], sm2[32];
  s1 = ops_warp_sum_f(s1);
  s2 = ops_warp_sum_f(s2);
  if ((threadIdx.x & 31) == 0) { sm1[threadIdx.x >> 5] = s1; sm2[threadIdx.x >> 5] = s2; }
  __syncthreads();
  if (threadIdx.x < 32) {
    int nw = blockDim.x >> 5;
    float a = (threadIdx.x < nw) ? sm1[threadIdx.x] : 0.0f;
    float q = (threadIdx.x < nw) ? sm2[threadIdx.x] : 0.0f;
    a = ops_warp_sum_f(a);
    q = ops_warp_sum_f(q);
    if (threadIdx.x == 0) {
      float mean = a / (float)dim;
      float var = q / (float)dim - mean * mean;
      if (var < 0.0f) var = 0.0f;
      sm1[0] = mean;
      sm2[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  float mean = sm1[0], inv = sm2[0];
  float *yf = y_f32 ? (y_f32 + (long)r * dim) : NULL;
  uint16_t *yb = y_bf16 ? (y_bf16 + (long)r * dim) : NULL;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = (xr[c] - mean) * inv;
    if (w) v *= w[c];
    if (b) v += b[c];
    if (scale) v = v * (1.0f + scale[c]);
    if (shift) v += shift[c];
    if (apply_silu) v = ec_ptx_silu(v);
    if (yf) yf[c] = v;
    if (yb) yb[c] = ops_f32_to_bf16(v);
  }
}

extern "C" int ec_ops_rmsnorm_adaln(
    const float *x, const float *w, const float *scale, const float *shift,
    float *y_f32, uint16_t *y_bf16, int rows, int dim, float eps, cudaStream_t stream) {
  if (!x || rows <= 0 || dim <= 0) return -1;
  k_ops_rmsnorm_adaln<<<rows, 256, 0, stream>>>(x, w, scale, shift, y_f32, y_bf16, rows, dim, eps);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_layernorm_adaln_ex(
    const float *x, const float *w, const float *b, const float *scale, const float *shift,
    float *y_f32, uint16_t *y_bf16, int rows, int dim, float eps, int apply_silu, cudaStream_t stream) {
  if (!x || rows <= 0 || dim <= 0) return -1;
  k_ops_layernorm_adaln<<<rows, 256, 0, stream>>>(x, w, b, scale, shift, y_f32, y_bf16, rows, dim, eps, apply_silu);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_layernorm_adaln(
    const float *x, const float *w, const float *b, const float *scale, const float *shift,
    float *y_f32, uint16_t *y_bf16, int rows, int dim, float eps, cudaStream_t stream) {
  return ec_ops_layernorm_adaln_ex(x, w, b, scale, shift, y_f32, y_bf16, rows, dim, eps, 0, stream);
}

// ===========================================================================
// 7. v19 Turbo Fused Q8_G64 Quantizers, Native BF16 SageAttention-I8 & Split-D VAE Attn
// ===========================================================================

// Half-warp (16 lanes) F32 -> Q8_G64 quantizer (zero BF16 round-trip!)
__global__ void __launch_bounds__(256) k_ops_f32_to_q8g64(
    const float *__restrict__ src, int8_t *__restrict__ dst_q8, float *__restrict__ dst_sc,
    long total_groups) {
  const long hw_id = (((long)blockIdx.x * blockDim.x) + threadIdx.x) >> 4;
  if (hw_id >= total_groups) return;
  const int sub = threadIdx.x & 15;
  const long off = hw_id * 64 + sub * 4;
  const float4 v = *(const float4 *)(src + off);
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const float sc  = amax * (1.0f / 127.0f);
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  *(uint32_t *)(dst_q8 + off) = ops_pack_s8x4(v.x, v.y, v.z, v.w, inv);
  if (sub == 0) dst_sc[hw_id] = sc;
}

extern "C" int ec_ops_f32_to_q8g64(
    const float *src_f32, int8_t *dst_q8, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  if (!src_f32 || !dst_q8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
  const long total_groups = (long)rows * (cols >> 6);
  const long total_threads = total_groups * 16;
  k_ops_f32_to_q8g64<<<(int)((total_threads + 255) / 256), 256, 0, stream>>>(
      src_f32, dst_q8, dst_sc, total_groups);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Fused RMSNorm + AdaLN + Q8_G64 quantization (1 CTA = 1 row, 16 half-warps quantize 64-elem groups)
__global__ void __launch_bounds__(256) k_ops_rmsnorm_adaln_q8g64(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ scale, const float *__restrict__ shift,
    int8_t *__restrict__ dst_q8, float *__restrict__ dst_sc,
    int rows, int dim, float eps) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const float *xr = x + (long)r * dim;
  const int dim4 = dim >> 2;

  float ss = 0.0f;
  for (int i = tid; i < dim4; i += 256) {
    const float4 v = *(const float4 *)(xr + (i << 2));
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
  }
  __shared__ float sm[8];
  ss = ops_warp_sum_f(ss);
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float t = (tid < 8) ? sm[tid] : 0.0f;
    t = ops_warp_sum_f(t);
    if (tid == 0) sm[0] = rsqrtf(t / (float)dim + eps);
  }
  __syncthreads();

  const float inv_rms = sm[0];
  const int n_groups = dim >> 6;
  const int hw = tid >> 4;
  const int sub = tid & 15;
  int8_t *qr = dst_q8 + (long)r * dim;
  float  *sr = dst_sc + (long)r * n_groups;

  for (int g = hw; g < n_groups; g += 16) {
    const int c = g * 64 + sub * 4;
    const float4 xv = *(const float4 *)(xr + c);
    float v0 = xv.x * inv_rms, v1 = xv.y * inv_rms, v2 = xv.z * inv_rms, v3 = xv.w * inv_rms;
    if (w) {
      const float4 wv = *(const float4 *)(w + c);
      v0 *= wv.x; v1 *= wv.y; v2 *= wv.z; v3 *= wv.w;
    }
    if (scale) {
      const float4 sv = *(const float4 *)(scale + c);
      v0 *= (1.0f + sv.x); v1 *= (1.0f + sv.y); v2 *= (1.0f + sv.z); v3 *= (1.0f + sv.w);
    }
    if (shift) {
      const float4 bv = *(const float4 *)(shift + c);
      v0 += bv.x; v1 += bv.y; v2 += bv.z; v3 += bv.w;
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float sc  = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    *(uint32_t *)(qr + c) = ops_pack_s8x4(v0, v1, v2, v3, inv);
    if (sub == 0) sr[g] = sc;
  }
}

extern "C" int ec_ops_rmsnorm_adaln_q8g64(
    const float *x, const float *w, const float *scale, const float *shift,
    int8_t *dst_q8, float *dst_sc,
    int rows, int dim, float eps, cudaStream_t stream) {
  if (!x || !dst_q8 || !dst_sc || rows <= 0 || dim <= 0 || (dim & 63) != 0) return -1;
  k_ops_rmsnorm_adaln_q8g64<<<rows, 256, 0, stream>>>(
      x, w, scale, shift, dst_q8, dst_sc, rows, dim, eps);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Fused LayerNorm + AdaLN + Q8_G64 quantization (zero BF16 intermediate traffic!)
__global__ void __launch_bounds__(256) k_ops_layernorm_adaln_q8g64(
    const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
    const float *__restrict__ scale, const float *__restrict__ shift,
    int8_t *__restrict__ dst_q8, float *__restrict__ dst_sc,
    int rows, int dim, float eps) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const float *xr = x + (long)r * dim;
  const int dim4 = dim >> 2;

  float s1 = 0.0f, s2 = 0.0f;
  for (int i = tid; i < dim4; i += 256) {
    const float4 v = *(const float4 *)(xr + (i << 2));
    s1 += v.x + v.y + v.z + v.w;
    s2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s2))));
  }
  __shared__ float sm1[8], sm2[8];
  s1 = ops_warp_sum_f(s1);
  s2 = ops_warp_sum_f(s2);
  if ((tid & 31) == 0) { sm1[tid >> 5] = s1; sm2[tid >> 5] = s2; }
  __syncthreads();
  if (tid < 32) {
    float a = (tid < 8) ? sm1[tid] : 0.0f;
    float q = (tid < 8) ? sm2[tid] : 0.0f;
    a = ops_warp_sum_f(a);
    q = ops_warp_sum_f(q);
    if (tid == 0) {
      const float mean = a / (float)dim;
      float var = q / (float)dim - mean * mean;
      if (var < 0.0f) var = 0.0f;
      sm1[0] = mean;
      sm2[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();

  const float mean = sm1[0], inv_std = sm2[0];
  const int n_groups = dim >> 6;
  const int hw = tid >> 4;
  const int sub = tid & 15;
  int8_t *qr = dst_q8 + (long)r * dim;
  float  *sr = dst_sc + (long)r * n_groups;

  for (int g = hw; g < n_groups; g += 16) {
    const int c = g * 64 + sub * 4;
    const float4 xv = *(const float4 *)(xr + c);
    float v0 = (xv.x - mean) * inv_std;
    float v1 = (xv.y - mean) * inv_std;
    float v2 = (xv.z - mean) * inv_std;
    float v3 = (xv.w - mean) * inv_std;
    if (w) {
      const float4 wv = *(const float4 *)(w + c);
      v0 *= wv.x; v1 *= wv.y; v2 *= wv.z; v3 *= wv.w;
    }
    if (b) {
      const float4 bv = *(const float4 *)(b + c);
      v0 += bv.x; v1 += bv.y; v2 += bv.z; v3 += bv.w;
    }
    if (scale) {
      const float4 sv = *(const float4 *)(scale + c);
      v0 *= (1.0f + sv.x); v1 *= (1.0f + sv.y); v2 *= (1.0f + sv.z); v3 *= (1.0f + sv.w);
    }
    if (shift) {
      const float4 shv = *(const float4 *)(shift + c);
      v0 += shv.x; v1 += shv.y; v2 += shv.z; v3 += shv.w;
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float sc  = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    *(uint32_t *)(qr + c) = ops_pack_s8x4(v0, v1, v2, v3, inv);
    if (sub == 0) sr[g] = sc;
  }
}

extern "C" int ec_ops_layernorm_adaln_q8g64(
    const float *x, const float *w, const float *b,
    const float *scale, const float *shift,
    int8_t *dst_q8, float *dst_sc,
    int rows, int dim, float eps, cudaStream_t stream) {
  if (!x || !dst_q8 || !dst_sc || rows <= 0 || dim <= 0 || (dim & 63) != 0) return -1;
  k_ops_layernorm_adaln_q8g64<<<rows, 256, 0, stream>>>(
      x, w, b, scale, shift, dst_q8, dst_sc, rows, dim, eps);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Fused SwiGLU + Q8_G64 quantizer (half-warp per 64-elem group, zero intermediate tensor!)
__global__ void __launch_bounds__(256) k_ops_swiglu_q8g64(
    const float *__restrict__ gate, const float *__restrict__ up,
    int8_t *__restrict__ dst_q8, float *__restrict__ dst_sc,
    int rows, int cols, int interleaved_2h) {
  const int n_groups = cols >> 6;
  const long total_groups = (long)rows * n_groups;
  const long hw_id = (((long)blockIdx.x * blockDim.x) + threadIdx.x) >> 4;
  if (hw_id >= total_groups) return;
  const int sub = threadIdx.x & 15;
  const int r = (int)(hw_id / n_groups);
  const int g = (int)(hw_id - (long)r * n_groups);
  const int c = g * 64 + sub * 4;
  const float *gr = interleaved_2h ? (gate + (long)r * (2 * cols)) : (gate + (long)r * cols);
  const float *ur = interleaved_2h ? (gr + cols)                   : (up   + (long)r * cols);

  const float4 gv = *(const float4 *)(gr + c);
  const float4 uv = *(const float4 *)(ur + c);
  const float v0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
  const float v1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
  const float v2 = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
  const float v3 = (gv.w / (1.0f + expf(-gv.w))) * uv.w;

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const float sc  = amax * (1.0f / 127.0f);
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  *(uint32_t *)(dst_q8 + (long)r * cols + c) = ops_pack_s8x4(v0, v1, v2, v3, inv);
  if (sub == 0) dst_sc[hw_id] = sc;
}

extern "C" int ec_ops_swiglu_q8g64(
    const float *gate, const float *up,
    int8_t *dst_q8, float *dst_sc,
    int rows, int cols, int interleaved_2h, cudaStream_t stream) {
  if (!gate || (!interleaved_2h && !up) || !dst_q8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 63) != 0)
    return -1;
  const long total_groups = (long)rows * (cols >> 6);
  const long total_threads = total_groups * 16;
  k_ops_swiglu_q8g64<<<(int)((total_threads + 255) / 256), 256, 0, stream>>>(
      gate, up, dst_q8, dst_sc, rows, cols, interleaved_2h);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// Native BF16-Input SageAttention-I8 (D=128, Per-Token INT8 Q/K + K-Smoothing + BF16 V)
// Overlapped cp.async K_i8/V_bf16 + m16n8k32.s8 + ldmatrix.x4 + ldmatrix.x2.trans + exp2f!
// ===========================================================================

// Fast 2D K-mean: grid(Hkv, D/32), 256 threads (8 warps stripe Lkv, 32 lanes = 32 coalesced channels)
__global__ void __launch_bounds__(256) k_ops_sage_kmean_bf16(
    const uint16_t *__restrict__ K, float *__restrict__ k_mean,
    int Lkv, int Lkv_pad, int D) {
  const int hkv = blockIdx.x;
  const int c = blockIdx.y * 32 + (threadIdx.x & 31);
  if (c >= D) return;
  const int warp = threadIdx.x >> 5;
  const uint16_t *kh = K + (long)hkv * Lkv_pad * D + c;
  float acc = 0.0f;
  for (int r = warp; r < Lkv; r += 8) {
    acc += ops_bf16_to_f32(kh[(long)r * D]);
  }
  __shared__ float sm[8][32];
  sm[warp][threadIdx.x & 31] = acc;
  __syncthreads();
  if (warp == 0) {
    float s = sm[0][threadIdx.x] + sm[1][threadIdx.x] + sm[2][threadIdx.x] + sm[3][threadIdx.x] +
              sm[4][threadIdx.x] + sm[5][threadIdx.x] + sm[6][threadIdx.x] + sm[7][threadIdx.x];
    k_mean[(long)hkv * D + c] = s / (float)Lkv;
  }
}

// Per-token vectorized Q BF16 -> INT8 quantizer (D=128, 1 warp/token, pre-scales q_sc by scale*LOG2E!)
__global__ void __launch_bounds__(256) k_ops_sage_quant_q_bf16_d128(
    const uint16_t *__restrict__ Q, int8_t *__restrict__ Q_i8, float *__restrict__ q_sc,
    int Lq, int Lq_pad, float scale_l2) {
  const int h = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.x * 8 + warp;
  if (tok >= Lq) return;
  const long base = ((long)h * Lq_pad + tok) * 128 + lane * 4;
  const uint2 raw = *(const uint2 *)(Q + base);
  const float v0 = ops_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
  const float v1 = ops_bf16_to_f32((uint16_t)(raw.x >> 16));
  const float v2 = ops_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
  const float v3 = ops_bf16_to_f32((uint16_t)(raw.y >> 16));
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float sc  = amax * (1.0f / 127.0f);
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  *(uint32_t *)(Q_i8 + base) = ops_pack_s8x4(v0, v1, v2, v3, inv);
  if (lane == 0) q_sc[(long)h * Lq_pad + tok] = sc * scale_l2;
}

// Per-token vectorized K BF16 -> smoothed INT8 quantizer (D=128, 1 warp/token)
__global__ void __launch_bounds__(256) k_ops_sage_quant_k_bf16_d128(
    const uint16_t *__restrict__ K, const float *__restrict__ k_mean,
    int8_t *__restrict__ K_i8, float *__restrict__ k_sc,
    int Lkv, int Lkv_pad) {
  const int h = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.x * 8 + warp;
  if (tok >= Lkv) return;
  const long base = ((long)h * Lkv_pad + tok) * 128 + lane * 4;
  const uint2 raw = *(const uint2 *)(K + base);
  const float4 km = *(const float4 *)(k_mean + (long)h * 128 + lane * 4);
  const float v0 = ops_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu)) - km.x;
  const float v1 = ops_bf16_to_f32((uint16_t)(raw.x >> 16))      - km.y;
  const float v2 = ops_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu)) - km.z;
  const float v3 = ops_bf16_to_f32((uint16_t)(raw.y >> 16))      - km.w;
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float sc  = amax * (1.0f / 127.0f);
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  *(uint32_t *)(K_i8 + base) = ops_pack_s8x4(v0, v1, v2, v3, inv);
  if (lane == 0) k_sc[(long)h * Lkv_pad + tok] = sc;
}

// High-Throughput BM=128 (8-warp) Overlapped cp.async Native BF16 SageAttention-I8 (D=128)
// 2 CTAs/SM occupancy (36.35 KB smem) hides SFU exp2f + cp.async latency (+18..32% faster vs 1 CTA/SM!)
__global__ void __launch_bounds__(256, 2) k_ops_sage_attn_bf16_d128_bm128(
    const int8_t *__restrict__ Q_i8, const float *__restrict__ q_sc,
    const int8_t *__restrict__ K_i8, const float *__restrict__ k_sc,
    const uint16_t *__restrict__ V,
    float *__restrict__ O_f32, uint16_t *__restrict__ O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int gqa_ratio, int window) {
  constexpr int D = 128, KC = 4, DT = 16, LK_B = 144, LV = 136;
  __shared__ __align__(16) int8_t   sK[2][64 * LK_B]; // 18,432 B
  __shared__ __align__(16) uint16_t sV[64 * LV];      // 17,408 B
  __shared__ float sKsc[2][64];                        //    512 B (total 36,352 B -> 2 CTAs/SM!)

  const int hh     = blockIdx.y;
  const int hkv    = hh / gqa_ratio;
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int qr     = blockIdx.x * 128 + warp * 16;
  const int E      = Hq * D;

  const int8_t   *qg  = Q_i8 + (long)hh  * Lq_pad  * D;
  const int8_t   *kg  = K_i8 + (long)hkv * Lkv_pad * D;
  const uint16_t *vg  = V    + (long)hkv * Lkv_pad * D;
  const float    *ksh = k_sc + (long)hkv * Lkv_pad;

  const int q0 = qr + g;
  const int q1 = qr + g + 8;
  const int r0 = (q0 < Lq) ? q0 : (Lq - 1);
  const int r8 = (q1 < Lq) ? q1 : (Lq - 1);

  int kb_start = 0, kb_end = Lkv;
  int wlo0 = 0, whi0 = Lkv - 1;
  int wlo1 = 0, whi1 = Lkv - 1;
  if (window > 0) {
    int blk_q_min = blockIdx.x * 128;
    int blk_q_max = blk_q_min + 127;
    if (blk_q_max >= Lq) blk_q_max = Lq - 1;
    kb_start = blk_q_min - window;
    if (kb_start < 0) kb_start = 0;
    kb_start &= ~63;
    kb_end = blk_q_max + window + 1;
    if (kb_end > Lkv) kb_end = Lkv;
    wlo0 = q0 - window; if (wlo0 < 0) wlo0 = 0;
    whi0 = q0 + window; if (whi0 >= Lkv) whi0 = Lkv - 1;
    wlo1 = q1 - window; if (wlo1 < 0) wlo1 = 0;
    whi1 = q1 + window; if (whi1 >= Lkv) whi1 = Lkv - 1;
  }

  // Only 16 registers for INT8 Q (half of BF16 FA2!)
  uint32_t qa[KC][4];
  {
    const int8_t *q0p = qg + (long)r0 * D;
    const int8_t *q8p = qg + (long)r8 * D;
    #pragma unroll
    for (int kc = 0; kc < KC; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0p + kc * 32 + 4 * t);
      qa[kc][1] = *(const uint32_t *)(q8p + kc * 32 + 4 * t);
      qa[kc][2] = *(const uint32_t *)(q0p + kc * 32 + 16 + 4 * t);
      qa[kc][3] = *(const uint32_t *)(q8p + kc * 32 + 16 + 4 * t);
    }
  }
  const float qs0 = q_sc[(long)hh * Lq_pad + r0]; // pre-multiplied by scale * LOG2E
  const float qs1 = q_sc[(long)hh * Lq_pad + r8];

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;

  // Prologue: async load K_i8[kb_start] into sK[0] (only 2 cp.async/thread!)
  if (kb_start < kb_end) {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      const int idx = tid + i * 256;
      const int r = idx >> 3, c = (idx & 7) * 16;
      const int pk = (kb_start + r < Lkv);
      ops_cp_async_16(sK[0] + r * LK_B + c, pk ? (kg + (long)(kb_start + r) * D + c) : kg, pk);
    }
    if (tid < 64) sKsc[0][tid] = (kb_start + tid < Lkv) ? ksh[kb_start + tid] : 0.0f;
    ops_cp_async_commit();
    ops_cp_async_wait<0>();
    __syncthreads();
  }

  const int ldm_r = lane & 15;
  int cur = 0;
  for (int kb = kb_start; kb < kb_end; kb += 64) {
    const int nxt = cur ^ 1;
    const int8_t *curK   = sK[cur];
    const float  *curKsc = sKsc[cur];
    const int k_next = kb + 64;
    const int has_next = (k_next < kb_end);

    // 1. Issue async load of V_bf16[kb..kb+64] while computing first 32-col Q@K^T + softmax!
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const int idx = tid + i * 256;
      const int r = idx >> 4, c = (idx & 15) * 8;
      const int pv = (kb + r < Lkv);
      ops_cp_async_16(sV + r * LV + c, pv ? (vg + (long)(kb + r) * D + c) : vg, pv);
    }
    ops_cp_async_commit();

    // 2. Process 64 KV columns in two 32-col half-passes -> halves s[4][4] & pa[2][4] regs (0 B spills at 2 CTAs/SM!)
    #pragma unroll 1
    for (int hp = 0; hp < 2; hp++) {
      const int nt_base = hp * 4;
      float s[4][4];
      float mx0 = -INFINITY, mx1 = -INFINITY;
      #pragma unroll
      for (int np = 0; np < 2; np++) {
        const int nt0 = nt_base + 2 * np, nt1 = nt0 + 1;
        int32_t si0[4] = {0, 0, 0, 0};
        int32_t si1[4] = {0, 0, 0, 0};
        const int b_row = (nt0 + (mat_id >> 1)) * 8 + r_in_m;
        const int c_off = (mat_id & 1) * 16;
        #pragma unroll
        for (int kc = 0; kc < KC; kc++) {
          uint32_t kb_f[4];
          ops_ldmatrix_x4(kb_f, curK + b_row * LK_B + kc * 32 + c_off);
          ops_mma_s8(si0, qa[kc], kb_f[0], kb_f[1]);
          ops_mma_s8(si1, qa[kc], kb_f[2], kb_f[3]);
        }
        const int kb0 = nt0 * 8 + 2 * t;
        const float ks00 = curKsc[kb0], ks01 = curKsc[kb0 + 1];
        const int ki00 = kb + kb0, ki01 = ki00 + 1;
        s[2 * np][0] = (ki00 >= wlo0 && ki00 <= whi0) ? ((float)si0[0] * (qs0 * ks00)) : -INFINITY;
        s[2 * np][1] = (ki01 >= wlo0 && ki01 <= whi0) ? ((float)si0[1] * (qs0 * ks01)) : -INFINITY;
        s[2 * np][2] = (ki00 >= wlo1 && ki00 <= whi1) ? ((float)si0[2] * (qs1 * ks00)) : -INFINITY;
        s[2 * np][3] = (ki01 >= wlo1 && ki01 <= whi1) ? ((float)si0[3] * (qs1 * ks01)) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[2 * np][0], s[2 * np][1]));
        mx1 = fmaxf(mx1, fmaxf(s[2 * np][2], s[2 * np][3]));

        const int kb1 = nt1 * 8 + 2 * t;
        const float ks10 = curKsc[kb1], ks11 = curKsc[kb1 + 1];
        const int ki10 = kb + kb1, ki11 = ki10 + 1;
        s[2 * np + 1][0] = (ki10 >= wlo0 && ki10 <= whi0) ? ((float)si1[0] * (qs0 * ks10)) : -INFINITY;
        s[2 * np + 1][1] = (ki11 >= wlo0 && ki11 <= whi0) ? ((float)si1[1] * (qs0 * ks11)) : -INFINITY;
        s[2 * np + 1][2] = (ki10 >= wlo1 && ki10 <= whi1) ? ((float)si1[2] * (qs1 * ks10)) : -INFINITY;
        s[2 * np + 1][3] = (ki11 >= wlo1 && ki11 <= whi1) ? ((float)si1[3] * (qs1 * ks11)) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[2 * np + 1][0], s[2 * np + 1][1]));
        mx1 = fmaxf(mx1, fmaxf(s[2 * np + 1][2], s[2 * np + 1][3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

      const float Mn0 = fmaxf(M0, mx0), Mn1 = fmaxf(M1, mx1);
      const float ms0 = (Mn0 > -1e30f) ? exp2f(M0 - Mn0) : 0.0f;
      const float ms1 = (Mn1 > -1e30f) ? exp2f(M1 - Mn1) : 0.0f;
      uint32_t pa[2][4];
      float sum0 = 0.0f, sum1 = 0.0f;
      #pragma unroll
      for (int kc = 0; kc < 2; kc++) {
        const int n0 = 2 * kc, n1 = n0 + 1;
        const float p00 = (s[n0][0] > -1e30f) ? exp2f(s[n0][0] - Mn0) : 0.0f;
        const float p01 = (s[n0][1] > -1e30f) ? exp2f(s[n0][1] - Mn0) : 0.0f;
        const float p02 = (s[n0][2] > -1e30f) ? exp2f(s[n0][2] - Mn1) : 0.0f;
        const float p03 = (s[n0][3] > -1e30f) ? exp2f(s[n0][3] - Mn1) : 0.0f;
        const float p10 = (s[n1][0] > -1e30f) ? exp2f(s[n1][0] - Mn0) : 0.0f;
        const float p11 = (s[n1][1] > -1e30f) ? exp2f(s[n1][1] - Mn0) : 0.0f;
        const float p12 = (s[n1][2] > -1e30f) ? exp2f(s[n1][2] - Mn1) : 0.0f;
        const float p13 = (s[n1][3] > -1e30f) ? exp2f(s[n1][3] - Mn1) : 0.0f;
        sum0 += p00 + p01 + p10 + p11;
        sum1 += p02 + p03 + p12 + p13;
        pa[kc][0] = ops_pack_bf16x2(p00, p01);
        pa[kc][1] = ops_pack_bf16x2(p02, p03);
        pa[kc][2] = ops_pack_bf16x2(p10, p11);
        pa[kc][3] = ops_pack_bf16x2(p12, p13);
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

      l0 = l0 * ms0 + sum0; l1 = l1 * ms1 + sum1;
      M0 = Mn0; M1 = Mn1;
      #pragma unroll
      for (int dt = 0; dt < DT; dt++) {
        o[dt][0] *= ms0; o[dt][1] *= ms0;
        o[dt][2] *= ms1; o[dt][3] *= ms1;
      }

      if (hp == 0) {
        ops_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
          #pragma unroll
          for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256;
            const int r = idx >> 3, c = (idx & 7) * 16;
            const int pk = (k_next + r < Lkv);
            ops_cp_async_16(sK[nxt] + r * LK_B + c, pk ? (kg + (long)(k_next + r) * D + c) : kg, pk);
          }
          if (tid < 64) sKsc[nxt][tid] = (k_next + tid < Lkv) ? ksh[k_next + tid] : 0.0f;
          ops_cp_async_commit();
        }
      }

      #pragma unroll
      for (int kc = 0; kc < 2; kc++) {
        const uint16_t *v_row = sV + ((hp * 2 + kc) * 16 + ldm_r) * LV;
        #pragma unroll
        for (int dt = 0; dt < DT; dt++) {
          uint32_t vb0, vb1;
          ops_ldmatrix_x2_trans(vb0, vb1, v_row + dt * 8);
          ops_mma_bf16(o[dt], pa[kc], vb0, vb1);
        }
      }
    }

    if (has_next) {
      ops_cp_async_wait<0>();
      __syncthreads();
    }
    cur = nxt;
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int h8 = 0; h8 < 2; h8++) {
    const int q = qr + g + 8 * h8;
    if (q >= Lq) continue;
    const float inv = h8 ? inv1 : inv0;
    float    *df = O_f32  ? (O_f32  + (long)q * E + hh * D) : nullptr;
    uint16_t *db = O_bf16 ? (O_bf16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * h8]     * inv;
      const float v1 = o[dt][2 * h8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      if (df) *(float2 *)(df + col)   = make_float2(v0, v1);
      if (db) *(uint32_t *)(db + col) = ops_pack_bf16x2(v0, v1);
    }
  }
}

extern "C" int ec_ops_sage_attn_bf16(
    const uint16_t *Q, const uint16_t *K, const uint16_t *V,
    int8_t *q_i8_opt, int8_t *k_i8_opt, float *q_sc_opt, float *k_sc_opt, float *k_mean_opt,
    float *O_f32, uint16_t *O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int Hkv, int D, float scale, int window,
    cudaStream_t stream) {
  if (Lq <= 0 || Lkv <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0) return -1;
  const int aligned16 = ((((uintptr_t)Q | (uintptr_t)K | (uintptr_t)V) & 15u) == 0);
  if (D != 128 || !aligned16 || Lq < 64 || Lkv < 128) {
    return ec_ops_fa2_bf16(Q, K, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, Hkv, D, scale, window, stream);
  }
  static int8_t *s_qi8 = nullptr, *s_ki8 = nullptr;
  static float  *s_qsc = nullptr, *s_ksc = nullptr, *s_km = nullptr;
  static size_t  s_qcap = 0, s_kcap = 0, s_kmcap = 0;
  static int     s_carve_set = 0;
  if (!s_carve_set) {
    cudaFuncSetAttribute(k_ops_sage_attn_bf16_d128_bm128, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    s_carve_set = 1;
  }

  int8_t *q_i8 = q_i8_opt, *k_i8 = k_i8_opt;
  float  *q_sc = q_sc_opt, *k_sc = k_sc_opt, *k_mean = k_mean_opt;
  if (!q_i8 || !k_i8 || !q_sc || !k_sc || !k_mean) {
    const size_t q_tok = (size_t)Hq  * (size_t)Lq_pad;
    const size_t k_tok = (size_t)Hkv * (size_t)Lkv_pad;
    const size_t km_n  = (size_t)Hkv * (size_t)D;
    if (q_tok > s_qcap) {
      if (s_qi8) cudaFree(s_qi8);
      if (s_qsc) cudaFree(s_qsc);
      if (cudaMalloc(&s_qi8, q_tok * D) != cudaSuccess ||
          cudaMalloc(&s_qsc, q_tok * sizeof(float)) != cudaSuccess) {
        s_qi8 = nullptr; s_qsc = nullptr; s_qcap = 0;
        return ec_ops_fa2_bf16(Q, K, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, Hkv, D, scale, window, stream);
      }
      s_qcap = q_tok;
    }
    if (k_tok > s_kcap) {
      if (s_ki8) cudaFree(s_ki8);
      if (s_ksc) cudaFree(s_ksc);
      if (cudaMalloc(&s_ki8, k_tok * D) != cudaSuccess ||
          cudaMalloc(&s_ksc, k_tok * sizeof(float)) != cudaSuccess) {
        s_ki8 = nullptr; s_ksc = nullptr; s_kcap = 0;
        return ec_ops_fa2_bf16(Q, K, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, Hkv, D, scale, window, stream);
      }
      s_kcap = k_tok;
    }
    if (km_n > s_kmcap) {
      if (s_km) cudaFree(s_km);
      if (cudaMalloc(&s_km, km_n * sizeof(float)) != cudaSuccess) {
        s_km = nullptr; s_kmcap = 0;
        return ec_ops_fa2_bf16(Q, K, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, Hkv, D, scale, window, stream);
      }
      s_kmcap = km_n;
    }
    if (!q_i8)   q_i8   = s_qi8;
    if (!k_i8)   k_i8   = s_ki8;
    if (!q_sc)   q_sc   = s_qsc;
    if (!k_sc)   k_sc   = s_ksc;
    if (!k_mean) k_mean = s_km;
  }

  const float scale_l2 = scale * 1.44269504088896340736f;
  k_ops_sage_kmean_bf16<<<dim3(Hkv, (D + 31) / 32), 256, 0, stream>>>(K, k_mean, Lkv, Lkv_pad, D);
  k_ops_sage_quant_q_bf16_d128<<<dim3((Lq + 7) / 8, Hq), 256, 0, stream>>>(Q, q_i8, q_sc, Lq, Lq_pad, scale_l2);
  k_ops_sage_quant_k_bf16_d128<<<dim3((Lkv + 7) / 8, Hkv), 256, 0, stream>>>(K, k_mean, k_i8, k_sc, Lkv, Lkv_pad);
  k_ops_sage_attn_bf16_d128_bm128<<<dim3((Lq + 127) / 128, Hq), 256, 0, stream>>>(
      q_i8, q_sc, k_i8, k_sc, V, O_f32, O_bf16, Lq, Lkv, Lq_pad, Lkv_pad, Hq, Hq / Hkv, window);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// Shared Split-D (4 warps x 128ch, BM=32, BN=32) BF16 TensorCore FA2 for VAE mid_block (D=512)
// ===========================================================================
__global__ void __launch_bounds__(256) k_ops_split_d_attn_bf16_d512(
    const uint16_t *__restrict__ Q_bf, const uint16_t *__restrict__ K_bf, const uint16_t *__restrict__ V_bf,
    uint16_t *__restrict__ O_bf, int S, float scale) {
  constexpr int D = 512, D_SUB = 128, KC = 8, DT = 16, STRIDE_KV = 520;
  union SmemMid {
    uint16_t kv[32 * STRIDE_KV];
    float    part[2][4][16][32];
  };
  __shared__ __align__(16) SmemMid sm;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int wm     = warp >> 2;      // 0..1 (BM=32)
  const int wd     = warp & 3;       // 0..3 (4 x 128 = 512)
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int qr     = blockIdx.x * 32 + wm * 16;
  const int col_base = wd * D_SUB;

  const int r0 = (qr + g < S)     ? (qr + g)     : (S - 1);
  const int r8 = (qr + g + 8 < S) ? (qr + g + 8) : (S - 1);
  const uint16_t *q0p = Q_bf + (long)r0 * D + col_base;
  const uint16_t *q8p = Q_bf + (long)r8 * D + col_base;

  uint32_t qa[KC][4];
  #pragma unroll
  for (int kc = 0; kc < KC; kc++) {
    qa[kc][0] = *(const uint32_t *)(q0p + kc * 16 + 2 * t);
    qa[kc][1] = *(const uint32_t *)(q8p + kc * 16 + 2 * t);
    qa[kc][2] = *(const uint32_t *)(q0p + kc * 16 + 8 + 2 * t);
    qa[kc][3] = *(const uint32_t *)(q8p + kc * 16 + 8 + 2 * t);
  }

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;
  const float scale_l2 = scale * 1.44269504088896340736f;

  for (int kb = 0; kb < S; kb += 32) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      const int idx = tid + i * 256;
      const int r = idx >> 6, c = (idx & 63) * 8;
      const int pk = (kb + r < S);
      ops_cp_async_16(sm.kv + r * STRIDE_KV + c, pk ? (K_bf + (long)(kb + r) * D + c) : K_bf, pk);
    }
    ops_cp_async_commit();
    ops_cp_async_wait<0>();
    __syncthreads();

    float sp[4][4];
    #pragma unroll
    for (int np = 0; np < 2; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      sp[nt0][0] = sp[nt0][1] = sp[nt0][2] = sp[nt0][3] = 0.0f;
      sp[nt1][0] = sp[nt1][1] = sp[nt1][2] = sp[nt1][3] = 0.0f;
      const int b_row = (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      const int c_off = col_base + (mat_id & 1) * 8;
      #pragma unroll
      for (int kc = 0; kc < KC; kc++) {
        uint32_t kb_f[4];
        ops_ldmatrix_x4(kb_f, sm.kv + b_row * STRIDE_KV + kc * 16 + c_off);
        ops_mma_bf16(sp[nt0], qa[kc], kb_f[0], kb_f[1]);
        ops_mma_bf16(sp[nt1], qa[kc], kb_f[2], kb_f[3]);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int j = 0; j < 4; j++) sm.part[wm][wd][nt * 4 + j][lane] = sp[nt][j];
    __syncthreads();

    float s[4][4];
    float mx0 = -INFINITY, mx1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        const int kidx = kb + nt * 8 + 2 * t + j;
        const int i0 = nt * 4 + j, i1 = nt * 4 + 2 + j;
        const float tot0 = sm.part[wm][0][i0][lane] + sm.part[wm][1][i0][lane] +
                           sm.part[wm][2][i0][lane] + sm.part[wm][3][i0][lane];
        const float tot1 = sm.part[wm][0][i1][lane] + sm.part[wm][1][i1][lane] +
                           sm.part[wm][2][i1][lane] + sm.part[wm][3][i1][lane];
        s[nt][j]     = (kidx < S) ? (tot0 * scale_l2) : -INFINITY;
        s[nt][2 + j] = (kidx < S) ? (tot1 * scale_l2) : -INFINITY;
        mx0 = fmaxf(mx0, s[nt][j]);
        mx1 = fmaxf(mx1, s[nt][2 + j]);
      }
    }
    __syncthreads();

    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float Mn0 = fmaxf(M0, mx0), Mn1 = fmaxf(M1, mx1);
    const float ms0 = (Mn0 > -1e30f) ? exp2f(M0 - Mn0) : 0.0f;
    const float ms1 = (Mn1 > -1e30f) ? exp2f(M1 - Mn1) : 0.0f;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        s[nt][j]     = (s[nt][j]     > -1e30f) ? exp2f(s[nt][j]     - Mn0) : 0.0f;
        s[nt][2 + j] = (s[nt][2 + j] > -1e30f) ? exp2f(s[nt][2 + j] - Mn1) : 0.0f;
        sum0 += s[nt][j];
        sum1 += s[nt][2 + j];
      }
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

    l0 = l0 * ms0 + sum0; l1 = l1 * ms1 + sum1;
    M0 = Mn0; M1 = Mn1;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      o[dt][0] *= ms0; o[dt][1] *= ms0;
      o[dt][2] *= ms1; o[dt][3] *= ms1;
    }

    uint32_t pa[2][4];
    #pragma unroll
    for (int kc = 0; kc < 2; kc++) {
      pa[kc][0] = ops_pack_bf16x2(s[2 * kc][0],     s[2 * kc][1]);
      pa[kc][1] = ops_pack_bf16x2(s[2 * kc][2],     s[2 * kc][3]);
      pa[kc][2] = ops_pack_bf16x2(s[2 * kc + 1][0], s[2 * kc + 1][1]);
      pa[kc][3] = ops_pack_bf16x2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
      const int idx = tid + i * 256;
      const int r = idx >> 6, c = (idx & 63) * 8;
      const int pv = (kb + r < S);
      ops_cp_async_16(sm.kv + r * STRIDE_KV + c, pv ? (V_bf + (long)(kb + r) * D + c) : V_bf, pv);
    }
    ops_cp_async_commit();
    ops_cp_async_wait<0>();
    __syncthreads();

    const int ldm_r = lane & 15;
    #pragma unroll
    for (int kc = 0; kc < 2; kc++) {
      const uint16_t *v_row = sm.kv + (kc * 16 + ldm_r) * STRIDE_KV + col_base;
      #pragma unroll
      for (int dt = 0; dt < DT; dt++) {
        uint32_t vb0, vb1;
        ops_ldmatrix_x2_trans(vb0, vb1, v_row + dt * 8);
        ops_mma_bf16(o[dt], pa[kc], vb0, vb1);
      }
    }
    __syncthreads();
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int h8 = 0; h8 < 2; h8++) {
    const int q = qr + g + 8 * h8;
    if (q >= S) continue;
    const float inv = h8 ? inv1 : inv0;
    uint16_t *db = O_bf + (long)q * D + col_base;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * h8]     * inv;
      const float v1 = o[dt][2 * h8 + 1] * inv;
      *(uint32_t *)(db + dt * 8 + 2 * t) = ops_pack_bf16x2(v0, v1);
    }
  }
}

__global__ void k_ops_split_d_attn_bf16_generic(
    const uint16_t *__restrict__ Q_bf, const uint16_t *__restrict__ K_bf, const uint16_t *__restrict__ V_bf,
    uint16_t *__restrict__ O_bf, int S, int D, float scale) {
  const int q = blockIdx.x;
  if (q >= S) return;
  const int tid = threadIdx.x;
  float m = -1e30f, l = 0.0f;
  __shared__ float sm[8];
  // Accumulate up to 16 elements per thread (supports D up to 4096)
  float acc[16] = {0};
  int cnt = 0;
  for (int d = tid; d < D && cnt < 16; d += 256, cnt++) acc[cnt] = 0.0f;
  for (int k = 0; k < S; k++) {
    float dot = 0.0f;
    for (int d = tid; d < D; d += 256)
      dot += ops_bf16_to_f32(Q_bf[(long)q * D + d]) * ops_bf16_to_f32(K_bf[(long)k * D + d]);
    dot = ops_warp_sum_f(dot);
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
      float t = (tid < 8) ? sm[tid] : 0.0f;
      t = ops_warp_sum_f(t);
      if (tid == 0) sm[0] = t * scale;
    }
    __syncthreads();
    const float sc = sm[0];
    const float nm = fmaxf(m, sc);
    const float al = expf(m - nm);
    const float p  = expf(sc - nm);
    l = l * al + p;
    m = nm;
    cnt = 0;
    for (int d = tid; d < D && cnt < 16; d += 256, cnt++)
      acc[cnt] = acc[cnt] * al + p * ops_bf16_to_f32(V_bf[(long)k * D + d]);
  }
  const float inv = 1.0f / fmaxf(l, 1e-20f);
  cnt = 0;
  for (int d = tid; d < D && cnt < 16; d += 256, cnt++)
    O_bf[(long)q * D + d] = ops_f32_to_bf16(acc[cnt] * inv);
}

extern "C" int ec_ops_split_d_attn_bf16(
    const uint16_t *Q_bf, const uint16_t *K_bf, const uint16_t *V_bf,
    uint16_t *O_bf, int S, int D, float scale, cudaStream_t stream) {
  if (!Q_bf || !K_bf || !V_bf || !O_bf || S <= 0 || D <= 0) return -1;
  if (D == 512 && ((((uintptr_t)Q_bf | (uintptr_t)K_bf | (uintptr_t)V_bf) & 15u) == 0)) {
    k_ops_split_d_attn_bf16_d512<<<(S + 31) / 32, 256, 0, stream>>>(Q_bf, K_bf, V_bf, O_bf, S, scale);
  } else if (D == 64 || D == 128) {
    return ec_ops_fa2_bf16(Q_bf, K_bf, V_bf, nullptr, O_bf, S, S, S, S, 1, 1, D, scale, 0, stream);
  } else {
    k_ops_split_d_attn_bf16_generic<<<S, 256, 0, stream>>>(Q_bf, K_bf, V_bf, O_bf, S, D, scale);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 8. v19 Per-Row/Per-Channel W8A8 INT8 TensorCore GEMM (3-Stage cp.async, 225+ TOPS!)
//    + Single-Pass Register-Cached Fused AdaLN/RMSNorm/F32/BF16 -> INT8 Row Quantizers
// ===========================================================================

__global__ void __launch_bounds__(256) k_ops_quantize_bf16_i8_row(
    const uint16_t *__restrict__ src, int8_t *__restrict__ dst, float *__restrict__ sc,
    int rows, int cols) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x, cols4 = cols >> 2;
  const uint16_t *sr = src + (long)r * cols;
  int8_t *dr = dst + (long)r * cols;

  float amax = 0.0f;
  for (int i = tid; i < cols4; i += 256) {
    const uint2 raw = *(const uint2 *)(sr + (i << 2));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ops_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu))),
                                   fabsf(ops_bf16_to_f32((uint16_t)(raw.x >> 16)))),
                             fmaxf(fabsf(ops_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu))),
                                   fabsf(ops_bf16_to_f32((uint16_t)(raw.y >> 16))))));
  }
  __shared__ float sm[8];
  amax = ops_warp_max_f(amax);
  if ((tid & 31) == 0) sm[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float t = (tid < 8) ? sm[tid] : 0.0f;
    t = ops_warp_max_f(t);
    if (tid == 0) { sm[0] = (t > 1e-30f) ? (127.0f / t) : 0.0f; sc[r] = t * (1.0f / 127.0f); }
  }
  __syncthreads();
  const float inv = sm[0];
  for (int i = tid; i < cols4; i += 256) {
    const uint2 raw = *(const uint2 *)(sr + (i << 2));
    *(uint32_t *)(dr + (i << 2)) = ops_pack_s8x4(
        ops_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu)), ops_bf16_to_f32((uint16_t)(raw.x >> 16)),
        ops_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu)), ops_bf16_to_f32((uint16_t)(raw.y >> 16)), inv);
  }
}

__global__ void __launch_bounds__(256) k_ops_f32_to_i8_row(
    const float *__restrict__ src, int8_t *__restrict__ dst, float *__restrict__ sc,
    int rows, int cols) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x, cols4 = cols >> 2;
  const float *sr = src + (long)r * cols;
  int8_t *dr = dst + (long)r * cols;
  float4 reg[4];
  float amax = 0.0f;
  if (cols4 <= 1024) {
    int k = 0;
    for (int i = tid; i < cols4; i += 256, k++) {
      const float4 v = *(const float4 *)(sr + (i << 2));
      reg[k] = v;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  } else {
    for (int i = tid; i < cols4; i += 256) {
      const float4 v = *(const float4 *)(sr + (i << 2));
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
  __shared__ float sm[8];
  amax = ops_warp_max_f(amax);
  if ((tid & 31) == 0) sm[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float t = (tid < 8) ? sm[tid] : 0.0f;
    t = ops_warp_max_f(t);
    if (tid == 0) { sm[0] = (t > 1e-30f) ? (127.0f / t) : 0.0f; sc[r] = t * (1.0f / 127.0f); }
  }
  __syncthreads();
  const float inv = sm[0];
  if (cols4 <= 1024) {
    int k = 0;
    for (int i = tid; i < cols4; i += 256, k++) {
      const float4 v = reg[k];
      *(uint32_t *)(dr + (i << 2)) = ops_pack_s8x4(v.x, v.y, v.z, v.w, inv);
    }
  } else {
    for (int i = tid; i < cols4; i += 256) {
      const float4 v = *(const float4 *)(sr + (i << 2));
      *(uint32_t *)(dr + (i << 2)) = ops_pack_s8x4(v.x, v.y, v.z, v.w, inv);
    }
  }
}

__global__ void __launch_bounds__(256) k_ops_rmsnorm_adaln_i8_row(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ scale, const float *__restrict__ shift,
    int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
    int rows, int dim, float eps) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x, dim4 = dim >> 2;
  const float *xr = x + (long)r * dim;
  int8_t *dr = dst_i8 + (long)r * dim;

  float4 reg[4];
  float ss = 0.0f;
  const bool in_reg = (dim4 <= 1024);
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < dim4; i += 256, k++) {
      const float4 v = *(const float4 *)(xr + (i << 2));
      reg[k] = v;
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  } else {
    for (int i = tid; i < dim4; i += 256) {
      const float4 v = *(const float4 *)(xr + (i << 2));
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  }
  __shared__ float sm[8];
  ss = ops_warp_sum_f(ss);
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float t = (tid < 8) ? sm[tid] : 0.0f;
    t = ops_warp_sum_f(t);
    if (tid == 0) sm[0] = rsqrtf(t / (float)dim + eps);
  }
  __syncthreads();
  const float inv_rms = sm[0];

  float amax = 0.0f;
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < dim4; i += 256, k++) {
      const int c = i << 2;
      float4 v = reg[k];
      v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
      if (w)     { const float4 wv = *(const float4 *)(w + c);     v.x *= wv.x; v.y *= wv.y; v.z *= wv.z; v.w *= wv.w; }
      if (scale) { const float4 sv = *(const float4 *)(scale + c); v.x *= (1.0f + sv.x); v.y *= (1.0f + sv.y); v.z *= (1.0f + sv.z); v.w *= (1.0f + sv.w); }
      if (shift) { const float4 bv = *(const float4 *)(shift + c); v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
      reg[k] = v;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  } else {
    for (int i = tid; i < dim4; i += 256) {
      const int c = i << 2;
      float4 v = *(const float4 *)(xr + c);
      v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
      if (w)     { const float4 wv = *(const float4 *)(w + c);     v.x *= wv.x; v.y *= wv.y; v.z *= wv.z; v.w *= wv.w; }
      if (scale) { const float4 sv = *(const float4 *)(scale + c); v.x *= (1.0f + sv.x); v.y *= (1.0f + sv.y); v.z *= (1.0f + sv.z); v.w *= (1.0f + sv.w); }
      if (shift) { const float4 bv = *(const float4 *)(shift + c); v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
  amax = ops_warp_max_f(amax);
  if ((tid & 31) == 0) sm[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float t = (tid < 8) ? sm[tid] : 0.0f;
    t = ops_warp_max_f(t);
    if (tid == 0) { sm[0] = (t > 1e-30f) ? (127.0f / t) : 0.0f; dst_sc[r] = t * (1.0f / 127.0f); }
  }
  __syncthreads();
  const float qinv = sm[0];
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < dim4; i += 256, k++) {
      const float4 v = reg[k];
      *(uint32_t *)(dr + (i << 2)) = ops_pack_s8x4(v.x, v.y, v.z, v.w, qinv);
    }
  } else {
    for (int i = tid; i < dim4; i += 256) {
      const int c = i << 2;
      float4 v = *(const float4 *)(xr + c);
      v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
      if (w)     { const float4 wv = *(const float4 *)(w + c);     v.x *= wv.x; v.y *= wv.y; v.z *= wv.z; v.w *= wv.w; }
      if (scale) { const float4 sv = *(const float4 *)(scale + c); v.x *= (1.0f + sv.x); v.y *= (1.0f + sv.y); v.z *= (1.0f + sv.z); v.w *= (1.0f + sv.w); }
      if (shift) { const float4 bv = *(const float4 *)(shift + c); v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
      *(uint32_t *)(dr + c) = ops_pack_s8x4(v.x, v.y, v.z, v.w, qinv);
    }
  }
}

__global__ void __launch_bounds__(256) k_ops_layernorm_adaln_i8_row(
    const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
    const float *__restrict__ scale, const float *__restrict__ shift,
    int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
    int rows, int dim, float eps) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x, dim4 = dim >> 2;
  const float *xr = x + (long)r * dim;
  int8_t *dr = dst_i8 + (long)r * dim;

  float4 reg[4];
  float s1 = 0.0f, s2 = 0.0f;
  const bool in_reg = (dim4 <= 1024);
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < dim4; i += 256, k++) {
      const float4 v = *(const float4 *)(xr + (i << 2));
      reg[k] = v;
      s1 += v.x + v.y + v.z + v.w;
      s2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s2))));
    }
  } else {
    for (int i = tid; i < dim4; i += 256) {
      const float4 v = *(const float4 *)(xr + (i << 2));
      s1 += v.x + v.y + v.z + v.w;
      s2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s2))));
    }
  }
  __shared__ float sm1[8], sm2[8];
  s1 = ops_warp_sum_f(s1); s2 = ops_warp_sum_f(s2);
  if ((tid & 31) == 0) { sm1[tid >> 5] = s1; sm2[tid >> 5] = s2; }
  __syncthreads();
  if (tid < 32) {
    float a = (tid < 8) ? sm1[tid] : 0.0f, q = (tid < 8) ? sm2[tid] : 0.0f;
    a = ops_warp_sum_f(a); q = ops_warp_sum_f(q);
    if (tid == 0) {
      const float mean = a / (float)dim;
      float var = q / (float)dim - mean * mean;
      sm1[0] = mean;
      sm2[0] = rsqrtf((var > 0.0f ? var : 0.0f) + eps);
    }
  }
  __syncthreads();
  const float mean = sm1[0], inv_std = sm2[0];

  float amax = 0.0f;
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < dim4; i += 256, k++) {
      const int c = i << 2;
      float4 v = reg[k];
      v.x = (v.x - mean) * inv_std; v.y = (v.y - mean) * inv_std;
      v.z = (v.z - mean) * inv_std; v.w = (v.w - mean) * inv_std;
      if (w)     { const float4 wv = *(const float4 *)(w + c);     v.x *= wv.x; v.y *= wv.y; v.z *= wv.z; v.w *= wv.w; }
      if (b)     { const float4 bv = *(const float4 *)(b + c);     v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
      if (scale) { const float4 sv = *(const float4 *)(scale + c); v.x *= (1.0f + sv.x); v.y *= (1.0f + sv.y); v.z *= (1.0f + sv.z); v.w *= (1.0f + sv.w); }
      if (shift) { const float4 sh = *(const float4 *)(shift + c); v.x += sh.x; v.y += sh.y; v.z += sh.z; v.w += sh.w; }
      reg[k] = v;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  } else {
    for (int i = tid; i < dim4; i += 256) {
      const int c = i << 2;
      float4 v = *(const float4 *)(xr + c);
      v.x = (v.x - mean) * inv_std; v.y = (v.y - mean) * inv_std;
      v.z = (v.z - mean) * inv_std; v.w = (v.w - mean) * inv_std;
      if (w)     { const float4 wv = *(const float4 *)(w + c);     v.x *= wv.x; v.y *= wv.y; v.z *= wv.z; v.w *= wv.w; }
      if (b)     { const float4 bv = *(const float4 *)(b + c);     v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
      if (scale) { const float4 sv = *(const float4 *)(scale + c); v.x *= (1.0f + sv.x); v.y *= (1.0f + sv.y); v.z *= (1.0f + sv.z); v.w *= (1.0f + sv.w); }
      if (shift) { const float4 sh = *(const float4 *)(shift + c); v.x += sh.x; v.y += sh.y; v.z += sh.z; v.w += sh.w; }
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
  amax = ops_warp_max_f(amax);
  if ((tid & 31) == 0) sm1[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float t = (tid < 8) ? sm1[tid] : 0.0f;
    t = ops_warp_max_f(t);
    if (tid == 0) { sm1[0] = (t > 1e-30f) ? (127.0f / t) : 0.0f; dst_sc[r] = t * (1.0f / 127.0f); }
  }
  __syncthreads();
  const float qinv = sm1[0];
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < dim4; i += 256, k++) {
      const float4 v = reg[k];
      *(uint32_t *)(dr + (i << 2)) = ops_pack_s8x4(v.x, v.y, v.z, v.w, qinv);
    }
  } else {
    for (int i = tid; i < dim4; i += 256) {
      const int c = i << 2;
      float4 v = *(const float4 *)(xr + c);
      v.x = (v.x - mean) * inv_std; v.y = (v.y - mean) * inv_std;
      v.z = (v.z - mean) * inv_std; v.w = (v.w - mean) * inv_std;
      if (w)     { const float4 wv = *(const float4 *)(w + c);     v.x *= wv.x; v.y *= wv.y; v.z *= wv.z; v.w *= wv.w; }
      if (b)     { const float4 bv = *(const float4 *)(b + c);     v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
      if (scale) { const float4 sv = *(const float4 *)(scale + c); v.x *= (1.0f + sv.x); v.y *= (1.0f + sv.y); v.z *= (1.0f + sv.z); v.w *= (1.0f + sv.w); }
      if (shift) { const float4 sh = *(const float4 *)(shift + c); v.x += sh.x; v.y += sh.y; v.z += sh.z; v.w += sh.w; }
      *(uint32_t *)(dr + c) = ops_pack_s8x4(v.x, v.y, v.z, v.w, qinv);
    }
  }
}

__global__ void __launch_bounds__(256, 2) k_ops_gemm_w8a8_128(
    const int8_t *__restrict__ X, const float *__restrict__ x_sc,
    const int8_t *__restrict__ W, const float *__restrict__ w_sc,
    const float *__restrict__ bias, float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int M, int N, int K) {
  constexpr int BM = 128, BN = 128, BK = 64, STAGE_SZ = BM * BK;
  extern __shared__ __align__(16) int8_t smem_i8[];
  int8_t *sX_base = smem_i8;
  int8_t *sW_base = smem_i8 + 3 * STAGE_SZ;

  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 64;

  int32_t acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  const int r0 = tid >> 2, c0_16 = tid & 3, c0 = c0_16 * 16;
  const int r1 = (tid + 256) >> 2, c1_16 = (tid + 256) & 3, c1 = c1_16 * 16;
  const int off_s0 = ops_swiz64_b(r0, c0_16), off_s1 = ops_swiz64_b(r1, c1_16);
  const int gm0 = m0 + r0, gm1 = m0 + r1, gn0 = n0 + r0, gn1 = n0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M), pw0 = (gn0 < N), pw1 = (gn1 < N);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = ops_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = ops_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = ops_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = ops_swiz64_b(a_r1, 2 + (mat_id >> 1));

  const int n_k = K >> 6;
  ops_cp_async_16(sX_base + off_s0, px0 ? (X + (long)gm0 * K + c0) : X, px0);
  ops_cp_async_16(sX_base + off_s1, px1 ? (X + (long)gm1 * K + c1) : X, px1);
  ops_cp_async_16(sW_base + off_s0, pw0 ? (W + (long)gn0 * K + c0) : W, pw0);
  ops_cp_async_16(sW_base + off_s1, pw1 ? (W + (long)gn1 * K + c1) : W, pw1);
  ops_cp_async_commit();

  if (n_k > 1) {
    ops_cp_async_16(sX_base + STAGE_SZ + off_s0, px0 ? (X + (long)gm0 * K + 64 + c0) : X, px0);
    ops_cp_async_16(sX_base + STAGE_SZ + off_s1, px1 ? (X + (long)gm1 * K + 64 + c1) : X, px1);
    ops_cp_async_16(sW_base + STAGE_SZ + off_s0, pw0 ? (W + (long)gn0 * K + 64 + c0) : W, pw0);
    ops_cp_async_16(sW_base + STAGE_SZ + off_s1, pw1 ? (W + (long)gn1 * K + 64 + c1) : W, pw1);
    ops_cp_async_commit();
  }

  int cur_off = 0, pf_off = 2 * STAGE_SZ;
  for (int ki = 0; ki < n_k; ki++) {
    if (ki + 2 < n_k) {
      const int k_pf = (ki + 2) << 6;
      ops_cp_async_16(sX_base + pf_off + off_s0, px0 ? (X + (long)gm0 * K + k_pf + c0) : X, px0);
      ops_cp_async_16(sX_base + pf_off + off_s1, px1 ? (X + (long)gm1 * K + k_pf + c1) : X, px1);
      ops_cp_async_16(sW_base + pf_off + off_s0, pw0 ? (W + (long)gn0 * K + k_pf + c0) : W, pw0);
      ops_cp_async_16(sW_base + pf_off + off_s1, pw1 ? (W + (long)gn1 * K + k_pf + c1) : W, pw1);
      ops_cp_async_commit();
      ops_cp_async_wait<2>();
    } else if (ki + 1 < n_k) {
      ops_cp_async_wait<1>();
    } else {
      ops_cp_async_wait<0>();
    }
    __syncthreads();

    const int8_t *curX = sX_base + cur_off, *curW = sW_base + cur_off;
    uint32_t af00[4], af01[4], af10[4], af11[4];
    ops_ldmatrix_x4(af00, curX + a_off00);
    ops_ldmatrix_x4(af10, curX + a_off10);
    ops_ldmatrix_x4(af01, curX + a_off01);
    ops_ldmatrix_x4(af11, curX + a_off11);

    #pragma unroll
    for (int np = 0; np < 4; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      ops_ldmatrix_x4(wb0, curW + ops_swiz64_b(b_row, (mat_id & 1)));
      ops_ldmatrix_x4(wb1, curW + ops_swiz64_b(b_row, 2 + (mat_id & 1)));
      ops_mma_s8(acc[0][nt0], af00, wb0[0], wb0[1]);
      ops_mma_s8(acc[1][nt0], af10, wb0[0], wb0[1]);
      ops_mma_s8(acc[0][nt1], af00, wb0[2], wb0[3]);
      ops_mma_s8(acc[1][nt1], af10, wb0[2], wb0[3]);
      ops_mma_s8(acc[0][nt0], af01, wb1[0], wb1[1]);
      ops_mma_s8(acc[1][nt0], af11, wb1[0], wb1[1]);
      ops_mma_s8(acc[0][nt1], af01, wb1[2], wb1[3]);
      ops_mma_s8(acc[1][nt1], af11, wb1[2], wb1[3]);
    }
    __syncthreads();
    cur_off = (cur_off == 2 * STAGE_SZ) ? 0 : (cur_off + STAGE_SZ);
    pf_off  = (pf_off  == 2 * STAGE_SZ) ? 0 : (pf_off  + STAGE_SZ);
  }

  float sx[4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int h8 = 0; h8 < 2; h8++) {
      int r = m0 + wm + mi * 16 + g + 8 * h8;
      sx[mi * 2 + h8] = (r < M) ? x_sc[r] : 0.0f;
    }

  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float w0 = w_sc[col], w1 = col1_ok ? w_sc[col + 1] : 0.0f;
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const float xs = sx[mi * 2 + h8];
        const float v0 = (float)acc[mi][ni][2 * h8 + 0] * (xs * w0) + b0;
        const float v1 = (float)acc[mi][ni][2 * h8 + 1] * (xs * w1) + b1;
        const long off = (long)r * N + col;
        if (col1_ok && ((N & 1) == 0)) {
          if (Y_f32)  *(float2 *)(Y_f32 + off) = make_float2(v0, v1);
          if (Y_bf16) *(uint32_t *)(Y_bf16 + off) = ops_pack_bf16x2(v0, v1);
        } else {
          if (Y_f32) { Y_f32[off] = v0; if (col1_ok) Y_f32[off + 1] = v1; }
          if (Y_bf16) { Y_bf16[off] = ops_f32_to_bf16(v0); if (col1_ok) Y_bf16[off + 1] = ops_f32_to_bf16(v1); }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128, 4) k_ops_gemm_w8a8_64(
    const int8_t *__restrict__ X, const float *__restrict__ x_sc,
    const int8_t *__restrict__ W, const float *__restrict__ w_sc,
    const float *__restrict__ bias, float *__restrict__ Y_f32, uint16_t *__restrict__ Y_bf16,
    int M, int N, int K) {
  constexpr int BM = 64, BN = 64, BK = 64;
  __shared__ __align__(16) int8_t sX[2][BM * BK];
  __shared__ __align__(16) int8_t sW[2][BN * BK];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  int32_t acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  const int r0 = tid >> 2, c0_16 = tid & 3, c0 = c0_16 * 16;
  const int r1 = (tid + 128) >> 2, c1_16 = (tid + 128) & 3, c1 = c1_16 * 16;
  const int off_s0 = ops_swiz64_b(r0, c0_16), off_s1 = ops_swiz64_b(r1, c1_16);
  const int gm0 = m0 + r0, gm1 = m0 + r1, gn0 = n0 + r0, gn1 = n0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M), pw0 = (gn0 < N), pw1 = (gn1 < N);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m, a_r1 = a_r0 + 16;
  const int a_off00 = ops_swiz64_b(a_r0, (mat_id >> 1));
  const int a_off01 = ops_swiz64_b(a_r0, 2 + (mat_id >> 1));
  const int a_off10 = ops_swiz64_b(a_r1, (mat_id >> 1));
  const int a_off11 = ops_swiz64_b(a_r1, 2 + (mat_id >> 1));

  ops_cp_async_16(sX[0] + off_s0, px0 ? (X + (long)gm0 * K + c0) : X, px0);
  ops_cp_async_16(sX[0] + off_s1, px1 ? (X + (long)gm1 * K + c1) : X, px1);
  ops_cp_async_16(sW[0] + off_s0, pw0 ? (W + (long)gn0 * K + c0) : W, pw0);
  ops_cp_async_16(sW[0] + off_s1, pw1 ? (W + (long)gn1 * K + c1) : W, pw1);
  ops_cp_async_commit();

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK, has_next = (k_next < K), nxt = cur ^ 1;
    if (has_next) {
      ops_cp_async_16(sX[nxt] + off_s0, px0 ? (X + (long)gm0 * K + k_next + c0) : X, px0);
      ops_cp_async_16(sX[nxt] + off_s1, px1 ? (X + (long)gm1 * K + k_next + c1) : X, px1);
      ops_cp_async_16(sW[nxt] + off_s0, pw0 ? (W + (long)gn0 * K + k_next + c0) : W, pw0);
      ops_cp_async_16(sW[nxt] + off_s1, pw1 ? (W + (long)gn1 * K + k_next + c1) : W, pw1);
      ops_cp_async_commit();
      ops_cp_async_wait<1>();
    } else {
      ops_cp_async_wait<0>();
    }
    __syncthreads();

    const int8_t *curX = sX[cur], *curW = sW[cur];
    uint32_t af00[4], af01[4], af10[4], af11[4];
    ops_ldmatrix_x4(af00, curX + a_off00); ops_ldmatrix_x4(af10, curX + a_off10);
    ops_ldmatrix_x4(af01, curX + a_off01); ops_ldmatrix_x4(af11, curX + a_off11);
    #pragma unroll
    for (int np = 0; np < 2; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wb0[4], wb1[4];
      ops_ldmatrix_x4(wb0, curW + ops_swiz64_b(b_row, (mat_id & 1)));
      ops_ldmatrix_x4(wb1, curW + ops_swiz64_b(b_row, 2 + (mat_id & 1)));
      ops_mma_s8(acc[0][nt0], af00, wb0[0], wb0[1]); ops_mma_s8(acc[1][nt0], af10, wb0[0], wb0[1]);
      ops_mma_s8(acc[0][nt1], af00, wb0[2], wb0[3]); ops_mma_s8(acc[1][nt1], af10, wb0[2], wb0[3]);
      ops_mma_s8(acc[0][nt0], af01, wb1[0], wb1[1]); ops_mma_s8(acc[1][nt0], af11, wb1[0], wb1[1]);
      ops_mma_s8(acc[0][nt1], af01, wb1[2], wb1[3]); ops_mma_s8(acc[1][nt1], af11, wb1[2], wb1[3]);
    }
    __syncthreads();
    cur = nxt;
  }

  #pragma unroll
  for (int ni = 0; ni < 4; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float w0 = w_sc[col], w1 = col1_ok ? w_sc[col + 1] : 0.0f;
    const float b0 = bias ? bias[col] : 0.0f;
    const float b1 = (bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const float xs = x_sc[r];
        const float v0 = (float)acc[mi][ni][2 * h8 + 0] * (xs * w0) + b0;
        const float v1 = (float)acc[mi][ni][2 * h8 + 1] * (xs * w1) + b1;
        const long off = (long)r * N + col;
        if (Y_f32)  { Y_f32[off] = v0; if (col1_ok) Y_f32[off + 1] = v1; }
        if (Y_bf16) { Y_bf16[off] = ops_f32_to_bf16(v0); if (col1_ok) Y_bf16[off + 1] = ops_f32_to_bf16(v1); }
      }
  }
}

extern "C" int ec_ops_quantize_bf16_i8_row(
    const uint16_t *src_bf16, int8_t *dst_i8, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  if (!src_bf16 || !dst_i8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 3) != 0) return -1;
  k_ops_quantize_bf16_i8_row<<<rows, 256, 0, stream>>>(src_bf16, dst_i8, dst_sc, rows, cols);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_f32_to_i8_row(
    const float *src_f32, int8_t *dst_i8, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  if (!src_f32 || !dst_i8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 3) != 0) return -1;
  k_ops_f32_to_i8_row<<<rows, 256, 0, stream>>>(src_f32, dst_i8, dst_sc, rows, cols);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_rmsnorm_adaln_i8_row(
    const float *x, const float *w, const float *scale, const float *shift,
    int8_t *dst_i8, float *dst_sc, int rows, int dim, float eps, cudaStream_t stream) {
  if (!x || !dst_i8 || !dst_sc || rows <= 0 || dim <= 0 || (dim & 3) != 0) return -1;
  k_ops_rmsnorm_adaln_i8_row<<<rows, 256, 0, stream>>>(x, w, scale, shift, dst_i8, dst_sc, rows, dim, eps);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_layernorm_adaln_i8_row(
    const float *x, const float *w, const float *b, const float *scale, const float *shift,
    int8_t *dst_i8, float *dst_sc, int rows, int dim, float eps, cudaStream_t stream) {
  if (!x || !dst_i8 || !dst_sc || rows <= 0 || dim <= 0 || (dim & 3) != 0) return -1;
  k_ops_layernorm_adaln_i8_row<<<rows, 256, 0, stream>>>(x, w, b, scale, shift, dst_i8, dst_sc, rows, dim, eps);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_gemm_w8a8(
    const int8_t *X_i8, const float *x_sc, const int8_t *W_i8, const float *w_sc,
    const float *bias, float *Y_f32, uint16_t *Y_bf16, int M, int N, int K, cudaStream_t stream) {
  if (!X_i8 || !x_sc || !W_i8 || !w_sc || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
  static int s_w8_smem_set = 0;
  constexpr size_t W8_SMEM = 3 * (128 * 64 + 128 * 64);
  if (!s_w8_smem_set) {
    cudaFuncSetAttribute(k_ops_gemm_w8a8_128, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)W8_SMEM);
    cudaFuncSetAttribute(k_ops_gemm_w8a8_128, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    s_w8_smem_set = 1;
  }
  const bool aligned = ((((uintptr_t)X_i8 | (uintptr_t)W_i8) & 15u) == 0);
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  if (aligned && M >= 64 && N >= 64 && tiles128 >= 24) {
    dim3 grd((N + 127) / 128, (M + 127) / 128);
    k_ops_gemm_w8a8_128<<<grd, 256, W8_SMEM, stream>>>(X_i8, x_sc, W_i8, w_sc, bias, Y_f32, Y_bf16, M, N, K);
  } else {
    dim3 grd((N + 63) / 64, (M + 63) / 64);
    k_ops_gemm_w8a8_64<<<grd, 128, 0, stream>>>(X_i8, x_sc, W_i8, w_sc, bias, Y_f32, Y_bf16, M, N, K);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 9. Shared NHWC AutoencoderKL VAE & RF-SDE Primitives (FLUX.2 + Z-Image)
// ===========================================================================
__global__ void __launch_bounds__(256) k_ops_nhwc_gn_stats(
    const float *__restrict__ x_nhwc, float *__restrict__ stats64, int M, int C) {
  const int grp = blockIdx.x, gc = C >> 5, gc4 = gc >> 2;
  const int shift = (gc4 == 4) ? 2 : ((gc4 == 2) ? 1 : 0), mask = gc4 - 1, c0 = grp * gc;
  double s1 = 0.0, s2 = 0.0;
  const long total_work = (long)M * gc4, stride = (long)gridDim.y * blockDim.x;
  for (long i = (long)blockIdx.y * blockDim.x + threadIdx.x; i < total_work; i += stride) {
    const int m = (int)(i >> shift), dc4 = (int)(i & mask);
    const float4 v = *(const float4 *)(x_nhwc + (long)m * C + c0 + (dc4 << 2));
    s1 += (double)v.x + (double)v.y + (double)v.z + (double)v.w;
    s2 += (double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z + (double)v.w * v.w;
  }
  for (int o = 16; o > 0; o >>= 1) { s1 += __shfl_xor_sync(0xffffffffu, s1, o); s2 += __shfl_xor_sync(0xffffffffu, s2, o); }
  __shared__ double sm1[8], sm2[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { sm1[warp] = s1; sm2[warp] = s2; }
  __syncthreads();
  if (warp == 0) {
    double a = (lane < 8) ? sm1[lane] : 0.0, b = (lane < 8) ? sm2[lane] : 0.0;
    for (int o = 16; o > 0; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
    if (lane == 0) { atomicAdd(&stats64[grp], (float)a); atomicAdd(&stats64[32 + grp], (float)b); }
  }
}

__global__ void __launch_bounds__(256) k_ops_nhwc_gn_apply_bf16(
    const float *__restrict__ x_nhwc, const float *__restrict__ stats64,
    const float *__restrict__ gamma, const float *__restrict__ beta,
    uint16_t *__restrict__ y_bf16, int M, int C, float eps, int apply_silu) {
  const float inv_n = 1.0f / ((float)M * (float)(C >> 5));
  __shared__ float s_mean[32], s_rstd[32];
  if (threadIdx.x < 32) {
    const int g = threadIdx.x;
    const float mn = stats64[g] * inv_n;
    s_mean[g] = mn;
    s_rstd[g] = rsqrtf(fmaxf(0.0f, stats64[32 + g] * inv_n - mn * mn) + eps);
  }
  __syncthreads();
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (((long)M * C) >> 2)) return;
  const long off = idx << 2;
  const int c0 = (int)(off & (C - 1)), g0 = c0 >> ((C == 512) ? 4 : ((C == 256) ? 3 : 2));
  const float mn = s_mean[g0], rs = s_rstd[g0];
  const float4 xv = *(const float4 *)(x_nhwc + off), gv = *(const float4 *)(gamma + c0), bv = *(const float4 *)(beta + c0);
  float v0 = (xv.x - mn) * rs * gv.x + bv.x, v1 = (xv.y - mn) * rs * gv.y + bv.y;
  float v2 = (xv.z - mn) * rs * gv.z + bv.z, v3 = (xv.w - mn) * rs * gv.w + bv.w;
  if (apply_silu) {
    v0 = v0 / (1.0f + expf(-v0)); v1 = v1 / (1.0f + expf(-v1));
    v2 = v2 / (1.0f + expf(-v2)); v3 = v3 / (1.0f + expf(-v3));
  }
  __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1), b1 = __floats2bfloat162_rn(v2, v3);
  uint2 out; memcpy(&out.x, &b0, 4); memcpy(&out.y, &b1, 4);
  *(uint2 *)(y_bf16 + off) = out;
}

__global__ void __launch_bounds__(256) k_ops_upsample2x_nhwc_bf16(
    const float *__restrict__ x_nhwc, uint16_t *__restrict__ y_bf16, int H, int W, int C) {
  const int H2 = H * 2, W2 = W * 2;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (((long)H2 * W2 * C) >> 1)) return;
  const long off = idx << 1;
  const int c0 = (int)(off & (C - 1)), pix = (int)(off / C), y2 = pix / W2, x2 = pix - y2 * W2;
  const float2 xv = *(const float2 *)(x_nhwc + ((long)((y2 >> 1) * W + (x2 >> 1)) * C + c0));
  __nv_bfloat162 b2 = __floats2bfloat162_rn(xv.x, xv.y);
  *(uint32_t *)(y_bf16 + off) = *(const uint32_t *)&b2;
}

__global__ void __launch_bounds__(256) k_ops_vae_conv_out_rgb8_nhwc(
    const uint16_t *__restrict__ X_nhwc, const uint16_t *__restrict__ W_ohwi, const float *__restrict__ bias,
    uint8_t *__restrict__ out_rgb, int H, int W) {
  __shared__ float sW[3][9 * 128];
  for (int i = threadIdx.x; i < 3 * 9 * 128; i += 256)
    sW[i / (9 * 128)][i % (9 * 128)] = ops_bf16_to_f32(W_ohwi[i]);
  __syncthreads();
  const int pix = (blockIdx.x * 16) + (threadIdx.x >> 4);
  if (pix >= H * W) return;
  const int sub = threadIdx.x & 15, oy = pix / W, ox = pix - oy * W, ci0 = sub * 8;
  float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
  #pragma unroll
  for (int tap = 0; tap < 9; tap++) {
    const int iy = oy + (tap / 3) - 1, ix = ox + (tap % 3) - 1;
    if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W) {
      const uint4 xv = *(const uint4 *)(X_nhwc + ((long)(iy * W + ix) * 128 + ci0));
      const uint16_t *xb = (const uint16_t *)&xv;
      const int woff = tap * 128 + ci0;
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        const float xf = ops_bf16_to_f32(xb[j]);
        r_acc = fmaf(xf, sW[0][woff + j], r_acc);
        g_acc = fmaf(xf, sW[1][woff + j], g_acc);
        b_acc = fmaf(xf, sW[2][woff + j], b_acc);
      }
    }
  }
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    r_acc += __shfl_xor_sync(0xffffffffu, r_acc, o);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, o);
    b_acc += __shfl_xor_sync(0xffffffffu, b_acc, o);
  }
  if (sub == 0) {
    auto to_u8 = [](float v) -> uint8_t {
      float c = (v * 0.5f + 0.5f) * 255.0f + 0.5f;
      return (uint8_t)(c < 0.0f ? 0.0f : (c > 255.0f ? 255.0f : c));
    };
    out_rgb[(long)pix * 3 + 0] = to_u8(r_acc + (bias ? bias[0] : 0.0f));
    out_rgb[(long)pix * 3 + 1] = to_u8(g_acc + (bias ? bias[1] : 0.0f));
    out_rgb[(long)pix * 3 + 2] = to_u8(b_acc + (bias ? bias[2] : 0.0f));
  }
}

__global__ void k_ops_rf_sde_step(
    float *__restrict__ xt, const float *__restrict__ vt, long n,
    float sigma, float sigma_next, float c_keep, float gamma, uint32_t eta_seed) {
  long pair = (long)blockIdx.x * blockDim.x + threadIdx.x, i0 = pair * 2;
  if (i0 >= n) return;
  uint64_t z0 = ((uint64_t)eta_seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)pair * 0xBF58476D1CE4E5B9ULL) ^ 0xD1AE5701ULL;
  z0 = (z0 ^ (z0 >> 30)) * 0xBF58476D1CE4E5B9ULL; z0 = (z0 ^ (z0 >> 27)) * 0x94D049BB133111EBULL; z0 ^= (z0 >> 31);
  uint64_t z1 = z0 + 0x9E3779B97F4A7C15ULL;
  z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9ULL; z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBULL; z1 ^= (z1 >> 31);
  float u1 = ((float)(z0 >> 40) + 0.5f) * (1.0f / 16777216.0f), u2 = ((float)(z1 >> 40) + 0.5f) * (1.0f / 16777216.0f);
  float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))), ang = 6.283185307179586f * u2;
  float eta0 = r * cosf(ang), eta1 = r * sinf(ang);
  float one_m_s = 1.0f - sigma, one_m_sn = 1.0f - sigma_next;
  { float x = xt[i0], v = vt[i0]; xt[i0] = one_m_sn * (x - sigma * v) + sigma_next * (c_keep * (x + one_m_s * v) + gamma * eta0); }
  if (i0 + 1 < n) { float x = xt[i0 + 1], v = vt[i0 + 1]; xt[i0 + 1] = one_m_sn * (x - sigma * v) + sigma_next * (c_keep * (x + one_m_s * v) + gamma * eta1); }
}

extern "C" int ec_ops_nhwc_gn_silu_bf16(
    const float *x_nhwc, float *stats64_d, const float *gamma, const float *beta,
    uint16_t *y_bf16, int M, int C, float eps, int apply_silu, cudaStream_t stream) {
  cudaMemsetAsync(stats64_d, 0, 64 * sizeof(float), stream);
  int y_blocks = (M * (C >> 7) + 1023) / 1024;
  if (y_blocks < 4) y_blocks = 4; else if (y_blocks > 64) y_blocks = 64;
  k_ops_nhwc_gn_stats<<<dim3(32, y_blocks), 256, 0, stream>>>(x_nhwc, stats64_d, M, C);
  k_ops_nhwc_gn_apply_bf16<<<(int)((((long)M * C) >> 2) + 255) / 256, 256, 0, stream>>>(x_nhwc, stats64_d, gamma, beta, y_bf16, M, C, eps, apply_silu);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_upsample2x_nhwc_bf16(
    const float *x_nhwc, uint16_t *y_bf16, int H, int W, int C, cudaStream_t stream) {
  long n_pairs = ((long)H * 2 * W * 2 * C) >> 1;
  k_ops_upsample2x_nhwc_bf16<<<(int)((n_pairs + 255) / 256), 256, 0, stream>>>(x_nhwc, y_bf16, H, W, C);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_vae_conv_out_rgb8_nhwc(
    const uint16_t *X_nhwc, const uint16_t *W_ohwi, const float *bias,
    uint8_t *out_rgb, int H, int W, cudaStream_t stream) {
  k_ops_vae_conv_out_rgb8_nhwc<<<(H * W + 15) / 16, 256, 0, stream>>>(X_nhwc, W_ohwi, bias, out_rgb, H, W);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_ops_rf_sde_step(
    float *xt, const float *vt, long n,
    float sigma, float sigma_next, float c_keep, float gamma, uint32_t eta_seed, cudaStream_t stream) {
  long n_pairs = (n + 1) / 2;
  k_ops_rf_sde_step<<<(int)((n_pairs + 255) / 256), 256, 0, stream>>>(xt, vt, n, sigma, sigma_next, c_keep, gamma, eta_seed);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 10. Shared Elementwise Tensor, Activation & DINOv3 2D RoPE Kernels
// ===========================================================================
__global__ void k_ops_f32_to_bf16(const float *__restrict__ src, uint16_t *__restrict__ dst, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = ops_f32_to_bf16(src[i]);
}
__global__ void k_ops_bf16_to_f32(const uint16_t *__restrict__ src, float *__restrict__ dst, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = ops_bf16_to_f32(src[i]);
}
__global__ void k_ops_add_inplace(float *__restrict__ dst, const float *__restrict__ src, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}
__global__ void k_ops_add_scaled_vec(
    float *__restrict__ dst, const float *__restrict__ src, const float *__restrict__ scale, int rows, int dim) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (long)rows * dim) dst[i] += src[i] * scale[i % dim];
}
__global__ void k_ops_add_vec(const float *__restrict__ a, const float *__restrict__ b, float *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}
__global__ void k_ops_silu_mul_bf16(
    const float *__restrict__ gate, const float *__restrict__ up, uint16_t *__restrict__ out, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = ops_f32_to_bf16(ec_ptx_silu(gate[i]) * up[i]);
}
__global__ void k_ops_gelu_tanh_bf16(const float *__restrict__ src, uint16_t *__restrict__ dst, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = ops_f32_to_bf16(ec_ptx_gelu_tanh(src[i]));
}
__global__ void k_ops_gelu_erf_bf16(const float *__restrict__ src, uint16_t *__restrict__ dst, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = ops_f32_to_bf16(ec_ptx_gelu_erf(src[i]));
}

// Unified DINOv3 2D RoPE unpack (D=64): supports interleaved [N,3,H,64] or split [N,H,64] -> [H,N_pad,64] BF16
__global__ void k_ops_dino_qkv_rope_bf16(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in, int interleaved,
    uint16_t *__restrict__ Q, uint16_t *__restrict__ K, uint16_t *__restrict__ V,
    int N, int N_pad, int H, int n_prefix, int grid_hw) {
  int idx = (int)(((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  int lane = threadIdx.x & 31;
  if (idx >= N * H) return;
  int tok = idx / H, h = idx % H;
  const float *qs, *ks, *vs;
  if (interleaved) {
    const float *base = q_in + (long)tok * (3 * H * 64);
    qs = base + h * 64;
    ks = base + (H + h) * 64;
    vs = base + (2 * H + h) * 64;
  } else {
    long off = ((long)tok * H + h) * 64;
    qs = q_in + off; ks = k_in + off; vs = v_in + off;
  }
  long ooff = ((long)h * N_pad + tok) * 64;
  uint16_t *qo = Q + ooff, *ko = K + ooff, *vo = V + ooff;
  float q0 = qs[lane], q1 = qs[lane + 32], k0 = ks[lane], k1 = ks[lane + 32];
  if (tok >= n_prefix) {
    int p = tok - n_prefix;
    float cy = 2.0f * (((float)(p / grid_hw) + 0.5f) / (float)grid_hw) - 1.0f;
    float cx = 2.0f * (((float)(p % grid_hw) + 0.5f) / (float)grid_hw) - 1.0f;
    float coord = (lane < 16) ? cy : cx;
    double ang = 6.28318530717958647692 * (double)coord / pow(100.0, (double)(4 * (lane & 15)) / 64.0);
    float cs = (float)cos(ang), sn = (float)sin(ang);
    qo[lane] = ops_f32_to_bf16(q0 * cs - q1 * sn); qo[lane + 32] = ops_f32_to_bf16(q1 * cs + q0 * sn);
    ko[lane] = ops_f32_to_bf16(k0 * cs - k1 * sn); ko[lane + 32] = ops_f32_to_bf16(k1 * cs + k0 * sn);
  } else {
    qo[lane] = ops_f32_to_bf16(q0); qo[lane + 32] = ops_f32_to_bf16(q1);
    ko[lane] = ops_f32_to_bf16(k0); ko[lane + 32] = ops_f32_to_bf16(k1);
  }
  vo[lane] = ops_f32_to_bf16(vs[lane]); vo[lane + 32] = ops_f32_to_bf16(vs[lane + 32]);
}

extern "C" int ec_ops_f32_to_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream) {
  if (!src || !dst || n <= 0) return -1;
  k_ops_f32_to_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_bf16_to_f32(const uint16_t *src, float *dst, long n, cudaStream_t stream) {
  if (!src || !dst || n <= 0) return -1;
  k_ops_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_add_inplace(float *dst, const float *src, long n, cudaStream_t stream) {
  if (!dst || !src || n <= 0) return -1;
  k_ops_add_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_add_scaled_vec(float *dst, const float *src, const float *scale, int rows, int dim, cudaStream_t stream) {
  long tot = (long)rows * dim;
  if (!dst || !src || !scale || tot <= 0) return -1;
  k_ops_add_scaled_vec<<<(int)((tot + 255) / 256), 256, 0, stream>>>(dst, src, scale, rows, dim);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_add_vec(const float *a, const float *b, float *out, int n, cudaStream_t stream) {
  if (!a || !b || !out || n <= 0) return -1;
  k_ops_add_vec<<<(n + 255) / 256, 256, 0, stream>>>(a, b, out, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_silu_mul_bf16(const float *gate, const float *up, uint16_t *out, long n, cudaStream_t stream) {
  if (!gate || !up || !out || n <= 0) return -1;
  k_ops_silu_mul_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(gate, up, out, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_gelu_tanh_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream) {
  if (!src || !dst || n <= 0) return -1;
  k_ops_gelu_tanh_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_gelu_erf_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream) {
  if (!src || !dst || n <= 0) return -1;
  k_ops_gelu_erf_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int ec_ops_dino_qkv_rope_bf16(
    const float *q_in, const float *k_in, const float *v_in, int interleaved,
    uint16_t *Q, uint16_t *K, uint16_t *V,
    int N, int N_pad, int H, int n_prefix, int grid_hw, cudaStream_t stream) {
  if (!q_in || !Q || !K || !V || N <= 0 || H <= 0 || grid_hw <= 0) return -1;
  int nw = N * H;
  k_ops_dino_qkv_rope_bf16<<<(nw + 7) / 8, 256, 0, stream>>>(
      q_in, k_in, v_in, interleaved, Q, K, V, N, N_pad, H, n_prefix, grid_hw);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
