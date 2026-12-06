// ec_kernels.cu — 100% Native Eureka Creative CUDA Kernels
// Zero cuBLAS, zero ggml, zero external ML libraries.
// Built on pure PTX Tensor Cores (m16n8k16 FP16 + m16n8k32 INT8) in the exact idiom of
// vision/vitc.cu and tools/pf27/pfmm.cuh.

#include "ec_kernels.cuh"
#include "ec_ops.h"
#include "ec_ptx_common.cuh"
#include <float.h>
#include <math.h>
#include <stdio.h>

#define ec_silu         ec_ptx_silu
#define ec_gelu_tanh    ec_ptx_gelu_tanh
#define warp_reduce_sum ec_warp_sum_f
#define warp_reduce_max ec_warp_max_f

// ===========================================================================
// 1. Fused adaLN-Zero & Gated Residual
// ===========================================================================

__global__ void k_adaln_zero(
    const float *__restrict__ x, const float *__restrict__ norm_w,
    const float *__restrict__ shift, const float *__restrict__ scale,
    float *__restrict__ y, __half *__restrict__ y_f16,
    int dim, float eps, int norm_mode) {
  __shared__ float red[32];
  const long row = blockIdx.x;
  const float *xr = x + row * dim;
  const int tid = threadIdx.x;
  const int nwarps = blockDim.x >> 5;

  float mean = 0.0f;
  if (norm_mode == 0) {
    float s = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) s += xr[i];
    s = warp_reduce_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    float bs = (tid < nwarps) ? red[tid] : 0.0f;
    if (tid < 32) bs = warp_reduce_sum(bs);
    if (tid == 0) red[0] = bs / (float)dim;
    __syncthreads();
    mean = red[0];
  }

  float v = 0.0f;
  for (int i = tid; i < dim; i += blockDim.x) {
    float d = xr[i] - mean;
    v += d * d;
  }
  v = warp_reduce_sum(v);
  if ((tid & 31) == 0) red[tid >> 5] = v;
  __syncthreads();
  float bv = (tid < nwarps) ? red[tid] : 0.0f;
  if (tid < 32) bv = warp_reduce_sum(bv);
  if (tid == 0) red[0] = rsqrtf(bv / (float)dim + eps);
  __syncthreads();
  const float inv = red[0];

  float *yr = y + row * dim;
  __half *yh = y_f16 ? (y_f16 + row * dim) : nullptr;
  for (int i = tid; i < dim; i += blockDim.x) {
    float nrm = (xr[i] - mean) * inv;
    if (norm_mode == 2 && norm_w) nrm *= norm_w[i];
    const float sc = scale ? (1.0f + scale[i]) : 1.0f;
    const float sh = shift ? shift[i] : 0.0f;
    const float out = nrm * sc + sh;
    yr[i] = out;
    if (yh) yh[i] = __float2half_rn(out);
  }
}

extern "C" int ec_launch_adaln_zero(
    const float *x, const float *norm_w,
    const float *shift, const float *scale,
    float *y, __half *y_f16,
    int n_rows, int dim, float eps, int norm_mode,
    cudaStream_t stream) {
  if (n_rows <= 0 || dim <= 0) return -1;
  int threads = 256;
  if (dim >= 2048) threads = 512;
  k_adaln_zero<<<n_rows, threads, 0, stream>>>(x, norm_w, shift, scale, y, y_f16, dim, eps, norm_mode);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_gated_res(
    float *__restrict__ x, const float *__restrict__ h, const float *__restrict__ gate,
    long total, int dim) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  x[i] = x[i] + gate[i % dim] * h[i];
}

extern "C" int ec_launch_gated_res(
    float *x, const float *h, const float *gate,
    int n_rows, int dim, cudaStream_t stream) {
  const long total = (long)n_rows * dim;
  if (total <= 0) return -1;
  const int blk = 256;
  const int grd = (int)((total + blk - 1) / blk);
  k_gated_res<<<grd, blk, 0, stream>>>(x, h, gate, total, dim);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 2. Generalized N-D RoPE (1D Audio, 2D Image, 3D Video/O-Voxel) + Optional QK-RMSNorm
// ===========================================================================

__global__ void k_rope_nd(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const int32_t *__restrict__ coords,
    const float *__restrict__ qk_norm_w_q, const float *__restrict__ qk_norm_w_k,
    __half *__restrict__ q_out, __half *__restrict__ k_out, __half *__restrict__ v_out,
    int n_tokens, int n_pad, int n_heads, int head_dim,
    int ndims, int ax0, int ax1, int ax2, float theta_base, float eps) {
  // One warp handles one (token, head) pair for fast optional QK-RMSNorm + RoPE!
  const long pair_idx = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (pair_idx >= (long)n_tokens * n_heads) return;

  const int h = (int)(pair_idx % n_heads);
  const int tok = (int)(pair_idx / n_heads);
  const int E = n_heads * head_dim;
  const float *qs = q_in + (long)tok * E + h * head_dim;
  const float *ks = k_in + (long)tok * E + h * head_dim;
  const float *vs = v_in ? (v_in + (long)tok * E + h * head_dim) : nullptr;

  float inv_q = 1.0f, inv_k = 1.0f;
  if (qk_norm_w_q || qk_norm_w_k) {
    float sq = 0.0f, sk = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
      float qv = qs[d], kv = ks[d];
      sq += qv * qv;
      sk += kv * kv;
    }
    sq = warp_reduce_sum(sq);
    sk = warp_reduce_sum(sk);
    if (qk_norm_w_q) inv_q = rsqrtf(sq / (float)head_dim + eps);
    if (qk_norm_w_k) inv_k = rsqrtf(sk / (float)head_dim + eps);
  }

  const int32_t c0 = coords[(long)tok * ndims + 0];
  const int32_t c1 = (ndims >= 2) ? coords[(long)tok * ndims + 1] : 0;
  const int32_t c2 = (ndims >= 3) ? coords[(long)tok * ndims + 2] : 0;

  const int half_d = head_dim >> 1;
  const int p0 = ax0 >> 1;
  const int p1 = ax1 >> 1;
  const int p2 = ax2 >> 1;

  const long out_base = ((long)h * n_pad + tok) * head_dim;
  __half *qo = q_out + out_base;
  __half *ko = k_out + out_base;
  __half *vo = v_out ? (v_out + out_base) : nullptr;

  const float log2_theta = __log2f(fmaxf(theta_base, 1e-6f));
  // Interleaved pair convention (standard in FLUX / Wan / LTX / Qwen-Image / TRELLIS / ACE-Step):
  // pairs (2*p, 2*p+1) rotated by axis frequency.
  for (int p = lane; p < half_d; p += 32) {
    const int d0 = 2 * p, d1 = d0 + 1;
    float q0 = qs[d0] * inv_q * (qk_norm_w_q ? qk_norm_w_q[d0] : 1.0f);
    float q1 = qs[d1] * inv_q * (qk_norm_w_q ? qk_norm_w_q[d1] : 1.0f);
    float k0 = ks[d0] * inv_k * (qk_norm_w_k ? qk_norm_w_k[d0] : 1.0f);
    float k1 = ks[d1] * inv_k * (qk_norm_w_k ? qk_norm_w_k[d1] : 1.0f);

    float angle = 0.0f;
    if (p < p0 && p0 > 0) {
      angle = (float)c0 * exp2f(-2.0f * (float)p / (float)ax0 * log2_theta);
    } else if (ndims >= 2 && p < p0 + p1 && p1 > 0) {
      angle = (float)c1 * exp2f(-2.0f * (float)(p - p0) / (float)ax1 * log2_theta);
    } else if (ndims >= 3 && p < p0 + p1 + p2 && p2 > 0) {
      angle = (float)c2 * exp2f(-2.0f * (float)(p - p0 - p1) / (float)ax2 * log2_theta);
    }

    float sn, cs;
    __sincosf(angle, &sn, &cs);
    qo[d0] = __float2half_rn(q0 * cs - q1 * sn);
    qo[d1] = __float2half_rn(q0 * sn + q1 * cs);
    ko[d0] = __float2half_rn(k0 * cs - k1 * sn);
    ko[d1] = __float2half_rn(k0 * sn + k1 * cs);
    if (vo && vs) {
      vo[d0] = __float2half_rn(vs[d0]);
      vo[d1] = __float2half_rn(vs[d1]);
    }
  }
}

extern "C" int ec_launch_rope_nd(
    const float *q_in, const float *k_in, const float *v_in,
    const int32_t *coords,
    const float *qk_norm_w_q, const float *qk_norm_w_k,
    __half *q_out, __half *k_out, __half *v_out,
    int n_tokens, int n_pad, int n_heads, int head_dim,
    int ndims, const int32_t axis_dims[3], float theta_base, float eps,
    cudaStream_t stream) {
  if (n_tokens <= 0 || n_heads <= 0 || (head_dim & 1) || ndims < 1 || ndims > 3) return -1;
  const long pairs = (long)n_tokens * n_heads;
  const int warps_per_blk = 8; // 256 threads
  const int grd = (int)((pairs + warps_per_blk - 1) / warps_per_blk);
  k_rope_nd<<<grd, warps_per_blk * 32, 0, stream>>>(
      q_in, k_in, v_in, coords, qk_norm_w_q, qk_norm_w_k,
      q_out, k_out, v_out, n_tokens, n_pad, n_heads, head_dim,
      ndims, axis_dims[0], axis_dims[1], axis_dims[2], theta_base, eps);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 3. Shared-Memory Tiled Tensor-Core FP16 GEMM (mma.sync.aligned.m16n8k16)
//    Y[M, N] = X[M, K] @ W[N, K]^T + optional epilogue
// ===========================================================================
// Block: 128 threads (4 warps), 64x64 output tile, BK=32 staged in smem.
// Each warp computes 32x32 = 2x4 MMA tiles (m16n8k16). Zero cuBLAS!

__global__ void __launch_bounds__(128) k_gemm_f16(
    const __half *__restrict__ X, const __half *__restrict__ W,
    const float *__restrict__ bias, const float *__restrict__ res,
    float *__restrict__ Y, __half *__restrict__ Y_f16,
    int M, int N, int K, int epilogue) {
  constexpr int BM = 64, BN = 64, BK = 32, STRIDE = 40; // +8 pad avoids bank conflicts
  __shared__ __align__(16) __half sX[BM * STRIDE];
  __shared__ __align__(16) __half sW[BN * STRIDE];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int wm = (warp >> 1) * 32; // 0 or 32
  const int wn = (warp & 1) * 32;  // 0 or 32

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const bool fast_k = ((K & 7) == 0);

  for (int kb = 0; kb < K; kb += BK) {
    // Cooperative load 64x32 halfs = 256 uint4s -> 2 uint4s/thread
    if (fast_k && (kb + BK <= K)) {
      #pragma unroll
      for (int iter = 0; iter < 2; iter++) {
        const int idx = threadIdx.x + iter * 128; // 0..255
        const int r = idx >> 2;                   // 0..63
        const int c = (idx & 3) * 8;              // 0, 8, 16, 24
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
        sX[r * STRIDE + c] = (m0 + r < M && kb + c < K) ? X[(long)(m0 + r) * K + kb + c] : __float2half(0.0f);
        sW[r * STRIDE + c] = (n0 + r < N && kb + c < K) ? W[(long)(n0 + r) * K + kb + c] : __float2half(0.0f);
      }
    }
    __syncthreads();

    // 2 K-substeps of 16
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int ko = ks * 16;
      uint32_t a_frag[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        const __half *xr0 = sX + (wm + mi * 16 + g) * STRIDE + ko;
        const __half *xr8 = xr0 + 8 * STRIDE;
        a_frag[mi][0] = *(const uint32_t *)(xr0 + 2 * t);
        a_frag[mi][1] = *(const uint32_t *)(xr8 + 2 * t);
        a_frag[mi][2] = *(const uint32_t *)(xr0 + 8 + 2 * t);
        a_frag[mi][3] = *(const uint32_t *)(xr8 + 8 + 2 * t);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        const __half *wr = sW + (wn + ni * 8 + g) * STRIDE + ko;
        const uint32_t b0 = *(const uint32_t *)(wr + 2 * t);
        const uint32_t b1 = *(const uint32_t *)(wr + 8 + 2 * t);
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          ec_mma_f16(acc[mi][ni], a_frag[mi], b0, b1);
        }
      }
    }
    __syncthreads();
  }

  // Store with fused epilogue
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int r = m0 + wm + mi * 16 + g + 8 * (e >> 1);
        const int c = n0 + wn + ni * 8 + 2 * t + (e & 1);
        if (r < M && c < N) {
          float v = acc[mi][ni][e];
          if (epilogue >= 1 && bias) v += bias[c];
          if (epilogue == 2) v = ec_silu(v);
          else if (epilogue == 3) v = ec_gelu_tanh(v);
          else if (epilogue == 4 && res) v += res[(long)r * N + c];
          Y[(long)r * N + c] = v;
          if (Y_f16) Y_f16[(long)r * N + c] = __float2half_rn(v);
        }
      }
    }
  }
}

// High-throughput double-buffered cp.async BM=128xBN=128xBK=32 XOR-swizzled ldmatrix.x4 FP16 TC GEMM
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__global__ void __launch_bounds__(256) k_gemm_f16_128(
#else
__global__ void __launch_bounds__(256, 2) k_gemm_f16_128(
#endif
    const __half *__restrict__ X, const __half *__restrict__ W,
    const float *__restrict__ bias, const float *__restrict__ res,
    float *__restrict__ Y, __half *__restrict__ Y_f16,
    int M, int N, int K, int epilogue) {
  constexpr int BM = 128, BN = 128, BK = 32;
  __shared__ __align__(16) __half sX[2][BM * BK];
  __shared__ __align__(16) __half sW[2][BN * BK];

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

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const int r0 = tid >> 2, c0_8 = tid & 3, c0 = c0_8 * 8;
  const int r1 = (tid + 256) >> 2, c1_8 = (tid + 256) & 3, c1 = c1_8 * 8;
  const int off_s0 = ec_swiz32_h(r0, c0_8), off_s1 = ec_swiz32_h(r1, c1_8);
  const int gm0 = m0 + r0, gm1 = m0 + r1, gn0 = n0 + r0, gn1 = n0 + r1;
  const int px0 = (gm0 < M), px1 = (gm1 < M), pw0 = (gn0 < N), pw1 = (gn1 < N);

  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m;

  ec_cp_async_16(sX[0] + off_s0, px0 ? (X + (long)gm0 * K + c0) : X, px0);
  ec_cp_async_16(sX[0] + off_s1, px1 ? (X + (long)gm1 * K + c1) : X, px1);
  ec_cp_async_16(sW[0] + off_s0, pw0 ? (W + (long)gn0 * K + c0) : W, pw0);
  ec_cp_async_16(sW[0] + off_s1, pw1 ? (W + (long)gn1 * K + c1) : W, pw1);
  ec_cp_async_commit();

  int cur = 0;
  for (int kb = 0; kb < K; kb += BK) {
    const int k_next = kb + BK, has_next = (k_next < K), nxt = cur ^ 1;
    if (has_next) {
      ec_cp_async_16(sX[nxt] + off_s0, px0 ? (X + (long)gm0 * K + k_next + c0) : X, px0);
      ec_cp_async_16(sX[nxt] + off_s1, px1 ? (X + (long)gm1 * K + k_next + c1) : X, px1);
      ec_cp_async_16(sW[nxt] + off_s0, pw0 ? (W + (long)gn0 * K + k_next + c0) : W, pw0);
      ec_cp_async_16(sW[nxt] + off_s1, pw1 ? (W + (long)gn1 * K + k_next + c1) : W, pw1);
      ec_cp_async_commit();
      ec_cp_async_wait<1>();
    } else {
      ec_cp_async_wait<0>();
    }
    __syncthreads();

    const __half *curX = sX[cur], *curW = sW[cur];
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      uint32_t af0[4], af1[4];
      const int k_blk = ks * 2 + (mat_id >> 1);
      ec_ldmatrix_x4(af0, curX + ec_swiz32_h(a_r0,      k_blk));
      ec_ldmatrix_x4(af1, curX + ec_swiz32_h(a_r0 + 16, k_blk));
      #pragma unroll
      for (int np = 0; np < 4; np++) {
        const int nt0 = 2 * np, nt1 = nt0 + 1;
        const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
        uint32_t wb[4];
        ec_ldmatrix_x4(wb, curW + ec_swiz32_h(b_row, ks * 2 + (mat_id & 1)));
        ec_mma_f16(acc[0][nt0], af0, wb[0], wb[1]);
        ec_mma_f16(acc[1][nt0], af1, wb[0], wb[1]);
        ec_mma_f16(acc[0][nt1], af0, wb[2], wb[3]);
        ec_mma_f16(acc[1][nt1], af1, wb[2], wb[3]);
      }
    }
    __syncthreads();
    cur = nxt;
  }

  #pragma unroll
  for (int ni = 0; ni < 8; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float b0 = (epilogue >= 1 && bias) ? bias[col] : 0.0f;
    const float b1 = (epilogue >= 1 && bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const long off = (long)r * N + col;
        float v0 = acc[mi][ni][2 * h8 + 0] + b0;
        float v1 = acc[mi][ni][2 * h8 + 1] + b1;
        if (epilogue == 2) { v0 = ec_silu(v0); v1 = ec_silu(v1); }
        else if (epilogue == 3) { v0 = ec_gelu_tanh(v0); v1 = ec_gelu_tanh(v1); }
        else if (epilogue == 4 && res) { v0 += res[off]; if (col1_ok) v1 += res[off + 1]; }
        if (col1_ok && ((N & 1) == 0)) {
          *(float2 *)(Y + off) = make_float2(v0, v1);
          if (Y_f16) *(__half2 *)(Y_f16 + off) = __floats2half2_rn(v0, v1);
        } else {
          Y[off] = v0; if (col1_ok) Y[off + 1] = v1;
          if (Y_f16) { Y_f16[off] = __float2half_rn(v0); if (col1_ok) Y_f16[off + 1] = __float2half_rn(v1); }
        }
      }
    }
  }
}

extern "C" int ec_launch_gemm_f16(
    const __half *X, const __half *W, const float *bias, const float *res,
    float *Y, __half *Y_f16,
    int M, int N, int K, int epilogue,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return -1;
  const bool aligned = ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0);
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  if (aligned && (K & 31) == 0 && M >= 64 && N >= 64 && tiles128 >= 24) {
    dim3 grd((N + 127) / 128, (M + 127) / 128);
    k_gemm_f16_128<<<grd, 256, 0, stream>>>(X, W, bias, res, Y, Y_f16, M, N, K, epilogue);
  } else {
    dim3 grd((N + 63) / 64, (M + 63) / 64);
    k_gemm_f16<<<grd, 128, 0, stream>>>(X, W, bias, res, Y, Y_f16, M, N, K, epilogue);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_lora_b_accum(
    const __half *__restrict__ H, const __half *__restrict__ B,
    float *__restrict__ Y, int M, int N, int R, float scale) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)M * N) return;
  const int r = (int)(idx / N);
  const int c = (int)(idx % N);
  const __half *hr = H + (long)r * R;
  const __half *br = B + (long)c * R;
  float s = 0.0f;
  for (int k = 0; k < R; k++) s += __half2float(hr[k]) * __half2float(br[k]);
  Y[idx] += scale * s;
}

// Hot-fused LoRA: Y[M, N] += scale * ((X[M, K] @ A[R, K]^T) @ B[N, R]^T)
extern "C" int ec_launch_lora_add(
    const __half *X, const ec_lora_t *lora,
    float *tmp_f32, __half *tmp_f16, float *Y,
    int M, int N, int K, cudaStream_t stream) {
  if (!lora || lora->rank <= 0) return 0;
  const int R = lora->rank;
  if (ec_launch_gemm_f16(X, (const __half *)lora->A_d, nullptr, nullptr, tmp_f32, tmp_f16, M, R, K, 0, stream))
    return -1;
  const long total = (long)M * N;
  const int blk = 256;
  const int grd = (int)((total + blk - 1) / blk);
  k_lora_b_accum<<<grd, blk, 0, stream>>>(tmp_f16, (const __half *)lora->B_d, Y, M, N, R, lora->scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 3B. Native INT8 W8A8 Tensor-Core GEMM (PTX m16n8k32 s8 -> s32) — 100+ TOPS Zero cuBLAS
// ===========================================================================
// Block: 128 threads (4 warps), 64x64 output tile, BK=64 staged in smem (2 k32 steps/load).
__global__ void __launch_bounds__(128) k_gemm_i8(
    const int8_t *__restrict__ X, const float *__restrict__ x_sc,
    const int8_t *__restrict__ W, const float *__restrict__ w_sc,
    const float *__restrict__ bias, float *__restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = 64, BN = 64, BK = 64, STRIDE = 80; // +16B pad avoids smem bank conflicts
  __shared__ __align__(16) int8_t sX[BM * STRIDE];
  __shared__ __align__(16) int8_t sW[BN * STRIDE];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int wm = (warp >> 1) * 32;
  const int wn = (warp & 1) * 32;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;

  int32_t acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  const bool fast_k = ((K & 15) == 0);
  for (int kb = 0; kb < K; kb += BK) {
    if (fast_k && (kb + BK <= K)) {
      // 64 rows x 64 bytes = 256 uint4s -> 2 uint4 loads/thread
      #pragma unroll
      for (int iter = 0; iter < 2; iter++) {
        const int idx = threadIdx.x + iter * 128;
        const int r = idx >> 2;
        const int c = (idx & 3) * 16;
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
      const int ko = ks * 32;
      uint32_t a_frag[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {
        const int8_t *xr0 = sX + (wm + mi * 16 + g) * STRIDE + ko;
        const int8_t *xr8 = xr0 + 8 * STRIDE;
        a_frag[mi][0] = *(const uint32_t *)(xr0 + 4 * t);
        a_frag[mi][1] = *(const uint32_t *)(xr8 + 4 * t);
        a_frag[mi][2] = *(const uint32_t *)(xr0 + 16 + 4 * t);
        a_frag[mi][3] = *(const uint32_t *)(xr8 + 16 + 4 * t);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {
        const int8_t *wr = sW + (wn + ni * 8 + g) * STRIDE + ko;
        const uint32_t b0 = *(const uint32_t *)(wr + 4 * t);
        const uint32_t b1 = *(const uint32_t *)(wr + 16 + 4 * t);
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          ec_mma_s8(acc[mi][ni], a_frag[mi], b0, b1);
        }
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
          float v = (float)acc[mi][ni][e] * x_sc[r] * w_sc[c];
          if (bias) v += bias[c];
          Y[(long)r * N + c] = v;
        }
      }
    }
  }
}

// Fast path delegates aligned (K % 64 == 0) to unified ec_ops_gemm_w8a8 (3-stage cp.async 225+ TOPS);
// arbitrary K / unaligned shapes fall back to k_gemm_i8 above.
extern "C" int ec_launch_gemm_i8(
    const int8_t *X_i8, const float *x_sc,
    const int8_t *W_i8, const float *w_sc,
    const float *bias, float *Y,
    int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return -1;
  const bool aligned = ((((uintptr_t)X_i8 | (uintptr_t)W_i8) & 15u) == 0);
  if (aligned && (K & 63) == 0) {
    return ec_ops_gemm_w8a8(X_i8, x_sc, W_i8, w_sc, bias, Y, nullptr, M, N, K, stream);
  }
  dim3 grd((N + 63) / 64, (M + 63) / 64);
  k_gemm_i8<<<grd, 128, 0, stream>>>(X_i8, x_sc, W_i8, w_sc, bias, Y, M, N, K);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 3C. Native SVDQuant W4A4 + FP16 Low-Rank Outlier GEMM (100% Native 4-bit DiT Path)
// ===========================================================================
// Quantizes X_f16 per-32-group to int4 (-7..+7) on-the-fly in registers and performs
// dp4a (__dp4a) dot product against packed W_i4[N, K/2] with per-32-group scales,
// then adds the FP16 low-rank outlier branch (rank 16/32) via ec_launch_lora_add!
__global__ void k_gemm_w4a4_core(
    const __half *__restrict__ X, const uint8_t *__restrict__ W_i4, const float *__restrict__ w_sc,
    float *__restrict__ Y, int M, int N, int K) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M || c >= N) return;
  const __half *xr = X + (long)r * K;
  const uint8_t *wr = W_i4 + (long)c * (K / 2);
  const float *ws = w_sc + (long)c * (K / 32);
  const int ng = K / 32;
  float acc = 0.0f;
  for (int g = 0; g < ng; g++) {
    const __half *xg = xr + g * 32;
    float amax = 0.0f;
    float xv[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) {
      float v = __half2float(xg[i]);
      xv[i] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    const float xs = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
    const float inv_x = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
    int32_t idot = 0;
    const uint8_t *wg = wr + g * 16;
    #pragma unroll
    for (int b = 0; b < 16; b += 2) {
      uint8_t b0 = wg[b], b1 = wg[b + 1];
      int8_t w0 = (int8_t)((b0 & 0x0Fu) - 8);
      int8_t w1 = (int8_t)((b0 >> 4) - 8);
      int8_t w2 = (int8_t)((b1 & 0x0Fu) - 8);
      int8_t w3 = (int8_t)((b1 >> 4) - 8);
      int8_t q0 = (int8_t)__float2int_rn(xv[2 * b + 0] * inv_x);
      int8_t q1 = (int8_t)__float2int_rn(xv[2 * b + 1] * inv_x);
      int8_t q2 = (int8_t)__float2int_rn(xv[2 * b + 2] * inv_x);
      int8_t q3 = (int8_t)__float2int_rn(xv[2 * b + 3] * inv_x);
      int32_t wp = ((uint32_t)(uint8_t)w0) | (((uint32_t)(uint8_t)w1) << 8) |
                   (((uint32_t)(uint8_t)w2) << 16) | (((uint32_t)(uint8_t)w3) << 24);
      int32_t qp = ((uint32_t)(uint8_t)q0) | (((uint32_t)(uint8_t)q1) << 8) |
                   (((uint32_t)(uint8_t)q2) << 16) | (((uint32_t)(uint8_t)q3) << 24);
      idot = __dp4a(wp, qp, idot);
    }
    acc += (float)idot * (xs * ws[g]);
  }
  Y[(long)r * N + c] = acc;
}

extern "C" int ec_launch_gemm_svd4(
    const __half *X_f16,
    const uint8_t *W_i4, const float *w_sc,
    const ec_lora_t *outlier_branch,
    float *tmp_f32, __half *tmp_f16, float *Y,
    int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 31)) return -1;
  dim3 grd((N + 127) / 128, M);
  k_gemm_w4a4_core<<<grd, 128, 0, stream>>>(X_f16, W_i4, w_sc, Y, M, N, K);
  if (cudaGetLastError() != cudaSuccess) return -1;
  if (outlier_branch && outlier_branch->rank > 0) {
    return ec_launch_lora_add(X_f16, outlier_branch, tmp_f32, tmp_f16, Y, M, N, K, stream);
  }
  return 0;
}

// ===========================================================================
// 4A. Exact Oracle Tier: FlashAttention-2 Register Form (FP16 m16n8k16, D=64/128)
//     Supports both Bidirectional (DiT) and Block-Causal (Self-Forcing Realtime Video)
// ===========================================================================

template <int D>
__global__ void __launch_bounds__(128) k_fa2_f16(
    const __half *__restrict__ Q, const __half *__restrict__ K, const __half *__restrict__ V,
    float *__restrict__ O, __half *__restrict__ O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, float scale, int block_causal_size) {
  constexpr int KC = D / 16, DT = D / 8, LK = D + 8, LV = 72;
  __shared__ __align__(16) __half sK[64 * LK];
  __shared__ __align__(16) __half sVt[D * LV];

  const int hh = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int qr = blockIdx.x * 64 + warp * 16;
  const int E = n_heads * D;

  const __half *qg = Q + (long)hh * n_q_pad * D;
  const __half *kg = K + (long)hh * n_kv_pad * D;
  const __half *vg = V + (long)hh * n_kv_pad * D;

  // Compute max visible key for this block and for this lane's two query rows (q0, q1)
  int kv_limit_blk = n_kv;
  int kv_lim0 = n_kv, kv_lim1 = n_kv;
  if (block_causal_size > 0) {
    const int max_q_blk = min(blockIdx.x * 64 + 63, n_q - 1);
    kv_limit_blk = min(n_kv, ((max_q_blk / block_causal_size) + 1) * block_causal_size);
    const int q0 = qr + g, q1 = qr + g + 8;
    kv_lim0 = (q0 < n_q) ? min(n_kv, ((q0 / block_causal_size) + 1) * block_causal_size) : 0;
    kv_lim1 = (q1 < n_q) ? min(n_kv, ((q1 / block_causal_size) + 1) * block_causal_size) : 0;
  }

  uint32_t qa[KC][4];
  {
    const int r0 = min(qr + g, n_q_pad - 1);
    const int r8 = min(qr + g + 8, n_q_pad - 1);
    const __half *q0p = qg + (long)r0 * D;
    const __half *q8p = qg + (long)r8 * D;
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

  for (int kb = 0; kb < kv_limit_blk; kb += 64) {
    __syncthreads();
    for (int i = threadIdx.x; i < 64 * DT; i += 128) {
      const int r = i / DT, c = (i % DT) * 8;
      uint4 kv_val = make_uint4(0, 0, 0, 0), vv_val = make_uint4(0, 0, 0, 0);
      if (kb + r < n_kv) {
        kv_val = *(const uint4 *)(kg + (long)(kb + r) * D + c);
        vv_val = *(const uint4 *)(vg + (long)(kb + r) * D + c);
      }
      *(uint4 *)(sK + r * LK + c) = kv_val;
      const __half *vv = (const __half *)&vv_val;
      #pragma unroll
      for (int j = 0; j < 8; j++) sVt[(c + j) * LV + r] = vv[j];
    }
    __syncthreads();

    float s[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
      const __half *kr = sK + (nt * 8 + g) * LK + 2 * t;
      #pragma unroll
      for (int kc = 0; kc < KC; kc++) {
        ec_mma_f16(s[nt], qa[kc], *(const uint32_t *)(kr + kc * 16), *(const uint32_t *)(kr + kc * 16 + 8));
      }
    }

    float mx0 = -INFINITY, mx1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        const int kidx = kb + nt * 8 + 2 * t + j;
        s[nt][j]     = (kidx < kv_lim0) ? (s[nt][j] * scale)     : -INFINITY;
        s[nt][2 + j] = (kidx < kv_lim1) ? (s[nt][2 + j] * scale) : -INFINITY;
        mx0 = fmaxf(mx0, s[nt][j]);
        mx1 = fmaxf(mx1, s[nt][2 + j]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float Mn0 = fmaxf(M0, mx0), Mn1 = fmaxf(M1, mx1);
    const float ms0 = (Mn0 > -1e30f) ? expf(M0 - Mn0) : 0.0f;
    const float ms1 = (Mn1 > -1e30f) ? expf(M1 - Mn1) : 0.0f;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        s[nt][j]     = (s[nt][j] > -1e30f)     ? expf(s[nt][j] - Mn0)     : 0.0f;
        s[nt][2 + j] = (s[nt][2 + j] > -1e30f) ? expf(s[nt][2 + j] - Mn1) : 0.0f;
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
        ec_pack_h2(s[2 * kc][0],     s[2 * kc][1]),
        ec_pack_h2(s[2 * kc][2],     s[2 * kc][3]),
        ec_pack_h2(s[2 * kc + 1][0], s[2 * kc + 1][1]),
        ec_pack_h2(s[2 * kc + 1][2], s[2 * kc + 1][3]),
      };
      #pragma unroll
      for (int dt = 0; dt < DT; dt++) {
        const __half *vr = sVt + (dt * 8 + g) * LV + kc * 16 + 2 * t;
        ec_mma_f16(o[dt], pa, *(const uint32_t *)vr, *(const uint32_t *)(vr + 8));
      }
    }
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int half8 = 0; half8 < 2; half8++) {
    const int q = qr + g + 8 * half8;
    if (q >= n_q) continue;
    const float inv = half8 ? inv1 : inv0;
    float *d = O + (long)q * E + hh * D;
    __half *dq = O_f16 ? (O_f16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * half8] * inv;
      const float v1 = o[dt][2 * half8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      *(float2 *)(d + col) = make_float2(v0, v1);
      if (dq) *(__half2 *)(dq + col) = __floats2half2_rn(v0, v1);
    }
  }
}

extern "C" int ec_launch_fa2_f16(
    const __half *Q, const __half *K, const __half *V,
    float *O, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, int block_causal_size,
    cudaStream_t stream) {
  if (n_q <= 0 || n_kv <= 0 || n_heads <= 0) return -1;
  dim3 grd((n_q + 63) / 64, n_heads);
  if (head_dim == 64) {
    k_fa2_f16<64><<<grd, 128, 0, stream>>>(Q, K, V, O, O_f16, n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale, block_causal_size);
  } else if (head_dim == 128) {
    k_fa2_f16<128><<<grd, 128, 0, stream>>>(Q, K, V, O, O_f16, n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale, block_causal_size);
  } else {
    return -2;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 4B. Fast Tier: Native SageAttention INT8 Q/K (PTX m16n8k32 s8) + FP16 P*V
// ===========================================================================
// Step 1: Quantize each token row of [H, n_pad, D] F16 -> INT8 + F32 per-row scale (1 warp / row)

__global__ void k_quant_rows_i8(
    const __half *__restrict__ src, int8_t *__restrict__ dst, float *__restrict__ sc,
    int total_rows, int D) {
  const long row = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= total_rows) return;
  const __half *sr = src + row * D;
  int8_t *dr = dst + row * D;

  float amax = 0.0f;
  for (int d = lane; d < D; d += 32) {
    amax = fmaxf(amax, fabsf(__half2float(sr[d])));
  }
  amax = warp_reduce_max(amax);
  const float s = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
  const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  if (lane == 0) sc[row] = s;
  for (int d = lane; d < D; d += 32) {
    int q = __float2int_rn(__half2float(sr[d]) * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dr[d] = (int8_t)q;
  }
}

template <int D>
__global__ void __launch_bounds__(128) k_sage_attn_i8(
    const int8_t *__restrict__ Qi, const float *__restrict__ Qs,
    const int8_t *__restrict__ Ki, const float *__restrict__ Ks,
    const __half *__restrict__ V,
    float *__restrict__ O, __half *__restrict__ O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, float scale, int block_causal_size) {
  constexpr int KC8 = D / 32;  // 2 for D=64, 4 for D=128
  constexpr int DT  = D / 8;
  constexpr int LK8 = D + 16;  // int8 stride padded by 16B for conflict-free access
  constexpr int LV  = 72;

  __shared__ __align__(16) int8_t sK8[64 * LK8];
  __shared__ __align__(16) __half sVt[D * LV];
  __shared__ float sKsc[64];

  const int hh = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int qr = blockIdx.x * 64 + warp * 16;
  const int E = n_heads * D;

  const int8_t *qg = Qi + (long)hh * n_q_pad * D;
  const float  *qsg = Qs + (long)hh * n_q_pad;
  const int8_t *kg = Ki + (long)hh * n_kv_pad * D;
  const float  *ksg = Ks + (long)hh * n_kv_pad;
  const __half *vg = V  + (long)hh * n_kv_pad * D;

  int kv_limit_blk = n_kv;
  int kv_lim0 = n_kv, kv_lim1 = n_kv;
  if (block_causal_size > 0) {
    const int max_q_blk = min(blockIdx.x * 64 + 63, n_q - 1);
    kv_limit_blk = min(n_kv, ((max_q_blk / block_causal_size) + 1) * block_causal_size);
    const int q0 = qr + g, q1 = qr + g + 8;
    kv_lim0 = (q0 < n_q) ? min(n_kv, ((q0 / block_causal_size) + 1) * block_causal_size) : 0;
    kv_lim1 = (q1 < n_q) ? min(n_kv, ((q1 / block_causal_size) + 1) * block_causal_size) : 0;
  }

  // Load INT8 Q fragments into registers (HALF the register footprint of FP16!)
  const int r0 = min(qr + g, n_q_pad - 1);
  const int r8 = min(qr + g + 8, n_q_pad - 1);
  const float qs0 = qsg[r0] * scale;
  const float qs1 = qsg[r8] * scale;

  uint32_t qa[KC8][4];
  {
    const int8_t *q0p = qg + (long)r0 * D;
    const int8_t *q8p = qg + (long)r8 * D;
    #pragma unroll
    for (int kc = 0; kc < KC8; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0p + kc * 32 + 4 * t);
      qa[kc][1] = *(const uint32_t *)(q8p + kc * 32 + 4 * t);
      qa[kc][2] = *(const uint32_t *)(q0p + kc * 32 + 16 + 4 * t);
      qa[kc][3] = *(const uint32_t *)(q8p + kc * 32 + 16 + 4 * t);
    }
  }

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;

  for (int kb = 0; kb < kv_limit_blk; kb += 64) {
    __syncthreads();
    // Load K_i8 (16B uint4 chunks = 16 int8s -> D/16 chunks per row)
    constexpr int K8_CHUNKS = D / 16;
    for (int i = threadIdx.x; i < 64 * K8_CHUNKS; i += 128) {
      const int r = i / K8_CHUNKS, c = (i % K8_CHUNKS) * 16;
      uint4 kv8 = make_uint4(0, 0, 0, 0);
      if (kb + r < n_kv) kv8 = *(const uint4 *)(kg + (long)(kb + r) * D + c);
      *(uint4 *)(sK8 + r * LK8 + c) = kv8;
    }
    if (threadIdx.x < 64) {
      sKsc[threadIdx.x] = (kb + threadIdx.x < n_kv) ? ksg[kb + threadIdx.x] : 0.0f;
    }
    // Load V transposed into sVt
    for (int i = threadIdx.x; i < 64 * DT; i += 128) {
      const int r = i / DT, c = (i % DT) * 8;
      uint4 vv_val = make_uint4(0, 0, 0, 0);
      if (kb + r < n_kv) vv_val = *(const uint4 *)(vg + (long)(kb + r) * D + c);
      const __half *vv = (const __half *)&vv_val;
      #pragma unroll
      for (int j = 0; j < 8; j++) sVt[(c + j) * LV + r] = vv[j];
    }
    __syncthreads();

    // INT8 Tensor Core QK^T (m16n8k32 = 2x throughput vs FP16!)
    float s[8][4];
    float mx0 = -INFINITY, mx1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      int32_t si[4] = {0, 0, 0, 0};
      const int8_t *kr = sK8 + (nt * 8 + g) * LK8 + 4 * t;
      #pragma unroll
      for (int kc = 0; kc < KC8; kc++) {
        ec_mma_s8(si, qa[kc], *(const uint32_t *)(kr + kc * 32), *(const uint32_t *)(kr + kc * 32 + 16));
      }
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        const int kl = nt * 8 + 2 * t + j;
        const int kidx = kb + kl;
        const float ksc = sKsc[kl];
        s[nt][j]     = (kidx < kv_lim0) ? ((float)si[j]     * qs0 * ksc) : -INFINITY;
        s[nt][2 + j] = (kidx < kv_lim1) ? ((float)si[2 + j] * qs1 * ksc) : -INFINITY;
        mx0 = fmaxf(mx0, s[nt][j]);
        mx1 = fmaxf(mx1, s[nt][2 + j]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float Mn0 = fmaxf(M0, mx0), Mn1 = fmaxf(M1, mx1);
    const float ms0 = (Mn0 > -1e30f) ? expf(M0 - Mn0) : 0.0f;
    const float ms1 = (Mn1 > -1e30f) ? expf(M1 - Mn1) : 0.0f;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      #pragma unroll
      for (int j = 0; j < 2; j++) {
        s[nt][j]     = (s[nt][j] > -1e30f)     ? expf(s[nt][j] - Mn0)     : 0.0f;
        s[nt][2 + j] = (s[nt][2 + j] > -1e30f) ? expf(s[nt][2 + j] - Mn1) : 0.0f;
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
        ec_pack_h2(s[2 * kc][0],     s[2 * kc][1]),
        ec_pack_h2(s[2 * kc][2],     s[2 * kc][3]),
        ec_pack_h2(s[2 * kc + 1][0], s[2 * kc + 1][1]),
        ec_pack_h2(s[2 * kc + 1][2], s[2 * kc + 1][3]),
      };
      #pragma unroll
      for (int dt = 0; dt < DT; dt++) {
        const __half *vr = sVt + (dt * 8 + g) * LV + kc * 16 + 2 * t;
        ec_mma_f16(o[dt], pa, *(const uint32_t *)vr, *(const uint32_t *)(vr + 8));
      }
    }
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int half8 = 0; half8 < 2; half8++) {
    const int q = qr + g + 8 * half8;
    if (q >= n_q) continue;
    const float inv = half8 ? inv1 : inv0;
    float *d = O + (long)q * E + hh * D;
    __half *dq = O_f16 ? (O_f16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * half8] * inv;
      const float v1 = o[dt][2 * half8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      *(float2 *)(d + col) = make_float2(v0, v1);
      if (dq) *(__half2 *)(dq + col) = __floats2half2_rn(v0, v1);
    }
  }
}

// High-Throughput BM=128 (8-warp) Overlapped cp.async + ldmatrix.x4 + ldmatrix.trans + exp2f SageAttention-I8 (D=128)
__global__ void __launch_bounds__(256) k_sage_attn_i8_d128_bm128(
    const int8_t *__restrict__ Qi, const float *__restrict__ Qs,
    const int8_t *__restrict__ Ki, const float *__restrict__ Ks,
    const __half *__restrict__ V,
    float *__restrict__ O, __half *__restrict__ O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, float scale) {
  constexpr int D = 128, KC8 = 4, DT = 16, LK8 = 144, LV_ROW = 136;
  __shared__ __align__(16) int8_t sK8[2][64 * LK8];
  __shared__ __align__(16) __half sV[64 * LV_ROW];
  __shared__ float sKsc[2][64];

  const int hh     = blockIdx.y;
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int qr     = blockIdx.x * 128 + warp * 16;
  const int E      = n_heads * D;

  const int8_t *qg  = Qi + (long)hh * n_q_pad * D;
  const float  *qsg = Qs + (long)hh * n_q_pad;
  const int8_t *kg  = Ki + (long)hh * n_kv_pad * D;
  const float  *ksg = Ks + (long)hh * n_kv_pad;
  const __half *vg  = V  + (long)hh * n_kv_pad * D;

  const int r0 = min(qr + g,     n_q_pad - 1);
  const int r8 = min(qr + g + 8, n_q_pad - 1);
  const float scale_l2 = scale * 1.44269504088896340736f;
  const float qs0 = (qr + g < n_q)     ? (qsg[r0] * scale_l2) : 0.0f;
  const float qs1 = (qr + g + 8 < n_q) ? (qsg[r8] * scale_l2) : 0.0f;

  uint32_t qa[KC8][4];
  {
    const int8_t *q0p = qg + (long)r0 * D;
    const int8_t *q8p = qg + (long)r8 * D;
    #pragma unroll
    for (int kc = 0; kc < KC8; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0p + kc * 32 + 4 * t);
      qa[kc][1] = *(const uint32_t *)(q8p + kc * 32 + 4 * t);
      qa[kc][2] = *(const uint32_t *)(q0p + kc * 32 + 16 + 4 * t);
      qa[kc][3] = *(const uint32_t *)(q8p + kc * 32 + 16 + 4 * t);
    }
  }

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;

  const int kr0 = tid >> 3,         kc0 = (tid & 7) * 16;
  const int kr1 = (tid + 256) >> 3, kc1 = ((tid + 256) & 7) * 16;

  // Prologue: async load K_i8[0]
  if (n_kv > 0) {
    const int pk0 = (kr0 < n_kv), pk1 = (kr1 < n_kv);
    ec_cp_async_16(sK8[0] + kr0 * LK8 + kc0, pk0 ? (kg + (long)kr0 * D + kc0) : kg, pk0);
    ec_cp_async_16(sK8[0] + kr1 * LK8 + kc1, pk1 ? (kg + (long)kr1 * D + kc1) : kg, pk1);
    if (tid < 64) sKsc[0][tid] = (tid < n_kv) ? ksg[tid] : 0.0f;
    ec_cp_async_commit();
    ec_cp_async_wait<0>();
    __syncthreads();
  }

  const int ldm_r = lane & 15;
  int cur = 0;
  for (int kb = 0; kb < n_kv; kb += 64) {
    const int nxt = cur ^ 1;
    const int8_t *curK   = sK8[cur];
    const float  *curKsc = sKsc[cur];
    const int k_next = kb + 64, has_next = (k_next < n_kv);

    // 1. Issue async load of V_f16[kb..kb+64] while computing first 32-col Q@K^T + softmax
    #pragma unroll
    for (int vi = 0; vi < 4; vi++) {
      const int vidx = tid + vi * 256;
      const int vr = vidx >> 4, vc = (vidx & 15) * 8;
      const int pv = (kb + vr < n_kv);
      ec_cp_async_16(sV + vr * LV_ROW + vc, pv ? (vg + (long)(kb + vr) * D + vc) : vg, pv);
    }
    ec_cp_async_commit();

    // 2. Process 64 KV columns in two 32-col half-passes -> halves s[4][4] & pa[2][4] regs (0 B spills at 2 CTAs/SM!)
    #pragma unroll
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
        for (int kc = 0; kc < KC8; kc++) {
          uint32_t kb_f[4];
          ec_ldmatrix_x4(kb_f, curK + b_row * LK8 + kc * 32 + c_off);
          ec_mma_s8(si0, qa[kc], kb_f[0], kb_f[1]);
          ec_mma_s8(si1, qa[kc], kb_f[2], kb_f[3]);
        }
        const int kl0 = nt0 * 8 + 2 * t;
        const float ks00 = curKsc[kl0], ks01 = curKsc[kl0 + 1];
        s[2 * np][0] = (kb + kl0     < n_kv) ? ((float)si0[0] * (qs0 * ks00)) : -INFINITY;
        s[2 * np][1] = (kb + kl0 + 1 < n_kv) ? ((float)si0[1] * (qs0 * ks01)) : -INFINITY;
        s[2 * np][2] = (kb + kl0     < n_kv) ? ((float)si0[2] * (qs1 * ks00)) : -INFINITY;
        s[2 * np][3] = (kb + kl0 + 1 < n_kv) ? ((float)si0[3] * (qs1 * ks01)) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[2 * np][0], s[2 * np][1]));
        mx1 = fmaxf(mx1, fmaxf(s[2 * np][2], s[2 * np][3]));

        const int kl1 = nt1 * 8 + 2 * t;
        const float ks10 = curKsc[kl1], ks11 = curKsc[kl1 + 1];
        s[2 * np + 1][0] = (kb + kl1     < n_kv) ? ((float)si1[0] * (qs0 * ks10)) : -INFINITY;
        s[2 * np + 1][1] = (kb + kl1 + 1 < n_kv) ? ((float)si1[1] * (qs0 * ks11)) : -INFINITY;
        s[2 * np + 1][2] = (kb + kl1     < n_kv) ? ((float)si1[2] * (qs1 * ks10)) : -INFINITY;
        s[2 * np + 1][3] = (kb + kl1 + 1 < n_kv) ? ((float)si1[3] * (qs1 * ks11)) : -INFINITY;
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
        pa[kc][0] = ec_pack_h2(p00, p01);
        pa[kc][1] = ec_pack_h2(p02, p03);
        pa[kc][2] = ec_pack_h2(p10, p11);
        pa[kc][3] = ec_pack_h2(p12, p13);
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
        // Wait for V_f16[kb..kb+64], then prefetch K_i8[kb+64] while finishing both P@V halves!
        ec_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
          const int pk0 = (k_next + kr0 < n_kv), pk1 = (k_next + kr1 < n_kv);
          ec_cp_async_16(sK8[nxt] + kr0 * LK8 + kc0, pk0 ? (kg + (long)(k_next + kr0) * D + kc0) : kg, pk0);
          ec_cp_async_16(sK8[nxt] + kr1 * LK8 + kc1, pk1 ? (kg + (long)(k_next + kr1) * D + kc1) : kg, pk1);
          if (tid < 64) sKsc[nxt][tid] = (k_next + tid < n_kv) ? ksg[k_next + tid] : 0.0f;
          ec_cp_async_commit();
        }
      }

      #pragma unroll
      for (int kc = 0; kc < 2; kc++) {
        const __half *v_row = sV + ((hp * 2 + kc) * 16 + ldm_r) * LV_ROW;
        #pragma unroll
        for (int dt = 0; dt < DT; dt++) {
          uint32_t vb0, vb1;
          ec_ldmatrix_x2_trans(vb0, vb1, v_row + dt * 8);
          ec_mma_f16(o[dt], pa[kc], vb0, vb1);
        }
      }
    }

    if (has_next) {
      ec_cp_async_wait<0>();
      __syncthreads();
    }
    cur = nxt;
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int half8 = 0; half8 < 2; half8++) {
    const int q = qr + g + 8 * half8;
    if (q >= n_q) continue;
    const float inv = half8 ? inv1 : inv0;
    float *d = O + (long)q * E + hh * D;
    __half *dq = O_f16 ? (O_f16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * half8] * inv;
      const float v1 = o[dt][2 * half8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      *(float2 *)(d + col) = make_float2(v0, v1);
      if (dq) *(__half2 *)(dq + col) = __floats2half2_rn(v0, v1);
    }
  }
}

// Fast 2D K-mean: grid(n_heads, D/32), 256 threads (8 warps stripe n_kv, 32 coalesced channels!)
__global__ void __launch_bounds__(256) k_sage_k_mean(
    const __half *__restrict__ K, float *__restrict__ k_mean,
    int n_kv, int n_kv_pad, int n_heads, int D) {
  const int h = blockIdx.x;
  const int d = blockIdx.y * 32 + (threadIdx.x & 31);
  if (h >= n_heads || d >= D) return;
  const int warp = threadIdx.x >> 5;
  const __half *kh = K + (long)h * n_kv_pad * D + d;
  float sum = 0.0f;
  for (int t = warp; t < n_kv; t += 8) sum += __half2float(kh[(long)t * D]);
  __shared__ float sm[8][32];
  sm[warp][threadIdx.x & 31] = sum;
  __syncthreads();
  if (warp == 0) {
    float tot = sm[0][threadIdx.x] + sm[1][threadIdx.x] + sm[2][threadIdx.x] + sm[3][threadIdx.x] +
                sm[4][threadIdx.x] + sm[5][threadIdx.x] + sm[6][threadIdx.x] + sm[7][threadIdx.x];
    k_mean[(long)h * D + d] = (n_kv > 0) ? (tot / (float)n_kv) : 0.0f;
  }
}

// Step 1b: Quantize each K row [H, n_kv_pad, D] with K-smoothing (K - k_mean[h, d]) -> INT8 + per-row scale
__global__ void k_quant_rows_i8_ksmooth(
    const __half *__restrict__ src, const float *__restrict__ k_mean,
    int8_t *__restrict__ dst, float *__restrict__ sc,
    int n_kv, int n_kv_pad, int n_heads, int D) {
  const long row = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const long total_rows = (long)n_heads * n_kv_pad;
  if (row >= total_rows) return;
  const int h = (int)(row / n_kv_pad);
  const int t = (int)(row % n_kv_pad);
  const __half *sr = src + row * D;
  const float  *km = k_mean + (long)h * D;
  int8_t *dr = dst + row * D;

  if (t >= n_kv) {
    if (lane == 0) sc[row] = 0.0f;
    for (int d = lane; d < D; d += 32) dr[d] = 0;
    return;
  }
  float amax = 0.0f;
  for (int d = lane; d < D; d += 32) {
    amax = fmaxf(amax, fabsf(__half2float(sr[d]) - km[d]));
  }
  amax = warp_reduce_max(amax);
  const float s = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
  const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  if (lane == 0) sc[row] = s;
  for (int d = lane; d < D; d += 32) {
    int q = __float2int_rn((__half2float(sr[d]) - km[d]) * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dr[d] = (int8_t)q;
  }
}

extern "C" int ec_launch_sage_attn_i8(
    const __half *Q, const __half *K, const __half *V,
    int8_t *q_i8, int8_t *k_i8, float *q_sc, float *k_sc,
    float *O, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, int block_causal_size,
    cudaStream_t stream) {
  if (n_q <= 0 || n_kv <= 0 || n_heads <= 0) return -1;
  static int s_sage_carve = 0;
  if (!s_sage_carve) {
    cudaFuncSetAttribute(k_sage_attn_i8_d128_bm128, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    s_sage_carve = 1;
  }
  const int rows_q = n_heads * n_q_pad;
  const int rows_k = n_heads * n_kv_pad;
  k_quant_rows_i8<<<(rows_q + 7) / 8, 256, 0, stream>>>(Q, q_i8, q_sc, rows_q, head_dim);
  static float *s_kmean = nullptr;
  static int s_kmean_cap = 0;
  int need_km = n_heads * head_dim;
  if (need_km > s_kmean_cap) {
    if (s_kmean) cudaFree(s_kmean);
    if (cudaMalloc(&s_kmean, (size_t)need_km * sizeof(float)) == cudaSuccess) s_kmean_cap = need_km;
    else { s_kmean = nullptr; s_kmean_cap = 0; }
  }
  if (s_kmean && block_causal_size <= 0 && head_dim <= 256) {
    k_sage_k_mean<<<dim3(n_heads, (head_dim + 31) / 32), 256, 0, stream>>>(K, s_kmean, n_kv, n_kv_pad, n_heads, head_dim);
    k_quant_rows_i8_ksmooth<<<(rows_k + 7) / 8, 256, 0, stream>>>(K, s_kmean, k_i8, k_sc, n_kv, n_kv_pad, n_heads, head_dim);
  } else {
    k_quant_rows_i8<<<(rows_k + 7) / 8, 256, 0, stream>>>(K, k_i8, k_sc, rows_k, head_dim);
  }

  if (head_dim == 64) {
    dim3 grd((n_q + 63) / 64, n_heads);
    k_sage_attn_i8<64><<<grd, 128, 0, stream>>>(q_i8, q_sc, k_i8, k_sc, V, O, O_f16, n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale, block_causal_size);
  } else if (head_dim == 128 && block_causal_size <= 0) {
    dim3 grd((n_q + 127) / 128, n_heads);
    k_sage_attn_i8_d128_bm128<<<grd, 256, 0, stream>>>(q_i8, q_sc, k_i8, k_sc, V, O, O_f16, n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale);
  } else if (head_dim == 128) {
    dim3 grd((n_q + 63) / 64, n_heads);
    k_sage_attn_i8<128><<<grd, 128, 0, stream>>>(q_i8, q_sc, k_i8, k_sc, V, O, O_f16, n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale, block_causal_size);
  } else {
    return -2;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 5. Autoencoder Primitives: GroupNorm+SiLU, Conv1D, Conv2D, Causal Conv3D
// ===========================================================================

__global__ void k_groupnorm_silu(
    const float *__restrict__ x, const float *__restrict__ gamma, const float *__restrict__ beta,
    float *__restrict__ y, int C, int spatial, int num_groups, float eps, int apply_silu) {
  __shared__ float red[32];
  const int g = blockIdx.x;
  const int cpg = C / num_groups;
  const int c0 = g * cpg;
  const long n = (long)cpg * spatial;
  const float *xg = x + (long)c0 * spatial;
  float *yg = y + (long)c0 * spatial;
  const int tid = threadIdx.x;
  const int nwarps = blockDim.x >> 5;

  float s = 0.0f;
  for (long i = tid; i < n; i += blockDim.x) s += xg[i];
  s = warp_reduce_sum(s);
  if ((tid & 31) == 0) red[tid >> 5] = s;
  __syncthreads();
  float bs = (tid < nwarps) ? red[tid] : 0.0f;
  if (tid < 32) bs = warp_reduce_sum(bs);
  if (tid == 0) red[0] = bs / (float)n;
  __syncthreads();
  const float mean = red[0];

  float v = 0.0f;
  for (long i = tid; i < n; i += blockDim.x) {
    float d = xg[i] - mean;
    v += d * d;
  }
  v = warp_reduce_sum(v);
  if ((tid & 31) == 0) red[tid >> 5] = v;
  __syncthreads();
  float bv = (tid < nwarps) ? red[tid] : 0.0f;
  if (tid < 32) bv = warp_reduce_sum(bv);
  if (tid == 0) red[0] = rsqrtf(bv / (float)n + eps);
  __syncthreads();
  const float inv = red[0];

  for (long i = tid; i < n; i += blockDim.x) {
    const int c = c0 + (int)(i / spatial);
    float val = (xg[i] - mean) * inv;
    if (gamma) val *= gamma[c];
    if (beta)  val += beta[c];
    if (apply_silu) val = ec_silu(val);
    yg[i] = val;
  }
}

extern "C" int ec_launch_groupnorm_silu(
    const float *x, const float *gamma, const float *beta,
    float *y, int C, int spatial, int num_groups, float eps, int apply_silu,
    cudaStream_t stream) {
  if (C <= 0 || spatial <= 0 || num_groups <= 0 || (C % num_groups)) return -1;
  k_groupnorm_silu<<<num_groups, 256, 0, stream>>>(x, gamma, beta, y, C, spatial, num_groups, eps, apply_silu);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_conv1d(
    const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ bias,
    float *__restrict__ y, int Cin, int Cout, int L, int L_out,
    int K, int stride, int pad_left, int dilation) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)Cout * L_out) return;
  const int co = (int)(idx / L_out);
  const int lo = (int)(idx % L_out);
  float acc = bias ? bias[co] : 0.0f;
  const int base_l = lo * stride - pad_left;
  for (int ci = 0; ci < Cin; ci++) {
    const float *xc = x + (long)ci * L;
    const float *wc = w + ((long)co * Cin + ci) * K;
    for (int k = 0; k < K; k++) {
      const int li = base_l + k * dilation;
      if (li >= 0 && li < L) acc += xc[li] * wc[k];
    }
  }
  y[idx] = acc;
}

extern "C" int ec_launch_conv1d_f32(
    const float *x, const float *w, const float *bias, float *y,
    int Cin, int Cout, int L, int K, int stride, int pad, int dilation, int causal,
    cudaStream_t stream) {
  const int pad_left = causal ? (K - 1) * dilation : pad;
  const int pad_total = causal ? (K - 1) * dilation : 2 * pad;
  const int L_out = (L + pad_total - dilation * (K - 1) - 1) / stride + 1;
  if (L_out <= 0) return -1;
  const long total = (long)Cout * L_out;
  k_conv1d<<<(int)((total + 255) / 256), 256, 0, stream>>>(x, w, bias, y, Cin, Cout, L, L_out, K, stride, pad_left, dilation);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_conv2d(
    const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ bias,
    float *__restrict__ y, int Cin, int Cout, int H, int W, int H_out, int W_out,
    int Kh, int Kw, int stride, int pad) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long hw_out = (long)H_out * W_out;
  if (idx >= (long)Cout * hw_out) return;
  const int co = (int)(idx / hw_out);
  const int rem = (int)(idx % hw_out);
  const int ho = rem / W_out, wo = rem % W_out;
  float acc = bias ? bias[co] : 0.0f;
  for (int ci = 0; ci < Cin; ci++) {
    const float *xc = x + (long)ci * H * W;
    const float *wc = w + ((long)co * Cin + ci) * Kh * Kw;
    for (int kh = 0; kh < Kh; kh++) {
      const int hi = ho * stride - pad + kh;
      if (hi < 0 || hi >= H) continue;
      for (int kw = 0; kw < Kw; kw++) {
        const int wi = wo * stride - pad + kw;
        if (wi >= 0 && wi < W) acc += xc[(long)hi * W + wi] * wc[kh * Kw + kw];
      }
    }
  }
  y[idx] = acc;
}

extern "C" int ec_launch_conv2d_f32(
    const float *x, const float *w, const float *bias, float *y,
    int Cin, int Cout, int H, int W, int Kh, int Kw, int stride, int pad,
    cudaStream_t stream) {
  const int H_out = (H + 2 * pad - Kh) / stride + 1;
  const int W_out = (W + 2 * pad - Kw) / stride + 1;
  if (H_out <= 0 || W_out <= 0) return -1;
  const long total = (long)Cout * H_out * W_out;
  k_conv2d<<<(int)((total + 255) / 256), 256, 0, stream>>>(x, w, bias, y, Cin, Cout, H, W, H_out, W_out, Kh, Kw, stride, pad);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Causal Conv3D for Video VAE streaming chunks (zero future lookahead; optional temporal boundary cache)
__global__ void k_conv3d_causal(
    const float *__restrict__ x, const float *__restrict__ prev_cache,
    const float *__restrict__ w, const float *__restrict__ bias, float *__restrict__ y,
    int Cin, int Cout, int T, int H, int W, int H_out, int W_out,
    int Kt, int Kh, int Kw, int pad_hw) {
  const long thw_out = (long)T * H_out * W_out;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)Cout * thw_out) return;
  const int co = (int)(idx / thw_out);
  const long rem = idx % thw_out;
  const int to = (int)(rem / ((long)H_out * W_out));
  const int rem2 = (int)(rem % ((long)H_out * W_out));
  const int ho = rem2 / W_out, wo = rem2 % W_out;

  float acc = bias ? bias[co] : 0.0f;
  const int past = Kt - 1;
  for (int ci = 0; ci < Cin; ci++) {
    const float *xc = x + (long)ci * T * H * W;
    const float *pc = prev_cache ? (prev_cache + (long)ci * past * H * W) : nullptr;
    const float *wc = w + ((long)co * Cin + ci) * Kt * Kh * Kw;
    for (int kt = 0; kt < Kt; kt++) {
      const int ti = to - past + kt; // causal: only attends to ti <= to
      const float *plane = nullptr;
      if (ti >= 0) {
        plane = xc + (long)ti * H * W;
      } else if (pc) {
        plane = pc + (long)(ti + past) * H * W;
      } else {
        continue; // zero-pad past if no prev_cache
      }
      for (int kh = 0; kh < Kh; kh++) {
        const int hi = ho - pad_hw + kh;
        if (hi < 0 || hi >= H) continue;
        for (int kw = 0; kw < Kw; kw++) {
          const int wi = wo - pad_hw + kw;
          if (wi >= 0 && wi < W) {
            acc += plane[(long)hi * W + wi] * wc[(kt * Kh + kh) * Kw + kw];
          }
        }
      }
    }
  }
  y[idx] = acc;
}

extern "C" int ec_launch_conv3d_causal_f32(
    const float *x, const float *prev_cache, const float *w, const float *bias, float *y,
    int Cin, int Cout, int T, int H, int W, int Kt, int Kh, int Kw, int pad_hw,
    cudaStream_t stream) {
  const int H_out = H + 2 * pad_hw - Kh + 1;
  const int W_out = W + 2 * pad_hw - Kw + 1;
  if (T <= 0 || H_out <= 0 || W_out <= 0) return -1;
  const long total = (long)Cout * T * H_out * W_out;
  k_conv3d_causal<<<(int)((total + 255) / 256), 256, 0, stream>>>(
      x, prev_cache, w, bias, y, Cin, Cout, T, H, W, H_out, W_out, Kt, Kh, Kw, pad_hw);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 6. Sparse 3D O-Voxel Hash Table + Submanifold 3x3x3 Conv (TRELLIS.2 Native 3D)
// ===========================================================================

__device__ __forceinline__ uint64_t ov_pack_key(int32_t x, int32_t y, int32_t z) {
  const uint64_t ux = (uint64_t)(x + 32768) & 0x1FFFFFULL;
  const uint64_t uy = (uint64_t)(y + 32768) & 0x1FFFFFULL;
  const uint64_t uz = (uint64_t)(z + 32768) & 0x1FFFFFULL;
  return ((ux << 42) | (uy << 21) | uz) + 1ULL; // 0 = empty sentinel
}

__device__ __forceinline__ uint32_t ov_hash(uint64_t k, uint32_t mask) {
  k ^= k >> 30;
  k *= 0xbf58476d1ce4e5b9ULL;
  k ^= k >> 27;
  k *= 0x94d049bb133111ebULL;
  k ^= k >> 31;
  return (uint32_t)k & mask;
}

__global__ void k_ov_hash_insert(
    const int32_t *__restrict__ coords, uint64_t *__restrict__ keys, int32_t *__restrict__ vals,
    int n_active, uint32_t mask) {
  const int i = (int)((long)blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n_active) return;
  const uint64_t key = ov_pack_key(coords[3 * i + 0], coords[3 * i + 1], coords[3 * i + 2]);
  uint32_t slot = ov_hash(key, mask);
  while (true) {
    unsigned long long prev = atomicCAS((unsigned long long *)&keys[slot], 0ULL, (unsigned long long)key);
    if (prev == 0ULL || prev == (unsigned long long)key) {
      vals[slot] = i;
      return;
    }
    slot = (slot + 1u) & mask;
  }
}

extern "C" int ec_launch_ovoxel_hash_build(ec_ovoxel_t *ov, cudaStream_t stream) {
  if (!ov || ov->n_active <= 0 || ov->hash_cap < 2 * ov->n_active || (ov->hash_cap & (ov->hash_cap - 1)))
    return -1;
  cudaMemsetAsync(ov->hash_keys_d, 0, (size_t)ov->hash_cap * sizeof(uint64_t), stream);
  cudaMemsetAsync(ov->hash_vals_d, 0xFF, (size_t)ov->hash_cap * sizeof(int32_t), stream);
  const int grd = (ov->n_active + 255) / 256;
  k_ov_hash_insert<<<grd, 256, 0, stream>>>(ov->coords_d, ov->hash_keys_d, ov->hash_vals_d, ov->n_active, (uint32_t)(ov->hash_cap - 1));
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__device__ __forceinline__ int32_t ov_lookup(
    const uint64_t *__restrict__ keys, const int32_t *__restrict__ vals,
    uint32_t mask, int32_t x, int32_t y, int32_t z) {
  const uint64_t key = ov_pack_key(x, y, z);
  uint32_t slot = ov_hash(key, mask);
  while (true) {
    const uint64_t cur = keys[slot];
    if (cur == key) return vals[slot];
    if (cur == 0ULL) return -1;
    slot = (slot + 1u) & mask;
  }
}

__global__ void k_ov_sparse_conv3d(
    const int32_t *__restrict__ coords,
    const uint64_t *__restrict__ keys, const int32_t *__restrict__ vals,
    const float *__restrict__ feats_in, const float *__restrict__ w, const float *__restrict__ bias,
    float *__restrict__ feats_out,
    int n_active, int Cin, int Cout, uint32_t mask) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)n_active * Cout) return;
  const int vi = (int)(idx / Cout);
  const int co = (int)(idx % Cout);
  const int32_t x = coords[3 * vi + 0];
  const int32_t y = coords[3 * vi + 1];
  const int32_t z = coords[3 * vi + 2];

  float acc = bias ? bias[co] : 0.0f;
  int k = 0;
  for (int dz = -1; dz <= 1; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++, k++) {
        const int32_t nb = (dx == 0 && dy == 0 && dz == 0) ? vi : ov_lookup(keys, vals, mask, x + dx, y + dy, z + dz);
        if (nb < 0) continue;
        const float *fn = feats_in + (long)nb * Cin;
        const float *wk = w + ((long)k * Cout + co) * Cin;
        for (int ci = 0; ci < Cin; ci++) acc += fn[ci] * wk[ci];
      }
    }
  }
  feats_out[idx] = acc;
}

extern "C" int ec_launch_ovoxel_sparse_conv3d(
    const ec_ovoxel_t *ov, const float *feats_in,
    const float *w, const float *bias, float *feats_out,
    int Cout, cudaStream_t stream) {
  if (!ov || ov->n_active <= 0 || Cout <= 0) return -1;
  const long total = (long)ov->n_active * Cout;
  k_ov_sparse_conv3d<<<(int)((total + 255) / 256), 256, 0, stream>>>(
      ov->coords_d, ov->hash_keys_d, ov->hash_vals_d,
      feats_in, w, bias, feats_out, ov->n_active, ov->channels, Cout, (uint32_t)(ov->hash_cap - 1));
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 7. Flow-Matching CFG Euler Solver + MagCache L1 Probe
// ===========================================================================

__global__ void k_flow_cfg_euler(
    const float *__restrict__ x, const float *__restrict__ vc, const float *__restrict__ vu,
    float *__restrict__ x_next, long n, float dt, float cfg) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = vu ? (vu[i] + cfg * (vc[i] - vu[i])) : vc[i];
  x_next[i] = x[i] + dt * v;
}

extern "C" int ec_launch_flow_cfg_euler(
    const float *x, const float *v_cond, const float *v_uncond,
    float *x_next, int n_elems, float dt, float cfg_scale,
    cudaStream_t stream) {
  if (n_elems <= 0) return -1;
  k_flow_cfg_euler<<<(n_elems + 255) / 256, 256, 0, stream>>>(x, v_cond, v_uncond, x_next, n_elems, dt, cfg_scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_l1_rel_diff(
    const float *__restrict__ a, const float *__restrict__ b,
    float *__restrict__ stats, int n) {
  __shared__ float sd[32], sr[32];
  const int tid = threadIdx.x;
  float ld = 0.0f, lr = 0.0f;
  for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
    ld += fabsf(a[i] - b[i]);
    lr += fabsf(b[i]);
  }
  ld = warp_reduce_sum(ld);
  lr = warp_reduce_sum(lr);
  if ((tid & 31) == 0) { sd[tid >> 5] = ld; sr[tid >> 5] = lr; }
  __syncthreads();
  const int nw = blockDim.x >> 5;
  if (tid < 32) {
    float bd = (tid < nw) ? sd[tid] : 0.0f;
    float br = (tid < nw) ? sr[tid] : 0.0f;
    bd = warp_reduce_sum(bd);
    br = warp_reduce_sum(br);
    if (tid == 0) {
      atomicAdd(&stats[0], bd);
      atomicAdd(&stats[1], br);
    }
  }
}

extern "C" int ec_launch_l1_rel_diff(
    const float *a, const float *b, float *out_stats_d, int n_elems,
    cudaStream_t stream) {
  if (n_elems <= 0) return -1;
  cudaMemsetAsync(out_stats_d, 0, 2 * sizeof(float), stream);
  int grd = (n_elems + 1023) / 1024;
  if (grd > 256) grd = 256;
  k_l1_rel_diff<<<grd, 256, 0, stream>>>(a, b, out_stats_d, n_elems);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 8. Realtime Video Self-Forcing Rolling KV-Cache Ring Append
// ===========================================================================

__global__ void k_kv_ring_append(
    __half *__restrict__ k_ring, __half *__restrict__ v_ring,
    const __half *__restrict__ ck, const __half *__restrict__ cv,
    int n_heads, int cap_tokens, int head_dim, int write_pos, int chunk_tokens) {
  const long total = (long)n_heads * chunk_tokens * head_dim;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = (int)(idx % head_dim);
  const long rem = idx / head_dim;
  const int t = (int)(rem % chunk_tokens);
  const int h = (int)(rem / chunk_tokens);

  const int dst_t = (write_pos + t) % cap_tokens;
  const long dst_o = ((long)h * cap_tokens + dst_t) * head_dim + d;
  k_ring[dst_o] = ck[idx];
  v_ring[dst_o] = cv[idx];
}

extern "C" int ec_launch_kv_ring_append(
    ec_kv_ring_t *ring,
    const __half *chunk_k, const __half *chunk_v,
    int chunk_tokens, cudaStream_t stream) {
  if (!ring || chunk_tokens <= 0 || chunk_tokens > ring->cap_tokens) return -1;
  const long total = (long)ring->n_heads * chunk_tokens * ring->head_dim;
  k_kv_ring_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
      (__half *)ring->k_ring_d, (__half *)ring->v_ring_d,
      chunk_k, chunk_v, ring->n_heads, ring->cap_tokens, ring->head_dim,
      ring->write_pos, chunk_tokens);
  ring->write_pos = (ring->write_pos + chunk_tokens) % ring->cap_tokens;
  ring->valid_tokens += chunk_tokens;
  if (ring->valid_tokens > ring->cap_tokens) ring->valid_tokens = ring->cap_tokens;
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ===========================================================================
// 9. BF16/FP8 Weight Ingestion, TC im2col Conv2D, Cross-Attn & RF Schedule
//    (Consolidated from ec_kernels_v2.cu)
// ===========================================================================

__global__ void k_bf16_to_f16(const uint16_t *__restrict__ src, __half *__restrict__ dst, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(ec_bf16_to_f32_rn(src[i]));
}

extern "C" int ec_launch_bf16_to_f16(const uint16_t *src_bf16, __half *dst_f16, size_t n, cudaStream_t stream) {
  if (!src_bf16 || !dst_f16 || n == 0) return -1;
  k_bf16_to_f16<<<(int)((n + 255) / 256), 256, 0, stream>>>(src_bf16, dst_f16, n);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_fp8_to_f16(const uint8_t *__restrict__ src, __half *__restrict__ dst, size_t n, float scale) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(ec_fp8_e4m3_to_f32_d(src[i]) * scale);
}

extern "C" int ec_launch_fp8_to_f16(const uint8_t *src_fp8, __half *dst_f16, size_t n, float scale, cudaStream_t stream) {
  if (!src_fp8 || !dst_f16 || n == 0) return -1;
  k_fp8_to_f16<<<(int)((n + 255) / 256), 256, 0, stream>>>(src_fp8, dst_f16, n, scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void k_im2col_2d_f16(
    const float *__restrict__ x, __half *__restrict__ col,
    int Cin, int H, int W, int Kh, int Kw, int stride, int pad, int H_out, int W_out) {
  const int K = Cin * Kh * Kw;
  const long M = (long)H_out * W_out;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * K) return;
  const int m = (int)(idx / K), k = (int)(idx % K);
  const int ho = m / W_out, wo = m % W_out;
  const int kw = k % Kw, tmp = k / Kw, kh = tmp % Kh, ci = tmp / Kh;
  const int hi = ho * stride - pad + kh, wi = wo * stride - pad + kw;
  float v = (hi >= 0 && hi < H && wi >= 0 && wi < W) ? x[((long)ci * H + hi) * W + wi] : 0.0f;
  col[idx] = __float2half_rn(v);
}

__global__ void k_transpose_hw_c(const float *__restrict__ src_mc, float *__restrict__ dst_cm, int M, int C) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)M * C) return;
  dst_cm[idx] = src_mc[(long)(idx % M) * C + (idx / M)];
}

extern "C" int ec_launch_conv2d_tc(
    const float *x, const __half *w_f16, const float *bias,
    __half *col_f16, float *y_rowmajor_tmp, float *y,
    int Cin, int Cout, int H, int W, int Kh, int Kw, int stride, int pad,
    cudaStream_t stream) {
  const int H_out = (H + 2 * pad - Kh) / stride + 1;
  const int W_out = (W + 2 * pad - Kw) / stride + 1;
  if (H_out <= 0 || W_out <= 0) return -1;
  const int M = H_out * W_out, K = Cin * Kh * Kw;
  const long col_n = (long)M * K;
  k_im2col_2d_f16<<<(int)((col_n + 255) / 256), 256, 0, stream>>>(
      x, col_f16, Cin, H, W, Kh, Kw, stride, pad, H_out, W_out);
  if (ec_launch_gemm_f16(col_f16, w_f16, bias, nullptr, y_rowmajor_tmp, nullptr,
                         M, Cout, K, bias ? 1 : 0, stream) != 0)
    return -1;
  const long out_n = (long)M * Cout;
  k_transpose_hw_c<<<(int)((out_n + 255) / 256), 256, 0, stream>>>(y_rowmajor_tmp, y, M, Cout);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_launch_cross_attn(
    const __half *Q, const __half *K, const __half *V,
    int8_t *q_i8, int8_t *k_i8, float *q_sc, float *k_sc,
    float *O, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, ec_tier_t tier,
    cudaStream_t stream) {
  if (tier == EC_TIER_FAST && q_i8 && k_i8 && q_sc && k_sc) {
    return ec_launch_sage_attn_i8(Q, K, V, q_i8, k_i8, q_sc, k_sc, O, O_f16,
                                  n_q, n_kv, n_q_pad, n_kv_pad, n_heads, head_dim, scale, 0, stream);
  }
  return ec_launch_fa2_f16(Q, K, V, O, O_f16,
                           n_q, n_kv, n_q_pad, n_kv_pad, n_heads, head_dim, scale, 0, stream);
}

extern "C" void ec_rf_shifted_schedule(int n_steps, float shift, float *out_ts) {
  if (n_steps <= 0 || !out_ts) return;
  for (int i = 0; i <= n_steps; i++) {
    float t = 1.0f - (float)i / (float)n_steps;
    if (shift > 0.0f && shift != 1.0f) t = (shift * t) / (1.0f + (shift - 1.0f) * t);
    out_ts[i] = t;
  }
}

// ===========================================================================
// 10. Wave 5: 5x-12x Realtime Primitives (100% Zero-Spill sm_80..sm_120)
//     - W4A8 Packed INT4-Weight x INT8-Act IMMA (SHL+LOP3 unpack -> m16n8k32)
//     - SageAttention-2 (Smooth-Q/K + INT8 IMMA + FP16 HMMA) + SpargeAttn 16x16
//     - TC-Accelerated 3D Causal Video VAE Conv (FP16 HMMA Implicit-GEMM)
//     - Fast Realtime Latent Preview (TAEF1 2D / TAEHV 3D Tiny-AE -> RGB8)
// ===========================================================================

// 10A. W4A8 Per-Group-64 INT4 Weight Quantizer (group-major scales [K/64, rows])
__global__ void __launch_bounds__(256) k_quant_w4_g64(
    const __half *__restrict__ src_f16,
    uint8_t *__restrict__ dst_i4, float *__restrict__ dst_sc,
    int rows, int cols) {
  const int ng = cols >> 6;
  const long total_g = (long)rows * ng;
  const long wid = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wid >= total_g) return;

  const int row = (int)(wid / ng);
  const int g   = (int)(wid % ng);
  const int sub = lane >> 4; // 0: k=[0..31], 1: k=[32..63]
  const int j   = lane & 15;
  const int k_lo = (g << 6) + (sub << 5) + j;
  const int k_hi = k_lo + 16;

  const __half *sr = src_f16 + (long)row * cols;
  const float v0 = __half2float(sr[k_lo]);
  const float v1 = __half2float(sr[k_hi]);
  float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));

  const float sc  = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
  const float inv = (amax > 1e-8f) ? (7.0f / amax) : 0.0f;
  if (lane == 0) dst_sc[(long)g * rows + row] = sc;

  int q0 = __float2int_rn(v0 * inv);
  int q1 = __float2int_rn(v1 * inv);
  if (q0 > 7) q0 = 7; else if (q0 < -7) q0 = -7;
  if (q1 > 7) q1 = 7; else if (q1 < -7) q1 = -7;
  dst_i4[(long)row * (cols >> 1) + (g << 5) + lane] =
      (uint8_t)(((q1 & 0x0F) << 4) | (q0 & 0x0F));
}

extern "C" int ec_launch_quant_w4_g64(
    const __half *src_f16, uint8_t *dst_i4, float *dst_sc,
    int rows, int cols, cudaStream_t stream) {
  if (!src_f16 || !dst_i4 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 63) != 0) return -1;
  const long total_g = (long)rows * (cols >> 6);
  const int grd = (int)((total_g + 7) / 8);
  k_quant_w4_g64<<<grd, 256, 0, stream>>>(src_f16, dst_i4, dst_sc, rows, cols);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Fast PTX SHL + LOP3.LUT (0xC0 = A & B) register unpack: 8x signed int4 -> 2x (4x int8 * 16)
static __device__ __forceinline__ void ec_unpack_i4x8_lop3(
    uint32_t packed, uint32_t &b0, uint32_t &b1) {
  const uint32_t sh = packed << 4;
  asm("lop3.b32 %0, %1, 0xF0F0F0F0, 0, 0xC0;\n" : "=r"(b0) : "r"(sh));
  asm("lop3.b32 %0, %1, 0xF0F0F0F0, 0, 0xC0;\n" : "=r"(b1) : "r"(packed));
}

// 10B. High-Throughput 2-Stage cp.async + ldmatrix.x4 + LOP3 Unpack W4A8 IMMA GEMM
//      BM=64, BN=64, BK=64 (128 threads, 4 blocks/SM = 16 warps/SM, L2 CTA swizzle,
//      bank-conflict-free SW_STR=48B sW, single wp unpack shared across mi=0,1 -> 0 B spill!)
__global__ void __launch_bounds__(128, 4) k_gemm_w4a8_64x64(
    const int8_t *__restrict__ X, const float *__restrict__ x_sc,
    const uint8_t *__restrict__ W_i4, const float *__restrict__ w_sc,
    const float *__restrict__ bias, const float *__restrict__ res,
    float *__restrict__ Y_f32, __half *__restrict__ Y_f16,
    int M, int N, int K, int epilogue) {
  constexpr int BM = 64, BN = 64, BK = 64, SW_STR = 48; // 48B stride => 0 bank conflicts on ldmatrix.x4!
  __shared__ __align__(16) int8_t  sX[2][BM * BK];       // 8192 B
  __shared__ __align__(16) uint8_t sW[2][BN * SW_STR];   // 6144 B
  __shared__ __align__(16) float   sWsc[2][BN];          //  512 B (total 14,848 B -> 4 blocks/SM!)

  // L2-friendly CTA group swizzle (GRP=8 M-tiles per N-column sweep)
  const int n_tiles = gridDim.x, m_tiles = gridDim.y;
  const int lin = blockIdx.y * n_tiles + blockIdx.x;
  constexpr int GRP = 8;
  const int tiles_per_grp = GRP * n_tiles;
  const int grp_id  = lin / tiles_per_grp;
  const int first_m = grp_id * GRP;
  const int grp_m   = (m_tiles - first_m < GRP) ? (m_tiles - first_m) : GRP;
  const int in_grp  = lin % tiles_per_grp;
  const int m0 = (first_m + (in_grp % grp_m)) * BM;
  const int n0 = (in_grp / grp_m) * BN;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, mat_id = lane >> 3, r_in_m = lane & 7;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const int xr0 = tid >> 2,         xc0_16 = tid & 3,         xc0 = xc0_16 * 16;
  const int xr1 = (tid + 128) >> 2, xc1_16 = (tid + 128) & 3, xc1 = xc1_16 * 16;
  const int off_x0 = ec_swiz64_b(xr0, xc0_16), off_x1 = ec_swiz64_b(xr1, xc1_16);
  const int gm0 = m0 + xr0, gm1 = m0 + xr1;
  const int px0 = (gm0 < M), px1 = (gm1 < M);

  const int wr  = tid >> 1, wc16 = tid & 1;
  const int gn_w = n0 + wr;
  const int pw   = (gn_w < N);
  const int off_w = wr * SW_STR + wc16 * 16;
  const int a_r0 = wm + (mat_id & 1) * 8 + r_in_m;
  const int n_k = K >> 6, K_half = K >> 1;

  ec_cp_async_16(sX[0] + off_x0, px0 ? (X + (long)gm0 * K + xc0) : X, px0);
  ec_cp_async_16(sX[0] + off_x1, px1 ? (X + (long)gm1 * K + xc1) : X, px1);
  ec_cp_async_16(sW[0] + off_w,  pw  ? (W_i4 + (long)gn_w * K_half + wc16 * 16) : W_i4, pw);
  if (tid < 64) sWsc[0][tid] = (n0 + tid < N) ? w_sc[n0 + tid] : 0.0f;
  ec_cp_async_commit();

  int cur = 0;
  for (int ki = 0; ki < n_k; ki++) {
    const int nxt = cur ^ 1;
    if (ki + 1 < n_k) {
      const int k_pf = (ki + 1) << 6, kw_pf = (ki + 1) << 5;
      ec_cp_async_16(sX[nxt] + off_x0, px0 ? (X + (long)gm0 * K + k_pf + xc0) : X, px0);
      ec_cp_async_16(sX[nxt] + off_x1, px1 ? (X + (long)gm1 * K + k_pf + xc1) : X, px1);
      ec_cp_async_16(sW[nxt] + off_w,  pw  ? (W_i4 + (long)gn_w * K_half + kw_pf + wc16 * 16) : W_i4, pw);
      if (tid < 64) sWsc[nxt][tid] = (n0 + tid < N) ? w_sc[(long)(ki + 1) * N + n0 + tid] : 0.0f;
      ec_cp_async_commit();
      ec_cp_async_wait<1>();
    } else {
      ec_cp_async_wait<0>();
    }
    __syncthreads();

    const int8_t *curX = sX[cur];
    const uint8_t *curW = sW[cur];
    const float *curWsc = sWsc[cur];

    uint32_t af00[4], af01[4], af10[4], af11[4];
    ec_ldmatrix_x4(af00, curX + ec_swiz64_b(a_r0,      (mat_id >> 1)));
    ec_ldmatrix_x4(af10, curX + ec_swiz64_b(a_r0 + 16, (mat_id >> 1)));
    ec_ldmatrix_x4(af01, curX + ec_swiz64_b(a_r0,      2 + (mat_id >> 1)));
    ec_ldmatrix_x4(af11, curX + ec_swiz64_b(a_r0 + 16, 2 + (mat_id >> 1)));

    #pragma unroll
    for (int np = 0; np < 2; np++) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      const int b_row = wn + (nt0 + (mat_id >> 1)) * 8 + r_in_m;
      uint32_t wp[4];
      ec_ldmatrix_x4(wp, curW + b_row * SW_STR + (mat_id & 1) * 16);
      {
        int32_t i0[4] = {0, 0, 0, 0}, i1[4] = {0, 0, 0, 0};
        uint32_t b0, b1;
        ec_unpack_i4x8_lop3(wp[0], b0, b1); ec_mma_s8(i0, af00, b0, b1); ec_mma_s8(i1, af10, b0, b1);
        ec_unpack_i4x8_lop3(wp[1], b0, b1); ec_mma_s8(i0, af01, b0, b1); ec_mma_s8(i1, af11, b0, b1);
        const int c0 = wn + nt0 * 8 + 2 * t;
        const float ws0 = curWsc[c0], ws1 = curWsc[c0 + 1];
        acc[0][nt0][0] = fmaf((float)i0[0], ws0, acc[0][nt0][0]); acc[0][nt0][1] = fmaf((float)i0[1], ws1, acc[0][nt0][1]);
        acc[0][nt0][2] = fmaf((float)i0[2], ws0, acc[0][nt0][2]); acc[0][nt0][3] = fmaf((float)i0[3], ws1, acc[0][nt0][3]);
        acc[1][nt0][0] = fmaf((float)i1[0], ws0, acc[1][nt0][0]); acc[1][nt0][1] = fmaf((float)i1[1], ws1, acc[1][nt0][1]);
        acc[1][nt0][2] = fmaf((float)i1[2], ws0, acc[1][nt0][2]); acc[1][nt0][3] = fmaf((float)i1[3], ws1, acc[1][nt0][3]);
      }
      {
        int32_t i0[4] = {0, 0, 0, 0}, i1[4] = {0, 0, 0, 0};
        uint32_t b0, b1;
        ec_unpack_i4x8_lop3(wp[2], b0, b1); ec_mma_s8(i0, af00, b0, b1); ec_mma_s8(i1, af10, b0, b1);
        ec_unpack_i4x8_lop3(wp[3], b0, b1); ec_mma_s8(i0, af01, b0, b1); ec_mma_s8(i1, af11, b0, b1);
        const int c0 = wn + nt1 * 8 + 2 * t;
        const float ws0 = curWsc[c0], ws1 = curWsc[c0 + 1];
        acc[0][nt1][0] = fmaf((float)i0[0], ws0, acc[0][nt1][0]); acc[0][nt1][1] = fmaf((float)i0[1], ws1, acc[0][nt1][1]);
        acc[0][nt1][2] = fmaf((float)i0[2], ws0, acc[0][nt1][2]); acc[0][nt1][3] = fmaf((float)i0[3], ws1, acc[0][nt1][3]);
        acc[1][nt1][0] = fmaf((float)i1[0], ws0, acc[1][nt1][0]); acc[1][nt1][1] = fmaf((float)i1[1], ws1, acc[1][nt1][1]);
        acc[1][nt1][2] = fmaf((float)i1[2], ws0, acc[1][nt1][2]); acc[1][nt1][3] = fmaf((float)i1[3], ws1, acc[1][nt1][3]);
      }
    }
    __syncthreads();
    cur = nxt;
  }

  float sx[4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int h8 = 0; h8 < 2; h8++) {
      const int r = m0 + wm + mi * 16 + g + 8 * h8;
      sx[mi * 2 + h8] = (r < M) ? (x_sc[r] * 0.0625f) : 0.0f;
    }

  #pragma unroll
  for (int ni = 0; ni < 4; ni++) {
    const int col = n0 + wn + ni * 8 + 2 * t;
    if (col >= N) continue;
    const bool col1_ok = (col + 1 < N);
    const float b0 = (epilogue >= 1 && bias) ? bias[col] : 0.0f;
    const float b1 = (epilogue >= 1 && bias && col1_ok) ? bias[col + 1] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
      #pragma unroll
      for (int h8 = 0; h8 < 2; h8++) {
        const int r = m0 + wm + mi * 16 + g + 8 * h8;
        if (r >= M) continue;
        const float xs = sx[mi * 2 + h8];
        const long off = (long)r * N + col;
        float v0 = fmaf(acc[mi][ni][2 * h8 + 0], xs, b0);
        float v1 = fmaf(acc[mi][ni][2 * h8 + 1], xs, b1);
        if (epilogue == 2) { v0 = ec_silu(v0); v1 = ec_silu(v1); }
        else if (epilogue == 3) { v0 = ec_gelu_tanh(v0); v1 = ec_gelu_tanh(v1); }
        else if (epilogue == 4 && res) { v0 += res[off]; if (col1_ok) v1 += res[off + 1]; }
        if (col1_ok && ((N & 1) == 0)) {
          if (Y_f32) {
            if ((((uintptr_t)(Y_f32 + off)) & 7u) == 0) *(float2 *)(Y_f32 + off) = make_float2(v0, v1);
            else { Y_f32[off] = v0; Y_f32[off + 1] = v1; }
          }
          if (Y_f16) {
            if ((((uintptr_t)(Y_f16 + off)) & 3u) == 0) *(__half2 *)(Y_f16 + off) = __floats2half2_rn(v0, v1);
            else { Y_f16[off] = __float2half_rn(v0); Y_f16[off + 1] = __float2half_rn(v1); }
          }
        } else {
          if (Y_f32) { Y_f32[off] = v0; if (col1_ok) Y_f32[off + 1] = v1; }
          if (Y_f16) { Y_f16[off] = __float2half_rn(v0); if (col1_ok) Y_f16[off + 1] = __float2half_rn(v1); }
        }
      }
    }
  }
}

extern "C" int ec_launch_gemm_w4a8(
    const int8_t *X_i8, const float *x_sc,
    const uint8_t *W_i4, const float *w_sc,
    const float *bias, const float *res,
    float *Y_f32, __half *Y_f16,
    int M, int N, int K, int epilogue, cudaStream_t stream) {
  if (!X_i8 || !x_sc || !W_i4 || !w_sc || (!Y_f32 && !Y_f16) ||
      M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0)
    return -1;
  if ((((uintptr_t)X_i8 | (uintptr_t)W_i4) & 15u) != 0) return -1;
  dim3 grd((N + 63) / 64, (M + 63) / 64);
  k_gemm_w4a8_64x64<<<grd, 128, 0, stream>>>(
      X_i8, x_sc, W_i4, w_sc, bias, res, Y_f32, Y_f16, M, N, K, epilogue);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// 10C. SageAttention-2 (Smooth-Q + Smooth-K + Exact Mean Bias + INT8 IMMA Q*K^T + FP16 HMMA P*V)
//      + SpargeAttn 16x16 Block-Importance Mask & Tile-Skipping Engine
__global__ void __launch_bounds__(256) k_sage2_qk_mean(
    const __half *__restrict__ Q, const __half *__restrict__ K,
    float *__restrict__ k_mean, float *__restrict__ q_mean,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad, int n_heads, int D) {
  const int h = blockIdx.x;
  const int d = blockIdx.y * 32 + (threadIdx.x & 31);
  const int is_q = blockIdx.z;
  if (h >= n_heads || d >= D) return;
  const int warp = threadIdx.x >> 5;
  const int n_tok = is_q ? n_q : n_kv;
  const int n_pad = is_q ? n_q_pad : n_kv_pad;
  const __half *src = (is_q ? Q : K) + (long)h * n_pad * D + d;
  float sum = 0.0f;
  for (int t = warp; t < n_tok; t += 8) sum += __half2float(src[(long)t * D]);
  __shared__ float sm[8][32];
  sm[warp][threadIdx.x & 31] = sum;
  __syncthreads();
  if (warp == 0) {
    float tot = sm[0][threadIdx.x] + sm[1][threadIdx.x] + sm[2][threadIdx.x] + sm[3][threadIdx.x] +
                sm[4][threadIdx.x] + sm[5][threadIdx.x] + sm[6][threadIdx.x] + sm[7][threadIdx.x];
    float *dst = is_q ? q_mean : k_mean;
    dst[(long)h * D + d] = (n_tok > 0) ? (tot / (float)n_tok) : 0.0f;
  }
}

__global__ void __launch_bounds__(256) k_sage2_smooth_quant(
    const __half *__restrict__ Q, const __half *__restrict__ K,
    const float *__restrict__ q_mean, const float *__restrict__ k_mean,
    int8_t *__restrict__ q_i8, float *__restrict__ q_sc,
    int8_t *__restrict__ k_i8, float *__restrict__ k_sc, float *__restrict__ k_bias,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad, int n_heads, int D, float scale_l2) {
  const int is_k = blockIdx.y;
  const long row = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int n_tok = is_k ? n_kv : n_q;
  const int n_pad = is_k ? n_kv_pad : n_q_pad;
  if (row >= (long)n_heads * n_pad) return;

  const int h = (int)(row / n_pad);
  const int t = (int)(row % n_pad);
  const __half *sr = (is_k ? K : Q) + row * D;
  int8_t *dr = (is_k ? k_i8 : q_i8) + row * D;
  float  *ds = is_k ? k_sc : q_sc;

  if (t >= n_tok) {
    if (lane == 0) {
      ds[row] = 0.0f;
      if (is_k) k_bias[row] = 0.0f;
    }
    for (int d = lane; d < D; d += 32) dr[d] = 0;
    return;
  }

  const float *mn  = (is_k ? k_mean : q_mean) + (long)h * D;
  const float *qmn = q_mean + (long)h * D;
  float vf[4];
  float amax = 0.0f;
  float qm_dot = 0.0f;
  const int n_it = (D + 31) >> 5; // 2 for D=64, 4 for D=128
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    const int d = lane + (i << 5);
    if (d < D) {
      float v = __half2float(sr[d]) - mn[d];
      vf[i] = v;
      amax = fmaxf(amax, fabsf(v));
      if (is_k) qm_dot = fmaf(v, qmn[d], qm_dot);
    } else {
      vf[i] = 0.0f;
    }
  }
  (void)n_it;
  amax = warp_reduce_max(amax);
  if (is_k) qm_dot = warp_reduce_sum(qm_dot);

  const float sc  = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
  const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  if (lane == 0) {
    ds[row] = sc;
    if (is_k) k_bias[row] = qm_dot * scale_l2;
  }
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    const int d = lane + (i << 5);
    if (d < D) {
      int q = __float2int_rn(vf[i] * inv);
      if (q > 127) q = 127; else if (q < -127) q = -127;
      dr[d] = (int8_t)q;
    }
  }
}

// Pool Q and K into 16-token mean centroids [H, n_b16, D] (1 warp per 16-token block)
__global__ void __launch_bounds__(256) k_sparge_pool16(
    const __half *__restrict__ Q, const __half *__restrict__ K,
    __half *__restrict__ Q16, __half *__restrict__ K16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad, int n_heads, int D) {
  const int is_k = blockIdx.z;
  const int h = blockIdx.y;
  const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int n_tok = is_k ? n_kv : n_q;
  const int n_pad = is_k ? n_kv_pad : n_q_pad;
  const int n_b = (n_tok + 15) >> 4;
  if (h >= n_heads || b >= n_b) return;

  const int t0 = b << 4;
  const int t1 = min(t0 + 16, n_tok);
  const float inv = 1.0f / (float)(t1 - t0);
  const __half *src = (is_k ? K : Q) + (long)h * n_pad * D;
  __half *dst = (is_k ? K16 : Q16) + ((long)h * n_b + b) * D;

  for (int d = lane; d < D; d += 32) {
    float s = 0.0f;
    for (int t = t0; t < t1; t++) s += __half2float(src[(long)t * D + d]);
    dst[d] = __float2half_rn(s * inv);
  }
}

// Compute 16x16 block-importance binary mask [H, n_qb, n_kb] with exact parallel binary-search threshold
__global__ void __launch_bounds__(128) k_sparge_mask_16(
    const __half *__restrict__ Q16, const __half *__restrict__ K16,
    uint8_t *__restrict__ mask_out,
    int n_q, int n_kv, int n_qb, int n_kb, int n_heads, int D,
    float scale, float keep_ratio, int block_causal_size) {
  const int qb = blockIdx.x;
  const int h  = blockIdx.y;
  if (qb >= n_qb || h >= n_heads) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sQ[128];
  __shared__ float sSc[512];
  __shared__ float sMin[4], sMax[4];
  __shared__ int   sCnt[4];

  const __half *qptr = Q16 + ((long)h * n_qb + qb) * D;
  if (tid < D) sQ[tid] = __half2float(qptr[tid]);
  __syncthreads();

  int kv_lim = n_kv;
  if (block_causal_size > 0) {
    const int last_q = min(qb * 16 + 15, n_q - 1);
    kv_lim = min(n_kv, ((last_q / block_causal_size) + 1) * block_causal_size);
  }
  const int kb_lim = (kv_lim + 15) >> 4;
  const __half *kh = K16 + (long)h * n_kb * D;
  uint8_t *mrow = mask_out + ((long)h * n_qb + qb) * n_kb;

  // Process n_kb in chunks of 512 (covers up to N=8192 in a single pass!)
  for (int kb_base = 0; kb_base < n_kb; kb_base += 512) {
    const int c_len = min(512, n_kb - kb_base);
    int c_valid = kb_lim - kb_base;
    if (c_valid < 0) c_valid = 0;
    if (c_valid > c_len) c_valid = c_len;

    if (c_valid == 0) {
      for (int i = tid; i < c_len; i += 128) mrow[kb_base + i] = 0;
      continue;
    }

    float lmin = 1e30f, lmax = -1e30f;
    for (int i = warp; i < c_len; i += 4) {
      float sc = -1e30f;
      if (i < c_valid) {
        const __half *kp = kh + (long)(kb_base + i) * D;
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) dot = fmaf(sQ[d], __half2float(kp[d]), dot);
        dot = warp_reduce_sum(dot);
        sc = dot * scale;
      }
      if (lane == 0) {
        sSc[i] = sc;
        if (i < c_valid) {
          lmin = fminf(lmin, sc);
          lmax = fmaxf(lmax, sc);
        }
      }
    }
    if (lane == 0) { sMin[warp] = lmin; sMax[warp] = lmax; }
    __syncthreads();

    float lo = fminf(fminf(sMin[0], sMin[1]), fminf(sMin[2], sMin[3]));
    float hi = fmaxf(fmaxf(sMax[0], sMax[1]), fmaxf(sMax[2], sMax[3]));
    const int want_keep = max(1, (int)ceilf(keep_ratio * (float)c_valid));

    // 7-iteration parallel binary search for exact quantile threshold
    for (int it = 0; it < 7; it++) {
      const float mid = 0.5f * (lo + hi);
      int cnt = 0;
      for (int i = tid; i < c_valid; i += 128) {
        if (sSc[i] >= mid) cnt++;
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
      if (lane == 0) sCnt[warp] = cnt;
      __syncthreads();
      const int tot = sCnt[0] + sCnt[1] + sCnt[2] + sCnt[3];
      if (tot > want_keep) lo = mid;
      else hi = mid;
      __syncthreads();
    }
    const float g_max = fmaxf(fmaxf(sMax[0], sMax[1]), fmaxf(sMax[2], sMax[3]));
    // Hybrid peak-margin + quantile threshold: drop provably negligible K-blocks (>5.5 logits below peak,
    // exp(-5.5)=0.004) coherently across all warps in the CTA while always preserving local & top blocks!
    const float tau = fmaxf(0.5f * (lo + hi), g_max - 5.5f);

    for (int i = tid; i < c_len; i += 128) {
      const int kb = kb_base + i;
      const int is_local = (kb >= qb - 1 && kb <= qb + 1);
      mrow[kb] = (i < c_valid && (sSc[i] >= tau || is_local)) ? 1u : 0u;
    }
    __syncthreads();
  }
}

// High-Throughput BM=128 (8-warp) Dense SageAttention-2 (Smooth-Q/K + k_bias + INT8 IMMA + FP16 HMMA)
__global__ void __launch_bounds__(256) k_sage_attn2_bm128_d128(
    const int8_t *__restrict__ Qi, const float *__restrict__ Qs,
    const int8_t *__restrict__ Ki, const float *__restrict__ Ks, const float *__restrict__ Kbias,
    const __half *__restrict__ V,
    float *__restrict__ O, __half *__restrict__ O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, float scale) {
  constexpr int D = 128, KC8 = 4, DT = 16, LK8 = 144, LV_ROW = 136;
  __shared__ __align__(16) int8_t sK8[2][64 * LK8];
  __shared__ __align__(16) __half sV[64 * LV_ROW];
  __shared__ float sKsc[2][64];
  __shared__ float sKbias[2][64];

  const int hh     = blockIdx.y;
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int qr     = blockIdx.x * 128 + warp * 16;
  const int E      = n_heads * D;

  const int8_t *qg  = Qi    + (long)hh * n_q_pad * D;
  const float  *qsg = Qs    + (long)hh * n_q_pad;
  const int8_t *kg  = Ki    + (long)hh * n_kv_pad * D;
  const float  *ksg = Ks    + (long)hh * n_kv_pad;
  const float  *kbg = Kbias + (long)hh * n_kv_pad;
  const __half *vg  = V     + (long)hh * n_kv_pad * D;

  const int r0 = min(qr + g,     n_q_pad - 1);
  const int r8 = min(qr + g + 8, n_q_pad - 1);
  const float scale_l2 = scale * 1.44269504088896340736f;
  const float qs0 = (qr + g < n_q)     ? (qsg[r0] * scale_l2) : 0.0f;
  const float qs1 = (qr + g + 8 < n_q) ? (qsg[r8] * scale_l2) : 0.0f;

  uint32_t qa[KC8][4];
  {
    const int8_t *q0p = qg + (long)r0 * D;
    const int8_t *q8p = qg + (long)r8 * D;
    #pragma unroll
    for (int kc = 0; kc < KC8; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0p + kc * 32 + 4 * t);
      qa[kc][1] = *(const uint32_t *)(q8p + kc * 32 + 4 * t);
      qa[kc][2] = *(const uint32_t *)(q0p + kc * 32 + 16 + 4 * t);
      qa[kc][3] = *(const uint32_t *)(q8p + kc * 32 + 16 + 4 * t);
    }
  }

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;

  const int kr0 = tid >> 3,         kc0 = (tid & 7) * 16;
  const int kr1 = (tid + 256) >> 3, kc1 = ((tid + 256) & 7) * 16;

  if (n_kv > 0) {
    const int pk0 = (kr0 < n_kv), pk1 = (kr1 < n_kv);
    ec_cp_async_16(sK8[0] + kr0 * LK8 + kc0, pk0 ? (kg + (long)kr0 * D + kc0) : kg, pk0);
    ec_cp_async_16(sK8[0] + kr1 * LK8 + kc1, pk1 ? (kg + (long)kr1 * D + kc1) : kg, pk1);
    if (tid < 64) {
      sKsc[0][tid]   = (tid < n_kv) ? ksg[tid] : 0.0f;
      sKbias[0][tid] = (tid < n_kv) ? kbg[tid] : 0.0f;
    }
    ec_cp_async_commit();
    ec_cp_async_wait<0>();
    __syncthreads();
  }

  const int ldm_r = lane & 15;
  int cur = 0;
  for (int kb = 0; kb < n_kv; kb += 64) {
    const int nxt = cur ^ 1;
    const int8_t *curK   = sK8[cur];
    const float  *curKsc = sKsc[cur];
    const float  *curKb  = sKbias[cur];
    const int k_next = kb + 64, has_next = (k_next < n_kv);

    #pragma unroll
    for (int vi = 0; vi < 4; vi++) {
      const int vidx = tid + vi * 256;
      const int vr = vidx >> 4, vc = (vidx & 15) * 8;
      const int pv = (kb + vr < n_kv);
      ec_cp_async_16(sV + vr * LV_ROW + vc, pv ? (vg + (long)(kb + vr) * D + vc) : vg, pv);
    }
    ec_cp_async_commit();

    #pragma unroll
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
        for (int kc = 0; kc < KC8; kc++) {
          uint32_t kb_f[4];
          ec_ldmatrix_x4(kb_f, curK + b_row * LK8 + kc * 32 + c_off);
          ec_mma_s8(si0, qa[kc], kb_f[0], kb_f[1]);
          ec_mma_s8(si1, qa[kc], kb_f[2], kb_f[3]);
        }
        const int kl0 = nt0 * 8 + 2 * t;
        const float ks00 = curKsc[kl0], ks01 = curKsc[kl0 + 1];
        s[2 * np][0] = (kb + kl0     < n_kv) ? fmaf((float)si0[0], qs0 * ks00, curKb[kl0])     : -INFINITY;
        s[2 * np][1] = (kb + kl0 + 1 < n_kv) ? fmaf((float)si0[1], qs0 * ks01, curKb[kl0 + 1]) : -INFINITY;
        s[2 * np][2] = (kb + kl0     < n_kv) ? fmaf((float)si0[2], qs1 * ks00, curKb[kl0])     : -INFINITY;
        s[2 * np][3] = (kb + kl0 + 1 < n_kv) ? fmaf((float)si0[3], qs1 * ks01, curKb[kl0 + 1]) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[2 * np][0], s[2 * np][1]));
        mx1 = fmaxf(mx1, fmaxf(s[2 * np][2], s[2 * np][3]));

        const int kl1 = nt1 * 8 + 2 * t;
        const float ks10 = curKsc[kl1], ks11 = curKsc[kl1 + 1];
        s[2 * np + 1][0] = (kb + kl1     < n_kv) ? fmaf((float)si1[0], qs0 * ks10, curKb[kl1])     : -INFINITY;
        s[2 * np + 1][1] = (kb + kl1 + 1 < n_kv) ? fmaf((float)si1[1], qs0 * ks11, curKb[kl1 + 1]) : -INFINITY;
        s[2 * np + 1][2] = (kb + kl1     < n_kv) ? fmaf((float)si1[2], qs1 * ks10, curKb[kl1])     : -INFINITY;
        s[2 * np + 1][3] = (kb + kl1 + 1 < n_kv) ? fmaf((float)si1[3], qs1 * ks11, curKb[kl1 + 1]) : -INFINITY;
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
        pa[kc][0] = ec_pack_h2(p00, p01);
        pa[kc][1] = ec_pack_h2(p02, p03);
        pa[kc][2] = ec_pack_h2(p10, p11);
        pa[kc][3] = ec_pack_h2(p12, p13);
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
        ec_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
          const int pk0 = (k_next + kr0 < n_kv), pk1 = (k_next + kr1 < n_kv);
          ec_cp_async_16(sK8[nxt] + kr0 * LK8 + kc0, pk0 ? (kg + (long)(k_next + kr0) * D + kc0) : kg, pk0);
          ec_cp_async_16(sK8[nxt] + kr1 * LK8 + kc1, pk1 ? (kg + (long)(k_next + kr1) * D + kc1) : kg, pk1);
          if (tid < 64) {
            sKsc[nxt][tid]   = (k_next + tid < n_kv) ? ksg[k_next + tid] : 0.0f;
            sKbias[nxt][tid] = (k_next + tid < n_kv) ? kbg[k_next + tid] : 0.0f;
          }
          ec_cp_async_commit();
        }
      }

      #pragma unroll
      for (int kc = 0; kc < 2; kc++) {
        const __half *v_row = sV + ((hp * 2 + kc) * 16 + ldm_r) * LV_ROW;
        #pragma unroll
        for (int dt = 0; dt < DT; dt++) {
          uint32_t vb0, vb1;
          ec_ldmatrix_x2_trans(vb0, vb1, v_row + dt * 8);
          ec_mma_f16(o[dt], pa[kc], vb0, vb1);
        }
      }
    }

    if (has_next) {
      ec_cp_async_wait<0>();
      __syncthreads();
    }
    cur = nxt;
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int half8 = 0; half8 < 2; half8++) {
    const int q = qr + g + 8 * half8;
    if (q >= n_q) continue;
    const float inv = half8 ? inv1 : inv0;
    float *d = O + (long)q * E + hh * D;
    __half *dq = O_f16 ? (O_f16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * half8] * inv;
      const float v1 = o[dt][2 * half8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      *(float2 *)(d + col) = make_float2(v0, v1);
      if (dq) *(__half2 *)(dq + col) = __floats2half2_rn(v0, v1);
    }
  }
}

// Block-Sparse / Block-Causal SageAttention-2 (BM=64, 4 warps = 128 threads, D=64 or 128)
// Skips masked 64-token KV tiles completely at CTA level AND masked 16-token Q-blocks at warp level!
template <int D>
__global__ void __launch_bounds__(128, 2) k_sage_attn2_sparge(
    const int8_t *__restrict__ Qi, const float *__restrict__ Qs,
    const int8_t *__restrict__ Ki, const float *__restrict__ Ks, const float *__restrict__ Kbias,
    const __half *__restrict__ V,
    const uint8_t *__restrict__ sparge_mask16,
    float *__restrict__ O, __half *__restrict__ O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, float scale, int block_causal_size) {
  constexpr int KC8 = D / 32;
  constexpr int DT  = D / 8;
  constexpr int LK8 = D + 16;
  constexpr int LV_ROW = D + 8;

  __shared__ __align__(16) int8_t sK8[64 * LK8];
  __shared__ __align__(16) __half sV[64 * LV_ROW];
  __shared__ float sKsc[64];
  __shared__ float sKbias[64];
  __shared__ uint32_t sWact[4];

  const int hh     = blockIdx.y;
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int g      = lane >> 2;
  const int t      = lane & 3;
  const int mat_id = lane >> 3;
  const int r_in_m = lane & 7;
  const int qr     = blockIdx.x * 64 + warp * 16;
  const int E      = n_heads * D;

  const int8_t *qg  = Qi    + (long)hh * n_q_pad * D;
  const float  *qsg = Qs    + (long)hh * n_q_pad;
  const int8_t *kg  = Ki    + (long)hh * n_kv_pad * D;
  const float  *ksg = Ks    + (long)hh * n_kv_pad;
  const float  *kbg = Kbias + (long)hh * n_kv_pad;
  const __half *vg  = V     + (long)hh * n_kv_pad * D;

  int kv_limit_blk = n_kv;
  int kv_lim0 = n_kv, kv_lim1 = n_kv;
  if (block_causal_size > 0) {
    const int max_q_blk = min(blockIdx.x * 64 + 63, n_q - 1);
    kv_limit_blk = min(n_kv, ((max_q_blk / block_causal_size) + 1) * block_causal_size);
    const int q0 = qr + g, q1 = qr + g + 8;
    kv_lim0 = (q0 < n_q) ? min(n_kv, ((q0 / block_causal_size) + 1) * block_causal_size) : 0;
    kv_lim1 = (q1 < n_q) ? min(n_kv, ((q1 / block_causal_size) + 1) * block_causal_size) : 0;
  }

  const int r0 = min(qr + g,     n_q_pad - 1);
  const int r8 = min(qr + g + 8, n_q_pad - 1);
  const float scale_l2 = scale * 1.44269504088896340736f;
  const float qs0 = (qr + g < n_q)     ? (qsg[r0] * scale_l2) : 0.0f;
  const float qs1 = (qr + g + 8 < n_q) ? (qsg[r8] * scale_l2) : 0.0f;

  uint32_t qa[KC8][4];
  {
    const int8_t *q0p = qg + (long)r0 * D;
    const int8_t *q8p = qg + (long)r8 * D;
    #pragma unroll
    for (int kc = 0; kc < KC8; kc++) {
      qa[kc][0] = *(const uint32_t *)(q0p + kc * 32 + 4 * t);
      qa[kc][1] = *(const uint32_t *)(q8p + kc * 32 + 4 * t);
      qa[kc][2] = *(const uint32_t *)(q0p + kc * 32 + 16 + 4 * t);
      qa[kc][3] = *(const uint32_t *)(q8p + kc * 32 + 16 + 4 * t);
    }
  }

  float o[DT][4];
  #pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float M0 = -FLT_MAX * 0.5f, M1 = -FLT_MAX * 0.5f, l0 = 0.0f, l1 = 0.0f;

  const int n_qb16 = (n_q  + 15) >> 4;
  const int n_kb16 = (n_kv + 15) >> 4;
  const int my_qb16 = blockIdx.x * 4 + warp;
  const uint8_t *my_mrow = (sparge_mask16 && my_qb16 < n_qb16)
                               ? (sparge_mask16 + ((long)hh * n_qb16 + my_qb16) * n_kb16)
                               : nullptr;
  const int ldm_r = lane & 15;

  for (int kb = 0; kb < kv_limit_blk; kb += 64) {
    uint32_t wmask = 0xFu;
    if (sparge_mask16) {
      wmask = 0u;
      if (my_mrow) {
        const int kb16 = kb >> 4;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          if (kb16 + j < n_kb16 && my_mrow[kb16 + j]) wmask |= (1u << j);
        }
      }
      if (lane == 0) sWact[warp] = wmask;
      __syncthreads();
      if ((sWact[0] | sWact[1] | sWact[2] | sWact[3]) == 0u) continue;
    }

    // Active KV tile: cooperative cp.async load of K_i8[64, D], Ksc, Kbias, and V_f16[64, D]
    constexpr int K8_CHUNKS = D / 16;
    for (int i = tid; i < 64 * K8_CHUNKS; i += 128) {
      const int r = i / K8_CHUNKS, c = (i % K8_CHUNKS) * 16;
      const int pk = (kb + r < n_kv);
      ec_cp_async_16(sK8 + r * LK8 + c, pk ? (kg + (long)(kb + r) * D + c) : kg, pk);
    }
    if (tid < 64) {
      sKsc[tid]   = (kb + tid < n_kv) ? ksg[kb + tid] : 0.0f;
      sKbias[tid] = (kb + tid < n_kv) ? kbg[kb + tid] : 0.0f;
    }
    for (int i = tid; i < 64 * DT; i += 128) {
      const int r = i / DT, c = (i % DT) * 8;
      const int pv = (kb + r < n_kv);
      ec_cp_async_16(sV + r * LV_ROW + c, pv ? (vg + (long)(kb + r) * D + c) : vg, pv);
    }
    ec_cp_async_commit();
    ec_cp_async_wait<0>();
    __syncthreads();

    if (wmask != 0u) {
      #pragma unroll
      for (int hp = 0; hp < 2; hp++) {
        // Skip entire 32-col half if neither 16-token K-block in this half is active for this warp!
        if (sparge_mask16 && ((wmask >> (hp * 2)) & 3u) == 0u) continue;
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
          for (int kc = 0; kc < KC8; kc++) {
            uint32_t kb_f[4];
            ec_ldmatrix_x4(kb_f, sK8 + b_row * LK8 + kc * 32 + c_off);
            ec_mma_s8(si0, qa[kc], kb_f[0], kb_f[1]);
            ec_mma_s8(si1, qa[kc], kb_f[2], kb_f[3]);
          }
          const bool sub_on = !sparge_mask16 || (((wmask >> (hp * 2 + np)) & 1u) != 0u);
          const int kl0 = nt0 * 8 + 2 * t;
          const float ks00 = sKsc[kl0], ks01 = sKsc[kl0 + 1];
          const float kb00 = sKbias[kl0], kb01 = sKbias[kl0 + 1];
          s[2 * np][0] = (sub_on && kb + kl0     < kv_lim0) ? fmaf((float)si0[0], qs0 * ks00, kb00) : -INFINITY;
          s[2 * np][1] = (sub_on && kb + kl0 + 1 < kv_lim0) ? fmaf((float)si0[1], qs0 * ks01, kb01) : -INFINITY;
          s[2 * np][2] = (sub_on && kb + kl0     < kv_lim1) ? fmaf((float)si0[2], qs1 * ks00, kb00) : -INFINITY;
          s[2 * np][3] = (sub_on && kb + kl0 + 1 < kv_lim1) ? fmaf((float)si0[3], qs1 * ks01, kb01) : -INFINITY;
          mx0 = fmaxf(mx0, fmaxf(s[2 * np][0], s[2 * np][1]));
          mx1 = fmaxf(mx1, fmaxf(s[2 * np][2], s[2 * np][3]));

          const int kl1 = nt1 * 8 + 2 * t;
          const float ks10 = sKsc[kl1], ks11 = sKsc[kl1 + 1];
          const float kb10 = sKbias[kl1], kb11 = sKbias[kl1 + 1];
          s[2 * np + 1][0] = (sub_on && kb + kl1     < kv_lim0) ? fmaf((float)si1[0], qs0 * ks10, kb10) : -INFINITY;
          s[2 * np + 1][1] = (sub_on && kb + kl1 + 1 < kv_lim0) ? fmaf((float)si1[1], qs0 * ks11, kb11) : -INFINITY;
          s[2 * np + 1][2] = (sub_on && kb + kl1     < kv_lim1) ? fmaf((float)si1[2], qs1 * ks10, kb10) : -INFINITY;
          s[2 * np + 1][3] = (sub_on && kb + kl1 + 1 < kv_lim1) ? fmaf((float)si1[3], qs1 * ks11, kb11) : -INFINITY;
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
          pa[kc][0] = ec_pack_h2(p00, p01);
          pa[kc][1] = ec_pack_h2(p02, p03);
          pa[kc][2] = ec_pack_h2(p10, p11);
          pa[kc][3] = ec_pack_h2(p12, p13);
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
        for (int kc = 0; kc < 2; kc++) {
          const __half *v_row = sV + ((hp * 2 + kc) * 16 + ldm_r) * LV_ROW;
          #pragma unroll
          for (int dt = 0; dt < DT; dt++) {
            uint32_t vb0, vb1;
            ec_ldmatrix_x2_trans(vb0, vb1, v_row + dt * 8);
            ec_mma_f16(o[dt], pa[kc], vb0, vb1);
          }
        }
      }
    }
    __syncthreads();
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  #pragma unroll
  for (int half8 = 0; half8 < 2; half8++) {
    const int q = qr + g + 8 * half8;
    if (q >= n_q) continue;
    const float inv = half8 ? inv1 : inv0;
    float *d = O + (long)q * E + hh * D;
    __half *dq = O_f16 ? (O_f16 + (long)q * E + hh * D) : nullptr;
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      const float v0 = o[dt][2 * half8] * inv;
      const float v1 = o[dt][2 * half8 + 1] * inv;
      const int col = dt * 8 + 2 * t;
      *(float2 *)(d + col) = make_float2(v0, v1);
      if (dq) *(__half2 *)(dq + col) = __floats2half2_rn(v0, v1);
    }
  }
}

extern "C" int ec_launch_sparge_mask_f16(
    const __half *Q_h, const __half *K_h, uint8_t *mask_out,
    __half *pool_scratch_opt,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, float keep_ratio, int block_causal_size,
    cudaStream_t stream) {
  if (!Q_h || !K_h || !mask_out || n_q <= 0 || n_kv <= 0 || n_heads <= 0 ||
      head_dim <= 0 || head_dim > 128)
    return -1;
  const int n_qb = (n_q + 15) >> 4;
  const int n_kb = (n_kv + 15) >> 4;
  const size_t need_elems = (size_t)n_heads * (size_t)(n_qb + n_kb) * (size_t)head_dim;

  static __half *s_pool = nullptr;
  static size_t  s_pool_cap = 0;
  __half *pool = pool_scratch_opt;
  if (!pool) {
    if (need_elems > s_pool_cap) {
      if (s_pool) cudaFree(s_pool);
      if (cudaMalloc(&s_pool, need_elems * sizeof(__half)) != cudaSuccess) {
        s_pool = nullptr; s_pool_cap = 0; return -1;
      }
      s_pool_cap = need_elems;
    }
    pool = s_pool;
  }
  __half *Q16 = pool;
  __half *K16 = pool + (size_t)n_heads * (size_t)n_qb * (size_t)head_dim;

  const int max_b = (n_qb > n_kb) ? n_qb : n_kb;
  k_sparge_pool16<<<dim3((max_b + 7) / 8, n_heads, 2), 256, 0, stream>>>(
      Q_h, K_h, Q16, K16, n_q, n_kv, n_q_pad, n_kv_pad, n_heads, head_dim);

  float kr = keep_ratio;
  if (kr < 0.05f) kr = 0.05f;
  if (kr > 1.0f)  kr = 1.0f;
  k_sparge_mask_16<<<dim3(n_qb, n_heads), 128, 0, stream>>>(
      Q16, K16, mask_out, n_q, n_kv, n_qb, n_kb, n_heads, head_dim, scale, kr, block_causal_size);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_launch_sage_attn2_dit(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    int8_t *q_i8, int8_t *k_i8, float *q_sc, float *k_sc, float *sage2_buf,
    const uint8_t *sparge_mask16,
    float *O_f32, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int n_heads, int head_dim, float scale, int block_causal_size,
    cudaStream_t stream) {
  if (!Q_h || !K_h || !V_h || !q_i8 || !k_i8 || !q_sc || !k_sc || !sage2_buf ||
      (!O_f32 && !O_f16) || n_q <= 0 || n_kv <= 0 || n_heads <= 0)
    return -1;
  static int s_sage2_carve = 0;
  if (!s_sage2_carve) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
        cap_st == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(k_sage_attn2_bm128_d128, cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      s_sage2_carve = 1;
    }
  }

  float *k_mean = sage2_buf;
  float *q_mean = sage2_buf + (size_t)n_heads * (size_t)head_dim;
  float *k_bias = sage2_buf + (size_t)2 * (size_t)n_heads * (size_t)head_dim;

  const float scale_l2 = scale * 1.44269504088896340736f;
  k_sage2_qk_mean<<<dim3(n_heads, (head_dim + 31) / 32, 2), 256, 0, stream>>>(
      Q_h, K_h, k_mean, q_mean, n_q, n_kv, n_q_pad, n_kv_pad, n_heads, head_dim);

  const int max_rows = n_heads * ((n_q_pad > n_kv_pad) ? n_q_pad : n_kv_pad);
  k_sage2_smooth_quant<<<dim3((max_rows + 7) / 8, 2), 256, 0, stream>>>(
      Q_h, K_h, q_mean, k_mean, q_i8, q_sc, k_i8, k_sc, k_bias,
      n_q, n_kv, n_q_pad, n_kv_pad, n_heads, head_dim, scale_l2);

  if (head_dim == 128 && !sparge_mask16 && block_causal_size <= 0 &&
      ((n_q + 127) / 128) * n_heads >= 64) {
    dim3 grd((n_q + 127) / 128, n_heads);
    k_sage_attn2_bm128_d128<<<grd, 256, 0, stream>>>(
        q_i8, q_sc, k_i8, k_sc, k_bias, V_h, O_f32, O_f16,
        n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale);
  } else if (head_dim == 128) {
    dim3 grd((n_q + 63) / 64, n_heads);
    k_sage_attn2_sparge<128><<<grd, 128, 0, stream>>>(
        q_i8, q_sc, k_i8, k_sc, k_bias, V_h, sparge_mask16, O_f32, O_f16,
        n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale, block_causal_size);
  } else if (head_dim == 64) {
    dim3 grd((n_q + 63) / 64, n_heads);
    k_sage_attn2_sparge<64><<<grd, 128, 0, stream>>>(
        q_i8, q_sc, k_i8, k_sc, k_bias, V_h, sparge_mask16, O_f32, O_f16,
        n_q, n_kv, n_q_pad, n_kv_pad, n_heads, scale, block_causal_size);
  } else {
    return -2;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// 10D. TC-Accelerated 3D Causal Video VAE Conv (FP16 HMMA m16n8k16 Implicit-GEMM)
//      x_f16[T*H*W, Cin], w_f16[Cout, Kt*9*Cin] -> y_f32[T*H*W, Cout] (+ optional y_f16)
__global__ void __launch_bounds__(128) k_conv3d_causal_tc_f16(
    const __half *__restrict__ x_f16, const __half *__restrict__ w_f16,
    const float *__restrict__ bias,
    float *__restrict__ y_f32, __half *__restrict__ y_f16,
    int Cin, int Cout, int T, int H, int W, int Kt, int apply_silu) {
  constexpr int BM = 64, BN = 64, BK = 32, STRIDE = 40;
  __shared__ __align__(16) __half sX[BM * STRIDE];
  __shared__ __align__(16) __half sW[BN * STRIDE];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int M  = T * H * W;
  const int HW = H * W;
  const int K_tot = Kt * 9 * Cin;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const bool fast_cin = ((Cin & 7) == 0) && ((((uintptr_t)x_f16 | (uintptr_t)w_f16) & 15u) == 0);
  const int n_taps = Kt * 9;

  for (int tap = 0; tap < n_taps; tap++) {
    const int kt = tap / 9;
    const int rem9 = tap - kt * 9;
    const int ky = (rem9 / 3) - 1;
    const int kx = (rem9 % 3) - 1;
    const int t_shift = Kt - 1 - kt;

    for (int kb = 0; kb < Cin; kb += BK) {
      if (fast_cin && (kb + BK <= Cin)) {
        #pragma unroll
        for (int iter = 0; iter < 2; iter++) {
          const int idx = threadIdx.x + iter * 128;
          const int r = idx >> 2, c = (idx & 3) * 8;
          uint4 vx = make_uint4(0, 0, 0, 0);
          const int gm = m0 + r;
          if (gm < M) {
            const int ot = gm / HW;
            const int sp = gm - ot * HW;
            const int oy = sp / W, ox = sp % W;
            const int it = ot - t_shift, iy = oy + ky, ix = ox + kx;
            if (it >= 0 && iy >= 0 && iy < H && ix >= 0 && ix < W) {
              const long pix = ((long)it * H + iy) * W + ix;
              vx = *(const uint4 *)(x_f16 + pix * Cin + kb + c);
            }
          }
          *(uint4 *)(sX + r * STRIDE + c) = vx;

          uint4 vw = make_uint4(0, 0, 0, 0);
          if (n0 + r < Cout) {
            vw = *(const uint4 *)(w_f16 + (long)(n0 + r) * K_tot + (long)tap * Cin + kb + c);
          }
          *(uint4 *)(sW + r * STRIDE + c) = vw;
        }
      } else {
        for (int idx = threadIdx.x; idx < BM * BK; idx += 128) {
          const int r = idx / BK, c = idx % BK;
          __half hx = __float2half(0.0f);
          const int gm = m0 + r;
          if (gm < M && kb + c < Cin) {
            const int ot = gm / HW;
            const int sp = gm - ot * HW;
            const int oy = sp / W, ox = sp % W;
            const int it = ot - t_shift, iy = oy + ky, ix = ox + kx;
            if (it >= 0 && iy >= 0 && iy < H && ix >= 0 && ix < W) {
              hx = x_f16[(((long)it * H + iy) * W + ix) * Cin + kb + c];
            }
          }
          sX[r * STRIDE + c] = hx;
          sW[r * STRIDE + c] = (n0 + r < Cout && kb + c < Cin)
                                   ? w_f16[(long)(n0 + r) * K_tot + (long)tap * Cin + kb + c]
                                   : __float2half(0.0f);
        }
      }
      __syncthreads();

      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const int ko = ks * 16;
        uint32_t a_frag[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
          const __half *xr0 = sX + (wm + mi * 16 + g) * STRIDE + ko;
          const __half *xr8 = xr0 + 8 * STRIDE;
          a_frag[mi][0] = *(const uint32_t *)(xr0 + 2 * t);
          a_frag[mi][1] = *(const uint32_t *)(xr8 + 2 * t);
          a_frag[mi][2] = *(const uint32_t *)(xr0 + 8 + 2 * t);
          a_frag[mi][3] = *(const uint32_t *)(xr8 + 8 + 2 * t);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
          const __half *wr = sW + (wn + ni * 8 + g) * STRIDE + ko;
          const uint32_t b0 = *(const uint32_t *)(wr + 2 * t);
          const uint32_t b1 = *(const uint32_t *)(wr + 8 + 2 * t);
          #pragma unroll
          for (int mi = 0; mi < 2; mi++) ec_mma_f16(acc[mi][ni], a_frag[mi], b0, b1);
        }
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int r = m0 + wm + mi * 16 + g + 8 * (e >> 1);
        const int c = n0 + wn + ni * 8 + 2 * t + (e & 1);
        if (r < M && c < Cout) {
          float v = acc[mi][ni][e];
          if (bias) v += bias[c];
          if (apply_silu) {
            float cl = fminf(fmaxf(v, -40.0f), 40.0f);
            v = v / (1.0f + expf(-cl));
          }
          if (y_f32) y_f32[(long)r * Cout + c] = v;
          if (y_f16) y_f16[(long)r * Cout + c] = __float2half_rn(v);
        }
      }
    }
  }
}

extern "C" int ec_launch_conv3d_causal_tc_f16(
    const __half *x_f16, const __half *w_f16, const float *bias,
    float *y_f32, __half *y_f16,
    int Cin, int Cout, int T, int H, int W, int Kt, int apply_silu,
    cudaStream_t stream) {
  if (!x_f16 || !w_f16 || (!y_f32 && !y_f16) ||
      Cin <= 0 || Cout <= 0 || T <= 0 || H <= 0 || W <= 0 || Kt <= 0)
    return -1;
  const int M = T * H * W;
  dim3 grd((Cout + 63) / 64, (M + 63) / 64);
  k_conv3d_causal_tc_f16<<<grd, 128, 0, stream>>>(
      x_f16, w_f16, bias, y_f32, y_f16, Cin, Cout, T, H, W, Kt, apply_silu);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// 10E. Fast Realtime Latent Preview (TAEF1 2D / TAEHV 3D Tiny-AE -> RGB8)
//      Stage 1: 3x3 spatial + optional causal temporal blend (Kt=2) -> 32-ch SiLU latent features
//      Stage 2: Bilinear upsample (up_scale x) + 32->3 RGB projection -> uint8 RGB8 [0..255]
__global__ void __launch_bounds__(256) k_tae_stage1_conv(
    const float *__restrict__ lat, const __half *__restrict__ w_enc,
    float *__restrict__ mid,
    int T, int C_lat, int H_lat, int W_lat, int is_video_3d) {
  const long sp = (long)T * H_lat * W_lat;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int oc = blockIdx.y;
  if (idx >= sp || oc >= 32) return;

  const int hw = H_lat * W_lat;
  const int t  = (int)(idx / hw);
  const int rem = (int)(idx - (long)t * hw);
  const int y  = rem / W_lat;
  const int x  = rem % W_lat;
  const int n_k = is_video_3d ? 2 : 1;

  float acc = 0.0f;
  for (int kt = 0; kt < n_k; kt++) {
    const int it = t - kt;
    if (it < 0) continue;
    for (int ky = -1; ky <= 1; ky++) {
      const int iy = min(max(y + ky, 0), H_lat - 1);
      for (int kx = -1; kx <= 1; kx++) {
        const int ix = min(max(x + kx, 0), W_lat - 1);
        const float  *lp = lat   + (((long)it * hw + (long)iy * W_lat + ix) * C_lat);
        const __half *wp = w_enc + (((long)oc * n_k + kt) * 9 + (ky + 1) * 3 + (kx + 1)) * C_lat;
        for (int c = 0; c < C_lat; c++) {
          acc = fmaf(lp[c], __half2float(wp[c]), acc);
        }
      }
    }
  }
  const float cl = fminf(fmaxf(acc, -40.0f), 40.0f);
  mid[idx * 32 + oc] = acc / (1.0f + expf(-cl));
}

__global__ void __launch_bounds__(256) k_tae_stage2_rgb8(
    const float *__restrict__ mid, const __half *__restrict__ w_dec,
    uint8_t *__restrict__ rgb8,
    int T, int H_lat, int W_lat, int up_scale) {
  __shared__ float sW[3][32];
  if (threadIdx.x < 96) {
    sW[threadIdx.x >> 5][threadIdx.x & 31] = __half2float(w_dec[threadIdx.x]);
  }
  __syncthreads();

  const int Ho = H_lat * up_scale;
  const int Wo = W_lat * up_scale;
  const long total_pix = (long)T * Ho * Wo;
  const long pid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (pid >= total_pix) return;

  const long ho_wo = (long)Ho * Wo;
  const int t  = (int)(pid / ho_wo);
  const int rem = (int)(pid - (long)t * ho_wo);
  const int oy = rem / Wo;
  const int ox = rem % Wo;

  const float fy = ((float)oy + 0.5f) / (float)up_scale - 0.5f;
  const float fx = ((float)ox + 0.5f) / (float)up_scale - 0.5f;
  const int y0 = min(max((int)floorf(fy), 0), H_lat - 1);
  const int x0 = min(max((int)floorf(fx), 0), W_lat - 1);
  const int y1 = min(y0 + 1, H_lat - 1);
  const int x1 = min(x0 + 1, W_lat - 1);
  const float wy = fminf(fmaxf(fy - (float)y0, 0.0f), 1.0f);
  const float wx = fminf(fmaxf(fx - (float)x0, 0.0f), 1.0f);

  const float w00 = (1.0f - wy) * (1.0f - wx);
  const float w01 = (1.0f - wy) * wx;
  const float w10 = wy * (1.0f - wx);
  const float w11 = wy * wx;

  const long t_base = (long)t * H_lat * W_lat;
  const float *p00 = mid + (t_base + (long)y0 * W_lat + x0) * 32;
  const float *p01 = mid + (t_base + (long)y0 * W_lat + x1) * 32;
  const float *p10 = mid + (t_base + (long)y1 * W_lat + x0) * 32;
  const float *p11 = mid + (t_base + (long)y1 * W_lat + x1) * 32;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  #pragma unroll
  for (int c = 0; c < 32; c++) {
    const float v = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
    r = fmaf(v, sW[0][c], r);
    g = fmaf(v, sW[1][c], g);
    b = fmaf(v, sW[2][c], b);
  }
  r = fminf(fmaxf(0.5f * r + 0.5f, 0.0f), 1.0f);
  g = fminf(fmaxf(0.5f * g + 0.5f, 0.0f), 1.0f);
  b = fminf(fmaxf(0.5f * b + 0.5f, 0.0f), 1.0f);
  rgb8[pid * 3 + 0] = (uint8_t)__float2int_rn(r * 255.0f);
  rgb8[pid * 3 + 1] = (uint8_t)__float2int_rn(g * 255.0f);
  rgb8[pid * 3 + 2] = (uint8_t)__float2int_rn(b * 255.0f);
}

extern "C" int ec_launch_tae_preview_rgb8(
    const float *latent_f32, const __half *w_enc_f16, const __half *w_dec_f16,
    float *mid_scratch, uint8_t *rgb8_out,
    int T, int C_lat, int H_lat, int W_lat, int up_scale, int is_video_3d,
    cudaStream_t stream) {
  if (!latent_f32 || !w_enc_f16 || !w_dec_f16 || !mid_scratch || !rgb8_out ||
      T <= 0 || C_lat <= 0 || H_lat <= 0 || W_lat <= 0 || up_scale <= 0)
    return -1;
  const long sp = (long)T * H_lat * W_lat;
  k_tae_stage1_conv<<<dim3((int)((sp + 255) / 256), 32), 256, 0, stream>>>(
      latent_f32, w_enc_f16, mid_scratch, T, C_lat, H_lat, W_lat, is_video_3d);
  const long out_pix = (long)T * (H_lat * up_scale) * (W_lat * up_scale);
  k_tae_stage2_rgb8<<<(int)((out_pix + 255) / 256), 256, 0, stream>>>(
      mid_scratch, w_dec_f16, rgb8_out, T, H_lat, W_lat, up_scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
