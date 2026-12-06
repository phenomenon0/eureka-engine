// ec_av_turbo.cuh — Shared Zero-Bloat Video/Audio & Multi-Arch DiT Turbo Primitives
// Portable across CUDA (PTX/sm_80+), Vulkan (C++17/OpenMP), and Metal (Apple Clang/GCD).
// Provides:
//   1. Fused QKV RMSNorm + Axial RoPE (3D/2D/1D, split or interleaved) + [H, T_pad, D] BF16 Pack
//   2. Precomputed 3D/1D Axial RoPE tables + Fused Wan 2.2 SA/CA Norm+RoPE+Pack (zero FP64 pow/sin/cos in loop)
//   3. Sana O(N * D^2) ReLU Linear Attention + 3x3 Depthwise Mix-FFN Conv
//   4. Adaptive TeaCache / MagCache GPU L1 Relative-Delta Controller
//   5. Reusable CUDA Graph Step-Loop Capture Slot (zero-overhead DiT replay)

#pragma once

#include "ec_dit_common.cuh"
#include "ec_hal.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ===========================================================================
// 1. Precomputed Axial RoPE Tables (Eliminates Per-Block FP64 pow/cos/sin!)
// ===========================================================================

// Builds Wan 2.2 3D interleaved RoPE table [N, 64] F32 (axis_pairs = [22, 21, 21], theta = 10000)
static inline int ec_av_build_wan_rope3d_table(
    int F, int Hp, int Wp, float **out_cos_d, float **out_sin_d, cudaStream_t stream) {
  const int N = F * Hp * Wp;
  if (N <= 0 || !out_cos_d || !out_sin_d) return -1;
  double inv_f[22], inv_h[21], inv_w[21];
  for (int i = 0; i < 22; i++) inv_f[i] = 1.0 / pow(10000.0, (double)(2 * i) / 44.0);
  for (int i = 0; i < 21; i++) inv_h[i] = 1.0 / pow(10000.0, (double)(2 * i) / 42.0);
  for (int i = 0; i < 21; i++) inv_w[i] = 1.0 / pow(10000.0, (double)(2 * i) / 42.0);

  size_t elems = (size_t)N * 64u;
  float *cos_h = (float *)malloc(elems * sizeof(float));
  float *sin_h = (float *)malloc(elems * sizeof(float));
  if (!cos_h || !sin_h) { free(cos_h); free(sin_h); return -1; }

  for (int tok = 0; tok < N; tok++) {
    int f  = tok / (Hp * Wp);
    int hp = (tok / Wp) % Hp;
    int wp = tok % Wp;
    float *cr = cos_h + (size_t)tok * 64u;
    float *sr = sin_h + (size_t)tok * 64u;
    for (int i = 0; i < 22; i++) {
      double a = (double)f * inv_f[i];
      cr[i] = (float)cos(a); sr[i] = (float)sin(a);
    }
    for (int i = 0; i < 21; i++) {
      double a = (double)hp * inv_h[i];
      cr[22 + i] = (float)cos(a); sr[22 + i] = (float)sin(a);
    }
    for (int i = 0; i < 21; i++) {
      double a = (double)wp * inv_w[i];
      cr[43 + i] = (float)cos(a); sr[43 + i] = (float)sin(a);
    }
  }

  float *cos_d = NULL, *sin_d = NULL;
  if (cudaMalloc(&cos_d, elems * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&sin_d, elems * sizeof(float)) != cudaSuccess) {
    cudaFree(cos_d); cudaFree(sin_d);
    free(cos_h); free(sin_h);
    return -1;
  }
  cudaMemcpyAsync(cos_d, cos_h, elems * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(sin_d, sin_h, elems * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaStreamSynchronize(stream);
  free(cos_h); free(sin_h);
  *out_cos_d = cos_d;
  *out_sin_d = sin_d;
  return 0;
}

// Builds 1D split-half RoPE table [L, D/2] F32 (e.g., ACE-Step 1.5 theta=1e6, D=128)
static inline int ec_av_build_rope1d_table(
    int L, int D, double theta, float **out_cos_d, float **out_sin_d, cudaStream_t stream) {
  const int half = D >> 1;
  if (L <= 0 || half <= 0 || half > 256 || !out_cos_d || !out_sin_d) return -1;
  double inv_freq[256];
  for (int j = 0; j < half; j++) inv_freq[j] = 1.0 / pow(theta, (double)(2 * j) / (double)D);

  size_t elems = (size_t)L * (size_t)half;
  float *cos_h = (float *)malloc(elems * sizeof(float));
  float *sin_h = (float *)malloc(elems * sizeof(float));
  if (!cos_h || !sin_h) { free(cos_h); free(sin_h); return -1; }

  for (int pos = 0; pos < L; pos++) {
    float *cr = cos_h + (size_t)pos * (size_t)half;
    float *sr = sin_h + (size_t)pos * (size_t)half;
    for (int j = 0; j < half; j++) {
      double a = (double)pos * inv_freq[j];
      cr[j] = (float)cos(a);
      sr[j] = (float)sin(a);
    }
  }

  float *cos_d = NULL, *sin_d = NULL;
  if (cudaMalloc(&cos_d, elems * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&sin_d, elems * sizeof(float)) != cudaSuccess) {
    cudaFree(cos_d); cudaFree(sin_d);
    free(cos_h); free(sin_h);
    return -1;
  }
  cudaMemcpyAsync(cos_d, cos_h, elems * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(sin_d, sin_h, elems * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaStreamSynchronize(stream);
  free(cos_h); free(sin_h);
  *out_cos_d = cos_d;
  *out_sin_d = sin_d;
  return 0;
}

// ===========================================================================
// 2. Fused QKV RMSNorm + Axial RoPE + [H, T_pad, D] BF16 Pack Kernels
// ===========================================================================

#ifdef __CUDACC__

// Single-launch fused Q + K + V pack for LTX-2.3/2.5 (collapses 3 launches -> 1 launch!).
// Grid: (max(Lq_pad, Lkv_pad), 3), Block: 256.
//   blockIdx.y == 0: Q full-dim RMSNorm (warp-shuffle, 1 sync!) + split-half RoPE + pack -> qp_b [H, Lq_pad, D]
//   blockIdx.y == 1: K full-dim RMSNorm (warp-shuffle, 1 sync!) + split-half RoPE + pack -> kp_b [H, Lkv_pad, D]
//   blockIdx.y == 2: V BF16 pack -> vp_b [H, Lkv_pad, D]
static __global__ void k_av_fused_ltx_qkv_norm_rope_pack(
    const float *__restrict__ q_f, const float *__restrict__ k_f, const float *__restrict__ v_f,
    const float *__restrict__ qn_w, const float *__restrict__ kn_w,
    const float *__restrict__ q_cos, const float *__restrict__ q_sin,
    const float *__restrict__ k_cos, const float *__restrict__ k_sin,
    uint16_t *__restrict__ qp_b, uint16_t *__restrict__ kp_b, uint16_t *__restrict__ vp_b,
    int Lq, int Lq_pad, int Lkv, int Lkv_pad, int H, int D, float eps) {
  const int t = blockIdx.x;
  const int role = blockIdx.y; // 0=Q, 1=K, 2=V
  const int inner = H * D;
  const int T = (role == 0) ? Lq : Lkv;
  const int T_pad = (role == 0) ? Lq_pad : Lkv_pad;
  if (t >= T_pad) return;

  uint16_t *dst = (role == 0) ? qp_b : ((role == 1) ? kp_b : vp_b);
  if (t >= T) {
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
      int h = i / D, d = i % D;
      dst[((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D + (size_t)d] = 0;
    }
    return;
  }

  if (role == 2) {
    const float *vr = v_f + (size_t)t * (size_t)inner;
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
      int h = i / D, d = i % D;
      dst[((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D + (size_t)d] = ec_f32_to_bf16_d(vr[i]);
    }
    return;
  }

  const float *src = (role == 0) ? q_f : k_f;
  const float *nw  = (role == 0) ? qn_w : kn_w;
  const float *cpe = (role == 0) ? q_cos : k_cos;
  const float *spe = (role == 0) ? q_sin : k_sin;
  const float *xr = src + (size_t)t * (size_t)inner;

  float inv = 1.0f;
  if (nw) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
      float v = xr[i];
      s += v * v;
    }
    __shared__ float sm[32];
    s = ec_warp_sum_d(s);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
      float a = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : 0.0f;
      a = ec_warp_sum_d(a);
      if (threadIdx.x == 0) sm[0] = rsqrtf(a / (float)inner + eps);
    }
    __syncthreads();
    inv = sm[0];
  }

  const int half = D >> 1;
  const int n_pairs = H * half;
  for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
    const int h = p / half;
    const int d = p % half;
    const int i0 = h * D + d;
    const int i1 = i0 + half;
    float x0 = xr[i0] * inv * (nw ? nw[i0] : 1.0f);
    float x1 = xr[i1] * inv * (nw ? nw[i1] : 1.0f);
    if (cpe && spe) {
      const size_t pe_off = ((size_t)h * (size_t)T + (size_t)t) * (size_t)half + (size_t)d;
      const float c = cpe[pe_off];
      const float s = spe[pe_off];
      const float y0 = x0 * c - x1 * s;
      const float y1 = x1 * c + x0 * s;
      x0 = y0; x1 = y1;
    }
    const size_t dst_base = ((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D;
    dst[dst_base + (size_t)d]        = ec_f32_to_bf16_d(x0);
    dst[dst_base + (size_t)d + half] = ec_f32_to_bf16_d(x1);
  }
}

// Precomputed-table Wan 2.2 SA QKV RMSNorm(3072) + 3D RoPE + BF16 pack (ZERO pow/cos/sin!)
static __global__ void k_av_wan_sa_qkv_rope_precomp_bf16(
    const float *__restrict__ qkv,
    const float *__restrict__ nq_w, const float *__restrict__ nk_w,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    uint16_t *__restrict__ qr_b, uint16_t *__restrict__ kr_b, uint16_t *__restrict__ vr_b,
    int N) {
  const int tok = blockIdx.x;
  if (tok >= N) return;
  constexpr int DIM = 3072;
  const float *qs = qkv + (size_t)tok * (3u * DIM);
  const float *ks = qs + DIM;
  const float *vs = qs + 2 * DIM;

  __shared__ float smq[32], smk[32], scos[64], ssin[64];
  if (threadIdx.x < 64) {
    scos[threadIdx.x] = rope_cos[(size_t)tok * 64u + (size_t)threadIdx.x];
    ssin[threadIdx.x] = rope_sin[(size_t)tok * 64u + (size_t)threadIdx.x];
  }

  float sq = 0.0f, sk = 0.0f;
  for (int c = threadIdx.x; c < DIM; c += blockDim.x) {
    float qv = qs[c], kv = ks[c];
    sq += qv * qv;
    sk += kv * kv;
  }
  sq = ec_warp_sum_d(sq);
  sk = ec_warp_sum_d(sk);
  if ((threadIdx.x & 31) == 0) { smq[threadIdx.x >> 5] = sq; smk[threadIdx.x >> 5] = sk; }
  __syncthreads();
  if (threadIdx.x < 32) {
    int nw = blockDim.x >> 5;
    float aq = (threadIdx.x < nw) ? smq[threadIdx.x] : 0.0f;
    float ak = (threadIdx.x < nw) ? smk[threadIdx.x] : 0.0f;
    aq = ec_warp_sum_d(aq);
    ak = ec_warp_sum_d(ak);
    if (threadIdx.x == 0) {
      smq[0] = rsqrtf(aq / (float)DIM + 1e-6f);
      smk[0] = rsqrtf(ak / (float)DIM + 1e-6f);
    }
  }
  __syncthreads();
  const float inv_q = smq[0], inv_k = smk[0];

  for (int gp = threadIdx.x; gp < 1536; gp += blockDim.x) {
    const int h  = gp >> 6;
    const int p  = gp & 63;
    const int d0 = 2 * p, d1 = d0 + 1;
    const int c0 = h * 128 + d0, c1 = c0 + 1;
    const float q0 = qs[c0] * inv_q * nq_w[c0];
    const float q1 = qs[c1] * inv_q * nq_w[c1];
    const float k0 = ks[c0] * inv_k * nk_w[c0];
    const float k1 = ks[c1] * inv_k * nk_w[c1];
    const float cs = scos[p], sn = ssin[p];
    const size_t out_off = ((size_t)h * (size_t)N + (size_t)tok) * 128u;
    qr_b[out_off + d0] = ec_f32_to_bf16_d(q0 * cs - q1 * sn);
    qr_b[out_off + d1] = ec_f32_to_bf16_d(q0 * sn + q1 * cs);
    kr_b[out_off + d0] = ec_f32_to_bf16_d(k0 * cs - k1 * sn);
    kr_b[out_off + d1] = ec_f32_to_bf16_d(k0 * sn + k1 * cs);
    vr_b[out_off + d0] = ec_f32_to_bf16_d(vs[c0]);
    vr_b[out_off + d1] = ec_f32_to_bf16_d(vs[c1]);
  }
}

// Fused Wan 2.2 Cross-Attention Q RMSNorm(DIM) + Transpose [N, H*D] -> [H, N, D] BF16 (2 launches -> 1!)
static __global__ void k_av_wan_ca_q_norm_pack_bf16(
    const float *__restrict__ q_in, const float *__restrict__ nq_w,
    uint16_t *__restrict__ qr_b, int N, int H, int D, float eps) {
  const int tok = blockIdx.x;
  if (tok >= N) return;
  const int DIM = H * D;
  const float *qs = q_in + (size_t)tok * (size_t)DIM;
  float sq = 0.0f;
  for (int c = threadIdx.x; c < DIM; c += blockDim.x) {
    float v = qs[c];
    sq += v * v;
  }
  __shared__ float sm[32];
  sq = ec_warp_sum_d(sq);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float a = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : 0.0f;
    a = ec_warp_sum_d(a);
    if (threadIdx.x == 0) sm[0] = rsqrtf(a / (float)DIM + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int c = threadIdx.x; c < DIM; c += blockDim.x) {
    int h = c / D, d = c % D;
    float v = qs[c] * inv * (nq_w ? nq_w[c] : 1.0f);
    qr_b[((size_t)h * (size_t)N + (size_t)tok) * (size_t)D + (size_t)d] = ec_f32_to_bf16_d(v);
  }
}

// Precomputed-table ACE-Step 1.5 QK-RMSNorm + Split-Half 1D RoPE + Pack [L, H, D] -> [H, L, D] BF16 (ZERO pow/cos/sin!)
static __global__ void k_av_as_qk_norm_rope_precomp_bf16(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    uint16_t *__restrict__ q_out, uint16_t *__restrict__ k_out, uint16_t *__restrict__ v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float eps, int apply_rope) {
  int idx = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  int lane = threadIdx.x & 31;
  int total_q = q_in ? (Lq * Hq) : 0;
  int total_kv = k_in ? (Lkv * Hkv) : 0;
  int half = D >> 1;

  if (idx < total_q) {
    int pos = idx / Hq, h = idx % Hq;
    const float *qs = q_in + ((size_t)pos * (size_t)Hq + (size_t)h) * (size_t)D;
    uint16_t *qo = q_out + ((size_t)h * (size_t)Lq + (size_t)pos) * (size_t)D;
    float sq = 0.0f;
    for (int d = lane; d < D; d += 32) { float v = qs[d]; sq += v * v; }
    sq = ec_warp_sum_d(sq);
    float inv = rsqrtf(sq / (float)D + eps);
    const float *rc = (apply_rope && rope_cos) ? (rope_cos + (size_t)pos * (size_t)half) : NULL;
    const float *rs = (apply_rope && rope_sin) ? (rope_sin + (size_t)pos * (size_t)half) : NULL;
    for (int j = lane; j < half; j += 32) {
      float x0 = qs[j] * inv * q_norm_w[j];
      float x1 = qs[j + half] * inv * q_norm_w[j + half];
      if (rc && rs) {
        float cs = rc[j], sn = rs[j];
        qo[j]        = ec_f32_to_bf16_d(x0 * cs - x1 * sn);
        qo[j + half] = ec_f32_to_bf16_d(x1 * cs + x0 * sn);
      } else {
        qo[j]        = ec_f32_to_bf16_d(x0);
        qo[j + half] = ec_f32_to_bf16_d(x1);
      }
    }
  } else if (idx < total_q + total_kv) {
    int kidx = idx - total_q;
    int pos = kidx / Hkv, h = kidx % Hkv;
    const float *ks = k_in + ((size_t)pos * (size_t)Hkv + (size_t)h) * (size_t)D;
    const float *vs = v_in + ((size_t)pos * (size_t)Hkv + (size_t)h) * (size_t)D;
    uint16_t *ko = k_out + ((size_t)h * (size_t)Lkv + (size_t)pos) * (size_t)D;
    uint16_t *vo = v_out + ((size_t)h * (size_t)Lkv + (size_t)pos) * (size_t)D;
    float sk = 0.0f;
    for (int d = lane; d < D; d += 32) { float v = ks[d]; sk += v * v; }
    sk = ec_warp_sum_d(sk);
    float inv = rsqrtf(sk / (float)D + eps);
    const float *rc = (apply_rope && rope_cos) ? (rope_cos + (size_t)pos * (size_t)half) : NULL;
    const float *rs = (apply_rope && rope_sin) ? (rope_sin + (size_t)pos * (size_t)half) : NULL;
    for (int j = lane; j < half; j += 32) {
      float x0 = ks[j] * inv * k_norm_w[j];
      float x1 = ks[j + half] * inv * k_norm_w[j + half];
      if (rc && rs) {
        float cs = rc[j], sn = rs[j];
        ko[j]        = ec_f32_to_bf16_d(x0 * cs - x1 * sn);
        ko[j + half] = ec_f32_to_bf16_d(x1 * cs + x0 * sn);
      } else {
        ko[j]        = ec_f32_to_bf16_d(x0);
        ko[j + half] = ec_f32_to_bf16_d(x1);
      }
      vo[j]        = ec_f32_to_bf16_d(vs[j]);
      vo[j + half] = ec_f32_to_bf16_d(vs[j + half]);
    }
  }
}

#endif // __CUDACC__

// Portable dispatchers for Wan 2.2 / ACE-Step precomputed RoPE + Fused Norm+Pack
static inline void ec_av_launch_wan_sa_qkv_rope(
    const float *qkv, const float *nq_w, const float *nk_w,
    const float *rope_cos, const float *rope_sin,
    uint16_t *qr_b, uint16_t *kr_b, uint16_t *vr_b, int N, cudaStream_t stream) {
#ifdef __CUDACC__
  k_av_wan_sa_qkv_rope_precomp_bf16<<<N, 256, 0, stream>>>(
      qkv, nq_w, nk_w, rope_cos, rope_sin, qr_b, kr_b, vr_b, N);
#else
  ec_hal_sync_all_for_cpu(stream);
  const int DIM = 3072;
  EC_PAR_FOR_BEGIN(tok, N)
    const float *qs = qkv + (size_t)tok * (3u * DIM);
    const float *ks = qs + DIM;
    const float *vs = qs + 2 * DIM;
    double sq = 0.0, sk = 0.0;
    for (int c = 0; c < DIM; c++) { sq += (double)qs[c] * qs[c]; sk += (double)ks[c] * ks[c]; }
    float inv_q = 1.0f / sqrtf((float)(sq / DIM) + 1e-6f);
    float inv_k = 1.0f / sqrtf((float)(sk / DIM) + 1e-6f);
    const float *rc = rope_cos + (size_t)tok * 64u;
    const float *rs = rope_sin + (size_t)tok * 64u;
    for (int h = 0; h < 24; h++) {
      const size_t out_off = ((size_t)h * (size_t)N + (size_t)tok) * 128u;
      for (int p = 0; p < 64; p++) {
        int d0 = 2 * p, d1 = d0 + 1, c0 = h * 128 + d0, c1 = c0 + 1;
        float q0 = qs[c0] * inv_q * nq_w[c0], q1 = qs[c1] * inv_q * nq_w[c1];
        float k0 = ks[c0] * inv_k * nk_w[c0], k1 = ks[c1] * inv_k * nk_w[c1];
        float cs = rc[p], sn = rs[p];
        qr_b[out_off + d0] = ec_f32_to_bf16_h(q0 * cs - q1 * sn);
        qr_b[out_off + d1] = ec_f32_to_bf16_h(q0 * sn + q1 * cs);
        kr_b[out_off + d0] = ec_f32_to_bf16_h(k0 * cs - k1 * sn);
        kr_b[out_off + d1] = ec_f32_to_bf16_h(k0 * sn + k1 * cs);
        vr_b[out_off + d0] = ec_f32_to_bf16_h(vs[c0]);
        vr_b[out_off + d1] = ec_f32_to_bf16_h(vs[c1]);
      }
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(qr_b); ec_hal_mark_host_dirty(kr_b); ec_hal_mark_host_dirty(vr_b);
#endif
}

static inline void ec_av_launch_wan_ca_q_norm_pack(
    const float *q_in, const float *nq_w, uint16_t *qr_b,
    int N, int H, int D, float eps, cudaStream_t stream) {
#ifdef __CUDACC__
  k_av_wan_ca_q_norm_pack_bf16<<<N, 256, 0, stream>>>(q_in, nq_w, qr_b, N, H, D, eps);
#else
  ec_hal_sync_all_for_cpu(stream);
  const int DIM = H * D;
  EC_PAR_FOR_BEGIN(tok, N)
    const float *qs = q_in + (size_t)tok * (size_t)DIM;
    double sq = 0.0;
    for (int c = 0; c < DIM; c++) sq += (double)qs[c] * qs[c];
    float inv = 1.0f / sqrtf((float)(sq / DIM) + eps);
    for (int c = 0; c < DIM; c++) {
      int h = c / D, d = c % D;
      float v = qs[c] * inv * (nq_w ? nq_w[c] : 1.0f);
      qr_b[((size_t)h * (size_t)N + (size_t)tok) * (size_t)D + (size_t)d] = ec_f32_to_bf16_h(v);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(qr_b);
#endif
}

static inline void ec_av_launch_as_qk_norm_rope(
    const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    const float *rope_cos, const float *rope_sin,
    uint16_t *q_out, uint16_t *k_out, uint16_t *v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float eps, int apply_rope, cudaStream_t stream) {
  int total_warps = (q_in ? Lq * Hq : 0) + (k_in ? Lkv * Hkv : 0);
  if (total_warps <= 0) return;
#ifdef __CUDACC__
  k_av_as_qk_norm_rope_precomp_bf16<<<(total_warps + 7) / 8, 256, 0, stream>>>(
      q_in, k_in, v_in, q_norm_w, k_norm_w, rope_cos, rope_sin,
      q_out, k_out, v_out, Lq, Lkv, Hq, Hkv, D, eps, apply_rope);
#else
  ec_hal_sync_all_for_cpu(stream);
  const int half = D >> 1;
  if (q_in) {
    EC_PAR_FOR_BEGIN(idx, (long)Lq * Hq)
      int pos = (int)(idx / Hq), h = (int)(idx % Hq);
      const float *qs = q_in + ((size_t)pos * (size_t)Hq + (size_t)h) * (size_t)D;
      uint16_t *qo = q_out + ((size_t)h * (size_t)Lq + (size_t)pos) * (size_t)D;
      double sq = 0.0;
      for (int d = 0; d < D; d++) sq += (double)qs[d] * qs[d];
      float inv = 1.0f / sqrtf((float)(sq / D) + eps);
      const float *rc = (apply_rope && rope_cos) ? (rope_cos + (size_t)pos * (size_t)half) : NULL;
      const float *rs = (apply_rope && rope_sin) ? (rope_sin + (size_t)pos * (size_t)half) : NULL;
      for (int j = 0; j < half; j++) {
        float x0 = qs[j] * inv * q_norm_w[j];
        float x1 = qs[j + half] * inv * q_norm_w[j + half];
        if (rc && rs) {
          qo[j]        = ec_f32_to_bf16_h(x0 * rc[j] - x1 * rs[j]);
          qo[j + half] = ec_f32_to_bf16_h(x1 * rc[j] + x0 * rs[j]);
        } else {
          qo[j] = ec_f32_to_bf16_h(x0); qo[j + half] = ec_f32_to_bf16_h(x1);
        }
      }
    EC_PAR_FOR_END
    ec_hal_mark_host_dirty(q_out);
  }
  if (k_in) {
    EC_PAR_FOR_BEGIN(idx, (long)Lkv * Hkv)
      int pos = (int)(idx / Hkv), h = (int)(idx % Hkv);
      const float *ks = k_in + ((size_t)pos * (size_t)Hkv + (size_t)h) * (size_t)D;
      const float *vs = v_in + ((size_t)pos * (size_t)Hkv + (size_t)h) * (size_t)D;
      uint16_t *ko = k_out + ((size_t)h * (size_t)Lkv + (size_t)pos) * (size_t)D;
      uint16_t *vo = v_out + ((size_t)h * (size_t)Lkv + (size_t)pos) * (size_t)D;
      double sk = 0.0;
      for (int d = 0; d < D; d++) sk += (double)ks[d] * ks[d];
      float inv = 1.0f / sqrtf((float)(sk / D) + eps);
      const float *rc = (apply_rope && rope_cos) ? (rope_cos + (size_t)pos * (size_t)half) : NULL;
      const float *rs = (apply_rope && rope_sin) ? (rope_sin + (size_t)pos * (size_t)half) : NULL;
      for (int j = 0; j < half; j++) {
        float x0 = ks[j] * inv * k_norm_w[j];
        float x1 = ks[j + half] * inv * k_norm_w[j + half];
        if (rc && rs) {
          ko[j]        = ec_f32_to_bf16_h(x0 * rc[j] - x1 * rs[j]);
          ko[j + half] = ec_f32_to_bf16_h(x1 * rc[j] + x0 * rs[j]);
        } else {
          ko[j] = ec_f32_to_bf16_h(x0); ko[j + half] = ec_f32_to_bf16_h(x1);
        }
        vo[j] = ec_f32_to_bf16_h(vs[j]); vo[j + half] = ec_f32_to_bf16_h(vs[j + half]);
      }
    EC_PAR_FOR_END
    ec_hal_mark_host_dirty(k_out); ec_hal_mark_host_dirty(v_out);
  }
#endif
}

// ===========================================================================
// 3. Sana O(N * D^2) ReLU Linear Attention & Mix-FFN 3x3 Depthwise Conv
// ===========================================================================

#ifdef __CUDACC__

// Pass 1 (Tiled Coalesced Split-N): Build per-head KV[h, dk, dv] = sum_n ReLU(K[h,n,dk]) * V[h,n,dv]
// and Z[h, dk] = sum_n ReLU(K[h,n,dk]) with 32x32 shared-memory tiling (32x less DRAM traffic than scalar!).
// Grid: (H, n_dk_tiles * n_dv_tiles, splits), Block: 256 (16x16 threads, 2x2 register tile).
static __global__ void k_av_sana_kv_accum(
    const __half *__restrict__ K_h, const __half *__restrict__ V_h,
    float *__restrict__ KV_d, float *__restrict__ Z_d,
    int N, int N_pad, int H, int D, int splits) {
  const int h = blockIdx.x;
  const int n_tiles = (D + 31) >> 5;
  const int dk_tile = blockIdx.y / n_tiles;
  const int dv_tile = blockIdx.y % n_tiles;
  const int split   = blockIdx.z;
  if (h >= H || dk_tile >= n_tiles || dv_tile >= n_tiles) return;

  const int dk0 = dk_tile * 32;
  const int dv0 = dv_tile * 32;
  const int chunk = (N + splits - 1) / splits;
  const int n_beg = split * chunk;
  const int n_end = (n_beg + chunk < N) ? (n_beg + chunk) : N;
  if (n_beg >= n_end) return;

  const __half *kh = K_h + (size_t)h * (size_t)N_pad * (size_t)D;
  const __half *vh = V_h + (size_t)h * (size_t)N_pad * (size_t)D;

  __shared__ float sk[32][33];
  __shared__ float sv[32][33];

  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float z0 = 0.0f, z1 = 0.0f;

  for (int n0 = n_beg; n0 < n_end; n0 += 32) {
    const int k_lim = (n_end - n0 < 32) ? (n_end - n0) : 32;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const int idx = threadIdx.x + i * 256;
      const int kn  = idx >> 5;
      const int col = idx & 31;
      float kv_f = 0.0f, vv_f = 0.0f;
      if (kn < k_lim) {
        if (dk0 + col < D) {
          float raw = __half2float(kh[(size_t)(n0 + kn) * (size_t)D + (size_t)(dk0 + col)]);
          kv_f = (raw > 0.0f) ? raw : 0.0f;
        }
        if (dv0 + col < D) {
          vv_f = __half2float(vh[(size_t)(n0 + kn) * (size_t)D + (size_t)(dv0 + col)]);
        }
      }
      sk[kn][col] = kv_f;
      sv[kn][col] = vv_f;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 32; k++) {
      const float r0 = sk[k][ty],      r1 = sk[k][ty + 16];
      const float c0 = sv[k][tx],      c1 = sv[k][tx + 16];
      a00 = fmaf(r0, c0, a00);
      a01 = fmaf(r0, c1, a01);
      a10 = fmaf(r1, c0, a10);
      a11 = fmaf(r1, c1, a11);
      if (dv_tile == 0 && tx == 0) { z0 += r0; z1 += r1; }
    }
    __syncthreads();
  }

  float *kv_out = KV_d + (size_t)h * (size_t)D * (size_t)D;
  const int r0 = dk0 + ty, r1 = dk0 + ty + 16;
  const int c0 = dv0 + tx, c1 = dv0 + tx + 16;
  if (r0 < D && c0 < D) atomicAdd(&kv_out[(size_t)r0 * (size_t)D + (size_t)c0], a00);
  if (r0 < D && c1 < D) atomicAdd(&kv_out[(size_t)r0 * (size_t)D + (size_t)c1], a01);
  if (r1 < D && c0 < D) atomicAdd(&kv_out[(size_t)r1 * (size_t)D + (size_t)c0], a10);
  if (r1 < D && c1 < D) atomicAdd(&kv_out[(size_t)r1 * (size_t)D + (size_t)c1], a11);
  if (dv_tile == 0 && tx == 0) {
    if (r0 < D) atomicAdd(&Z_d[(size_t)h * (size_t)D + (size_t)r0], z0);
    if (r1 < D) atomicAdd(&Z_d[(size_t)h * (size_t)D + (size_t)r1], z1);
  }
}

// Pass 2 (4-token vectorized KV reuse): Compute O[n, h*D + d] = (ReLU(Q) @ KV) / (ReLU(Q) @ Z + eps)
// Grid: ((N + 3) / 4, H), Block: D (<= 128) -> 4x fewer KV loads per token!
static __global__ void k_av_sana_q_apply(
    const __half *__restrict__ Q_h,
    const float *__restrict__ KV_d, const float *__restrict__ Z_d,
    float *__restrict__ O_f32, __half *__restrict__ O_f16,
    int N, int N_pad, int H, int D) {
  const int n0 = blockIdx.x * 4;
  const int h  = blockIdx.y;
  const int d  = threadIdx.x;
  if (n0 >= N || h >= H || d >= D) return;
  __shared__ float sq[4][129];
  __shared__ float sz[128];
  const __half *qh = Q_h + (size_t)h * (size_t)N_pad * (size_t)D;
  #pragma unroll
  for (int m = 0; m < 4; m++) {
    float qv = (n0 + m < N) ? __half2float(qh[(size_t)(n0 + m) * (size_t)D + (size_t)d]) : 0.0f;
    sq[m][d] = (qv > 0.0f) ? qv : 0.0f;
  }
  sz[d] = Z_d[(size_t)h * (size_t)D + (size_t)d];
  __syncthreads();

  const float *kv_h = KV_d + (size_t)h * (size_t)D * (size_t)D;
  float num0 = 0.0f, num1 = 0.0f, num2 = 0.0f, num3 = 0.0f;
  float den0 = 1e-6f, den1 = 1e-6f, den2 = 1e-6f, den3 = 1e-6f;
  for (int dk = 0; dk < D; dk++) {
    const float kv = kv_h[(size_t)dk * (size_t)D + (size_t)d];
    const float zv = sz[dk];
    const float q0 = sq[0][dk], q1 = sq[1][dk], q2 = sq[2][dk], q3 = sq[3][dk];
    num0 = fmaf(q0, kv, num0); den0 = fmaf(q0, zv, den0);
    num1 = fmaf(q1, kv, num1); den1 = fmaf(q1, zv, den1);
    num2 = fmaf(q2, kv, num2); den2 = fmaf(q2, zv, den2);
    num3 = fmaf(q3, kv, num3); den3 = fmaf(q3, zv, den3);
  }
  const float outs[4] = { num0 / den0, num1 / den1, num2 / den2, num3 / den3 };
  #pragma unroll
  for (int m = 0; m < 4; m++) {
    if (n0 + m < N) {
      const size_t oidx = (size_t)(n0 + m) * (size_t)(H * D) + (size_t)h * (size_t)D + (size_t)d;
      if (O_f32) O_f32[oidx] = outs[m];
      if (O_f16) O_f16[oidx] = __float2half_rn(outs[m]);
    }
  }
}

// Sana Mix-FFN 3x3 depthwise spatial convolution + SiLU gate on [H_sp * W_sp, C]
static __global__ void k_av_depthwise_conv3x3_silu_f16(
    const float *__restrict__ x, const float *__restrict__ dw_w,
    float *__restrict__ y_f32, __half *__restrict__ y_f16,
    int H_sp, int W_sp, int C) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t tot = (size_t)H_sp * (size_t)W_sp * (size_t)C;
  if (idx >= tot) return;
  int c = (int)(idx % (size_t)C);
  size_t pix = idx / (size_t)C;
  int py = (int)(pix / (size_t)W_sp);
  int px = (int)(pix % (size_t)W_sp);
  float acc = 0.0f;
  for (int ky = -1; ky <= 1; ky++) {
    int iy = py + ky;
    if (iy < 0 || iy >= H_sp) continue;
    for (int kx = -1; kx <= 1; kx++) {
      int ix = px + kx;
      if (ix < 0 || ix >= W_sp) continue;
      float w = dw_w ? dw_w[(size_t)c * 9u + (size_t)((ky + 1) * 3 + (kx + 1))] : (ky == 0 && kx == 0 ? 1.0f : 0.0625f);
      acc += x[((size_t)iy * (size_t)W_sp + (size_t)ix) * (size_t)C + (size_t)c] * w;
    }
  }
  float v = ec_silu_d(acc);
  if (y_f32) y_f32[idx] = v;
  if (y_f16) y_f16[idx] = __float2half_rn(v);
}

#endif // __CUDACC__

// Portable O(N*D^2) Sana ReLU Linear Attention launcher (CUDA + Vulkan + Metal)
// Scratch buffers: kv_scratch [H * D * D] F32, z_scratch [H * D] F32 (if NULL, uses internal cached buffer)
static inline int ec_av_linear_attn_relu_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream) {
  if (N <= 0 || H <= 0 || D <= 0 || D > 128) return -1;
  float *tmp_kv = NULL, *tmp_z = NULL;
  if (!kv_scratch) {
    if (cudaMalloc(&tmp_kv, (size_t)H * (size_t)D * (size_t)D * sizeof(float)) != cudaSuccess) return -1;
    kv_scratch = tmp_kv;
  }
  if (!z_scratch) {
    if (cudaMalloc(&tmp_z, (size_t)H * (size_t)D * sizeof(float)) != cudaSuccess) {
      cudaFree(tmp_kv); return -1;
    }
    z_scratch = tmp_z;
  }
#ifdef __CUDACC__
  cudaMemsetAsync(kv_scratch, 0, (size_t)H * (size_t)D * (size_t)D * sizeof(float), stream);
  cudaMemsetAsync(z_scratch,  0, (size_t)H * (size_t)D * sizeof(float), stream);
  const int n_tiles = (D + 31) >> 5;
  int splits = (N >= 1024) ? 8 : ((N >= 256) ? 4 : 1);
  k_av_sana_kv_accum<<<dim3((unsigned)H, (unsigned)(n_tiles * n_tiles), (unsigned)splits), 256, 0, stream>>>(
      K_h, V_h, kv_scratch, z_scratch, N, N_pad, H, D, splits);
  k_av_sana_q_apply<<<dim3((unsigned)((N + 3) / 4), (unsigned)H), (unsigned)D, 0, stream>>>(
      Q_h, kv_scratch, z_scratch, O_f32, O_f16, N, N_pad, H, D);
#else
  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(h, H)
    const __half *qh = Q_h + (size_t)h * (size_t)N_pad * (size_t)D;
    const __half *kh = K_h + (size_t)h * (size_t)N_pad * (size_t)D;
    const __half *vh = V_h + (size_t)h * (size_t)N_pad * (size_t)D;
    float *kv = kv_scratch + (size_t)h * (size_t)D * (size_t)D;
    float *zv = z_scratch  + (size_t)h * (size_t)D;
    memset(kv, 0, (size_t)D * (size_t)D * sizeof(float));
    memset(zv, 0, (size_t)D * sizeof(float));
    for (int n = 0; n < N; n++) {
      for (int dk = 0; dk < D; dk++) {
        float k = __half2float(kh[(size_t)n * (size_t)D + (size_t)dk]);
        if (k > 0.0f) {
          zv[dk] += k;
          for (int dv = 0; dv < D; dv++) {
            kv[(size_t)dk * (size_t)D + (size_t)dv] += k * __half2float(vh[(size_t)n * (size_t)D + (size_t)dv]);
          }
        }
      }
    }
    for (int n = 0; n < N; n++) {
      float den = 1e-6f;
      for (int dk = 0; dk < D; dk++) {
        float qk = __half2float(qh[(size_t)n * (size_t)D + (size_t)dk]);
        if (qk > 0.0f) den += qk * zv[dk];
      }
      float inv_den = 1.0f / den;
      for (int dv = 0; dv < D; dv++) {
        float num = 0.0f;
        for (int dk = 0; dk < D; dk++) {
          float qk = __half2float(qh[(size_t)n * (size_t)D + (size_t)dk]);
          if (qk > 0.0f) num += qk * kv[(size_t)dk * (size_t)D + (size_t)dv];
        }
        float out = num * inv_den;
        size_t oidx = (size_t)n * (size_t)(H * D) + (size_t)h * (size_t)D + (size_t)dv;
        if (O_f32) O_f32[oidx] = out;
        if (O_f16) O_f16[oidx] = __float2half_rn(out);
      }
    }
  EC_PAR_FOR_END
  if (O_f32) ec_hal_mark_host_dirty(O_f32);
  if (O_f16) ec_hal_mark_host_dirty(O_f16);
#endif
  if (tmp_kv || tmp_z) {
    cudaStreamSynchronize(stream);
    cudaFree(tmp_kv);
    cudaFree(tmp_z);
  }
  return 0;
}

static inline void ec_av_launch_depthwise_conv3x3_silu_f16(
    const float *x, const float *dw_w, float *y_f32, __half *y_f16,
    int H_sp, int W_sp, int C, cudaStream_t stream) {
  size_t tot = (size_t)H_sp * (size_t)W_sp * (size_t)C;
  if (tot == 0) return;
#ifdef __CUDACC__
  k_av_depthwise_conv3x3_silu_f16<<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(
      x, dw_w, y_f32, y_f16, H_sp, W_sp, C);
#else
  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(pix, (long)H_sp * W_sp)
    int py = (int)(pix / W_sp), px = (int)(pix % W_sp);
    for (int c = 0; c < C; c++) {
      float acc = 0.0f;
      for (int ky = -1; ky <= 1; ky++) {
        int iy = py + ky; if (iy < 0 || iy >= H_sp) continue;
        for (int kx = -1; kx <= 1; kx++) {
          int ix = px + kx; if (ix < 0 || ix >= W_sp) continue;
          float w = dw_w ? dw_w[(size_t)c * 9u + (size_t)((ky + 1) * 3 + (kx + 1))] : (ky == 0 && kx == 0 ? 1.0f : 0.0625f);
          acc += x[((size_t)iy * (size_t)W_sp + (size_t)ix) * (size_t)C + (size_t)c] * w;
        }
      }
      float v = acc / (1.0f + expf(-acc));
      size_t idx = (size_t)pix * (size_t)C + (size_t)c;
      if (y_f32) y_f32[idx] = v;
      if (y_f16) y_f16[idx] = __float2half_rn(v);
    }
  EC_PAR_FOR_END
  if (y_f32) ec_hal_mark_host_dirty(y_f32);
  if (y_f16) ec_hal_mark_host_dirty(y_f16);
#endif
}

// ===========================================================================
// 4. Adaptive TeaCache / MagCache GPU Relative-L1 Residual Controller
// ===========================================================================

typedef struct {
  int    enabled;
  int    n_steps;
  int    warmup_steps;     // always compute first N steps exactly
  int    cooldown_steps;   // always compute final N steps exactly
  int    max_consec_skip;  // cap consecutive skips for trajectory fidelity
  float  err_thresh;       // frozen cumulative relative L1 threshold (e.g. 0.08..0.15)
  float  poly_scale;       // calibrated linear/poly mapping from input delta -> residual error
  float  accum_err;
  int    consec_skips;
  int    skipped_count;
  int    has_anchor;
  float *stats_d;          // [2] GPU scratch {diff_l1, ref_l1}
} ec_teacache_t;

#ifdef __CUDACC__
static __global__ void k_av_l1_rel_stats(
    const float *__restrict__ cur, const float *__restrict__ prev,
    float *__restrict__ stats2, size_t n) {
  float dl1 = 0.0f, rl1 = 0.0f;
  size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    float a = cur[i], b = prev[i];
    dl1 += fabsf(a - b);
    rl1 += fabsf(b);
  }
  __shared__ float sd[32], sr[32];
  dl1 = ec_warp_sum_d(dl1);
  rl1 = ec_warp_sum_d(rl1);
  if ((threadIdx.x & 31) == 0) { sd[threadIdx.x >> 5] = dl1; sr[threadIdx.x >> 5] = rl1; }
  __syncthreads();
  if (threadIdx.x < 32) {
    int nw = blockDim.x >> 5;
    float ad = (threadIdx.x < nw) ? sd[threadIdx.x] : 0.0f;
    float ar = (threadIdx.x < nw) ? sr[threadIdx.x] : 0.0f;
    ad = ec_warp_sum_d(ad);
    ar = ec_warp_sum_d(ar);
    if (threadIdx.x == 0) {
      atomicAdd(&stats2[0], ad);
      atomicAdd(&stats2[1], ar);
    }
  }
}
#endif

static inline void ec_teacache_init(
    ec_teacache_t *tc, int enabled, int n_steps, int warmup, int cooldown,
    int max_consec, float err_thresh, float poly_scale) {
  memset(tc, 0, sizeof *tc);
  tc->enabled = enabled;
  tc->n_steps = n_steps;
  tc->warmup_steps = warmup;
  tc->cooldown_steps = cooldown;
  tc->max_consec_skip = max_consec > 0 ? max_consec : 1;
  tc->err_thresh = err_thresh;
  tc->poly_scale = (poly_scale > 0.0f) ? poly_scale : 1.0f;
  if (enabled) {
    if (cudaMalloc(&tc->stats_d, 2 * sizeof(float)) != cudaSuccess) {
      tc->enabled = 0;
      tc->stats_d = NULL;
    }
  }
}

static inline void ec_teacache_free(ec_teacache_t *tc) {
  if (!tc) return;
  if (tc->stats_d) { cudaFree(tc->stats_d); tc->stats_d = NULL; }
  tc->enabled = 0;
}

// Measures GPU relative L1 delta between cur_d and prev_d (size n) and returns 1 if TeaCache skips this step!
static inline int ec_teacache_should_skip_gpu(
    ec_teacache_t *tc, int step, const float *cur_d, const float *prev_d,
    size_t n, cudaStream_t stream, float *out_rel_delta) {
  if (out_rel_delta) *out_rel_delta = 1.0f;
  if (!tc || !tc->enabled || !tc->has_anchor || !cur_d || !prev_d || n == 0) {
    if (tc) { tc->accum_err = 0.0f; tc->consec_skips = 0; }
    return 0;
  }
  if (step < tc->warmup_steps || step >= tc->n_steps - tc->cooldown_steps) {
    tc->accum_err = 0.0f;
    tc->consec_skips = 0;
    return 0;
  }
  float st_h[2] = {0.0f, 0.0f};
#ifdef __CUDACC__
  cudaMemsetAsync(tc->stats_d, 0, 2 * sizeof(float), stream);
  int blocks = (int)((n + 255u) / 256u);
  if (blocks > 128) blocks = 128;
  k_av_l1_rel_stats<<<blocks, 256, 0, stream>>>(cur_d, prev_d, tc->stats_d, n);
  cudaMemcpyAsync(st_h, tc->stats_d, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
#else
  ec_hal_sync_all_for_cpu(stream);
  double dl1 = 0.0, rl1 = 0.0;
  for (size_t i = 0; i < n; i++) {
    dl1 += fabs((double)cur_d[i] - (double)prev_d[i]);
    rl1 += fabs((double)prev_d[i]);
  }
  st_h[0] = (float)dl1;
  st_h[1] = (float)rl1;
#endif
  float rel = st_h[0] / (st_h[1] + 1e-6f);
  if (out_rel_delta) *out_rel_delta = rel;
  float est_err = rel * tc->poly_scale;
  if (tc->consec_skips < tc->max_consec_skip && (tc->accum_err + est_err) <= tc->err_thresh) {
    tc->accum_err += est_err;
    tc->consec_skips++;
    tc->skipped_count++;
    return 1;
  }
  tc->accum_err = 0.0f;
  tc->consec_skips = 0;
  return 0;
}

// ===========================================================================
// 5. Reusable Zero-Overhead CUDA Graph Step-Loop Capture Slot
// ===========================================================================

typedef struct {
  cudaGraphExec_t exec;
  int             warmed;
  uint64_t        sig;
  int             replay_count;
} ec_graph_slot_t;

static inline void ec_graph_slot_reset(ec_graph_slot_t *slot) {
  if (!slot) return;
#ifdef __CUDACC__
  if (slot->exec) { cudaGraphExecDestroy(slot->exec); slot->exec = NULL; }
#else
  slot->exec = NULL;
#endif
  slot->warmed = 0;
  slot->sig = 0;
}

#ifdef __cplusplus
template <typename Fn>
static inline void ec_graph_slot_run(
    ec_graph_slot_t *slot, uint64_t sig, int enable_graph, cudaStream_t stream, Fn &&fn) {
#ifdef __CUDACC__
  if (!enable_graph || !slot) {
    fn();
    return;
  }
  if (slot->exec && slot->sig != sig) {
    cudaGraphExecDestroy(slot->exec);
    slot->exec = NULL;
    slot->warmed = 0;
  }
  if (slot->exec) {
    if (cudaGraphLaunch(slot->exec, stream) == cudaSuccess) {
      slot->replay_count++;
      return;
    }
  }
  if (slot->warmed) {
    cudaGraph_t gr = NULL;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
      fn();
      if (cudaStreamEndCapture(stream, &gr) == cudaSuccess && gr) {
        if (cudaGraphInstantiate(&slot->exec, gr, NULL, NULL, 0) == cudaSuccess) {
          cudaGraphDestroy(gr);
          slot->sig = sig;
          cudaGraphLaunch(slot->exec, stream);
          slot->replay_count++;
          return;
        }
        cudaGraphDestroy(gr);
      }
    }
  }
  fn();
  slot->warmed = 1;
  slot->sig = sig;
#else
  (void)slot; (void)sig; (void)enable_graph; (void)stream;
  fn();
#endif
}
#endif
