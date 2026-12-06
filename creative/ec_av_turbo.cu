// ec_av_turbo.cu — Single Compiled TU for Shared Video/Audio & Multi-Arch DiT Turbo Kernels
// Eliminates 5x header-kernel fatbin duplication across CUDA TUs while compiling cleanly
// as portable C++17/OpenMP under Vulkan and Metal backends.

#include "ec_av_turbo.cuh"
#include "ec_ops.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__CUDACC__) && defined(EC_BACKEND_VULKAN)
extern "C" {
int ec_vk_k_qwen3_qk_rope(
    const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_out, float *k_out, float *v_out,
    int L, int Hq, int Hkv, int D, float theta, float eps);
int ec_vk_k_qwen3_gqa_attn(
    const float *Q, const float *K, const float *V, const uint8_t *mask,
    uint16_t *O_bf16, int L, int Hq, int Hkv, int D, float scale);
}
#endif

// ===========================================================================
// 1. Precomputed Axial RoPE Tables
// ===========================================================================
static int av_upload_rope_pair(
    float *cos_h, float *sin_h, size_t elems,
    float **out_cos_d, float **out_sin_d, cudaStream_t stream) {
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

extern "C" int ec_av_build_wan_rope3d_table(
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
    int f = tok / (Hp * Wp), hp = (tok / Wp) % Hp, wp = tok % Wp;
    float *cr = cos_h + (size_t)tok * 64u, *sr = sin_h + (size_t)tok * 64u;
    for (int i = 0; i < 22; i++) { double a = (double)f * inv_f[i]; cr[i] = (float)cos(a); sr[i] = (float)sin(a); }
    for (int i = 0; i < 21; i++) { double a = (double)hp * inv_h[i]; cr[22 + i] = (float)cos(a); sr[22 + i] = (float)sin(a); }
    for (int i = 0; i < 21; i++) { double a = (double)wp * inv_w[i]; cr[43 + i] = (float)cos(a); sr[43 + i] = (float)sin(a); }
  }
  return av_upload_rope_pair(cos_h, sin_h, elems, out_cos_d, out_sin_d, stream);
}

extern "C" int ec_av_build_rope1d_table(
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
    float *cr = cos_h + (size_t)pos * (size_t)half, *sr = sin_h + (size_t)pos * (size_t)half;
    for (int j = 0; j < half; j++) { double a = (double)pos * inv_freq[j]; cr[j] = (float)cos(a); sr[j] = (float)sin(a); }
  }
  return av_upload_rope_pair(cos_h, sin_h, elems, out_cos_d, out_sin_d, stream);
}

// ===========================================================================
// 2. CUDA Kernels (Compiled ONCE in this TU -> 0 multi-TU fatbin duplication!)
// ===========================================================================
#ifdef __CUDACC__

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

static __global__ void k_av_as_qk_norm_rope_precomp_bf16(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    uint16_t *__restrict__ q_out, uint16_t *__restrict__ k_out, uint16_t *__restrict__ v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float eps, int apply_rope) {
  int idx = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  int lane = threadIdx.x & 31;
  int total_q = q_in ? (Lq * Hq) : 0, total_kv = k_in ? (Lkv * Hkv) : 0;
  if (idx >= total_q + total_kv) return;
  int is_q = (idx < total_q);
  int ridx = is_q ? idx : (idx - total_q);
  int L = is_q ? Lq : Lkv, H = is_q ? Hq : Hkv, pos = ridx / H, h = ridx % H, half = D >> 1;
  const float *src = (is_q ? q_in : k_in) + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D;
  const float *nw  = is_q ? q_norm_w : k_norm_w;
  uint16_t *dst    = (is_q ? q_out : k_out) + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D;
  const float *vs  = (!is_q && v_in) ? (v_in + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D) : NULL;
  uint16_t *vo     = (!is_q && v_out) ? (v_out + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D) : NULL;
  float sq = 0.0f;
  for (int d = lane; d < D; d += 32) { float v = src[d]; sq += v * v; }
  float inv = rsqrtf(ec_warp_sum_d(sq) / (float)D + eps);
  const float *rc = (apply_rope && rope_cos) ? (rope_cos + (size_t)pos * (size_t)half) : NULL;
  const float *rs = (apply_rope && rope_sin) ? (rope_sin + (size_t)pos * (size_t)half) : NULL;
  for (int j = lane; j < half; j += 32) {
    float x0 = src[j] * inv * nw[j], x1 = src[j + half] * inv * nw[j + half];
    if (rc && rs) {
      float cs = rc[j], sn = rs[j];
      dst[j] = ec_f32_to_bf16_d(x0 * cs - x1 * sn);
      dst[j + half] = ec_f32_to_bf16_d(x1 * cs + x0 * sn);
    } else {
      dst[j] = ec_f32_to_bf16_d(x0);
      dst[j + half] = ec_f32_to_bf16_d(x1);
    }
    if (vs && vo) { vo[j] = ec_f32_to_bf16_d(vs[j]); vo[j + half] = ec_f32_to_bf16_d(vs[j + half]); }
  }
}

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
      const float r0 = sk[k][ty], r1 = sk[k][ty + 16];
      const float c0 = sv[k][tx], c1 = sv[k][tx + 16];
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

static __global__ void k_av_qwen_qk_rope_f32(
    const float *__restrict__ q_in, const float *__restrict__ k_in, const float *__restrict__ v_in,
    const float *__restrict__ q_norm_w, const float *__restrict__ k_norm_w,
    float *__restrict__ q_out, float *__restrict__ k_out, float *__restrict__ v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float theta, float eps, int apply_rope) {
  int idx = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  int lane = threadIdx.x & 31;
  int total_q = q_in ? (Lq * Hq) : 0, total_kv = k_in ? (Lkv * Hkv) : 0;
  if (idx >= total_q + total_kv) return;
  int is_q = (idx < total_q);
  int ridx = is_q ? idx : (idx - total_q);
  int L = is_q ? Lq : Lkv, H = is_q ? Hq : Hkv, pos = ridx / H, h = ridx % H, half = D >> 1;
  const float *src = (is_q ? q_in : k_in) + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D;
  const float *nw  = is_q ? q_norm_w : k_norm_w;
  float *dst       = (is_q ? q_out : k_out) + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D;
  const float *vs  = (!is_q && v_in) ? (v_in + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D) : NULL;
  float *vo        = (!is_q && v_out) ? (v_out + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D) : NULL;
  float inv = 1.0f;
  if (nw) {
    float sq = 0.0f;
    for (int d = lane; d < D; d += 32) { float v = src[d]; sq += v * v; }
    inv = rsqrtf(ec_warp_sum_d(sq) / (float)D + eps);
  }
  for (int j = lane; j < half; j += 32) {
    float x0 = src[j] * (nw ? (inv * nw[j]) : 1.0f);
    float x1 = src[j + half] * (nw ? (inv * nw[j + half]) : 1.0f);
    if (apply_rope) {
      double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
      float cs = (float)cos(ang), sn = (float)sin(ang);
      dst[j] = x0 * cs - x1 * sn;
      dst[j + half] = x1 * cs + x0 * sn;
    } else {
      dst[j] = x0; dst[j + half] = x1;
    }
    if (vs && vo) { vo[j] = vs[j]; vo[j + half] = vs[j + half]; }
  }
}

static __global__ void k_av_qwen_gqa_attn_bf16(
    const float *__restrict__ Q, const float *__restrict__ K, const float *__restrict__ V,
    const uint8_t *__restrict__ mask, uint16_t *__restrict__ O_bf16,
    int Lq, int Lkv, int Hq, int Hkv, int D, float scale, int mode, int window) {
  int pair = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  int lane = threadIdx.x & 31;
  if (pair >= Lq * Hq) return;
  int qpos = pair / Hq, hq = pair % Hq, hkv = hq / (Hq / Hkv);
  const float *qvec  = Q + ((size_t)hq * (size_t)Lq + (size_t)qpos) * (size_t)D;
  const float *kbase = K + (size_t)hkv * (size_t)Lkv * (size_t)D;
  const float *vbase = V + (size_t)hkv * (size_t)Lkv * (size_t)D;

  float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll
  for (int i = 0; i < 4; i++) { int d = lane + i * 32; if (d < D) qr[i] = qvec[d]; }

  int k_start = 0, k_end = Lkv - 1;
  if (mode == 0) {
    k_end = (qpos < Lkv) ? qpos : (Lkv - 1);
  } else if (mode == 2) {
    k_start = qpos - window; if (k_start < 0) k_start = 0;
    k_end   = qpos + window; if (k_end >= Lkv) k_end = Lkv - 1;
  }

  float m_max = -1e30f, l_sum = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int kpos = k_start; kpos <= k_end; kpos++) {
    if (mask && mask[kpos] == 0) continue;
    const float *kv = kbase + (size_t)kpos * (size_t)D;
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) { int d = lane + i * 32; if (d < D) dot += qr[i] * kv[d]; }
    dot = ec_warp_sum_d(dot) * scale;

    float new_max = fmaxf(m_max, dot);
    float alpha = expf(m_max - new_max), p = expf(dot - new_max);
    l_sum = l_sum * alpha + p;
    m_max = new_max;
    const float *vv = vbase + (size_t)kpos * (size_t)D;
    #pragma unroll
    for (int i = 0; i < 4; i++) { int d = lane + i * 32; if (d < D) acc[i] = acc[i] * alpha + p * vv[d]; }
  }

  float inv_l = (l_sum > 0.0f) ? (1.0f / fmaxf(l_sum, 1e-20f)) : 0.0f;
  uint16_t *out = O_bf16 + ((size_t)qpos * (size_t)Hq + (size_t)hq) * (size_t)D;
  #pragma unroll
  for (int i = 0; i < 4; i++) { int d = lane + i * 32; if (d < D) out[d] = ec_f32_to_bf16_d(acc[i] * inv_l); }
}

static __global__ void k_av_rmsnorm_silu(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ y_f32, uint16_t *__restrict__ y_bf16,
    int rows, int dim, float eps, int apply_silu) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float *xr = x + (size_t)r * (size_t)dim;
  float ss = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) { float v = xr[c]; ss += v * v; }
  __shared__ float sm[32];
  ss = ec_warp_sum_d(ss);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : 0.0f;
    t = ec_warp_sum_d(t);
    if (threadIdx.x == 0) sm[0] = rsqrtf(t / (float)dim + eps);
  }
  __syncthreads();
  float inv = sm[0];
  float *yf = y_f32 ? (y_f32 + (size_t)r * (size_t)dim) : NULL;
  uint16_t *yb = y_bf16 ? (y_bf16 + (size_t)r * (size_t)dim) : NULL;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = xr[c] * inv * (w ? w[c] : 1.0f);
    if (apply_silu) v = ec_silu_d(v);
    if (yf) yf[c] = v;
    if (yb) yb[c] = ec_f32_to_bf16_d(v);
  }
}

static __global__ void k_av_geglu_pair_bf16(
    const float *__restrict__ gate, const float *__restrict__ up, uint16_t *__restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = ec_f32_to_bf16_d(ec_gelu_tanh_d(gate[i]) * up[i]);
}

static __global__ void k_av_euler_step(
    float *__restrict__ dst, const float *__restrict__ src, float scale, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += scale * src[i];
}

static __global__ void k_av_add_mod2(
    const float *__restrict__ mod2, const float *__restrict__ e, float *__restrict__ out2, int dim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2 * dim) out2[i] = mod2[i] + e[i % dim];
}

__constant__ float c_av_fp8_e4m3_lut[256];

static __global__ void k_av_fp8_to_bf16_scaled(
    const uint8_t *__restrict__ src, float scale, uint16_t *__restrict__ dst, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = ec_f32_to_bf16_d(c_av_fp8_e4m3_lut[src[i]] * scale);
}

#endif // __CUDACC__

// ===========================================================================
// 3. Portable Launchers (CUDA + Vulkan/Metal Host Fallback)
// ===========================================================================
extern "C" void ec_av_launch_ltx_qkv_norm_rope_pack(
    const float *q_f, const float *k_f, const float *v_f,
    const float *qn_w, const float *kn_w,
    const float *q_cos, const float *q_sin,
    const float *k_cos, const float *k_sin,
    uint16_t *qp_b, uint16_t *kp_b, uint16_t *vp_b,
    int Lq, int Lq_pad, int Lkv, int Lkv_pad, int H, int D, float eps, cudaStream_t stream) {
  int grid_t = (Lq_pad > Lkv_pad) ? Lq_pad : Lkv_pad;
  if (grid_t <= 0 || H <= 0 || D <= 0) return;
#ifdef __CUDACC__
  k_av_fused_ltx_qkv_norm_rope_pack<float><<<dim3((unsigned)grid_t, 3u), 256, 0, stream>>>(
      q_f, k_f, v_f, qn_w, kn_w, q_cos, q_sin, k_cos, k_sin,
      qp_b, kp_b, vp_b, Lq, Lq_pad, Lkv, Lkv_pad, H, D, eps);
#else
  ec_hal_sync_all_for_cpu(stream);
  const int inner = H * D, half = D >> 1;
  for (int role = 0; role < 3; role++) {
    int T = (role == 0) ? Lq : Lkv;
    int T_pad = (role == 0) ? Lq_pad : Lkv_pad;
    uint16_t *dst = (role == 0) ? qp_b : ((role == 1) ? kp_b : vp_b);
    const float *src = (role == 0) ? q_f : ((role == 1) ? k_f : v_f);
    const float *nw  = (role == 0) ? qn_w : kn_w;
    const float *cpe = (role == 0) ? q_cos : k_cos;
    const float *spe = (role == 0) ? q_sin : k_sin;
    EC_PAR_FOR_BEGIN(t, T_pad)
      if (t >= T) {
        for (int h = 0; h < H; h++)
          memset(dst + ((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D, 0, (size_t)D * 2u);
      } else if (role == 2) {
        const float *vr = src + (size_t)t * (size_t)inner;
        for (int i = 0; i < inner; i++) {
          int h = i / D, d = i % D;
          dst[((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D + (size_t)d] = ec_f32_to_bf16_h(vr[i]);
        }
      } else {
        const float *xr = src + (size_t)t * (size_t)inner;
        float inv = 1.0f;
        if (nw) {
          double s = 0.0;
          for (int i = 0; i < inner; i++) s += (double)xr[i] * xr[i];
          inv = 1.0f / sqrtf((float)(s / (double)inner) + eps);
        }
        for (int h = 0; h < H; h++) {
          size_t db = ((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D;
          for (int d = 0; d < half; d++) {
            int i0 = h * D + d, i1 = i0 + half;
            float x0 = xr[i0] * inv * (nw ? nw[i0] : 1.0f);
            float x1 = xr[i1] * inv * (nw ? nw[i1] : 1.0f);
            if (cpe && spe) {
              size_t po = ((size_t)h * (size_t)T + (size_t)t) * (size_t)half + (size_t)d;
              float c = cpe[po], sn = spe[po];
              float y0 = x0 * c - x1 * sn, y1 = x1 * c + x0 * sn;
              x0 = y0; x1 = y1;
            }
            dst[db + (size_t)d]        = ec_f32_to_bf16_h(x0);
            dst[db + (size_t)d + half] = ec_f32_to_bf16_h(x1);
          }
        }
      }
    EC_PAR_FOR_END
    ec_hal_mark_host_dirty(dst);
  }
#endif
}

extern "C" void ec_av_launch_wan_sa_qkv_rope(
    const float *qkv, const float *nq_w, const float *nk_w,
    const float *rope_cos, const float *rope_sin,
    uint16_t *qr_b, uint16_t *kr_b, uint16_t *vr_b, int N, cudaStream_t stream) {
  if (N <= 0) return;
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

extern "C" void ec_av_launch_wan_ca_q_norm_pack(
    const float *q_in, const float *nq_w, uint16_t *qr_b,
    int N, int H, int D, float eps, cudaStream_t stream) {
  if (N <= 0 || H <= 0 || D <= 0) return;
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

extern "C" void ec_av_launch_as_qk_norm_rope(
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
  auto run_role = [&](const float *in, const float *nw, uint16_t *out, const float *vin, uint16_t *vout, int L, int H) {
    EC_PAR_FOR_BEGIN(idx, (long)L * H)
      int pos = (int)(idx / H), h = (int)(idx % H);
      const float *src = in + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D;
      uint16_t *dst = out + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D;
      const float *vs = vin ? (vin + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D) : NULL;
      uint16_t *vo = vout ? (vout + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D) : NULL;
      double sq = 0.0;
      for (int d = 0; d < D; d++) sq += (double)src[d] * src[d];
      float inv = 1.0f / sqrtf((float)(sq / D) + eps);
      const float *rc = (apply_rope && rope_cos) ? (rope_cos + (size_t)pos * (size_t)half) : NULL;
      const float *rs = (apply_rope && rope_sin) ? (rope_sin + (size_t)pos * (size_t)half) : NULL;
      for (int j = 0; j < half; j++) {
        float x0 = src[j] * inv * nw[j], x1 = src[j + half] * inv * nw[j + half];
        if (rc && rs) {
          dst[j] = ec_f32_to_bf16_h(x0 * rc[j] - x1 * rs[j]);
          dst[j + half] = ec_f32_to_bf16_h(x1 * rc[j] + x0 * rs[j]);
        } else {
          dst[j] = ec_f32_to_bf16_h(x0); dst[j + half] = ec_f32_to_bf16_h(x1);
        }
        if (vs && vo) { vo[j] = ec_f32_to_bf16_h(vs[j]); vo[j + half] = ec_f32_to_bf16_h(vs[j + half]); }
      }
    EC_PAR_FOR_END
    ec_hal_mark_host_dirty(out);
    if (vout) ec_hal_mark_host_dirty(vout);
  };
  if (q_in) run_role(q_in, q_norm_w, q_out, NULL, NULL, Lq, Hq);
  if (k_in) run_role(k_in, k_norm_w, k_out, v_in, v_out, Lkv, Hkv);
#endif
}

extern "C" int ec_av_linear_attn_relu_f16(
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

extern "C" void ec_av_launch_depthwise_conv3x3_silu_f16(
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
      float v = ec_silu_h(acc);
      size_t idx = (size_t)pix * (size_t)C + (size_t)c;
      if (y_f32) y_f32[idx] = v;
      if (y_f16) y_f16[idx] = __float2half_rn(v);
    }
  EC_PAR_FOR_END
  if (y_f32) ec_hal_mark_host_dirty(y_f32);
  if (y_f16) ec_hal_mark_host_dirty(y_f16);
#endif
}

extern "C" void ec_av_qwen_qk_rope_f32(
    const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_out, float *k_out, float *v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float theta, float eps, int apply_rope,
    cudaStream_t stream) {
  int total_warps = (q_in ? Lq * Hq : 0) + (k_in ? Lkv * Hkv : 0);
  if (total_warps <= 0) return;
#ifdef __CUDACC__
  k_av_qwen_qk_rope_f32<<<(total_warps + 7) / 8, 256, 0, stream>>>(
      q_in, k_in, v_in, q_norm_w, k_norm_w, q_out, k_out, v_out,
      Lq, Lkv, Hq, Hkv, D, theta, eps, apply_rope);
#else
#ifdef EC_BACKEND_VULKAN
  if (apply_rope && Lq == Lkv && q_in && k_in && v_in && q_norm_w && k_norm_w &&
      ec_vk_k_qwen3_qk_rope(q_in, k_in, v_in, q_norm_w, k_norm_w, q_out, k_out, v_out, Lq, Hq, Hkv, D, theta, eps) == 0)
    return;
#endif
  ec_hal_sync_all_for_cpu(stream);
  const int half = D >> 1;
  auto run_role = [&](const float *in, const float *nw, float *out, const float *vin, float *vout, int L, int H) {
    EC_PAR_FOR_BEGIN(idx, (long)L * H)
      int pos = (int)(idx / H), h = (int)(idx % H);
      const float *src = in + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D;
      float *dst = out + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D;
      const float *vs = vin ? (vin + ((size_t)pos * (size_t)H + (size_t)h) * (size_t)D) : NULL;
      float *vo = vout ? (vout + ((size_t)h * (size_t)L + (size_t)pos) * (size_t)D) : NULL;
      float inv = 1.0f;
      if (nw) {
        double sq = 0.0;
        for (int d = 0; d < D; d++) sq += (double)src[d] * src[d];
        inv = 1.0f / sqrtf((float)(sq / D) + eps);
      }
      for (int j = 0; j < half; j++) {
        float x0 = src[j] * (nw ? (inv * nw[j]) : 1.0f);
        float x1 = src[j + half] * (nw ? (inv * nw[j + half]) : 1.0f);
        if (apply_rope) {
          double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
          float cs = (float)cos(ang), sn = (float)sin(ang);
          dst[j] = x0 * cs - x1 * sn; dst[j + half] = x1 * cs + x0 * sn;
        } else {
          dst[j] = x0; dst[j + half] = x1;
        }
        if (vs && vo) { vo[j] = vs[j]; vo[j + half] = vs[j + half]; }
      }
    EC_PAR_FOR_END
    ec_hal_mark_host_dirty(out);
    if (vout) ec_hal_mark_host_dirty(vout);
  };
  if (q_in) run_role(q_in, q_norm_w, q_out, NULL, NULL, Lq, Hq);
  if (k_in) run_role(k_in, k_norm_w, k_out, v_in, v_out, Lkv, Hkv);
#endif
}

extern "C" void ec_av_qwen_gqa_attn_bf16(
    const float *Q, const float *K, const float *V, const uint8_t *mask,
    uint16_t *O_bf16, int Lq, int Lkv, int Hq, int Hkv, int D,
    float scale, int mode, int window, cudaStream_t stream) {
  int total_warps = Lq * Hq;
  if (total_warps <= 0) return;
#ifdef __CUDACC__
  k_av_qwen_gqa_attn_bf16<<<(total_warps + 7) / 8, 256, 0, stream>>>(
      Q, K, V, mask, O_bf16, Lq, Lkv, Hq, Hkv, D, scale, mode, window);
#else
#ifdef EC_BACKEND_VULKAN
  if (mode == 0 && Lq == Lkv && mask &&
      ec_vk_k_qwen3_gqa_attn(Q, K, V, mask, O_bf16, Lq, Hq, Hkv, D, scale) == 0)
    return;
#endif
  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(pair, (long)Lq * Hq)
    int qpos = (int)(pair / Hq), hq = (int)(pair % Hq), hkv = hq / (Hq / Hkv);
    const float *qv = Q + ((size_t)hq * (size_t)Lq + (size_t)qpos) * (size_t)D;
    const float *kb = K + (size_t)hkv * (size_t)Lkv * (size_t)D;
    const float *vb = V + (size_t)hkv * (size_t)Lkv * (size_t)D;
    int k_start = 0, k_end = Lkv - 1;
    if (mode == 0) {
      k_end = (qpos < Lkv) ? qpos : (Lkv - 1);
    } else if (mode == 2) {
      k_start = qpos - window; if (k_start < 0) k_start = 0;
      k_end   = qpos + window; if (k_end >= Lkv) k_end = Lkv - 1;
    }
    float acc[256] = {0};
    float m_max = -1e30f, l_sum = 0.0f;
    for (int kpos = k_start; kpos <= k_end; kpos++) {
      if (mask && mask[kpos] == 0) continue;
      const float *kv = kb + (size_t)kpos * (size_t)D;
      double dot = 0.0;
      for (int d = 0; d < D; d++) dot += (double)qv[d] * kv[d];
      float sc = (float)dot * scale;
      float nm = (sc > m_max) ? sc : m_max;
      float al = expf(m_max - nm), p = expf(sc - nm);
      l_sum = l_sum * al + p;
      m_max = nm;
      const float *vv = vb + (size_t)kpos * (size_t)D;
      for (int d = 0; d < D; d++) acc[d] = acc[d] * al + p * vv[d];
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / fmaxf(l_sum, 1e-20f)) : 0.0f;
    uint16_t *out = O_bf16 + ((size_t)qpos * (size_t)Hq + (size_t)hq) * (size_t)D;
    for (int d = 0; d < D; d++) out[d] = ec_f32_to_bf16_h(acc[d] * inv_l);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(O_bf16);
#endif
}

extern "C" void ec_av_rmsnorm_silu(
    const float *x, const float *w, float *y_f32, uint16_t *y_bf16,
    int rows, int dim, float eps, int apply_silu, cudaStream_t stream) {
  if (!x || rows <= 0 || dim <= 0) return;
  if (!apply_silu) {
    ec_ops_rmsnorm_adaln(x, w, NULL, NULL, y_f32, y_bf16, rows, dim, eps, stream);
    return;
  }
#ifdef __CUDACC__
  k_av_rmsnorm_silu<<<rows, 256, 0, stream>>>(x, w, y_f32, y_bf16, rows, dim, eps, 1);
#else
  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(r, rows)
    const float *xr = x + (size_t)r * (size_t)dim;
    double ss = 0.0;
    for (int c = 0; c < dim; c++) ss += (double)xr[c] * xr[c];
    float inv = 1.0f / sqrtf((float)(ss / dim) + eps);
    float *yf = y_f32 ? (y_f32 + (size_t)r * (size_t)dim) : NULL;
    uint16_t *yb = y_bf16 ? (y_bf16 + (size_t)r * (size_t)dim) : NULL;
    for (int c = 0; c < dim; c++) {
      float v = ec_silu_h(xr[c] * inv * (w ? w[c] : 1.0f));
      if (yf) yf[c] = v;
      if (yb) yb[c] = ec_f32_to_bf16_h(v);
    }
  EC_PAR_FOR_END
  if (y_f32) ec_hal_mark_host_dirty(y_f32);
  if (y_bf16) ec_hal_mark_host_dirty(y_bf16);
#endif
}

extern "C" void ec_av_geglu_pair_bf16(
    const float *gate, const float *up, uint16_t *out, size_t n, cudaStream_t stream) {
  if (!n) return;
#ifdef __CUDACC__
  k_av_geglu_pair_bf16<<<(unsigned)((n + 255u) / 256u), 256, 0, stream>>>(gate, up, out, n);
#else
  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(i, (long)n)
    out[i] = ec_f32_to_bf16_h(ec_gelu_tanh_h(gate[i]) * up[i]);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(out);
#endif
}

extern "C" void ec_av_euler_step(
    float *dst, const float *src, float scale, size_t n, cudaStream_t stream) {
  if (!n) return;
#ifdef __CUDACC__
  k_av_euler_step<<<(unsigned)((n + 255u) / 256u), 256, 0, stream>>>(dst, src, scale, n);
#else
  ec_hal_sync_all_for_cpu(stream);
  EC_PAR_FOR_BEGIN(i, (long)n)
    dst[i] += scale * src[i];
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(dst);
#endif
}

extern "C" void ec_av_add_mod2(
    const float *mod2, const float *e, float *out2, int dim, cudaStream_t stream) {
  if (dim <= 0) return;
#ifdef __CUDACC__
  k_av_add_mod2<<<(2 * dim + 255) / 256, 256, 0, stream>>>(mod2, e, out2, dim);
#else
  ec_hal_sync_all_for_cpu(stream);
  for (int i = 0; i < 2 * dim; i++) out2[i] = mod2[i] + e[i % dim];
  ec_hal_mark_host_dirty(out2);
#endif
}

// ===========================================================================
// 4. Shared Host Helpers (LoRA Signature, Gaussian Noise, FP8 LUT, Streaming)
// ===========================================================================
extern "C" void ec_av_build_lora_sig(
    const ec_lora_spec_t *loras, int n_loras, const char *prefix, char *out, size_t cap) {
  if (!out || cap == 0) return;
  size_t pos = 0;
  if (prefix && prefix[0]) {
    int w = snprintf(out, cap, "%s", prefix);
    if (w > 0) pos = ((size_t)w < cap) ? (size_t)w : (cap - 1);
  } else {
    out[0] = '\0';
  }
  for (int i = 0; i < n_loras && i < EC_LORA_MAX_STACK && pos + 8 < cap; i++) {
    if (!loras || !loras[i].path[0]) continue;
    int w = snprintf(out + pos, cap - pos, "%s@%.4f;", loras[i].path, loras[i].strength);
    if (w < 0 || (size_t)w >= cap - pos) break;
    pos += (size_t)w;
  }
}

extern "C" void ec_av_fill_gaussian(float *dst, size_t n, uint64_t init_state) {
  uint64_t st = init_state;
  for (size_t i = 0; i < n; i += 2) {
    double u1 = ((double)(ec_sm64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(ec_sm64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1));
    double ang = 6.28318530717958647692 * u2;
    dst[i] = (float)(r * cos(ang));
    if (i + 1 < n) dst[i + 1] = (float)(r * sin(ang));
  }
}

extern "C" void ec_av_build_fp8_lut(float out_lut[256]) {
  for (int i = 0; i < 256; i++) out_lut[i] = ec_fp8_e4m3_to_f32_h((uint8_t)i);
}

static const ec_st_entry_t *av_find_tensor_flex(const ec_safetensors_t *st, const char *name) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (e) return e;
  char alt[256];
  snprintf(alt, sizeof alt, "model.diffusion_model.%s", name);
  e = ec_st_find(st, alt);
  if (e) return e;
  snprintf(alt, sizeof alt, "diffusion_model.%s", name);
  return ec_st_find(st, alt);
}

extern "C" int ec_av_stream_bf16_into(
    const ec_safetensors_t *st, const char *name, uint16_t *dst_d,
    size_t expected_n, cudaStream_t stream) {
  const ec_st_entry_t *e = av_find_tensor_flex(st, name);
  if (!e || !dst_d) return -1;
  size_t n = 1;
  for (int i = 0; i < e->rank; i++) n *= (size_t)e->shape[i];
  if (expected_n > 0 && n != expected_n) return -1;
  if (e->dtype == EC_DTYPE_BF16) {
    cudaMemcpyAsync(dst_d, ec_st_ptr(st, e), n * 2u, cudaMemcpyHostToDevice, stream);
  } else if (e->dtype == EC_DTYPE_F32) {
    const float *src = (const float *)ec_st_ptr(st, e);
    uint16_t *tmp = (uint16_t *)malloc(n * 2u);
    if (!tmp) return -1;
    for (size_t i = 0; i < n; i++) tmp[i] = ec_f32_to_bf16_h(src[i]);
    cudaMemcpy(dst_d, tmp, n * 2u, cudaMemcpyHostToDevice);
    free(tmp);
  } else {
    return -1;
  }
  return 0;
}

extern "C" int ec_av_stream_f32_into(
    const ec_safetensors_t *st, const char *name, float *dst_d,
    uint16_t *tmp_bf16_d, size_t expected_n, cudaStream_t stream) {
  const ec_st_entry_t *e = av_find_tensor_flex(st, name);
  if (!e) return -1;
  size_t n = 1;
  for (int i = 0; i < e->rank; i++) n *= (size_t)e->shape[i];
  if (expected_n > 0 && n != expected_n) return -1;
  if (e->dtype == EC_DTYPE_BF16) {
    if (tmp_bf16_d) {
      cudaMemcpyAsync(tmp_bf16_d, ec_st_ptr(st, e), n * 2u, cudaMemcpyHostToDevice, stream);
      ec_ops_bf16_to_f32(tmp_bf16_d, dst_d, (long)n, stream);
    } else {
      float *h = (float *)malloc(n * sizeof(float));
      if (!h) return -1;
      const uint16_t *p = (const uint16_t *)ec_st_ptr(st, e);
      for (size_t i = 0; i < n; i++) h[i] = ec_bf16_to_f32_h(p[i]);
      cudaMemcpyAsync(dst_d, h, n * sizeof(float), cudaMemcpyHostToDevice, stream);
      cudaStreamSynchronize(stream);
      free(h);
    }
  } else if (e->dtype == EC_DTYPE_F32) {
    cudaMemcpyAsync(dst_d, ec_st_ptr(st, e), n * sizeof(float), cudaMemcpyHostToDevice, stream);
  } else {
    return -1;
  }
  return 0;
}

extern "C" void ec_av_free_qmat(ec_av_qmat_t *m) {
  if (!m) return;
  cudaFree(m->q8); cudaFree(m->sc); cudaFree(m->bf16);
  memset(m, 0, sizeof *m);
}

extern "C" int ec_av_load_qmat(
    const ec_safetensors_t *st, const char *name, ec_av_qmat_t *m,
    int out_d, int in_d,
    const ec_lora_spec_t *loras, int n_loras, ec_lora_apply_stats_t *lstats,
    uint16_t *stage_bf16, int exact_mode, int want_row_sc, cudaStream_t stream) {
  memset(m, 0, sizeof *m);
  const ec_st_entry_t *e = av_find_tensor_flex(st, name);
  if (!e) return -1;
  if (exact_mode) {
    m->bf16 = ec_st_upload_bf16_ex(st, e->name, stream, NULL);
    if (!m->bf16) return -1;
    if (n_loras > 0) ec_lora_fuse_onto_bf16(m->bf16, out_d, in_d, name, loras, n_loras, lstats, stream);
    return 0;
  }
  const size_t n = (size_t)out_d * (size_t)in_d;
  size_t en = 1;
  for (int i = 0; i < e->rank; i++) en *= (size_t)e->shape[i];
  if (en != n) return -1;
  if (e->dtype == EC_DTYPE_BF16) {
    cudaMemcpyAsync(stage_bf16, ec_st_ptr(st, e), n * 2u, cudaMemcpyHostToDevice, stream);
  } else {
    uint16_t *tmp = ec_st_upload_bf16_ex(st, e->name, stream, NULL);
    if (!tmp) return -1;
    cudaMemcpyAsync(stage_bf16, tmp, n * 2u, cudaMemcpyDeviceToDevice, stream);
    cudaStreamSynchronize(stream);
    cudaFree(tmp);
  }
  if (n_loras > 0) ec_lora_fuse_onto_bf16(stage_bf16, out_d, in_d, name, loras, n_loras, lstats, stream);
  size_t sc_cnt = want_row_sc ? (size_t)out_d : ((size_t)out_d * (size_t)(in_d >> 6));
  if (cudaMalloc(&m->q8, n) != cudaSuccess ||
      cudaMalloc(&m->sc, sc_cnt * sizeof(float)) != cudaSuccess) {
    ec_av_free_qmat(m); return -1;
  }
  m->is_row_sc = want_row_sc ? 1 : 0;
  int rc = want_row_sc ? ec_ops_quantize_bf16_i8_row(stage_bf16, m->q8, m->sc, out_d, in_d, stream)
                       : ec_ops_quantize_bf16_q8g64(stage_bf16, m->q8, m->sc, out_d, in_d, stream);
  if (rc != 0) { ec_av_free_qmat(m); return -1; }
  return 0;
}

extern "C" void ec_av_vae_cache_free(ec_av_vae_cache_t *vc) {
  if (!vc) return;
  for (int i = 0; i < vc->n_tensors; i++) cudaFree(vc->tensors[i].ptr);
  cudaFree(vc->dec_arena);
  memset(vc, 0, sizeof *vc);
}

static void *av_vae_cache_find(ec_av_vae_cache_t *vc, int kind, const char *name) {
  for (int i = 0; i < vc->n_tensors; i++)
    if (vc->tensors[i].kind == kind && strcmp(vc->tensors[i].name, name) == 0) return vc->tensors[i].ptr;
  return NULL;
}

static void av_vae_cache_put(ec_av_vae_cache_t *vc, int kind, const char *name, void *ptr) {
  if (ptr && vc->n_tensors < EC_AV_VAE_MAX_TENSORS) {
    snprintf(vc->tensors[vc->n_tensors].name, sizeof vc->tensors[0].name, "%s", name);
    vc->tensors[vc->n_tensors].ptr = ptr;
    vc->tensors[vc->n_tensors].kind = kind;
    vc->n_tensors++;
  }
}

extern "C" float *ec_av_vae_get_f32(ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *name, cudaStream_t stream) {
  void *hit = av_vae_cache_find(vc, 1, name);
  if (hit) return (float *)hit;
  const ec_st_entry_t *e = av_find_tensor_flex(st, name);
  if (!e) return NULL;
  float *d = ec_st_upload_f32_stream_ex(st, e->name, stream, NULL);
  av_vae_cache_put(vc, 1, name, d);
  return d;
}

extern "C" uint16_t *ec_av_vae_get_bf16(ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *name, int ro_hint, cudaStream_t stream) {
  void *hit = av_vae_cache_find(vc, 0, name);
  if (hit) return (uint16_t *)hit;
  const ec_st_entry_t *e = av_find_tensor_flex(st, name);
  if (!e) return NULL;
  uint16_t *d = ro_hint ? ec_st_upload_bf16_ro_ex(st, e->name, stream, NULL)
                        : ec_st_upload_bf16_ex(st, e->name, stream, NULL);
  av_vae_cache_put(vc, 0, name, d);
  return d;
}

extern "C" uint16_t *ec_av_vae_get_ohwi_3x3_bf16(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *name,
    int Cout, int Cin, int pad_cin_to, cudaStream_t stream) {
  int kind = (pad_cin_to > Cin) ? 3 : 2;
  void *hit = av_vae_cache_find(vc, kind, name);
  if (hit) return (uint16_t *)hit;
  const ec_st_entry_t *e = av_find_tensor_flex(st, name);
  if (!e) return NULL;
  size_t en = 1;
  for (int i = 0; i < e->rank; i++) en *= (size_t)e->shape[i];
  if (en != (size_t)Cout * (size_t)Cin * 9u) return NULL;
  int eff_cin = (pad_cin_to > Cin) ? pad_cin_to : Cin;
  size_t nelem = (size_t)Cout * 9u * (size_t)eff_cin;
  uint16_t *h = (uint16_t *)calloc(nelem, sizeof(uint16_t));
  if (!h) return NULL;
  const void *src = ec_st_ptr(st, e);
  for (int oc = 0; oc < Cout; oc++)
    for (int ic = 0; ic < Cin; ic++)
      for (int tap = 0; tap < 9; tap++) {
        size_t si = ((size_t)oc * (size_t)Cin + (size_t)ic) * 9u + (size_t)tap;
        size_t di = ((size_t)oc * 9u + (size_t)tap) * (size_t)eff_cin + (size_t)ic;
        if (e->dtype == EC_DTYPE_BF16)     h[di] = ((const uint16_t *)src)[si];
        else if (e->dtype == EC_DTYPE_F32) h[di] = ec_f32_to_bf16_h(((const float *)src)[si]);
        else if (e->dtype == EC_DTYPE_F16) h[di] = ec_f32_to_bf16_h(ec_f16_to_f32_h(((const uint16_t *)src)[si]));
      }
  uint16_t *d = NULL;
  if (cudaMalloc(&d, nelem * 2u) != cudaSuccess) { free(h); return NULL; }
  cudaMemcpyAsync(d, h, nelem * 2u, cudaMemcpyHostToDevice, stream);
  cudaStreamSynchronize(stream);
  free(h);
  av_vae_cache_put(vc, kind, name, d);
  return d;
}

extern "C" void ec_av_fp8_to_bf16_scaled(
    const uint8_t *src_fp8_d, float scale, uint16_t *dst_bf16_d, size_t n, cudaStream_t stream) {
  if (!src_fp8_d || !dst_bf16_d || n == 0) return;
#ifdef __CUDACC__
  static int s_fp8_lut_ready = 0;
  if (!s_fp8_lut_ready) {
    float lut_h[256];
    ec_av_build_fp8_lut(lut_h);
    cudaMemcpyToSymbol(c_av_fp8_e4m3_lut, lut_h, sizeof lut_h);
    s_fp8_lut_ready = 1;
  }
  k_av_fp8_to_bf16_scaled<<<(int)((n + 255u) / 256u), 256, 0, stream>>>(src_fp8_d, scale, dst_bf16_d, n);
#else
  static float s_lut_h[256];
  static int s_lut_ready = 0;
  if (!s_lut_ready) { ec_av_build_fp8_lut(s_lut_h); s_lut_ready = 1; }
  ec_hal_sync_all_for_cpu(stream);
  for (size_t i = 0; i < n; i++) dst_bf16_d[i] = ec_f32_to_bf16_h(s_lut_h[src_fp8_d[i]] * scale);
  ec_hal_mark_host_dirty(dst_bf16_d);
#endif
}

// ===========================================================================
// 4b. Shared 2D NHWC AutoencoderKL VAE Building Blocks (FLUX.2 + Z-Image)
// ===========================================================================
extern "C" int ec_av_vae_gn_silu_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *prefix,
    const float *x_nhwc, uint16_t *y_bf16, float *stats64_d,
    int M, int C, int apply_silu, cudaStream_t stream) {
  char kw[192], kb[192];
  snprintf(kw, sizeof kw, "%s.weight", prefix);
  snprintf(kb, sizeof kb, "%s.bias", prefix);
  float *g = ec_av_vae_get_f32(vc, st, kw, stream);
  float *b = ec_av_vae_get_f32(vc, st, kb, stream);
  if (!g || !b) return -1;
  return ec_ops_nhwc_gn_silu_bf16(x_nhwc, stats64_d, g, b, y_bf16, M, C, 1e-6f, apply_silu, stream);
}

extern "C" int ec_av_vae_conv3x3_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *prefix,
    const uint16_t *x_bf16, const float *res_f32, float *y_f32, uint16_t *y_bf16,
    int H, int W, int Cin, int Cout, int pad_cin_to, cudaStream_t stream) {
  char kw[192], kb[192];
  snprintf(kw, sizeof kw, "%s.weight", prefix);
  snprintf(kb, sizeof kb, "%s.bias", prefix);
  int eff_cin = (pad_cin_to > Cin) ? pad_cin_to : Cin;
  uint16_t *w_ohwi = ec_av_vae_get_ohwi_3x3_bf16(vc, st, kw, Cout, Cin, pad_cin_to, stream);
  float    *b_f32  = ec_av_vae_get_f32(vc, st, kb, stream);
  if (!w_ohwi || !b_f32) return -1;
  return ec_ops_conv2d_3x3_nhwc_bf16(x_bf16, w_ohwi, b_f32, res_f32, y_f32, y_bf16, H, W, eff_cin, Cout, stream);
}

extern "C" int ec_av_vae_resnet_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st,
    const char *prefix, const char *shortcut_name,
    float *cur, float *nxt, float *h_opt, uint16_t *tmp_bf16, float *stats64_d,
    int Cin, int Cout, int H, int W, cudaStream_t stream) {
  const int M = H * W;
  char k[224];
  if (!h_opt) {
    // Zero-h_buf VRAM-saving path (Z-Image 1024^2: saves 1.5 GB VRAM)
    if (Cin != Cout) {
      ec_ops_f32_to_bf16(cur, tmp_bf16, (long)M * Cin, stream);
      snprintf(k, sizeof k, "%s.%s.weight", prefix, shortcut_name); uint16_t *ws = ec_av_vae_get_bf16(vc, st, k, 0, stream);
      snprintf(k, sizeof k, "%s.%s.bias",   prefix, shortcut_name); float    *bs = ec_av_vae_get_f32(vc, st, k, stream);
      if (!ws || !bs) return -1;
      ec_ops_gemm_bf16(tmp_bf16, ws, bs, nxt, NULL, M, Cout, Cin, stream);
      snprintf(k, sizeof k, "%s.norm1", prefix);
      if (ec_av_vae_gn_silu_nhwc(vc, st, k, cur, tmp_bf16, stats64_d, M, Cin, 1, stream) != 0) return -1;
      snprintf(k, sizeof k, "%s.conv1", prefix);
      if (ec_av_vae_conv3x3_nhwc(vc, st, k, tmp_bf16, NULL, cur, NULL, H, W, Cin, Cout, 0, stream) != 0) return -1;
      snprintf(k, sizeof k, "%s.norm2", prefix);
      if (ec_av_vae_gn_silu_nhwc(vc, st, k, cur, tmp_bf16, stats64_d, M, Cout, 1, stream) != 0) return -1;
      snprintf(k, sizeof k, "%s.conv2", prefix);
      return ec_av_vae_conv3x3_nhwc(vc, st, k, tmp_bf16, nxt, nxt, NULL, H, W, Cout, Cout, 0, stream);
    }
    snprintf(k, sizeof k, "%s.norm1", prefix);
    if (ec_av_vae_gn_silu_nhwc(vc, st, k, cur, tmp_bf16, stats64_d, M, Cin, 1, stream) != 0) return -1;
    snprintf(k, sizeof k, "%s.conv1", prefix);
    if (ec_av_vae_conv3x3_nhwc(vc, st, k, tmp_bf16, NULL, nxt, NULL, H, W, Cin, Cout, 0, stream) != 0) return -1;
    snprintf(k, sizeof k, "%s.norm2", prefix);
    if (ec_av_vae_gn_silu_nhwc(vc, st, k, nxt, tmp_bf16, stats64_d, M, Cout, 1, stream) != 0) return -1;
    snprintf(k, sizeof k, "%s.conv2", prefix);
    return ec_av_vae_conv3x3_nhwc(vc, st, k, tmp_bf16, cur, nxt, NULL, H, W, Cout, Cout, 0, stream);
  }
  snprintf(k, sizeof k, "%s.norm1", prefix);
  if (ec_av_vae_gn_silu_nhwc(vc, st, k, cur, tmp_bf16, stats64_d, M, Cin, 1, stream) != 0) return -1;
  snprintf(k, sizeof k, "%s.conv1", prefix);
  if (ec_av_vae_conv3x3_nhwc(vc, st, k, tmp_bf16, NULL, h_opt, NULL, H, W, Cin, Cout, 0, stream) != 0) return -1;
  const float *res_ptr = cur;
  if (Cin != Cout) {
    ec_ops_f32_to_bf16(cur, tmp_bf16, (long)M * Cin, stream);
    snprintf(k, sizeof k, "%s.%s.weight", prefix, shortcut_name); uint16_t *ws = ec_av_vae_get_bf16(vc, st, k, 1, stream);
    snprintf(k, sizeof k, "%s.%s.bias",   prefix, shortcut_name); float    *bs = ec_av_vae_get_f32(vc, st, k, stream);
    if (!ws || !bs) return -1;
    ec_ops_gemm_bf16(tmp_bf16, ws, bs, nxt, NULL, M, Cout, Cin, stream);
    res_ptr = nxt;
  }
  snprintf(k, sizeof k, "%s.norm2", prefix);
  if (ec_av_vae_gn_silu_nhwc(vc, st, k, h_opt, tmp_bf16, stats64_d, M, Cout, 1, stream) != 0) return -1;
  snprintf(k, sizeof k, "%s.conv2", prefix);
  return ec_av_vae_conv3x3_nhwc(vc, st, k, tmp_bf16, res_ptr, nxt, NULL, H, W, Cout, Cout, 0, stream);
}

extern "C" int ec_av_vae_mid_attn_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st,
    const char *prefix, int ldm_keys,
    float *x_nhwc, uint16_t *qkv_bf_scratch, float *out_f32_scratch,
    uint16_t *tmp_bf16, float *stats64_d,
    int C, int H, int W, cudaStream_t stream) {
  const int S = H * W;
  const int ro_hint = ldm_keys ? 0 : 1;
  char tk[224];
  snprintf(tk, sizeof tk, "%s.%s", prefix, ldm_keys ? "norm" : "group_norm");
  if (ec_av_vae_gn_silu_nhwc(vc, st, tk, x_nhwc, tmp_bf16, stats64_d, S, C, 0, stream) != 0) return -1;

  const char *kq = ldm_keys ? "q" : "to_q";
  const char *kk = ldm_keys ? "k" : "to_k";
  const char *kv = ldm_keys ? "v" : "to_v";
  const char *ko = ldm_keys ? "proj_out" : "to_out.0";
  snprintf(tk, sizeof tk, "%s.%s.weight", prefix, kq); uint16_t *wq = ec_av_vae_get_bf16(vc, st, tk, ro_hint, stream);
  snprintf(tk, sizeof tk, "%s.%s.bias",   prefix, kq); float    *bq = ec_av_vae_get_f32(vc, st, tk, stream);
  snprintf(tk, sizeof tk, "%s.%s.weight", prefix, kk); uint16_t *wk = ec_av_vae_get_bf16(vc, st, tk, ro_hint, stream);
  snprintf(tk, sizeof tk, "%s.%s.bias",   prefix, kk); float    *bk = ec_av_vae_get_f32(vc, st, tk, stream);
  snprintf(tk, sizeof tk, "%s.%s.weight", prefix, kv); uint16_t *wv = ec_av_vae_get_bf16(vc, st, tk, ro_hint, stream);
  snprintf(tk, sizeof tk, "%s.%s.bias",   prefix, kv); float    *bv = ec_av_vae_get_f32(vc, st, tk, stream);
  snprintf(tk, sizeof tk, "%s.%s.weight", prefix, ko); uint16_t *wo = ec_av_vae_get_bf16(vc, st, tk, ro_hint, stream);
  snprintf(tk, sizeof tk, "%s.%s.bias",   prefix, ko); float    *bo = ec_av_vae_get_f32(vc, st, tk, stream);
  if (!wq || !wk || !wv || !wo || (ldm_keys && (!bq || !bk || !bv || !bo))) return -1;

  const size_t blk = (size_t)S * (size_t)C;
  uint16_t *q_bf  = qkv_bf_scratch;
  uint16_t *k_bf  = q_bf + blk;
  uint16_t *v_bf  = k_bf + blk;
  uint16_t *ao_bf = v_bf + blk;
  float    *out   = out_f32_scratch ? out_f32_scratch : static_cast<float *>(static_cast<void *>(ao_bf + blk));
  ec_ops_gemm_bf16(tmp_bf16, wq, bq, NULL, q_bf, S, C, C, stream);
  ec_ops_gemm_bf16(tmp_bf16, wk, bk, NULL, k_bf, S, C, C, stream);
  ec_ops_gemm_bf16(tmp_bf16, wv, bv, NULL, v_bf, S, C, C, stream);
  if (ec_ops_split_d_attn_bf16(q_bf, k_bf, v_bf, ao_bf, S, C, 1.0f / sqrtf((float)C), stream) != 0) return -1;
  ec_ops_gemm_bf16(ao_bf, wo, bo, out, NULL, S, C, C, stream);
  ec_ops_add_inplace(x_nhwc, out, (long)S * C, stream);
  return 0;
}

// ===========================================================================
// 4c. Shared 8-Slot Host LRU Prompt Cache & Qwen3-4B Streaming Helpers
// ===========================================================================
extern "C" ec_av_prompt_slot_t *ec_av_prompt_cache_find(ec_av_prompt_cache_t *pc, const char *key) {
  if (!pc || !key) return NULL;
  for (int i = 0; i < EC_AV_PROMPT_CACHE_SLOTS; i++) {
    if (pc->slots[i].valid && pc->slots[i].emb_bf16 && strcmp(pc->slots[i].key, key) == 0) {
      pc->slots[i].lru_tick = ++pc->clock;
      return &pc->slots[i];
    }
  }
  return NULL;
}

extern "C" ec_av_prompt_slot_t *ec_av_prompt_cache_alloc(
    ec_av_prompt_cache_t *pc, const char *key, int L, size_t elems) {
  if (!pc || elems == 0) return NULL;
  int victim = 0;
  uint64_t best = UINT64_MAX;
  for (int i = 0; i < EC_AV_PROMPT_CACHE_SLOTS; i++) {
    if (!pc->slots[i].valid) { victim = i; break; }
    if (pc->slots[i].lru_tick < best) { best = pc->slots[i].lru_tick; victim = i; }
  }
  ec_av_prompt_slot_t *sl = &pc->slots[victim];
  if (sl->cap_elems < elems || !sl->emb_bf16) {
    uint16_t *nb = (uint16_t *)realloc(sl->emb_bf16, elems * sizeof(uint16_t));
    if (!nb) return NULL;
    sl->emb_bf16 = nb;
    sl->cap_elems = elems;
  }
  snprintf(sl->key, sizeof sl->key, "%s", key ? key : "");
  sl->L = L;
  sl->lru_tick = ++pc->clock;
  sl->valid = 1;
  return sl;
}

extern "C" void ec_av_prompt_cache_free(ec_av_prompt_cache_t *pc) {
  if (!pc) return;
  for (int i = 0; i < EC_AV_PROMPT_CACHE_SLOTS; i++) {
    free(pc->slots[i].emb_bf16);
    pc->slots[i].emb_bf16 = NULL;
    pc->slots[i].valid = 0;
    pc->slots[i].cap_elems = 0;
  }
  pc->clock = 0;
}

extern "C" int ec_av_qwen3_embed_lookup(
    const ec_safetensors_t *st, const int32_t *ids, int L, int E, float *x_d, cudaStream_t stream) {
  if (!st || !ids || !x_d || L <= 0 || E <= 0) return -1;
  const ec_st_entry_t *e_emb = ec_st_find(st, "model.embed_tokens.weight");
  if (!e_emb || e_emb->dtype != EC_DTYPE_BF16 || e_emb->shape[0] <= 0) return -1;
  const uint16_t *emb_tab = (const uint16_t *)ec_st_ptr(st, e_emb);
  if (!emb_tab) return -1;
  float *x0_h = (float *)malloc((size_t)L * (size_t)E * sizeof(float));
  if (!x0_h) return -1;
  for (int t = 0; t < L; t++) {
    int id = ids[t];
    if (id < 0 || id >= (int)e_emb->shape[0]) id = 0;
    const uint16_t *row = emb_tab + (size_t)id * (size_t)E;
    for (int c = 0; c < E; c++) x0_h[(size_t)t * (size_t)E + (size_t)c] = ec_bf16_to_f32_h(row[c]);
  }
  cudaMemcpyAsync(x_d, x0_h, (size_t)L * (size_t)E * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaStreamSynchronize(stream);
  free(x0_h);
  return 0;
}

extern "C" int ec_av_qwen3_ws_alloc(
    ec_av_qwen3_ws_t *ws, int L, int E, int Hq, int Hkv, int D, int F,
    int alloc_stream_w, int alloc_q8) {
  if (!ws || L <= 0 || E <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0 || F <= 0) return -1;
  ec_av_qwen3_ws_t z = {};
  *ws = z;
  int ok = 1;
  ok = ok && (cudaMalloc(&ws->x_d,    (size_t)L * (size_t)E * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->h_bf,   (size_t)L * (size_t)E * 2u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->q_d,    (size_t)L * (size_t)(Hq * D) * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->k_d,    (size_t)L * (size_t)(Hkv * D) * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->v_d,    (size_t)L * (size_t)(Hkv * D) * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->qh_d,   (size_t)Hq * (size_t)L * (size_t)D * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->kh_d,   (size_t)Hkv * (size_t)L * (size_t)D * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->vh_d,   (size_t)Hkv * (size_t)L * (size_t)D * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->ao_bf,  (size_t)L * (size_t)(Hq * D) * 2u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->o_d,    (size_t)L * (size_t)E * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->g_d,    (size_t)L * (size_t)F * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->u_d,    (size_t)L * (size_t)F * 4u) == cudaSuccess);
  ok = ok && (cudaMalloc(&ws->mlp_bf, (size_t)L * (size_t)F * 2u) == cudaSuccess);
  if (alloc_q8) {
    ok = ok && (cudaMalloc(&ws->act_q8, (size_t)L * (size_t)F) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->act_sc, (size_t)L * (size_t)(F / 64) * 4u) == cudaSuccess);
  }
  if (alloc_stream_w) {
    ok = ok && (cudaMalloc(&ws->ln1,      (size_t)E * 4u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->ln2,      (size_t)E * 4u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->qn,       (size_t)D * 4u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->kn,       (size_t)D * 4u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->tmp_w_bf, (size_t)E * 2u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->wq,       (size_t)(Hq * D) * (size_t)E * 2u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->wk,       (size_t)(Hkv * D) * (size_t)E * 2u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->wv,       (size_t)(Hkv * D) * (size_t)E * 2u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->wo,       (size_t)E * (size_t)(Hq * D) * 2u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->wg,       (size_t)F * (size_t)E * 2u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->wu,       (size_t)F * (size_t)E * 2u) == cudaSuccess);
    ok = ok && (cudaMalloc(&ws->wd,       (size_t)E * (size_t)F * 2u) == cudaSuccess);
  }
  if (!ok) {
    ec_av_qwen3_ws_free(ws, 0);
    return -1;
  }
  return 0;
}

extern "C" void ec_av_qwen3_ws_free(ec_av_qwen3_ws_t *ws, int keep_x_d) {
  if (!ws) return;
  if (!keep_x_d) { cudaFree(ws->x_d); ws->x_d = NULL; }
  cudaFree(ws->h_bf); cudaFree(ws->q_d); cudaFree(ws->k_d); cudaFree(ws->v_d);
  cudaFree(ws->qh_d); cudaFree(ws->kh_d); cudaFree(ws->vh_d);
  cudaFree(ws->ao_bf); cudaFree(ws->o_d); cudaFree(ws->g_d); cudaFree(ws->u_d); cudaFree(ws->mlp_bf);
  cudaFree(ws->act_q8); cudaFree(ws->act_sc);
  cudaFree(ws->ln1); cudaFree(ws->ln2); cudaFree(ws->qn); cudaFree(ws->kn); cudaFree(ws->tmp_w_bf);
  cudaFree(ws->wq); cudaFree(ws->wk); cudaFree(ws->wv); cudaFree(ws->wo);
  cudaFree(ws->wg); cudaFree(ws->wu); cudaFree(ws->wd);
  float *saved_x = keep_x_d ? ws->x_d : NULL;
  ec_av_qwen3_ws_t z = {};
  *ws = z;
  ws->x_d = saved_x;
}

extern "C" void ec_av_qwen3_stream_layer_weights(
    const ec_safetensors_t *st, int layer_idx, ec_av_qwen3_ws_t *ws,
    int E, int Hq, int Hkv, int D, int F, cudaStream_t stream) {
  char key[160];
  snprintf(key, sizeof key, "model.layers.%d.input_layernorm.weight", layer_idx);
  ec_av_stream_f32_into(st, key, ws->ln1, ws->tmp_w_bf, (size_t)E, stream);
  snprintf(key, sizeof key, "model.layers.%d.self_attn.q_proj.weight", layer_idx);
  ec_av_stream_bf16_into(st, key, ws->wq, (size_t)(Hq * D) * (size_t)E, stream);
  snprintf(key, sizeof key, "model.layers.%d.self_attn.k_proj.weight", layer_idx);
  ec_av_stream_bf16_into(st, key, ws->wk, (size_t)(Hkv * D) * (size_t)E, stream);
  snprintf(key, sizeof key, "model.layers.%d.self_attn.v_proj.weight", layer_idx);
  ec_av_stream_bf16_into(st, key, ws->wv, (size_t)(Hkv * D) * (size_t)E, stream);
  snprintf(key, sizeof key, "model.layers.%d.self_attn.q_norm.weight", layer_idx);
  ec_av_stream_f32_into(st, key, ws->qn, ws->tmp_w_bf, (size_t)D, stream);
  snprintf(key, sizeof key, "model.layers.%d.self_attn.k_norm.weight", layer_idx);
  ec_av_stream_f32_into(st, key, ws->kn, ws->tmp_w_bf, (size_t)D, stream);
  snprintf(key, sizeof key, "model.layers.%d.self_attn.o_proj.weight", layer_idx);
  ec_av_stream_bf16_into(st, key, ws->wo, (size_t)E * (size_t)(Hq * D), stream);
  snprintf(key, sizeof key, "model.layers.%d.post_attention_layernorm.weight", layer_idx);
  ec_av_stream_f32_into(st, key, ws->ln2, ws->tmp_w_bf, (size_t)E, stream);
  snprintf(key, sizeof key, "model.layers.%d.mlp.gate_proj.weight", layer_idx);
  ec_av_stream_bf16_into(st, key, ws->wg, (size_t)F * (size_t)E, stream);
  snprintf(key, sizeof key, "model.layers.%d.mlp.up_proj.weight", layer_idx);
  ec_av_stream_bf16_into(st, key, ws->wu, (size_t)F * (size_t)E, stream);
  snprintf(key, sizeof key, "model.layers.%d.mlp.down_proj.weight", layer_idx);
  ec_av_stream_bf16_into(st, key, ws->wd, (size_t)E * (size_t)F, stream);
}

extern "C" void ec_av_qwen3_bf16_layer_fwd(
    ec_av_qwen3_ws_t *ws,
    const float *ln1, const float *ln2, const float *qn, const float *kn,
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv, const uint16_t *wo,
    const uint16_t *wg, const uint16_t *wu, const uint16_t *wd,
    const uint8_t *mask_d, int L, int E, int Hq, int Hkv, int D, int F,
    float attn_scale, cudaStream_t stream) {
  ec_ops_rmsnorm_adaln(ws->x_d, ln1, NULL, NULL, NULL, ws->h_bf, L, E, 1e-6f, stream);
  ec_ops_gemm_bf16(ws->h_bf, wq, NULL, ws->q_d, NULL, L, Hq * D, E, stream);
  ec_ops_gemm_bf16(ws->h_bf, wk, NULL, ws->k_d, NULL, L, Hkv * D, E, stream);
  ec_ops_gemm_bf16(ws->h_bf, wv, NULL, ws->v_d, NULL, L, Hkv * D, E, stream);
  ec_av_qwen_qk_rope_f32(
      ws->q_d, ws->k_d, ws->v_d, qn, kn, ws->qh_d, ws->kh_d, ws->vh_d,
      L, L, Hq, Hkv, D, 1000000.0f, 1e-6f, 1, stream);
  ec_av_qwen_gqa_attn_bf16(
      ws->qh_d, ws->kh_d, ws->vh_d, mask_d, ws->ao_bf, L, L, Hq, Hkv, D, attn_scale, 0, 0, stream);
  ec_ops_gemm_bf16(ws->ao_bf, wo, NULL, ws->o_d, NULL, L, E, Hq * D, stream);
  ec_ops_add_inplace(ws->x_d, ws->o_d, (long)L * E, stream);

  ec_ops_rmsnorm_adaln(ws->x_d, ln2, NULL, NULL, NULL, ws->h_bf, L, E, 1e-6f, stream);
  ec_ops_gemm_bf16(ws->h_bf, wg, NULL, ws->g_d, NULL, L, F, E, stream);
  ec_ops_gemm_bf16(ws->h_bf, wu, NULL, ws->u_d, NULL, L, F, E, stream);
  ec_ops_silu_mul_bf16(ws->g_d, ws->u_d, ws->mlp_bf, (long)L * F, stream);
  ec_ops_gemm_bf16(ws->mlp_bf, wd, NULL, ws->o_d, NULL, L, E, F, stream);
  ec_ops_add_inplace(ws->x_d, ws->o_d, (long)L * E, stream);
}

// ===========================================================================
// 5. Adaptive TeaCache / MagCache GPU Relative-L1 Residual Controller
// ===========================================================================
extern "C" void ec_teacache_init(
    ec_teacache_t *tc, int enabled, int n_steps, int warmup, int cooldown,
    int max_consec, float err_thresh, float poly_scale) {
  ec_teacache_t z = {};
  *tc = z;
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

extern "C" void ec_teacache_free(ec_teacache_t *tc) {
  if (!tc) return;
  if (tc->stats_d) { cudaFree(tc->stats_d); tc->stats_d = NULL; }
  tc->enabled = 0;
}

extern "C" int ec_teacache_should_skip_gpu(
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
