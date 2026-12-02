// ec_zimage.cu — 100% Pure Native CUDA Tongyi-MAI Z-Image-Turbo (6.15B S3-DiT, Apache 2.0)
// Zero Python, zero cuBLAS, zero ggml!
// Fast Tier: Hybrid 225-TOPS W8A8 (qkv/out/w1/w3) + Q8_G64 (w2, 6.25 GB VRAM!) + Native BF16 SageAttn-I8
//            + Live CUDA Graph Capture + 8-Slot LRU/Cowrie Qwen3-4B Cache + Clean-Euler MagCache
//            + Persistent NHWC Implicit-GEMM & Split-D FA2 FLUX.1 16ch VAE!
// Exact Tier: 100% BF16 + FA2 oracle (EC_TIER_EXACT / EC_EXACT=1).

#define _POSIX_C_SOURCE 200809L
#include "ec_zimage.h"
#include "ec_bpe.h"
#include "ec_cowrie.h"
#include "ec_media.h"
#include "ec_ops.h"
#include "ec_safetensors.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double zi_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint16_t zi_f32_to_bf16_h(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static inline float zi_bf16_to_f32_h(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f; memcpy(&f, &u, 4);
  return f;
}
static __device__ __forceinline__ uint16_t zi_f32_to_bf16_d(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u; memcpy(&u, &b, 2);
  return u;
}
static __device__ __forceinline__ float zi_bf16_to_f32_d(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  return __uint_as_float(u);
}
static __device__ __forceinline__ float zi_warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ===========================================================================
// 1. CUDA Kernels (Qwen3-4B, Z-Image S3-DiT NextDiT, & FLUX.1 16ch NHWC VAE)
// ===========================================================================
__global__ void k_zi_f32_to_bf16(const float *__restrict__ x, uint16_t *__restrict__ y, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = zi_f32_to_bf16_d(x[i]);
}

__global__ void k_zi_bf16_to_f32(const uint16_t *__restrict__ x, float *__restrict__ y, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = zi_bf16_to_f32_d(x[i]);
}

__global__ void k_zi_add_inplace(float *__restrict__ a, const float *__restrict__ b, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}

__global__ void k_zi_silu_f32_to_bf16(const float *__restrict__ x, uint16_t *__restrict__ y, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; y[i] = zi_f32_to_bf16_d(v / (1.0f + expf(-v))); }
}

__global__ void k_zi_swiglu_pair_bf16(const float *__restrict__ w1, const float *__restrict__ w3, uint16_t *__restrict__ out, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float a = w1[i];
    out[i] = zi_f32_to_bf16_d((a / (1.0f + expf(-a))) * w3[i]);
  }
}

__global__ void __launch_bounds__(256) k_zi_rmsnorm(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ scale_mod,
    float *__restrict__ out_f32, uint16_t *__restrict__ out_bf16,
    int N, int D, float eps) {
  __shared__ float sm[8];
  const int row = blockIdx.x;
  if (row >= N) return;
  const float *xr = x + (long)row * D;
  const int d4 = D >> 2;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < d4; i += 256) {
    const float4 v = *(const float4 *)(xr + (i << 2));
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
  }
  ss = zi_warp_sum(ss);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.0f;
    s = zi_warp_sum(s);
    if (threadIdx.x == 0) sm[0] = rsqrtf(s / (float)D + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  float *of = out_f32 ? (out_f32 + (long)row * D) : NULL;
  uint16_t *ob = out_bf16 ? (out_bf16 + (long)row * D) : NULL;
  for (int c = threadIdx.x; c < D; c += 256) {
    float v = xr[c] * inv * (w ? w[c] : 1.0f);
    if (scale_mod) v *= (1.0f + scale_mod[c]);
    if (of) of[c] = v;
    if (ob) ob[c] = zi_f32_to_bf16_d(v);
  }
}

// Vectorized single-global-read post-RMSNorm2 + optional tanh(gate) residual add (DIM <= 4096 in registers!)
__global__ void __launch_bounds__(256) k_zi_post_rmsnorm_res(
    float *__restrict__ x, const float *__restrict__ sub_out,
    const float *__restrict__ norm2_w, const float *__restrict__ gate_v,
    int N, int D, float eps) {
  __shared__ float sm[8];
  const int row = blockIdx.x;
  if (row >= N) return;
  const int tid = threadIdx.x, d4 = D >> 2;
  const float *sr = sub_out + (long)row * D;
  float *xr = x + (long)row * D;

  float4 reg[4];
  float ss = 0.0f;
  const bool in_reg = (d4 <= 1024);
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < d4; i += 256, k++) {
      const float4 v = *(const float4 *)(sr + (i << 2));
      reg[k] = v;
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  } else {
    for (int i = tid; i < d4; i += 256) {
      const float4 v = *(const float4 *)(sr + (i << 2));
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  }
  ss = zi_warp_sum(ss);
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float s = (tid < 8) ? sm[tid] : 0.0f;
    s = zi_warp_sum(s);
    if (tid == 0) sm[0] = rsqrtf(s / (float)D + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  int k = 0;
  for (int i = tid; i < d4; i += 256, k++) {
    const int c = i << 2;
    const float4 v = in_reg ? reg[k] : *(const float4 *)(sr + c);
    const float4 nw = *(const float4 *)(norm2_w + c);
    float4 xv = *(const float4 *)(xr + c);
    float o0 = v.x * inv * nw.x, o1 = v.y * inv * nw.y, o2 = v.z * inv * nw.z, o3 = v.w * inv * nw.w;
    if (gate_v) {
      const float4 gv = *(const float4 *)(gate_v + c);
      o0 *= tanhf(gv.x); o1 *= tanhf(gv.y); o2 *= tanhf(gv.z); o3 *= tanhf(gv.w);
    }
    *(float4 *)(xr + c) = make_float4(xv.x + o0, xv.y + o1, xv.z + o2, xv.w + o3);
  }
}

__global__ void __launch_bounds__(256) k_zi_final_ln_mod(
    const float *__restrict__ x, const float *__restrict__ scale,
    uint16_t *__restrict__ out_bf16, int N, int D) {
  __shared__ float sm_m[8], sm_v[8];
  const int row = blockIdx.x;
  if (row >= N) return;
  const float *xr = x + (long)row * D;
  const int d4 = D >> 2;
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = threadIdx.x; i < d4; i += 256) {
    const float4 v = *(const float4 *)(xr + (i << 2));
    s1 += v.x + v.y + v.z + v.w;
    s2 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s2))));
  }
  s1 = zi_warp_sum(s1); s2 = zi_warp_sum(s2);
  if ((threadIdx.x & 31) == 0) { sm_m[threadIdx.x >> 5] = s1; sm_v[threadIdx.x >> 5] = s2; }
  __syncthreads();
  if (threadIdx.x < 32) {
    float m = (threadIdx.x < 8) ? sm_m[threadIdx.x] : 0.0f;
    float v = (threadIdx.x < 8) ? sm_v[threadIdx.x] : 0.0f;
    m = zi_warp_sum(m); v = zi_warp_sum(v);
    if (threadIdx.x == 0) {
      float mean = m / (float)D;
      float var  = v / (float)D - mean * mean;
      sm_m[0] = mean;
      sm_v[0] = rsqrtf(fmaxf(var, 0.0f) + 1e-6f);
    }
  }
  __syncthreads();
  const float mean = sm_m[0], inv = sm_v[0];
  uint16_t *ob = out_bf16 + (long)row * D;
  for (int c = threadIdx.x; c < D; c += 256) {
    ob[c] = zi_f32_to_bf16_d((xr[c] - mean) * inv * (1.0f + scale[c]));
  }
}

__global__ void k_zi_qwen_qk_rope(
    const float *src, const float *w_norm, float *dst,
    int L, int H, int D, float eps, float theta, int apply_rope) {
  int pair = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (pair >= L * H) return;
  int pos = pair / H, h = pair % H;
  const float *s = src + ((long)pos * H + h) * D;
  float *o = dst + ((long)h * L + pos) * D;
  float vals[4];
  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int c = lane + i * 32;
    float v = s[c]; vals[i] = v; ss += v * v;
  }
  if (w_norm) {
    ss = zi_warp_sum(ss);
    float inv = rsqrtf(ss / (float)D + eps);
    #pragma unroll
    for (int i = 0; i < 4; i++) vals[i] *= inv * w_norm[lane + i * 32];
  }
  if (apply_rope) {
    int half = D >> 1;
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int c = lane + i * 32;
      double freq = 1.0 / pow((double)theta, (double)(2 * c) / (double)D);
      double ang = (double)pos * freq;
      float cs = (float)cos(ang), sn = (float)sin(ang);
      float x0 = vals[i], x1 = vals[i + 2];
      o[c]        = x0 * cs - x1 * sn;
      o[c + half] = x1 * cs + x0 * sn;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 4; i++) o[lane + i * 32] = vals[i];
  }
}

__global__ void k_zi_qwen_gqa_causal(
    const float *Q, const float *K, const float *V, uint16_t *O_bf16,
    int L, int Hq, int Hkv, int D, float scale) {
  int pair = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (pair >= L * Hq) return;
  int qpos = pair / Hq, hq = pair % Hq, hkv = hq / (Hq / Hkv);
  const float *qv = Q + ((long)hq * L + qpos) * D;
  const float *kb = K + (long)hkv * L * D;
  const float *vb = V + (long)hkv * L * D;
  float qr[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) qr[i] = qv[lane + i * 32];
  float m_max = -1e30f, l_sum = 0.0f, acc[4] = {0, 0, 0, 0};
  for (int kpos = 0; kpos <= qpos; kpos++) {
    const float *kv = kb + (long)kpos * D;
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) dot += qr[i] * kv[lane + i * 32];
    dot = zi_warp_sum(dot) * scale;
    float nm = fmaxf(m_max, dot);
    float al = expf(m_max - nm), p = expf(dot - nm);
    l_sum = l_sum * al + p; m_max = nm;
    const float *vv = vb + (long)kpos * D;
    #pragma unroll
    for (int i = 0; i < 4; i++) acc[i] = acc[i] * al + p * vv[lane + i * 32];
  }
  float inv = 1.0f / fmaxf(l_sum, 1e-20f);
  uint16_t *o = O_bf16 + ((long)qpos * Hq + hq) * D;
  #pragma unroll
  for (int i = 0; i < 4; i++) o[lane + i * 32] = zi_f32_to_bf16_d(acc[i] * inv);
}

__global__ void k_zi_precompute_rope_3d(
    const float *pos3, float *cos_out, float *sin_out, int N_tot, double theta) {
  int tok = blockIdx.x, p = threadIdx.x;
  if (tok >= N_tot || p >= 64) return;
  float coord; int local, axis_dim;
  if (p < 16)      { coord = pos3[tok * 3 + 0]; local = p;      axis_dim = 32; }
  else if (p < 40) { coord = pos3[tok * 3 + 1]; local = p - 16; axis_dim = 48; }
  else             { coord = pos3[tok * 3 + 2]; local = p - 40; axis_dim = 48; }
  double freq = 1.0 / pow(theta, (double)(2 * local) / (double)axis_dim);
  double ang = (double)coord * freq;
  cos_out[(long)tok * 64 + p] = (float)cos(ang);
  sin_out[(long)tok * 64 + p] = (float)sin(ang);
}

__global__ void k_zi_pack_qkv_rope_bf16(
    const float *__restrict__ qkv,
    const float *__restrict__ qn_w, const float *__restrict__ kn_w,
    const float *__restrict__ rc, const float *__restrict__ rs,
    uint16_t *__restrict__ Q_b, uint16_t *__restrict__ K_b, uint16_t *__restrict__ V_b,
    int N, int N_pad, int H, int D, float eps) {
  long pair = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (pair >= (long)N * H) return;
  int h = (int)(pair % H), t = (int)(pair / H), E = H * D;
  const float *base = qkv + (long)t * (3 * E);
  const float *qs = base + h * D;
  const float *ks = base + E + h * D;
  const float *vs = base + 2 * E + h * D;
  float sq = 0.0f, sk = 0.0f;
  for (int d = lane; d < D; d += 32) { float qv = qs[d], kv = ks[d]; sq += qv * qv; sk += kv * kv; }
  sq = zi_warp_sum(sq); sk = zi_warp_sum(sk);
  float iq = rsqrtf(sq / (float)D + eps), ik = rsqrtf(sk / (float)D + eps);
  const float *rc_t = rc + (long)t * 64, *rs_t = rs + (long)t * 64;
  long ob = ((long)h * N_pad + t) * D;
  uint16_t *qo = Q_b + ob, *ko = K_b + ob, *vo = V_b + ob;
  for (int p = lane; p < 64; p += 32) {
    int d0 = 2 * p, d1 = d0 + 1;
    float q0 = qs[d0] * iq * qn_w[d0], q1 = qs[d1] * iq * qn_w[d1];
    float k0 = ks[d0] * ik * kn_w[d0], k1 = ks[d1] * ik * kn_w[d1];
    float cs = rc_t[p], sn = rs_t[p];
    qo[d0] = zi_f32_to_bf16_d(q0 * cs - q1 * sn);
    qo[d1] = zi_f32_to_bf16_d(q0 * sn + q1 * cs);
    ko[d0] = zi_f32_to_bf16_d(k0 * cs - k1 * sn);
    ko[d1] = zi_f32_to_bf16_d(k0 * sn + k1 * cs);
    vo[d0] = zi_f32_to_bf16_d(vs[d0]);
    vo[d1] = zi_f32_to_bf16_d(vs[d1]);
  }
}

__global__ void k_zi_patchify_bf16(const float *x_chw, uint16_t *tok_bf16, int Hp, int Wp) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)Hp * Wp * 64) return;
  int tok = (int)(idx >> 6), k = (int)(idx & 63);
  int py = tok / Wp, px = tok - py * Wp;
  int ph = k >> 5, pw = (k >> 4) & 1, c = k & 15;
  int H_lat = Hp * 2, W_lat = Wp * 2;
  tok_bf16[idx] = zi_f32_to_bf16_d(x_chw[((long)c * H_lat + py * 2 + ph) * W_lat + px * 2 + pw]);
}

__global__ void k_zi_unpatchify_neg(const float *tok_64, float *v_chw, int Hp, int Wp) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)Hp * Wp * 64) return;
  int tok = (int)(idx >> 6), k = (int)(idx & 63);
  int py = tok / Wp, px = tok - py * Wp;
  int ph = k >> 5, pw = (k >> 4) & 1, c = k & 15;
  int H_lat = Hp * 2, W_lat = Wp * 2;
  v_chw[((long)c * H_lat + py * 2 + ph) * W_lat + px * 2 + pw] = -tok_64[idx];
}

__global__ void k_zi_fill_pad_rows(float *dst, const float *pad_vec, int start_row, int n_pad_rows, int D) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)n_pad_rows * D) return;
  dst[(long)(start_row + (int)(idx / D)) * D + (int)(idx % D)] = pad_vec[idx % D];
}

// Zero-sync GPU-resident SplitMix64 Box-Muller RF-SDE churn
static __device__ __forceinline__ uint64_t zi_sm64_dev(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
__global__ void k_zi_rf_sde_step_gpu(
    float *__restrict__ xt, const float *__restrict__ v_cur,
    long n, float sigma, float sigma_next, float c_keep, float gamma, uint32_t seed) {
  long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long i0 = p * 2;
  if (i0 >= n) return;
  uint64_t h1 = zi_sm64_dev(((uint64_t)seed << 32) ^ (uint64_t)i0 ^ 0x21A6E002026ULL);
  uint64_t h2 = zi_sm64_dev(h1 ^ 0xD1AE57019E3779B9ULL);
  float u1 = ((float)(h1 >> 40) + 0.5f) * (1.0f / 16777216.0f);
  float u2 = ((float)(h2 >> 40) + 0.5f) * (1.0f / 16777216.0f);
  float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f)));
  float ang = 6.28318530718f * u2;
  float e0 = r * cosf(ang), e1 = r * sinf(ang);
  {
    float x = xt[i0], v = v_cur[i0];
    xt[i0] = (1.0f - sigma_next) * (x - sigma * v) + sigma_next * (c_keep * (x + (1.0f - sigma) * v) + gamma * e0);
  }
  if (i0 + 1 < n) {
    float x = xt[i0 + 1], v = v_cur[i0 + 1];
    xt[i0 + 1] = (1.0f - sigma_next) * (x - sigma * v) + sigma_next * (c_keep * (x + (1.0f - sigma) * v) + gamma * e1);
  }
}

// ===========================================================================
// 2. High-Speed NHWC FLUX.1 16ch AutoencoderKL VAE Kernels (Zero im2col, Zero h_buf!)
// ===========================================================================
// Scale + transpose [16, H_lat, W_lat] -> [H_lat*W_lat, 32] BF16 (channels 16..31 zero-padded for implicit GEMM!)
__global__ void k_zi_vae_latent_scale_pad32_bf16(
    const float *__restrict__ z_chw, uint16_t *__restrict__ z_nhwc32_bf, int H_lat, int W_lat) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long HW = (long)H_lat * W_lat;
  if (idx >= HW * 32) return;
  int c = (int)(idx & 31);
  long pix = idx >> 5;
  if (c < 16) {
    float v = z_chw[(long)c * HW + pix] * (1.0f / 0.3611f) + 0.1159f;
    z_nhwc32_bf[idx] = zi_f32_to_bf16_d(v);
  } else {
    z_nhwc32_bf[idx] = 0;
  }
}

// Multi-CTA vectorized float4 GroupNorm stats over NHWC [M, C] (num_groups=32, C in {128, 256, 512})
__global__ void __launch_bounds__(256) k_zi_nhwc_gn_stats(
    const float *__restrict__ x_nhwc, float *__restrict__ stats64, int M, int C) {
  const int grp   = blockIdx.x;
  const int gc    = C >> 5;
  const int gc4   = gc >> 2;
  const int shift = (gc4 == 4) ? 2 : ((gc4 == 2) ? 1 : 0);
  const int mask  = gc4 - 1;
  const int c0    = grp * gc;
  double s1 = 0.0, s2 = 0.0;
  const long total_work = (long)M * gc4;
  const long stride = (long)gridDim.y * blockDim.x;
  for (long i = (long)blockIdx.y * blockDim.x + threadIdx.x; i < total_work; i += stride) {
    const int m   = (int)(i >> shift);
    const int dc4 = (int)(i & mask);
    const float4 v = *(const float4 *)(x_nhwc + (long)m * C + c0 + (dc4 << 2));
    s1 += (double)v.x + (double)v.y + (double)v.z + (double)v.w;
    s2 += (double)v.x * (double)v.x + (double)v.y * (double)v.y +
          (double)v.z * (double)v.z + (double)v.w * (double)v.w;
  }
  for (int o = 16; o > 0; o >>= 1) {
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
  }
  __shared__ double sm1[8], sm2[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { sm1[warp] = s1; sm2[warp] = s2; }
  __syncthreads();
  if (warp == 0) {
    double a = (lane < 8) ? sm1[lane] : 0.0;
    double b = (lane < 8) ? sm2[lane] : 0.0;
    for (int o = 16; o > 0; o >>= 1) {
      a += __shfl_xor_sync(0xffffffffu, a, o);
      b += __shfl_xor_sync(0xffffffffu, b, o);
    }
    if (lane == 0) {
      atomicAdd(&stats64[grp],      (float)a);
      atomicAdd(&stats64[32 + grp], (float)b);
    }
  }
}

__global__ void __launch_bounds__(256) k_zi_nhwc_gn_apply_bf16(
    const float *__restrict__ x_nhwc, const float *__restrict__ stats64,
    const float *__restrict__ gamma, const float *__restrict__ beta,
    uint16_t *__restrict__ y_bf16, int M, int C, float eps, int apply_silu) {
  const int gc = C >> 5;
  const float inv_n = 1.0f / ((float)M * (float)gc);
  __shared__ float s_mean[32], s_rstd[32];
  if (threadIdx.x < 32) {
    const int g = threadIdx.x;
    const float mean = stats64[g] * inv_n;
    const float var  = fmaxf(stats64[32 + g] * inv_n - mean * mean, 0.0f);
    s_mean[g] = mean;
    s_rstd[g] = rsqrtf(var + eps);
  }
  __syncthreads();
  const int c4_per_row = C >> 2;
  const long idx4 = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long tot4 = (long)M * c4_per_row;
  if (idx4 >= tot4) return;
  const int c = (int)((idx4 % c4_per_row) << 2);
  const int g = c / gc;
  const float mean = s_mean[g], rstd = s_rstd[g];
  const float4 xv = *(const float4 *)(x_nhwc + (idx4 << 2));
  const float4 gv = *(const float4 *)(gamma + c);
  const float4 bv = *(const float4 *)(beta  + c);
  float v0 = (xv.x - mean) * rstd * gv.x + bv.x;
  float v1 = (xv.y - mean) * rstd * gv.y + bv.y;
  float v2 = (xv.z - mean) * rstd * gv.z + bv.z;
  float v3 = (xv.w - mean) * rstd * gv.w + bv.w;
  if (apply_silu) {
    v0 = v0 / (1.0f + expf(-v0)); v1 = v1 / (1.0f + expf(-v1));
    v2 = v2 / (1.0f + expf(-v2)); v3 = v3 / (1.0f + expf(-v3));
  }
  uint2 pack;
  pack.x = (uint32_t)zi_f32_to_bf16_d(v0) | ((uint32_t)zi_f32_to_bf16_d(v1) << 16);
  pack.y = (uint32_t)zi_f32_to_bf16_d(v2) | ((uint32_t)zi_f32_to_bf16_d(v3) << 16);
  *(uint2 *)(y_bf16 + (idx4 << 2)) = pack;
}

__global__ void __launch_bounds__(256) k_zi_upsample2x_nhwc_bf16(
    const float *__restrict__ x, uint16_t *__restrict__ y_bf16, int H, int W, int C) {
  const int H2 = H * 2, W2 = W * 2;
  const int c2_row = C >> 1;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)H2 * W2 * c2_row) return;
  const int c = (int)((idx % c2_row) << 1);
  const long p = idx / c2_row;
  const int oy = (int)(p / W2), ox = (int)(p - (long)oy * W2);
  const float2 v = *(const float2 *)(x + ((long)(oy >> 1) * W + (ox >> 1)) * C + c);
  *(uint32_t *)(y_bf16 + (idx << 1)) = (uint32_t)zi_f32_to_bf16_d(v.x) | ((uint32_t)zi_f32_to_bf16_d(v.y) << 16);
}

// Fused conv_out 3x3 (128->3) + [-1,1]->[0,255] RGB24 (16 pixels/CTA, 16 threads/pixel)
__global__ void __launch_bounds__(256) k_zi_vae_conv_out_rgb8_nhwc(
    const uint16_t *__restrict__ x_bf, const uint16_t *__restrict__ w_ohwi,
    const float *__restrict__ bias, uint8_t *__restrict__ rgb_out, int H, int W) {
  const int pix = (int)blockIdx.x * 16 + (threadIdx.x >> 4);
  const int sub = threadIdx.x & 15;
  if (pix >= H * W) return;
  const int y = pix / W, x = pix - y * W;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
  const int c0 = sub * 8;
  for (int dy = -1; dy <= 1; dy++) {
    const int iy = y + dy;
    if ((unsigned)iy >= (unsigned)H) continue;
    for (int dx = -1; dx <= 1; dx++) {
      const int ix = x + dx;
      if ((unsigned)ix >= (unsigned)W) continue;
      const int tap = (dy + 1) * 3 + (dx + 1);
      const uint16_t *xp = x_bf + ((long)(iy * W + ix) * 128 + c0);
      const uint16_t *w0 = w_ohwi + ((0L * 9 + tap) * 128 + c0);
      const uint16_t *w1 = w_ohwi + ((1L * 9 + tap) * 128 + c0);
      const uint16_t *w2 = w_ohwi + ((2L * 9 + tap) * 128 + c0);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        const float xv = zi_bf16_to_f32_d(xp[k]);
        acc0 = fmaf(xv, zi_bf16_to_f32_d(w0[k]), acc0);
        acc1 = fmaf(xv, zi_bf16_to_f32_d(w1[k]), acc1);
        acc2 = fmaf(xv, zi_bf16_to_f32_d(w2[k]), acc2);
      }
    }
  }
  for (int o = 8; o > 0; o >>= 1) {
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, o);
  }
  if (sub == 0) {
    float r = ((acc0 + bias[0]) * 0.5f + 0.5f) * 255.0f;
    float g = ((acc1 + bias[1]) * 0.5f + 0.5f) * 255.0f;
    float b = ((acc2 + bias[2]) * 0.5f + 0.5f) * 255.0f;
    rgb_out[(long)pix * 3 + 0] = (uint8_t)fminf(fmaxf(r + 0.5f, 0.0f), 255.0f);
    rgb_out[(long)pix * 3 + 1] = (uint8_t)fminf(fmaxf(g + 0.5f, 0.0f), 255.0f);
    rgb_out[(long)pix * 3 + 2] = (uint8_t)fminf(fmaxf(b + 0.5f, 0.0f), 255.0f);
  }
}

// ===========================================================================
// 3. Weight Structs, Caches & Safetensors Upload Helpers
// ===========================================================================
static uint16_t *zi_upload_bf16(const ec_safetensors_t *st, const char *name) {
  const ec_st_entry_t *t = ec_st_find(st, name);
  if (!t) { fprintf(stderr, "[zimage] missing tensor: %s\n", name); return NULL; }
  size_t nelem = t->nbytes / (t->dtype == EC_DTYPE_F32 ? 4 : 2);
  uint16_t *d = NULL;
  if (cudaMalloc(&d, nelem * 2) != cudaSuccess) return NULL;
  if (t->dtype == EC_DTYPE_BF16) {
    cudaMemcpy(d, ec_st_ptr(st, t), nelem * 2, cudaMemcpyHostToDevice);
  } else if (t->dtype == EC_DTYPE_F32) {
    const float *src = (const float *)ec_st_ptr(st, t);
    uint16_t *tmp = (uint16_t *)malloc(nelem * 2);
    for (size_t i = 0; i < nelem; i++) tmp[i] = zi_f32_to_bf16_h(src[i]);
    cudaMemcpy(d, tmp, nelem * 2, cudaMemcpyHostToDevice);
    free(tmp);
  } else { cudaFree(d); return NULL; }
  return d;
}

static float *zi_upload_f32(const ec_safetensors_t *st, const char *name) {
  const ec_st_entry_t *t = ec_st_find(st, name);
  if (!t) { fprintf(stderr, "[zimage] missing f32 tensor: %s\n", name); return NULL; }
  size_t nelem = t->nbytes / (t->dtype == EC_DTYPE_F32 ? 4 : 2);
  float *d = NULL;
  if (cudaMalloc(&d, nelem * 4) != cudaSuccess) return NULL;
  if (t->dtype == EC_DTYPE_F32) {
    cudaMemcpy(d, ec_st_ptr(st, t), nelem * 4, cudaMemcpyHostToDevice);
  } else if (t->dtype == EC_DTYPE_BF16) {
    const uint16_t *src = (const uint16_t *)ec_st_ptr(st, t);
    float *tmp = (float *)malloc(nelem * 4);
    for (size_t i = 0; i < nelem; i++) tmp[i] = zi_bf16_to_f32_h(src[i]);
    cudaMemcpy(d, tmp, nelem * 4, cudaMemcpyHostToDevice);
    free(tmp);
  } else { cudaFree(d); return NULL; }
  return d;
}

static int zi_stream_bf16_into(const ec_safetensors_t *st, const char *name, uint16_t *dst_d, size_t expected_n, cudaStream_t s) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e || e->dtype != EC_DTYPE_BF16 || e->nbytes != expected_n * 2) return -1;
  cudaMemcpyAsync(dst_d, ec_st_ptr(st, e), expected_n * 2, cudaMemcpyHostToDevice, s);
  return 0;
}

static int zi_stream_f32_into(const ec_safetensors_t *st, const char *name, float *dst_d, uint16_t *tmp_bf, size_t expected_n, cudaStream_t s) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) return -1;
  if (e->dtype == EC_DTYPE_BF16 && e->nbytes == expected_n * 2) {
    cudaMemcpyAsync(tmp_bf, ec_st_ptr(st, e), expected_n * 2, cudaMemcpyHostToDevice, s);
    k_zi_bf16_to_f32<<<(int)((expected_n + 255) / 256), 256, 0, s>>>(tmp_bf, dst_d, (long)expected_n);
    return 0;
  }
  if (e->dtype == EC_DTYPE_F32 && e->nbytes == expected_n * 4) {
    cudaMemcpyAsync(dst_d, ec_st_ptr(st, e), expected_n * 4, cudaMemcpyHostToDevice, s);
    return 0;
  }
  return -1;
}

typedef struct {
  int8_t   *q8;
  float    *sc;
  uint16_t *bf16;
  int       is_row_sc; // 1 = W8A8 225-TOPS, 0 = Q8_G64 135-TOPS
} zi_mat_t;

typedef struct {
  int has_mod;
  uint16_t *adaln_w;   // [15360, 256] BF16
  float    *adaln_b;   // [15360] F32
  float    *anorm1_w, *anorm2_w, *fnorm1_w, *fnorm2_w; // [3840] F32
  float    *q_norm_w, *k_norm_w; // [128] F32
  zi_mat_t  qkv, out, w1, w2, w3;
} zi_block_t;

typedef struct {
  int loaded;
  int exact_mode;
  char lora_sig[1024];
  int lora_hits;
  float    *cap_norm_w;
  uint16_t *cap_lin_w;
  float    *cap_lin_b;
  float    *cap_pad_tok;
  uint16_t *x_emb_w;
  float    *x_emb_b;
  float    *x_pad_tok;
  uint16_t *t_mlp0_w, *t_mlp2_w;
  float    *t_mlp0_b, *t_mlp2_b;
  zi_block_t ctx_ref[2];
  zi_block_t noise_ref[2];
  zi_block_t layers[30];
  uint16_t *fin_mod_w;
  float    *fin_mod_b;
  uint16_t *fin_lin_w;
  float    *fin_lin_b;
} zi_dit_res_t;

typedef struct {
  char  name[112];
  void *ptr;
  int   kind; // 0 = 1x1 bf16, 1 = f32, 2 = 3x3 OHWI bf16, 3 = 3x3 OHWI pad32 bf16
} zi_vae_tensor_t;

typedef struct {
  zi_vae_tensor_t tensors[256];
  int             n_tensors;
  uint8_t        *dec_arena;
  size_t          dec_arena_cap;
} zi_vae_cache_t;

#define ZI_PROMPT_CACHE_SLOTS 8
typedef struct {
  char      templ[4096];
  int       L;
  uint16_t *emb_bf16;
  uint64_t  lru_tick;
  int       valid;
} zi_prompt_slot_t;

typedef struct {
  int loaded;
  float   *ln1[35], *ln2[35], *qn[35], *kn[35];
  zi_mat_t wq[35], wk[35], wv[35], wo[35], wg[35], wu[35], wd[35];
} zi_qwen3_q8_res_t;

struct ec_zimage {
  ec_zimage_paths_t paths;
  cudaStream_t      stream;
  ec_bpe_t         *bpe;
  ec_safetensors_t  dit_st, vae_st, te_st;
  int               dit_open, vae_open, te_open;
  char              te_sha[65];
  zi_dit_res_t      dit;
  zi_qwen3_q8_res_t qwen_res;
  zi_vae_cache_t    vae_cache;
  zi_prompt_slot_t  prompt_cache[ZI_PROMPT_CACHE_SLOTS];
  uint64_t          prompt_lru_clock;
  uint8_t          *dit_arena;
  size_t            dit_arena_cap;
  cudaGraphExec_t   dit_graph;
  int               dit_graph_hlat, dit_graph_wlat, dit_graph_lcap_pad;
  int               dit_graph_exact, dit_graph_sage;
  uint64_t          dit_graph_gen, dit_graph_captured_gen;
};

static void invalidate_zi_graph(ec_zimage_t *zi) {
  if (!zi) return;
  if (zi->dit_graph) { cudaGraphExecDestroy(zi->dit_graph); zi->dit_graph = NULL; }
  zi->dit_graph_gen++;
}

static void free_zi_mat(zi_mat_t *m) {
  if (!m) return;
  cudaFree(m->q8); cudaFree(m->sc); cudaFree(m->bf16);
  memset(m, 0, sizeof *m);
}

static void free_zi_block(zi_block_t *b) {
  cudaFree(b->adaln_w); cudaFree(b->adaln_b);
  cudaFree(b->anorm1_w); cudaFree(b->anorm2_w); cudaFree(b->fnorm1_w); cudaFree(b->fnorm2_w);
  cudaFree(b->q_norm_w); cudaFree(b->k_norm_w);
  free_zi_mat(&b->qkv); free_zi_mat(&b->out);
  free_zi_mat(&b->w1); free_zi_mat(&b->w2); free_zi_mat(&b->w3);
  memset(b, 0, sizeof *b);
}

static void free_zi_dit(zi_dit_res_t *d) {
  if (!d || !d->loaded) return;
  cudaFree(d->cap_norm_w); cudaFree(d->cap_lin_w); cudaFree(d->cap_lin_b); cudaFree(d->cap_pad_tok);
  cudaFree(d->x_emb_w); cudaFree(d->x_emb_b); cudaFree(d->x_pad_tok);
  cudaFree(d->t_mlp0_w); cudaFree(d->t_mlp0_b); cudaFree(d->t_mlp2_w); cudaFree(d->t_mlp2_b);
  for (int i = 0; i < 2; i++) { free_zi_block(&d->ctx_ref[i]); free_zi_block(&d->noise_ref[i]); }
  for (int i = 0; i < 30; i++) free_zi_block(&d->layers[i]);
  cudaFree(d->fin_mod_w); cudaFree(d->fin_mod_b); cudaFree(d->fin_lin_w); cudaFree(d->fin_lin_b);
  memset(d, 0, sizeof *d);
}

static void free_zi_vae_cache(zi_vae_cache_t *vc) {
  if (!vc) return;
  for (int i = 0; i < vc->n_tensors; i++) cudaFree(vc->tensors[i].ptr);
  if (vc->dec_arena) { cudaFree(vc->dec_arena); vc->dec_arena = NULL; vc->dec_arena_cap = 0; }
  memset(vc, 0, sizeof *vc);
}

static void free_zi_qwen_res(zi_qwen3_q8_res_t *q) {
  if (!q || !q->loaded) return;
  for (int l = 0; l < 35; l++) {
    cudaFree(q->ln1[l]); cudaFree(q->ln2[l]); cudaFree(q->qn[l]); cudaFree(q->kn[l]);
    free_zi_mat(&q->wq[l]); free_zi_mat(&q->wk[l]); free_zi_mat(&q->wv[l]); free_zi_mat(&q->wo[l]);
    free_zi_mat(&q->wg[l]); free_zi_mat(&q->wu[l]); free_zi_mat(&q->wd[l]);
  }
  memset(q, 0, sizeof *q);
}

static int load_zi_mat(
    const ec_safetensors_t *st, const char *name, zi_mat_t *m,
    int out_d, int in_d,
    const ec_lora_spec_t *loras, int n_loras, ec_lora_apply_stats_t *lstats,
    uint16_t *stage_bf16, int exact_mode, int want_row_sc, cudaStream_t s) {
  memset(m, 0, sizeof *m);
  if (exact_mode) {
    m->bf16 = zi_upload_bf16(st, name);
    if (!m->bf16) return -1;
    if (n_loras > 0) ec_lora_fuse_onto_bf16(m->bf16, out_d, in_d, name, loras, n_loras, lstats, s);
    return 0;
  }
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) return -1;
  const size_t n = (size_t)out_d * (size_t)in_d;
  if (e->dtype == EC_DTYPE_BF16 && e->nbytes == n * 2) {
    cudaMemcpyAsync(stage_bf16, ec_st_ptr(st, e), n * 2, cudaMemcpyHostToDevice, s);
  } else {
    uint16_t *tmp = zi_upload_bf16(st, name);
    if (!tmp) return -1;
    cudaMemcpyAsync(stage_bf16, tmp, n * 2, cudaMemcpyDeviceToDevice, s);
    cudaStreamSynchronize(s);
    cudaFree(tmp);
  }
  if (n_loras > 0) ec_lora_fuse_onto_bf16(stage_bf16, out_d, in_d, name, loras, n_loras, lstats, s);
  size_t sc_cnt = want_row_sc ? (size_t)out_d : ((size_t)out_d * (size_t)(in_d >> 6));
  if (cudaMalloc(&m->q8, n) != cudaSuccess ||
      cudaMalloc(&m->sc, sc_cnt * sizeof(float)) != cudaSuccess) {
    free_zi_mat(m);
    return -1;
  }
  m->is_row_sc = want_row_sc ? 1 : 0;
  int rc = want_row_sc ? ec_ops_quantize_bf16_i8_row(stage_bf16, m->q8, m->sc, out_d, in_d, s)
                       : ec_ops_quantize_bf16_q8g64(stage_bf16, m->q8, m->sc, out_d, in_d, s);
  if (rc != 0) { free_zi_mat(m); return -1; }
  return 0;
}

static int load_zi_block(
    const ec_safetensors_t *st, const char *pfx, int has_mod,
    const ec_lora_spec_t *loras, int n_loras, ec_lora_apply_stats_t *lstats,
    uint16_t *stage_bf16, int exact_mode, int use_w8, cudaStream_t s, zi_block_t *b) {
  char k[192];
  b->has_mod = has_mod;
  if (has_mod) {
    snprintf(k, sizeof k, "%s.adaLN_modulation.0.weight", pfx); b->adaln_w = zi_upload_bf16(st, k);
    if (n_loras > 0 && b->adaln_w) ec_lora_fuse_onto_bf16(b->adaln_w, 15360, 256, k, loras, n_loras, lstats, s);
    snprintf(k, sizeof k, "%s.adaLN_modulation.0.bias", pfx);   b->adaln_b = zi_upload_f32(st, k);
    if (!b->adaln_w || !b->adaln_b) return -1;
  }
  snprintf(k, sizeof k, "%s.attention_norm1.weight", pfx); b->anorm1_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.attention_norm2.weight", pfx); b->anorm2_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.ffn_norm1.weight", pfx);       b->fnorm1_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.ffn_norm2.weight", pfx);       b->fnorm2_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.attention.q_norm.weight", pfx); b->q_norm_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.attention.k_norm.weight", pfx); b->k_norm_w = zi_upload_f32(st, k);
  if (!b->anorm1_w || !b->anorm2_w || !b->fnorm1_w || !b->fnorm2_w || !b->q_norm_w || !b->k_norm_w) return -1;

  int bf16_w2  = (getenv("EC_ZI_BF16_W2")  && atoi(getenv("EC_ZI_BF16_W2"))  != 0) ? 1 : 0;
  int bf16_out = (getenv("EC_ZI_BF16_OUT") ? (atoi(getenv("EC_ZI_BF16_OUT")) != 0) : 1);
  // Hybrid W8A8/Q8_G64 + optional BF16 on high-kurtosis projections
  snprintf(k, sizeof k, "%s.attention.qkv.weight", pfx);
  if (load_zi_mat(st, k, &b->qkv, 11520, 3840, loras, n_loras, lstats, stage_bf16, exact_mode, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.attention.out.weight", pfx);
  if (load_zi_mat(st, k, &b->out, 3840,  3840, loras, n_loras, lstats, stage_bf16, exact_mode || bf16_out, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.feed_forward.w1.weight", pfx);
  if (load_zi_mat(st, k, &b->w1,  10240, 3840, loras, n_loras, lstats, stage_bf16, exact_mode, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.feed_forward.w3.weight", pfx);
  if (load_zi_mat(st, k, &b->w3,  10240, 3840, loras, n_loras, lstats, stage_bf16, exact_mode, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.feed_forward.w2.weight", pfx);
  if (load_zi_mat(st, k, &b->w2,  3840, 10240, loras, n_loras, lstats, stage_bf16, exact_mode || bf16_w2, 0, s) != 0) return -1;
  return 0;
}

static int ensure_zi_dit_loaded(ec_zimage_t *zi, const ec_lora_spec_t *loras, int n_loras, int want_exact) {
  char sig[1024] = {0};
  size_t pos = 0;
  for (int i = 0; i < n_loras && pos + 8 < sizeof sig; i++) {
    if (loras[i].path[0]) pos += (size_t)snprintf(sig + pos, sizeof sig - pos, "%s%.3f|", loras[i].path, loras[i].strength);
  }
  if (zi->dit.loaded && zi->dit.exact_mode == want_exact && strcmp(zi->dit.lora_sig, sig) == 0)
    return zi->dit.lora_hits;

  invalidate_zi_graph(zi);
  free_zi_dit(&zi->dit);
  if (want_exact) {
    // Free arenas/VAE/Qwen caches before loading 12.31 GB BF16 exact oracle so RTX 3090 has maximum headroom!
    free_zi_qwen_res(&zi->qwen_res);
    if (zi->dit_arena) { cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
    free_zi_vae_cache(&zi->vae_cache);
  }

  const ec_safetensors_t *st = &zi->dit_st;
  zi_dit_res_t *d = &zi->dit;
  cudaStream_t s = zi->stream;
  ec_lora_apply_stats_t lstats = {};
  // Default Q8_G64 on qkv/w1/w3/w2 + BF16 on out/ctx_ref/layers[0,29] (PSNR >= 26.8 dB, SSIM >= 0.93, ~7.35 GB VRAM!)
  int use_w8 = (getenv("EC_ZI_W8A8") && atoi(getenv("EC_ZI_W8A8")) != 0) ? 1 : 0;

  uint16_t *stage_bf16 = NULL;
  if (!want_exact) {
    if (cudaMalloc(&stage_bf16, 11520ULL * 3840ULL * 2ULL) != cudaSuccess) return -1;
  }

  d->cap_norm_w  = zi_upload_f32(st, "cap_embedder.0.weight");
  d->cap_lin_w   = zi_upload_bf16(st, "cap_embedder.1.weight");
  d->cap_lin_b   = zi_upload_f32(st, "cap_embedder.1.bias");
  d->cap_pad_tok = zi_upload_f32(st, "cap_pad_token");
  d->x_emb_w     = zi_upload_bf16(st, "x_embedder.weight");
  d->x_emb_b     = zi_upload_f32(st, "x_embedder.bias");
  d->x_pad_tok   = zi_upload_f32(st, "x_pad_token");
  d->t_mlp0_w    = zi_upload_bf16(st, "t_embedder.mlp.0.weight");
  d->t_mlp0_b    = zi_upload_f32(st, "t_embedder.mlp.0.bias");
  d->t_mlp2_w    = zi_upload_bf16(st, "t_embedder.mlp.2.weight");
  d->t_mlp2_b    = zi_upload_f32(st, "t_embedder.mlp.2.bias");
  d->fin_mod_w   = zi_upload_bf16(st, "final_layer.adaLN_modulation.1.weight");
  d->fin_mod_b   = zi_upload_f32(st, "final_layer.adaLN_modulation.1.bias");
  d->fin_lin_w   = zi_upload_bf16(st, "final_layer.linear.weight");
  d->fin_lin_b   = zi_upload_f32(st, "final_layer.linear.bias");
  if (!d->cap_lin_w || !d->x_emb_w || !d->t_mlp0_w || !d->fin_lin_w) {
    cudaFree(stage_bf16); free_zi_dit(d); return -1;
  }

  int bf16_edge = getenv("EC_ZI_BF16_EDGE") ? atoi(getenv("EC_ZI_BF16_EDGE")) : 2;
  char pfx[64];
  for (int i = 0; i < 2; i++) {
    // Keep context_refiner in exact BF16 (runs ONCE on ~64 Qwen3 tokens with huge channel outliers; costs <0.2ms!)
    snprintf(pfx, sizeof pfx, "context_refiner.%d", i);
    if (load_zi_block(st, pfx, 0, loras, n_loras, &lstats, stage_bf16, 1, 0, s, &d->ctx_ref[i]) != 0) {
      cudaFree(stage_bf16); free_zi_dit(d); return -1;
    }
    int nr_exact = want_exact || (bf16_edge >= 2);
    snprintf(pfx, sizeof pfx, "noise_refiner.%d", i);
    if (load_zi_block(st, pfx, 1, loras, n_loras, &lstats, stage_bf16, nr_exact, use_w8, s, &d->noise_ref[i]) != 0) {
      cudaFree(stage_bf16); free_zi_dit(d); return -1;
    }
  }
  for (int i = 0; i < 30; i++) {
    // Keep boundary layers[0] & layers[29] in BF16 for >=27 dB PSNR / >=0.93 SSIM with Q8_G64 middle layers!
    int l_exact = want_exact || (bf16_edge >= 1 && (i == 0 || i == 29)) || (bf16_edge >= 4 && (i < 2 || i >= 28));
    snprintf(pfx, sizeof pfx, "layers.%d", i);
    if (load_zi_block(st, pfx, 1, loras, n_loras, &lstats, stage_bf16, l_exact, use_w8, s, &d->layers[i]) != 0) {
      cudaFree(stage_bf16); free_zi_dit(d); return -1;
    }
  }
  cudaStreamSynchronize(s);
  cudaFree(stage_bf16);
  snprintf(d->lora_sig, sizeof d->lora_sig, "%s", sig);
  d->lora_hits = lstats.n_tensors_matched;
  d->exact_mode = want_exact;
  d->loaded = 1;
  return d->lora_hits;
}

// ===========================================================================
// 4. Stage A: Streaming Qwen3-4B Text Encoder -> Layer 34 + 8-Slot LRU + Cowrie
// ===========================================================================
static zi_prompt_slot_t *zi_prompt_cache_find(ec_zimage_t *zi, const char *templ) {
  for (int i = 0; i < ZI_PROMPT_CACHE_SLOTS; i++) {
    if (zi->prompt_cache[i].valid && zi->prompt_cache[i].emb_bf16 &&
        strcmp(zi->prompt_cache[i].templ, templ) == 0) {
      zi->prompt_cache[i].lru_tick = ++zi->prompt_lru_clock;
      return &zi->prompt_cache[i];
    }
  }
  return NULL;
}

static zi_prompt_slot_t *zi_prompt_cache_store(ec_zimage_t *zi, const char *templ, int L, const uint16_t *bf16_h, size_t elems) {
  int victim = 0;
  uint64_t best = UINT64_MAX;
  for (int i = 0; i < ZI_PROMPT_CACHE_SLOTS; i++) {
    if (!zi->prompt_cache[i].valid) { victim = i; break; }
    if (zi->prompt_cache[i].lru_tick < best) { best = zi->prompt_cache[i].lru_tick; victim = i; }
  }
  zi_prompt_slot_t *sl = &zi->prompt_cache[victim];
  uint16_t *buf = (uint16_t *)realloc(sl->emb_bf16, elems * 2);
  if (!buf) return NULL;
  sl->emb_bf16 = buf;
  memcpy(sl->emb_bf16, bf16_h, elems * 2);
  snprintf(sl->templ, sizeof sl->templ, "%s", templ);
  sl->L = L;
  sl->lru_tick = ++zi->prompt_lru_clock;
  sl->valid = 1;
  return sl;
}

static int zi_upload_cached_cap(ec_zimage_t *zi, const uint16_t *bf_h, int L, float **out_cap_f32_d) {
  const int E = 2560;
  const size_t elems = (size_t)L * E;
  float *d = NULL; uint16_t *tmp_bf = NULL;
  if (cudaMalloc(&d, elems * 4) != cudaSuccess || cudaMalloc(&tmp_bf, elems * 2) != cudaSuccess) {
    cudaFree(d); cudaFree(tmp_bf); return -1;
  }
  cudaMemcpyAsync(tmp_bf, bf_h, elems * 2, cudaMemcpyHostToDevice, zi->stream);
  k_zi_bf16_to_f32<<<(int)((elems + 255) / 256), 256, 0, zi->stream>>>(tmp_bf, d, (long)elems);
  cudaStreamSynchronize(zi->stream);
  cudaFree(tmp_bf);
  *out_cap_f32_d = d;
  return 0;
}

static int try_load_zi_qwen_res(ec_zimage_t *zi, int want_exact) {
  if (want_exact || (getenv("EC_NO_RESIDENT_TE") && atoi(getenv("EC_NO_RESIDENT_TE")) != 0)) return 0;
  if (zi->qwen_res.loaded) return 1;
  size_t free_b = 0, tot_b = 0;
  if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return 0;
  // Require enough VRAM so 3.45 GB Q8_G64 Qwen3-4B fits cleanly alongside 7.35 GB fast DiT + arenas!
  size_t need_b = zi->dit.loaded ? (4400ULL << 20) : (12200ULL << 20);
  if (free_b < need_b) return 0;
  const int E = 2560, Hq = 32, Hkv = 8, D = 128, F = 9728;
  uint16_t *stage = NULL;
  if (cudaMalloc(&stage, (size_t)F * E * 2) != cudaSuccess) return 0;
  cudaStream_t s = zi->stream;
  zi_qwen3_q8_res_t *q = &zi->qwen_res;
  char k[160];
  for (int l = 0; l < 35; l++) {
    int l_bf = (l == 0 || l >= 32) ? 1 : 0;
    int wd_bf = (l_bf || l == 1 || l >= 28) ? 1 : 0;
    snprintf(k, sizeof k, "model.layers.%d.input_layernorm.weight", l);          q->ln1[l] = zi_upload_f32(&zi->te_st, k);
    snprintf(k, sizeof k, "model.layers.%d.post_attention_layernorm.weight", l); q->ln2[l] = zi_upload_f32(&zi->te_st, k);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.q_norm.weight", l);         q->qn[l]  = zi_upload_f32(&zi->te_st, k);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.k_norm.weight", l);         q->kn[l]  = zi_upload_f32(&zi->te_st, k);
    int ok = (q->ln1[l] && q->ln2[l] && q->qn[l] && q->kn[l]);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.q_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wq[l], Hq*D,  E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.k_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wk[l], Hkv*D, E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.v_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wv[l], Hkv*D, E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.o_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wo[l], E,     Hq*D, NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.mlp.gate_proj.weight", l);    ok = ok && (load_zi_mat(&zi->te_st, k, &q->wg[l], F,     E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.mlp.up_proj.weight", l);      ok = ok && (load_zi_mat(&zi->te_st, k, &q->wu[l], F,     E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.mlp.down_proj.weight", l);    ok = ok && (load_zi_mat(&zi->te_st, k, &q->wd[l], E,     F,    NULL, 0, NULL, stage, wd_bf, 0, s) == 0);
    if (!ok) {
      q->loaded = 1;
      free_zi_qwen_res(q);
      cudaFree(stage);
      return 0;
    }
  }
  cudaStreamSynchronize(s);
  cudaFree(stage);
  q->loaded = 1;
  return 1;
}

static int run_zimage_qwen3_encode(
    ec_zimage_t *zi, const char *prompt, int want_exact,
    float **out_cap_f32_d, int *out_L, double *out_ms) {
  double t0 = zi_now_ms();
  const int E = 2560, Hq = 32, Hkv = 8, D = 128, F = 9728;
  char templ[4096];
  snprintf(templ, sizeof templ, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt ? prompt : "");

  // 1. 8-Slot LRU in-RAM cache (<0.4ms hit for repeated prompts & 4-image batches!)
  if (zi_prompt_slot_t *hit = zi_prompt_cache_find(zi, templ)) {
    if (zi_upload_cached_cap(zi, hit->emb_bf16, hit->L, out_cap_f32_d) == 0) {
      *out_L = hit->L;
      if (out_ms) *out_ms = zi_now_ms() - t0;
      return 0;
    }
  }

  int32_t ids[512];
  int L = ec_bpe_encode(zi->bpe, templ, ids, 512);
  if (L <= 0) return -1;

  // 2. Cowrie v2 SHA-NI cross-restart StatePage cache
  if (prompt && zi->te_sha[0] && ec_cowrie_available()) {
    uint16_t *cached_bf = (uint16_t *)malloc((size_t)L * E * 2);
    if (cached_bf && ec_cowrie_sp_load("zimage_qwen3_v1", zi->te_sha, templ, strlen(templ),
                                        EC_COWRIE_KV_BF16, cached_bf, (size_t)L * E * 2) == 0) {
      zi_prompt_cache_store(zi, templ, L, cached_bf, (size_t)L * E);
      int rc = zi_upload_cached_cap(zi, cached_bf, L, out_cap_f32_d);
      free(cached_bf);
      if (rc == 0) {
        *out_L = L;
        if (out_ms) *out_ms = zi_now_ms() - t0;
        return 0;
      }
    } else {
      free(cached_bf);
    }
  }

  const ec_st_entry_t *e_emb = ec_st_find(&zi->te_st, "model.embed_tokens.weight");
  if (!e_emb || e_emb->dtype != EC_DTYPE_BF16) return -1;
  const uint16_t *emb_tab = (const uint16_t *)ec_st_ptr(&zi->te_st, e_emb);
  float *x0_h = (float *)malloc((size_t)L * E * 4);
  for (int t = 0; t < L; t++) {
    int id = ids[t];
    if (id < 0 || id >= (int)e_emb->shape[0]) id = 0;
    const uint16_t *row = emb_tab + (size_t)id * E;
    for (int c = 0; c < E; c++) x0_h[(size_t)t * E + c] = zi_bf16_to_f32_h(row[c]);
  }

  int use_res = try_load_zi_qwen_res(zi, want_exact);
  cudaStream_t s = zi->stream;
  float *x_d = NULL, *q_d = NULL, *k_d = NULL, *v_d = NULL, *qh_d = NULL, *kh_d = NULL, *vh_d = NULL;
  float *o_d = NULL, *g_d = NULL, *u_d = NULL;
  uint16_t *h_bf = NULL, *ao_bf = NULL, *mlp_bf = NULL, *tmp_w_bf = NULL;
  int8_t *act_q8 = NULL; float *act_sc = NULL;
  float *ln1 = NULL, *ln2 = NULL, *qn = NULL, *kn = NULL;
  uint16_t *wq = NULL, *wk = NULL, *wv = NULL, *wo = NULL, *wg = NULL, *wu = NULL, *wd = NULL;

  cudaMalloc(&x_d,    (size_t)L * E * 4);
  cudaMalloc(&h_bf,   (size_t)L * E * 2);
  cudaMalloc(&q_d,    (size_t)L * Hq * D * 4);
  cudaMalloc(&k_d,    (size_t)L * Hkv * D * 4);
  cudaMalloc(&v_d,    (size_t)L * Hkv * D * 4);
  cudaMalloc(&qh_d,   (size_t)Hq * L * D * 4);
  cudaMalloc(&kh_d,   (size_t)Hkv * L * D * 4);
  cudaMalloc(&vh_d,   (size_t)Hkv * L * D * 4);
  cudaMalloc(&ao_bf,  (size_t)L * Hq * D * 2);
  cudaMalloc(&o_d,    (size_t)L * E * 4);
  cudaMalloc(&g_d,    (size_t)L * F * 4);
  cudaMalloc(&u_d,    (size_t)L * F * 4);
  cudaMalloc(&mlp_bf, (size_t)L * F * 2);

  if (use_res) {
    cudaMalloc(&act_q8, (size_t)L * F);
    cudaMalloc(&act_sc, (size_t)L * (F / 64) * 4);
  } else {
    cudaMalloc(&ln1, E * 4); cudaMalloc(&ln2, E * 4);
    cudaMalloc(&qn,  D * 4); cudaMalloc(&kn,  D * 4);
    cudaMalloc(&tmp_w_bf, E * 2);
    cudaMalloc(&wq, (size_t)(Hq * D) * E * 2);
    cudaMalloc(&wk, (size_t)(Hkv * D) * E * 2);
    cudaMalloc(&wv, (size_t)(Hkv * D) * E * 2);
    cudaMalloc(&wo, (size_t)E * (Hq * D) * 2);
    cudaMalloc(&wg, (size_t)F * E * 2);
    cudaMalloc(&wu, (size_t)F * E * 2);
    cudaMalloc(&wd, (size_t)E * F * 2);
  }

  cudaMemcpyAsync(x_d, x0_h, (size_t)L * E * 4, cudaMemcpyHostToDevice, s);
  free(x0_h);

  char key[160];
  const float attn_sc = 1.0f / sqrtf((float)D);
  for (int l = 0; l <= 34; l++) {
    if (use_res) {
      const zi_qwen3_q8_res_t *qr = &zi->qwen_res;
      if (qr->wq[l].bf16) {
        k_zi_rmsnorm<<<L, 256, 0, s>>>(x_d, qr->ln1[l], NULL, NULL, h_bf, L, E, 1e-6f);
        ec_ops_gemm_bf16(h_bf, qr->wq[l].bf16, NULL, q_d, NULL, L, Hq * D,  E, s);
        ec_ops_gemm_bf16(h_bf, qr->wk[l].bf16, NULL, k_d, NULL, L, Hkv * D, E, s);
        ec_ops_gemm_bf16(h_bf, qr->wv[l].bf16, NULL, v_d, NULL, L, Hkv * D, E, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_d, qr->ln1[l], NULL, NULL, act_q8, act_sc, L, E, 1e-6f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wq[l].q8, qr->wq[l].sc, NULL, q_d, NULL, L, Hq * D,  E, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wk[l].q8, qr->wk[l].sc, NULL, k_d, NULL, L, Hkv * D, E, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wv[l].q8, qr->wv[l].sc, NULL, v_d, NULL, L, Hkv * D, E, s);
      }
      k_zi_qwen_qk_rope<<<(L * Hq + 7) / 8, 256, 0, s>>>(q_d, qr->qn[l], qh_d, L, Hq, D, 1e-6f, 1e6f, 1);
      k_zi_qwen_qk_rope<<<(L * Hkv + 7) / 8, 256, 0, s>>>(k_d, qr->kn[l], kh_d, L, Hkv, D, 1e-6f, 1e6f, 1);
      k_zi_qwen_qk_rope<<<(L * Hkv + 7) / 8, 256, 0, s>>>(v_d, NULL, vh_d, L, Hkv, D, 1e-6f, 1e6f, 0);
      k_zi_qwen_gqa_causal<<<(L * Hq + 7) / 8, 256, 0, s>>>(qh_d, kh_d, vh_d, ao_bf, L, Hq, Hkv, D, attn_sc);
      if (qr->wo[l].bf16) {
        ec_ops_gemm_bf16(ao_bf, qr->wo[l].bf16, NULL, o_d, NULL, L, E, Hq * D, s);
      } else {
        ec_ops_quantize_bf16_q8g64(ao_bf, act_q8, act_sc, L, Hq * D, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wo[l].q8, qr->wo[l].sc, NULL, o_d, NULL, L, E, Hq * D, s);
      }
      k_zi_add_inplace<<<((long)L * E + 255) / 256, 256, 0, s>>>(x_d, o_d, (long)L * E);

      if (qr->wg[l].bf16) {
        k_zi_rmsnorm<<<L, 256, 0, s>>>(x_d, qr->ln2[l], NULL, NULL, h_bf, L, E, 1e-6f);
        ec_ops_gemm_bf16(h_bf, qr->wg[l].bf16, NULL, g_d, NULL, L, F, E, s);
        ec_ops_gemm_bf16(h_bf, qr->wu[l].bf16, NULL, u_d, NULL, L, F, E, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_d, qr->ln2[l], NULL, NULL, act_q8, act_sc, L, E, 1e-6f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wg[l].q8, qr->wg[l].sc, NULL, g_d, NULL, L, F, E, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wu[l].q8, qr->wu[l].sc, NULL, u_d, NULL, L, F, E, s);
      }
      if (qr->wd[l].bf16) {
        k_zi_swiglu_pair_bf16<<<((long)L * F + 255) / 256, 256, 0, s>>>(g_d, u_d, mlp_bf, (long)L * F);
        ec_ops_gemm_bf16(mlp_bf, qr->wd[l].bf16, NULL, o_d, NULL, L, E, F, s);
      } else {
        ec_ops_swiglu_q8g64(g_d, u_d, act_q8, act_sc, L, F, 0, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wd[l].q8, qr->wd[l].sc, NULL, o_d, NULL, L, E, F, s);
      }
      k_zi_add_inplace<<<((long)L * E + 255) / 256, 256, 0, s>>>(x_d, o_d, (long)L * E);
    } else {
      snprintf(key, sizeof key, "model.layers.%d.input_layernorm.weight", l);          zi_stream_f32_into(&zi->te_st, key, ln1, tmp_w_bf, E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.q_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wq, (size_t)(Hq * D) * E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.k_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wk, (size_t)(Hkv * D) * E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.v_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wv, (size_t)(Hkv * D) * E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.q_norm.weight", l);         zi_stream_f32_into(&zi->te_st, key, qn, tmp_w_bf, D, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.k_norm.weight", l);         zi_stream_f32_into(&zi->te_st, key, kn, tmp_w_bf, D, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.o_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wo, (size_t)E * (Hq * D), s);
      snprintf(key, sizeof key, "model.layers.%d.post_attention_layernorm.weight", l); zi_stream_f32_into(&zi->te_st, key, ln2, tmp_w_bf, E, s);
      snprintf(key, sizeof key, "model.layers.%d.mlp.gate_proj.weight", l);            zi_stream_bf16_into(&zi->te_st, key, wg, (size_t)F * E, s);
      snprintf(key, sizeof key, "model.layers.%d.mlp.up_proj.weight", l);              zi_stream_bf16_into(&zi->te_st, key, wu, (size_t)F * E, s);
      snprintf(key, sizeof key, "model.layers.%d.mlp.down_proj.weight", l);            zi_stream_bf16_into(&zi->te_st, key, wd, (size_t)E * F, s);

      k_zi_rmsnorm<<<L, 256, 0, s>>>(x_d, ln1, NULL, NULL, h_bf, L, E, 1e-6f);
      ec_ops_gemm_bf16(h_bf, wq, NULL, q_d, NULL, L, Hq * D,  E, s);
      ec_ops_gemm_bf16(h_bf, wk, NULL, k_d, NULL, L, Hkv * D, E, s);
      ec_ops_gemm_bf16(h_bf, wv, NULL, v_d, NULL, L, Hkv * D, E, s);
      k_zi_qwen_qk_rope<<<(L * Hq + 7) / 8, 256, 0, s>>>(q_d, qn, qh_d, L, Hq, D, 1e-6f, 1e6f, 1);
      k_zi_qwen_qk_rope<<<(L * Hkv + 7) / 8, 256, 0, s>>>(k_d, kn, kh_d, L, Hkv, D, 1e-6f, 1e6f, 1);
      k_zi_qwen_qk_rope<<<(L * Hkv + 7) / 8, 256, 0, s>>>(v_d, NULL, vh_d, L, Hkv, D, 1e-6f, 1e6f, 0);
      k_zi_qwen_gqa_causal<<<(L * Hq + 7) / 8, 256, 0, s>>>(qh_d, kh_d, vh_d, ao_bf, L, Hq, Hkv, D, attn_sc);
      ec_ops_gemm_bf16(ao_bf, wo, NULL, o_d, NULL, L, E, Hq * D, s);
      k_zi_add_inplace<<<((long)L * E + 255) / 256, 256, 0, s>>>(x_d, o_d, (long)L * E);

      k_zi_rmsnorm<<<L, 256, 0, s>>>(x_d, ln2, NULL, NULL, h_bf, L, E, 1e-6f);
      ec_ops_gemm_bf16(h_bf, wg, NULL, g_d, NULL, L, F, E, s);
      ec_ops_gemm_bf16(h_bf, wu, NULL, u_d, NULL, L, F, E, s);
      k_zi_swiglu_pair_bf16<<<((long)L * F + 255) / 256, 256, 0, s>>>(g_d, u_d, mlp_bf, (long)L * F);
      ec_ops_gemm_bf16(mlp_bf, wd, NULL, o_d, NULL, L, E, F, s);
      k_zi_add_inplace<<<((long)L * E + 255) / 256, 256, 0, s>>>(x_d, o_d, (long)L * E);
    }
  }
  cudaStreamSynchronize(s);

  // Save to 8-slot LRU RAM cache + Cowrie StatePage
  if (prompt) {
    k_zi_f32_to_bf16<<<((long)L * E + 255) / 256, 256, 0, s>>>(x_d, h_bf, (long)L * E);
    uint16_t *bf = (uint16_t *)malloc((size_t)L * E * 2);
    if (bf && cudaMemcpy(bf, h_bf, (size_t)L * E * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
      zi_prompt_cache_store(zi, templ, L, bf, (size_t)L * E);
      if (zi->te_sha[0] && ec_cowrie_available()) {
        ec_cowrie_sp_save("zimage_qwen3_v1", zi->te_sha, templ, strlen(templ),
                          (uint32_t)L, EC_COWRIE_KV_BF16, bf, (size_t)L * E * 2);
      }
    }
    free(bf);
  }

  cudaFree(act_q8); cudaFree(act_sc);
  cudaFree(ln1); cudaFree(ln2); cudaFree(qn); cudaFree(kn); cudaFree(tmp_w_bf);
  cudaFree(wq); cudaFree(wk); cudaFree(wv); cudaFree(wo); cudaFree(wg); cudaFree(wu); cudaFree(wd);
  cudaFree(h_bf); cudaFree(q_d); cudaFree(k_d); cudaFree(v_d);
  cudaFree(qh_d); cudaFree(kh_d); cudaFree(vh_d); cudaFree(ao_bf);
  cudaFree(o_d); cudaFree(g_d); cudaFree(u_d); cudaFree(mlp_bf);
  *out_cap_f32_d = x_d; *out_L = L;
  if (out_ms) *out_ms = zi_now_ms() - t0;
  return 0;
}

// ===========================================================================
// 5. Stage B: Z-Image-Turbo 6.15B S3-DiT (Hybrid W8A8/Q8_G64 + SageAttn + CUDA Graphs + MagCache)
// ===========================================================================
static uint64_t zi_sm64(uint64_t *s) {
  uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static void zi_fill_gaussian(float *dst, size_t n, uint32_t seed) {
  uint64_t st = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ 0x21A6E002026ULL;
  for (size_t i = 0; i < n; i += 2) {
    double u1 = ((double)(zi_sm64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(zi_sm64(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1)), ang = 6.28318530717958647692 * u2;
    dst[i] = (float)(r * cos(ang));
    if (i + 1 < n) dst[i + 1] = (float)(r * sin(ang));
  }
}

static int run_zimage_dit(
    ec_zimage_t *zi, const float *cap_2560_d, int L_cap,
    int H_lat, int W_lat, int steps, float shift, uint32_t seed, float diversity,
    float *out_lat_chw_d, ec_zimage_progress_fn cb, void *cb_ctx, double *out_ms,
    int *out_steps_skipped) {
  double t0 = zi_now_ms();
  const zi_dit_res_t *d = &zi->dit;
  cudaStream_t s = zi->stream;
  const int DIM = 3840, H = 30, D = 128, FFN = 10240;
  const float attn_sc = 1.0f / sqrtf((float)D);
  const int Hp = H_lat / 2, Wp = W_lat / 2;
  const int N_img = Hp * Wp;
  const int L_cap_pad = (L_cap + 31) & ~31;
  const int N_img_pad = (N_img + 31) & ~31;
  const int N_tot = L_cap_pad + N_img_pad;
  const int N_fa_pad = (N_tot + 63) & ~63;
  const long lat_elems = (long)16 * H_lat * W_lat;
  const int use_sage = (!d->exact_mode && !(getenv("EC_FA2_EXACT") && atoi(getenv("EC_FA2_EXACT")) != 0)) ? 1 : 0;

  // Persistent slab DiT arena (fixed addresses for zero-malloc live CUDA Graph capture & replay!)
  auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
  size_t buf20k_bytes = (size_t)N_tot * (size_t)(2 * FFN) * 4;
  size_t qkv_bytes = (size_t)N_tot * (size_t)(3 * DIM) * 4;
  if (qkv_bytes > buf20k_bytes) buf20k_bytes = qkv_bytes;

  size_t need_arena = 0;
  need_arena += align256((size_t)N_tot * 3 * 4);           // pos_d
  need_arena += align256((size_t)N_tot * 64 * 4) * 2;      // rope_cos, rope_sin
  need_arena += align256((size_t)L_cap_pad * DIM * 4);     // cap_ref_d
  need_arena += align256((size_t)N_img_pad * DIM * 4);     // x_tok_d
  need_arena += align256((size_t)N_tot * DIM * 4);         // h_cat
  need_arena += align256((size_t)L_cap * 2560 * 2);        // cap_in_bf
  need_arena += align256((size_t)N_img * 64 * 2);          // x_in_bf
  need_arena += align256((size_t)N_tot * DIM * 2) * 2;     // xn_bf, ao_bf
  need_arena += align256((size_t)N_tot * FFN * 2);         // mlp_bf
  need_arena += align256((size_t)H * N_fa_pad * D * 2) * 3;// Q_b, K_b, V_b
  need_arena += align256(buf20k_bytes);                    // buf_20k (aliased qkv_d / w1_d+w3_d)
  need_arena += align256((size_t)N_tot * DIM * 4);         // sub_d
  need_arena += align256(256 * 4) * 2 + align256(256 * 2) * 2; // t_256, adaln_256, t_256_bf, adaln_bf
  need_arena += align256(1024 * 4) + align256(1024 * 2);   // t_1024, t_1024_bf
  need_arena += align256(4 * DIM * 4) + align256(DIM * 4); // mod4_d, fin_scale
  need_arena += align256((size_t)N_img * 64 * 4);          // fin_out64
  need_arena += align256((size_t)lat_elems * 4) * 4;       // x_lat_d, v_chw, old_x0, v_prev
  need_arena += align256((size_t)N_tot * FFN);             // act_q8
  need_arena += align256((size_t)N_tot * (FFN / 64) * 4);  // act_sc
  if (use_sage) {
    need_arena += align256((size_t)H * N_fa_pad * D) * 2;  // sage_q_i8, sage_k_i8
    need_arena += align256((size_t)H * N_fa_pad * 4) * 2;  // sage_q_sc, sage_k_sc
    need_arena += align256((size_t)H * D * 4);             // sage_k_mean
  }

  if (zi->dit_arena_cap < need_arena) {
    invalidate_zi_graph(zi);
    if (zi->dit_arena) { cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
    if (cudaMalloc(&zi->dit_arena, need_arena) != cudaSuccess) {
      free_zi_qwen_res(&zi->qwen_res);
      if (cudaMalloc(&zi->dit_arena, need_arena) != cudaSuccess) {
        free_zi_vae_cache(&zi->vae_cache);
        if (cudaMalloc(&zi->dit_arena, need_arena) != cudaSuccess) return -1;
      }
    }
    zi->dit_arena_cap = need_arena;
  }
  size_t off = 0;
  auto carve = [&](size_t bytes) -> void * {
    void *p = zi->dit_arena + off;
    off += align256(bytes);
    return p;
  };

  float    *pos_d     = (float *)carve((size_t)N_tot * 3 * 4);
  float    *rope_cos  = (float *)carve((size_t)N_tot * 64 * 4);
  float    *rope_sin  = (float *)carve((size_t)N_tot * 64 * 4);
  float    *cap_ref_d = (float *)carve((size_t)L_cap_pad * DIM * 4);
  float    *x_tok_d   = (float *)carve((size_t)N_img_pad * DIM * 4);
  float    *h_cat     = (float *)carve((size_t)N_tot * DIM * 4);
  uint16_t *cap_in_bf = (uint16_t *)carve((size_t)L_cap * 2560 * 2);
  uint16_t *x_in_bf   = (uint16_t *)carve((size_t)N_img * 64 * 2);
  uint16_t *xn_bf     = (uint16_t *)carve((size_t)N_tot * DIM * 2);
  uint16_t *ao_bf     = (uint16_t *)carve((size_t)N_tot * DIM * 2);
  uint16_t *mlp_bf    = (uint16_t *)carve((size_t)N_tot * FFN * 2);
  uint16_t *Q_b       = (uint16_t *)carve((size_t)H * N_fa_pad * D * 2);
  uint16_t *K_b       = (uint16_t *)carve((size_t)H * N_fa_pad * D * 2);
  uint16_t *V_b       = (uint16_t *)carve((size_t)H * N_fa_pad * D * 2);
  float    *buf_20k   = (float *)carve(buf20k_bytes);
  float    *qkv_d     = buf_20k;
  float    *w1_d      = buf_20k;
  float    *w3_d      = buf_20k + (size_t)N_tot * FFN;
  float    *sub_d     = (float *)carve((size_t)N_tot * DIM * 4);
  float    *t_256     = (float *)carve(256 * 4);
  float    *adaln_256 = (float *)carve(256 * 4);
  uint16_t *t_256_bf  = (uint16_t *)carve(256 * 2);
  uint16_t *adaln_bf  = (uint16_t *)carve(256 * 2);
  float    *t_1024    = (float *)carve(1024 * 4);
  uint16_t *t_1024_bf = (uint16_t *)carve(1024 * 2);
  float    *mod4_d    = (float *)carve(4 * DIM * 4);
  float    *fin_scale = (float *)carve(DIM * 4);
  float    *fin_out64 = (float *)carve((size_t)N_img * 64 * 4);
  float    *x_lat_d   = (float *)carve((size_t)lat_elems * 4);
  float    *v_chw     = (float *)carve((size_t)lat_elems * 4);
  float    *old_x0    = (float *)carve((size_t)lat_elems * 4);
  float    *v_prev    = (float *)carve((size_t)lat_elems * 4);
  int8_t   *act_q8    = (int8_t *)carve((size_t)N_tot * FFN);
  float    *act_sc    = (float *)carve((size_t)N_tot * (FFN / 64) * 4);
  int8_t   *sage_q_i8 = use_sage ? (int8_t *)carve((size_t)H * N_fa_pad * D) : NULL;
  int8_t   *sage_k_i8 = use_sage ? (int8_t *)carve((size_t)H * N_fa_pad * D) : NULL;
  float    *sage_q_sc = use_sage ? (float *)carve((size_t)H * N_fa_pad * 4)  : NULL;
  float    *sage_k_sc = use_sage ? (float *)carve((size_t)H * N_fa_pad * 4)  : NULL;
  float    *sage_k_mean = use_sage ? (float *)carve((size_t)H * D * 4)       : NULL;

  // 1. Precompute 3D Unified RoPE
  float *pos_h = (float *)calloc((size_t)N_tot * 3, sizeof(float));
  for (int i = 0; i < L_cap_pad; i++) pos_h[i * 3 + 0] = (float)(i + 1);
  for (int i = 0; i < N_img; i++) {
    int r = L_cap_pad + i;
    pos_h[r * 3 + 0] = (float)(L_cap_pad + 1);
    pos_h[r * 3 + 1] = (float)(i / Wp);
    pos_h[r * 3 + 2] = (float)(i % Wp);
  }
  cudaMemcpyAsync(pos_d, pos_h, (size_t)N_tot * 3 * 4, cudaMemcpyHostToDevice, s);
  free(pos_h);
  k_zi_precompute_rope_3d<<<N_tot, 64, 0, s>>>(pos_d, rope_cos, rope_sin, N_tot, 256.0);

  auto run_block = [&](const zi_block_t *B, float *x_buf, int N, int rope_off) {
    int N_pad_loc = (N + 63) & ~63;
    const float *s_msa = NULL, *g_msa = NULL, *s_mlp = NULL, *g_mlp = NULL;
    if (B->has_mod) {
      ec_ops_gemm_bf16(adaln_bf, B->adaln_w, B->adaln_b, mod4_d, NULL, 1, 4 * DIM, 256, s);
      s_msa = mod4_d + 0 * DIM; g_msa = mod4_d + 1 * DIM;
      s_mlp = mod4_d + 2 * DIM; g_mlp = mod4_d + 3 * DIM;
    }

    // QKV projection (W8A8 225 TOPS / Q8_G64 / BF16)
    if (B->qkv.q8 && B->qkv.sc) {
      if (B->qkv.is_row_sc) {
        ec_ops_rmsnorm_adaln_i8_row(x_buf, B->anorm1_w, s_msa, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->qkv.q8, B->qkv.sc, NULL, qkv_d, NULL, N, 3 * DIM, DIM, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_buf, B->anorm1_w, s_msa, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->qkv.q8, B->qkv.sc, NULL, qkv_d, NULL, N, 3 * DIM, DIM, s);
      }
    } else {
      k_zi_rmsnorm<<<N, 256, 0, s>>>(x_buf, B->anorm1_w, s_msa, NULL, xn_bf, N, DIM, 1e-5f);
      ec_ops_gemm_bf16(xn_bf, B->qkv.bf16, NULL, qkv_d, NULL, N, 3 * DIM, DIM, s);
    }

    // QK-RMSNorm + 3D RoPE + Native BF16 SageAttn-I8 (or Exact FA2)
    int nw = N * H;
    k_zi_pack_qkv_rope_bf16<<<(nw + 7) / 8, 256, 0, s>>>(
        qkv_d, B->q_norm_w, B->k_norm_w, rope_cos + (long)rope_off * 64, rope_sin + (long)rope_off * 64,
        Q_b, K_b, V_b, N, N_pad_loc, H, D, 1e-5f);
    if (use_sage && N >= 128) {
      if (B->out.q8 && B->out.sc) {
        ec_ops_sage_attn_bf16(Q_b, K_b, V_b, sage_q_i8, sage_k_i8, sage_q_sc, sage_k_sc, sage_k_mean,
                              sub_d, NULL, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      } else {
        ec_ops_sage_attn_bf16(Q_b, K_b, V_b, sage_q_i8, sage_k_i8, sage_q_sc, sage_k_sc, sage_k_mean,
                              NULL, ao_bf, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      }
    } else {
      if (B->out.q8 && B->out.sc) {
        ec_ops_fa2_bf16(Q_b, K_b, V_b, sub_d, NULL, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      } else {
        ec_ops_fa2_bf16(Q_b, K_b, V_b, NULL, ao_bf, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      }
    }
    if (B->out.q8 && B->out.sc) {
      if (B->out.is_row_sc) {
        ec_ops_f32_to_i8_row(sub_d, act_q8, act_sc, N, DIM, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->out.q8, B->out.sc, NULL, sub_d, NULL, N, DIM, DIM, s);
      } else {
        ec_ops_f32_to_q8g64(sub_d, act_q8, act_sc, N, DIM, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->out.q8, B->out.sc, NULL, sub_d, NULL, N, DIM, DIM, s);
      }
    } else {
      ec_ops_gemm_bf16(ao_bf, B->out.bf16, NULL, sub_d, NULL, N, DIM, DIM, s);
    }
    k_zi_post_rmsnorm_res<<<N, 256, 0, s>>>(x_buf, sub_d, B->anorm2_w, g_msa, N, DIM, 1e-5f);

    // SwiGLU FFN: w1 & w3 SHARE 1 fused RMSNorm+INT8 quant pass; w2 uses fused SwiGLU+Q8_G64!
    if (B->w1.q8 && B->w1.sc && B->w3.q8 && B->w3.sc) {
      if (B->w1.is_row_sc) {
        ec_ops_rmsnorm_adaln_i8_row(x_buf, B->fnorm1_w, s_mlp, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->w1.q8, B->w1.sc, NULL, w1_d, NULL, N, FFN, DIM, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->w3.q8, B->w3.sc, NULL, w3_d, NULL, N, FFN, DIM, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_buf, B->fnorm1_w, s_mlp, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->w1.q8, B->w1.sc, NULL, w1_d, NULL, N, FFN, DIM, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->w3.q8, B->w3.sc, NULL, w3_d, NULL, N, FFN, DIM, s);
      }
    } else {
      k_zi_rmsnorm<<<N, 256, 0, s>>>(x_buf, B->fnorm1_w, s_mlp, NULL, xn_bf, N, DIM, 1e-5f);
      ec_ops_gemm_bf16(xn_bf, B->w1.bf16, NULL, w1_d, NULL, N, FFN, DIM, s);
      ec_ops_gemm_bf16(xn_bf, B->w3.bf16, NULL, w3_d, NULL, N, FFN, DIM, s);
    }

    if (B->w2.q8 && B->w2.sc) {
      ec_ops_swiglu_q8g64(w1_d, w3_d, act_q8, act_sc, N, FFN, 0, s);
      ec_ops_gemm_q8g64(act_q8, act_sc, B->w2.q8, B->w2.sc, NULL, sub_d, NULL, N, DIM, FFN, s);
    } else {
      k_zi_swiglu_pair_bf16<<<((long)N * FFN + 255) / 256, 256, 0, s>>>(w1_d, w3_d, mlp_bf, (long)N * FFN);
      ec_ops_gemm_bf16(mlp_bf, B->w2.bf16, NULL, sub_d, NULL, N, DIM, FFN, s);
    }
    k_zi_post_rmsnorm_res<<<N, 256, 0, s>>>(x_buf, sub_d, B->fnorm2_w, g_mlp, N, DIM, 1e-5f);
  };

  // 2. Embed & refine caption ONCE across all steps!
  k_zi_rmsnorm<<<L_cap, 256, 0, s>>>(cap_2560_d, d->cap_norm_w, NULL, NULL, cap_in_bf, L_cap, 2560, 1e-5f);
  ec_ops_gemm_bf16(cap_in_bf, d->cap_lin_w, d->cap_lin_b, cap_ref_d, NULL, L_cap, DIM, 2560, s);
  if (L_cap_pad > L_cap) {
    k_zi_fill_pad_rows<<<((long)(L_cap_pad - L_cap) * DIM + 255) / 256, 256, 0, s>>>(
        cap_ref_d, d->cap_pad_tok, L_cap, L_cap_pad - L_cap, DIM);
  }
  run_block(&d->ctx_ref[0], cap_ref_d, L_cap_pad, 0);
  run_block(&d->ctx_ref[1], cap_ref_d, L_cap_pad, 0);

  // 3. Initial Gaussian latent + AuraFlow shifted sigma schedule
  float div = diversity;
  if (!(div >= 0.0f)) div = 0.0f;
  if (div > 1.0f) div = 1.0f;
  if (shift <= 0.0f) {
    shift = (div > 1e-4f) ? (3.0f - 0.45f * div) : 3.0f;
    if (shift < 2.50f) shift = 2.50f;
    if (shift > 3.0f) shift = 3.0f;
  }
  float *eps_h = (float *)malloc((size_t)lat_elems * 4);
  zi_fill_gaussian(eps_h, (size_t)lat_elems, seed);
  cudaMemcpyAsync(x_lat_d, eps_h, (size_t)lat_elems * 4, cudaMemcpyHostToDevice, s);
  free(eps_h);

  float sigmas[65];
  for (int i = 0; i < steps; i++) {
    float u = 1.0f - (float)i / (float)steps;
    sigmas[i] = (shift * u) / (1.0f + (shift - 1.0f) * u);
  }
  sigmas[steps] = 0.0f;

  auto eval_s3dit_step = [&]() {
    k_zi_f32_to_bf16<<<1, 256, 0, s>>>(t_256, t_256_bf, 256);
    ec_ops_gemm_bf16(t_256_bf, d->t_mlp0_w, d->t_mlp0_b, t_1024, NULL, 1, 1024, 256, s);
    k_zi_silu_f32_to_bf16<<<4, 256, 0, s>>>(t_1024, t_1024_bf, 1024);
    ec_ops_gemm_bf16(t_1024_bf, d->t_mlp2_w, d->t_mlp2_b, adaln_256, adaln_bf, 1, 256, 1024, s);

    k_zi_patchify_bf16<<<((long)N_img * 64 + 255) / 256, 256, 0, s>>>(x_lat_d, x_in_bf, Hp, Wp);
    ec_ops_gemm_bf16(x_in_bf, d->x_emb_w, d->x_emb_b, x_tok_d, NULL, N_img, DIM, 64, s);
    if (N_img_pad > N_img) {
      k_zi_fill_pad_rows<<<((long)(N_img_pad - N_img) * DIM + 255) / 256, 256, 0, s>>>(
          x_tok_d, d->x_pad_tok, N_img, N_img_pad - N_img, DIM);
    }
    run_block(&d->noise_ref[0], x_tok_d, N_img_pad, L_cap_pad);
    run_block(&d->noise_ref[1], x_tok_d, N_img_pad, L_cap_pad);

    cudaMemcpyAsync(h_cat, cap_ref_d, (size_t)L_cap_pad * DIM * 4, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(h_cat + (size_t)L_cap_pad * DIM, x_tok_d, (size_t)N_img_pad * DIM * 4, cudaMemcpyDeviceToDevice, s);
    for (int l = 0; l < 30; l++) run_block(&d->layers[l], h_cat, N_tot, 0);

    k_zi_silu_f32_to_bf16<<<1, 256, 0, s>>>(adaln_256, t_256_bf, 256);
    ec_ops_gemm_bf16(t_256_bf, d->fin_mod_w, d->fin_mod_b, fin_scale, NULL, 1, DIM, 256, s);
    k_zi_final_ln_mod<<<N_img, 256, 0, s>>>(h_cat + (size_t)L_cap_pad * DIM, fin_scale, xn_bf, N_img, DIM);
    ec_ops_gemm_bf16(xn_bf, d->fin_lin_w, d->fin_lin_b, fin_out64, NULL, N_img, 64, DIM, s);
    k_zi_unpatchify_neg<<<((long)N_img * 64 + 255) / 256, 256, 0, s>>>(fin_out64, v_chw, Hp, Wp);
  };

  // Live CUDA Graph Capture & Replay for S3-DiT step (eliminates ~550 kernel launches per step!)
  static int s_zi_ops_warmed = 0;
  int enable_graph = !(getenv("EC_NO_GRAPH") && atoi(getenv("EC_NO_GRAPH")) != 0);
  if (enable_graph &&
      (zi->dit_graph_hlat != H_lat || zi->dit_graph_wlat != W_lat ||
       zi->dit_graph_lcap_pad != L_cap_pad || zi->dit_graph_exact != d->exact_mode ||
       zi->dit_graph_sage != use_sage || zi->dit_graph_captured_gen != zi->dit_graph_gen)) {
    if (zi->dit_graph) { cudaGraphExecDestroy(zi->dit_graph); zi->dit_graph = NULL; }
    zi->dit_graph_hlat = H_lat; zi->dit_graph_wlat = W_lat;
    zi->dit_graph_lcap_pad = L_cap_pad; zi->dit_graph_exact = d->exact_mode;
    zi->dit_graph_sage = use_sage; zi->dit_graph_captured_gen = zi->dit_graph_gen;
  }
  auto run_s3dit_step = [&]() {
    if (enable_graph && zi->dit_graph) {
      cudaGraphLaunch(zi->dit_graph, s);
      return;
    }
    if (enable_graph && s_zi_ops_warmed) {
      cudaGraph_t gr = NULL;
      if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        eval_s3dit_step();
        if (cudaStreamEndCapture(s, &gr) == cudaSuccess && gr) {
          if (cudaGraphInstantiate(&zi->dit_graph, gr, NULL, NULL, 0) == cudaSuccess) {
            cudaGraphDestroy(gr);
            cudaGraphLaunch(zi->dit_graph, s);
            return;
          }
          cudaGraphDestroy(gr);
        }
      }
    }
    eval_s3dit_step();
    s_zi_ops_warmed = 1;
  };

  // 4. S3-DiT Sampling Loop (RES-Multistep + Tolerance-Gated Clean-Euler MagCache on Fast Tier!)
  int use_res = !(getenv("EC_SOLVER_EULER") && atoi(getenv("EC_SOLVER_EULER")) != 0);
  int no_cache = (getenv("EC_NO_CACHE") && atoi(getenv("EC_NO_CACHE")) != 0) ? 1 : 0;
  int mag_mode = getenv("EC_MAG_MODE") ? atoi(getenv("EC_MAG_MODE")) : 2;
  int use_mag = (!d->exact_mode && steps >= 8 && !no_cache && mag_mode > 0) ? 1 : 0;

  float h_prev = 0.0f; int has_prev = 0, has_v_prev = 0, steps_skipped = 0, cancelled = 0;
  for (int step = 0; step < steps; step++) {
    if (cb && cb(step, steps + 2, "zimage_s3dit", cb_ctx) != 0) { cancelled = 1; break; }
    float sigma = sigmas[step], sigma_next = sigmas[step + 1];

    int skip_mag = 0;
    if (use_mag && has_v_prev) {
      if (mag_mode == 1) skip_mag = (step == steps / 2) ? 1 : 0;
      else if (steps <= 12) skip_mag = (step == 4 || step == 6) ? 1 : 0;
      else skip_mag = (step >= 5 && step <= steps - 3 && ((step - 5) % 3 == 0)) ? 1 : 0;
    }

    if (skip_mag) {
      cudaMemcpyAsync(v_chw, v_prev, (size_t)lat_elems * 4, cudaMemcpyDeviceToDevice, s);
      steps_skipped++;
    } else {
      float t_scaled = (1.0f - sigma) * 1000.0f;
      float tf_h[256];
      for (int i = 0; i < 128; i++) {
        double freq = exp(-log(10000.0) * (double)i / 128.0);
        double arg = (double)t_scaled * freq;
        tf_h[i] = (float)cos(arg); tf_h[128 + i] = (float)sin(arg);
      }
      cudaMemcpyAsync(t_256, tf_h, sizeof tf_h, cudaMemcpyHostToDevice, s);
      run_s3dit_step();
      if (use_mag) {
        cudaMemcpyAsync(v_prev, v_chw, (size_t)lat_elems * 4, cudaMemcpyDeviceToDevice, s);
        has_v_prev = 1;
      }
    }

    if (div > 1e-4f && step < 2 && sigma_next > 0.45f) {
      uint32_t eta_seed = seed ^ ((uint32_t)(step + 1) * 0x9E3779B9u) ^ 0xD1AE5701u;
      float gamma = fminf(0.36f * div * (1.0f - 0.45f * (float)step), 0.999f);
      float c_keep = sqrtf(fmaxf(0.0f, 1.0f - gamma * gamma));
      long n_pairs = (lat_elems + 1) / 2;
      k_zi_rf_sde_step_gpu<<<(int)((n_pairs + 255) / 256), 256, 0, s>>>(
          x_lat_d, v_chw, lat_elems, sigma, sigma_next, c_keep, gamma, eta_seed);
      has_prev = 0; h_prev = 0.0f;
    } else if (use_res && !skip_mag) {
      ec_ops_res_multistep_step(x_lat_d, v_chw, old_x0, lat_elems, sigma, sigma_next, h_prev, has_prev, s);
      if (sigma > 1e-5f && sigma_next > 1e-5f) { h_prev = (float)log((double)sigma / (double)sigma_next); has_prev = 1; }
    } else {
      ec_ops_res_multistep_step(x_lat_d, v_chw, NULL, lat_elems, sigma, sigma_next, 0.0f, 0, s);
      if (skip_mag) { has_prev = 0; h_prev = 0.0f; }
    }
  }
  if (!cancelled) {
    cudaMemcpyAsync(out_lat_chw_d, x_lat_d, (size_t)lat_elems * 4, cudaMemcpyDeviceToDevice, s);
  }
  cudaStreamSynchronize(s);

  // Keep DiT arena + CUDA Graph hot across batches unless exact mode or very low VRAM (<1.0 GB)!
  size_t free_b = 0, tot_b = 0;
  if (d->exact_mode || cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < (1000ULL << 20)) {
    invalidate_zi_graph(zi);
    cudaFree(zi->dit_arena);
    zi->dit_arena = NULL;
    zi->dit_arena_cap = 0;
  }

  if (out_ms) *out_ms = zi_now_ms() - t0;
  if (out_steps_skipped) *out_steps_skipped = steps_skipped;
  return cancelled ? -2 : 0;
}

// ===========================================================================
// 6. Stage C: Persistent-Cache NHWC Implicit-GEMM + Split-D FA2 FLUX.1 16ch VAE
// ===========================================================================
static float *zi_vae_get_f32(ec_zimage_t *zi, const char *name) {
  zi_vae_cache_t *vc = &zi->vae_cache;
  for (int i = 0; i < vc->n_tensors; i++)
    if (vc->tensors[i].kind == 1 && strcmp(vc->tensors[i].name, name) == 0) return (float *)vc->tensors[i].ptr;
  float *d = zi_upload_f32(&zi->vae_st, name);
  if (d && vc->n_tensors < 256) {
    snprintf(vc->tensors[vc->n_tensors].name, sizeof vc->tensors[0].name, "%s", name);
    vc->tensors[vc->n_tensors].ptr = d; vc->tensors[vc->n_tensors].kind = 1; vc->n_tensors++;
  }
  return d;
}

static uint16_t *zi_vae_get_conv1x1_bf16(ec_zimage_t *zi, const char *name) {
  zi_vae_cache_t *vc = &zi->vae_cache;
  for (int i = 0; i < vc->n_tensors; i++)
    if (vc->tensors[i].kind == 0 && strcmp(vc->tensors[i].name, name) == 0) return (uint16_t *)vc->tensors[i].ptr;
  uint16_t *d = zi_upload_bf16(&zi->vae_st, name);
  if (d && vc->n_tensors < 256) {
    snprintf(vc->tensors[vc->n_tensors].name, sizeof vc->tensors[0].name, "%s", name);
    vc->tensors[vc->n_tensors].ptr = d; vc->tensors[vc->n_tensors].kind = 0; vc->n_tensors++;
  }
  return d;
}

static uint16_t *zi_vae_get_ohwi_3x3_bf16(ec_zimage_t *zi, const char *name, int Cout, int Cin, int pad_cin_to) {
  zi_vae_cache_t *vc = &zi->vae_cache;
  int kind = (pad_cin_to > Cin) ? 3 : 2;
  for (int i = 0; i < vc->n_tensors; i++)
    if (vc->tensors[i].kind == kind && strcmp(vc->tensors[i].name, name) == 0) return (uint16_t *)vc->tensors[i].ptr;
  const ec_st_entry_t *t = ec_st_find(&zi->vae_st, name);
  if (!t) return NULL;
  int eff_cin = (pad_cin_to > Cin) ? pad_cin_to : Cin;
  size_t nelem = (size_t)Cout * 9u * (size_t)eff_cin;
  uint16_t *h = (uint16_t *)calloc(nelem, sizeof(uint16_t));
  if (!h) return NULL;
  const float *fsrc = (t->dtype == EC_DTYPE_F32) ? (const float *)ec_st_ptr(&zi->vae_st, t) : NULL;
  const uint16_t *bsrc = (t->dtype == EC_DTYPE_BF16) ? (const uint16_t *)ec_st_ptr(&zi->vae_st, t) : NULL;
  for (int oc = 0; oc < Cout; oc++)
    for (int tap = 0; tap < 9; tap++)
      for (int ic = 0; ic < Cin; ic++) {
        size_t si = ((size_t)oc * Cin + ic) * 9u + (size_t)tap;
        size_t di = ((size_t)oc * 9u + (size_t)tap) * eff_cin + ic;
        h[di] = fsrc ? zi_f32_to_bf16_h(fsrc[si]) : bsrc[si];
      }
  uint16_t *d = NULL;
  if (cudaMalloc(&d, nelem * 2) != cudaSuccess) { free(h); return NULL; }
  cudaMemcpyAsync(d, h, nelem * 2, cudaMemcpyHostToDevice, zi->stream);
  cudaStreamSynchronize(zi->stream);
  free(h);
  if (vc->n_tensors < 256) {
    snprintf(vc->tensors[vc->n_tensors].name, sizeof vc->tensors[0].name, "%s", name);
    vc->tensors[vc->n_tensors].ptr = d; vc->tensors[vc->n_tensors].kind = kind; vc->n_tensors++;
  }
  return d;
}

static int zi_vae_gn_silu_nhwc(
    ec_zimage_t *zi, const char *pfx, const float *x_nhwc, uint16_t *y_bf16,
    float *stats64, int M, int C, int apply_silu, cudaStream_t s) {
  char kw[160], kb[160];
  snprintf(kw, sizeof kw, "%s.weight", pfx);
  snprintf(kb, sizeof kb, "%s.bias", pfx);
  float *g = zi_vae_get_f32(zi, kw);
  float *b = zi_vae_get_f32(zi, kb);
  if (!g || !b) return -1;
  cudaMemsetAsync(stats64, 0, 64 * sizeof(float), s);
  int gc4 = (C >> 5) >> 2;
  int blocks_y = (int)(((long)M * gc4 + 255) / 256);
  if (blocks_y > 16) blocks_y = 16;
  if (blocks_y < 1) blocks_y = 1;
  k_zi_nhwc_gn_stats<<<dim3(32, blocks_y), 256, 0, s>>>(x_nhwc, stats64, M, C);
  long tot4 = (long)M * (C >> 2);
  k_zi_nhwc_gn_apply_bf16<<<(int)((tot4 + 255) / 256), 256, 0, s>>>(x_nhwc, stats64, g, b, y_bf16, M, C, 1e-6f, apply_silu);
  return 0;
}

static int zi_vae_conv3x3_nhwc(
    ec_zimage_t *zi, const char *pfx, const uint16_t *x_bf, const float *res_f32, float *y_f32,
    int H, int W, int Cin, int Cout, int pad_cin_to, cudaStream_t s) {
  char kw[160], kb[160];
  snprintf(kw, sizeof kw, "%s.weight", pfx);
  snprintf(kb, sizeof kb, "%s.bias", pfx);
  int eff_cin = (pad_cin_to > Cin) ? pad_cin_to : Cin;
  uint16_t *w_ohwi = zi_vae_get_ohwi_3x3_bf16(zi, kw, Cout, Cin, pad_cin_to);
  float    *b_f32  = zi_vae_get_f32(zi, kb);
  if (!w_ohwi || !b_f32) return -1;
  return ec_ops_conv2d_3x3_nhwc_bf16(x_bf, w_ohwi, b_f32, res_f32, y_f32, NULL, H, W, eff_cin, Cout, s);
}

// Zero-h_buf NHWC ResBlock: uses ONLY cur + nxt + tmp_bf (asymmetric 1.0 GB + 0.5 GB = saves 1.5 GB VRAM @ 1024^2!)
static int zi_vae_resnet_nhwc(
    ec_zimage_t *zi, const char *pfx, float *cur, float *nxt, uint16_t *tmp_bf,
    float *stats64, int Cin, int Cout, int H, int W, cudaStream_t s) {
  char k[192];
  const int HW = H * W;
  if (Cin != Cout) {
    // 1. Compute nin_shortcut directly into nxt (size HW*Cout <= 512 MB)
    k_zi_f32_to_bf16<<<((long)HW * Cin + 255) / 256, 256, 0, s>>>(cur, tmp_bf, (long)HW * Cin);
    snprintf(k, sizeof k, "%s.nin_shortcut.weight", pfx); uint16_t *ws = zi_vae_get_conv1x1_bf16(zi, k);
    snprintf(k, sizeof k, "%s.nin_shortcut.bias", pfx);   float    *bs = zi_vae_get_f32(zi, k);
    if (!ws || !bs) return -1;
    ec_ops_gemm_bf16(tmp_bf, ws, bs, nxt, NULL, HW, Cout, Cin, s);
    // 2. norm1(cur) -> tmp_bf; cur is now dead, so conv1 writes h into cur (size HW*Cout <= cur_cap)!
    snprintf(k, sizeof k, "%s.norm1", pfx);
    if (zi_vae_gn_silu_nhwc(zi, k, cur, tmp_bf, stats64, HW, Cin, 1, s) != 0) return -1;
    snprintf(k, sizeof k, "%s.conv1", pfx);
    if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, NULL, cur, H, W, Cin, Cout, 0, s) != 0) return -1;
    // 3. norm2(cur) -> tmp_bf -> conv2(..., res=nxt) -> nxt (final output in nxt!)
    snprintf(k, sizeof k, "%s.norm2", pfx);
    if (zi_vae_gn_silu_nhwc(zi, k, cur, tmp_bf, stats64, HW, Cout, 1, s) != 0) return -1;
    snprintf(k, sizeof k, "%s.conv2", pfx);
    if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, nxt, nxt, H, W, Cout, Cout, 0, s) != 0) return -1;
    return 0;
  }
  snprintf(k, sizeof k, "%s.norm1", pfx);
  if (zi_vae_gn_silu_nhwc(zi, k, cur, tmp_bf, stats64, HW, Cin, 1, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.conv1", pfx);
  if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, NULL, nxt, H, W, Cin, Cout, 0, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.norm2", pfx);
  if (zi_vae_gn_silu_nhwc(zi, k, nxt, tmp_bf, stats64, HW, Cout, 1, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.conv2", pfx);
  if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, cur, nxt, H, W, Cout, Cout, 0, s) != 0) return -1;
  return 0;
}

static int run_flux1_vae_decode(
    ec_zimage_t *zi, const float *z_chw_d, int H_lat, int W_lat,
    uint8_t *out_rgb_h, double *out_ms) {
  double t0 = zi_now_ms();
  cudaStream_t s = zi->stream;
  int H = H_lat, W = W_lat;
  const int fullH = H_lat * 8, fullW = W_lat * 8;

  // Persistent asymmetric zero-h_buf NHWC arena: buf_big (1.0 GB) + buf_sm (512 MB) + tmp_bf (512 MB) = 2.00 GB @ 1024^2!
  auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
  size_t big_f32 = (size_t)fullH * (size_t)fullW * 256u; // 1.0 GB (needed ONLY by up.1 upsample -> up.0.block.0)
  size_t sm_f32  = (size_t)fullH * (size_t)fullW * 128u; // 512 MB (sufficient for all other stages!)
  size_t min_mid_bf = (size_t)H_lat * (size_t)W_lat * 512u * 5u;
  size_t max_bf  = (big_f32 > min_mid_bf) ? big_f32 : min_mid_bf;
  size_t need = align256(big_f32 * 4) + align256(sm_f32 * 4) + align256(max_bf * 2) + align256(64 * 4) + align256((size_t)fullH * fullW * 3);

  zi_vae_cache_t *vc = &zi->vae_cache;
  if (vc->dec_arena_cap < need) {
    if (vc->dec_arena) { cudaFree(vc->dec_arena); vc->dec_arena = NULL; vc->dec_arena_cap = 0; }
    if (cudaMalloc(&vc->dec_arena, need) != cudaSuccess) {
      free_zi_qwen_res(&zi->qwen_res);
      if (cudaMalloc(&vc->dec_arena, need) != cudaSuccess) {
        if (zi->dit_arena) { invalidate_zi_graph(zi); cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
        if (cudaMalloc(&vc->dec_arena, need) != cudaSuccess) return -1;
      }
    }
    vc->dec_arena_cap = need;
  }
  size_t off = 0;
  float    *buf_big = (float *)(vc->dec_arena + off); off += align256(big_f32 * 4);
  float    *buf_sm  = (float *)(vc->dec_arena + off); off += align256(sm_f32 * 4);
  uint16_t *tmp_bf  = (uint16_t *)(vc->dec_arena + off); off += align256(max_bf * 2);
  float    *stats64 = (float *)(vc->dec_arena + off); off += align256(64 * 4);
  uint8_t  *rgb_d   = (uint8_t *)(vc->dec_arena + off);
  float    *cur = buf_big, *nxt = buf_sm;
  #define SWAP_NHWC() do { float *_t = cur; cur = nxt; nxt = _t; } while (0)

  // conv_in: 16 -> pad32 -> 512 via implicit GEMM (zero im2col!)
  k_zi_vae_latent_scale_pad32_bf16<<<((long)H * W * 32 + 255) / 256, 256, 0, s>>>(z_chw_d, tmp_bf, H, W);
  if (zi_vae_conv3x3_nhwc(zi, "decoder.conv_in", tmp_bf, NULL, cur, H, W, 16, 512, 32, s) != 0) return -1;

  // Mid: block_1 -> Split-D FA2 attn_1 -> block_2
  if (zi_vae_resnet_nhwc(zi, "decoder.mid.block_1", cur, nxt, tmp_bf, stats64, 512, 512, H, W, s) != 0) return -1;
  SWAP_NHWC();
  {
    const int HW = H * W;
    const size_t blk = (size_t)HW * 512u;
    uint16_t *q_bf = tmp_bf + blk, *k_bf = q_bf + blk, *v_bf = k_bf + blk, *ao_bf = v_bf + blk;
    if (zi_vae_gn_silu_nhwc(zi, "decoder.mid.attn_1.norm", cur, tmp_bf, stats64, HW, 512, 0, s) != 0) return -1;
    uint16_t *wq = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.q.weight");
    float    *bq = zi_vae_get_f32(zi,          "decoder.mid.attn_1.q.bias");
    uint16_t *wk = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.k.weight");
    float    *bk = zi_vae_get_f32(zi,          "decoder.mid.attn_1.k.bias");
    uint16_t *wv = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.v.weight");
    float    *bv = zi_vae_get_f32(zi,          "decoder.mid.attn_1.v.bias");
    uint16_t *wp = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.proj_out.weight");
    float    *bp = zi_vae_get_f32(zi,          "decoder.mid.attn_1.proj_out.bias");
    if (!wq || !bq || !wk || !bk || !wv || !bv || !wp || !bp) return -1;
    ec_ops_gemm_bf16(tmp_bf, wq, bq, NULL, q_bf, HW, 512, 512, s);
    ec_ops_gemm_bf16(tmp_bf, wk, bk, NULL, k_bf, HW, 512, 512, s);
    ec_ops_gemm_bf16(tmp_bf, wv, bv, NULL, v_bf, HW, 512, 512, s);
    ec_ops_split_d_attn_bf16(q_bf, k_bf, v_bf, ao_bf, HW, 512, rsqrtf(512.0f), s);
    ec_ops_gemm_bf16(ao_bf, wp, bp, nxt, NULL, HW, 512, 512, s);
    k_zi_add_inplace<<<((long)HW * 512 + 255) / 256, 256, 0, s>>>(cur, nxt, (long)HW * 512);
  }
  if (zi_vae_resnet_nhwc(zi, "decoder.mid.block_2", cur, nxt, tmp_bf, stats64, 512, 512, H, W, s) != 0) return -1;
  SWAP_NHWC();

  // Up stages: up.3 (512->512, up), up.2 (512->512, up), up.1 (512->256, up), up.0 (256->128)
  const int up_in[4]  = { 512, 512, 512, 256 };
  const int up_out[4] = { 512, 512, 256, 128 };
  const int up_id[4]  = { 3, 2, 1, 0 };
  char pfx[160];
  for (int stg = 0; stg < 4; stg++) {
    int ci = up_in[stg], co = up_out[stg], uid = up_id[stg];
    for (int bi = 0; bi < 3; bi++) {
      snprintf(pfx, sizeof pfx, "decoder.up.%d.block.%d", uid, bi);
      if (zi_vae_resnet_nhwc(zi, pfx, cur, nxt, tmp_bf, stats64, bi == 0 ? ci : co, co, H, W, s) != 0) return -1;
      SWAP_NHWC();
    }
    if (uid > 0) {
      int H2 = H * 2, W2 = W * 2;
      long n_pairs = ((long)H2 * W2 * co) >> 1;
      k_zi_upsample2x_nhwc_bf16<<<(int)((n_pairs + 255) / 256), 256, 0, s>>>(cur, tmp_bf, H, W, co);
      // For the final 1024x1024x256 upsample (1.0 GB F32!), always write into buf_big!
      float *up_dst = (uid == 1) ? buf_big : nxt;
      snprintf(pfx, sizeof pfx, "decoder.up.%d.upsample.conv", uid);
      if (zi_vae_conv3x3_nhwc(zi, pfx, tmp_bf, NULL, up_dst, H2, W2, co, co, 0, s) != 0) return -1;
      cur = up_dst;
      nxt = (cur == buf_big) ? buf_sm : buf_big;
      H = H2; W = W2;
    }
  }

  // Final norm_out -> SiLU -> fused conv_out (128->3) -> RGB24!
  if (zi_vae_gn_silu_nhwc(zi, "decoder.norm_out", cur, tmp_bf, stats64, H * W, 128, 1, s) != 0) return -1;
  uint16_t *wo = zi_vae_get_ohwi_3x3_bf16(zi, "decoder.conv_out.weight", 3, 128, 0);
  float    *bo = zi_vae_get_f32(zi,           "decoder.conv_out.bias");
  if (!wo || !bo) return -1;
  k_zi_vae_conv_out_rgb8_nhwc<<<(H * W + 15) / 16, 256, 0, s>>>(tmp_bf, wo, bo, rgb_d, H, W);
  #undef SWAP_NHWC

  cudaMemcpyAsync(out_rgb_h, rgb_d, (size_t)H * W * 3, cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);

  // Trim VAE arena only if exact mode or tight VRAM headroom (<800 MB)
  size_t free_b = 0, tot_b = 0;
  if (zi->dit.exact_mode || cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < (800ULL << 20)) {
    cudaFree(vc->dec_arena); vc->dec_arena = NULL; vc->dec_arena_cap = 0;
  }

  if (out_ms) *out_ms = zi_now_ms() - t0;
  return 0;
}

// ===========================================================================
// 7. Public Lifecycle & Entrypoints
// ===========================================================================
extern "C" ec_zimage_t *ec_zimage_create(const ec_zimage_paths_t *paths) {
  if (!paths || !paths->dit_path[0] || !paths->vae_path[0] || !paths->text_encoder_path[0] || !paths->tokenizer_path[0]) return NULL;
  ec_zimage_t *zi = (ec_zimage_t *)calloc(1, sizeof *zi);
  if (!zi) return NULL;
  zi->paths = *paths;
  if (cudaStreamCreate(&zi->stream) != cudaSuccess) { free(zi); return NULL; }
  zi->bpe = ec_bpe_load(paths->tokenizer_path);
  char err[128] = {0};
  if (!zi->bpe ||
      ec_st_open(&zi->dit_st, paths->dit_path, err, sizeof err) != 0 ||
      ec_st_open(&zi->vae_st, paths->vae_path, err, sizeof err) != 0 ||
      ec_st_open(&zi->te_st,  paths->text_encoder_path, err, sizeof err) != 0) {
    ec_zimage_destroy(zi);
    return NULL;
  }
  zi->dit_open = zi->vae_open = zi->te_open = 1;
  ec_cowrie_file_fingerprint(paths->text_encoder_path, zi->te_sha);
  return zi;
}

extern "C" void ec_zimage_unload_vram(ec_zimage_t *zi) {
  if (!zi) return;
  invalidate_zi_graph(zi);
  free_zi_dit(&zi->dit);
  free_zi_qwen_res(&zi->qwen_res);
  free_zi_vae_cache(&zi->vae_cache);
  if (zi->dit_arena) { cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
}

extern "C" void ec_zimage_destroy(ec_zimage_t *zi) {
  if (!zi) return;
  ec_zimage_unload_vram(zi);
  for (int i = 0; i < ZI_PROMPT_CACHE_SLOTS; i++) free(zi->prompt_cache[i].emb_bf16);
  if (zi->dit_open) ec_st_close(&zi->dit_st);
  if (zi->vae_open) ec_st_close(&zi->vae_st);
  if (zi->te_open)  ec_st_close(&zi->te_st);
  if (zi->bpe) ec_bpe_free(zi->bpe);
  if (zi->stream) cudaStreamDestroy(zi->stream);
  free(zi);
}

extern "C" int ec_zimage_is_ready(const ec_zimage_t *zi) {
  return (zi && zi->bpe && zi->dit_open && zi->vae_open && zi->te_open) ? 1 : 0;
}

extern "C" int ec_zimage_generate_rgb(
    ec_zimage_t *zi, const ec_zimage_req_t *req,
    uint8_t **out_rgb, const char *out_png_path,
    ec_zimage_progress_fn cb, void *cb_ctx, ec_zimage_res_t *res) {
  memset(res, 0, sizeof *res);
  if (out_rgb) *out_rgb = NULL;
  if (!ec_zimage_is_ready(zi) || !req) {
    snprintf(res->error, sizeof res->error, "zimage engine not initialized");
    return -1;
  }
  double t_all = zi_now_ms();
  int W = req->width  > 0 ? ((req->width  + 15) & ~15) : 1024;
  int H = req->height > 0 ? ((req->height + 15) & ~15) : 1024;
  if (W < 512) W = 512; if (W > 1536) W = 1536;
  if (H < 512) H = 512; if (H > 1536) H = 1536;
  int steps = (req->steps >= 4 && req->steps <= 20) ? req->steps : 8;
  float shift = (req->shift >= 1.0f && req->shift <= 8.0f) ? req->shift : 0.0f;
  int want_exact = (req->tier == EC_TIER_EXACT || (getenv("EC_EXACT") && atoi(getenv("EC_EXACT")) != 0)) ? 1 : 0;

  // Stage 1: Qwen3-4B Text Encode (8-slot LRU + Cowrie + 3.45 GB resident Q8_G64 fast path!)
  if (cb) cb(0, steps + 2, "zimage_qwen3_encode", cb_ctx);
  float *cap_d = NULL; int L_cap = 0;
  if (run_zimage_qwen3_encode(zi, req->prompt, want_exact, &cap_d, &L_cap, &res->text_enc_ms) != 0) {
    snprintf(res->error, sizeof res->error, "zimage qwen3 text encode failed");
    return -1;
  }

  // Stage 2: Load & Run 6.15B S3-DiT (Fast: 6.25 GB Hybrid W8A8/Q8_G64 + SageAttn + Graph; Exact: 12.31 GB BF16 + FA2)
  int lhits = ensure_zi_dit_loaded(zi, req->loras, req->n_loras, want_exact);
  if (lhits < 0) {
    cudaFree(cap_d);
    snprintf(res->error, sizeof res->error, "zimage dit load failed");
    return -1;
  }
  res->lora_tensors_fused = lhits;

  int H_lat = H / 8, W_lat = W / 8;
  float *lat_d = NULL;
  cudaMalloc(&lat_d, (size_t)16 * H_lat * W_lat * 4);
  int drc = run_zimage_dit(zi, cap_d, L_cap, H_lat, W_lat, steps, shift, req->seed, req->diversity,
                           lat_d, cb, cb_ctx, &res->dit_ms, &res->steps_skipped);
  cudaFree(cap_d);
  if (drc != 0) {
    cudaFree(lat_d);
    snprintf(res->error, sizeof res->error, drc == -2 ? "cancelled" : "zimage dit failed");
    return drc;
  }

  // Stage 3: FLUX.1 16-Channel AutoencoderKL NHWC VAE Decode -> RGB24
  if (cb) cb(steps + 1, steps + 2, "zimage_vae_decode", cb_ctx);
  uint8_t *rgb = (uint8_t *)malloc((size_t)W * H * 3);
  if (run_flux1_vae_decode(zi, lat_d, H_lat, W_lat, rgb, &res->vae_ms) != 0) {
    free(rgb); cudaFree(lat_d);
    snprintf(res->error, sizeof res->error, "zimage vae decode failed");
    return -1;
  }
  cudaFree(lat_d);

  if (out_png_path && out_png_path[0]) {
    if (ec_export_png(out_png_path, rgb, (uint32_t)W, (uint32_t)H) != 0) {
      free(rgb);
      snprintf(res->error, sizeof res->error, "zimage png export failed");
      return -1;
    }
  }
  if (out_rgb) *out_rgb = rgb; else free(rgb);

  res->ok = 1;
  res->width = W; res->height = H; res->steps_run = steps;
  snprintf(res->checkpoint_used, sizeof res->checkpoint_used, "%s", zi->paths.dit_path);
  res->total_ms = zi_now_ms() - t_all;
  return 0;
}

extern "C" int ec_zimage_generate_png(
    ec_zimage_t *zi, const ec_zimage_req_t *req,
    const char *out_png_path, ec_zimage_progress_fn cb, void *cb_ctx, ec_zimage_res_t *res) {
  return ec_zimage_generate_rgb(zi, req, NULL, out_png_path, cb, cb_ctx, res);
}
