// ec_model_kernels_portable.h — Barrier-Free Portable Implementations of the 33 Warp/Shared Model Helpers
// Used ONLY when compiling without nvcc (EC_BACKEND_METAL & EC_BACKEND_VULKAN).
// Routes norms & GQA/FA2 attention through GPU ec_ops_* where applicable, and marks CPU-written
// outputs via ec_hal_mark_host_dirty so discrete Vulkan DEVICE_LOCAL VRAM mirrors stay coherent.

#pragma once
#ifndef __CUDACC__

#include "../ec_dit_common.cuh"
#include "../ec_hal.h"
#include "../ec_ops.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef EC_BACKEND_VULKAN
#ifdef __cplusplus
extern "C" {
#endif
int ec_vk_k_flux2_single_cat_q8g64(const float *attn_out, const float *lin1, int8_t *dst_q8, float *dst_sc,
    int N_tot, int E, int F);
int ec_vk_k_qwen3_qk_rope(const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w, float *q_out, float *k_out, float *v_out,
    int L, int Hq, int Hkv, int D, float theta, float eps);
int ec_vk_k_qwen3_gqa_attn(const float *Q, const float *K, const float *V, const uint8_t *mask,
    uint16_t *O_bf16, int L, int Hq, int Hkv, int D, float scale);
int ec_vk_f32_to_bf16(const float *src, uint16_t *dst, long n);
int ec_vk_add_inplace(float *dst, const float *src, long n);
int ec_vk_swiglu_pair_bf16(const float *gate, const float *up, uint16_t *out, long n);
int ec_vk_flux2_swiglu_bf16(const float *in2h, uint16_t *out_h, int rows, int H);
#ifdef __cplusplus
}
#endif
#endif

#define ecp_bf16_to_f32 ec_bf16_to_f32_h
#define ecp_f32_to_bf16 ec_f32_to_bf16_h
#define ecp_silu        ec_silu_h

// --- 1. Shared Transformer Norms (route to ec_ops_*) ---
static inline void ec_port_k_rmsnorm_bf16(
    cudaStream_t s, const float *x, const float *w, uint16_t *y_bf16, int rows, int dim, float eps) {
  ec_ops_rmsnorm_adaln(x, w, NULL, NULL, NULL, y_bf16, rows, dim, eps, s);
}

static inline void ec_port_k_adaln_bf16(
    cudaStream_t s, const float *x, const float *shift, const float *scale,
    uint16_t *y_bf16, int rows, int dim, float eps) {
  ec_ops_layernorm_adaln(x, NULL, NULL, scale, shift, NULL, y_bf16, rows, dim, eps, s);
}

static inline void ec_port_k_as_rmsnorm_adaln(
    cudaStream_t s, const float *x, const float *w, const float *scale, const float *shift,
    float *y_f32, uint16_t *y_bf16, int rows, int dim, float eps) {
  ec_ops_rmsnorm_adaln(x, w, scale, shift, y_f32, y_bf16, rows, dim, eps, s);
}

static inline void ec_port_k_wn_rmsnorm(
    cudaStream_t s, const float *x, const float *w,
    float *y_f32, uint16_t *y_bf16, int rows, int dim, float eps, int apply_silu) {
  if (!apply_silu) {
    ec_ops_rmsnorm_adaln(x, w, NULL, NULL, y_f32, y_bf16, rows, dim, eps, s);
    return;
  }
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(r, rows)
    const float *xr = x + (long)r * dim;
    float ss = 0.0f;
    for (int c = 0; c < dim; c++) ss += xr[c] * xr[c];
    float inv = rsqrtf(ss / (float)dim + eps);
    float *yf = y_f32 ? (y_f32 + (long)r * dim) : NULL;
    uint16_t *yb = y_bf16 ? (y_bf16 + (long)r * dim) : NULL;
    for (int c = 0; c < dim; c++) {
      float v = ecp_silu(xr[c] * inv * (w ? w[c] : 1.0f));
      if (yf) yf[c] = v;
      if (yb) yb[c] = ecp_f32_to_bf16(v);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(y_f32);
  ec_hal_mark_host_dirty(y_bf16);
}

static inline void ec_port_k_wn_layernorm(
    cudaStream_t s, const float *x, const float *w, const float *b,
    const float *adaln_scale, const float *adaln_shift,
    uint16_t *y_bf16, int rows, int dim, float eps) {
  ec_ops_layernorm_adaln(x, w, b, adaln_scale, adaln_shift, NULL, y_bf16, rows, dim, eps, s);
}

// --- 2. FLUX.2 Per-Head RoPE, Q8 Single-Cat, NHWC GroupNorm, Upsample & VAE Mid-Attn ---
static inline void ec_port_k_qwen3_qk_rope(
    cudaStream_t s, const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_out, float *k_out, float *v_out,
    int L, int Hq, int Hkv, int D, float theta, float eps) {
#ifdef EC_BACKEND_VULKAN
  if (ec_vk_k_qwen3_qk_rope(q_in, k_in, v_in, q_norm_w, k_norm_w, q_out, k_out, v_out, L, Hq, Hkv, D, theta, eps) == 0) return;
#endif
  ec_hal_sync_all_for_cpu(s);
  const int total_q = L * Hq, total_kv = L * Hkv, half = D >> 1;
  EC_PAR_FOR_BEGIN(idx, total_q + total_kv)
    if (idx < total_q) {
      int pos = idx / Hq, h = idx % Hq;
      const float *qs = q_in + ((long)pos * Hq + h) * D;
      float *qo = q_out + ((long)h * L + pos) * D;
      float sq = 0.0f;
      for (int d = 0; d < D; d++) sq += qs[d] * qs[d];
      float inv = rsqrtf(sq / (float)D + eps);
      for (int j = 0; j < half; j++) {
        float x0 = qs[j] * inv * q_norm_w[j];
        float x1 = qs[j + half] * inv * q_norm_w[j + half];
        double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
        float cs = (float)cos(ang), sn = (float)sin(ang);
        qo[j] = x0 * cs - x1 * sn;
        qo[j + half] = x1 * cs + x0 * sn;
      }
    } else {
      int kidx = idx - total_q;
      int pos = kidx / Hkv, h = kidx % Hkv;
      const float *ks = k_in + ((long)pos * Hkv + h) * D;
      const float *vs = v_in + ((long)pos * Hkv + h) * D;
      float *ko = k_out + ((long)h * L + pos) * D;
      float *vo = v_out + ((long)h * L + pos) * D;
      float sk = 0.0f;
      for (int d = 0; d < D; d++) sk += ks[d] * ks[d];
      float inv = rsqrtf(sk / (float)D + eps);
      for (int j = 0; j < half; j++) {
        float x0 = ks[j] * inv * k_norm_w[j];
        float x1 = ks[j + half] * inv * k_norm_w[j + half];
        double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
        float cs = (float)cos(ang), sn = (float)sin(ang);
        ko[j] = x0 * cs - x1 * sn;
        ko[j + half] = x1 * cs + x0 * sn;
        vo[j] = vs[j];
        vo[j + half] = vs[j + half];
      }
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(q_out);
  ec_hal_mark_host_dirty(k_out);
  ec_hal_mark_host_dirty(v_out);
}

static inline void ec_port_k_qwen3_gqa_attn(
    cudaStream_t s, const float *Q, const float *K, const float *V,
    const uint8_t *mask, uint16_t *O_bf16, int L, int Hq, int Hkv, int D, float scale) {
#ifdef EC_BACKEND_VULKAN
  if (ec_vk_k_qwen3_gqa_attn(Q, K, V, mask, O_bf16, L, Hq, Hkv, D, scale) == 0) return;
#endif
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(pair, L * Hq)
    int qpos = pair / Hq, hq = pair % Hq, hkv = hq / (Hq / Hkv);
    const float *qvec = Q + ((long)hq * L + qpos) * D;
    const float *kbase = K + (long)hkv * L * D;
    const float *vbase = V + (long)hkv * L * D;
    float acc[128] = {0};
    float m_max = -1e30f, l_sum = 0.0f;
    for (int kpos = 0; kpos <= qpos; kpos++) {
      if (mask[kpos] == 0 && kpos != qpos) continue;
      const float *kv = kbase + (long)kpos * D;
      float dot = 0.0f;
      for (int d = 0; d < D; d++) dot += qvec[d] * kv[d];
      dot *= scale;
      float nm = fmaxf(m_max, dot);
      float al = expf(m_max - nm), p = expf(dot - nm);
      l_sum = l_sum * al + p; m_max = nm;
      const float *vv = vbase + (long)kpos * D;
      for (int d = 0; d < D; d++) acc[d] = acc[d] * al + p * vv[d];
    }
    float inv = 1.0f / fmaxf(l_sum, 1e-20f);
    uint16_t *out = O_bf16 + ((long)qpos * Hq + hq) * D;
    for (int d = 0; d < D; d++) out[d] = ecp_f32_to_bf16(acc[d] * inv);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(O_bf16);
}

static inline void ec_port_k_flux2_pack_qkv_rope_bf16(
    cudaStream_t s, const float *qkv, int row_stride,
    const float *q_norm_w, const float *k_norm_w,
    const float *rope_cos, const float *rope_sin,
    uint16_t *Q_out, uint16_t *K_out, uint16_t *V_out,
    int n_tok, int tok_off, int n_pad, int H, int D, float eps) {
  ec_hal_sync_all_for_cpu(s);
  const int E = H * D;
  EC_PAR_FOR_BEGIN(pair, (long)n_tok * H)
    int h = (int)(pair % H), t = (int)(pair / H);
    const float *base = qkv + (long)t * row_stride;
    const float *qs = base + h * D, *ks = base + E + h * D, *vs = base + 2 * E + h * D;
    float sq = 0.0f, sk = 0.0f;
    for (int d = 0; d < D; d++) { sq += qs[d] * qs[d]; sk += ks[d] * ks[d]; }
    float inv_q = rsqrtf(sq / (float)D + eps), inv_k = rsqrtf(sk / (float)D + eps);
    int gtok = tok_off + t;
    const float *rc = rope_cos + (long)gtok * (D >> 1);
    const float *rs = rope_sin + (long)gtok * (D >> 1);
    long out_base = ((long)h * n_pad + gtok) * D;
    uint16_t *qo = Q_out + out_base, *ko = K_out + out_base, *vo = V_out + out_base;
    for (int p = 0; p < (D >> 1); p++) {
      int d0 = 2 * p, d1 = d0 + 1;
      float q0 = qs[d0] * inv_q * q_norm_w[d0], q1 = qs[d1] * inv_q * q_norm_w[d1];
      float k0 = ks[d0] * inv_k * k_norm_w[d0], k1 = ks[d1] * inv_k * k_norm_w[d1];
      float cs = rc[p], sn = rs[p];
      qo[d0] = ecp_f32_to_bf16(q0 * cs - q1 * sn);
      qo[d1] = ecp_f32_to_bf16(q0 * sn + q1 * cs);
      ko[d0] = ecp_f32_to_bf16(k0 * cs - k1 * sn);
      ko[d1] = ecp_f32_to_bf16(k0 * sn + k1 * cs);
      vo[d0] = ecp_f32_to_bf16(vs[d0]);
      vo[d1] = ecp_f32_to_bf16(vs[d1]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Q_out);
  ec_hal_mark_host_dirty(K_out);
  ec_hal_mark_host_dirty(V_out);
}

static inline void ec_port_k_flux2_single_cat_q8g64(
    cudaStream_t s, const float *attn_out, const float *lin1,
    int8_t *dst_q8, float *dst_sc, int N_tot, int E, int F) {
#ifdef EC_BACKEND_VULKAN
  if (ec_vk_k_flux2_single_cat_q8g64(attn_out, lin1, dst_q8, dst_sc, N_tot, E, F) == 0) return;
#endif
  ec_hal_sync_all_for_cpu(s);
  const int stride_out = E + F, stride_in = 3 * E + 2 * F;
  const int gpr = stride_out >> 6;
  const long total_g = (long)N_tot * gpr;
  EC_PAR_FOR_BEGIN(g, total_g)
    int t = (int)(g / gpr);
    int c0 = (int)(g - (long)t * gpr) * 64;
    float vf[64], amax = 0.0f;
    for (int i = 0; i < 64; i++) {
      int c = c0 + i;
      float v;
      if (c < E) v = attn_out[(long)t * E + c];
      else {
        int fc = c - E;
        const float *row = lin1 + (long)t * stride_in + 3 * E;
        v = ecp_silu(row[fc]) * row[F + fc];
      }
      v = ecp_bf16_to_f32(ecp_f32_to_bf16(v));
      vf[i] = v;
      if (fabsf(v) > amax) amax = fabsf(v);
    }
    float sc = amax / 127.0f;
    float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    dst_sc[g] = sc;
    int8_t *oq = dst_q8 + g * 64;
    for (int i = 0; i < 64; i++) {
      long q = lrintf(vf[i] * inv);
      if (q < -127) q = -127;
      if (q > 127) q = 127;
      oq[i] = (int8_t)q;
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(dst_q8);
  ec_hal_mark_host_dirty(dst_sc);
}

// --- 3. ACE-Step 1.5 Per-Head RoPE & GQA ---
static inline void ec_port_k_as_qk_norm_rope_bf16(
    cudaStream_t s, const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    uint16_t *q_out, uint16_t *k_out, uint16_t *v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float theta, float eps, int apply_rope) {
  ec_hal_sync_all_for_cpu(s);
  const int total_q = q_in ? (Lq * Hq) : 0, total_kv = k_in ? (Lkv * Hkv) : 0, half = D >> 1;
  EC_PAR_FOR_BEGIN(idx, total_q + total_kv)
    if (idx < total_q) {
      int pos = idx / Hq, h = idx % Hq;
      const float *qs = q_in + ((long)pos * Hq + h) * D;
      uint16_t *qo = q_out + ((long)h * Lq + pos) * D;
      float sq = 0.0f;
      for (int d = 0; d < D; d++) sq += qs[d] * qs[d];
      float inv = rsqrtf(sq / (float)D + eps);
      for (int j = 0; j < half; j++) {
        float x0 = qs[j] * inv * q_norm_w[j], x1 = qs[j + half] * inv * q_norm_w[j + half];
        if (apply_rope) {
          double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
          float cs = (float)cos(ang), sn = (float)sin(ang);
          qo[j] = ecp_f32_to_bf16(x0 * cs - x1 * sn);
          qo[j + half] = ecp_f32_to_bf16(x1 * cs + x0 * sn);
        } else {
          qo[j] = ecp_f32_to_bf16(x0);
          qo[j + half] = ecp_f32_to_bf16(x1);
        }
      }
    } else {
      int kidx = idx - total_q, pos = kidx / Hkv, h = kidx % Hkv;
      const float *ks = k_in + ((long)pos * Hkv + h) * D, *vs = v_in + ((long)pos * Hkv + h) * D;
      uint16_t *ko = k_out + ((long)h * Lkv + pos) * D, *vo = v_out + ((long)h * Lkv + pos) * D;
      float sk = 0.0f;
      for (int d = 0; d < D; d++) sk += ks[d] * ks[d];
      float inv = rsqrtf(sk / (float)D + eps);
      for (int j = 0; j < half; j++) {
        float x0 = ks[j] * inv * k_norm_w[j], x1 = ks[j + half] * inv * k_norm_w[j + half];
        if (apply_rope) {
          double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
          float cs = (float)cos(ang), sn = (float)sin(ang);
          ko[j] = ecp_f32_to_bf16(x0 * cs - x1 * sn);
          ko[j + half] = ecp_f32_to_bf16(x1 * cs + x0 * sn);
        } else {
          ko[j] = ecp_f32_to_bf16(x0);
          ko[j + half] = ecp_f32_to_bf16(x1);
        }
        vo[j] = ecp_f32_to_bf16(vs[j]);
        vo[j + half] = ecp_f32_to_bf16(vs[j + half]);
      }
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(q_out);
  ec_hal_mark_host_dirty(k_out);
  ec_hal_mark_host_dirty(v_out);
}

static inline void ec_port_k_as_qk_norm_rope(
    cudaStream_t s, const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_out, float *k_out, float *v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float theta, float eps, int apply_rope) {
  ec_hal_sync_all_for_cpu(s);
  const int total_q = q_in ? (Lq * Hq) : 0, total_kv = k_in ? (Lkv * Hkv) : 0, half = D >> 1;
  EC_PAR_FOR_BEGIN(idx, total_q + total_kv)
    if (idx < total_q) {
      int pos = idx / Hq, h = idx % Hq;
      const float *qs = q_in + ((long)pos * Hq + h) * D;
      float *qo = q_out + ((long)h * Lq + pos) * D;
      float sq = 0.0f;
      for (int d = 0; d < D; d++) sq += qs[d] * qs[d];
      float inv = rsqrtf(sq / (float)D + eps);
      for (int j = 0; j < half; j++) {
        float x0 = qs[j] * inv * q_norm_w[j], x1 = qs[j + half] * inv * q_norm_w[j + half];
        if (apply_rope) {
          double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
          float cs = (float)cos(ang), sn = (float)sin(ang);
          qo[j] = x0 * cs - x1 * sn; qo[j + half] = x1 * cs + x0 * sn;
        } else {
          qo[j] = x0; qo[j + half] = x1;
        }
      }
    } else {
      int kidx = idx - total_q, pos = kidx / Hkv, h = kidx % Hkv;
      const float *ks = k_in + ((long)pos * Hkv + h) * D, *vs = v_in + ((long)pos * Hkv + h) * D;
      float *ko = k_out + ((long)h * Lkv + pos) * D, *vo = v_out + ((long)h * Lkv + pos) * D;
      float sk = 0.0f;
      for (int d = 0; d < D; d++) sk += ks[d] * ks[d];
      float inv = rsqrtf(sk / (float)D + eps);
      for (int j = 0; j < half; j++) {
        float x0 = ks[j] * inv * k_norm_w[j], x1 = ks[j + half] * inv * k_norm_w[j + half];
        if (apply_rope) {
          double ang = (double)pos / pow((double)theta, (double)(2 * j) / (double)D);
          float cs = (float)cos(ang), sn = (float)sin(ang);
          ko[j] = x0 * cs - x1 * sn; ko[j + half] = x1 * cs + x0 * sn;
        } else {
          ko[j] = x0; ko[j + half] = x1;
        }
        vo[j] = vs[j]; vo[j + half] = vs[j + half];
      }
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(q_out);
  ec_hal_mark_host_dirty(k_out);
  ec_hal_mark_host_dirty(v_out);
}

static inline void ec_port_k_as_gqa_attn(
    cudaStream_t s, const float *Q, const float *K, const float *V,
    uint16_t *O_bf16, int Lq, int Lkv, int Hq, int Hkv, int D, float scale, int mode, int window) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(pair, Lq * Hq)
    int qpos = pair / Hq, hq = pair % Hq, hkv = hq / (Hq / Hkv);
    const float *qvec = Q + ((long)hq * Lq + qpos) * D;
    const float *kbase = K + (long)hkv * Lkv * D, *vbase = V + (long)hkv * Lkv * D;
    int k_start = 0, k_end = Lkv - 1;
    if (mode == 0) k_end = qpos < Lkv ? qpos : (Lkv - 1);
    else if (mode == 2) {
      k_start = qpos - window; if (k_start < 0) k_start = 0;
      k_end = qpos + window;   if (k_end >= Lkv) k_end = Lkv - 1;
    }
    float acc[128] = {0};
    float m_max = -1e30f, l_sum = 0.0f;
    for (int kpos = k_start; kpos <= k_end; kpos++) {
      const float *kv = kbase + (long)kpos * D;
      float dot = 0.0f;
      for (int d = 0; d < D; d++) dot += qvec[d] * kv[d];
      dot *= scale;
      float nm = fmaxf(m_max, dot), al = expf(m_max - nm), p = expf(dot - nm);
      l_sum = l_sum * al + p; m_max = nm;
      const float *vv = vbase + (long)kpos * D;
      for (int d = 0; d < D; d++) acc[d] = acc[d] * al + p * vv[d];
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t *out = O_bf16 + ((long)qpos * Hq + hq) * D;
    for (int d = 0; d < D; d++) out[d] = ecp_f32_to_bf16(acc[d] * inv);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(O_bf16);
}

static inline void ec_port_k_as_apg_step(
    cudaStream_t s, float *v_cond, const float *v_uncond,
    float *mom_buf, int T, float cfg_scale, float momentum, float norm_thresh, float eta) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(c, 64)
    double s_d2 = 0.0, s_vc2 = 0.0, s_dot = 0.0;
    for (int t = 0; t < T; t++) {
      long idx = (long)t * 64 + c;
      double vc = (double)v_cond[idx];
      double vu = (double)v_uncond[idx];
      double m = (vc - vu) + (double)momentum * (double)mom_buf[idx];
      mom_buf[idx] = (float)m;
      s_d2  += m * m;
      s_vc2 += vc * vc;
      s_dot += m * vc;
    }
    double dnorm = sqrt(s_d2 + 1e-12);
    double dscale = (norm_thresh > 0.0f && dnorm > (double)norm_thresh) ? ((double)norm_thresh / dnorm) : 1.0;
    double vc_norm2 = s_vc2 + 1e-12;
    double proj_coeff = (s_dot * dscale) / vc_norm2;
    double w = (double)(cfg_scale - 1.0f);
    double eta_m1 = (double)eta - 1.0;
    for (int t = 0; t < T; t++) {
      long idx = (long)t * 64 + c;
      double vc = (double)v_cond[idx];
      double d_scaled = (double)mom_buf[idx] * dscale;
      double upd = d_scaled + eta_m1 * proj_coeff * vc;
      v_cond[idx] = (float)(vc + w * upd);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(v_cond);
  ec_hal_mark_host_dirty(mom_buf);
}

// --- 4. TRELLIS.2 Per-Head 3D RoPE, Sparse Hash & Cross-Norm ---
static inline void ec_port_k_ss_self_qkv_rope(
    cudaStream_t s, const float *qkv, const float *q_gamma, const float *k_gamma,
    uint16_t *Q, uint16_t *K, uint16_t *V, int N, int H, int res) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, N * H)
    int tok = idx / H, h = idx % H;
    const float *base = qkv + (long)tok * (3 * H * 128);
    const float *qs = base + (0 * H + h) * 128, *ks = base + (1 * H + h) * 128, *vs = base + (2 * H + h) * 128;
    const float *qg = q_gamma + (long)h * 128, *kg = k_gamma + (long)h * 128;
    uint16_t *qo = Q + ((long)h * N + tok) * 128, *ko = K + ((long)h * N + tok) * 128, *vo = V + ((long)h * N + tok) * 128;
    float sq = 0.0f, sk = 0.0f;
    for (int d = 0; d < 128; d++) { sq += qs[d] * qs[d]; sk += ks[d] * ks[d]; }
    float inv_q = rsqrtf(sq / 128.0f + 1e-12f), inv_k = rsqrtf(sk / 128.0f + 1e-12f);
    int ci = tok / (res * res), cj = (tok / res) % res, ck = tok % res;
    for (int p = 0; p < 64; p++) {
      int d0 = 2 * p, d1 = d0 + 1;
      float q0 = qs[d0] * inv_q * qg[d0], q1 = qs[d1] * inv_q * qg[d1];
      float k0 = ks[d0] * inv_k * kg[d0], k1 = ks[d1] * inv_k * kg[d1];
      float cs = 1.0f, sn = 0.0f;
      if (p < 63) {
        int axis = p / 21, fi = p % 21;
        float coord = (axis == 0) ? (float)ci : ((axis == 1) ? (float)cj : (float)ck);
        double ang = (double)coord / pow(10000.0, (double)fi / 21.0);
        cs = (float)cos(ang); sn = (float)sin(ang);
      }
      qo[d0] = ecp_f32_to_bf16(q0 * cs - q1 * sn); qo[d1] = ecp_f32_to_bf16(q0 * sn + q1 * cs);
      ko[d0] = ecp_f32_to_bf16(k0 * cs - k1 * sn); ko[d1] = ecp_f32_to_bf16(k0 * sn + k1 * cs);
      vo[d0] = ecp_f32_to_bf16(vs[d0]); vo[d1] = ecp_f32_to_bf16(vs[d1]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Q);
  ec_hal_mark_host_dirty(K);
  ec_hal_mark_host_dirty(V);
}

static inline void ec_port_k_ss_cross_q_norm(
    cudaStream_t s, const float *q_in, const float *q_gamma, uint16_t *Q, int Lq, int H) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, Lq * H)
    int tok = idx / H, h = idx % H;
    const float *qs = q_in + ((long)tok * H + h) * 128, *qg = q_gamma + (long)h * 128;
    uint16_t *qo = Q + ((long)h * Lq + tok) * 128;
    float sq = 0.0f;
    for (int d = 0; d < 128; d++) sq += qs[d] * qs[d];
    float inv = rsqrtf(sq / 128.0f + 1e-12f);
    for (int d = 0; d < 128; d++) qo[d] = ecp_f32_to_bf16(qs[d] * inv * qg[d]);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Q);
}

static inline void ec_port_k_ss_cross_kv_norm(
    cudaStream_t s, const float *kv_in, const float *k_gamma, uint16_t *K, uint16_t *V, int Lkv, int H) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, Lkv * H)
    int tok = idx / H, h = idx % H;
    const float *ks = kv_in + ((long)tok * 2 * H + h) * 128;
    const float *vs = kv_in + ((long)tok * 2 * H + H + h) * 128;
    const float *kg = k_gamma + (long)h * 128;
    uint16_t *ko = K + ((long)h * Lkv + tok) * 128, *vo = V + ((long)h * Lkv + tok) * 128;
    float sk = 0.0f;
    for (int d = 0; d < 128; d++) sk += ks[d] * ks[d];
    float inv = rsqrtf(sk / 128.0f + 1e-12f);
    for (int d = 0; d < 128; d++) {
      ko[d] = ecp_f32_to_bf16(ks[d] * inv * kg[d]);
      vo[d] = ecp_f32_to_bf16(vs[d]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(K);
  ec_hal_mark_host_dirty(V);
}

static inline void ec_port_k_slat_self_qkv_rope(
    cudaStream_t s, const float *qkv, const float *q_gamma, const float *k_gamma,
    const int32_t *coords3, uint16_t *Q, uint16_t *K, uint16_t *V, int N, int H) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, (long)N * H)
    int tok = (int)(idx / H), h = (int)(idx % H);
    const float *base = qkv + (long)tok * (3 * H * 128);
    const float *qs = base + (0 * H + h) * 128, *ks = base + (1 * H + h) * 128, *vs = base + (2 * H + h) * 128;
    const float *qg = q_gamma + (long)h * 128, *kg = k_gamma + (long)h * 128;
    uint16_t *qo = Q + ((long)h * N + tok) * 128, *ko = K + ((long)h * N + tok) * 128, *vo = V + ((long)h * N + tok) * 128;
    float sq = 0.0f, sk = 0.0f;
    for (int d = 0; d < 128; d++) { sq += qs[d] * qs[d]; sk += ks[d] * ks[d]; }
    float inv_q = rsqrtf(sq / 128.0f + 1e-12f), inv_k = rsqrtf(sk / 128.0f + 1e-12f);
    int ci = coords3[tok * 3 + 0], cj = coords3[tok * 3 + 1], ck = coords3[tok * 3 + 2];
    for (int p = 0; p < 64; p++) {
      int d0 = 2 * p, d1 = d0 + 1;
      float q0 = qs[d0] * inv_q * qg[d0], q1 = qs[d1] * inv_q * qg[d1];
      float k0 = ks[d0] * inv_k * kg[d0], k1 = ks[d1] * inv_k * kg[d1];
      float cs = 1.0f, sn = 0.0f;
      if (p < 63) {
        int axis = p / 21, fi = p % 21;
        float coord = (axis == 0) ? (float)ci : ((axis == 1) ? (float)cj : (float)ck);
        double ang = (double)coord / pow(10000.0, (double)fi / 21.0);
        cs = (float)cos(ang); sn = (float)sin(ang);
      }
      qo[d0] = ecp_f32_to_bf16(q0 * cs - q1 * sn); qo[d1] = ecp_f32_to_bf16(q0 * sn + q1 * cs);
      ko[d0] = ecp_f32_to_bf16(k0 * cs - k1 * sn); ko[d1] = ecp_f32_to_bf16(k0 * sn + k1 * cs);
      vo[d0] = ecp_f32_to_bf16(vs[d0]); vo[d1] = ecp_f32_to_bf16(vs[d1]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Q);
  ec_hal_mark_host_dirty(K);
  ec_hal_mark_host_dirty(V);
}

static inline void ec_port_k_tr_sp_hash_insert(
    cudaStream_t s, const int32_t *coords3, int N,
    unsigned long long *keys, int32_t *vals, uint32_t mask) {
  ec_hal_sync_all_for_cpu(s);
  for (int i = 0; i < N; i++) {
    uint64_t k = (((uint64_t)(uint32_t)coords3[i * 3 + 0] << 20) |
                  ((uint64_t)(uint32_t)coords3[i * 3 + 1] << 10) |
                  (uint64_t)(uint32_t)coords3[i * 3 + 2]) + 1ULL;
    uint32_t slot = (uint32_t)((k * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
    while (keys[slot] != 0ULL && keys[slot] != (unsigned long long)k) {
      slot = (slot + 1u) & mask;
    }
    keys[slot] = (unsigned long long)k;
    vals[slot] = i;
  }
  ec_hal_mark_host_dirty(keys);
  ec_hal_mark_host_dirty(vals);
}

// --- 5. Wan 2.2 UMT5 Relative-Bias Attention, 3D RoPE & VAE Spatial Attention ---
static inline int ecp_t5_rel_bucket(int rel_pos) {
  int nb = 16, bucket = (rel_pos > 0) ? nb : 0;
  int a = (rel_pos < 0) ? -rel_pos : rel_pos, max_exact = 8;
  if (a < max_exact) bucket += a;
  else {
    float val = (float)max_exact + logf((float)a / (float)max_exact) / logf(128.0f / (float)max_exact) * (float)(nb - max_exact);
    int iv = (int)val; if (iv > nb - 1) iv = nb - 1;
    bucket += iv;
  }
  return bucket;
}

static inline void ec_port_k_wn_t5_attn_d64(
    cudaStream_t s, const float *Q, const float *K, const float *V,
    const float *rel_bias, uint16_t *O_bf16, int L, int H) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(pair, L * H)
    int qpos = pair / H, h = pair % H;
    const float *qv = Q + ((long)qpos * H + h) * 64;
    float acc[64] = {0};
    float m_max = -1e30f, l_sum = 0.0f;
    for (int kpos = 0; kpos < L; kpos++) {
      const float *kv = K + ((long)kpos * H + h) * 64;
      float dot = 0.0f;
      for (int d = 0; d < 64; d++) dot += qv[d] * kv[d];
      dot += rel_bias[ecp_t5_rel_bucket(kpos - qpos) * H + h];
      float nm = fmaxf(m_max, dot), al = expf(m_max - nm), p = expf(dot - nm);
      l_sum = l_sum * al + p; m_max = nm;
      const float *vv = V + ((long)kpos * H + h) * 64;
      for (int d = 0; d < 64; d++) acc[d] = acc[d] * al + p * vv[d];
    }
    float inv = 1.0f / (l_sum + 1e-12f);
    uint16_t *out = O_bf16 + ((long)qpos * H + h) * 64;
    for (int d = 0; d < 64; d++) out[d] = ecp_f32_to_bf16(acc[d] * inv);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(O_bf16);
}

static inline void ec_port_k_wn_sa_qkv_norm_rope_bf16(
    cudaStream_t s, const float *qkv, const float *nq_w, const float *nk_w,
    uint16_t *qr_b, uint16_t *kr_b, uint16_t *vr_b, int N, int F, int Hp, int Wp) {
  (void)F;
  ec_hal_sync_all_for_cpu(s);
  const int DIM = 3072;
  EC_PAR_FOR_BEGIN(tok, N)
    const float *qs = qkv + (long)tok * (3 * DIM), *ks = qs + DIM, *vs = qs + 2 * DIM;
    float sq = 0.0f, sk = 0.0f;
    for (int c = 0; c < DIM; c++) { sq += qs[c] * qs[c]; sk += ks[c] * ks[c]; }
    float inv_q = rsqrtf(sq / (float)DIM + 1e-6f), inv_k = rsqrtf(sk / (float)DIM + 1e-6f);
    int f = tok / (Hp * Wp), hp = (tok / Wp) % Hp, wp = tok % Wp;
    for (int gp = 0; gp < 1536; gp++) {
      int h = gp >> 6, p = gp & 63, d0 = 2 * p, d1 = d0 + 1;
      int c0 = h * 128 + d0, c1 = c0 + 1;
      float q0 = qs[c0] * inv_q * nq_w[c0], q1 = qs[c1] * inv_q * nq_w[c1];
      float k0 = ks[c0] * inv_k * nk_w[c0], k1 = ks[c1] * inv_k * nk_w[c1];
      double coord, denom; int fi;
      if (p < 22)      { coord = (double)f;  fi = p;      denom = 44.0; }
      else if (p < 43) { coord = (double)hp; fi = p - 22; denom = 42.0; }
      else             { coord = (double)wp; fi = p - 43; denom = 42.0; }
      double ang = coord / pow(10000.0, (double)(2 * fi) / denom);
      float cs = (float)cos(ang), sn = (float)sin(ang);
      long out_off = ((long)h * N + tok) * 128;
      qr_b[out_off + d0] = ecp_f32_to_bf16(q0 * cs - q1 * sn);
      qr_b[out_off + d1] = ecp_f32_to_bf16(q0 * sn + q1 * cs);
      kr_b[out_off + d0] = ecp_f32_to_bf16(k0 * cs - k1 * sn);
      kr_b[out_off + d1] = ecp_f32_to_bf16(k0 * sn + k1 * cs);
      vr_b[out_off + d0] = ecp_f32_to_bf16(vs[c0]);
      vr_b[out_off + d1] = ecp_f32_to_bf16(vs[c1]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(qr_b);
  ec_hal_mark_host_dirty(kr_b);
  ec_hal_mark_host_dirty(vr_b);
}

static inline void ec_port_k_wn_vae_attn_1h(
    cudaStream_t s, const float *qkv, uint16_t *out_bf16, int HW, int C) {
  ec_hal_sync_all_for_cpu(s);
  const float scale = rsqrtf((float)C);
  EC_PAR_FOR_BEGIN(qpos, HW)
    const float *qv = qkv + (long)qpos * (3 * C);
    float acc[1024] = {0};
    float m_max = -1e30f, l_sum = 0.0f;
    for (int kpos = 0; kpos < HW; kpos++) {
      const float *kv = qkv + (long)kpos * (3 * C) + C;
      float dot = 0.0f;
      for (int c = 0; c < C; c++) dot += qv[c] * kv[c];
      float sc = dot * scale;
      float nm = fmaxf(m_max, sc), al = expf(m_max - nm), p = expf(sc - nm);
      l_sum = l_sum * al + p; m_max = nm;
      const float *vv = qkv + (long)kpos * (3 * C) + 2 * C;
      for (int c = 0; c < C; c++) acc[c] = acc[c] * al + p * vv[c];
    }
    float inv = 1.0f / (l_sum + 1e-12f);
    uint16_t *out = out_bf16 + (long)qpos * C;
    for (int c = 0; c < C; c++) out[c] = ecp_f32_to_bf16(acc[c] * inv);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(out_bf16);
}

// --- 6. Z-Image-Turbo 6.15B S3-DiT Portable Helpers (Vulkan & Metal Un-Stub) ---
static inline void ec_port_k_zi_post_rmsnorm_res(
    cudaStream_t s, float *x, const float *sub_out,
    const float *norm2_w, const float *gate_v, int N, int D, float eps) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(row, N)
    const float *sr = sub_out + (long)row * D;
    float *xr = x + (long)row * D;
    float ss = 0.0f;
    for (int c = 0; c < D; c++) ss += sr[c] * sr[c];
    float inv = rsqrtf(ss / (float)D + eps);
    for (int c = 0; c < D; c++) {
      float o = sr[c] * inv * norm2_w[c];
      if (gate_v) o *= tanhf(gate_v[c]);
      xr[c] += o;
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(x);
}

static inline void ec_port_k_zi_precompute_rope_3d(
    cudaStream_t s, const float *pos3, float *cos_out, float *sin_out, int N_tot, double theta) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(tok, N_tot)
    for (int p = 0; p < 64; p++) {
      float coord; int local, axis_dim;
      if (p < 16)      { coord = pos3[tok * 3 + 0]; local = p;      axis_dim = 32; }
      else if (p < 40) { coord = pos3[tok * 3 + 1]; local = p - 16; axis_dim = 48; }
      else             { coord = pos3[tok * 3 + 2]; local = p - 40; axis_dim = 48; }
      double freq = 1.0 / pow(theta, (double)(2 * local) / (double)axis_dim);
      double ang = (double)coord * freq;
      cos_out[(long)tok * 64 + p] = (float)cos(ang);
      sin_out[(long)tok * 64 + p] = (float)sin(ang);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(cos_out);
  ec_hal_mark_host_dirty(sin_out);
}

static inline void ec_port_k_zi_pack_qkv_rope_bf16(
    cudaStream_t s, const float *qkv,
    const float *qn_w, const float *kn_w,
    const float *rc, const float *rs,
    uint16_t *Q_b, uint16_t *K_b, uint16_t *V_b,
    int N, int N_pad, int H, int D, float eps) {
  ec_port_k_flux2_pack_qkv_rope_bf16(s, qkv, 3 * H * D, qn_w, kn_w, rc, rs, Q_b, K_b, V_b, N, 0, N_pad, H, D, eps);
}

// --- 7. Idol 1M-3DGS Portable Helpers (Vulkan & Metal Un-Stub) ---
static inline void ec_port_k_id_repo_qknorm_unpack(
    cudaStream_t s, const float *qkv, const float *delta_pos,
    const float *f0, const float *f1, const float *f2,
    const float *q_gamma, const float *k_gamma,
    uint16_t *Q, uint16_t *K, uint16_t *V, int L, int L_pad) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, (long)L * 16)
    int tok = (int)(idx >> 4), h = (int)(idx & 15);
    const float *base = qkv + (long)tok * 3072;
    const float *qs = base + h * 64, *ks = base + 1024 + h * 64, *vs = base + 2048 + h * 64;
    const float *dp = delta_pos + ((long)tok * 16 + h) * 3;
    const float *qg = q_gamma + h * 64, *kg = k_gamma + h * 64;
    float rq[64], rk[64];
    float sq = 0.0f, sk = 0.0f;
    for (int lane = 0; lane < 32; lane++) {
      float ang;
      if (lane < 10)      ang = dp[0] * f0[lane] * 3.14159265358979323846f;
      else if (lane < 20) ang = dp[1] * f1[lane - 10] * 3.14159265358979323846f;
      else                ang = dp[2] * f2[lane - 20] * 3.14159265358979323846f;
      float cs = cosf(ang), sn = sinf(ang);
      int d0 = lane * 2, d1 = d0 + 1;
      rq[d0] = qs[d0] * cs - qs[d1] * sn;
      rq[d1] = qs[d0] * sn + qs[d1] * cs;
      rk[d0] = ks[d0] * cs - ks[d1] * sn;
      rk[d1] = ks[d0] * sn + ks[d1] * cs;
      sq += rq[d0] * rq[d0] + rq[d1] * rq[d1];
      sk += rk[d0] * rk[d0] + rk[d1] * rk[d1];
    }
    float inv_q = rsqrtf(sq + 1e-12f) * 8.0f;
    float inv_k = rsqrtf(sk + 1e-12f) * 8.0f;
    uint16_t *qo = Q + ((long)h * L_pad + tok) * 64;
    uint16_t *ko = K + ((long)h * L_pad + tok) * 64;
    uint16_t *vo = V + ((long)h * L_pad + tok) * 64;
    for (int d = 0; d < 64; d++) {
      qo[d] = ecp_f32_to_bf16(rq[d] * inv_q * qg[d]);
      ko[d] = ecp_f32_to_bf16(rk[d] * inv_k * kg[d]);
      vo[d] = ecp_f32_to_bf16(vs[d]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Q);
  ec_hal_mark_host_dirty(K);
  ec_hal_mark_host_dirty(V);
}

static inline void ec_port_k_id_dec_self_qkv(
    cudaStream_t s, const float *qkv, const float *q_gamma, const float *k_gamma,
    uint16_t *Q, uint16_t *K, uint16_t *V, int L, int L_pad) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, (long)L * 16)
    int tok = (int)(idx >> 4), h = (int)(idx & 15);
    const float *base = qkv + (long)tok * 3072;
    const float *qs = base + h * 64, *ks = base + 1024 + h * 64, *vs = base + 2048 + h * 64;
    const float *qg = q_gamma + h * 64, *kg = k_gamma + h * 64;
    float sq = 0.0f, sk = 0.0f;
    for (int d = 0; d < 64; d++) { sq += qs[d] * qs[d]; sk += ks[d] * ks[d]; }
    float inv_q = rsqrtf(sq + 1e-12f) * 8.0f;
    float inv_k = rsqrtf(sk + 1e-12f) * 8.0f;
    uint16_t *qo = Q + ((long)h * L_pad + tok) * 64;
    uint16_t *ko = K + ((long)h * L_pad + tok) * 64;
    uint16_t *vo = V + ((long)h * L_pad + tok) * 64;
    for (int d = 0; d < 64; d++) {
      qo[d] = ecp_f32_to_bf16(qs[d] * inv_q * qg[d]);
      ko[d] = ecp_f32_to_bf16(ks[d] * inv_k * kg[d]);
      vo[d] = ecp_f32_to_bf16(vs[d]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Q);
  ec_hal_mark_host_dirty(K);
  ec_hal_mark_host_dirty(V);
}

static inline void ec_port_k_id_dec_cross_q(
    cudaStream_t s, const float *q_in, const float *q_gamma,
    uint16_t *Q, int L, int L_pad) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, (long)L * 16)
    int tok = (int)(idx >> 4), h = (int)(idx & 15);
    const float *qs = q_in + ((long)tok * 16 + h) * 64;
    const float *qg = q_gamma + h * 64;
    float sq = 0.0f;
    for (int d = 0; d < 64; d++) sq += qs[d] * qs[d];
    float inv_q = rsqrtf(sq + 1e-12f) * 8.0f;
    uint16_t *qo = Q + ((long)h * L_pad + tok) * 64;
    for (int d = 0; d < 64; d++) qo[d] = ecp_f32_to_bf16(qs[d] * inv_q * qg[d]);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(Q);
}

static inline void ec_port_k_id_dec_cross_kv(
    cudaStream_t s, const float *kv_in, const float *k_gamma,
    uint16_t *K, uint16_t *V, int S) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, (long)S * 16)
    int tok = (int)(idx >> 4), h = (int)(idx & 15);
    const float *ks = kv_in + (long)tok * 2048 + h * 64;
    const float *vs = kv_in + (long)tok * 2048 + 1024 + h * 64;
    const float *kg = k_gamma + h * 64;
    float sk = 0.0f;
    for (int d = 0; d < 64; d++) sk += ks[d] * ks[d];
    float inv_k = rsqrtf(sk + 1e-12f) * 8.0f;
    uint16_t *ko = K + ((long)h * S + tok) * 64;
    uint16_t *vo = V + ((long)h * S + tok) * 64;
    for (int d = 0; d < 64; d++) {
      ko[d] = ecp_f32_to_bf16(ks[d] * inv_k * kg[d]);
      vo[d] = ecp_f32_to_bf16(vs[d]);
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(K);
  ec_hal_mark_host_dirty(V);
}

// --- 8. LTX-2.3 22B Joint Audio+Video + Gemma-3-12B Portable Helpers (Vulkan & Metal Un-Stub) ---
static inline void ec_port_k_gemma3_rmsnorm(
    cudaStream_t s, const float *x, const float *w,
    float *y_f32, uint16_t *y_bf16, int rows, int cols, float eps) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(r, rows)
    const float *xr = x + (size_t)r * cols;
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) sum += xr[c] * xr[c];
    float inv = rsqrtf(sum / (float)cols + eps);
    float *yf = y_f32 ? (y_f32 + (size_t)r * cols) : NULL;
    uint16_t *yb = y_bf16 ? (y_bf16 + (size_t)r * cols) : NULL;
    for (int c = 0; c < cols; c++) {
      float v = xr[c] * inv * (1.0f + w[c]);
      if (yf) yf[c] = v;
      if (yb) yb[c] = ecp_f32_to_bf16(v);
    }
  EC_PAR_FOR_END
  if (y_f32)  ec_hal_mark_host_dirty(y_f32);
  if (y_bf16) ec_hal_mark_host_dirty(y_bf16);
}

static inline void ec_port_k_gemma3_causal_gqa(
    cudaStream_t s, const float *Q, const float *K_, const float *V,
    float *O_f32, uint16_t *O_bf16,
    int S, int HQ, int HKV, int D, float scale) {
  if (S <= 0 || HQ <= 0 || HKV <= 0 || HQ < HKV || D <= 0) return;
  ec_hal_sync_all_for_cpu(s);
  const int gqa_grp = HQ / HKV;
  EC_PAR_FOR_BEGIN(pair, (long)S * HQ)
    int q_pos = (int)(pair / HQ), h = (int)(pair % HQ);
    int hkv = h / gqa_grp;
    const float *qp = Q + ((size_t)q_pos * HQ + h) * D;
    float acc_stack[256];
    float *acc = (D <= 256) ? acc_stack : (float *)calloc((size_t)D, sizeof(float));
    if (acc) {
      if (D <= 256) { for (int d = 0; d < D; d++) acc[d] = 0.0f; }
      float m_max = -1e30f, l_sum = 0.0f;
      for (int k_pos = 0; k_pos <= q_pos; k_pos++) {
        const float *kp = K_ + ((size_t)k_pos * HKV + hkv) * D;
        float dot = 0.0f;
        for (int d = 0; d < D; d++) dot += qp[d] * kp[d];
        float score = dot * scale;
        float new_m = fmaxf(m_max, score);
        float alpha = expf(m_max - new_m);
        float p = expf(score - new_m);
        l_sum = l_sum * alpha + p;
        const float *vp = V + ((size_t)k_pos * HKV + hkv) * D;
        for (int d = 0; d < D; d++) acc[d] = acc[d] * alpha + p * vp[d];
        m_max = new_m;
      }
      float inv = 1.0f / (l_sum + 1e-12f);
      size_t off = ((size_t)q_pos * HQ + h) * D;
      for (int d = 0; d < D; d++) {
        float out = acc[d] * inv;
        if (O_f32)  O_f32[off + d] = out;
        if (O_bf16) O_bf16[off + d] = ecp_f32_to_bf16(out);
      }
      if (D > 256) free(acc);
    }
  EC_PAR_FOR_END
  if (O_f32)  ec_hal_mark_host_dirty(O_f32);
  if (O_bf16) ec_hal_mark_host_dirty(O_bf16);
}

static inline void ec_port_k_ltx_layer_tok_inv_rms(
    cudaStream_t s, const float *hs_all, float *inv_rms, int K) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(idx, (long)49 * K)
    int l = (int)(idx / K), t = (int)(idx % K);
    const float *p = hs_all + ((size_t)l * K + t) * 3840;
    float sum = 0.0f;
    for (int d = 0; d < 3840; d++) sum += p[d] * p[d];
    inv_rms[l * K + t] = rsqrtf(sum / 3840.0f + 1e-6f);
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(inv_rms);
}

static inline void ec_port_k_pixelnorm_silu_bf16(
    cudaStream_t s, const uint16_t *x, uint16_t *y, int N, int C) {
  ec_hal_sync_all_for_cpu(s);
  EC_PAR_FOR_BEGIN(r, N)
    const uint16_t *xr = x + (size_t)r * C;
    uint16_t *yr = y + (size_t)r * C;
    float sum = 0.0f;
    for (int c = 0; c < C; c++) {
      float v = ecp_bf16_to_f32(xr[c]);
      sum += v * v;
    }
    float inv = rsqrtf(sum / (float)C + 1e-8f);
    for (int c = 0; c < C; c++) {
      float v = ecp_bf16_to_f32(xr[c]) * inv;
      yr[c] = ecp_f32_to_bf16(ecp_silu(v));
    }
  EC_PAR_FOR_END
  ec_hal_mark_host_dirty(y);
}

#endif // !__CUDACC__

#ifdef __CUDACC__
  #define EC_DISPATCH_PORT(kern, grid, block, smem, stream, ...) \
    kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#else
  #define EC_DISPATCH_PORT(kern, grid, block, smem, stream, ...) \
    ec_port_##kern((stream), __VA_ARGS__)
#endif
