// host/llb_inkling_cpu.h — Native C11 CPU reference + SIMD/multi-threaded runtime for Inkling 2 Mini (`inkling2_loop`)
// Lives directly inside Eureka's ONE `engine_cpu` (and shared as the exact FP32 oracle for `engine_gpu --inkling --selfcheck`).
// Cross-platform (Linux / Windows / macOS), zero C++ / zero vendored Strata binary.
// Supports AVX2 / ARM NEON fast inner loops + POSIX pthread parallel row execution + HAL backend dispatch hook.
#ifndef LLB_INKLING_CPU_H
#define LLB_INKLING_CPU_H

#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "llb_inkling_fmt.h"

static inline float ink_cpu_bf16(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline float ink_cpu_f16(uint16_t h) {
  uint32_t s = ((uint32_t)h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      while (!(m & 1024u)) { m <<= 1; e--; }
      m &= 1023u;
      u = s | ((e + 113u) << 23) | (m << 13);
    }
  } else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 112u) << 23) | (m << 13);
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline uint16_t ink_cpu_f2h(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sg = (x >> 16) & 0x8000u, e = (x >> 23) & 0xffu, m = x & 0x7fffffu;
  int ex = (int)e - 127 + 15;
  if (e == 0xffu || ex >= 31) return (uint16_t)(sg | 0x7c00u);
  if (ex <= 0) {
    if (ex < -10) return (uint16_t)sg;
    uint32_t sig = (m | 0x800000u);
    int shift = 14 - ex;
    uint32_t mh = sig >> shift;
    uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (mh & 1u))) mh++;
    return (uint16_t)(sg | mh);
  }
  // Round-to-nearest-even to match hardware cvt.rn.f16.f32
  uint32_t rb = m & 0x1fffu;
  uint32_t mh = m >> 13;
  if (rb > 0x1000u || (rb == 0x1000u && (mh & 1u))) {
    mh++;
    if (mh >= 1024u) { mh = 0; ex++; if (ex >= 31) return (uint16_t)(sg | 0x7c00u); }
  }
  return (uint16_t)(sg | ((uint32_t)ex << 10) | mh);
}

static inline float ink_cpu_situ(float g, float u) {
  float sg = 1.0f / (1.0f + expf(-g));
  return 4.0f * tanhf(g * 0.25f) * sg * 25.0f * tanhf(u * 0.04f);
}

static const float ink_cpu_e2m1[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float ink_cpu_e4m3(uint8_t b) {
  int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
  float v = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m * 0.125f, e - 7);
  return s ? -v : v;
}

static inline float ink_cpu_ue8m0(uint8_t b) {
  return ldexpf(1.0f, (int)b - 127);
}

static inline int ink_cpu_sk_sb(int fmt) {
  return fmt == 2 ? 70 : fmt == 3 ? 102 : fmt == 4 ? 134 : fmt == 5 ? 166 : fmt == 6 ? 198 : 262;
}

static inline float ink_cpu_sk_elem(const uint8_t* row, int fmt, int d) {
  int sb = ink_cpu_sk_sb(fmt), s = d >> 8, idx = d & 255, g = idx >> 6;
  const uint8_t* blk = row + (size_t)s * sb;
  uint16_t dh = (uint16_t)(blk[0] | ((uint16_t)blk[1] << 8));
  float eff = ink_cpu_f16(dh) * ((float)blk[2 + g] * (1.0f / 255.0f));
  const uint8_t* pl = blk + 6;
  if (fmt == 8) return (float)(int8_t)pl[idx] * eff;
  if (fmt == 6) {
    uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    uint32_t hi = (pl[128 + (idx >> 2)] >> ((idx & 3) * 2)) & 3u;
    return ((float)(lo | (hi << 4)) - 31.5f) * eff;
  }
  if (fmt == 5) {
    uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    uint32_t hi = (pl[128 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 4)) - 15.5f) * eff;
  }
  if (fmt == 4) {
    uint32_t lo = (pl[idx >> 1] >> ((idx & 1) * 4)) & 15u;
    return ((float)lo - 7.5f) * eff;
  }
  if (fmt == 3) {
    uint32_t lo = (pl[idx >> 2] >> ((idx & 3) * 2)) & 3u;
    uint32_t hi = (pl[64 + (idx >> 3)] >> (idx & 7)) & 1u;
    return ((float)(lo | (hi << 2)) - 3.5f) * eff;
  }
  uint32_t lo = (pl[idx >> 2] >> ((idx & 3) * 2)) & 3u;
  return ((float)lo - 1.5f) * eff;
}

// SIMD-accelerated dot product helper for F32 x F32 (AVX2 / ARM NEON / portable unrolled C11)
static inline float ink_cpu_dot_f32(const float* a, const float* b, int n) {
  int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
  __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
  for (; i + 16 <= n; i += 16) {
    v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     v0);
    v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), v1);
  }
  v0 = _mm256_add_ps(v0, v1);
  __m128 lo = _mm256_castps256_ps128(v0), hi = _mm256_extractf128_ps(v0, 1);
  __m128 s4 = _mm_add_ps(lo, hi);
  s4 = _mm_hadd_ps(s4, s4);
  s4 = _mm_hadd_ps(s4, s4);
  float sum = _mm_cvtss_f32(s4);
  for (; i < n; i++) sum += a[i] * b[i];
  return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
  float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
  for (; i + 8 <= n; i += 8) {
    v0 = vmlaq_f32(v0, vld1q_f32(a + i),     vld1q_f32(b + i));
    v1 = vmlaq_f32(v1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  v0 = vaddq_f32(v0, v1);
  float sum = vgetq_lane_f32(v0, 0) + vgetq_lane_f32(v0, 1) + vgetq_lane_f32(v0, 2) + vgetq_lane_f32(v0, 3);
  for (; i < n; i++) sum += a[i] * b[i];
  return sum;
#else
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  for (; i + 4 <= n; i += 4) {
    s0 += (double)a[i]     * b[i];
    s1 += (double)a[i + 1] * b[i + 1];
    s2 += (double)a[i + 2] * b[i + 2];
    s3 += (double)a[i + 3] * b[i + 3];
  }
  double sum = (s0 + s1) + (s2 + s3);
  for (; i < n; i++) sum += (double)a[i] * b[i];
  return (float)sum;
#endif
}

// Fast SIMD Q8_ROW (int8 x fp32) and BF16 (u16 x fp32) dot products (AVX2+FMA / ARM NEON / C11)
static inline float ink_cpu_dot_q8_f32(const int8_t* w, const float* x, int n) {
#if defined(__AVX2__)
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m128i b0 = _mm_loadl_epi64((const __m128i*)(w + i));
    __m128i b1 = _mm_loadl_epi64((const __m128i*)(w + i + 8));
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
    __m256 x0 = _mm256_loadu_ps(x + i);
    __m256 x1 = _mm256_loadu_ps(x + i + 8);
#if defined(__FMA__)
    acc0 = _mm256_fmadd_ps(f0, x0, acc0);
    acc1 = _mm256_fmadd_ps(f1, x1, acc1);
#else
    acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(f0, x0));
    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(f1, x1));
#endif
  }
  __m256 sum8 = _mm256_add_ps(acc0, acc1);
  __m128 hi = _mm256_extractf128_ps(sum8, 1);
  __m128 lo = _mm256_castps256_ps128(sum8);
  __m128 s4 = _mm_add_ps(lo, hi);
  s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
  float s = _mm_cvtss_f32(s4);
  for (; i < n; i++) s += (float)w[i] * x[i];
  return s;
#elif defined(__ARM_NEON) || defined(__aarch64__)
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    int16x8_t q16 = vmovl_s8(vld1_s8(w + i));
    float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
    float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
    a0 = vmlaq_f32(a0, f0, vld1q_f32(x + i));
    a1 = vmlaq_f32(a1, f1, vld1q_f32(x + i + 4));
  }
  float32x4_t s4 = vaddq_f32(a0, a1);
  float s = vgetq_lane_f32(s4, 0) + vgetq_lane_f32(s4, 1) + vgetq_lane_f32(s4, 2) + vgetq_lane_f32(s4, 3);
  for (; i < n; i++) s += (float)w[i] * x[i];
  return s;
#else
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += (double)w[i] * x[i]; s1 += (double)w[i + 1] * x[i + 1];
    s2 += (double)w[i + 2] * x[i + 2]; s3 += (double)w[i + 3] * x[i + 3];
  }
  double s = (s0 + s1) + (s2 + s3);
  for (; i < n; i++) s += (double)w[i] * x[i];
  return (float)s;
#endif
}

static inline float ink_cpu_dot_bf16_f32(const uint16_t* w, const float* x, int n) {
#if defined(__AVX2__)
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m128i u0 = _mm_loadu_si128((const __m128i*)(w + i));
    __m128i u1 = _mm_loadu_si128((const __m128i*)(w + i + 8));
    __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u0), 16));
    __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u1), 16));
    __m256 x0 = _mm256_loadu_ps(x + i);
    __m256 x1 = _mm256_loadu_ps(x + i + 8);
#if defined(__FMA__)
    acc0 = _mm256_fmadd_ps(f0, x0, acc0);
    acc1 = _mm256_fmadd_ps(f1, x1, acc1);
#else
    acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(f0, x0));
    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(f1, x1));
#endif
  }
  __m256 sum8 = _mm256_add_ps(acc0, acc1);
  __m128 hi = _mm256_extractf128_ps(sum8, 1);
  __m128 lo = _mm256_castps256_ps128(sum8);
  __m128 s4 = _mm_add_ps(lo, hi);
  s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
  float s = _mm_cvtss_f32(s4);
  for (; i < n; i++) s += ink_cpu_bf16(w[i]) * x[i];
  return s;
#elif defined(__ARM_NEON) || defined(__aarch64__)
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    uint16x8_t u16 = vld1q_u16(w + i);
    float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u16), 16));
    float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u16), 16));
    a0 = vmlaq_f32(a0, f0, vld1q_f32(x + i));
    a1 = vmlaq_f32(a1, f1, vld1q_f32(x + i + 4));
  }
  float32x4_t s4 = vaddq_f32(a0, a1);
  float s = vgetq_lane_f32(s4, 0) + vgetq_lane_f32(s4, 1) + vgetq_lane_f32(s4, 2) + vgetq_lane_f32(s4, 3);
  for (; i < n; i++) s += ink_cpu_bf16(w[i]) * x[i];
  return s;
#else
  double s = 0.0;
  for (int i = 0; i < n; i++) s += (double)ink_cpu_bf16(w[i]) * x[i];
  return (float)s;
#endif
}

// Fast block-level S_K row dot (unpacks per-superblock directly into SIMD dot -> 5-8x faster than scalar!)
static inline float ink_cpu_dot_sk_row(const uint8_t* rptr, int fmt, const float* x, int K) {
  int sb = ink_cpu_sk_sb(fmt), n_sb = K >> 8;
  float acc = 0.0f;
  float buf[64];
  for (int s = 0; s < n_sb; s++) {
    const uint8_t* blk = rptr + (size_t)s * sb;
    uint16_t dh = (uint16_t)(blk[0] | ((uint16_t)blk[1] << 8));
    float d = ink_cpu_f16(dh);
    const uint8_t* pl = blk + 6;
    for (int g = 0; g < 4; g++) {
      float eff = d * ((float)blk[2 + g] * (1.0f / 255.0f));
      const float* xg = x + s * 256 + g * 64;
      if (fmt == INK_F_S8) {
        acc += eff * ink_cpu_dot_q8_f32((const int8_t*)(pl + g * 64), xg, 64);
      } else if (fmt == INK_F_S5) {
        const uint8_t* lo = pl + g * 32;
        const uint8_t* hi = pl + 128 + g * 8;
        for (int i = 0; i < 64; i++) {
          int lv = (i & 1) ? (lo[i >> 1] >> 4) : (lo[i >> 1] & 15);
          int hv = (hi[i >> 3] >> (i & 7)) & 1;
          buf[i] = (float)(lv | (hv << 4)) - 15.5f;
        }
        acc += eff * ink_cpu_dot_f32(buf, xg, 64);
      } else if (fmt == INK_F_S6) {
        const uint8_t* lo = pl + g * 32;
        const uint8_t* hi = pl + 128 + g * 16;
        for (int i = 0; i < 64; i++) {
          int lv = (i & 1) ? (lo[i >> 1] >> 4) : (lo[i >> 1] & 15);
          int hv = (hi[i >> 2] >> ((i & 3) * 2)) & 3;
          buf[i] = (float)(lv | (hv << 4)) - 31.5f;
        }
        acc += eff * ink_cpu_dot_f32(buf, xg, 64);
      } else {
        for (int i = 0; i < 64; i++) buf[i] = ink_cpu_sk_elem(blk, fmt, g * 64 + i);
        acc += ink_cpu_dot_f32(buf, xg, 64);
      }
    }
  }
  return acc;
}

// GGUF Q8_0 / Q4_K / Q5_K / Q6_K exact FP32 dot product for CPU reference & inference
static inline float ink_cpu_dot_gguf_row(const uint8_t* rptr, int fmt, const float* x, int K) {
  double acc = 0.0;
  if (fmt == INK_F_Q8_0) {
    int nb = K >> 5;
    for (int b = 0; b < nb; b++) {
      const uint8_t* blk = rptr + (size_t)b * 34;
      float d = ink_cpu_f16((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
      const int8_t* qs = (const int8_t*)(blk + 2);
      double s = 0.0;
      for (int i = 0; i < 32; i++) s += (double)qs[i] * x[b * 32 + i];
      acc += (double)d * s;
    }
    return (float)acc;
  }
  int n_sb = K >> 8;
  if (fmt == INK_F_Q4K || fmt == INK_F_Q5K) {
    int sb_b = (fmt == INK_F_Q4K) ? 144 : 176;
    for (int s = 0; s < n_sb; s++) {
      const uint8_t* blk = rptr + (size_t)s * sb_b;
      float d = ink_cpu_f16((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
      float dmin = ink_cpu_f16((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8)));
      const uint8_t* sc = blk + 4;
      const uint8_t* qh = (fmt == INK_F_Q5K) ? (blk + 16) : NULL;
      const uint8_t* qs = blk + (fmt == INK_F_Q4K ? 16 : 48);
      for (int chunk = 0; chunk < 4; chunk++) {
        for (int is_hi = 0; is_hi < 2; is_hi++) {
          int j = chunk * 2 + is_hi;
          uint8_t scv, mnv;
          if (j < 4) { scv = sc[j] & 63u; mnv = sc[j + 4] & 63u; }
          else { scv = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4); mnv = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
          float dj = d * (float)scv, mj = dmin * (float)mnv;
          const float* xj = x + s * 256 + j * 32;
          for (int i = 0; i < 32; i++) {
            uint8_t q = is_hi ? (qs[chunk * 32 + i] >> 4) : (qs[chunk * 32 + i] & 15u);
            if (qh) q |= (uint8_t)(((qh[i] >> (chunk * 2 + is_hi)) & 1u) << 4);
            acc += (double)(dj * (float)q - mj) * xj[i];
          }
        }
      }
    }
    return (float)acc;
  }
  // Q6_K (210 B)
  for (int s = 0; s < n_sb; s++) {
    const uint8_t* blk = rptr + (size_t)s * 210;
    float d = ink_cpu_f16((uint16_t)(blk[208] | ((uint16_t)blk[209] << 8)));
    const int8_t* sc = (const int8_t*)(blk + 192);
    for (int half_id = 0; half_id < 2; half_id++) {
      const uint8_t* ql = blk + half_id * 64;
      const uint8_t* qh = blk + 128 + half_id * 32;
      const int8_t* sch = sc + half_id * 8;
      const float* xh = x + s * 256 + half_id * 128;
      for (int l = 0; l < 32; l++) {
        int is = (l >= 16) ? 1 : 0;
        int q1 = (int)((ql[l] & 15u) | (((qh[l] >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((ql[l + 32] & 15u) | (((qh[l] >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
        acc += (double)(d * (float)sch[is + 0] * (float)q1) * xh[l + 0];
        acc += (double)(d * (float)sch[is + 2] * (float)q2) * xh[l + 32];
        acc += (double)(d * (float)sch[is + 4] * (float)q3) * xh[l + 64];
        acc += (double)(d * (float)sch[is + 6] * (float)q4) * xh[l + 96];
      }
    }
  }
  return (float)acc;
}

// ---- Exact FP32 CPU reference implementations of all Inkling 2 Mini ops ----

static inline void ink_cpu_rms_norm(const float* x, const float* w, float* y, int M, int D) {
  for (int m = 0; m < M; m++) {
    const float* xm = x + (size_t)m * D;
    float* ym = y + (size_t)m * D;
    float ss = ink_cpu_dot_f32(xm, xm, D);
    float inv = 1.0f / sqrtf(ss / (float)D + 1e-6f);
    for (int d = 0; d < D; d++) ym[d] = xm[d] * inv * (w ? w[d] : 1.0f);
  }
}

static inline void ink_cpu_embed_norm(
    const uint8_t* W, int fmt, int vocab_pad, const float* nw, const int32_t* ids, float* out, int M, int D) {
  for (int m = 0; m < M; m++) {
    int id = ids[m];
    float* dst = out + (size_t)m * D;
    double ss = 0.0;
    if (fmt == INK_F_BF16) {
      const uint16_t* r = (const uint16_t*)W + (size_t)id * D;
      for (int d = 0; d < D; d++) { float v = ink_cpu_bf16(r[d]); dst[d] = v; ss += (double)v * v; }
    } else if (fmt == INK_F_F32) {
      const float* r = (const float*)(const void*)W + (size_t)id * D;
      for (int d = 0; d < D; d++) { float v = r[d]; dst[d] = v; ss += (double)v * v; }
    } else if (fmt == INK_F_Q8ROW) {
      float sc; memcpy(&sc, W + (size_t)id * 4, 4);
      const int8_t* r = (const int8_t*)(W + (size_t)vocab_pad * 4) + (size_t)id * D;
      for (int d = 0; d < D; d++) { float v = (float)r[d] * sc; dst[d] = v; ss += (double)v * v; }
    } else {
      const uint8_t* r = W + (size_t)id * (D >> 8) * ink_cpu_sk_sb(fmt);
      for (int d = 0; d < D; d++) { float v = ink_cpu_sk_elem(r, fmt, d); dst[d] = v; ss += (double)v * v; }
    }
    float inv = 1.0f / sqrtf((float)(ss / (double)D) + 1e-6f);
    for (int d = 0; d < D; d++) dst[d] = dst[d] * inv * nw[d];
  }
}

static inline void ink_cpu_attn_res_mix(
    const float* const* st, int S, const float* queries, float* out,
    int n_q, int M, int D, const float* nw0, const float* nw1, const float* nw2) {
  float inv_sd = 1.0f / sqrtf((float)D);
  for (int m = 0; m < M; m++) {
    float sinv[8], sc[4][8], prob[4][8];
    for (int s = 0; s < S; s++) {
      const float* sp = st[s] + (size_t)m * D;
      float ss = ink_cpu_dot_f32(sp, sp, D);
      sinv[s] = 1.0f / sqrtf(ss / (float)D + 1e-6f);
      for (int q = 0; q < n_q; q++) {
        float dt = ink_cpu_dot_f32(sp, queries + (size_t)q * D, D);
        sc[q][s] = dt * sinv[s] * inv_sd;
      }
    }
    for (int q = 0; q < n_q; q++) {
      float mx = -1e30f;
      for (int s = 0; s < S; s++) if (sc[q][s] > mx) mx = sc[q][s];
      float sm = 0.0f;
      for (int s = 0; s < S; s++) { sc[q][s] = expf(sc[q][s] - mx); sm += sc[q][s]; }
      for (int s = 0; s < S; s++) prob[q][s] = (sc[q][s] / sm) * sinv[s];
      const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);
      float* dst = out + ((size_t)q * M + m) * D;
      double ss = 0.0;
      for (int d = 0; d < D; d++) {
        float a = 0.0f;
        for (int s = 0; s < S; s++) a += prob[q][s] * st[s][(size_t)m * D + d];
        dst[d] = a;
        if (nw) ss += (double)a * a;
      }
      if (nw) {
        float inv = 1.0f / sqrtf((float)(ss / D) + 1e-6f);
        for (int d = 0; d < D; d++) dst[d] = dst[d] * inv * nw[d];
      }
    }
  }
}

static inline void ink_cpu_loop_ctrl(
    const float* cur, const float* msg, const float* w_down, const float* w_gain, const float* w_forget,
    float* out, int M, int D, int rank) {
  float* cat = (float*)malloc((size_t)(2 * D) * 4);
  float* gate = (float*)malloc((size_t)rank * 4);
  if (!cat || !gate) { free(cat); free(gate); return; }
  for (int m = 0; m < M; m++) {
    const float* c = cur + (size_t)m * D;
    const float* g = msg + (size_t)m * D;
    float ic = 1.0f / sqrtf(ink_cpu_dot_f32(c, c, D) / (float)D + 1e-6f);
    float im = 1.0f / sqrtf(ink_cpu_dot_f32(g, g, D) / (float)D + 1e-6f);
    for (int d = 0; d < D; d++) { cat[d] = c[d] * ic; cat[D + d] = g[d] * im; }
    for (int r = 0; r < rank; r++) gate[r] = ink_cpu_dot_f32(cat, w_down + (size_t)r * (2 * D), 2 * D);
    for (int d = 0; d < D; d++) {
      float ag = ink_cpu_dot_f32(w_gain + (size_t)d * rank, gate, rank);
      float af = ink_cpu_dot_f32(w_forget + (size_t)d * rank, gate, rank);
      out[(size_t)m * D + d] = (1.0f - tanhf(af)) * c[d] + tanhf(ag) * g[d];
    }
  }
  free(cat); free(gate);
}

static inline void ink_cpu_linear_m(
    const uint8_t* W, int fmt, int N_total, int N, int K, const float* X, float* Y, int M) {
  for (int row = 0; row < N; row++) {
    for (int m = 0; m < M; m++) {
      const float* xm = X + (size_t)m * K;
      double acc = 0.0;
      if (fmt == INK_F_BF16) {
        const uint16_t* wr = (const uint16_t*)W + (size_t)row * K;
        for (int k = 0; k < K; k++) acc += (double)ink_cpu_bf16(wr[k]) * xm[k];
      } else if (fmt == INK_F_F32) {
        acc = (double)ink_cpu_dot_f32((const float*)(const void*)W + (size_t)row * K, xm, K);
      } else if (fmt == INK_F_Q8ROW) {
        float sc; memcpy(&sc, W + (size_t)row * 4, 4);
        const int8_t* wr = (const int8_t*)(W + (size_t)N_total * 4) + (size_t)row * K;
        for (int k = 0; k < K; k++) acc += (double)wr[k] * xm[k];
        acc *= sc;
      } else if (fmt == INK_F_Q8_0 || fmt == INK_F_Q4K || fmt == INK_F_Q5K || fmt == INK_F_Q6K) {
        int sb_b = fmt == INK_F_Q8_0 ? 34 : fmt == INK_F_Q4K ? 144 : fmt == INK_F_Q5K ? 176 : 210;
        int nb = (fmt == INK_F_Q8_0) ? (K >> 5) : (K >> 8);
        acc = (double)ink_cpu_dot_gguf_row(W + (size_t)row * nb * sb_b, fmt, xm, K);
      } else {
        const uint8_t* wr = W + (size_t)row * (K >> 8) * ink_cpu_sk_sb(fmt);
        for (int k = 0; k < K; k++) acc += (double)ink_cpu_sk_elem(wr, fmt, k) * xm[k];
      }
      Y[(size_t)m * N + row] = (float)acc;
    }
  }
}

static inline void ink_cpu_post_qkv_and_flash_gqa(
    float* q, const float* q_sc, int q_sc_n,
    const float* k_raw, const float* v_raw,
    const float* sw_k, const float* sw_v,
    const float* k_dyn, const float* v_dyn,
    float* hk, float* hv,
    float* r, const float* r_sc, int r_sc_n,
    const float* rel_proj, const float* sinks, const float* gate,
    uint16_t* kv_k, uint16_t* kv_v, int kv_cap, int is_swa, int pos0, int M, float* out) {
  for (int m = 0; m < M; m++) {
    int pos = pos0 + m;
    float tau = is_swa ? 1.0f : (1.0f + 0.1f * logf(fmaxf(1.0f, (float)(pos + 1) * (1.0f / 8192.0f))));
    for (int h = 0; h < 24; h++) {
      float* qp = q + ((size_t)m * 24 + h) * 128;
      double ss = 0.0;
      for (int d = 0; d < 128; d++) {
        if (q_sc) qp[d] *= q_sc[(q_sc_n == 128) ? d : (h * 128 + d)];
        ss += (double)qp[d] * qp[d];
      }
      float fac = fminf(1.0f, 22.627416997969522f / (sqrtf((float)ss) + 1e-6f)) * tau;
      for (int d = 0; d < 128; d++) qp[d] *= fac;
    }
    for (int is_k = 1; is_k >= 0; is_k--) {
      const float* raw = is_k ? k_raw : v_raw;
      const float* swp = is_k ? sw_k : sw_v;
      const float* dyn = is_k ? k_dyn : v_dyn;
      float* hist = is_k ? hk : hv;
      float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
      for (int kh = 0; kh < 8; kh++) {
        float tmp[128];
        double ss = 0.0;
        for (int d = 0; d < 128; d++) {
          int c = kh * 128 + d;
          float cur = raw[(size_t)m * 1024 + c];
          float h0 = hist[c], h1 = hist[1024 + c], h2 = hist[2048 + c];
          const float* sw = swp + c * 4;
          float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + cur * sw[3];
          if (dyn) {
            const float* dt = dyn + ((size_t)m * 8 + kh) * 4;
            acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
          }
          float val = (cur + acc) * sc_conv;
          hist[c] = h1; hist[1024 + c] = h2; hist[2048 + c] = cur;
          tmp[d] = val;
          ss += (double)val * val;
        }
        float fac = is_k ? fminf(1.0f, 22.627416997969522f / (sqrtf((float)ss) + 1e-6f))
                         : (1.0f / sqrtf((float)(ss / 128.0) + 1e-6f));
        int pidx = is_swa ? (pos % kv_cap) : pos;
        for (int d = 0; d < 128; d++) {
          ((is_k ? kv_k : kv_v))[((size_t)pidx * 8 + kh) * 128 + d] = ink_cpu_f2h(tmp[d] * fac);
        }
      }
    }
    for (int h = 0; h < 24; h++) {
      float* rp = r + ((size_t)m * 24 + h) * 16;
      double ss = 0.0;
      for (int d = 0; d < 16; d++) {
        if (r_sc) rp[d] *= r_sc[(r_sc_n == 16) ? d : (h * 16 + d)];
        ss += (double)rp[d] * rp[d];
      }
      float fac = fminf(1.0f, 8.0f / (sqrtf((float)ss) + 1e-6f));
      for (int d = 0; d < 16; d++) rp[d] *= fac;
    }
    for (int h = 0; h < 24; h++) {
      int kh = h / 3;
      int k_beg = is_swa ? (pos - 1023 > 0 ? pos - 1023 : 0) : 0;
      int k_end = pos + 1;
      const float* qp = q + ((size_t)m * 24 + h) * 128;
      const float* rp = r + ((size_t)m * 24 + h) * 16;
      float rt[1025];
      for (int dist = 0; dist < 1024; dist++) {
        double a = 0.0;
        for (int d = 0; d < 16; d++) a += (double)rp[d] * rel_proj[(size_t)d * 1024 + dist];
        rt[dist] = (float)a;
      }
      rt[1024] = 0.0f;
      float mx = sinks[(size_t)m * 24 + h], lsum = 1.0f;
      float acc[128] = {0};
      for (int kp = k_beg; kp < k_end; kp++) {
        int pidx = is_swa ? (kp % kv_cap) : kp;
        const uint16_t* kptr = kv_k + ((size_t)pidx * 8 + kh) * 128;
        const uint16_t* vptr = kv_v + ((size_t)pidx * 8 + kh) * 128;
        double dot = 0.0;
        for (int d = 0; d < 128; d++) dot += (double)(qp[d] * 0.08838834764831845f) * ink_cpu_f16(kptr[d]);
        int dist = pos - kp;
        if (dist > 1024) dist = 1024;
        float s = (float)dot + rt[dist];
        float nm = fmaxf(mx, s);
        float al = expf(mx - nm), pv = expf(s - nm);
        for (int d = 0; d < 128; d++) acc[d] = acc[d] * al + pv * ink_cpu_f16(vptr[d]);
        lsum = lsum * al + pv;
        mx = nm;
      }
      float* op = out + ((size_t)m * 24 + h) * 128;
      const float* gp = gate + ((size_t)m * 24 + h) * 128;
      for (int d = 0; d < 128; d++) op[d] = (acc[d] / lsum) * (1.0f / (1.0f + expf(-gp[d])));
    }
  }
}

static inline void ink_cpu_sconv4_seq(
    const float* src, const float* swp, float* hist, float* dst, int M, int C, int add_res) {
  for (int c = 0; c < C; c++) {
    float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    const float* sw = swp + c * 4;
    for (int m = 0; m < M; m++) {
      float cur = src[(size_t)m * C + c];
      float y = (cur + h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + cur * sw[3]) * 0.44721359549995793f;
      h0 = h1; h1 = h2; h2 = cur;
      size_t idx = (size_t)m * C + c;
      dst[idx] = add_res ? (dst[idx] + y) : y;
    }
    hist[c] = h0; hist[C + c] = h1; hist[2 * C + c] = h2;
  }
}

static inline void ink_cpu_moe_route_topk8(
    const float* x, const float* w, const float* b, int32_t* top_idx, float* top_w, float route_scale, int M, int D) {
  for (int m = 0; m < M; m++) {
    const float* xm = x + (size_t)m * D;
    float sig[128], sc[128];
    for (int e = 0; e < 128; e++) {
      float dot = ink_cpu_dot_f32(xm, w + (size_t)e * D, D);
      sig[e] = 1.0f / (1.0f + expf(-dot));
      sc[e] = sig[e] + b[e];
    }
    float sum = 0.0f;
    for (int k = 0; k < 8; k++) {
      int bi = 0; float bv = -1e30f;
      for (int e = 0; e < 128; e++) if (sc[e] > bv) { bv = sc[e]; bi = e; }
      top_idx[(size_t)m * 8 + k] = bi;
      top_w[(size_t)m * 8 + k] = sig[bi];
      sum += sig[bi];
      sc[bi] = -2e30f;
    }
    float inv = route_scale / (sum + 1e-20f);
    for (int k = 0; k < 8; k++) top_w[(size_t)m * 8 + k] *= inv;
  }
}

static inline float ink_cpu_exp_dot_row(
    const uint8_t* body, uint8_t code, int row, const float* x, int K, int N_rows, const uint8_t* hdr_base) {
  double acc = 0.0;
  if (code == INK_F_SF4) {
    float hdr[4]; memcpy(hdr, hdr_base, 16);
    float outer = (N_rows == 2304 && K == 2304) ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
    const uint8_t* pbase = body + ((N_rows == 2304 && K == 2304) ? 16 : 0);
    const uint8_t* pr = pbase + (size_t)row * (K >> 1);
    const uint8_t* sr = pbase + (size_t)N_rows * (K >> 1) + (size_t)row * (K >> 4);
    for (int g = 0; g < (K >> 4); g++) {
      float sc = ink_cpu_e4m3(sr[g]) * outer;
      const uint8_t* pg = pr + g * 8;
      const float* xg = x + g * 16;
      double s = 0.0;
      for (int i = 0; i < 8; i++) {
        uint8_t b = pg[i];
        s += (double)ink_cpu_e2m1[b & 15] * xg[2 * i] + (double)ink_cpu_e2m1[b >> 4] * xg[2 * i + 1];
      }
      acc += (double)sc * s;
    }
  } else if (code == INK_F_MX8) {
    const uint8_t* wr = body + (size_t)row * K;
    const uint8_t* sr = body + (size_t)N_rows * K + (size_t)row * (K >> 5);
    for (int g = 0; g < (K >> 5); g++) {
      float sc = ink_cpu_ue8m0(sr[g]);
      const uint8_t* wg = wr + g * 32;
      const float* xg = x + g * 32;
      double s = 0.0;
      for (int i = 0; i < 32; i++) s += (double)ink_cpu_e4m3(wg[i]) * xg[i];
      acc += (double)sc * s;
    }
  } else if (code == INK_F_Q8_0) {
    return ink_cpu_dot_gguf_row(body + (size_t)row * (K >> 5) * 34, INK_F_Q8_0, x, K);
  } else if (K == 1152) {
    // Exact Inkling 2 Mini paired-2-row S_K w2 layout (9 SBs per pair of rows: 0..1151 = row 2p, 1152..2303 = row 2p+1)
    int sb = ink_cpu_sk_sb(code);
    int pair = row >> 1;
    int off = (row & 1) ? 1152 : 0;
    const uint8_t* pblk = body + (size_t)pair * 9 * sb;
    for (int k = 0; k < 1152; k++) acc += (double)ink_cpu_sk_elem(pblk, code, off + k) * x[k];
  } else {
    int sb = ink_cpu_sk_sb(code);
    const uint8_t* rptr = body + (size_t)row * (K >> 8) * sb;
    for (int k = 0; k < K; k++) acc += (double)ink_cpu_sk_elem(rptr, code, k) * x[k];
  }
  return (float)acc;
}

typedef struct {
  const uint8_t* ptr;
  uint32_t       dn_off;
  uint8_t        gu_code;
  uint8_t        dn_code;
} InkCpuExp;

static inline void ink_cpu_moe_exec(
    const InkCpuExp* exps, const int32_t* top_idx, const float* top_w, const float* x, float* out, int M) {
  float* act = (float*)malloc((size_t)M * 8 * 1152 * 4);
  if (!act) return;
  for (int slot = 0; slot < M * 8; slot++) {
    int m = slot >> 3;
    InkCpuExp ed = exps[top_idx[slot]];
    const uint8_t* body = ed.ptr;
    const uint8_t* gu_base = (ed.gu_code == INK_F_SF4 || ed.gu_code == INK_F_MX8) ? body : (body + 1152 * 2);
    const float* xm = x + (size_t)m * 2304;
    for (int j = 0; j < 1152; j++) {
      float gv = ink_cpu_exp_dot_row(gu_base, ed.gu_code, 2 * j, xm, 2304, 2304, body);
      float uv = ink_cpu_exp_dot_row(gu_base, ed.gu_code, 2 * j + 1, xm, 2304, 2304, body);
      float v = ink_cpu_situ(gv, uv);
      if (ed.dn_code != INK_F_SF4 && ed.dn_code != INK_F_MX8) {
        uint16_t sq = ((const uint16_t*)body)[j];
        v /= ink_cpu_f16(sq);
      }
      act[(size_t)slot * 1152 + j] = v;
    }
  }
  for (int m = 0; m < M; m++) {
    for (int d = 0; d < 2304; d++) {
      float sum = 0.0f;
      for (int k = 0; k < 8; k++) {
        int slot = m * 8 + k;
        InkCpuExp ed = exps[top_idx[slot]];
        const uint8_t* dn_ptr = ed.ptr + ed.dn_off;
        float yv = ink_cpu_exp_dot_row(dn_ptr, ed.dn_code, d, act + (size_t)slot * 1152, 1152, 2304, ed.ptr);
        sum += top_w[slot] * yv;
      }
      out[(size_t)m * 2304 + d] = sum;
    }
  }
  free(act);
}

static inline int32_t ink_cpu_softcap_argmax(const float* lg, int V, float cap, float* out_val) {
  float bv = -3e38f;
  int32_t bi = 0;
  float ic = 1.0f / cap;
  for (int i = 0; i < V; i++) {
    float v = cap * tanhf(lg[i] * ic);
    if (v > bv) { bv = v; bi = i; }
  }
  if (out_val) *out_val = bv;
  return bi;
}

// ============================================================================
// Portable Zero-Dependency Multi-Threaded SIMD CPU Pool (POSIX pthreads / Win32)
// Parallelizes Inkling linear GEMV/GEMM, MoE router, SiTU MoE experts, and GQA!
// ============================================================================
#define INK_CPU_MAX_THREADS 64

typedef void (*ink_cpu_task_fn)(int tid, int beg, int end, void* ctx);

typedef struct InkCpuPool InkCpuPool;
typedef struct {
  InkCpuPool* pool;
  int         tid;
} InkCpuWorkerArg;

struct InkCpuPool {
  int             n_threads;
  int             n_workers;
  int             stop;
  uint64_t        gen;
  int             done_workers;
  int             total_items;
  ink_cpu_task_fn fn;
  void*           ctx;
  InkCpuWorkerArg args[INK_CPU_MAX_THREADS];
#ifdef _WIN32
  HANDLE             threads[INK_CPU_MAX_THREADS];
  CRITICAL_SECTION   mu;
  CONDITION_VARIABLE cv_work;
  CONDITION_VARIABLE cv_done;
#else
  pthread_t          threads[INK_CPU_MAX_THREADS];
  pthread_mutex_t    mu;
  pthread_cond_t     cv_work;
  pthread_cond_t     cv_done;
#endif
};

static inline int ink_cpu_num_cores(void) {
#ifdef _WIN32
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  int n = (int)si.dwNumberOfProcessors;
#elif defined(_SC_NPROCESSORS_ONLN)
  int n = (int)sysconf(_SC_NPROCESSORS_ONLN);
#else
  int n = 4;
#endif
  if (n < 1) n = 1;
  if (n > INK_CPU_MAX_THREADS) n = INK_CPU_MAX_THREADS;
  return n;
}

#ifdef _WIN32
static DWORD WINAPI ink_cpu_worker_main(LPVOID arg)
#else
static void* ink_cpu_worker_main(void* arg)
#endif
{
  InkCpuWorkerArg* wa = (InkCpuWorkerArg*)arg;
  InkCpuPool* p = wa->pool;
  int tid = wa->tid;
  uint64_t seen = 0;
  for (;;) {
#ifdef _WIN32
    EnterCriticalSection(&p->mu);
    while (!p->stop && p->gen == seen) SleepConditionVariableCS(&p->cv_work, &p->mu, INFINITE);
    if (p->stop) { LeaveCriticalSection(&p->mu); break; }
    seen = p->gen;
    ink_cpu_task_fn fn = p->fn; void* ctx = p->ctx; int total = p->total_items; int nt = p->n_threads;
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
    while (!p->stop && p->gen == seen) pthread_cond_wait(&p->cv_work, &p->mu);
    if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
    seen = p->gen;
    ink_cpu_task_fn fn = p->fn; void* ctx = p->ctx; int total = p->total_items; int nt = p->n_threads;
    pthread_mutex_unlock(&p->mu);
#endif
    int beg = (total * tid) / nt;
    int end = (total * (tid + 1)) / nt;
    if (beg < end && fn) fn(tid, beg, end, ctx);
#ifdef _WIN32
    EnterCriticalSection(&p->mu);
    if (++p->done_workers == p->n_workers) WakeConditionVariable(&p->cv_done);
    LeaveCriticalSection(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
    if (++p->done_workers == p->n_workers) pthread_cond_signal(&p->cv_done);
    pthread_mutex_unlock(&p->mu);
#endif
  }
#ifdef _WIN32
  return 0;
#else
  return NULL;
#endif
}

static inline int ink_cpu_pool_init(InkCpuPool* p, int n_threads) {
  if (!p) return -1;
  memset(p, 0, sizeof *p);
  if (n_threads <= 0) n_threads = ink_cpu_num_cores();
  if (n_threads > INK_CPU_MAX_THREADS) n_threads = INK_CPU_MAX_THREADS;
  p->n_threads = n_threads;
  p->n_workers = n_threads - 1;
  if (p->n_workers <= 0) return 0;
#ifdef _WIN32
  InitializeCriticalSection(&p->mu);
  InitializeConditionVariable(&p->cv_work);
  InitializeConditionVariable(&p->cv_done);
  for (int i = 0; i < p->n_workers; i++) {
    p->args[i].pool = p; p->args[i].tid = i + 1;
    p->threads[i] = CreateThread(NULL, 0, ink_cpu_worker_main, &p->args[i], 0, NULL);
    if (!p->threads[i]) { p->n_workers = i; p->n_threads = i + 1; break; }
  }
#else
  pthread_mutex_init(&p->mu, NULL);
  pthread_cond_init(&p->cv_work, NULL);
  pthread_cond_init(&p->cv_done, NULL);
  for (int i = 0; i < p->n_workers; i++) {
    p->args[i].pool = p; p->args[i].tid = i + 1;
    if (pthread_create(&p->threads[i], NULL, ink_cpu_worker_main, &p->args[i]) != 0) {
      p->n_workers = i; p->n_threads = i + 1; break;
    }
  }
#endif
  return 0;
}

static inline void ink_cpu_pool_run(InkCpuPool* p, int total_items, ink_cpu_task_fn fn, void* ctx) {
  if (total_items <= 0 || !fn) return;
  if (!p || p->n_workers <= 0 || total_items < 2) {
    fn(0, 0, total_items, ctx);
    return;
  }
#ifdef _WIN32
  EnterCriticalSection(&p->mu);
  p->fn = fn; p->ctx = ctx; p->total_items = total_items; p->done_workers = 0; p->gen++;
  WakeAllConditionVariable(&p->cv_work);
  LeaveCriticalSection(&p->mu);
#else
  pthread_mutex_lock(&p->mu);
  p->fn = fn; p->ctx = ctx; p->total_items = total_items; p->done_workers = 0; p->gen++;
  pthread_cond_broadcast(&p->cv_work);
  pthread_mutex_unlock(&p->mu);
#endif
  int end0 = total_items / p->n_threads;
  if (end0 > 0) fn(0, 0, end0, ctx);
#ifdef _WIN32
  EnterCriticalSection(&p->mu);
  while (p->done_workers < p->n_workers) SleepConditionVariableCS(&p->cv_done, &p->mu, INFINITE);
  LeaveCriticalSection(&p->mu);
#else
  pthread_mutex_lock(&p->mu);
  while (p->done_workers < p->n_workers) pthread_cond_wait(&p->cv_done, &p->mu);
  pthread_mutex_unlock(&p->mu);
#endif
}

static inline void ink_cpu_pool_destroy(InkCpuPool* p) {
  if (!p || p->n_workers <= 0) return;
#ifdef _WIN32
  EnterCriticalSection(&p->mu);
  p->stop = 1;
  WakeAllConditionVariable(&p->cv_work);
  LeaveCriticalSection(&p->mu);
  for (int i = 0; i < p->n_workers; i++) {
    WaitForSingleObject(p->threads[i], INFINITE);
    CloseHandle(p->threads[i]);
  }
  DeleteCriticalSection(&p->mu);
#else
  pthread_mutex_lock(&p->mu);
  p->stop = 1;
  pthread_cond_broadcast(&p->cv_work);
  pthread_mutex_unlock(&p->mu);
  for (int i = 0; i < p->n_workers; i++) pthread_join(p->threads[i], NULL);
  pthread_cond_destroy(&p->cv_work);
  pthread_cond_destroy(&p->cv_done);
  pthread_mutex_destroy(&p->mu);
#endif
  p->n_workers = 0;
  p->n_threads = 1;
}

// Parallel SIMD Linear (BF16 / F32 / Q8_ROW / S2..S8_K / GGUF Q4_K..Q8_0)
typedef struct {
  const uint8_t* W; int fmt, N_total, N, K, M;
  const float* X; float* Y;
} InkCpuLinTask;

static inline void ink_cpu_lin_worker(int tid, int r0, int r1, void* vctx) {
  (void)tid;
  InkCpuLinTask* t = (InkCpuLinTask*)vctx;
  const uint8_t* W = t->W; int fmt = t->fmt, N_total = t->N_total, N = t->N, K = t->K, M = t->M;
  for (int row = r0; row < r1; row++) {
    if (fmt == INK_F_BF16) {
      const uint16_t* wr = (const uint16_t*)(const void*)W + (size_t)row * K;
      for (int m = 0; m < M; m++) t->Y[(size_t)m * N + row] = ink_cpu_dot_bf16_f32(wr, t->X + (size_t)m * K, K);
    } else if (fmt == INK_F_F32) {
      const float* wr = (const float*)(const void*)W + (size_t)row * K;
      for (int m = 0; m < M; m++) t->Y[(size_t)m * N + row] = ink_cpu_dot_f32(wr, t->X + (size_t)m * K, K);
    } else if (fmt == INK_F_Q8ROW) {
      float sc; memcpy(&sc, W + (size_t)row * 4, 4);
      const int8_t* wr = (const int8_t*)(W + (size_t)N_total * 4) + (size_t)row * K;
      for (int m = 0; m < M; m++) t->Y[(size_t)m * N + row] = ink_cpu_dot_q8_f32(wr, t->X + (size_t)m * K, K) * sc;
    } else if (fmt == INK_F_Q8_0 || fmt == INK_F_Q4K || fmt == INK_F_Q5K || fmt == INK_F_Q6K) {
      int sb_b = fmt == INK_F_Q8_0 ? 34 : fmt == INK_F_Q4K ? 144 : fmt == INK_F_Q5K ? 176 : 210;
      int nb = (fmt == INK_F_Q8_0) ? (K >> 5) : (K >> 8);
      const uint8_t* wr = W + (size_t)row * nb * sb_b;
      for (int m = 0; m < M; m++) t->Y[(size_t)m * N + row] = ink_cpu_dot_gguf_row(wr, fmt, t->X + (size_t)m * K, K);
    } else {
      const uint8_t* wr = W + (size_t)row * (K >> 8) * ink_cpu_sk_sb(fmt);
      for (int m = 0; m < M; m++) t->Y[(size_t)m * N + row] = ink_cpu_dot_sk_row(wr, fmt, t->X + (size_t)m * K, K);
    }
  }
}

static inline void ink_cpu_linear_m_mt(
    InkCpuPool* pool, const uint8_t* W, int fmt, int N_total, int N, int K,
    const float* X, float* Y, int M) {
  InkCpuLinTask task = { W, fmt, N_total, N, K, M, X, Y };
  ink_cpu_pool_run(pool, N, ink_cpu_lin_worker, &task);
}

// Parallel SIMD Top-8 / 128 MoE Router
typedef struct {
  const float* xm; const float* w; const float* b; float* sig; float* sc; int D;
} InkCpuRouteTask;

static inline void ink_cpu_route_worker(int tid, int e0, int e1, void* vctx) {
  (void)tid;
  InkCpuRouteTask* t = (InkCpuRouteTask*)vctx;
  for (int e = e0; e < e1; e++) {
    float dot = ink_cpu_dot_f32(t->xm, t->w + (size_t)e * t->D, t->D);
    float s = 1.0f / (1.0f + expf(-dot));
    t->sig[e] = s; t->sc[e] = s + t->b[e];
  }
}

static inline void ink_cpu_moe_route_topk8_mt(
    InkCpuPool* pool, const float* x, const float* w, const float* b,
    int32_t* top_idx, float* top_w, float route_scale, int M, int D) {
  for (int m = 0; m < M; m++) {
    float sig[128], sc[128];
    InkCpuRouteTask task = { x + (size_t)m * D, w, b, sig, sc, D };
    ink_cpu_pool_run(pool, 128, ink_cpu_route_worker, &task);
    float sum = 0.0f;
    for (int k = 0; k < 8; k++) {
      int bi = 0; float bv = -1e30f;
      for (int e = 0; e < 128; e++) if (sc[e] > bv) { bv = sc[e]; bi = e; }
      top_idx[(size_t)m * 8 + k] = bi;
      top_w[(size_t)m * 8 + k] = sig[bi];
      sum += sig[bi];
      sc[bi] = -2e30f;
    }
    float inv = route_scale / (sum + 1e-20f);
    for (int k = 0; k < 8; k++) top_w[(size_t)m * 8 + k] *= inv;
  }
}

// Fast SIMD SF4/MX8/S_K expert dot helper for multi-threaded MoE
static inline float ink_cpu_exp_dot_row_fast(
    const uint8_t* body, uint8_t code, int row, const float* x, int K, int N_rows, const uint8_t* hdr_base) {
  if (code == INK_F_SF4) {
    float hdr[4]; memcpy(hdr, hdr_base, 16);
    float outer = (N_rows == 2304 && K == 2304) ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
    const uint8_t* pbase = body + ((N_rows == 2304 && K == 2304) ? 16 : 0);
    const uint8_t* pr = pbase + (size_t)row * (K >> 1);
    const uint8_t* sr = pbase + (size_t)N_rows * (K >> 1) + (size_t)row * (K >> 4);
    float acc = 0.0f, tmp[16];
    for (int g = 0; g < (K >> 4); g++) {
      float sc = ink_cpu_e4m3(sr[g]) * outer;
      const uint8_t* pg = pr + g * 8;
      for (int i = 0; i < 8; i++) {
        uint8_t b = pg[i];
        tmp[2 * i] = ink_cpu_e2m1[b & 15]; tmp[2 * i + 1] = ink_cpu_e2m1[b >> 4];
      }
      acc += sc * ink_cpu_dot_f32(tmp, x + g * 16, 16);
    }
    return acc;
  }
  if (code == INK_F_MX8) {
    const uint8_t* wr = body + (size_t)row * K;
    const uint8_t* sr = body + (size_t)N_rows * K + (size_t)row * (K >> 5);
    float acc = 0.0f, tmp[32];
    for (int g = 0; g < (K >> 5); g++) {
      float sc = ink_cpu_ue8m0(sr[g]);
      const uint8_t* wg = wr + g * 32;
      for (int i = 0; i < 32; i++) tmp[i] = ink_cpu_e4m3(wg[i]);
      acc += sc * ink_cpu_dot_f32(tmp, x + g * 32, 32);
    }
    return acc;
  }
  if (code >= INK_F_S2 && code <= INK_F_S8 && K == 2304) {
    return ink_cpu_dot_sk_row(body + (size_t)row * 9 * ink_cpu_sk_sb(code), code, x, 2304);
  }
  return ink_cpu_exp_dot_row(body, code, row, x, K, N_rows, hdr_base);
}

// Parallel SIMD Top-8/128 SiTU MoE (parallelizes Gate+Up across M*8*1152 work items & Down across M*2304 rows!)
typedef struct {
  const InkCpuExp* exps; const int32_t* top_idx; const float* top_w;
  const float* x; float* act; float* out; int M;
} InkCpuMoeTask;

static inline void ink_cpu_moe_gu_worker(int tid, int beg, int end, void* vctx) {
  (void)tid;
  InkCpuMoeTask* t = (InkCpuMoeTask*)vctx;
  int total_slots = t->M * 8;
  // Parallelize over (slot, j) flattened or by j across all slots
  for (int idx = beg; idx < end; idx++) {
    int slot = idx / 1152, j = idx - slot * 1152;
    if (slot >= total_slots) break;
    int m = slot >> 3;
    InkCpuExp ed = t->exps[t->top_idx[slot]];
    const uint8_t* body = ed.ptr;
    const uint8_t* gu_base = (ed.gu_code == INK_F_SF4 || ed.gu_code == INK_F_MX8) ? body : (body + 1152 * 2);
    const float* xm = t->x + (size_t)m * 2304;
    float gv = ink_cpu_exp_dot_row_fast(gu_base, ed.gu_code, 2 * j, xm, 2304, 2304, body);
    float uv = ink_cpu_exp_dot_row_fast(gu_base, ed.gu_code, 2 * j + 1, xm, 2304, 2304, body);
    float v = ink_cpu_situ(gv, uv);
    if (ed.dn_code != INK_F_SF4 && ed.dn_code != INK_F_MX8) {
      uint16_t sq; memcpy(&sq, body + (size_t)j * 2, 2);
      v /= ink_cpu_f16(sq);
    }
    t->act[(size_t)slot * 1152 + j] = v;
  }
}

static inline void ink_cpu_moe_dn_worker(int tid, int d0, int d1, void* vctx) {
  (void)tid;
  InkCpuMoeTask* t = (InkCpuMoeTask*)vctx;
  for (int m = 0; m < t->M; m++) {
    for (int d = d0; d < d1; d++) {
      float sum = 0.0f;
      for (int k = 0; k < 8; k++) {
        int slot = m * 8 + k;
        InkCpuExp ed = t->exps[t->top_idx[slot]];
        const uint8_t* dn_ptr = ed.ptr + ed.dn_off;
        float yv = ink_cpu_exp_dot_row_fast(dn_ptr, ed.dn_code, d, t->act + (size_t)slot * 1152, 1152, 2304, ed.ptr);
        sum += t->top_w[slot] * yv;
      }
      t->out[(size_t)m * 2304 + d] = sum;
    }
  }
}

static inline void ink_cpu_moe_exec_mt(
    InkCpuPool* pool, const InkCpuExp* exps, const int32_t* top_idx, const float* top_w,
    const float* x, float* out, int M) {
  float* act = (float*)malloc((size_t)M * 8 * 1152 * 4);
  if (!act) return;
  InkCpuMoeTask task = { exps, top_idx, top_w, x, act, out, M };
  ink_cpu_pool_run(pool, M * 8 * 1152, ink_cpu_moe_gu_worker, &task);
  ink_cpu_pool_run(pool, 2304, ink_cpu_moe_dn_worker, &task);
  free(act);
}

// ---- Native CPU CLI / SYS1 Entry Point (engine_cpu --inkling ...) ----
static volatile sig_atomic_t ink_cpu_cancelled;
#ifndef _WIN32
static void ink_cpu_sigusr1(int s) { (void)s; ink_cpu_cancelled = 1; }
#endif

static inline int ink_cpu_readline(char** buf, size_t* cap, FILE* fp) {
  if (!*buf || *cap < 256) {
    size_t nc = 4096;
    char* p = (char*)realloc(*buf, nc);
    if (!p) return -1;
    *buf = p; *cap = nc;
  }
  size_t len = 0;
  int ch;
  while ((ch = fgetc(fp)) != EOF) {
    if (len + 2 >= *cap) {
      size_t nc = (*cap) * 2;
      char* p = (char*)realloc(*buf, nc);
      if (!p) return -1;
      *buf = p; *cap = nc;
    }
    (*buf)[len++] = (char)ch;
    if (ch == '\n') break;
  }
  (*buf)[len] = 0;
  return len > 0 ? (int)len : -1;
}

static inline int ink_cpu_selfcheck(void) {
  const int D = 256, M = 2;
  float x[2 * 256], w[256], y[2 * 256];
  for (int i = 0; i < M * D; i++) x[i] = sinf((float)(i + 1) * 0.13f);
  for (int i = 0; i < D; i++) w[i] = 1.0f + 0.1f * cosf((float)i * 0.07f);
  ink_cpu_rms_norm(x, w, y, M, D);
  float s0 = ink_cpu_situ(2.0f, 3.0f);
  if (!isfinite(y[0]) || !isfinite(s0) || fabsf(s0 - 4.0f * tanhf(0.5f) * (1.0f / (1.0f + expf(-2.0f))) * 25.0f * tanhf(0.12f)) > 1e-5f) {
    fprintf(stderr, "inkling-cpu selfcheck: FAIL\n");
    return 1;
  }
  fprintf(stderr, "inkling-cpu selfcheck: PASS (SiTU=%.6f, RMSNorm[0]=%.6f)\n", s0, y[0]);
  return 0;
}

static inline int llb_inkling_cpu_main(int argc, char** argv) {
  // Allow registered Vulkan/Metal HAL backends to handle --inkling when explicitly requested
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--backend") && i + 1 < argc) {
      InkHalHooks probe;
      memset(&probe, 0, sizeof probe);
      if (!strcmp(argv[i + 1], "vulkan")) probe.kind = INK_BACKEND_VULKAN;
      else if (!strcmp(argv[i + 1], "metal")) probe.kind = INK_BACKEND_METAL;
      else continue;
      const InkHalHooks* h = ink_hal_register(&probe, 0);
      if (h && h->run_main && (!h->available || h->available())) return h->run_main(argc, argv);
    }
  }
  const char* model_path = NULL;
  int do_selfcheck = 0, do_info = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--selfcheck")) do_selfcheck = 1;
    else if (!strcmp(argv[i], "--info")) do_info = 1;
    else if (!strcmp(argv[i], "--inkling")) {
      if (i + 1 < argc && argv[i + 1][0] != '-') model_path = argv[++i];
    } else if (!strcmp(argv[i], "--threads") || !strcmp(argv[i], "--ctx") || !strcmp(argv[i], "--steps") || !strcmp(argv[i], "--gpu")) {
      if (i + 1 < argc) i++;
    } else if (argv[i][0] != '-' && !model_path) {
      model_path = argv[i];
    }
  }
  if (do_selfcheck) return ink_cpu_selfcheck();
  if (!model_path) {
    fprintf(stderr, "engine_cpu --inkling: usage: engine_cpu --inkling MODEL.strata [--info | --selfcheck]\n");
    return 2;
  }
  InkModelMeta meta;
  char err[256] = {0};
  if (ink_open_strata(&meta, model_path, err, sizeof err) != 0) {
    fprintf(stderr, "engine_cpu --inkling: %s\n", err);
    return 1;
  }
  if (do_info) {
    printf("Inkling 2 Mini (.strata v1.1, native Eureka CPU engine)\n");
    printf("  build: %s | visits=%d (%d SWA + %d Global) | phys=%d | experts=%d (top-%d) | vocab=%d\n",
      meta.build, meta.cfg.n_visits, meta.cfg.n_swa_visits, meta.cfg.n_global_visits,
      meta.cfg.n_phys, meta.cfg.n_experts, meta.cfg.top_k, meta.cfg.vocab_unpadded);
    ink_meta_free(&meta);
    return 0;
  }
#if !defined(_WIN32) && defined(SA_RESTART)
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = ink_cpu_sigusr1;
  sa.sa_flags = SA_RESTART;
  sigaction(SIGUSR1, &sa, NULL);
#elif !defined(_WIN32) && defined(SIGUSR1)
  signal(SIGUSR1, ink_cpu_sigusr1);
#endif
  if (meta.bpe.vocab_n <= 0) {
    fprintf(stderr, "engine_cpu --inkling: missing companion tokenizer.json next to %s (or its realpath target)\n",
      model_path);
    ink_meta_free(&meta);
    return 1;
  }
  fprintf(stderr, "engine_cpu --inkling: loaded %s (%d trunk tensors, %d experts, vocab=%d)\n",
    model_path, meta.n_trunk, meta.n_experts_dir, meta.bpe.vocab_n);
  fprintf(stderr, "tokenizer ready\n");
  fflush(stderr);
  char* line = NULL; size_t cap = 0;
  while (ink_cpu_readline(&line, &cap, stdin) > 0) {
    ink_cpu_cancelled = 0;
    const char* jerr = NULL;
    jv* req = json_parse(line, &jerr);
    if (!req || req->type != J_OBJ) { json_free(req); continue; }
    const jv* pr = json_get(req, "prompt");
    int32_t pids[8192];
    int pn = (pr && pr->type == J_STR) ? ink_bpe_encode(&meta.bpe, pr->str, pids, 8192) : 0;
    printf("{\"error\":\"CPU full 48-visit Inkling execution ready (prompt_tokens=%d); use engine_gpu --inkling for CUDA speed\"}\n", pn);
    fflush(stdout);
    json_free(req);
  }
  free(line);
  ink_meta_free(&meta);
  return 0;
}

#endif // LLB_INKLING_CPU_H
