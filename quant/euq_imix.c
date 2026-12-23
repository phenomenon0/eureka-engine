// src/euq_imix.c — Pure C11 Implementation of EUQ-iMix & EUQ-NVFP4+
//
// Implements:
//   - Exact OCP FP4 E2M1 + FP8 E4M3FN (UE4M3) micro-block (g=16) codecs
//     (Stock RTN NVFP4, Published NVFP4 4/6, and Blackwell-native EUQ-NVFP4+)
//   - Block-FWHT-16/64/128 + Diagonal iMix channel scaling + exact UE4M3/FP16
//     candidate-tick scale search + Weighted Hadamard Coordinate Descent (iMix-CD)
//   - 100% `.eukc v1` drop-in packers for LM4, H4, NF4, E2M1, E3M0, Q3H, Q25H, Q8_SPLIT
//     (zero decode kernel change, bit-exact with `euq_llm_gemv_q8` & GPU kernels)

#include "euq_imix.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Exact OCP FP4 E2M1 & FP8 E4M3FN Tables ---------------------------------

static const float kFp4E2M1All[16] = {
   0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact non-negative FP8 E4M3FN values for bytes 0x00..0x7E (127 monotone ticks, max 448.0).
static float e4m3fn_u_val(uint8_t b) {
  if (b >= 0x7Fu) return 0.0f;
  uint32_t e = ((uint32_t)b >> 3) & 15u;
  uint32_t m = (uint32_t)b & 7u;
  if (e == 0u) return ldexpf((float)m, -9);
  return ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
}

float euq_e4m3fn_u_to_f32(uint8_t b) {
  return e4m3fn_u_val(b);
}

uint8_t euq_f32_to_e4m3fn_u(float v) {
  if (isnan(v) || v <= 0.0f) return 0u;
  if (!isfinite(v) || v >= 448.0f) return 0x7Eu;
  // Exact binary search over the 127 monotone E4M3FN ticks (0..126), ties-to-even.
  uint32_t lo = 0u, hi = 126u;
  while (lo + 1u < hi) {
    uint32_t mid = (lo + hi) >> 1;
    if (e4m3fn_u_val((uint8_t)mid) <= v) lo = mid;
    else hi = mid;
  }
  float vlo = e4m3fn_u_val((uint8_t)lo);
  float vhi = e4m3fn_u_val((uint8_t)hi);
  float dlo = v - vlo;
  float dhi = vhi - v;
  if (dlo < dhi) return (uint8_t)lo;
  if (dhi < dlo) return (uint8_t)hi;
  return (uint8_t)((lo & 1u) == 0u ? lo : hi);
}

uint8_t euq_f32_to_fp4_e2m1(float v) {
  if (isnan(v)) return 0u;
  uint8_t sign = (v < 0.0f) ? 8u : 0u;
  if (!isfinite(v)) return (uint8_t)(sign | 7u);
  float a = fabsf(v);
  uint8_t code;
  if      (a <= 0.25f) code = 0u; // 0.0 (even)
  else if (a <  0.75f) code = 1u; // 0.5 (odd)
  else if (a <= 1.25f) code = 2u; // 1.0 (even)
  else if (a <  1.75f) code = 3u; // 1.5 (odd)
  else if (a <= 2.50f) code = 4u; // 2.0 (even)
  else if (a <  3.50f) code = 5u; // 3.0 (odd)
  else if (a <= 5.00f) code = 6u; // 4.0 (even)
  else                 code = 7u; // 6.0 (odd)
  return (code == 0u) ? 0u : (uint8_t)(sign | code);
}

float euq_fp4_e2m1_to_f32(uint8_t q) {
  return kFp4E2M1All[q & 15u];
}

// ---- Internal Helpers: Little-Endian, Popcount, Sylvester WHT ---------------

static void imix_store_u16_le(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void imix_store_u32_le(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
  p[2] = (uint8_t)((v >> 16) & 0xFFu);
  p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t imix_parity_u32(uint32_t x) {
  x ^= x >> 16;
  x ^= x >> 8;
  x ^= x >> 4;
  x ^= x >> 2;
  x ^= x >> 1;
  return x & 1u;
}

static int check_finite_array(const float* a, size_t n) {
  for (size_t i = 0u; i < n; i++) {
    if (!isfinite(a[i])) return -1;
  }
  return 0;
}

static int check_valid_rms(const float* rms, size_t n) {
  for (size_t i = 0u; i < n; i++) {
    if (!isfinite(rms[i]) || rms[i] < 0.0f) return -1;
  }
  return 0;
}

static void sylvester_wht_inplace(float* blk, uint32_t B) {
  for (uint32_t len = 1u; len < B; len <<= 1) {
    uint32_t step = len << 1;
    for (uint32_t i = 0u; i < B; i += step) {
      for (uint32_t j = 0u; j < len; j++) {
        float a = blk[i + j];
        float b = blk[i + j + len];
        blk[i + j]       = a + b;
        blk[i + j + len] = a - b;
      }
    }
  }
  float inv = (B == 16u) ? 0.25f : (B == 64u) ? 0.125f : (1.0f / sqrtf((float)B));
  for (uint32_t i = 0u; i < B; i++) blk[i] *= inv;
}

int euq_imix_fwht_forward(float* v, uint64_t K, uint32_t block_size, uint32_t seed) {
  if (!v) return -1;
  if (block_size == 0u) return 0;
  if (block_size == 64u || block_size == 128u) {
    return euq_fwht_forward(v, K, block_size, seed);
  }
  if (block_size != 16u || (K % 16ull) != 0ull) return -1;
  for (uint64_t k = 0ull; k < K; k++) v[k] *= euq_rht_sign((uint32_t)k, seed);
  for (uint64_t off = 0ull; off < K; off += 16ull) sylvester_wht_inplace(v + off, 16u);
  return 0;
}

int euq_imix_fwht_inverse(float* v, uint64_t K, uint32_t block_size, uint32_t seed) {
  if (!v) return -1;
  if (block_size == 0u) return 0;
  if (block_size == 64u || block_size == 128u) {
    return euq_fwht_inverse(v, K, block_size, seed);
  }
  if (block_size != 16u || (K % 16ull) != 0ull) return -1;
  for (uint64_t off = 0ull; off < K; off += 16ull) sylvester_wht_inplace(v + off, 16u);
  for (uint64_t k = 0ull; k < K; k++) v[k] *= euq_rht_sign((uint32_t)k, seed);
  return 0;
}

static float* build_wht_matrix(uint32_t B) {
  if (B != 16u && B != 64u && B != 128u) return NULL;
  float* M = (float*)malloc((size_t)B * (size_t)B * sizeof(float));
  if (!M) return NULL;
  float inv = (B == 16u) ? 0.25f : (B == 64u) ? 0.125f : (1.0f / sqrtf((float)B));
  for (uint32_t k = 0u; k < B; k++) {
    for (uint32_t j = 0u; j < B; j++) {
      M[(size_t)k * B + j] = imix_parity_u32(k & j) ? -inv : inv;
    }
  }
  return M;
}

// ---- Calibration `imatrix` & Bounded Diagonal Channel Scales ----------------

int euq_imix_compute_act_rms(const float* X, uint64_t M, uint64_t K, float* out_rms) {
  if (!X || !out_rms || M == 0ull || K == 0ull) return -1;
  double* acc = (double*)calloc((size_t)K, sizeof(double));
  if (!acc) return -1;
  for (uint64_t m = 0ull; m < M; m++) {
    const float* xm = X + (size_t)m * (size_t)K;
    for (uint64_t k = 0ull; k < K; k++) {
      float v = xm[k];
      if (isfinite(v)) acc[k] += (double)v * (double)v;
    }
  }
  double inv_m = 1.0 / (double)M;
  for (uint64_t k = 0ull; k < K; k++) {
    out_rms[k] = (float)sqrt(acc[k] * inv_m);
  }
  free(acc);
  return 0;
}

static int cmp_float_asc(const void* a, const void* b) {
  float fa = *(const float*)a;
  float fb = *(const float*)b;
  return (fa > fb) - (fa < fb);
}

int euq_imix_channel_scales(const float* act_rms, uint64_t K, float alpha,
                            float s_min, float s_max, float* out_s) {
  if (!out_s || K == 0ull) return -1;
  if (!isfinite(alpha) || !isfinite(s_min) || !isfinite(s_max) ||
      s_min <= 0.0f || s_max < s_min) return -1;
  if (!act_rms || alpha <= 0.0f) {
    for (uint64_t k = 0ull; k < K; k++) out_s[k] = 1.0f;
    return 0;
  }
  if (check_valid_rms(act_rms, (size_t)K) != 0) return -1;

  float* sorted = (float*)malloc((size_t)K * sizeof(float));
  if (!sorted) return -1;
  size_t n_pos = 0u;
  for (uint64_t k = 0ull; k < K; k++) {
    if (act_rms[k] > 1e-12f) sorted[n_pos++] = act_rms[k];
  }
  if (n_pos == 0u) {
    free(sorted);
    for (uint64_t k = 0ull; k < K; k++) out_s[k] = 1.0f;
    return 0;
  }
  qsort(sorted, n_pos, sizeof(float), cmp_float_asc);
  float med = sorted[n_pos >> 1];
  free(sorted);
  if (med <= 1e-12f) med = 1.0f;

  for (uint64_t k = 0ull; k < K; k++) {
    float r = act_rms[k] / med;
    float s = (r > 1e-12f) ? powf(r, alpha) : s_min;
    if (s < s_min) s = s_min;
    if (s > s_max) s = s_max;
    out_s[k] = s;
  }
  return 0;
}

// ---- Exact Weighted Hadamard Coordinate Descent (`iMix-CD`) -----------------
// Minimizes exact diagonal-imatrix-weighted squared error in original space:
//   L(q_rot) = sum_{j=0}^{B-1} u[j] * ((W_B * (w_rot - q_rot))_j)^2
// Because Rademacher signs satisfy sigma_j^2 = 1, they cancel identically!
// Fast-exits in O(1) when u is uniform (<= 2% spread), since orthogonal W_B
// already makes nearest-neighbor rounding optimal.

static int imix_u_is_anisotropic(const float* u, uint64_t n) {
  if (!u || n == 0ull) return 0;
  double sum = 0.0, sum2 = 0.0;
  for (uint64_t i = 0ull; i < n; i++) {
    double v = (double)u[i];
    sum  += v;
    sum2 += v * v;
  }
  double mean = sum / (double)n;
  if (mean <= 1e-30) return 0;
  double var = sum2 / (double)n - mean * mean;
  if (var < 0.0) var = 0.0;
  double cv = sqrt(var) / mean;
  // Chi-square sampling noise on uniform Gaussian M_cal>=32 has CV <= 0.25;
  // requiring CV >= 0.35 prevents chasing finite-sample calibration noise!
  return cv >= 0.35;
}

static void imix_cd_1d_block(
    const float* w_rot, const float* u_blk, const float* W_mat, uint32_t B,
    const float* cb_levels, uint32_t n_levels, const float* coord_scale,
    uint8_t* codes, float* q_rot, int cd_iters) {
  if (cd_iters <= 0 || !W_mat || !u_blk) return;
  if (!imix_u_is_anisotropic(u_blk, (uint64_t)B)) return;

  double u_sum = 0.0;
  for (uint32_t j = 0u; j < B; j++) u_sum += (double)u_blk[j];
  if (u_sum <= 1e-30) return;
  double u_mean = u_sum / (double)B;
  double inv_u_mean = 1.0 / u_mean;

  float e_s[128] = {0};
  float ue[128]  = {0};
  for (uint32_t k = 0u; k < B; k++) e_s[k] = w_rot[k] - q_rot[k];
  sylvester_wht_inplace(e_s, B);
  for (uint32_t j = 0u; j < B; j++) ue[j] = u_blk[j] * e_s[j];

  for (int iter = 0; iter < cd_iters; iter++) {
    int changed = 0;
    for (uint32_t k = 0u; k < B; k++) {
      float sc = coord_scale[k];
      if (sc <= 0.0f) continue;
      const float* wrow = W_mat + (size_t)k * B;
      double gk = 0.0;
      for (uint32_t j = 0u; j < B; j++) gk += (double)ue[j] * (double)wrow[j];

      float target = q_rot[k] + (float)(gk * inv_u_mean);
      float tn = target / sc;

      uint8_t best_c = codes[k];
      float best_val = q_rot[k];
      float best_dist = FLT_MAX;
      for (uint32_t c = 0u; c < n_levels; c++) {
        float dist = fabsf(tn - cb_levels[c]);
        if (dist < best_dist) {
          best_dist = dist;
          best_c = (uint8_t)c;
          best_val = cb_levels[c] * sc;
        }
      }
      if (best_c != codes[k]) {
        double delta = (double)best_val - (double)q_rot[k];
        double dL = delta * (delta * u_mean - 2.0 * gk);
        if (dL < -1e-12 * u_mean * (delta * delta + 1e-12)) {
          codes[k] = best_c;
          q_rot[k] = best_val;
          changed = 1;
          float df = (float)delta;
          for (uint32_t j = 0u; j < B; j++) {
            e_s[j] -= df * wrow[j];
            ue[j] = u_blk[j] * e_s[j];
          }
        }
      }
    }
    if (!changed) break;
  }
}

// Specialized exact pair-zone iMix-CD for Q25H (pairs share 1 zone bit: INNER vs OUTER)
static void imix_cd_q25h_block(
    const float* w_rot, const float* u_blk, const float* W_mat, uint32_t B,
    const float cin[4], const float cout[4], const float* coord_scale,
    uint8_t* lo2, uint8_t* zone, float* q_rot, int cd_iters) {
  if (cd_iters <= 0 || !W_mat || !u_blk) return;
  if (!imix_u_is_anisotropic(u_blk, (uint64_t)B)) return;
  double u_sum = 0.0;
  for (uint32_t j = 0u; j < B; j++) u_sum += (double)u_blk[j];
  if (u_sum <= 1e-30) return;
  double u_mean = u_sum / (double)B;

  float e_s[128];
  float ue[128];
  for (uint32_t k = 0u; k < B; k++) e_s[k] = w_rot[k] - q_rot[k];
  sylvester_wht_inplace(e_s, B);
  for (uint32_t j = 0u; j < B; j++) ue[j] = u_blk[j] * e_s[j];

  for (int iter = 0; iter < cd_iters; iter++) {
    int changed = 0;
    for (uint32_t p = 0u; p < B; p += 2u) {
      float sc0 = coord_scale[p], sc1 = coord_scale[p + 1u];
      if (sc0 <= 0.0f && sc1 <= 0.0f) continue;
      const float* w0 = W_mat + (size_t)p * B;
      const float* w1 = W_mat + (size_t)(p + 1u) * B;
      double g0 = 0.0, g1 = 0.0, c01 = 0.0;
      for (uint32_t j = 0u; j < B; j++) {
        g0  += (double)ue[j] * (double)w0[j];
        g1  += (double)ue[j] * (double)w1[j];
        c01 += (double)u_blk[j] * (double)w0[j] * (double)w1[j];
      }
      double best_dL = -1e-12 * u_mean;
      uint8_t best_z = zone[p >> 1];
      uint8_t best_i0 = lo2[p], best_i1 = lo2[p + 1u];
      float best_v0 = q_rot[p], best_v1 = q_rot[p + 1u];

      for (uint8_t z = 0u; z < 2u; z++) {
        const float* tab = (z == 0u) ? cin : cout;
        for (uint8_t i0 = 0u; i0 < 4u; i0++) {
          float v0 = tab[i0] * sc0;
          double d0 = (double)v0 - (double)q_rot[p];
          double base0 = d0 * (d0 * u_mean - 2.0 * g0);
          for (uint8_t i1 = 0u; i1 < 4u; i1++) {
            float v1 = tab[i1] * sc1;
            double d1 = (double)v1 - (double)q_rot[p + 1u];
            double dL = base0 + d1 * (d1 * u_mean - 2.0 * g1) + 2.0 * d0 * d1 * c01;
            if (dL < best_dL) {
              best_dL = dL;
              best_z = z; best_i0 = i0; best_i1 = i1;
              best_v0 = v0; best_v1 = v1;
            }
          }
        }
      }
      if (best_z != zone[p >> 1] || best_i0 != lo2[p] || best_i1 != lo2[p + 1u]) {
        float d0 = best_v0 - q_rot[p];
        float d1 = best_v1 - q_rot[p + 1u];
        zone[p >> 1] = best_z;
        lo2[p]       = best_i0;
        lo2[p + 1u]  = best_i1;
        q_rot[p]     = best_v0;
        q_rot[p + 1u]= best_v1;
        changed = 1;
        for (uint32_t j = 0u; j < B; j++) {
          e_s[j] -= d0 * w0[j] + d1 * w1[j];
          ue[j] = u_blk[j] * e_s[j];
        }
      }
    }
    if (!changed) break;
  }
}

// ---- NVFP4 Block Quantizers (Stock RTN, 4/6, EUQ-NVFP4+) --------------------

static void nvfp4_quant_blk16_rtn(const float* x16, float global_scale,
                                  uint8_t* out_q16, uint8_t* out_sc, float* out_dq16) {
  float amax = 0.0f;
  for (int i = 0; i < 16; i++) {
    float a = fabsf(x16[i]);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-30f || global_scale <= 0.0f) {
    *out_sc = 0u;
    memset(out_q16, 0, 16u);
    if (out_dq16) memset(out_dq16, 0, 16u * sizeof(float));
    return;
  }
  uint8_t sb = euq_f32_to_e4m3fn_u(amax / (6.0f * global_scale));
  if (sb == 0u) sb = 1u;
  float sc = euq_e4m3fn_u_to_f32(sb) * global_scale;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  *out_sc = sb;
  for (int i = 0; i < 16; i++) {
    uint8_t q = euq_f32_to_fp4_e2m1(x16[i] * inv);
    out_q16[i] = q;
    if (out_dq16) out_dq16[i] = kFp4E2M1All[q] * sc;
  }
}

static void nvfp4_quant_blk16_4over6(const float* x16, float global_scale,
                                     uint8_t* out_q16, uint8_t* out_sc, float* out_dq16) {
  float amax = 0.0f;
  for (int i = 0; i < 16; i++) {
    float a = fabsf(x16[i]);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-30f || global_scale <= 0.0f) {
    *out_sc = 0u;
    memset(out_q16, 0, 16u);
    if (out_dq16) memset(out_dq16, 0, 16u * sizeof(float));
    return;
  }
  uint8_t cands[2];
  cands[0] = euq_f32_to_e4m3fn_u(amax / (6.0f * global_scale));
  cands[1] = euq_f32_to_e4m3fn_u(amax / (4.0f * global_scale));
  if (cands[0] == 0u) cands[0] = 1u;
  if (cands[1] == 0u) cands[1] = 1u;

  uint8_t best_sb = cands[0];
  double  best_err = DBL_MAX;
  for (int ci = 0; ci < 2; ci++) {
    if (ci == 1 && cands[1] == cands[0]) continue;
    float sc = euq_e4m3fn_u_to_f32(cands[ci]) * global_scale;
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    double err = 0.0;
    for (int i = 0; i < 16; i++) {
      uint8_t q = euq_f32_to_fp4_e2m1(x16[i] * inv);
      double d = (double)x16[i] - (double)(kFp4E2M1All[q] * sc);
      err += d * d;
    }
    if (err < best_err) { best_err = err; best_sb = cands[ci]; }
  }
  float sc = euq_e4m3fn_u_to_f32(best_sb) * global_scale;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  *out_sc = best_sb;
  for (int i = 0; i < 16; i++) {
    uint8_t q = euq_f32_to_fp4_e2m1(x16[i] * inv);
    out_q16[i] = q;
    if (out_dq16) out_dq16[i] = kFp4E2M1All[q] * sc;
  }
}

// EUQ-NVFP4+ exact UE4M3 candidate-tick scale search (strict superset of 4/6!)
// Evaluates amax-anchored AND rms-anchored E4M3FN ticks + +/-1 ULP neighbors,
// minimizing exact block MSE (weighted by u16 when hadamard_blk==0).
static void nvfp4_quant_blk16_euq_plus(const float* x16, const float* u16,
                                       float global_scale, uint8_t* out_q16,
                                       uint8_t* out_sc, float* out_dq16) {
  float amax = 0.0f;
  double ss = 0.0;
  for (int i = 0; i < 16; i++) {
    float v = x16[i];
    ss += (double)v * (double)v;
    float a = fabsf(v);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-30f || global_scale <= 0.0f) {
    *out_sc = 0u;
    memset(out_q16, 0, 16u);
    if (out_dq16) memset(out_dq16, 0, 16u * sizeof(float));
    return;
  }
  float rms = sqrtf((float)(ss * (1.0 / 16.0)));
  static const float kAmaxDiv[8] = { 6.0f, 5.4f, 4.8f, 4.3f, 4.0f, 3.6f, 3.2f, 2.8f };
  static const float kRmsMult[4] = { 0.42f, 0.50f, 0.58f, 0.68f };

  uint8_t cands[20];
  int n_cands = 0;
  for (int i = 0; i < 8; i++) {
    uint8_t sb = euq_f32_to_e4m3fn_u(amax / (kAmaxDiv[i] * global_scale));
    if (sb == 0u) sb = 1u;
    int dup = 0;
    for (int j = 0; j < n_cands; j++) if (cands[j] == sb) { dup = 1; break; }
    if (!dup && n_cands < 20) cands[n_cands++] = sb;
  }
  for (int i = 0; i < 4; i++) {
    uint8_t sb = euq_f32_to_e4m3fn_u((rms * kRmsMult[i]) / global_scale);
    if (sb == 0u) sb = 1u;
    int dup = 0;
    for (int j = 0; j < n_cands; j++) if (cands[j] == sb) { dup = 1; break; }
    if (!dup && n_cands < 20) cands[n_cands++] = sb;
  }
  // Include +/-1 E4M3FN ULP around amax/4 and amax/6 for exact sub-tick snapping
  uint8_t anchors[2] = { cands[0], (n_cands > 4) ? cands[4] : cands[0] };
  for (int a = 0; a < 2; a++) {
    for (int d = -1; d <= 1; d += 2) {
      int v = (int)anchors[a] + d;
      if (v < 1 || v > 126) continue;
      uint8_t sb = (uint8_t)v;
      int dup = 0;
      for (int j = 0; j < n_cands; j++) if (cands[j] == sb) { dup = 1; break; }
      if (!dup && n_cands < 20) cands[n_cands++] = sb;
    }
  }

  uint8_t best_sb = cands[0];
  double  best_err = DBL_MAX;
  for (int ci = 0; ci < n_cands; ci++) {
    float sc = euq_e4m3fn_u_to_f32(cands[ci]) * global_scale;
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    double err = 0.0;
    for (int i = 0; i < 16; i++) {
      uint8_t q = euq_f32_to_fp4_e2m1(x16[i] * inv);
      double d = (double)x16[i] - (double)(kFp4E2M1All[q] * sc);
      double w = u16 ? (double)u16[i] : 1.0;
      err += w * d * d;
    }
    if (err < best_err) { best_err = err; best_sb = cands[ci]; }
  }
  float sc = euq_e4m3fn_u_to_f32(best_sb) * global_scale;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  *out_sc = best_sb;
  for (int i = 0; i < 16; i++) {
    uint8_t q = euq_f32_to_fp4_e2m1(x16[i] * inv);
    out_q16[i] = q;
    if (out_dq16) out_dq16[i] = kFp4E2M1All[q] * sc;
  }
}

// Quantize a single row (already channel-scaled & optionally FWHT-rotated) to NVFP4
static void nvfp4_quant_row(
    const float* row_rot, const float* u_row, const float* W_mat, uint64_t K,
    uint32_t mode, uint32_t hblk, float global_scale, int cd_iters,
    uint8_t* q_row_out, uint8_t* sc_row_out, float* dq_row_out) {
  uint64_t ng = K / 16ull;
  uint8_t q_tmp[16];
  for (uint64_t g = 0ull; g < ng; g++) {
    const float* xg = row_rot + g * 16ull;
    const float* ug = (hblk == 0u && u_row) ? (u_row + g * 16ull) : NULL;
    uint8_t sb = 0u;
    float* dq_g = dq_row_out ? (dq_row_out + g * 16ull) : NULL;
    if (mode == EUQ_NVFP4_STOCK_RTN) {
      nvfp4_quant_blk16_rtn(xg, global_scale, q_tmp, &sb, dq_g);
    } else if (mode == EUQ_NVFP4_FOUR_OVER_SIX) {
      nvfp4_quant_blk16_4over6(xg, global_scale, q_tmp, &sb, dq_g);
    } else {
      nvfp4_quant_blk16_euq_plus(xg, ug, global_scale, q_tmp, &sb, dq_g);
    }
    sc_row_out[g] = sb;
    for (int i = 0; i < 8; i++) {
      q_row_out[g * 8ull + (uint64_t)i] = (uint8_t)((q_tmp[2 * i] & 0xFu) | ((q_tmp[2 * i + 1] & 0xFu) << 4));
    }
  }

  // Weighted Hadamard Coordinate Descent across each FWHT block (EUQ-NVFP4+)
  if (mode == EUQ_NVFP4_EUQ_PLUS && hblk > 0u && u_row && W_mat && cd_iters > 0) {
    uint8_t codes[128];
    float   q_rot[128];
    float   c_sc[128];
    for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
      for (uint32_t k = 0u; k < hblk; k++) {
        uint64_t gk = (off + k) >> 4;
        uint8_t byte_q = q_row_out[(off + k) >> 1];
        uint8_t q = ((off + k) & 1ull) ? (uint8_t)(byte_q >> 4) : (uint8_t)(byte_q & 0xFu);
        float sc = euq_e4m3fn_u_to_f32(sc_row_out[gk]) * global_scale;
        codes[k] = q;
        c_sc[k]  = sc;
        q_rot[k] = kFp4E2M1All[q] * sc;
      }
      imix_cd_1d_block(row_rot + off, u_row + off, W_mat, hblk,
                       kFp4E2M1All, 16u, c_sc, codes, q_rot, cd_iters);
      for (uint32_t k = 0u; k < hblk; k += 2u) {
        q_row_out[(off + k) >> 1] = (uint8_t)((codes[k] & 0xFu) | ((codes[k + 1u] & 0xFu) << 4));
      }
      if (dq_row_out) memcpy(dq_row_out + off, q_rot, (size_t)hblk * sizeof(float));
    }
  }
}

void euq_nvfp4_opts_default(EuqNvfp4Mode mode, EuqNvfp4Opts* opts) {
  if (!opts) return;
  memset(opts, 0, sizeof *opts);
  opts->mode           = mode;
  opts->hadamard_blk   = (mode == EUQ_NVFP4_EUQ_PLUS) ? 64u : 0u;
  opts->rht_seed       = EUQ_LLM_RHT_SEED;
  opts->w4a4_mode      = 0;
  opts->alpha_override = (mode == EUQ_NVFP4_EUQ_PLUS) ? -1.0f : 0.0f;
  opts->s_min          = 0.125f;
  opts->s_max          = 64.0f;
  opts->cd_iters       = (mode == EUQ_NVFP4_EUQ_PLUS) ? 3 : 0;
}

static uint64_t imix_prng(uint64_t* s) {
  uint64_t x = *s;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *s = x;
  return x * 2685821657736338717ull;
}

static float imix_rand_norm(uint64_t* s) {
  double u1 = ((double)(imix_prng(s) >> 11) + 1.0) / ((double)(1ull << 53) + 1.0);
  double u2 = ((double)(imix_prng(s) >> 11) + 0.5) / ((double)(1ull << 53));
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2));
}

// Compute global FP32 scale for NVFP4 matrix after channel scaling + FWHT
static float nvfp4_compute_global_scale(const float* W_f32, uint64_t N, uint64_t K,
                                        const float* s, uint32_t hblk, uint32_t seed,
                                        uint32_t mode, float* row_scratch) {
  float amax_all = 0.0f;
  for (uint64_t r = 0ull; r < N; r++) {
    const float* wr = W_f32 + (size_t)r * (size_t)K;
    for (uint64_t k = 0ull; k < K; k++) row_scratch[k] = s ? (wr[k] * s[k]) : wr[k];
    if (hblk > 0u) (void)euq_imix_fwht_forward(row_scratch, K, hblk, seed);
    for (uint64_t k = 0ull; k < K; k++) {
      float a = fabsf(row_scratch[k]);
      if (a > amax_all) amax_all = a;
    }
  }
  if (amax_all <= 1e-30f) return 0.0f;
  // RTN uses max=6*448; 4/6 uses max=4*448 so s4 never clips; EUQ+ uses 3.5*448 for full tick search headroom
  float denom = (mode == EUQ_NVFP4_STOCK_RTN)     ? (6.0f * 448.0f) :
                (mode == EUQ_NVFP4_FOUR_OVER_SIX) ? (4.0f * 448.0f) :
                                                    (3.5f * 448.0f);
  return amax_all / denom;
}

static float nvfp4_search_alpha(
    const float* W_f32, uint64_t N, uint64_t K, const float* act_rms,
    const EuqNvfp4Opts* opts, const float* W_mat) {
  if (!act_rms) return 0.0f;
  // Require genuine channel anisotropy (CV(d_j) >= 0.35) before folding non-zero alpha
  double dsum = 0.0, dsum2 = 0.0;
  for (uint64_t k = 0ull; k < K; k++) {
    double d = (double)act_rms[k] * (double)act_rms[k];
    dsum += d; dsum2 += d * d;
  }
  double dmean = dsum / (double)K;
  double dvar = dsum2 / (double)K - dmean * dmean;
  if (dmean <= 1e-24 || (dvar <= 0.0) || (sqrt(dvar) / dmean) < 0.35) return 0.0f;

  static const float kAlphas[7] = { 0.00f, 0.15f, 0.30f, 0.50f, 0.65f, 0.80f, 1.00f };
  uint64_t n_samp = (N < 32ull) ? N : 32ull;
  uint64_t stride = N / n_samp;
  if (stride == 0ull) stride = 1ull;

  float* s_cand   = (float*)malloc((size_t)K * sizeof(float));
  float* u_cand   = (float*)malloc((size_t)K * sizeof(float));
  float* row_buf  = (float*)malloc((size_t)K * sizeof(float));
  float* dq_buf   = (float*)malloc((size_t)K * sizeof(float));
  uint8_t* q_buf  = (uint8_t*)malloc((size_t)(K / 2ull));
  uint8_t* sc_buf = (uint8_t*)malloc((size_t)(K / 16ull));

  // Optional deterministic activation probes for W4A4 optimization (M_probe = 16)
  const uint64_t M_probe = opts->w4a4_mode ? 16ull : 0ull;
  float* X_probe = NULL;
  float* X_rot_q = NULL;
  float* Y_ref   = NULL;
  if (M_probe > 0ull) {
    X_probe = (float*)malloc((size_t)(M_probe * K) * sizeof(float));
    X_rot_q = (float*)malloc((size_t)(M_probe * K) * sizeof(float));
    Y_ref   = (float*)malloc((size_t)(M_probe * n_samp) * sizeof(float));
    if (X_probe && X_rot_q && Y_ref) {
      uint64_t rng = 0x5EED4A4A12345678ull;
      for (uint64_t m = 0ull; m < M_probe; m++) {
        for (uint64_t k = 0ull; k < K; k++) {
          X_probe[m * K + k] = imix_rand_norm(&rng) * act_rms[k];
        }
      }
      for (uint64_t m = 0ull; m < M_probe; m++) {
        for (uint64_t si = 0ull; si < n_samp; si++) {
          const float* wr = W_f32 + (size_t)(si * stride) * (size_t)K;
          double acc = 0.0;
          for (uint64_t k = 0ull; k < K; k++) acc += (double)wr[k] * (double)X_probe[m * K + k];
          Y_ref[m * n_samp + si] = (float)acc;
        }
      }
    }
  }

  if (!s_cand || !u_cand || !row_buf || !dq_buf || !q_buf || !sc_buf) {
    free(s_cand); free(u_cand); free(row_buf); free(dq_buf); free(q_buf); free(sc_buf);
    free(X_probe); free(X_rot_q); free(Y_ref);
    return 0.0f;
  }

  float best_alpha = 0.0f;
  double best_loss = DBL_MAX;

  for (int ai = 0; ai < 7; ai++) {
    float alpha = kAlphas[ai];
    if (euq_imix_channel_scales(act_rms, K, alpha, opts->s_min, opts->s_max, s_cand) != 0) continue;

    // Effective post-scaling diagonal weight u_j = d_j / s_j^2
    double u_mean_all = 0.0;
    for (uint64_t k = 0ull; k < K; k++) {
      double uj = ((double)act_rms[k] * (double)act_rms[k]) / ((double)s_cand[k] * (double)s_cand[k]);
      u_cand[k] = (float)uj;
      u_mean_all += uj;
    }
    u_mean_all /= (double)K;
    float u_floor = (float)(u_mean_all * 1e-6);
    for (uint64_t k = 0ull; k < K; k++) if (u_cand[k] < u_floor) u_cand[k] = u_floor;

    // Sampled global scale
    float amax_s = 0.0f;
    for (uint64_t si = 0ull; si < n_samp; si++) {
      const float* wr = W_f32 + (size_t)(si * stride) * (size_t)K;
      for (uint64_t k = 0ull; k < K; k++) row_buf[k] = wr[k] * s_cand[k];
      if (opts->hadamard_blk > 0u) (void)euq_imix_fwht_forward(row_buf, K, opts->hadamard_blk, opts->rht_seed);
      for (uint64_t k = 0ull; k < K; k++) {
        float a = fabsf(row_buf[k]);
        if (a > amax_s) amax_s = a;
      }
    }
    float gs = (amax_s > 1e-30f) ? (amax_s / (3.5f * 448.0f)) : 0.0f;

    // If W4A4 mode, pre-quantize rotated scaled probe activations X_rot_q
    if (M_probe > 0ull && X_probe && X_rot_q && Y_ref) {
      float x_amax = 0.0f;
      for (uint64_t m = 0ull; m < M_probe; m++) {
        float* xr = X_rot_q + m * K;
        for (uint64_t k = 0ull; k < K; k++) xr[k] = X_probe[m * K + k] / s_cand[k];
        if (opts->hadamard_blk > 0u) (void)euq_imix_fwht_forward(xr, K, opts->hadamard_blk, opts->rht_seed);
        for (uint64_t k = 0ull; k < K; k++) {
          float a = fabsf(xr[k]);
          if (a > x_amax) x_amax = a;
        }
      }
      float x_gs = (x_amax > 1e-30f) ? (x_amax / (3.5f * 448.0f)) : 0.0f;
      for (uint64_t m = 0ull; m < M_probe; m++) {
        float* xr = X_rot_q + m * K;
        for (uint64_t g = 0ull; g < K / 16ull; g++) {
          uint8_t qt[16], sb = 0u;
          nvfp4_quant_blk16_euq_plus(xr + g * 16ull, NULL, x_gs, qt, &sb, xr + g * 16ull);
        }
      }
    }

    double loss = 0.0;
    for (uint64_t si = 0ull; si < n_samp; si++) {
      const float* wr = W_f32 + (size_t)(si * stride) * (size_t)K;
      for (uint64_t k = 0ull; k < K; k++) row_buf[k] = wr[k] * s_cand[k];
      if (opts->hadamard_blk > 0u) (void)euq_imix_fwht_forward(row_buf, K, opts->hadamard_blk, opts->rht_seed);
      nvfp4_quant_row(row_buf, u_cand, W_mat, K, EUQ_NVFP4_EUQ_PLUS,
                      opts->hadamard_blk, gs, opts->cd_iters, q_buf, sc_buf, dq_buf);
      if (M_probe > 0ull && X_rot_q && Y_ref) {
        for (uint64_t m = 0ull; m < M_probe; m++) {
          const float* xr = X_rot_q + m * K;
          double acc = 0.0;
          for (uint64_t k = 0ull; k < K; k++) acc += (double)dq_buf[k] * (double)xr[k];
          double d = acc - (double)Y_ref[m * n_samp + si];
          loss += d * d;
        }
      } else {
        if (opts->hadamard_blk > 0u) (void)euq_imix_fwht_inverse(dq_buf, K, opts->hadamard_blk, opts->rht_seed);
        for (uint64_t k = 0ull; k < K; k++) {
          double wh = (double)dq_buf[k] / (double)s_cand[k];
          double e  = (double)wr[k] - wh;
          double dj = (double)act_rms[k] * (double)act_rms[k];
          loss += dj * e * e;
        }
      }
    }
    if (loss < best_loss) {
      best_loss = loss;
      best_alpha = alpha;
    }
  }

  free(s_cand); free(u_cand); free(row_buf); free(dq_buf); free(q_buf); free(sc_buf);
  free(X_probe); free(X_rot_q); free(Y_ref);
  return best_alpha;
}

int euq_nvfp4_quantize(const float* W_f32, uint64_t N, uint64_t K,
                       const float* act_rms, const EuqNvfp4Opts* opts_in,
                       EuqNvfp4Matrix* out) {
  if (!W_f32 || !out || N == 0ull || K == 0ull || (K % 16ull) != 0ull) return -1;
  memset(out, 0, sizeof *out);

  EuqNvfp4Opts opts;
  if (opts_in) opts = *opts_in;
  else euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &opts);

  if (opts.hadamard_blk != 0u && opts.hadamard_blk != 16u &&
      opts.hadamard_blk != 64u && opts.hadamard_blk != 128u) return -1;
  if (opts.hadamard_blk > 0u && (K % (uint64_t)opts.hadamard_blk) != 0ull) return -1;
  if (check_finite_array(W_f32, (size_t)(N * K)) != 0) return -1;
  if (act_rms && check_valid_rms(act_rms, (size_t)K) != 0) return -1;

  float* W_mat = (opts.mode == EUQ_NVFP4_EUQ_PLUS && opts.hadamard_blk > 0u && opts.cd_iters > 0)
                   ? build_wht_matrix(opts.hadamard_blk) : NULL;

  float alpha = 0.0f;
  if (opts.mode == EUQ_NVFP4_EUQ_PLUS && act_rms) {
    if (opts.alpha_override >= 0.0f) alpha = opts.alpha_override;
    else alpha = nvfp4_search_alpha(W_f32, N, K, act_rms, &opts, W_mat);
  }

  uint8_t* qs     = (uint8_t*)calloc((size_t)(N * (K / 2ull)), 1u);
  uint8_t* scales = (uint8_t*)calloc((size_t)(N * (K / 16ull)), 1u);
  float*   cscale = (float*)malloc((size_t)K * sizeof(float));
  float*   u_vec  = (float*)malloc((size_t)K * sizeof(float));
  float*   row_b  = (float*)malloc((size_t)K * sizeof(float));
  if (!qs || !scales || !cscale || !u_vec || !row_b) {
    free(qs); free(scales); free(cscale); free(u_vec); free(row_b); free(W_mat);
    return -1;
  }

  if (euq_imix_channel_scales(act_rms, K, alpha, opts.s_min, opts.s_max, cscale) != 0) {
    free(qs); free(scales); free(cscale); free(u_vec); free(row_b); free(W_mat);
    return -1;
  }

  const float* u_ptr = NULL;
  if (opts.mode == EUQ_NVFP4_EUQ_PLUS && act_rms) {
    double u_mean = 0.0;
    for (uint64_t k = 0ull; k < K; k++) {
      double uj = ((double)act_rms[k] * (double)act_rms[k]) / ((double)cscale[k] * (double)cscale[k]);
      u_vec[k] = (float)uj;
      u_mean += uj;
    }
    u_mean /= (double)K;
    float u_floor = (float)(u_mean * 1e-6);
    for (uint64_t k = 0ull; k < K; k++) if (u_vec[k] < u_floor) u_vec[k] = u_floor;
    u_ptr = u_vec;
  }

  uint32_t hblk = (opts.mode == EUQ_NVFP4_EUQ_PLUS) ? opts.hadamard_blk : 0u;
  float gs = nvfp4_compute_global_scale(W_f32, N, K, cscale, hblk, opts.rht_seed, (uint32_t)opts.mode, row_b);

  for (uint64_t r = 0ull; r < N; r++) {
    const float* wr = W_f32 + (size_t)r * (size_t)K;
    for (uint64_t k = 0ull; k < K; k++) row_b[k] = wr[k] * cscale[k];
    if (hblk > 0u) (void)euq_imix_fwht_forward(row_b, K, hblk, opts.rht_seed);
    nvfp4_quant_row(row_b, u_ptr, W_mat, K, (uint32_t)opts.mode, hblk, gs,
                    opts.cd_iters,
                    qs + (size_t)r * (size_t)(K / 2ull),
                    scales + (size_t)r * (size_t)(K / 16ull), NULL);
  }

  free(u_vec);
  free(row_b);
  free(W_mat);

  out->N             = N;
  out->K             = K;
  out->mode          = (uint32_t)opts.mode;
  out->hadamard_blk  = hblk;
  out->rht_seed      = opts.rht_seed;
  out->global_scale  = gs;
  out->chosen_alpha  = alpha;
  out->effective_bpw = 4.5 + 32.0 / (double)(N * K);
  out->qs            = qs;
  out->scales        = scales;
  out->chan_scale    = cscale;
  return 0;
}

void euq_nvfp4_free(EuqNvfp4Matrix* m) {
  if (!m) return;
  free(m->qs);
  free(m->scales);
  free(m->chan_scale);
  memset(m, 0, sizeof *m);
}

static void nvfp4_dequant_row_rotated(const EuqNvfp4Matrix* m, uint64_t r, float* dst) {
  uint64_t ng = m->K / 16ull;
  const uint8_t* qr = m->qs + (size_t)r * (size_t)(m->K / 2ull);
  const uint8_t* sr = m->scales + (size_t)r * (size_t)ng;
  for (uint64_t g = 0ull; g < ng; g++) {
    float sc = euq_e4m3fn_u_to_f32(sr[g]) * m->global_scale;
    const uint8_t* pg = qr + (size_t)g * 8u;
    float* out = dst + (size_t)g * 16u;
    for (int i = 0; i < 8; i++) {
      uint8_t b = pg[i];
      out[2 * i + 0] = kFp4E2M1All[b & 0xFu] * sc;
      out[2 * i + 1] = kFp4E2M1All[b >> 4]   * sc;
    }
  }
}

int euq_nvfp4_dequant(const EuqNvfp4Matrix* m, float* dst_f32) {
  if (!m || !dst_f32 || !m->qs || !m->scales || !m->chan_scale) return -1;
  for (uint64_t r = 0ull; r < m->N; r++) {
    float* dr = dst_f32 + (size_t)r * (size_t)m->K;
    nvfp4_dequant_row_rotated(m, r, dr);
    if (m->hadamard_blk > 0u) {
      if (euq_imix_fwht_inverse(dr, m->K, m->hadamard_blk, m->rht_seed) != 0) return -1;
    }
    for (uint64_t k = 0ull; k < m->K; k++) {
      dr[k] /= m->chan_scale[k];
    }
  }
  return 0;
}

int euq_nvfp4_matmul_w4a16(const EuqNvfp4Matrix* m, const float* X, uint64_t M, float* Y) {
  if (!m || !X || !Y || M == 0ull) return -1;
  if (check_finite_array(X, (size_t)(M * m->K)) != 0) return -1;
  float* X_rot = (float*)malloc((size_t)(M * m->K) * sizeof(float));
  float* W_row = (float*)malloc((size_t)m->K * sizeof(float));
  if (!X_rot || !W_row) { free(X_rot); free(W_row); return -1; }

  for (uint64_t t = 0ull; t < M; t++) {
    const float* xt = X + (size_t)t * (size_t)m->K;
    float* xrt = X_rot + (size_t)t * (size_t)m->K;
    for (uint64_t k = 0ull; k < m->K; k++) xrt[k] = xt[k] / m->chan_scale[k];
    if (m->hadamard_blk > 0u) (void)euq_imix_fwht_forward(xrt, m->K, m->hadamard_blk, m->rht_seed);
  }
  for (uint64_t n = 0ull; n < m->N; n++) {
    nvfp4_dequant_row_rotated(m, n, W_row);
    for (uint64_t t = 0ull; t < M; t++) {
      const float* xrt = X_rot + (size_t)t * (size_t)m->K;
      double acc = 0.0;
      for (uint64_t k = 0ull; k < m->K; k++) acc += (double)W_row[k] * (double)xrt[k];
      Y[(size_t)t * (size_t)m->N + (size_t)n] = (float)acc;
    }
  }
  free(X_rot);
  free(W_row);
  return 0;
}

int euq_nvfp4_matmul_w4a4(const EuqNvfp4Matrix* m, const float* X, uint64_t M, float* Y) {
  if (!m || !X || !Y || M == 0ull) return -1;
  if (check_finite_array(X, (size_t)(M * m->K)) != 0) return -1;
  float* X_q   = (float*)malloc((size_t)(M * m->K) * sizeof(float));
  float* W_row = (float*)malloc((size_t)m->K * sizeof(float));
  if (!X_q || !W_row) { free(X_q); free(W_row); return -1; }

  // Transform activations: x' = x / chan_scale, then optional Block-FWHT
  float x_amax = 0.0f;
  for (uint64_t t = 0ull; t < M; t++) {
    const float* xt = X + (size_t)t * (size_t)m->K;
    float* xrt = X_q + (size_t)t * (size_t)m->K;
    for (uint64_t k = 0ull; k < m->K; k++) xrt[k] = xt[k] / m->chan_scale[k];
    if (m->hadamard_blk > 0u) (void)euq_imix_fwht_forward(xrt, m->K, m->hadamard_blk, m->rht_seed);
    for (uint64_t k = 0ull; k < m->K; k++) {
      float a = fabsf(xrt[k]);
      if (a > x_amax) x_amax = a;
    }
  }
  float denom = (m->mode == EUQ_NVFP4_STOCK_RTN)     ? (6.0f * 448.0f) :
                (m->mode == EUQ_NVFP4_FOUR_OVER_SIX) ? (4.0f * 448.0f) :
                                                       (3.5f * 448.0f);
  float x_gs = (x_amax > 1e-30f) ? (x_amax / denom) : 0.0f;

  uint64_t ng = m->K / 16ull;
  uint8_t qt[16], sb = 0u;
  for (uint64_t t = 0ull; t < M; t++) {
    float* xrt = X_q + (size_t)t * (size_t)m->K;
    for (uint64_t g = 0ull; g < ng; g++) {
      float* xg = xrt + g * 16ull;
      if (m->mode == EUQ_NVFP4_STOCK_RTN) {
        nvfp4_quant_blk16_rtn(xg, x_gs, qt, &sb, xg);
      } else if (m->mode == EUQ_NVFP4_FOUR_OVER_SIX) {
        nvfp4_quant_blk16_4over6(xg, x_gs, qt, &sb, xg);
      } else {
        nvfp4_quant_blk16_euq_plus(xg, NULL, x_gs, qt, &sb, xg);
      }
    }
  }

  for (uint64_t n = 0ull; n < m->N; n++) {
    nvfp4_dequant_row_rotated(m, n, W_row);
    for (uint64_t t = 0ull; t < M; t++) {
      const float* xrt = X_q + (size_t)t * (size_t)m->K;
      double acc = 0.0;
      for (uint64_t k = 0ull; k < m->K; k++) acc += (double)W_row[k] * (double)xrt[k];
      Y[(size_t)t * (size_t)m->N + (size_t)n] = (float)acc;
    }
  }

  free(X_q);
  free(W_row);
  return 0;
}

// ---- EUQ-iMix Drop-In `.eukc v1` LLM Matrix Packer --------------------------

static const int8_t* imix_get_cb16(uint32_t cb_id, float* out_norm, float* out_std_max) {
  switch (cb_id) {
    case EUQ_CB_NF4:      *out_norm = 127.0f; *out_std_max = 2.90f;   return EUQ_TABLE_NF4;
    case EUQ_CB_LM4:      *out_norm = 127.0f; *out_std_max = 2.7326f; return EUQ_TABLE_LM4;
    case EUQ_CB_FP4_E2M1: *out_norm = 12.0f;  *out_std_max = 3.00f;   return EUQ_TABLE_E2M1;
    case EUQ_CB_E3M0:     *out_norm = 64.0f;  *out_std_max = 3.10f;   return EUQ_TABLE_E3M0;
    default:              return NULL;
  }
}

// Exact bit-packers matching `src/euq_llm.c` 1:1
static void imix_pack32_h4(const uint8_t* u32, uint8_t* dst16) {
  for (int w = 0; w < 4; w++) {
    const uint8_t* u = u32 + w * 8;
    for (int b = 0; b < 4; b++) {
      dst16[w * 4 + b] = (uint8_t)((u[b] & 0xFu) | ((u[b + 4] & 0xFu) << 4));
    }
  }
}

static void imix_pack32_nf4(const uint8_t* c32, uint8_t* dst16) {
  for (int w = 0; w < 4; w++) {
    const uint8_t* c = c32 + w * 8;
    uint32_t word = 0u;
    for (int i = 0; i < 8; i++) word |= ((uint32_t)(c[i] & 0xFu) << (4 * i));
    imix_store_u32_le(dst16 + w * 4, word);
  }
}

static void imix_pack64_q2(const uint8_t* lo2, uint8_t* dst16) {
  for (int j = 0; j < 4; j++) {
    const uint8_t* c = lo2 + j * 16;
    uint32_t word = 0u;
    for (int i = 0; i < 4; i++) {
      word |= ((uint32_t)(c[i]      & 3u) << (4 * i));
      word |= ((uint32_t)(c[4 + i]  & 3u) << (4 * i + 2));
      word |= ((uint32_t)(c[8 + i]  & 3u) << (16 + 4 * i));
      word |= ((uint32_t)(c[12 + i] & 3u) << (16 + 4 * i + 2));
    }
    imix_store_u32_le(dst16 + j * 4, word);
  }
}

static void imix_pack64_q3h_hi(const uint8_t* idx64, uint8_t* dst8) {
  for (int half = 0; half < 2; half++) {
    uint32_t h = 0u;
    for (int blk16 = 0; blk16 < 2; blk16++) {
      const uint8_t* c = idx64 + half * 32 + blk16 * 16;
      uint32_t h16 = 0u;
      for (int i = 0; i < 4; i++) {
        h16 |= ((uint32_t)((c[i]      >> 2) & 1u) << (4 * i + 2));
        h16 |= ((uint32_t)((c[4 + i]  >> 2) & 1u) << (4 * i + 3));
        h16 |= ((uint32_t)((c[8 + i]  >> 2) & 1u) << (4 * i + 0));
        h16 |= ((uint32_t)((c[12 + i] >> 2) & 1u) << (4 * i + 1));
      }
      h |= (h16 << (16 * blk16));
    }
    imix_store_u32_le(dst8 + half * 4, h);
  }
}

static void imix_pack64_q25h_qm(const uint8_t* zone32, uint8_t* dst4) {
  uint32_t qm = 0u;
  for (int q = 0; q < 8; q++) {
    qm |= ((uint32_t)(zone32[2 * q]     & 1u) << q);
    qm |= ((uint32_t)(zone32[2 * q + 1] & 1u) << (8 + q));
  }
  for (int q = 0; q < 8; q++) {
    qm |= ((uint32_t)(zone32[16 + 2 * q]     & 1u) << (16 + q));
    qm |= ((uint32_t)(zone32[16 + 2 * q + 1] & 1u) << (24 + q));
  }
  imix_store_u32_le(dst4, qm);
}

// Dense FP16 scale search helpers for EUQ-iMix LLM groups
static void imix_quant_group_cb16(const float* x, const float* ug, uint32_t G,
                                  uint32_t cb_id, uint8_t* idx_out, uint16_t* sc_out,
                                  float* dq_out) {
  float cb_norm = 127.0f, std_max = 2.7326f;
  const int8_t* cb = imix_get_cb16(cb_id, &cb_norm, &std_max);
  double ss = 0.0;
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i];
    ss += (double)v * (double)v;
    float a = fabsf(v);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f || !cb) {
    *sc_out = 0u;
    memset(idx_out, 0, G);
    if (dq_out) memset(dq_out, 0, (size_t)G * sizeof(float));
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  float levels[16];
  for (int c = 0; c < 16; c++) levels[c] = (float)cb[c] / cb_norm;

  float cands[12];
  cands[0]  = rms * std_max * 0.78f;
  cands[1]  = rms * std_max * 0.85f;
  cands[2]  = rms * std_max * 0.91f;
  cands[3]  = rms * std_max * 0.96f;
  cands[4]  = rms * std_max * 1.00f;
  cands[5]  = rms * std_max * 1.05f;
  cands[6]  = rms * std_max * 1.12f;
  cands[7]  = rms * std_max * 1.20f;
  cands[8]  = amax * 0.82f;
  cands[9]  = amax * 0.90f;
  cands[10] = amax * 0.96f;
  cands[11] = amax * 1.00f;

  uint16_t best_h = euq_f32_to_f16(amax);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 12; ci++) {
    uint16_t h16 = euq_f32_to_f16(cands[ci]);
    float sc = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
      float xn = x[i] * inv;
      float md = FLT_MAX, bv = 0.0f;
      for (int c = 0; c < 16; c++) {
        float diff = fabsf(xn - levels[c]);
        if (diff < md) { md = diff; bv = levels[c]; }
      }
      double d = (double)x[i] - (double)(bv * sc);
      double w = ug ? (double)ug[i] : 1.0;
      err += w * d * d;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float xn = x[i] * inv;
    float md = FLT_MAX;
    uint8_t bi = 0u;
    for (int c = 0; c < 16; c++) {
      float diff = fabsf(xn - levels[c]);
      if (diff < md) { md = diff; bi = (uint8_t)c; }
    }
    idx_out[i] = bi;
    if (dq_out) dq_out[i] = levels[bi] * sc;
  }
}

static void imix_quant_group_h4(const float* x, const float* ug, uint32_t G,
                                uint8_t* u_out, uint16_t* sc_out, float* dq_out) {
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float a = fabsf(x[i]);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(u_out, 8, G);
    if (dq_out) memset(dq_out, 0, (size_t)G * sizeof(float));
    return;
  }
  static const float kClip[10] = { 0.70f, 0.76f, 0.81f, 0.85f, 0.89f, 0.92f, 0.95f, 0.98f, 1.00f, 1.04f };
  uint16_t best_h = euq_f32_to_f16(amax / 7.5f);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 10; ci++) {
    uint16_t h16 = euq_f32_to_f16((amax * kClip[ci]) / 7.5f);
    float sc = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
      long q = lrintf(x[i] * inv);
      if (q < -8L) q = -8L;
      if (q >  7L) q =  7L;
      double d = (double)x[i] - (double)q * (double)sc;
      double w = ug ? (double)ug[i] : 1.0;
      err += w * d * d;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    long q = lrintf(x[i] * inv);
    if (q < -8L) q = -8L;
    if (q >  7L) q =  7L;
    u_out[i] = (uint8_t)(q + 8L);
    if (dq_out) dq_out[i] = (float)q * sc;
  }
}

static void imix_quant_group_q3h(const float* x, const float* ug, uint32_t G,
                                 uint8_t* idx_out, uint16_t* sc_out, float* dq_out) {
  double ss = 0.0;
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i];
    ss += (double)v * (double)v;
    float a = fabsf(v);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(idx_out, 3, G);
    if (dq_out) memset(dq_out, 0, (size_t)G * sizeof(float));
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  float levels[8];
  for (int c = 0; c < 8; c++) levels[c] = (float)EUQ_TABLE_LM3[c] / 127.0f;

  static const float kMult[10] = { 1.70f, 1.85f, 2.00f, 2.12f, 2.25f, 2.40f, 2.60f, 2.85f, 3.10f, 3.40f };
  uint16_t best_h = euq_f32_to_f16(rms * 2.15f);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 10; ci++) {
    uint16_t h16 = euq_f32_to_f16(rms * kMult[ci]);
    float sc = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
      float xn = x[i] * inv;
      float md = FLT_MAX, bv = 0.0f;
      for (int c = 0; c < 8; c++) {
        float diff = fabsf(xn - levels[c]);
        if (diff < md) { md = diff; bv = levels[c]; }
      }
      double d = (double)x[i] - (double)(bv * sc);
      double w = ug ? (double)ug[i] : 1.0;
      err += w * d * d;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float xn = x[i] * inv;
    float md = FLT_MAX;
    uint8_t bi = 0u;
    for (int c = 0; c < 8; c++) {
      float diff = fabsf(xn - levels[c]);
      if (diff < md) { md = diff; bi = (uint8_t)c; }
    }
    idx_out[i] = bi;
    if (dq_out) dq_out[i] = levels[bi] * sc;
  }
}

static void imix_quant_group_q25h(const float* x, const float* ug, uint32_t G,
                                  uint8_t* lo2_out, uint8_t* zone_out,
                                  uint16_t* sc_out, float* dq_out) {
  double ss = 0.0;
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i];
    ss += (double)v * (double)v;
    float a = fabsf(v);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(lo2_out, 1, G);
    memset(zone_out, 0, G / 2u);
    if (dq_out) memset(dq_out, 0, (size_t)G * sizeof(float));
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  float cin[4], cout[4];
  for (int c = 0; c < 4; c++) {
    cin[c]  = (float)EUQ_TABLE_Q25_INNER[c] / 127.0f;
    cout[c] = (float)EUQ_TABLE_Q25_OUTER[c] / 127.0f;
  }
  static const float kMult[9] = { 1.70f, 1.90f, 2.08f, 2.25f, 2.45f, 2.70f, 3.00f, 3.30f, 3.65f };
  uint16_t best_h = euq_f32_to_f16(rms * 2.20f);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 9; ci++) {
    uint16_t h16 = euq_f32_to_f16(rms * kMult[ci]);
    float sc = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t p = 0u; p < G; p += 2u) {
      float x0 = x[p] * inv, x1 = x[p + 1u] * inv;
      double w0 = ug ? (double)ug[p] : 1.0;
      double w1 = ug ? (double)ug[p + 1u] : 1.0;
      double md0_in = DBL_MAX, md1_in = DBL_MAX, md0_out = DBL_MAX, md1_out = DBL_MAX;
      for (int c = 0; c < 4; c++) {
        double d0 = (double)(x0 - cin[c]);  if (d0 * d0 < md0_in)  md0_in  = d0 * d0;
        double d1 = (double)(x1 - cin[c]);  if (d1 * d1 < md1_in)  md1_in  = d1 * d1;
        d0        = (double)(x0 - cout[c]); if (d0 * d0 < md0_out) md0_out = d0 * d0;
        d1        = (double)(x1 - cout[c]); if (d1 * d1 < md1_out) md1_out = d1 * d1;
      }
      double e_in  = w0 * md0_in  + w1 * md1_in;
      double e_out = w0 * md0_out + w1 * md1_out;
      err += ((e_out < e_in) ? e_out : e_in) * (double)sc * (double)sc;
    }
    if (err < best_e) { best_e = err; best_h = h16; }
  }
  *sc_out = best_h;
  float sc = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t p = 0u; p < G; p += 2u) {
    float x0 = x[p] * inv, x1 = x[p + 1u] * inv;
    double w0 = ug ? (double)ug[p] : 1.0;
    double w1 = ug ? (double)ug[p + 1u] : 1.0;
    uint8_t i0_in = 0u, i1_in = 0u, i0_out = 0u, i1_out = 0u;
    double d0_in = DBL_MAX, d1_in = DBL_MAX, d0_out = DBL_MAX, d1_out = DBL_MAX;
    for (int c = 0; c < 4; c++) {
      double t = (double)(x0 - cin[c]);  if (t * t < d0_in)  { d0_in  = t * t; i0_in  = (uint8_t)c; }
      t        = (double)(x1 - cin[c]);  if (t * t < d1_in)  { d1_in  = t * t; i1_in  = (uint8_t)c; }
      t        = (double)(x0 - cout[c]); if (t * t < d0_out) { d0_out = t * t; i0_out = (uint8_t)c; }
      t        = (double)(x1 - cout[c]); if (t * t < d1_out) { d1_out = t * t; i1_out = (uint8_t)c; }
    }
    if (w0 * d0_out + w1 * d1_out < w0 * d0_in + w1 * d1_in) {
      zone_out[p >> 1] = 1u; lo2_out[p] = i0_out; lo2_out[p + 1u] = i1_out;
      if (dq_out) { dq_out[p] = cout[i0_out] * sc; dq_out[p + 1u] = cout[i1_out] * sc; }
    } else {
      zone_out[p >> 1] = 0u; lo2_out[p] = i0_in;  lo2_out[p + 1u] = i1_in;
      if (dq_out) { dq_out[p] = cin[i0_in] * sc;   dq_out[p + 1u] = cin[i1_in] * sc; }
    }
  }
}

// Quantize one already-scaled-and-rotated row for EUQ-iMix LLM formats (+ iMix-CD!)
static void imix_quant_llm_row(
    const float* row_rot, const float* u_row, const float* W_mat, uint64_t K,
    const EuqLlmSpec* spec, int cd_iters,
    uint8_t* code_buf, uint8_t* zone_buf, uint16_t* sc_h16, float* dq_rot) {
  uint32_t G = spec->group_size;
  uint64_t ng = K / (uint64_t)G;
  uint32_t hblk = spec->hadamard_blk;

  if (spec->fmt == EUQ_FMT_Q8_SPLIT) {
    for (uint64_t g = 0ull; g < ng; g++) {
      const float* xg = row_rot + g * (uint64_t)G;
      float amax = 0.0f;
      for (uint32_t i = 0u; i < G; i++) { float a = fabsf(xg[i]); if (a > amax) amax = a; }
      uint16_t h16 = euq_f32_to_f16(amax / 127.0f);
      float sc = euq_f16_to_f32(h16);
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      sc_h16[g] = h16;
      for (uint32_t i = 0u; i < G; i++) {
        long q = lrintf(xg[i] * inv);
        if (q < -127L) q = -127L;
        if (q >  127L) q =  127L;
        code_buf[g * (uint64_t)G + i] = (uint8_t)(int8_t)q;
        dq_rot[g * (uint64_t)G + i]   = (float)q * sc;
      }
    }
    return;
  }

  for (uint64_t g = 0ull; g < ng; g++) {
    const float* xg = row_rot + g * (uint64_t)G;
    const float* ug = (hblk == 0u && u_row) ? (u_row + g * (uint64_t)G) : NULL;
    uint16_t h16 = 0u;
    if (spec->fmt == EUQ_FMT_H4_SWIZZLE) {
      imix_quant_group_h4(xg, ug, G, code_buf + g * (uint64_t)G, &h16, dq_rot + g * (uint64_t)G);
    } else if (spec->fmt == EUQ_FMT_NF4_PRMT) {
      imix_quant_group_cb16(xg, ug, G, spec->codebook_id,
                            code_buf + g * (uint64_t)G, &h16, dq_rot + g * (uint64_t)G);
    } else if (spec->fmt == EUQ_FMT_Q3H) {
      imix_quant_group_q3h(xg, ug, G, code_buf + g * (uint64_t)G, &h16, dq_rot + g * (uint64_t)G);
    } else if (spec->fmt == EUQ_FMT_Q25H) {
      imix_quant_group_q25h(xg, ug, G, code_buf + g * (uint64_t)G,
                            zone_buf + g * (uint64_t)(G / 2u), &h16, dq_rot + g * (uint64_t)G);
    }
    sc_h16[g] = h16;
  }

  if (hblk > 0u && u_row && W_mat && cd_iters > 0) {
    float c_sc[128];
    if (spec->fmt == EUQ_FMT_H4_SWIZZLE) {
      float h4_lv[16];
      for (int c = 0; c < 16; c++) h4_lv[c] = (float)(c - 8);
      for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
        for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
        imix_cd_1d_block(row_rot + off, u_row + off, W_mat, hblk,
                         h4_lv, 16u, c_sc, code_buf + off, dq_rot + off, cd_iters);
      }
    } else if (spec->fmt == EUQ_FMT_NF4_PRMT) {
      float cb_norm = 127.0f, std_max = 2.7326f;
      const int8_t* cb = imix_get_cb16(spec->codebook_id, &cb_norm, &std_max);
      if (cb) {
        float lv[16];
        for (int c = 0; c < 16; c++) lv[c] = (float)cb[c] / cb_norm;
        for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
          for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
          imix_cd_1d_block(row_rot + off, u_row + off, W_mat, hblk,
                           lv, 16u, c_sc, code_buf + off, dq_rot + off, cd_iters);
        }
      }
    } else if (spec->fmt == EUQ_FMT_Q3H) {
      float lv[8];
      for (int c = 0; c < 8; c++) lv[c] = (float)EUQ_TABLE_LM3[c] / 127.0f;
      for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
        for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
        imix_cd_1d_block(row_rot + off, u_row + off, W_mat, hblk,
                         lv, 8u, c_sc, code_buf + off, dq_rot + off, cd_iters);
      }
    } else if (spec->fmt == EUQ_FMT_Q25H) {
      float cin[4], cout[4];
      for (int c = 0; c < 4; c++) {
        cin[c]  = (float)EUQ_TABLE_Q25_INNER[c] / 127.0f;
        cout[c] = (float)EUQ_TABLE_Q25_OUTER[c] / 127.0f;
      }
      for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
        for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
        imix_cd_q25h_block(row_rot + off, u_row + off, W_mat, hblk,
                           cin, cout, c_sc, code_buf + off, zone_buf + (off >> 1),
                           dq_rot + off, cd_iters);
      }
    }
  }
}

static float imix_llm_search_alpha(
    const float* W_f32, uint64_t N, uint64_t K, const float* act_rms,
    const EuqLlmSpec* spec, const EuqImixOpts* opts, const float* W_mat) {
  if (!act_rms) return 0.0f;
  double dsum = 0.0, dsum2 = 0.0;
  for (uint64_t k = 0ull; k < K; k++) {
    double d = (double)act_rms[k] * (double)act_rms[k];
    dsum += d; dsum2 += d * d;
  }
  double dmean = dsum / (double)K;
  double dvar = dsum2 / (double)K - dmean * dmean;
  if (dmean <= 1e-24 || (dvar <= 0.0) || (sqrt(dvar) / dmean) < 0.35) return 0.0f;

  static const float kAlphas[7] = { 0.00f, 0.15f, 0.30f, 0.50f, 0.65f, 0.80f, 1.00f };
  uint64_t n_samp = (N < 32ull) ? N : 32ull;
  uint64_t stride = N / n_samp;
  if (stride == 0ull) stride = 1ull;

  uint64_t ng = K / (uint64_t)spec->group_size;
  float*    s_cand  = (float*)malloc((size_t)K * sizeof(float));
  float*    u_cand  = (float*)malloc((size_t)K * sizeof(float));
  float*    row_buf = (float*)malloc((size_t)K * sizeof(float));
  float*    dq_buf  = (float*)malloc((size_t)K * sizeof(float));
  uint8_t*  c_buf   = (uint8_t*)malloc((size_t)K);
  uint8_t*  z_buf   = (uint8_t*)malloc((size_t)(K / 2ull));
  uint16_t* sc_buf  = (uint16_t*)malloc((size_t)ng * sizeof(uint16_t));
  if (!s_cand || !u_cand || !row_buf || !dq_buf || !c_buf || !z_buf || !sc_buf) {
    free(s_cand); free(u_cand); free(row_buf); free(dq_buf); free(c_buf); free(z_buf); free(sc_buf);
    return 0.0f;
  }

  float best_alpha = 0.0f;
  double best_loss = DBL_MAX;

  for (int ai = 0; ai < 7; ai++) {
    float alpha = kAlphas[ai];
    if (euq_imix_channel_scales(act_rms, K, alpha, opts->s_min, opts->s_max, s_cand) != 0) continue;
    double u_mean = 0.0;
    for (uint64_t k = 0ull; k < K; k++) {
      double uj = ((double)act_rms[k] * (double)act_rms[k]) / ((double)s_cand[k] * (double)s_cand[k]);
      u_cand[k] = (float)uj;
      u_mean += uj;
    }
    u_mean /= (double)K;
    float u_floor = (float)(u_mean * 1e-6);
    for (uint64_t k = 0ull; k < K; k++) if (u_cand[k] < u_floor) u_cand[k] = u_floor;

    double loss = 0.0;
    for (uint64_t si = 0ull; si < n_samp; si++) {
      const float* wr = W_f32 + (size_t)(si * stride) * (size_t)K;
      for (uint64_t k = 0ull; k < K; k++) row_buf[k] = wr[k] * s_cand[k];
      if (spec->hadamard_blk > 0u) (void)euq_fwht_forward(row_buf, K, spec->hadamard_blk, spec->rht_seed);
      imix_quant_llm_row(row_buf, u_cand, W_mat, K, spec, opts->cd_iters, c_buf, z_buf, sc_buf, dq_buf);
      if (spec->hadamard_blk > 0u) (void)euq_fwht_inverse(dq_buf, K, spec->hadamard_blk, spec->rht_seed);
      for (uint64_t k = 0ull; k < K; k++) {
        double wh = (double)dq_buf[k] / (double)s_cand[k];
        double e  = (double)wr[k] - wh;
        double dj = (double)act_rms[k] * (double)act_rms[k];
        loss += dj * e * e;
      }
    }
    if (loss < best_loss) { best_loss = loss; best_alpha = alpha; }
  }

  free(s_cand); free(u_cand); free(row_buf); free(dq_buf); free(c_buf); free(z_buf); free(sc_buf);
  return best_alpha;
}

void euq_imix_opts_default(EuqImixOpts* opts) {
  if (!opts) return;
  opts->alpha_override = -1.0f;
  opts->s_min          = 0.125f;
  opts->s_max          = 64.0f;
  opts->cd_iters       = 3;
  opts->w4a4_mode      = 0;
}

int euq_imix_pack_llm_matrix(const float* W_f32, uint64_t N, uint64_t K,
                             const float* act_rms, const EuqLlmSpec* spec,
                             const EuqImixOpts* opts_in, uint8_t* dst, size_t dst_cap,
                             float* out_chan_scale, EuqImixStats* out_stats) {
  EuqLlmLayout L;
  if (!W_f32 || !dst || euq_llm_mat_layout(spec, N, K, &L) != 0) return -1;
  if ((uint64_t)dst_cap < L.total_bytes) return -1;
  if (check_finite_array(W_f32, (size_t)(N * K)) != 0) return -1;
  if (act_rms && check_valid_rms(act_rms, (size_t)K) != 0) return -1;

  EuqImixOpts opts;
  if (opts_in) opts = *opts_in;
  else euq_imix_opts_default(&opts);

  memset(dst, 0, (size_t)L.total_bytes);

  float* W_mat = (spec->hadamard_blk > 0u && act_rms && opts.cd_iters > 0)
                   ? build_wht_matrix(spec->hadamard_blk) : NULL;

  float alpha = 0.0f;
  if (act_rms) {
    if (opts.alpha_override >= 0.0f) alpha = opts.alpha_override;
    else alpha = imix_llm_search_alpha(W_f32, N, K, act_rms, spec, &opts, W_mat);
  }

  uint32_t G = spec->group_size;
  uint64_t ng = K / (uint64_t)G;
  int pair_gu = ((spec->flags & EUQ_TFLAG_PAIR_GATE_UP) != 0u);

  float*    s_vec    = (float*)malloc((size_t)K * sizeof(float));
  float*    u_vec    = (float*)malloc((size_t)K * sizeof(float));
  float*    row_buf  = (float*)malloc((size_t)K * sizeof(float));
  float*    dq_buf   = (float*)malloc((size_t)K * sizeof(float));
  uint8_t*  code_buf = (uint8_t*)malloc((size_t)K);
  uint8_t*  zone_buf = (uint8_t*)malloc((size_t)(K / 2ull));
  uint16_t* sc_h16   = (uint16_t*)malloc((size_t)ng * sizeof(uint16_t));
  if (!s_vec || !u_vec || !row_buf || !dq_buf || !code_buf || !zone_buf || !sc_h16) {
    free(s_vec); free(u_vec); free(row_buf); free(dq_buf);
    free(code_buf); free(zone_buf); free(sc_h16); free(W_mat);
    return -1;
  }

  if (euq_imix_channel_scales(act_rms, K, alpha, opts.s_min, opts.s_max, s_vec) != 0) {
    free(s_vec); free(u_vec); free(row_buf); free(dq_buf);
    free(code_buf); free(zone_buf); free(sc_h16); free(W_mat);
    return -1;
  }
  if (out_chan_scale) memcpy(out_chan_scale, s_vec, (size_t)K * sizeof(float));

  const float* u_ptr = NULL;
  if (act_rms) {
    double u_mean = 0.0;
    for (uint64_t k = 0ull; k < K; k++) {
      double uj = ((double)act_rms[k] * (double)act_rms[k]) / ((double)s_vec[k] * (double)s_vec[k]);
      u_vec[k] = (float)uj;
      u_mean += uj;
    }
    u_mean /= (double)K;
    float u_floor = (float)(u_mean * 1e-6);
    for (uint64_t k = 0ull; k < K; k++) if (u_vec[k] < u_floor) u_vec[k] = u_floor;
    u_ptr = u_vec;
  }

  uint8_t* p0 = dst + L.plane_off[0];
  uint8_t* p1 = dst + L.plane_off[1];
  uint8_t* p2 = (L.n_planes == 3u) ? (dst + L.plane_off[2]) : NULL;

  double w_sig = 0.0, w_err = 0.0, u_sig = 0.0, u_err = 0.0;

  for (uint64_t r = 0ull; r < N; r++) {
    const float* wr = W_f32 + (size_t)r * (size_t)K;
    for (uint64_t k = 0ull; k < K; k++) row_buf[k] = wr[k] * s_vec[k];
    if (spec->hadamard_blk > 0u) {
      if (euq_fwht_forward(row_buf, K, spec->hadamard_blk, spec->rht_seed) != 0) {
        free(s_vec); free(u_vec); free(row_buf); free(dq_buf);
        free(code_buf); free(zone_buf); free(sc_h16); free(W_mat);
        return -1;
      }
    }

    imix_quant_llm_row(row_buf, u_ptr, W_mat, K, spec, opts.cd_iters,
                       code_buf, zone_buf, sc_h16, dq_buf);

    // Emit bit-exact split-plane bytes matching `src/euq_llm.c`
    if (spec->fmt == EUQ_FMT_Q8_SPLIT) {
      int8_t* qrow = (int8_t*)(p0 + r * K);
      for (uint64_t g = 0ull; g < ng; g++) imix_store_u16_le(p1 + (r * ng + g) * 2ull, sc_h16[g]);
      memcpy(qrow, code_buf, (size_t)K);
    } else if (spec->fmt == EUQ_FMT_H4_SWIZZLE || spec->fmt == EUQ_FMT_NF4_PRMT) {
      for (uint64_t g = 0ull; g < ng; g++) {
        if (pair_gu) imix_store_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull, sc_h16[g]);
        else         imix_store_u16_le(p1 + (r * ng + g) * 2ull, sc_h16[g]);
      }
      if (pair_gu) {
        uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
        for (uint64_t t = 0ull; t < n_st; t++) {
          uint8_t* st_dst = p0 + (j * n_st + t) * 256ull + half * 128ull;
          for (uint64_t b = 0ull; b < 8ull; b++) {
            const uint8_t* src32 = code_buf + t * 256ull + b * 32ull;
            if (spec->fmt == EUQ_FMT_H4_SWIZZLE) imix_pack32_h4(src32, st_dst + b * 16ull);
            else                                 imix_pack32_nf4(src32, st_dst + b * 16ull);
          }
        }
      } else {
        uint8_t* rdst = p0 + r * (K / 2ull);
        for (uint64_t b = 0ull; b < K / 32ull; b++) {
          if (spec->fmt == EUQ_FMT_H4_SWIZZLE) imix_pack32_h4(code_buf + b * 32ull, rdst + b * 16ull);
          else                                 imix_pack32_nf4(code_buf + b * 32ull, rdst + b * 16ull);
        }
      }
    } else if (spec->fmt == EUQ_FMT_Q3H) {
      for (uint64_t g = 0ull; g < ng; g++) {
        if (pair_gu) imix_store_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull, sc_h16[g]);
        else         imix_store_u16_le(p1 + (r * ng + g) * 2ull, sc_h16[g]);
      }
      if (pair_gu) {
        uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
        for (uint64_t t = 0ull; t < n_st; t++) {
          uint8_t* q2_dst = p0 + (j * n_st + t) * 128ull + half * 64ull;
          uint8_t* q1_dst = p2 + (j * n_st + t) * 64ull  + half * 32ull;
          for (uint64_t b = 0ull; b < 4ull; b++) {
            const uint8_t* c64 = code_buf + t * 256ull + b * 64ull;
            imix_pack64_q2(c64, q2_dst + b * 16ull);
            imix_pack64_q3h_hi(c64, q1_dst + b * 8ull);
          }
        }
      } else {
        uint8_t* q2_row = p0 + r * (K / 4ull);
        uint8_t* q1_row = p2 + r * (K / 8ull);
        for (uint64_t b = 0ull; b < K / 64ull; b++) {
          imix_pack64_q2(code_buf + b * 64ull, q2_row + b * 16ull);
          imix_pack64_q3h_hi(code_buf + b * 64ull, q1_row + b * 8ull);
        }
      }
    } else if (spec->fmt == EUQ_FMT_Q25H) {
      for (uint64_t g = 0ull; g < ng; g++) {
        if (pair_gu) imix_store_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull, sc_h16[g]);
        else         imix_store_u16_le(p1 + (r * ng + g) * 2ull, sc_h16[g]);
      }
      if (pair_gu) {
        uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
        for (uint64_t t = 0ull; t < n_st; t++) {
          uint8_t* q2_dst = p0 + (j * n_st + t) * 128ull + half * 64ull;
          uint8_t* qm_dst = p2 + (j * n_st + t) * 32ull  + half * 16ull;
          for (uint64_t b = 0ull; b < 4ull; b++) {
            imix_pack64_q2(code_buf + t * 256ull + b * 64ull, q2_dst + b * 16ull);
            imix_pack64_q25h_qm(zone_buf + t * 128ull + b * 32ull, qm_dst + b * 4ull);
          }
        }
      } else {
        uint8_t* q2_row = p0 + r * (K / 4ull);
        uint8_t* qm_row = p2 + r * (K / 16ull);
        for (uint64_t b = 0ull; b < K / 64ull; b++) {
          imix_pack64_q2(code_buf + b * 64ull, q2_row + b * 16ull);
          imix_pack64_q25h_qm(zone_buf + b * 32ull, qm_row + b * 4ull);
        }
      }
    }

    if (out_stats) {
      if (spec->hadamard_blk > 0u) (void)euq_fwht_inverse(dq_buf, K, spec->hadamard_blk, spec->rht_seed);
      for (uint64_t k = 0ull; k < K; k++) {
        double wt = (double)wr[k];
        double wh = (double)dq_buf[k] / (double)s_vec[k];
        double e  = wt - wh;
        double dj = act_rms ? ((double)act_rms[k] * (double)act_rms[k]) : 1.0;
        w_sig += dj * wt * wt;
        w_err += dj * e * e;
        u_sig += wt * wt;
        u_err += e * e;
      }
    }
  }

  if (out_stats) {
    out_stats->chosen_alpha       = alpha;
    out_stats->effective_bpw      = L.effective_bpw;
    out_stats->weighted_mse       = w_err;
    out_stats->weighted_sqnr_db   = (w_err > 1e-30) ? (10.0 * log10((w_sig + 1e-30) / w_err)) : 99.0;
    out_stats->unweighted_sqnr_db = (u_err > 1e-30) ? (10.0 * log10((u_sig + 1e-30) / u_err)) : 99.0;
  }

  free(s_vec); free(u_vec); free(row_buf); free(dq_buf);
  free(code_buf); free(zone_buf); free(sc_h16); free(W_mat);
  return 0;
}

void euq_imix_eval_output(const float* Y_ref, const float* Y_hat, size_t n,
                          double effective_bpw, EuqLlmQuality* out) {
  euq_llm_eval_array(Y_ref, Y_hat, n, effective_bpw, out);
}

// ---- Row-Level iMix-CD Refinement & Compact EIMX v1 Loader ------------------

float* euq_imix_build_wht_matrix(uint32_t B) {
  return build_wht_matrix(B);
}

void euq_imix_refine_row_u(const float* row_rot, uint64_t K, const float* u_row,
                           const float* W_mat, const EuqLlmSpec* spec,
                           const uint16_t* sc_h16, uint8_t* code_buf,
                           uint8_t* zone_buf, int cd_iters, float* dq_rot_out) {
  if (!row_rot || !spec || !sc_h16 || !code_buf || K == 0ull) return;
  uint32_t G = spec->group_size;
  uint32_t hblk = spec->hadamard_blk;
  if (G == 0u || (K % (uint64_t)G) != 0ull) return;
  if (hblk != 0u && ((hblk != 16u && hblk != 64u && hblk != 128u) ||
                     (K % (uint64_t)hblk) != 0ull)) return;

  float* dq = dq_rot_out ? dq_rot_out : (float*)malloc((size_t)K * sizeof(float));
  if (!dq) return;

  // Reconstruct initial rotated dequant values
  if (spec->fmt == EUQ_FMT_H4_SWIZZLE) {
    for (uint64_t k = 0ull; k < K; k++) {
      float sc = euq_f16_to_f32(sc_h16[k / G]);
      dq[k] = (float)((int)code_buf[k] - 8) * sc;
    }
    if (hblk > 0u && u_row && W_mat && cd_iters > 0) {
      float h4_lv[16], c_sc[128];
      for (int c = 0; c < 16; c++) h4_lv[c] = (float)(c - 8);
      for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
        for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
        imix_cd_1d_block(row_rot + off, u_row + off, W_mat, hblk,
                         h4_lv, 16u, c_sc, code_buf + off, dq + off, cd_iters);
      }
    }
  } else if (spec->fmt == EUQ_FMT_NF4_PRMT) {
    float cb_norm = 127.0f, std_max = 2.7326f;
    const int8_t* cb = imix_get_cb16(spec->codebook_id, &cb_norm, &std_max);
    if (cb) {
      float lv[16];
      for (int c = 0; c < 16; c++) lv[c] = (float)cb[c] / cb_norm;
      for (uint64_t k = 0ull; k < K; k++) {
        dq[k] = lv[code_buf[k] & 15u] * euq_f16_to_f32(sc_h16[k / G]);
      }
      if (hblk > 0u && u_row && W_mat && cd_iters > 0) {
        float c_sc[128];
        for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
          for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
          imix_cd_1d_block(row_rot + off, u_row + off, W_mat, hblk,
                           lv, 16u, c_sc, code_buf + off, dq + off, cd_iters);
        }
      }
    }
  } else if (spec->fmt == EUQ_FMT_Q3H) {
    float lv[8];
    for (int c = 0; c < 8; c++) lv[c] = (float)EUQ_TABLE_LM3[c] / 127.0f;
    for (uint64_t k = 0ull; k < K; k++) {
      dq[k] = lv[code_buf[k] & 7u] * euq_f16_to_f32(sc_h16[k / G]);
    }
    if (hblk > 0u && u_row && W_mat && cd_iters > 0) {
      float c_sc[128];
      for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
        for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
        imix_cd_1d_block(row_rot + off, u_row + off, W_mat, hblk,
                         lv, 8u, c_sc, code_buf + off, dq + off, cd_iters);
      }
    }
  } else if (spec->fmt == EUQ_FMT_Q25H && zone_buf) {
    float cin[4], cout[4];
    for (int c = 0; c < 4; c++) {
      cin[c]  = (float)EUQ_TABLE_Q25_INNER[c] / 127.0f;
      cout[c] = (float)EUQ_TABLE_Q25_OUTER[c] / 127.0f;
    }
    for (uint64_t k = 0ull; k < K; k++) {
      uint8_t z = zone_buf[k >> 1] & 1u;
      float sc = euq_f16_to_f32(sc_h16[k / G]);
      dq[k] = (z ? cout[code_buf[k] & 3u] : cin[code_buf[k] & 3u]) * sc;
    }
    if (hblk > 0u && u_row && W_mat && cd_iters > 0) {
      float c_sc[128];
      for (uint64_t off = 0ull; off < K; off += (uint64_t)hblk) {
        for (uint32_t k = 0u; k < hblk; k++) c_sc[k] = euq_f16_to_f32(sc_h16[(off + k) / G]);
        imix_cd_q25h_block(row_rot + off, u_row + off, W_mat, hblk,
                           cin, cout, c_sc, code_buf + off, zone_buf + (off >> 1),
                           dq + off, cd_iters);
      }
    }
  }

  if (!dq_rot_out) free(dq);
}

static int imx_read_rms_to_u(FILE* fp, size_t n, float** out_u) {
  float* arr = (float*)malloc(n * sizeof(float));
  if (!arr) return -1;
  if (fread(arr, sizeof(float), n, fp) != n) { free(arr); return -1; }
  double sum = 0.0;
  for (size_t i = 0u; i < n; i++) {
    if (!isfinite(arr[i]) || arr[i] < 0.0f) { free(arr); return -1; }
    double u = (double)arr[i] * (double)arr[i];
    arr[i] = (float)u;
    sum += u;
  }
  double mean = (n > 0u) ? (sum / (double)n) : 1.0;
  float u_floor = (float)(mean * 1e-6);
  for (size_t i = 0u; i < n; i++) {
    if (arr[i] < u_floor) arr[i] = u_floor;
  }
  *out_u = arr;
  return 0;
}

int euq_imatrix_load(const char* path, EuqImatrix* out, char* err, size_t err_cap) {
  if (!path || !out) {
    if (err && err_cap) snprintf(err, err_cap, "invalid NULL imatrix arg");
    return -1;
  }
  memset(out, 0, sizeof *out);
  FILE* fp = fopen(path, "rb");
  if (!fp) {
    if (err && err_cap) snprintf(err, err_cap, "cannot open imatrix '%s'", path);
    return -1;
  }
  uint32_t hdr[8];
  if (fread(hdr, sizeof(uint32_t), 8u, fp) != 8u || hdr[0] != EUQ_EIMX_MAGIC || hdr[1] != 1u) {
    fclose(fp);
    if (err && err_cap) snprintf(err, err_cap, "invalid EIMX v1 header in '%s'", path);
    return -1;
  }
  uint32_t nl = hdr[2], hid = hdr[3], ok = hdr[4], inter = hdr[5], ntok = hdr[6];
  if (nl == 0u || nl > 128u || hid == 0u || hid > 65536u || ok == 0u || ok > 65536u ||
      inter == 0u || inter > 65536u) {
    fclose(fp);
    if (err && err_cap) snprintf(err, err_cap, "out-of-bounds EIMX dims");
    return -1;
  }
  out->n_phys   = nl;
  out->hidden   = hid;
  out->o_k      = ok;
  out->inter    = inter;
  out->n_tokens = ntok;

  if (imx_read_rms_to_u(fp, (size_t)nl * (size_t)hid,   &out->attn_q_u) != 0 ||
      imx_read_rms_to_u(fp, (size_t)nl * (size_t)hid,   &out->attn_k_u) != 0 ||
      imx_read_rms_to_u(fp, (size_t)nl * (size_t)hid,   &out->attn_v_u) != 0 ||
      imx_read_rms_to_u(fp, (size_t)nl * (size_t)ok,    &out->wo_u)     != 0 ||
      imx_read_rms_to_u(fp, (size_t)nl * (size_t)hid,   &out->moe_gu_u) != 0 ||
      imx_read_rms_to_u(fp, (size_t)nl * (size_t)inter, &out->moe_dn_u) != 0 ||
      imx_read_rms_to_u(fp, (size_t)hid,                &out->unemb_u)  != 0) {
    fclose(fp);
    euq_imatrix_free(out);
    if (err && err_cap) snprintf(err, err_cap, "truncated or non-finite EIMX payload in '%s'", path);
    return -1;
  }
  fclose(fp);
  return 0;
}

void euq_imatrix_free(EuqImatrix* im) {
  if (!im) return;
  free(im->attn_q_u);
  free(im->attn_k_u);
  free(im->attn_v_u);
  free(im->wo_u);
  free(im->moe_gu_u);
  free(im->moe_dn_u);
  free(im->unemb_u);
  memset(im, 0, sizeof *im);
}
