// quant/euq_llm.c — Pure C11 Implementation of Eureka v2 Novel LLM Repacking,
// Block-FWHT-64/128, 128B Warp-Swizzled & Pair-Interleaved Split-Plane Packers,
// Exact CPU Dequantizers & Q8_1 Matvec Oracles, Quality/KL Evaluators,
// and EUQ-LoopMix Depth/Sensitivity-Aware Mixed-Precision Planners.
#include "euq_llm.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Codebook Tables (bit-exact with CUDA 0-LDS PRMT uint32 registers!) -----
const int8_t EUQ_TABLE_NF4[16] = {
  -127, -88, -67, -50, -36, -23, -12,   0,
    10,  20,  31,  43,  56,  71,  92, 127
};

const int8_t EUQ_TABLE_LM4[16] = {
  -127, -96, -75, -58, -44, -31, -18,  -6,
     6,  18,  31,  44,  58,  75,  96, 127
};

// Exact 2*E2M1 in [-12..+12], matching OCP FP4 E2M1 nibble encoding (0..7 pos, 8..15 neg)
const int8_t EUQ_TABLE_E2M1[16] = {
   0,  1,  2,  3,  4,  6,  8,  12,
   0, -1, -2, -3, -4, -6, -8, -12
};

// Exact log-scale FP4 E3M0 powers-of-two in [-64..+64] (norm = 64.0f)
const int8_t EUQ_TABLE_E3M0[16] = {
   0,  1,  2,  4,  8, 16, 32,  64,
   0, -1, -2, -4, -8,-16,-32, -64
};

const int8_t EUQ_TABLE_LM3[8] = {
  -127, -79, -45, -14, 14, 45, 79, 127
};

const int8_t EUQ_TABLE_Q25_INNER[4] = { -73, -18, 18,  73 };
const int8_t EUQ_TABLE_Q25_OUTER[4] = { -127, -38, 38, 127 };

// ---- Internal Helpers -------------------------------------------------------
static uint64_t align_up_u64(uint64_t v, uint64_t a) {
  if (a <= 1ull) return v;
  uint64_t rem = v % a;
  if (rem == 0ull) return v;
  uint64_t add = a - rem;
  if (v > UINT64_MAX - add) return UINT64_MAX;
  return v + add;
}

static int mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0ull && b > UINT64_MAX / a) return -1;
  *out = a * b;
  return 0;
}

static int add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
  if (a > UINT64_MAX - b) return -1;
  *out = a + b;
  return 0;
}

static void store_u16_le(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static uint16_t load_u16_le(const uint8_t* p) {
  return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static void store_u32_le(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
  p[2] = (uint8_t)((v >> 16) & 0xFFu);
  p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t load_u32_le(const uint8_t* p) {
  return (uint32_t)p[0]
       | ((uint32_t)p[1] << 8)
       | ((uint32_t)p[2] << 16)
       | ((uint32_t)p[3] << 24);
}

// ---- Exact IEEE-754 FP16 / BF16 Conversions ---------------------------------
uint16_t euq_f32_to_f16(float f) {
  uint32_t x = 0u;
  memcpy(&x, &f, sizeof x);
  uint32_t sg = (x >> 16) & 0x8000u;
  uint32_t e  = (x >> 23) & 0xFFu;
  uint32_t m  = x & 0x7FFFFFu;
  int ex = (int)e - 127 + 15;
  if (e == 0xFFu || ex >= 31) return (uint16_t)(sg | 0x7BFFu); // clamp finite max
  if (ex <= 0) {
    if (ex < -10) return (uint16_t)sg;
    uint32_t sig   = m | 0x800000u;
    int      shift = 14 - ex;
    uint32_t mh    = sig >> shift;
    uint32_t rem   = sig & ((1u << shift) - 1u);
    uint32_t half  = 1u << (shift - 1);
    if (rem > half || (rem == half && (mh & 1u))) mh++;
    return (uint16_t)(sg | mh);
  }
  uint32_t rb = m & 0x1FFFu;
  uint32_t mh = m >> 13;
  if (rb > 0x1000u || (rb == 0x1000u && (mh & 1u))) {
    mh++;
    if (mh >= 1024u) {
      mh = 0u;
      ex++;
      if (ex >= 31) return (uint16_t)(sg | 0x7BFFu);
    }
  }
  return (uint16_t)(sg | ((uint32_t)ex << 10) | mh);
}

float euq_f16_to_f32(uint16_t h) {
  uint32_t s = ((uint32_t)h & 0x8000u) << 16;
  uint32_t e = (uint32_t)((h >> 10) & 31u);
  uint32_t m = (uint32_t)(h & 1023u);
  uint32_t u = 0u;
  if (e == 0u) {
    if (m == 0u) {
      u = s;
    } else {
      int exp = -14;
      while ((m & 1024u) == 0u) {
        m <<= 1;
        exp--;
      }
      m &= 1023u;
      u = s | ((uint32_t)(exp + 127) << 23) | (m << 13);
    }
  } else if (e == 31u) {
    u = s | 0x7F800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  memcpy(&f, &u, sizeof f);
  return f;
}

float euq_bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f = 0.0f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// ---- Spec Validation & Split-Plane Layout Math ------------------------------
int euq_llm_validate_spec(const EuqLlmSpec* spec, uint64_t N, uint64_t K) {
  if (!spec || N == 0ull || K == 0ull) return -1;
  if (spec->group_size != 64u && spec->group_size != 128u) return -1;
  if ((K % (uint64_t)spec->group_size) != 0ull) return -1;
  if (spec->hadamard_blk != 0u && spec->hadamard_blk != 64u && spec->hadamard_blk != 128u) return -1;
  if (spec->hadamard_blk != 0u && (K % (uint64_t)spec->hadamard_blk) != 0ull) return -1;
  if ((spec->flags & EUQ_TFLAG_PAIR_GATE_UP) != 0u) {
    if ((N & 1ull) != 0ull) return -1;
    if ((K % 256ull) != 0ull) return -1;
  }
  switch (spec->fmt) {
    case EUQ_FMT_H4_SWIZZLE:
    case EUQ_FMT_Q8_SPLIT:
      return 0;
    case EUQ_FMT_NF4_PRMT:
      if (spec->codebook_id != EUQ_CB_NF4 &&
          spec->codebook_id != EUQ_CB_LM4 &&
          spec->codebook_id != EUQ_CB_FP4_E2M1 &&
          spec->codebook_id != EUQ_CB_E3M0) {
        return -1;
      }
      return 0;
    case EUQ_FMT_Q3H:
    case EUQ_FMT_Q25H:
      if ((K % 64ull) != 0ull) return -1;
      return 0;
    default:
      return -1;
  }
}

int euq_llm_mat_layout(const EuqLlmSpec* spec, uint64_t N, uint64_t K, EuqLlmLayout* out) {
  if (!out || euq_llm_validate_spec(spec, N, K) != 0) return -1;
  memset(out, 0, sizeof *out);

  uint64_t p0 = 0ull, p1 = 0ull, p2 = 0ull;
  uint64_t n_grp_row = K / (uint64_t)spec->group_size;
  uint64_t sc_bytes = 0ull;
  if (mul_u64_checked(N, n_grp_row, &sc_bytes) != 0) return -1;
  if (mul_u64_checked(sc_bytes, 2ull, &sc_bytes) != 0) return -1;

  switch (spec->fmt) {
    case EUQ_FMT_Q8_SPLIT:
      if (mul_u64_checked(N, K, &p0) != 0) return -1;
      p1 = sc_bytes;
      out->n_planes = 2u;
      out->effective_bpw = 8.0 + 16.0 / (double)spec->group_size;
      break;
    case EUQ_FMT_H4_SWIZZLE:
    case EUQ_FMT_NF4_PRMT:
      if (mul_u64_checked(N, K / 2ull, &p0) != 0) return -1;
      p1 = sc_bytes;
      out->n_planes = 2u;
      out->effective_bpw = 4.0 + 16.0 / (double)spec->group_size;
      break;
    case EUQ_FMT_Q3H:
      if (mul_u64_checked(N, K / 4ull, &p0) != 0) return -1;
      p1 = sc_bytes;
      if (mul_u64_checked(N, K / 8ull, &p2) != 0) return -1;
      out->n_planes = 3u;
      out->effective_bpw = 3.0 + 16.0 / (double)spec->group_size;
      break;
    case EUQ_FMT_Q25H:
      if (mul_u64_checked(N, K / 4ull, &p0) != 0) return -1;
      p1 = sc_bytes;
      if (mul_u64_checked(N, K / 16ull, &p2) != 0) return -1;
      out->n_planes = 3u;
      out->effective_bpw = 2.5 + 16.0 / (double)spec->group_size;
      break;
    default:
      return -1;
  }

  out->plane_off[0]   = 0ull;
  out->plane_bytes[0] = p0;
  uint64_t off1 = align_up_u64(p0, EUQ_LLM_PLANE_ALIGN);
  if (off1 == UINT64_MAX) return -1;
  out->plane_off[1]   = off1;
  out->plane_bytes[1] = p1;

  uint64_t end1 = 0ull;
  if (add_u64_checked(off1, p1, &end1) != 0) return -1;
  if (out->n_planes == 3u) {
    uint64_t off2 = align_up_u64(end1, EUQ_LLM_PLANE_ALIGN);
    if (off2 == UINT64_MAX) return -1;
    uint64_t end2 = 0ull;
    if (add_u64_checked(off2, p2, &end2) != 0) return -1;
    out->plane_off[2]   = off2;
    out->plane_bytes[2] = p2;
    uint64_t tot = align_up_u64(end2, EUQ_LLM_PLANE_ALIGN);
    if (tot == UINT64_MAX) return -1;
    out->total_bytes = tot;
  } else {
    uint64_t tot = align_up_u64(end1, EUQ_LLM_PLANE_ALIGN);
    if (tot == UINT64_MAX) return -1;
    out->total_bytes = tot;
  }
  return 0;
}

// ---- Deterministic Rademacher Block-FWHT-64 / FWHT-128 ----------------------
float euq_rht_sign(uint32_t k, uint32_t seed) {
  uint32_t h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

static void fwht_butterfly_block(float* blk, uint32_t B) {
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
  float inv = (B == 64u) ? 0.125f : (1.0f / sqrtf((float)B));
  for (uint32_t i = 0u; i < B; i++) blk[i] *= inv;
}

int euq_fwht_forward(float* v, uint64_t K, uint32_t block_size, uint32_t seed) {
  if (!v) return -1;
  if (block_size == 0u) return 0;
  if ((block_size != 64u && block_size != 128u) || (K % (uint64_t)block_size) != 0ull) return -1;
  for (uint64_t k = 0ull; k < K; k++) {
    v[k] *= euq_rht_sign((uint32_t)k, seed);
  }
  for (uint64_t off = 0ull; off < K; off += (uint64_t)block_size) {
    fwht_butterfly_block(v + off, block_size);
  }
  return 0;
}

int euq_fwht_inverse(float* v, uint64_t K, uint32_t block_size, uint32_t seed) {
  if (!v) return -1;
  if (block_size == 0u) return 0;
  if ((block_size != 64u && block_size != 128u) || (K % (uint64_t)block_size) != 0ull) return -1;
  for (uint64_t off = 0ull; off < K; off += (uint64_t)block_size) {
    fwht_butterfly_block(v + off, block_size);
  }
  for (uint64_t k = 0ull; k < K; k++) {
    v[k] *= euq_rht_sign((uint32_t)k, seed);
  }
  return 0;
}

// ---- Activation Quantizer (Optional Fused FWHT + Q8_1) ----------------------
int euq_quantize_act_q8_1(const float* x, uint64_t K, uint32_t hadamard_blk,
                          uint32_t seed, EuqBlockQ8_1* out_q8) {
  if (!x || !out_q8 || K == 0ull || (K % 32ull) != 0ull) return -1;
  float* tmp = (float*)malloc((size_t)K * sizeof(float));
  if (!tmp) return -1;
  memcpy(tmp, x, (size_t)K * sizeof(float));
  if (hadamard_blk != 0u) {
    if (euq_fwht_forward(tmp, K, hadamard_blk, seed) != 0) {
      free(tmp);
      return -1;
    }
  }
  uint64_t nb = K / 32ull;
  for (uint64_t b = 0ull; b < nb; b++) {
    const float* xb = tmp + b * 32ull;
    float amax = 0.0f;
    float sum  = 0.0f;
    for (int i = 0; i < 32; i++) {
      float v = xb[i];
      float a = fabsf(v);
      if (a > amax) amax = a;
      sum += v;
    }
    float d   = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_q8[b].d   = d;
    out_q8[b].s   = sum;
    out_q8[b].pad = 0ull;
    for (int i = 0; i < 32; i++) {
      long q = lrintf(xb[i] * inv);
      if (q < -127L) q = -127L;
      if (q >  127L) q =  127L;
      out_q8[b].qs[i] = (int8_t)q;
    }
  }
  free(tmp);
  return 0;
}

// ---- Codebook Lookup Helpers ------------------------------------------------
static const int8_t* get_cb16(uint32_t cb_id, float* out_norm, float* out_std_max) {
  switch (cb_id) {
    case EUQ_CB_NF4:
      *out_norm = 127.0f; *out_std_max = 2.90f; return EUQ_TABLE_NF4;
    case EUQ_CB_LM4:
      *out_norm = 127.0f; *out_std_max = 2.7326f; return EUQ_TABLE_LM4;
    case EUQ_CB_FP4_E2M1:
      *out_norm = 12.0f;  *out_std_max = 3.00f; return EUQ_TABLE_E2M1;
    case EUQ_CB_E3M0:
      *out_norm = 64.0f;  *out_std_max = 3.10f; return EUQ_TABLE_E3M0;
    default:
      return NULL;
  }
}

// ---- Per-Row Quantizers into Canonical 32/64-Weight Blocks ------------------
static void quant_group_h4(const float* x, uint32_t G, uint8_t* u_out, uint16_t* sc_out) {
  float amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float a = fabsf(x[i]);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(u_out, 8, G);
    return;
  }
  static const float kClip[6] = { 0.78f, 0.84f, 0.89f, 0.94f, 0.98f, 1.00f };
  uint16_t best_h = euq_f32_to_f16(amax / 7.5f);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 6; ci++) {
    float    s0  = (amax * kClip[ci]) / 7.5f;
    uint16_t h16 = euq_f32_to_f16(s0);
    float    sc  = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float  inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
      long q = lrintf(x[i] * inv);
      if (q < -8L) q = -8L;
      if (q >  7L) q =  7L;
      double d = (double)x[i] - (double)q * (double)sc;
      err += d * d;
    }
    if (err < best_e) {
      best_e = err;
      best_h = h16;
    }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    long q = lrintf(x[i] * inv);
    if (q < -8L) q = -8L;
    if (q >  7L) q =  7L;
    u_out[i] = (uint8_t)(q + 8L);
  }
}

static void quant_group_cb16(const float* x, uint32_t G, uint32_t cb_id,
                             uint8_t* idx_out, uint16_t* sc_out) {
  float cb_norm = 127.0f, std_max = 2.7326f;
  const int8_t* cb = get_cb16(cb_id, &cb_norm, &std_max);
  double ss = 0.0;
  float  amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i];
    ss += (double)v * (double)v;
    float a = fabsf(v);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f || !cb) {
    *sc_out = 0u;
    memset(idx_out, 0, G);
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  float levels[16];
  for (int c = 0; c < 16; c++) levels[c] = (float)cb[c] / cb_norm;

  // Candidate scales covering both RMS-optimal Gaussian and amax-anchored heavy tails
  float cands[8];
  cands[0] = rms * std_max * 0.84f;
  cands[1] = rms * std_max * 0.92f;
  cands[2] = rms * std_max * 0.98f;
  cands[3] = rms * std_max * 1.04f;
  cands[4] = rms * std_max * 1.12f;
  cands[5] = amax * 0.88f;
  cands[6] = amax * 0.96f;
  cands[7] = amax * 1.00f;

  uint16_t best_h = euq_f32_to_f16(amax);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 8; ci++) {
    uint16_t h16 = euq_f32_to_f16(cands[ci]);
    float    sc  = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float  inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
      float xn = x[i] * inv;
      float md = FLT_MAX;
      float bv = 0.0f;
      for (int c = 0; c < 16; c++) {
        float diff = fabsf(xn - levels[c]);
        if (diff < md) { md = diff; bv = levels[c]; }
      }
      double d = (double)x[i] - (double)(bv * sc);
      err += d * d;
    }
    if (err < best_e) {
      best_e = err;
      best_h = h16;
    }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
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
  }
}

static void quant_group_q3h(const float* x, uint32_t G, uint8_t* idx_out, uint16_t* sc_out) {
  double ss = 0.0;
  float  amax = 0.0f;
  for (uint32_t i = 0u; i < G; i++) {
    float v = x[i];
    ss += (double)v * (double)v;
    float a = fabsf(v);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *sc_out = 0u;
    memset(idx_out, 3, G);
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  float levels[8];
  for (int c = 0; c < 8; c++) levels[c] = (float)EUQ_TABLE_LM3[c] / 127.0f;

  static const float kMult[7] = { 1.85f, 2.00f, 2.15f, 2.30f, 2.50f, 2.75f, 3.05f };
  uint16_t best_h = euq_f32_to_f16(rms * 2.15f);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 7; ci++) {
    uint16_t h16 = euq_f32_to_f16(rms * kMult[ci]);
    float    sc  = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float  inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
      float xn = x[i] * inv;
      float md = FLT_MAX;
      float bv = 0.0f;
      for (int c = 0; c < 8; c++) {
        float diff = fabsf(xn - levels[c]);
        if (diff < md) { md = diff; bv = levels[c]; }
      }
      double d = (double)x[i] - (double)(bv * sc);
      err += d * d;
    }
    if (err < best_e) {
      best_e = err;
      best_h = h16;
    }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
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
  }
}

static void quant_group_q25h(const float* x, uint32_t G, uint8_t* lo2_out,
                             uint8_t* zone_out, uint16_t* sc_out) {
  double ss = 0.0;
  float  amax = 0.0f;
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
    return;
  }
  float rms = sqrtf((float)(ss / (double)G));
  float cin[4], cout[4];
  for (int c = 0; c < 4; c++) {
    cin[c]  = (float)EUQ_TABLE_Q25_INNER[c] / 127.0f;
    cout[c] = (float)EUQ_TABLE_Q25_OUTER[c] / 127.0f;
  }
  static const float kMult[7] = { 1.80f, 2.00f, 2.20f, 2.40f, 2.65f, 2.95f, 3.30f };
  uint16_t best_h = euq_f32_to_f16(rms * 2.20f);
  double   best_e = DBL_MAX;
  for (int ci = 0; ci < 7; ci++) {
    uint16_t h16 = euq_f32_to_f16(rms * kMult[ci]);
    float    sc  = euq_f16_to_f32(h16);
    if (sc <= 0.0f) continue;
    float  inv = 1.0f / sc;
    double err = 0.0;
    for (uint32_t p = 0u; p < G; p += 2u) {
      float x0 = x[p] * inv, x1 = x[p + 1u] * inv;
      float e_in = 0.0f, e_out = 0.0f;
      float md0 = FLT_MAX, md1 = FLT_MAX;
      for (int c = 0; c < 4; c++) {
        float d0 = fabsf(x0 - cin[c]); if (d0 < md0) md0 = d0;
        float d1 = fabsf(x1 - cin[c]); if (d1 < md1) md1 = d1;
      }
      e_in = md0 * md0 + md1 * md1;
      md0 = FLT_MAX; md1 = FLT_MAX;
      for (int c = 0; c < 4; c++) {
        float d0 = fabsf(x0 - cout[c]); if (d0 < md0) md0 = d0;
        float d1 = fabsf(x1 - cout[c]); if (d1 < md1) md1 = d1;
      }
      e_out = md0 * md0 + md1 * md1;
      double best_pair = (e_out < e_in) ? (double)e_out : (double)e_in;
      err += best_pair * (double)sc * (double)sc;
    }
    if (err < best_e) {
      best_e = err;
      best_h = h16;
    }
  }
  *sc_out = best_h;
  float sc  = euq_f16_to_f32(best_h);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  for (uint32_t p = 0u; p < G; p += 2u) {
    float x0 = x[p] * inv, x1 = x[p + 1u] * inv;
    uint8_t i0_in = 0u, i1_in = 0u, i0_out = 0u, i1_out = 0u;
    float d0_in = FLT_MAX, d1_in = FLT_MAX, d0_out = FLT_MAX, d1_out = FLT_MAX;
    for (int c = 0; c < 4; c++) {
      float t = fabsf(x0 - cin[c]);  if (t < d0_in)  { d0_in  = t; i0_in  = (uint8_t)c; }
      t       = fabsf(x1 - cin[c]);  if (t < d1_in)  { d1_in  = t; i1_in  = (uint8_t)c; }
      t       = fabsf(x0 - cout[c]); if (t < d0_out) { d0_out = t; i0_out = (uint8_t)c; }
      t       = fabsf(x1 - cout[c]); if (t < d1_out) { d1_out = t; i1_out = (uint8_t)c; }
    }
    if (d0_out * d0_out + d1_out * d1_out < d0_in * d0_in + d1_in * d1_in) {
      zone_out[p >> 1] = 1u;
      lo2_out[p]       = i0_out;
      lo2_out[p + 1u]  = i1_out;
    } else {
      zone_out[p >> 1] = 0u;
      lo2_out[p]       = i0_in;
      lo2_out[p + 1u]  = i1_in;
    }
  }
}

// ---- Bit-Level Lane Packers (bit-exact with quant/euq_llm.cuh!) -------------
// Pack 32 H4 codes u[0..31] (in [0..15]) into 16 B DP4A-direct uint4
static void pack32_h4(const uint8_t* u32_in, uint8_t* dst16) {
  for (int w = 0; w < 4; w++) {
    const uint8_t* u = u32_in + w * 8;
    for (int b = 0; b < 4; b++) {
      dst16[w * 4 + b] = (uint8_t)((u[b] & 0xFu) | ((u[b + 4] & 0xFu) << 4));
    }
  }
}

static void unpack32_h4(const uint8_t* src16, uint8_t* u32_out) {
  for (int w = 0; w < 4; w++) {
    uint8_t* u = u32_out + w * 8;
    for (int b = 0; b < 4; b++) {
      uint8_t v = src16[w * 4 + b];
      u[b]     = (uint8_t)(v & 0xFu);
      u[b + 4] = (uint8_t)(v >> 4);
    }
  }
}

// Pack 32 NF4/LM4/E2M1/E3M0 codes c[0..31] into 16 B PRMT-direct uint4
static void pack32_nf4(const uint8_t* c32_in, uint8_t* dst16) {
  for (int w = 0; w < 4; w++) {
    const uint8_t* c = c32_in + w * 8;
    uint32_t word = 0u;
    for (int i = 0; i < 8; i++) {
      word |= ((uint32_t)(c[i] & 0xFu) << (4 * i));
    }
    store_u32_le(dst16 + w * 4, word);
  }
}

static void unpack32_nf4(const uint8_t* src16, uint8_t* c32_out) {
  for (int w = 0; w < 4; w++) {
    uint32_t word = load_u32_le(src16 + w * 4);
    for (int i = 0; i < 8; i++) {
      c32_out[w * 8 + i] = (uint8_t)((word >> (4 * i)) & 0xFu);
    }
  }
}

// Pack 64 2-bit low codes lo2[0..63] into 16 B PRMT-direct uint4 (shared by Q3H & Q25H!)
static void pack64_q2_plane(const uint8_t* lo2, uint8_t* dst16) {
  for (int j = 0; j < 4; j++) {
    const uint8_t* c = lo2 + j * 16;
    uint32_t word = 0u;
    for (int i = 0; i < 4; i++) {
      word |= ((uint32_t)(c[i]      & 3u) << (4 * i));
      word |= ((uint32_t)(c[4 + i]  & 3u) << (4 * i + 2));
      word |= ((uint32_t)(c[8 + i]  & 3u) << (16 + 4 * i));
      word |= ((uint32_t)(c[12 + i] & 3u) << (16 + 4 * i + 2));
    }
    store_u32_le(dst16 + j * 4, word);
  }
}

static void unpack64_q2_plane(const uint8_t* src16, uint8_t* lo2) {
  for (int j = 0; j < 4; j++) {
    uint32_t word = load_u32_le(src16 + j * 4);
    uint8_t* c = lo2 + j * 16;
    for (int i = 0; i < 4; i++) {
      c[i]      = (uint8_t)((word >> (4 * i)) & 3u);
      c[4 + i]  = (uint8_t)((word >> (4 * i + 2)) & 3u);
      c[8 + i]  = (uint8_t)((word >> (16 + 4 * i)) & 3u);
      c[12 + i] = (uint8_t)((word >> (16 + 4 * i + 2)) & 3u);
    }
  }
}

// Pack 64 1-bit high bits hi1[0..63] into 8 B PRMT-direct uint2 (Q3H plane 2)
static void pack64_q3h_hi(const uint8_t* idx64, uint8_t* dst8) {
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
    store_u32_le(dst8 + half * 4, h);
  }
}

static void unpack64_q3h_hi(const uint8_t* src8, uint8_t* hi1_out) {
  for (int half = 0; half < 2; half++) {
    uint32_t h = load_u32_le(src8 + half * 4);
    for (int blk16 = 0; blk16 < 2; blk16++) {
      uint32_t h16 = (h >> (16 * blk16)) & 0xFFFFu;
      uint8_t* dst = hi1_out + half * 32 + blk16 * 16;
      for (int i = 0; i < 4; i++) {
        dst[i]      = (uint8_t)((h16 >> (4 * i + 2)) & 1u);
        dst[4 + i]  = (uint8_t)((h16 >> (4 * i + 3)) & 1u);
        dst[8 + i]  = (uint8_t)((h16 >> (4 * i + 0)) & 1u);
        dst[12 + i] = (uint8_t)((h16 >> (4 * i + 1)) & 1u);
      }
    }
  }
}

// Pack 32 pair-zone bits zone[0..31] (for 64 weights = 16 quads) into 4 B uint32 (Q25H plane 2)
static void pack64_q25h_qm(const uint8_t* zone32, uint8_t* dst4) {
  uint32_t qm = 0u;
  for (int q = 0; q < 8; q++) {
    qm |= ((uint32_t)(zone32[2 * q]     & 1u) << q);
    qm |= ((uint32_t)(zone32[2 * q + 1] & 1u) << (8 + q));
  }
  for (int q = 0; q < 8; q++) {
    qm |= ((uint32_t)(zone32[16 + 2 * q]     & 1u) << (16 + q));
    qm |= ((uint32_t)(zone32[16 + 2 * q + 1] & 1u) << (24 + q));
  }
  store_u32_le(dst4, qm);
}

static void unpack64_q25h_qm(const uint8_t* src4, uint8_t* zone32) {
  uint32_t qm = load_u32_le(src4);
  for (int q = 0; q < 8; q++) {
    zone32[2 * q]           = (uint8_t)((qm >> q) & 1u);
    zone32[2 * q + 1]       = (uint8_t)((qm >> (8 + q)) & 1u);
    zone32[16 + 2 * q]      = (uint8_t)((qm >> (16 + q)) & 1u);
    zone32[16 + 2 * q + 1]  = (uint8_t)((qm >> (24 + q)) & 1u);
  }
}

// ---- Matrix Packer (FP32 [N, K] -> Split-Plane EUQ Buffer) ------------------
int euq_llm_pack_matrix(const float* W_f32, uint64_t N, uint64_t K,
                        const EuqLlmSpec* spec, uint8_t* dst, size_t dst_cap) {
  EuqLlmLayout L;
  if (!W_f32 || !dst || euq_llm_mat_layout(spec, N, K, &L) != 0) return -1;
  if ((uint64_t)dst_cap < L.total_bytes) return -1;
  memset(dst, 0, (size_t)L.total_bytes);

  float*   row_buf = (float*)malloc((size_t)K * sizeof(float));
  uint8_t* code_buf = (uint8_t*)malloc((size_t)K);
  uint8_t* zone_buf = (uint8_t*)malloc((size_t)(K / 2ull));
  if (!row_buf || !code_buf || !zone_buf) {
    free(row_buf); free(code_buf); free(zone_buf);
    return -1;
  }

  uint8_t* p0 = dst + L.plane_off[0];
  uint8_t* p1 = dst + L.plane_off[1];
  uint8_t* p2 = (L.n_planes == 3u) ? (dst + L.plane_off[2]) : NULL;
  uint32_t G  = spec->group_size;
  uint64_t ng = K / (uint64_t)G;
  int pair_gu = ((spec->flags & EUQ_TFLAG_PAIR_GATE_UP) != 0u);

  for (uint64_t r = 0ull; r < N; r++) {
    memcpy(row_buf, W_f32 + (size_t)r * (size_t)K, (size_t)K * sizeof(float));
    if (spec->hadamard_blk != 0u) {
      if (euq_fwht_forward(row_buf, K, spec->hadamard_blk, spec->rht_seed) != 0) {
        free(row_buf); free(code_buf); free(zone_buf);
        return -1;
      }
    }

    if (spec->fmt == EUQ_FMT_Q8_SPLIT) {
      int8_t* qrow = (int8_t*)(p0 + r * K);
      for (uint64_t g = 0ull; g < ng; g++) {
        const float* xg = row_buf + g * (uint64_t)G;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < G; i++) {
          float a = fabsf(xg[i]);
          if (a > amax) amax = a;
        }
        uint16_t h16 = euq_f32_to_f16(amax / 127.0f);
        float sc = euq_f16_to_f32(h16);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        store_u16_le(p1 + (r * ng + g) * 2ull, h16);
        for (uint32_t i = 0u; i < G; i++) {
          long q = lrintf(xg[i] * inv);
          if (q < -127L) q = -127L;
          if (q >  127L) q =  127L;
          qrow[g * (uint64_t)G + i] = (int8_t)q;
        }
      }
    } else if (spec->fmt == EUQ_FMT_H4_SWIZZLE || spec->fmt == EUQ_FMT_NF4_PRMT) {
      for (uint64_t g = 0ull; g < ng; g++) {
        uint16_t h16 = 0u;
        if (spec->fmt == EUQ_FMT_H4_SWIZZLE) {
          quant_group_h4(row_buf + g * (uint64_t)G, G, code_buf + g * (uint64_t)G, &h16);
        } else {
          quant_group_cb16(row_buf + g * (uint64_t)G, G, spec->codebook_id,
                           code_buf + g * (uint64_t)G, &h16);
        }
        if (pair_gu) {
          uint64_t j    = r >> 1;
          uint64_t half = r & 1ull;
          store_u16_le(p1 + (j * ng + g) * 4ull + half * 2ull, h16);
        } else {
          store_u16_le(p1 + (r * ng + g) * 2ull, h16);
        }
      }
      if (pair_gu) {
        // Gate(2j) + Up(2j+1) interleaved 128B stripes (256 weights = 128B per half)
        uint64_t j    = r >> 1;
        uint64_t half = r & 1ull;
        uint64_t n_st = K / 256ull;
        for (uint64_t t = 0ull; t < n_st; t++) {
          uint8_t* st_dst = p0 + (j * n_st + t) * 256ull + half * 128ull;
          for (uint64_t b = 0ull; b < 8ull; b++) {
            const uint8_t* src32 = code_buf + t * 256ull + b * 32ull;
            if (spec->fmt == EUQ_FMT_H4_SWIZZLE) pack32_h4(src32, st_dst + b * 16ull);
            else                                 pack32_nf4(src32, st_dst + b * 16ull);
          }
        }
      } else {
        uint8_t* rdst = p0 + r * (K / 2ull);
        for (uint64_t b = 0ull; b < K / 32ull; b++) {
          if (spec->fmt == EUQ_FMT_H4_SWIZZLE) pack32_h4(code_buf + b * 32ull, rdst + b * 16ull);
          else                                 pack32_nf4(code_buf + b * 32ull, rdst + b * 16ull);
        }
      }
    } else if (spec->fmt == EUQ_FMT_Q3H) {
      for (uint64_t g = 0ull; g < ng; g++) {
        uint16_t h16 = 0u;
        quant_group_q3h(row_buf + g * (uint64_t)G, G, code_buf + g * (uint64_t)G, &h16);
        if (pair_gu) {
          uint64_t j = r >> 1, half = r & 1ull;
          store_u16_le(p1 + (j * ng + g) * 4ull + half * 2ull, h16);
        } else {
          store_u16_le(p1 + (r * ng + g) * 2ull, h16);
        }
      }
      uint64_t n64 = K / 64ull;
      if (pair_gu) {
        // Interleave 64B (256-wt q2) and 32B (256-wt q1) per stripe t for Gate+Up
        uint64_t j = r >> 1, half = r & 1ull;
        uint64_t n_st = K / 256ull;
        for (uint64_t t = 0ull; t < n_st; t++) {
          uint8_t* q2_dst = p0 + (j * n_st + t) * 128ull + half * 64ull;
          uint8_t* q1_dst = p2 + (j * n_st + t) * 64ull  + half * 32ull;
          for (uint64_t b = 0ull; b < 4ull; b++) {
            const uint8_t* c64 = code_buf + t * 256ull + b * 64ull;
            pack64_q2_plane(c64, q2_dst + b * 16ull);
            pack64_q3h_hi(c64,   q1_dst + b * 8ull);
          }
        }
      } else {
        uint8_t* q2_row = p0 + r * (K / 4ull);
        uint8_t* q1_row = p2 + r * (K / 8ull);
        for (uint64_t b = 0ull; b < n64; b++) {
          pack64_q2_plane(code_buf + b * 64ull, q2_row + b * 16ull);
          pack64_q3h_hi(code_buf + b * 64ull,   q1_row + b * 8ull);
        }
      }
    } else if (spec->fmt == EUQ_FMT_Q25H) {
      for (uint64_t g = 0ull; g < ng; g++) {
        uint16_t h16 = 0u;
        quant_group_q25h(row_buf + g * (uint64_t)G, G,
                         code_buf + g * (uint64_t)G,
                         zone_buf + g * (uint64_t)(G / 2u), &h16);
        if (pair_gu) {
          uint64_t j = r >> 1, half = r & 1ull;
          store_u16_le(p1 + (j * ng + g) * 4ull + half * 2ull, h16);
        } else {
          store_u16_le(p1 + (r * ng + g) * 2ull, h16);
        }
      }
      uint64_t n64 = K / 64ull;
      if (pair_gu) {
        uint64_t j = r >> 1, half = r & 1ull;
        uint64_t n_st = K / 256ull;
        for (uint64_t t = 0ull; t < n_st; t++) {
          uint8_t* q2_dst = p0 + (j * n_st + t) * 128ull + half * 64ull;
          uint8_t* qm_dst = p2 + (j * n_st + t) * 32ull  + half * 16ull;
          for (uint64_t b = 0ull; b < 4ull; b++) {
            pack64_q2_plane(code_buf + t * 256ull + b * 64ull, q2_dst + b * 16ull);
            pack64_q25h_qm(zone_buf + t * 128ull + b * 32ull,  qm_dst + b * 4ull);
          }
        }
      } else {
        uint8_t* q2_row = p0 + r * (K / 4ull);
        uint8_t* qm_row = p2 + r * (K / 16ull);
        for (uint64_t b = 0ull; b < n64; b++) {
          pack64_q2_plane(code_buf + b * 64ull, q2_row + b * 16ull);
          pack64_q25h_qm(zone_buf + b * 32ull,  qm_row + b * 4ull);
        }
      }
    }
  }

  free(row_buf);
  free(code_buf);
  free(zone_buf);
  return 0;
}

// ---- Exact CPU Reference Dequantizer (EUQ -> FP32 [N, K]) -------------------
static int dequant_row_rotated(const uint8_t* src, const EuqLlmLayout* L,
                               uint64_t r, uint64_t K, const EuqLlmSpec* spec,
                               float* row_out, uint8_t* tmp_c, uint8_t* tmp_z) {
  const uint8_t* p0 = src + L->plane_off[0];
  const uint8_t* p1 = src + L->plane_off[1];
  const uint8_t* p2 = (L->n_planes == 3u) ? (src + L->plane_off[2]) : NULL;
  uint32_t G  = spec->group_size;
  uint64_t ng = K / (uint64_t)G;
  int pair_gu = ((spec->flags & EUQ_TFLAG_PAIR_GATE_UP) != 0u);

  if (spec->fmt == EUQ_FMT_Q8_SPLIT) {
    const int8_t* qrow = (const int8_t*)(p0 + r * K);
    for (uint64_t g = 0ull; g < ng; g++) {
      float sc = euq_f16_to_f32(load_u16_le(p1 + (r * ng + g) * 2ull));
      for (uint32_t i = 0u; i < G; i++) {
        row_out[g * (uint64_t)G + i] = (float)qrow[g * (uint64_t)G + i] * sc;
      }
    }
    return 0;
  }

  if (spec->fmt == EUQ_FMT_H4_SWIZZLE || spec->fmt == EUQ_FMT_NF4_PRMT) {
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        const uint8_t* st_src = p0 + (j * n_st + t) * 256ull + half * 128ull;
        for (uint64_t b = 0ull; b < 8ull; b++) {
          uint8_t* dst32 = tmp_c + t * 256ull + b * 32ull;
          if (spec->fmt == EUQ_FMT_H4_SWIZZLE) unpack32_h4(st_src + b * 16ull, dst32);
          else                                 unpack32_nf4(st_src + b * 16ull, dst32);
        }
      }
    } else {
      const uint8_t* rsrc = p0 + r * (K / 2ull);
      for (uint64_t b = 0ull; b < K / 32ull; b++) {
        if (spec->fmt == EUQ_FMT_H4_SWIZZLE) unpack32_h4(rsrc + b * 16ull, tmp_c + b * 32ull);
        else                                 unpack32_nf4(rsrc + b * 16ull, tmp_c + b * 32ull);
      }
    }
    float cb_norm = 1.0f, std_max = 1.0f;
    const int8_t* cb = (spec->fmt == EUQ_FMT_NF4_PRMT)
                         ? get_cb16(spec->codebook_id, &cb_norm, &std_max) : NULL;
    float inv_norm = 1.0f / cb_norm;
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = pair_gu
        ? load_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull)
        : load_u16_le(p1 + (r * ng + g) * 2ull);
      float sc = euq_f16_to_f32(h16);
      for (uint32_t i = 0u; i < G; i++) {
        uint64_t k = g * (uint64_t)G + i;
        if (spec->fmt == EUQ_FMT_H4_SWIZZLE) {
          row_out[k] = (float)((int)tmp_c[k] - 8) * sc;
        } else {
          row_out[k] = ((float)cb[tmp_c[k]] * inv_norm) * sc;
        }
      }
    }
    return 0;
  }

  if (spec->fmt == EUQ_FMT_Q3H) {
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        const uint8_t* q2_src = p0 + (j * n_st + t) * 128ull + half * 64ull;
        const uint8_t* q1_src = p2 + (j * n_st + t) * 64ull  + half * 32ull;
        for (uint64_t b = 0ull; b < 4ull; b++) {
          uint64_t off = t * 256ull + b * 64ull;
          unpack64_q2_plane(q2_src + b * 16ull, tmp_c + off);
          unpack64_q3h_hi(q1_src + b * 8ull,    tmp_z + off);
        }
      }
    } else {
      const uint8_t* q2_row = p0 + r * (K / 4ull);
      const uint8_t* q1_row = p2 + r * (K / 8ull);
      for (uint64_t b = 0ull; b < K / 64ull; b++) {
        unpack64_q2_plane(q2_row + b * 16ull, tmp_c + b * 64ull);
        unpack64_q3h_hi(q1_row + b * 8ull,    tmp_z + b * 64ull);
      }
    }
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = pair_gu
        ? load_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull)
        : load_u16_le(p1 + (r * ng + g) * 2ull);
      float sc = euq_f16_to_f32(h16) * (1.0f / 127.0f);
      for (uint32_t i = 0u; i < G; i++) {
        uint64_t k = g * (uint64_t)G + i;
        uint8_t idx = (uint8_t)((tmp_c[k] & 3u) | ((tmp_z[k] & 1u) << 2));
        row_out[k] = (float)EUQ_TABLE_LM3[idx] * sc;
      }
    }
    return 0;
  }

  if (spec->fmt == EUQ_FMT_Q25H) {
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        const uint8_t* q2_src = p0 + (j * n_st + t) * 128ull + half * 64ull;
        const uint8_t* qm_src = p2 + (j * n_st + t) * 32ull  + half * 16ull;
        for (uint64_t b = 0ull; b < 4ull; b++) {
          unpack64_q2_plane(q2_src + b * 16ull, tmp_c + t * 256ull + b * 64ull);
          unpack64_q25h_qm(qm_src + b * 4ull,   tmp_z + t * 128ull + b * 32ull);
        }
      }
    } else {
      const uint8_t* q2_row = p0 + r * (K / 4ull);
      const uint8_t* qm_row = p2 + r * (K / 16ull);
      for (uint64_t b = 0ull; b < K / 64ull; b++) {
        unpack64_q2_plane(q2_row + b * 16ull, tmp_c + b * 64ull);
        unpack64_q25h_qm(qm_row + b * 4ull,   tmp_z + b * 32ull);
      }
    }
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = pair_gu
        ? load_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull)
        : load_u16_le(p1 + (r * ng + g) * 2ull);
      float sc = euq_f16_to_f32(h16) * (1.0f / 127.0f);
      for (uint32_t i = 0u; i < G; i++) {
        uint64_t k = g * (uint64_t)G + i;
        int8_t lv = tmp_z[k >> 1] ? EUQ_TABLE_Q25_OUTER[tmp_c[k] & 3u]
                                  : EUQ_TABLE_Q25_INNER[tmp_c[k] & 3u];
        row_out[k] = (float)lv * sc;
      }
    }
    return 0;
  }

  return -1;
}

int euq_llm_dequant_matrix(const uint8_t* src, size_t src_bytes, uint64_t N, uint64_t K,
                           const EuqLlmSpec* spec, float* dst_f32) {
  EuqLlmLayout L;
  if (!src || !dst_f32 || euq_llm_mat_layout(spec, N, K, &L) != 0) return -1;
  if ((uint64_t)src_bytes < L.total_bytes) return -1;

  uint8_t* tmp_c = (uint8_t*)malloc((size_t)K);
  uint8_t* tmp_z = (uint8_t*)malloc((size_t)K);
  if (!tmp_c || !tmp_z) { free(tmp_c); free(tmp_z); return -1; }

  for (uint64_t r = 0ull; r < N; r++) {
    float* row_out = dst_f32 + (size_t)r * (size_t)K;
    if (dequant_row_rotated(src, &L, r, K, spec, row_out, tmp_c, tmp_z) != 0) {
      free(tmp_c); free(tmp_z); return -1;
    }
    if (spec->hadamard_blk != 0u) {
      (void)euq_fwht_inverse(row_out, K, spec->hadamard_blk, spec->rht_seed);
    }
  }
  free(tmp_c);
  free(tmp_z);
  return 0;
}

// ---- Exact CPU Q8_1 GEMV & MoE Gate+Up Oracles ------------------------------
static float dot_row_q8(const uint8_t* W_euq, const EuqLlmLayout* L, uint64_t r, uint64_t K,
                        const EuqLlmSpec* spec, const EuqBlockQ8_1* x_q8,
                        uint8_t* tmp_c, uint8_t* tmp_z) {
  const uint8_t* p0 = W_euq + L->plane_off[0];
  const uint8_t* p1 = W_euq + L->plane_off[1];
  const uint8_t* p2 = (L->n_planes == 3u) ? (W_euq + L->plane_off[2]) : NULL;
  uint32_t G   = spec->group_size;
  uint64_t ng  = K / (uint64_t)G;
  uint32_t bpg = G / 32u; // Q8_1 blocks per scale group (2 for G64, 4 for G128)
  int pair_gu  = ((spec->flags & EUQ_TFLAG_PAIR_GATE_UP) != 0u);

  if (spec->fmt == EUQ_FMT_Q8_SPLIT) {
    const int8_t* qrow = (const int8_t*)(p0 + r * K);
    double acc = 0.0;
    for (uint64_t g = 0ull; g < ng; g++) {
      float sc = euq_f16_to_f32(load_u16_le(p1 + (r * ng + g) * 2ull));
      for (uint32_t sb = 0u; sb < bpg; sb++) {
        uint64_t b = g * (uint64_t)bpg + sb;
        int32_t isum = 0;
        for (int i = 0; i < 32; i++) {
          isum += (int32_t)qrow[b * 32ull + (uint64_t)i] * (int32_t)x_q8[b].qs[i];
        }
        acc += (double)sc * (double)x_q8[b].d * (double)isum;
      }
    }
    return (float)acc;
  }

  if (spec->fmt == EUQ_FMT_H4_SWIZZLE || spec->fmt == EUQ_FMT_NF4_PRMT) {
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        const uint8_t* st_src = p0 + (j * n_st + t) * 256ull + half * 128ull;
        for (uint64_t b = 0ull; b < 8ull; b++) {
          uint8_t* dst32 = tmp_c + t * 256ull + b * 32ull;
          if (spec->fmt == EUQ_FMT_H4_SWIZZLE) unpack32_h4(st_src + b * 16ull, dst32);
          else                                 unpack32_nf4(st_src + b * 16ull, dst32);
        }
      }
    } else {
      const uint8_t* rsrc = p0 + r * (K / 2ull);
      for (uint64_t b = 0ull; b < K / 32ull; b++) {
        if (spec->fmt == EUQ_FMT_H4_SWIZZLE) unpack32_h4(rsrc + b * 16ull, tmp_c + b * 32ull);
        else                                 unpack32_nf4(rsrc + b * 16ull, tmp_c + b * 32ull);
      }
    }
    float cb_norm = 1.0f, std_max = 1.0f;
    const int8_t* cb = (spec->fmt == EUQ_FMT_NF4_PRMT)
                         ? get_cb16(spec->codebook_id, &cb_norm, &std_max) : NULL;
    double acc = 0.0;
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = pair_gu
        ? load_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull)
        : load_u16_le(p1 + (r * ng + g) * 2ull);
      float sc = euq_f16_to_f32(h16);
      double gsum = 0.0;
      for (uint32_t sb = 0u; sb < bpg; sb++) {
        uint64_t b = g * (uint64_t)bpg + sb;
        int32_t isum = 0;
        if (spec->fmt == EUQ_FMT_H4_SWIZZLE) {
          for (int i = 0; i < 32; i++) {
            isum += (int32_t)tmp_c[b * 32ull + (uint64_t)i] * (int32_t)x_q8[b].qs[i];
          }
          gsum += (double)x_q8[b].d * (double)isum - 8.0 * (double)x_q8[b].s;
        } else {
          for (int i = 0; i < 32; i++) {
            isum += (int32_t)cb[tmp_c[b * 32ull + (uint64_t)i]] * (int32_t)x_q8[b].qs[i];
          }
          gsum += (double)x_q8[b].d * (double)isum;
        }
      }
      acc += (double)sc * gsum;
    }
    return (spec->fmt == EUQ_FMT_NF4_PRMT) ? (float)(acc / (double)cb_norm) : (float)acc;
  }

  if (spec->fmt == EUQ_FMT_Q3H) {
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        const uint8_t* q2_src = p0 + (j * n_st + t) * 128ull + half * 64ull;
        const uint8_t* q1_src = p2 + (j * n_st + t) * 64ull  + half * 32ull;
        for (uint64_t b = 0ull; b < 4ull; b++) {
          uint64_t off = t * 256ull + b * 64ull;
          unpack64_q2_plane(q2_src + b * 16ull, tmp_c + off);
          unpack64_q3h_hi(q1_src + b * 8ull,    tmp_z + off);
        }
      }
    } else {
      const uint8_t* q2_row = p0 + r * (K / 4ull);
      const uint8_t* q1_row = p2 + r * (K / 8ull);
      for (uint64_t b = 0ull; b < K / 64ull; b++) {
        unpack64_q2_plane(q2_row + b * 16ull, tmp_c + b * 64ull);
        unpack64_q3h_hi(q1_row + b * 8ull,    tmp_z + b * 64ull);
      }
    }
    double acc = 0.0;
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = pair_gu
        ? load_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull)
        : load_u16_le(p1 + (r * ng + g) * 2ull);
      float sc = euq_f16_to_f32(h16);
      double gsum = 0.0;
      for (uint32_t sb = 0u; sb < bpg; sb++) {
        uint64_t b = g * (uint64_t)bpg + sb;
        int32_t isum = 0;
        for (int i = 0; i < 32; i++) {
          uint64_t k = b * 32ull + (uint64_t)i;
          uint8_t idx = (uint8_t)((tmp_c[k] & 3u) | ((tmp_z[k] & 1u) << 2));
          isum += (int32_t)EUQ_TABLE_LM3[idx] * (int32_t)x_q8[b].qs[i];
        }
        gsum += (double)x_q8[b].d * (double)isum;
      }
      acc += (double)sc * gsum;
    }
    return (float)(acc / 127.0);
  }

  if (spec->fmt == EUQ_FMT_Q25H) {
    if (pair_gu) {
      uint64_t j = r >> 1, half = r & 1ull, n_st = K / 256ull;
      for (uint64_t t = 0ull; t < n_st; t++) {
        const uint8_t* q2_src = p0 + (j * n_st + t) * 128ull + half * 64ull;
        const uint8_t* qm_src = p2 + (j * n_st + t) * 32ull  + half * 16ull;
        for (uint64_t b = 0ull; b < 4ull; b++) {
          unpack64_q2_plane(q2_src + b * 16ull, tmp_c + t * 256ull + b * 64ull);
          unpack64_q25h_qm(qm_src + b * 4ull,   tmp_z + t * 128ull + b * 32ull);
        }
      }
    } else {
      const uint8_t* q2_row = p0 + r * (K / 4ull);
      const uint8_t* qm_row = p2 + r * (K / 16ull);
      for (uint64_t b = 0ull; b < K / 64ull; b++) {
        unpack64_q2_plane(q2_row + b * 16ull, tmp_c + b * 64ull);
        unpack64_q25h_qm(qm_row + b * 4ull,   tmp_z + b * 32ull);
      }
    }
    double acc = 0.0;
    for (uint64_t g = 0ull; g < ng; g++) {
      uint16_t h16 = pair_gu
        ? load_u16_le(p1 + ((r >> 1) * ng + g) * 4ull + (r & 1ull) * 2ull)
        : load_u16_le(p1 + (r * ng + g) * 2ull);
      float sc = euq_f16_to_f32(h16);
      double gsum = 0.0;
      for (uint32_t sb = 0u; sb < bpg; sb++) {
        uint64_t b = g * (uint64_t)bpg + sb;
        int32_t isum = 0;
        for (int i = 0; i < 32; i++) {
          uint64_t k = b * 32ull + (uint64_t)i;
          int8_t lv = tmp_z[k >> 1] ? EUQ_TABLE_Q25_OUTER[tmp_c[k] & 3u]
                                    : EUQ_TABLE_Q25_INNER[tmp_c[k] & 3u];
          isum += (int32_t)lv * (int32_t)x_q8[b].qs[i];
        }
        gsum += (double)x_q8[b].d * (double)isum;
      }
      acc += (double)sc * gsum;
    }
    return (float)(acc / 127.0);
  }
  return 0.0f;
}

int euq_llm_gemv_q8(const uint8_t* W_euq, size_t W_bytes, uint64_t N, uint64_t K,
                    const EuqLlmSpec* spec, const EuqBlockQ8_1* x_q8, float* y_out) {
  EuqLlmLayout L;
  if (!W_euq || !x_q8 || !y_out || euq_llm_mat_layout(spec, N, K, &L) != 0) return -1;
  if ((uint64_t)W_bytes < L.total_bytes) return -1;

  uint8_t* tmp_c = (uint8_t*)malloc((size_t)K);
  uint8_t* tmp_z = (uint8_t*)malloc((size_t)K);
  if (!tmp_c || !tmp_z) { free(tmp_c); free(tmp_z); return -1; }

  for (uint64_t r = 0ull; r < N; r++) {
    y_out[r] = dot_row_q8(W_euq, &L, r, K, spec, x_q8, tmp_c, tmp_z);
  }
  free(tmp_c);
  free(tmp_z);
  return 0;
}

static float eval_act_gu(float g, float u, int act_kind) {
  float sg = 1.0f / (1.0f + expf(-g));
  if (act_kind == 0) {
    // Inkling 2 Mini SiTU(beta=4, lb=25)
    return 4.0f * tanhf(g * 0.25f) * sg * 25.0f * tanhf(u * 0.04f);
  }
  // Qwen4 SwiGLU: silu(g) * u
  return (g * sg) * u;
}

int euq_llm_moe_gu_q8(const uint8_t* W_euq, size_t W_bytes, uint64_t N_inter, uint64_t K,
                      const EuqLlmSpec* spec, const EuqBlockQ8_1* x_q8,
                      int act_kind, float* act_out) {
  EuqLlmLayout L;
  if (!W_euq || !x_q8 || !act_out || N_inter == 0ull) return -1;
  uint64_t N2 = 0ull;
  if (mul_u64_checked(N_inter, 2ull, &N2) != 0) return -1;
  if (euq_llm_mat_layout(spec, N2, K, &L) != 0) return -1;
  if ((uint64_t)W_bytes < L.total_bytes) return -1;

  uint8_t* tmp_c = (uint8_t*)malloc((size_t)K);
  uint8_t* tmp_z = (uint8_t*)malloc((size_t)K);
  if (!tmp_c || !tmp_z) { free(tmp_c); free(tmp_z); return -1; }

  for (uint64_t j = 0ull; j < N_inter; j++) {
    float gv = dot_row_q8(W_euq, &L, 2ull * j,        K, spec, x_q8, tmp_c, tmp_z);
    float uv = dot_row_q8(W_euq, &L, 2ull * j + 1ull, K, spec, x_q8, tmp_c, tmp_z);
    act_out[j] = eval_act_gu(gv, uv, act_kind);
  }
  free(tmp_c);
  free(tmp_z);
  return 0;
}

// ---- Quality Evaluation & Logit Verdict Metrics -----------------------------
void euq_llm_eval_array(const float* ref, const float* approx, size_t n,
                        double effective_bpw, EuqLlmQuality* out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  out->effective_bpw = effective_bpw;
  if (!ref || !approx || n == 0u) return;

  double ref_ss = 0.0, app_ss = 0.0, dot = 0.0, err_ss = 0.0, max_abs = 0.0;
  for (size_t i = 0u; i < n; i++) {
    double a = (double)ref[i];
    double b = (double)approx[i];
    double d = a - b;
    double ad = fabs(d);
    ref_ss += a * a;
    app_ss += b * b;
    dot    += a * b;
    err_ss += d * d;
    if (ad > max_abs) max_abs = ad;
  }
  double ref_rms = sqrt(ref_ss / (double)n);
  out->sqnr_db     = (err_ss > 1e-30) ? (10.0 * log10((ref_ss + 1e-30) / err_ss)) : 99.0;
  out->cosine_sim  = (ref_ss > 1e-30 && app_ss > 1e-30) ? (dot / sqrt(ref_ss * app_ss)) : 0.0;
  out->rms_rel_err = (ref_ss > 1e-30) ? sqrt(err_ss / ref_ss) : 0.0;
  out->max_abs_err = max_abs;
  out->max_rel_err = max_abs / (ref_rms + 1e-12);
}

static int cmp_double_asc(const void* a, const void* b) {
  double da = *(const double*)a;
  double db = *(const double*)b;
  return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

int euq_llm_eval_logits(const float* ref_logits, const float* approx_logits,
                        uint32_t n_pos, uint32_t V, float softcap,
                        EuqLlmLogitQuality* out) {
  if (!ref_logits || !approx_logits || !out || n_pos == 0u || V == 0u) return -1;
  memset(out, 0, sizeof *out);
  out->n_positions     = n_pos;
  out->min_flip_margin = -1.0;

  double* kls = (double*)malloc((size_t)n_pos * sizeof(double));
  if (!kls) return -1;

  double ref_ss = 0.0, app_ss = 0.0, dot = 0.0, err_ss = 0.0;
  double kl_sum = 0.0, kl_max = 0.0;
  uint32_t matches = 0u;

  for (uint32_t p = 0u; p < n_pos; p++) {
    const float* r = ref_logits    + (size_t)p * (size_t)V;
    const float* a = approx_logits + (size_t)p * (size_t)V;

    double r_max = -1e30, r_2nd = -1e30, a_max = -1e30;
    uint32_t r_arg = 0u, a_arg = 0u;

    for (uint32_t v = 0u; v < V; v++) {
      double rv = (double)r[v];
      double av = (double)a[v];
      if (softcap > 0.0f) {
        double c = (double)softcap;
        rv = c * tanh(rv / c);
        av = c * tanh(av / c);
      }
      ref_ss += rv * rv;
      app_ss += av * av;
      dot    += rv * av;
      double diff = rv - av;
      err_ss += diff * diff;

      if (rv > r_max) { r_2nd = r_max; r_max = rv; r_arg = v; }
      else if (rv > r_2nd) { r_2nd = rv; }
      if (av > a_max) { a_max = av; a_arg = v; }
    }

    if (r_arg == a_arg) {
      matches++;
    } else {
      double margin = r_max - r_2nd;
      if (out->min_flip_margin < 0.0 || margin < out->min_flip_margin) out->min_flip_margin = margin;
      if (margin > out->max_flip_margin) out->max_flip_margin = margin;
    }

    // Exact log-sum-exp KL(P_ref || P_approx)
    double z_r = 0.0, z_a = 0.0;
    for (uint32_t v = 0u; v < V; v++) {
      double rv = (double)r[v];
      double av = (double)a[v];
      if (softcap > 0.0f) {
        double c = (double)softcap;
        rv = c * tanh(rv / c);
        av = c * tanh(av / c);
      }
      z_r += exp(rv - r_max);
      z_a += exp(av - a_max);
    }
    if (z_r < 1e-300) z_r = 1e-300;
    if (z_a < 1e-300) z_a = 1e-300;
    double lse_r = r_max + log(z_r);
    double lse_a = a_max + log(z_a);
    double kl = 0.0;
    for (uint32_t v = 0u; v < V; v++) {
      double rv = (double)r[v];
      double av = (double)a[v];
      if (softcap > 0.0f) {
        double c = (double)softcap;
        rv = c * tanh(rv / c);
        av = c * tanh(av / c);
      }
      double log_pr = rv - lse_r;
      double log_pa = av - lse_a;
      double pr = exp(log_pr);
      if (pr > 1e-18) kl += pr * (log_pr - log_pa);
    }
    if (kl < 0.0) kl = 0.0;
    kls[p] = kl;
    kl_sum += kl;
    if (kl > kl_max) kl_max = kl;
  }

  qsort(kls, (size_t)n_pos, sizeof(double), cmp_double_asc);
  uint32_t idx99 = (uint32_t)((double)(n_pos - 1u) * 0.99);
  out->top1_matches   = matches;
  out->top1_agree_pct = 100.0 * (double)matches / (double)n_pos;
  out->kl_mean        = kl_sum / (double)n_pos;
  out->kl_p99         = kls[idx99];
  out->kl_max         = kl_max;
  out->logit_sqnr_db  = (err_ss > 1e-30) ? (10.0 * log10((ref_ss + 1e-30) / err_ss)) : 99.0;
  out->logit_cosine   = (ref_ss > 1e-30 && app_ss > 1e-30) ? (dot / sqrt(ref_ss * app_ss)) : 0.0;

  free(kls);
  return 0;
}

// ---- EUQ-LoopMix Depth & Sensitivity-Aware Mixed-Precision Planners ---------
static EuqLlmSpec make_spec(uint32_t fmt, uint32_t cb, uint32_t G, uint32_t hblk, uint32_t extra_flags) {
  EuqLlmSpec s;
  s.fmt          = fmt;
  s.flags        = EUQ_TFLAG_SPLIT_PLANE | EUQ_TFLAG_WARP_SWIZZLE
                 | (hblk ? EUQ_TFLAG_HADAMARD : 0u)
                 | (G == 128u ? EUQ_TFLAG_G128 : 0u)
                 | extra_flags;
  s.group_size   = G;
  s.hadamard_blk = hblk;
  s.rht_seed     = EUQ_LLM_RHT_SEED;
  s.codebook_id  = cb;
  return s;
}

static double spec_bpw(const EuqLlmSpec* s) {
  if (s->fmt == EUQ_FMT_Q8_SPLIT) return 8.0 + 16.0 / (double)s->group_size;
  if (s->fmt == EUQ_FMT_H4_SWIZZLE || s->fmt == EUQ_FMT_NF4_PRMT) return 4.0 + 16.0 / (double)s->group_size;
  if (s->fmt == EUQ_FMT_Q3H)  return 3.0 + 16.0 / (double)s->group_size;
  if (s->fmt == EUQ_FMT_Q25H) return 2.5 + 16.0 / (double)s->group_size;
  return 16.0;
}

int euq_loopmix_plan_inkling(EuqLoopMixTier tier, double sustained_gbs,
                             int use_screened_unembed, const double* layer_sens_24,
                             EuqLoopMixModelSummary* out) {
  if (!out || sustained_gbs <= 0.0) return -1;
  memset(out, 0, sizeof *out);
  snprintf(out->model_name, sizeof out->model_name, "Inkling-2-Mini (24L/48v Looped MoE)");
  out->n_phys_layers    = 24;
  out->n_visits_per_tok = 48;
  out->tier             = (int)tier;

  // Exact Inkling 2 Mini shapes from Inkling-2-Mini-SQ-20.strata manifest:
  //   Attn trunk per layer: wq_du(3072x2304) + gate(3072x2304) + wk(1024x2304) + wv(1024x2304) + wr(384x2304) + wo(2304x3072)
  //     = 26,738,688 params/layer.
  //   MoE per expert: gu(2304x2304 = 5,308,416) + dn(2304x1152 = 2,654,208) = 7,962,624 params/expert.
  //   128 experts/layer (top-8 active/visit); core [6..17] visited 3x/tok, outer [0..5],[18..23] visited 1x/tok.
  const double attn_params_l = 26738688.0;
  const double gu_params_e   = 5308416.0;
  const double dn_params_e   = 2654208.0;
  const double n_exp         = 128.0;
  const double top_k         = 8.0;

  double total_model_bytes  = 0.0;
  double trunk_tok_bytes    = 0.0;
  double moe_tok_bytes      = 0.0;
  double total_vis_params   = 0.0;
  double total_vis_bits     = 0.0;

  for (int l = 0; l < 24; l++) {
    EuqLoopMixLayerPlan* lp = &out->layers[l];
    int is_core   = (l >= 6 && l < 18) ? 1 : 0;
    int is_final  = (l >= 20) ? 1 : 0;
    int is_early  = (l <= 5) ? 1 : 0;
    int visits    = is_core ? 3 : 1;

    lp->phys_layer     = l;
    lp->visits_per_tok = visits;
    lp->is_loop_core   = is_core;
    lp->is_boundary    = (l == 0 || is_final) ? 1 : 0;
    lp->sensitivity_score = layer_sens_24 ? layer_sens_24[l]
                                          : (is_core ? 3.0 : (is_final ? 2.5 : (l == 0 ? 1.8 : 1.0)));

    uint32_t core_flag = is_core ? EUQ_TFLAG_LOOP_CORE : 0u;
    uint32_t gu_flag   = EUQ_TFLAG_PAIR_GATE_UP | core_flag;

    if (tier == EUQ_LOOPMIX_QUALITY) {
      // Quality tier: keep attention trunk & looped core + final L20..23 GU high-fidelity (LM4 4.25 bpw),
      // down-projections at Q3H (3.25 bpw) in outer/core except final L20..23 at LM4 (4.25 bpw).
      lp->attn_spec   = (is_core || is_final || l == 0)
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, core_flag)
                          : make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, core_flag);
      lp->moe_gu_spec = (is_core || is_final)
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, gu_flag)
                          : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, gu_flag);
      lp->moe_dn_spec = is_final
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, core_flag)
                          : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, core_flag);
    } else if (tier == EUQ_LOOPMIX_BALANCED) {
      // Balanced tier: LM4 core attention & core GU + final L20..23; Q3H core DN & outer GU; Q25H early outer DN!
      lp->attn_spec   = (is_core || is_final)
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, core_flag)
                          : make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 128u, 128u, core_flag);
      lp->moe_gu_spec = (is_core || is_final)
                          ? make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, gu_flag)
                          : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, gu_flag);
      lp->moe_dn_spec = is_final
                          ? make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, core_flag)
                          : (is_early ? make_spec(EUQ_FMT_Q25H, EUQ_CB_DUAL25, 64u, 64u, core_flag)
                                      : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, core_flag));
    } else {
      // Turbo tier: sub-3.5 bpw active average! Final L20..23 protected at LM4; core at Q3H (3.25 bpw); early outer at Q25H (2.75 bpw)!
      lp->attn_spec   = (is_final || l == 0)
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, core_flag)
                          : make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 128u, 128u, core_flag);
      lp->moe_gu_spec = is_final
                          ? make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, gu_flag)
                          : (is_early ? make_spec(EUQ_FMT_Q25H, EUQ_CB_DUAL25, 64u, 64u, gu_flag)
                                      : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, gu_flag));
      lp->moe_dn_spec = is_final
                          ? make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, core_flag)
                          : make_spec(EUQ_FMT_Q25H, EUQ_CB_DUAL25, 64u, 64u, core_flag);
    }

    double bpw_a  = spec_bpw(&lp->attn_spec);
    double bpw_gu = spec_bpw(&lp->moe_gu_spec);
    double bpw_dn = spec_bpw(&lp->moe_dn_spec);

    double layer_trunk_b = attn_params_l * (bpw_a / 8.0);
    double exp_gu_b      = gu_params_e   * (bpw_gu / 8.0);
    double exp_dn_b      = dn_params_e   * (bpw_dn / 8.0);

    total_model_bytes += layer_trunk_b + n_exp * (exp_gu_b + exp_dn_b);
    trunk_tok_bytes   += (double)visits * layer_trunk_b;
    moe_tok_bytes     += (double)visits * top_k * (exp_gu_b + exp_dn_b);

    total_vis_params  += (double)visits * (attn_params_l + top_k * (gu_params_e + dn_params_e));
    total_vis_bits    += (double)visits * (attn_params_l * bpw_a + top_k * (gu_params_e * bpw_gu + dn_params_e * bpw_dn));
  }

  // Embed [201024, 2304] (EUQ-H4 4.25 bpw = 246 MB on disk, ~1.2 KB read/tok)
  // Unembed [201024, 2304]: LM4 (4.25 bpw = 246 MB full) or Q8_SPLIT/BF16 with i8-dp4a screen (~116 MB read/tok)
  // Small F32 tensors (routers 24*128*2304*4=28.3 MB, controllers 12*4*(64*4608+2*2304*64)*4=113.2 MB, norms/convs ~12 MB)
  double embed_bytes   = 201024.0 * 2304.0 * (4.25 / 8.0);
  double unembed_full  = 201024.0 * 2304.0 * ((tier == EUQ_LOOPMIX_TURBO) ? (4.25 / 8.0) : (8.25 / 8.0));
  double unembed_tok   = use_screened_unembed ? (201024.0 * 2304.0 * 0.25 + 8192.0 * 2304.0 * 2.0) : unembed_full;
  double f32_misc_disk = 154.0e6;
  double misc_kv_tok   = 118.0e6; // routers + loop controllers (36 core visits) + SWA/Global KV @ ctx=2048

  total_model_bytes += embed_bytes + unembed_full + f32_misc_disk;

  out->total_model_gb        = total_model_bytes / 1e9;
  out->trunk_bytes_per_tok   = trunk_tok_bytes;
  out->moe_bytes_per_tok     = moe_tok_bytes;
  out->unembed_bytes_per_tok = unembed_tok;
  out->misc_kv_bytes_per_tok = misc_kv_tok;
  out->total_gb_per_tok      = (trunk_tok_bytes + moe_tok_bytes + unembed_tok + misc_kv_tok) / 1e9;
  out->avg_active_bpw        = (total_vis_params > 0.0) ? (total_vis_bits / total_vis_params) : 0.0;

  // Projected B=1 tok/s from measured sustained GB/s + kernel launch overhead floor (~0.75 ms graph floor)
  double bw_ms   = (out->total_gb_per_tok / sustained_gbs) * 1000.0;
  double tot_ms  = bw_ms + 0.75;
  out->est_toks_s_b1 = 1000.0 / tot_ms;
  // DSpark Tree-8 W=4 verify (alpha ~3.3 tok/verify on Code; draft ~0.75ms + verify ~1.15*B1)
  double verify_ms = 0.75 + (bw_ms * 1.12 + 0.85);
  out->est_toks_s_spec = 3.30 * (1000.0 / verify_ms);
  return 0;
}

int euq_loopmix_plan_qwen4(EuqLoopMixTier tier, double sustained_gbs,
                           const double* layer_sens_40,
                           EuqLoopMixModelSummary* out) {
  if (!out || sustained_gbs <= 0.0) return -1;
  memset(out, 0, sizeof *out);
  snprintf(out->model_name, sizeof out->model_name, "Qwen4-35B-A3B (40L Hybrid GDN+QSA MoE)");
  out->n_phys_layers    = 40;
  out->n_visits_per_tok = 40;
  out->tier             = (int)tier;

  // Exact Qwen4-35B-A3B shapes from GGUF manifest:
  //   30 GDN layers: attn_qkv_gate (12288x2048) + ssm_out (2048x4096) = 33,554,432 params
  //   10 QSA layers: q(8192x2048)+k(512x2048)+v(512x2048)+o(2048x4096) = 27,262,976 params
  //   40 layers HC: hc_attn_dn(260x8192)+hc_attn_up(8192x256)+hc_ffn_dn(260x8192)+hc_ffn_up(8192x256) = 8,454,144 params/layer
  //   40 layers MoE: 256 exp (top-8), gate(512x2048)+up(512x2048)=2,097,152, down(2048x512)=1,048,576; plus 1 shared exp
  const double gu_params_e = 2097152.0;
  const double dn_params_e = 1048576.0;
  const double n_exp       = 256.0;
  const double top_k       = 8.0;

  double total_model_bytes = 0.0;
  double trunk_tok_bytes   = 0.0;
  double moe_tok_bytes     = 0.0;
  double total_vis_params  = 0.0;
  double total_vis_bits    = 0.0;

  for (int l = 0; l < 40; l++) {
    EuqLoopMixLayerPlan* lp = &out->layers[l];
    int is_qsa      = ((l % 4) == 3) ? 1 : 0;
    int is_boundary = (l <= 3 || l >= 36) ? 1 : 0;
    double attn_p   = is_qsa ? 27262976.0 : 33554432.0;
    double hc_p     = 8454144.0;
    double shexp_p  = gu_params_e + dn_params_e;

    lp->phys_layer        = l;
    lp->visits_per_tok    = 1;
    lp->is_loop_core      = is_qsa;
    lp->is_boundary       = is_boundary;
    lp->sensitivity_score = layer_sens_40 ? layer_sens_40[l] : (is_boundary ? 2.8 : (is_qsa ? 1.8 : 1.0));

    uint32_t bflag   = is_boundary ? EUQ_TFLAG_LOOP_CORE : 0u;
    uint32_t gu_flag = EUQ_TFLAG_PAIR_GATE_UP | bflag;

    if (tier == EUQ_LOOPMIX_QUALITY) {
      lp->attn_spec   = make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, bflag);
      lp->moe_gu_spec = is_boundary
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, gu_flag)
                          : make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, gu_flag);
      lp->moe_dn_spec = is_boundary
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, bflag)
                          : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, bflag);
    } else if (tier == EUQ_LOOPMIX_BALANCED) {
      lp->attn_spec   = is_boundary
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, bflag)
                          : make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, bflag);
      lp->moe_gu_spec = is_boundary
                          ? make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, gu_flag)
                          : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, gu_flag);
      lp->moe_dn_spec = is_boundary
                          ? make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, bflag)
                          : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, bflag);
    } else {
      lp->attn_spec   = is_boundary
                          ? make_spec(EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, 64u, 64u, bflag)
                          : make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 128u, 128u, bflag);
      lp->moe_gu_spec = is_boundary
                          ? make_spec(EUQ_FMT_H4_SWIZZLE, EUQ_CB_NONE, 64u, 64u, gu_flag)
                          : make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, gu_flag);
      lp->moe_dn_spec = is_boundary
                          ? make_spec(EUQ_FMT_Q3H, EUQ_CB_LM3, 64u, 64u, bflag)
                          : make_spec(EUQ_FMT_Q25H, EUQ_CB_DUAL25, 64u, 64u, bflag);
    }

    double bpw_a  = spec_bpw(&lp->attn_spec);
    double bpw_hc = (tier == EUQ_LOOPMIX_TURBO) ? 4.25 : 8.25; // HC at Q8_SPLIT (Quality/Balanced) or LM4 (Turbo)
    double bpw_gu = spec_bpw(&lp->moe_gu_spec);
    double bpw_dn = spec_bpw(&lp->moe_dn_spec);

    double layer_trunk_b = attn_p * (bpw_a / 8.0) + hc_p * (bpw_hc / 8.0) + shexp_p * (bpw_a / 8.0);
    double exp_gu_b      = gu_params_e * (bpw_gu / 8.0);
    double exp_dn_b      = dn_params_e * (bpw_dn / 8.0);

    total_model_bytes += layer_trunk_b + n_exp * (exp_gu_b + exp_dn_b);
    trunk_tok_bytes   += layer_trunk_b;
    moe_tok_bytes     += top_k * (exp_gu_b + exp_dn_b);

    total_vis_params  += attn_p + hc_p + shexp_p + top_k * (gu_params_e + dn_params_e);
    total_vis_bits    += attn_p * bpw_a + hc_p * bpw_hc + shexp_p * bpw_a
                       + top_k * (gu_params_e * bpw_gu + dn_params_e * bpw_dn);
  }

  // Output.weight [248320, 2048] at LM4 (270 MB) or Q6 (417 MB); token_embd at H4 (270 MB); router+state+KV (~290 MB/tok)
  double embed_b   = 248320.0 * 2048.0 * (4.25 / 8.0);
  double unembed_b = 248320.0 * 2048.0 * ((tier == EUQ_LOOPMIX_QUALITY) ? (6.5 / 8.0) : (4.25 / 8.0));
  double misc_disk = 140.0e6;
  double misc_tok  = 295.0e6; // routers 84 MB + GDN state R+W 132 MB + QSA KV@2048 42 MB + misc 37 MB

  total_model_bytes += embed_b + unembed_b + misc_disk;

  out->total_model_gb        = total_model_bytes / 1e9;
  out->trunk_bytes_per_tok   = trunk_tok_bytes;
  out->moe_bytes_per_tok     = moe_tok_bytes;
  out->unembed_bytes_per_tok = unembed_b;
  out->misc_kv_bytes_per_tok = misc_tok;
  out->total_gb_per_tok      = (trunk_tok_bytes + moe_tok_bytes + unembed_b + misc_tok) / 1e9;
  out->avg_active_bpw        = (total_vis_params > 0.0) ? (total_vis_bits / total_vis_params) : 0.0;

  double bw_ms  = (out->total_gb_per_tok / sustained_gbs) * 1000.0;
  double tot_ms = bw_ms + 0.55;
  out->est_toks_s_b1   = 1000.0 / tot_ms;
  // 1-layer MTP (blk.40): ~1.72x accepted tokens per step at ~1.06x verify time
  out->est_toks_s_spec = 1.72 * (1000.0 / (tot_ms * 1.06 + 0.35));
  return 0;
}

const char* euq_llm_fmt_name(uint32_t fmt) {
  switch (fmt) {
    case EUQ_FMT_Q8_SPLIT:   return "EUQ-Q8-SPLIT";
    case EUQ_FMT_H4_SWIZZLE: return "EUQ-H4";
    case EUQ_FMT_NF4_PRMT:   return "EUQ-NF4-PRMT";
    case EUQ_FMT_Q3H:        return "EUQ-Q3H";
    case EUQ_FMT_Q25H:       return "EUQ-Q2.5H";
    default:                 return "UNKNOWN";
  }
}

const char* euq_llm_cb_name(uint32_t cb) {
  switch (cb) {
    case EUQ_CB_NONE:     return "INT4-SYM";
    case EUQ_CB_NF4:      return "NF4";
    case EUQ_CB_LM4:      return "LM4";
    case EUQ_CB_FP4_E2M1: return "FP4-E2M1";
    case EUQ_CB_E3M0:     return "FP4-E3M0";
    case EUQ_CB_LM3:      return "LM3";
    case EUQ_CB_DUAL25:   return "DUAL25";
    default:              return "UNK";
  }
}
