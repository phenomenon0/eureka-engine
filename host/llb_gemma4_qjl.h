/*
 * host/llb_gemma4_qjl.h — Unbiased H-Q8_0+1b QJL & Block-Structured TurboQuant-3.5
 *
 * Wave 2 (W2-2) KV Quantization Substrate for Gemma-4 26B-A4B:
 *   1. H-Q8_0 + 1-bit QJL (SWA hd=256 active MoE router-flip cliff cure):
 *      - 2 x H_128 Rademacher-Hadamard pre-rotation destroys 25x channel
 *        outliers before 128-wide symmetric INT8 quantization (132 B H-Q8_0).
 *      - Exact 2-stage orthogonal Rademacher-Hadamard 1-bit Quantized
 *        Johnson-Lindenstrauss (QJL) residual sketch
 *        S = (H_128 D_sigma3 / sqrt(128)) * (H_128 D_sigma2 / sqrt(128))
 *        (S^T S = I_128, 48-byte zero-float basis!) cancels cross-row variance
 *        (2.45x lower std than non-orthogonal Gaussian-diagonal JL) and uses
 *        the exact finite-d=128 spherical constant 1/(m * E_{S^127}[|u_1|]) to
 *        achieve unbiased inner products E[<q, k>_hat] = <q, k> in 148 B/128d.
 *
 *   2. Block-Structured TurboQuant-3.5 (Folded Global K=V hd=512, 2.19 KiB/tok):
 *      - Respects NeoX RoPE vs Hadamard non-commutativity (R_theta H_512 !=
 *        H_512 R_theta) by partitioning hd=512 into:
 *          * blk_unrot[0..2]: 3 x H_128 across the 384 position-free dims
 *            ([64..191], [192..255] U [320..383], [384..511]) -> ZERO inverse
 *            Hadamards inside the FlashDecode KV loop!
 *          * blk_rope: 1 x H_128 across the 128 NeoX RoPE dims ([0..63] paired
 *            interleaved with [256..319]) -> position-free storage with exact
 *            in-register inverse FWHT + adjoint R_{-kpos} QJL probe!
 *      - Uses exact finite-d Beta(127/2, 127/2) 3-bit symmetric Lloyd-Max
 *        centroids (48 B) + 32-bit 1-bit QJL residual sketch (4 B) + FP16
 *        (scale, gamma_r) header (4 B) = exact 56 B / 128 dims = 224 B / head.
 *      - Across Gemma-4 26B's 5 Global layers x 2 KV heads (10 heads/tok):
 *        exact 2,240 B/tok = 2.1875 KiB/tok (9.1429x smaller than 20.0 KiB/tok
 *        stock dual-FP16; 280.00 MiB at 128K context).
 *
 * Standalone C11 + optional NVCC sm_86 CUDA kernels (#ifdef __CUDACC__).
 */

#ifndef LLB_GEMMA4_QJL_H
#define LLB_GEMMA4_QJL_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Gemma-4 26B-A4B Architectural Constants ---------------------------- */
#define LLB_G4_N_LAYERS_TOTAL      30u
#define LLB_G4_N_SWA_LAYERS        25u
#define LLB_G4_N_GLOB_LAYERS        5u
#define LLB_G4_SWA_HEAD_DIM       256u
#define LLB_G4_SWA_N_KV             8u
#define LLB_G4_SWA_N_HEAD          16u
#define LLB_G4_SWA_WIN           1024u
#define LLB_G4_GLOB_HEAD_DIM      512u
#define LLB_G4_GLOB_N_KV            2u
#define LLB_G4_GLOB_N_HEAD         16u
#define LLB_G4_GLOB_ROPE_PAIRS     64u
#define LLB_G4_QJL_BLK            128u

/* Exact finite-d (d=128) scaled Beta(63.5, 63.5) 3-bit Lloyd-Max constants:
 * Marginal Z = sqrt(128) * u_1 for u ~ Unif(S^{127}), E[Z^2] = 1, MSE = 0.0339659.
 */
#define LLB_TQ35_BETA128_C0  0.244424873f
#define LLB_TQ35_BETA128_C1  0.753330160f
#define LLB_TQ35_BETA128_C2  1.336598886f
#define LLB_TQ35_BETA128_C3  2.131470844f

#define LLB_TQ35_BETA128_T1  0.498877516f
#define LLB_TQ35_BETA128_T2  1.044964523f
#define LLB_TQ35_BETA128_T3  1.734034865f

/* Exact finite-d (d=128) spherical QJL scaling factors for orthogonal S in O(128):
 *   E_{u ~ Unif(S^{127})}[|u_1|] = 2 * Gamma(64) / (127 * sqrt(pi) * Gamma(63.5))
 *                                = 0.0706615727
 *   c_QJL(m, 128) = 1.0 / (m * E[|u_1|])  [eliminates O(1/d) Stirling bias!]
 */
#define LLB_QJL_SCALE_M128   0.1105622150f    /* 1 / (128 * E_{S^127}[|u_1|]) */
#define LLB_QJL_SCALE_M32    0.4422488602f    /* 1 / (32  * E_{S^127}[|u_1|]) */
#define LLB_QJL_INV_SQRT128  0.088388347648f  /* 1.0 / sqrt(128.0)            */

#if defined(__cplusplus)
#define LLB_QJL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define LLB_QJL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

/* ---- Quantized Block Layouts -------------------------------------------- */

/* 1. Hadamard-rotated 128-wide INT8 MSE block WITHOUT QJL (8.50 bpw = 136 B,
 *    exact byte parity with 4 x 34 B Q8_0: 128-wide FWHT destroys 25x outliers
 *    while 4 sub-block-32 FP16 scales match Q8_0's 2.07*sigma granularity!)
 */
typedef struct {
  uint16_t d_f16[4];      /* 4 x 32-elem sub-block FP16 scales (amax_s / 127) */
  int8_t   qs[128];       /* RNE quantized Hadamard coordinates in [-127, 127] */
} LlbBlockHQ8_128;

LLB_QJL_STATIC_ASSERT(sizeof(LlbBlockHQ8_128) == 136u,
                      "LlbBlockHQ8_128 must be 136 bytes (exact Q8_0 size)");

/* 2. Hadamard-rotated 128-wide INT8 + 128-bit Unbiased QJL residual (9.75 bpw) */
typedef struct {
  uint16_t d_f16[4];      /* 4 x 32-elem Stage-1 H-Q8_0 FP16 scales */
  uint16_t gamma_r_f16;   /* Stage-2 residual L2 norm ||r||_2 in IEEE-754 FP16 */
  uint16_t reserved;      /* 0 (keeps 4-byte alignment for qjl_signs) */
  uint32_t qjl_signs[4];  /* 128 1-bit QJL signs: bit=1 -> +1, bit=0 -> -1 */
  int8_t   qs[128];       /* Stage-1 rotated INT8 coordinates in [-127, 127] */
} LlbBlockHQ8Qjl128;

LLB_QJL_STATIC_ASSERT(sizeof(LlbBlockHQ8Qjl128) == 156u,
                      "LlbBlockHQ8Qjl128 must be 156 bytes");

/* SWA hd=256 (2 x H_128) Key & Value records */
typedef struct {
  LlbBlockHQ8_128 blocks[2];
} LlbSwaVecHQ8_256;

typedef struct {
  LlbBlockHQ8Qjl128 blocks[2];
} LlbSwaKeyHQ8Qjl256;

LLB_QJL_STATIC_ASSERT(sizeof(LlbSwaVecHQ8_256) == 272u,
                      "LlbSwaVecHQ8_256 must be 272 bytes");
LLB_QJL_STATIC_ASSERT(sizeof(LlbSwaKeyHQ8Qjl256) == 312u,
                      "LlbSwaKeyHQ8Qjl256 must be 312 bytes");

/* 3. TurboQuant-3.5 128-dim block: 3-bit Beta(63.5,63.5) Lloyd-Max + 32b QJL
 *    Exact 56 bytes / 128 dims = 3.5000 bits/dim INCLUDING FP16 scales & QJL!
 *    idx3b[0..3]  = bit 0 of magnitude index (0..3) across 128 coords
 *    idx3b[4..7]  = bit 1 of magnitude index (0..3) across 128 coords
 *    idx3b[8..11] = sign bit (1 => >= 0, 0 => < 0) across 128 coords
 */
typedef struct {
  uint16_t scale_f16;     /* Block RMS scale ||x||_2 / sqrt(128) in FP16 */
  uint16_t gamma_r_f16;   /* Residual L2 norm ||r||_2 in FP16 */
  uint32_t qjl_signs;     /* 32-bit 1-bit QJL sketch (rows 4*l, l=0..31) */
  uint32_t idx3b[12];     /* 3 x 128-bit bitplanes for 128 x 3-bit centroids */
} LlbBlockTQ35_128;

LLB_QJL_STATIC_ASSERT(sizeof(LlbBlockTQ35_128) == 56u,
                      "LlbBlockTQ35_128 must be 56 bytes (exact 3.50 bpw)");

/* Gemma-4 Folded Global K=V hd=512 record:
 *   blk_rope     : 128 NeoX RoPE dims ([0..63] interleaved with [256..319])
 *   blk_unrot[0] : 128 unrotated dims [64..191]
 *   blk_unrot[1] : 128 unrotated dims [192..255] U [320..383]
 *   blk_unrot[2] : 128 unrotated dims [384..511]
 * Total = 4 x 56 = 224 bytes/head -> 10 heads/tok = 2,240 B/tok (2.1875 KiB/tok).
 */
typedef struct {
  LlbBlockTQ35_128 blk_rope;
  LlbBlockTQ35_128 blk_unrot[3];
} LlbGlobalHeadTQ35_512;

LLB_QJL_STATIC_ASSERT(sizeof(LlbGlobalHeadTQ35_512) == 224u,
                      "LlbGlobalHeadTQ35_512 must be 224 bytes (2.1875 KiB/tok)");

/* Deterministic 48-byte per-128d-block orthogonal Rademacher-Hadamard basis */
typedef struct {
  uint32_t sigma1_mask[4]; /* 128 Rademacher bits for Stage-1 Pi = H D_s1 / sqrt(128) */
  uint32_t sigma2_mask[4]; /* 128 Rademacher bits for Stage-2 QJL inner H D_s2        */
  uint32_t sigma3_mask[4]; /* 128 Rademacher bits for Stage-2 QJL outer H D_s3        */
} LlbQjlBasis128;

LLB_QJL_STATIC_ASSERT(sizeof(LlbQjlBasis128) == 48u,
                      "LlbQjlBasis128 must be compact 48 bytes (0 float tables)");

typedef struct {
  LlbQjlBasis128 blk[2];
} LlbQjlBasis256;

typedef struct {
  LlbQjlBasis128 rope;
  LlbQjlBasis128 unrot[3];
} LlbQjlBasis512;

/* Pre-transformed query state (computed ONCE per query outside the KV loop!) */
typedef struct {
  float q_hat[2][128];     /* Pi_b * q_b for Stage-1 MSE dot product */
  float q_s[2][128];       /* S_b * (Pi_b * q_b) for 128-bit QJL correction */
} LlbSwaQueryPrep256;

typedef struct {
  float q_rope_interleaved[128]; /* Raw (q[p], q[256+p]) for adjoint R_{-kpos} */
  float q_unrot_hat[3][128];     /* Pi_b * q_unrot[b] (0 inner-loop FWHTs!) */
  float q_unrot_s32[3][32];      /* 32 selected rows (4*l) of S_b * q_unrot_hat[b] */
} LlbGlobalQueryPrep512;

/* ---- Exact IEEE-754 FP16 & RNE Helpers ---------------------------------- */

static inline float llb_qjl_h2f_ieee(uint16_t h) {
  uint32_t s = ((uint32_t)h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t u;
  if (e == 0u) {
    if (m == 0u) {
      u = s;
    } else {
      while (!(m & 1024u)) {
        m <<= 1;
        e--;
      }
      m &= 1023u;
      u = s | ((e + 113u) << 23) | (m << 13);
    }
  } else if (e == 31u) {
    u = s | 0x7f800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint16_t llb_qjl_f2h_ieee(float f) {
  uint32_t u = 0u;
  memcpy(&u, &f, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t abs_u = u & 0x7fffffffu;
  if (abs_u >= 0x7f800000u) {
    if (abs_u > 0x7f800000u) {
      return (uint16_t)(sign | 0x7e00u | ((abs_u >> 13) & 0x01ffu));
    }
    return (uint16_t)(sign | 0x7c00u);
  }
  if (abs_u >= 0x477ff000u) {
    return (uint16_t)(sign | 0x7c00u);
  }
  if (abs_u < 0x38800000u) {
    int shift = 126 - (int)(abs_u >> 23);
    if (shift > 24) return (uint16_t)sign;
    uint32_t mant = (abs_u & 0x007fffffu) | 0x00800000u;
    uint32_t half_bit = 1u << (shift - 1);
    uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = mant & mask;
    uint32_t res = mant >> shift;
    if (rem > half_bit || (rem == half_bit && (res & 1u))) res++;
    return (uint16_t)(sign | res);
  }
  uint32_t exp = ((abs_u >> 23) - 112u) << 10;
  uint32_t mant = abs_u & 0x007fffffu;
  uint32_t round_bias = 0x00000fffu + ((mant >> 13) & 1u);
  uint32_t rounded = (exp | (mant >> 13)) + ((mant + round_bias) >> 13) - (mant >> 13);
  return (uint16_t)(sign | rounded);
}

static inline int llb_qjl_rni_s32(float x) {
  double d = (double)x;
  double fl = floor(d);
  double frac = d - fl;
  if (frac > 0.5) return (int)(fl + 1.0);
  if (frac < 0.5) return (int)fl;
  int64_t fi = (int64_t)fl;
  return (int)((fi & 1) ? (fi + 1) : fi);
}

/* Compatible Q8_0 block-32 baseline matching host/llb_gemma4_paged.h:216 */
#ifndef LLB_GEMMA4_PAGED_H
static inline void g4_cpu_pack_q8_0_blocks(const uint16_t* src_f16,
                                           uint8_t* dst_q8,
                                           int n_blocks) {
  for (int b = 0; b < n_blocks; b++) {
    const uint16_t* s = src_f16 + (size_t)b * 32u;
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
      v[i] = llb_qjl_h2f_ieee(s[i]);
      float av = fabsf(v[i]);
      if (av > amax) amax = av;
    }
    float d = amax / 127.0f;
    uint16_t dh = llb_qjl_f2h_ieee(d);
    float df = llb_qjl_h2f_ieee(dh);
    uint8_t* out = dst_q8 + (size_t)b * 34u;
    out[0] = (uint8_t)(dh & 0xffu);
    out[1] = (uint8_t)(dh >> 8);
    for (int i = 0; i < 32; i++) {
      int q = 0;
      if (df > 0.0f) {
        q = llb_qjl_rni_s32(v[i] / df);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
      }
      out[2 + i] = (uint8_t)(int8_t)q;
    }
  }
}

static inline void g4_cpu_unpack_q8_0_blocks(const uint8_t* src_q8,
                                             uint16_t* dst_f16,
                                             int n_blocks) {
  for (int b = 0; b < n_blocks; b++) {
    const uint8_t* in = src_q8 + (size_t)b * 34u;
    uint16_t dh = (uint16_t)in[0] | ((uint16_t)in[1] << 8);
    float df = llb_qjl_h2f_ieee(dh);
    uint16_t* d = dst_f16 + (size_t)b * 32u;
    for (int i = 0; i < 32; i++) {
      int8_t q = (int8_t)in[2 + i];
      d[i] = llb_qjl_f2h_ieee(df * (float)q);
    }
  }
}
#endif

static inline void llb_qjl_unpack_q8_0_f32(const uint8_t* src_q8,
                                           float* dst_f32,
                                           int n_blocks) {
  for (int b = 0; b < n_blocks; b++) {
    const uint8_t* in = src_q8 + (size_t)b * 34u;
    uint16_t dh = (uint16_t)in[0] | ((uint16_t)in[1] << 8);
    float df = llb_qjl_h2f_ieee(dh);
    float* d = dst_f32 + (size_t)b * 32u;
    for (int i = 0; i < 32; i++) {
      d[i] = df * (float)(int8_t)in[2 + i];
    }
  }
}

/* ---- Deterministic Basis Generation (SplitMix64 + Exact Box-Muller) ----- */

static inline uint64_t llb_qjl_splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline void llb_qjl_basis128_init(LlbQjlBasis128* b,
                                         uint64_t seed,
                                         uint32_t block_salt) {
  uint64_t st = seed ^ ((uint64_t)block_salt * 0xd1342543de82ef95ULL) ^ 0x6a09e667f3bcc908ULL;
  for (int w = 0; w < 2; w++) {
    uint64_t r1 = llb_qjl_splitmix64(&st);
    b->sigma1_mask[2 * w + 0] = (uint32_t)(r1 & 0xffffffffULL);
    b->sigma1_mask[2 * w + 1] = (uint32_t)(r1 >> 32);
    uint64_t r2 = llb_qjl_splitmix64(&st);
    b->sigma2_mask[2 * w + 0] = (uint32_t)(r2 & 0xffffffffULL);
    b->sigma2_mask[2 * w + 1] = (uint32_t)(r2 >> 32);
    uint64_t r3 = llb_qjl_splitmix64(&st);
    b->sigma3_mask[2 * w + 0] = (uint32_t)(r3 & 0xffffffffULL);
    b->sigma3_mask[2 * w + 1] = (uint32_t)(r3 >> 32);
  }
}

static inline void llb_qjl_basis256_init(LlbQjlBasis256* b, uint64_t seed) {
  llb_qjl_basis128_init(&b->blk[0], seed, 0x100u);
  llb_qjl_basis128_init(&b->blk[1], seed, 0x101u);
}

static inline void llb_qjl_basis512_init(LlbQjlBasis512* b, uint64_t seed) {
  llb_qjl_basis128_init(&b->rope,     seed, 0x200u);
  llb_qjl_basis128_init(&b->unrot[0], seed, 0x201u);
  llb_qjl_basis128_init(&b->unrot[1], seed, 0x202u);
  llb_qjl_basis128_init(&b->unrot[2], seed, 0x203u);
}

/* ---- Fast Walsh-Hadamard & Structured Gaussian QJL Transforms ----------- */

static inline void llb_qjl_fwht128_raw(float v[128]) {
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += (h << 1)) {
      for (int j = i; j < i + h; j++) {
        float x = v[j];
        float y = v[j + h];
        v[j]     = x + y;
        v[j + h] = x - y;
      }
    }
  }
}

/* Forward orthogonal Rademacher-Hadamard: out = (1/sqrt(128)) * H_128 * D_sigma * in */
static inline void llb_qjl_hadamard128_fwd(const float in[128],
                                           float out[128],
                                           const uint32_t sigma_mask[4]) {
  for (int i = 0; i < 128; i++) {
    uint32_t sbit = (sigma_mask[i >> 5] >> (i & 31)) & 1u;
    out[i] = sbit ? -in[i] : in[i];
  }
  llb_qjl_fwht128_raw(out);
  for (int i = 0; i < 128; i++) {
    out[i] *= LLB_QJL_INV_SQRT128;
  }
}

/* Inverse orthogonal Rademacher-Hadamard: out = D_sigma * (1/sqrt(128)) * H_128 * in */
static inline void llb_qjl_hadamard128_inv(const float in[128],
                                           float out[128],
                                           const uint32_t sigma_mask[4]) {
  memcpy(out, in, 128u * sizeof(float));
  llb_qjl_fwht128_raw(out);
  for (int i = 0; i < 128; i++) {
    uint32_t sbit = (sigma_mask[i >> 5] >> (i & 31)) & 1u;
    float val = out[i] * LLB_QJL_INV_SQRT128;
    out[i] = sbit ? -val : val;
  }
}

/* Exact 2-Stage Orthogonal Rademacher-Hadamard QJL Projection (S^T S = I_128):
 *   S * x = (H_128 D_sigma3 / sqrt(128)) * ((H_128 D_sigma2 / sqrt(128)) * x)
 * Orthogonal rows cancel cross-subspace variance (std = sqrt(pi/2 - 1)/sqrt(d),
 * strictly < 1/sqrt(d)), while 2 stages dense-mix even 1-sparse delta spikes!
 */
static inline void llb_qjl_orth_proj128(const float in[128],
                                        float out[128],
                                        const LlbQjlBasis128* basis) {
  float mid[128];
  llb_qjl_hadamard128_fwd(in, mid, basis->sigma2_mask);
  llb_qjl_hadamard128_fwd(mid, out, basis->sigma3_mask);
}

/* NeoX RoPE pair rotation matching g4_rope_neox_apply (host/llb_gemma4.cuh:953) */
static inline void llb_qjl_rope_neox_pair(float x0, float x1,
                                          float inv_freq, int pos,
                                          float* o0, float* o1) {
  if (inv_freq == 0.0f || pos == 0) {
    *o0 = x0;
    *o1 = x1;
    return;
  }
  float th = (float)pos * inv_freq;
  float co = cosf(th);
  float si = sinf(th);
  *o0 = x0 * co - x1 * si;
  *o1 = x0 * si + x1 * co;
}

/* ---- Candidate 1: H-Q8_0 & H-Q8_0 + 1-bit QJL (128d & SWA hd=256) ------- */

static inline void llb_hq8_pack128(const float x[128],
                                   LlbBlockHQ8_128* out,
                                   const LlbQjlBasis128* basis) {
  float x_rot[128];
  llb_qjl_hadamard128_fwd(x, x_rot, basis->sigma1_mask);
  for (int s = 0; s < 4; s++) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
      float av = fabsf(x_rot[s * 32 + i]);
      if (av > amax) amax = av;
    }
    uint16_t dh = llb_qjl_f2h_ieee(amax / 127.0f);
    float df = llb_qjl_h2f_ieee(dh);
    out->d_f16[s] = dh;
    for (int i = 0; i < 32; i++) {
      int q = 0;
      if (df > 0.0f) {
        q = llb_qjl_rni_s32(x_rot[s * 32 + i] / df);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
      }
      out->qs[s * 32 + i] = (int8_t)q;
    }
  }
}

static inline void llb_hq8_unpack128(const LlbBlockHQ8_128* blk,
                                     float x_out[128],
                                     const LlbQjlBasis128* basis) {
  float x_rot[128];
  for (int s = 0; s < 4; s++) {
    float df = llb_qjl_h2f_ieee(blk->d_f16[s]);
    for (int i = 0; i < 32; i++) {
      x_rot[s * 32 + i] = df * (float)blk->qs[s * 32 + i];
    }
  }
  llb_qjl_hadamard128_inv(x_rot, x_out, basis->sigma1_mask);
}

static inline float llb_hq8_dot128_prepped(const float q_hat[128],
                                           const LlbBlockHQ8_128* blk) {
  float total = 0.0f;
  for (int s = 0; s < 4; s++) {
    float df = llb_qjl_h2f_ieee(blk->d_f16[s]);
    float acc = 0.0f;
    for (int i = 0; i < 32; i++) {
      acc += q_hat[s * 32 + i] * (float)blk->qs[s * 32 + i];
    }
    total += acc * df;
  }
  return total;
}

static inline void llb_hq8_qjl_pack128(const float x[128],
                                       LlbBlockHQ8Qjl128* out,
                                       const LlbQjlBasis128* basis) {
  float x_rot[128];
  llb_qjl_hadamard128_fwd(x, x_rot, basis->sigma1_mask);
  float r[128];
  double r_norm_sq = 0.0;
  for (int s = 0; s < 4; s++) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
      float av = fabsf(x_rot[s * 32 + i]);
      if (av > amax) amax = av;
    }
    uint16_t dh = llb_qjl_f2h_ieee(amax / 127.0f);
    float df = llb_qjl_h2f_ieee(dh);
    out->d_f16[s] = dh;
    for (int i = 0; i < 32; i++) {
      int idx = s * 32 + i;
      int q = 0;
      if (df > 0.0f) {
        q = llb_qjl_rni_s32(x_rot[idx] / df);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
      }
      out->qs[idx] = (int8_t)q;
      float ri = x_rot[idx] - df * (float)q;
      r[idx] = ri;
      r_norm_sq += (double)ri * (double)ri;
    }
  }
  out->gamma_r_f16 = llb_qjl_f2h_ieee((float)sqrt(r_norm_sq));
  out->reserved = 0u;

  float sr[128];
  llb_qjl_orth_proj128(r, sr, basis);
  memset(out->qjl_signs, 0, sizeof(out->qjl_signs));
  for (int i = 0; i < 128; i++) {
    if (sr[i] >= 0.0f) {
      out->qjl_signs[i >> 5] |= (1u << (i & 31));
    }
  }
}

static inline float llb_hq8_qjl_dot128_prepped(const float q_hat[128],
                                               const float q_s[128],
                                               const LlbBlockHQ8Qjl128* blk) {
  float gamma_r = llb_qjl_h2f_ieee(blk->gamma_r_f16);
  float mse_tot = 0.0f;
  float qjl_acc = 0.0f;
  for (int s = 0; s < 4; s++) {
    float df = llb_qjl_h2f_ieee(blk->d_f16[s]);
    float acc = 0.0f;
    for (int i = 0; i < 32; i++) {
      int idx = s * 32 + i;
      acc += q_hat[idx] * (float)blk->qs[idx];
      uint32_t sbit = (blk->qjl_signs[idx >> 5] >> (idx & 31)) & 1u;
      qjl_acc += sbit ? q_s[idx] : -q_s[idx];
    }
    mse_tot += acc * df;
  }
  return mse_tot + qjl_acc * (gamma_r * LLB_QJL_SCALE_M128);
}

/* SWA hd=256 (2 x H_128) wrappers */
static inline void llb_swa256_pack_hq8(const float x[256],
                                       LlbSwaVecHQ8_256* out,
                                       const LlbQjlBasis256* basis) {
  llb_hq8_pack128(x + 0,   &out->blocks[0], &basis->blk[0]);
  llb_hq8_pack128(x + 128, &out->blocks[1], &basis->blk[1]);
}

static inline void llb_swa256_unpack_hq8(const LlbSwaVecHQ8_256* in,
                                         float x_out[256],
                                         const LlbQjlBasis256* basis) {
  llb_hq8_unpack128(&in->blocks[0], x_out + 0,   &basis->blk[0]);
  llb_hq8_unpack128(&in->blocks[1], x_out + 128, &basis->blk[1]);
}

static inline void llb_swa256_pack_hq8_qjl(const float k[256],
                                           LlbSwaKeyHQ8Qjl256* out,
                                           const LlbQjlBasis256* basis) {
  llb_hq8_qjl_pack128(k + 0,   &out->blocks[0], &basis->blk[0]);
  llb_hq8_qjl_pack128(k + 128, &out->blocks[1], &basis->blk[1]);
}

static inline void llb_swa256_prep_query(const float q[256],
                                         LlbSwaQueryPrep256* prep,
                                         const LlbQjlBasis256* basis) {
  for (int b = 0; b < 2; b++) {
    llb_qjl_hadamard128_fwd(q + b * 128, prep->q_hat[b], basis->blk[b].sigma1_mask);
    llb_qjl_orth_proj128(prep->q_hat[b], prep->q_s[b], &basis->blk[b]);
  }
}

static inline float llb_swa256_dot_hq8_only(const LlbSwaQueryPrep256* prep,
                                            const LlbSwaVecHQ8_256* k_hq8) {
  return llb_hq8_dot128_prepped(prep->q_hat[0], &k_hq8->blocks[0]) +
         llb_hq8_dot128_prepped(prep->q_hat[1], &k_hq8->blocks[1]);
}

static inline float llb_swa256_dot_hq8_qjl(const LlbSwaQueryPrep256* prep,
                                           const LlbSwaKeyHQ8Qjl256* k_qjl) {
  return llb_hq8_qjl_dot128_prepped(prep->q_hat[0], prep->q_s[0], &k_qjl->blocks[0]) +
         llb_hq8_qjl_dot128_prepped(prep->q_hat[1], prep->q_s[1], &k_qjl->blocks[1]);
}

/* ---- Candidate 2: Block-Structured TurboQuant-3.5 (Folded Global hd=512) - */

static inline float llb_tq35_centroid_mag(uint32_t mag_idx) {
  switch (mag_idx & 3u) {
    case 0u: return LLB_TQ35_BETA128_C0;
    case 1u: return LLB_TQ35_BETA128_C1;
    case 2u: return LLB_TQ35_BETA128_C2;
    default: return LLB_TQ35_BETA128_C3;
  }
}

static inline void llb_tq35_quant_coords128(const float x_rot[128],
                                            uint16_t* out_scale_f16,
                                            uint32_t out_idx3b[12],
                                            float x_hat_rot[128]) {
  double sum_sq = 0.0;
  for (int i = 0; i < 128; i++) {
    sum_sq += (double)x_rot[i] * (double)x_rot[i];
  }
  float rms = (float)sqrt(sum_sq * (1.0 / 128.0));
  uint16_t sh = llb_qjl_f2h_ieee(rms);
  float sf = llb_qjl_h2f_ieee(sh);
  *out_scale_f16 = sh;
  memset(out_idx3b, 0, 12u * sizeof(uint32_t));

  float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
  for (int i = 0; i < 128; i++) {
    float z = x_rot[i] * inv_sf;
    uint32_t sgn = (z >= 0.0f) ? 1u : 0u;
    float az = fabsf(z);
    uint32_t mag = (az >= LLB_TQ35_BETA128_T2)
                       ? ((az >= LLB_TQ35_BETA128_T3) ? 3u : 2u)
                       : ((az >= LLB_TQ35_BETA128_T1) ? 1u : 0u);
    int w = i >> 5;
    uint32_t bit = 1u << (i & 31);
    if (mag & 1u) out_idx3b[0 + w] |= bit;
    if (mag & 2u) out_idx3b[4 + w] |= bit;
    if (sgn)      out_idx3b[8 + w] |= bit;

    float c = llb_tq35_centroid_mag(mag);
    x_hat_rot[i] = (sgn ? c : -c) * sf;
  }
}

static inline void llb_tq35_dequant_coords128(uint16_t scale_f16,
                                              const uint32_t idx3b[12],
                                              float x_hat_rot[128]) {
  float sf = llb_qjl_h2f_ieee(scale_f16);
  for (int i = 0; i < 128; i++) {
    int w = i >> 5;
    int b = i & 31;
    uint32_t m0  = (idx3b[0 + w] >> b) & 1u;
    uint32_t m1  = (idx3b[4 + w] >> b) & 1u;
    uint32_t sgn = (idx3b[8 + w] >> b) & 1u;
    float c = llb_tq35_centroid_mag(m0 | (m1 << 1));
    x_hat_rot[i] = (sgn ? c : -c) * sf;
  }
}

/* Pack an unrotated 128d block (QJL acts in rotated Pi domain -> 0 decode FWHT!) */
static inline void llb_tq35_pack_unrot128(const float x[128],
                                          LlbBlockTQ35_128* blk,
                                          const LlbQjlBasis128* basis) {
  float x_rot[128];
  float x_hat_rot[128];
  llb_qjl_hadamard128_fwd(x, x_rot, basis->sigma1_mask);
  llb_tq35_quant_coords128(x_rot, &blk->scale_f16, blk->idx3b, x_hat_rot);

  float r_rot[128];
  double r_sq = 0.0;
  for (int i = 0; i < 128; i++) {
    float ri = x_rot[i] - x_hat_rot[i];
    r_rot[i] = ri;
    r_sq += (double)ri * (double)ri;
  }
  blk->gamma_r_f16 = llb_qjl_f2h_ieee((float)sqrt(r_sq));

  float sr[128];
  llb_qjl_orth_proj128(r_rot, sr, basis);
  uint32_t signs = 0u;
  for (int l = 0; l < 32; l++) {
    if (sr[4 * l] >= 0.0f) signs |= (1u << l);
  }
  blk->qjl_signs = signs;
}

/* Pack the 128d RoPE block (QJL acts on unrotated r_orig so adjoint R_{-kpos}
 * applies directly to q_rope without needing an extra Pi_0 transform!)
 */
static inline void llb_tq35_pack_rope128(const float x_rope[128],
                                         LlbBlockTQ35_128* blk,
                                         const LlbQjlBasis128* basis) {
  float x_rot[128];
  float x_hat_rot[128];
  float x_hat_orig[128];
  llb_qjl_hadamard128_fwd(x_rope, x_rot, basis->sigma1_mask);
  llb_tq35_quant_coords128(x_rot, &blk->scale_f16, blk->idx3b, x_hat_rot);
  llb_qjl_hadamard128_inv(x_hat_rot, x_hat_orig, basis->sigma1_mask);

  float r_orig[128];
  double r_sq = 0.0;
  for (int i = 0; i < 128; i++) {
    float ri = x_rope[i] - x_hat_orig[i];
    r_orig[i] = ri;
    r_sq += (double)ri * (double)ri;
  }
  blk->gamma_r_f16 = llb_qjl_f2h_ieee((float)sqrt(r_sq));

  float sr[128];
  llb_qjl_orth_proj128(r_orig, sr, basis);
  uint32_t signs = 0u;
  for (int l = 0; l < 32; l++) {
    if (sr[4 * l] >= 0.0f) signs |= (1u << l);
  }
  blk->qjl_signs = signs;
}

/* Split/merge hd=512 between native Gemma-4 layout and (blk_rope, blk_unrot[3]) */
static inline void llb_tq35_split512(const float v[512],
                                     float v_rope[128],
                                     float v_unrot[3][128]) {
  for (int p = 0; p < 64; p++) {
    v_rope[2 * p + 0] = v[p];
    v_rope[2 * p + 1] = v[256 + p];
  }
  memcpy(v_unrot[0],      v + 64,  128u * sizeof(float));
  memcpy(v_unrot[1],      v + 192,  64u * sizeof(float));
  memcpy(v_unrot[1] + 64, v + 320,  64u * sizeof(float));
  memcpy(v_unrot[2],      v + 384, 128u * sizeof(float));
}

static inline void llb_tq35_merge512(const float v_rope[128],
                                     const float v_unrot[3][128],
                                     float v[512]) {
  for (int p = 0; p < 64; p++) {
    v[p]       = v_rope[2 * p + 0];
    v[256 + p] = v_rope[2 * p + 1];
  }
  memcpy(v + 64,  v_unrot[0],      128u * sizeof(float));
  memcpy(v + 192, v_unrot[1],       64u * sizeof(float));
  memcpy(v + 320, v_unrot[1] + 64,  64u * sizeof(float));
  memcpy(v + 384, v_unrot[2],      128u * sizeof(float));
}

static inline void llb_tq35_pack_folded512(const float v[512],
                                           LlbGlobalHeadTQ35_512* out,
                                           const LlbQjlBasis512* basis) {
  float v_rope[128];
  float v_unrot[3][128];
  llb_tq35_split512(v, v_rope, v_unrot);
  llb_tq35_pack_rope128(v_rope, &out->blk_rope, &basis->rope);
  for (int b = 0; b < 3; b++) {
    llb_tq35_pack_unrot128(v_unrot[b], &out->blk_unrot[b], &basis->unrot[b]);
  }
}

static inline void llb_tq35_unpack_folded512_value(const LlbGlobalHeadTQ35_512* in,
                                                   float v_out[512],
                                                   const LlbQjlBasis512* basis) {
  float v_rope_rot[128], v_rope[128];
  float v_unrot_rot[128], v_unrot[3][128];
  llb_tq35_dequant_coords128(in->blk_rope.scale_f16, in->blk_rope.idx3b, v_rope_rot);
  llb_qjl_hadamard128_inv(v_rope_rot, v_rope, basis->rope.sigma1_mask);
  for (int b = 0; b < 3; b++) {
    llb_tq35_dequant_coords128(in->blk_unrot[b].scale_f16, in->blk_unrot[b].idx3b, v_unrot_rot);
    llb_qjl_hadamard128_inv(v_unrot_rot, v_unrot[b], basis->unrot[b].sigma1_mask);
  }
  llb_tq35_merge512(v_rope, v_unrot, v_out);
}

static inline void llb_tq35_prep_query512(const float q[512],
                                          LlbGlobalQueryPrep512* prep,
                                          const LlbQjlBasis512* basis) {
  float q_unrot[3][128];
  llb_tq35_split512(q, prep->q_rope_interleaved, q_unrot);
  for (int b = 0; b < 3; b++) {
    float qs_full[128];
    llb_qjl_hadamard128_fwd(q_unrot[b], prep->q_unrot_hat[b], basis->unrot[b].sigma1_mask);
    llb_qjl_orth_proj128(prep->q_unrot_hat[b], qs_full, &basis->unrot[b]);
    for (int l = 0; l < 32; l++) {
      prep->q_unrot_s32[b][l] = qs_full[4 * l];
    }
  }
}

/* Evaluate <q, R_{kpos} v> on folded Global hd=512:
 *   - 384 unrotated dims execute ZERO inverse FWHTs (direct rotated dot + QJL!)
 *   - 128 RoPE dims execute 1 inverse FWHT + exact adjoint R_{-kpos} QJL probe!
 *   - If out_v_rope_orig / out_v_unrot_rot are non-NULL, also outputs the
 *     dequantized value slices so FlashDecode accumulates V in Hadamard space
 *     and runs only ONE inverse FWHT per unrotated block at the very end!
 */
static inline float llb_tq35_folded512_dot_step(
    const LlbGlobalQueryPrep512* prep,
    const LlbGlobalHeadTQ35_512* kv_head,
    const float rope_inv_freq64[64],
    int kpos,
    const LlbQjlBasis512* basis,
    int enable_qjl,
    float out_v_rope_orig[128],
    float out_v_unrot_rot[3][128]) {
  float dot = 0.0f;

  /* 1. 384 Unrotated Dims (3 x 128): ZERO inverse FWHTs! */
  for (int b = 0; b < 3; b++) {
    float v_rot[128];
    llb_tq35_dequant_coords128(kv_head->blk_unrot[b].scale_f16,
                               kv_head->blk_unrot[b].idx3b, v_rot);
    float b_acc = 0.0f;
    for (int i = 0; i < 128; i++) {
      b_acc += prep->q_unrot_hat[b][i] * v_rot[i];
    }
    if (enable_qjl) {
      float gamma_r = llb_qjl_h2f_ieee(kv_head->blk_unrot[b].gamma_r_f16);
      uint32_t signs = kv_head->blk_unrot[b].qjl_signs;
      float qjl_acc = 0.0f;
      for (int l = 0; l < 32; l++) {
        qjl_acc += ((signs >> l) & 1u) ? prep->q_unrot_s32[b][l]
                                       : -prep->q_unrot_s32[b][l];
      }
      b_acc += qjl_acc * (gamma_r * LLB_QJL_SCALE_M32);
    }
    dot += b_acc;
    if (out_v_unrot_rot) {
      memcpy(out_v_unrot_rot[b], v_rot, 128u * sizeof(float));
    }
  }

  /* 2. 128 RoPE Dims (64 NeoX pairs): 1 inverse FWHT + adjoint R_{-kpos} */
  float v_rope_rot[128], v_rope_orig[128];
  llb_tq35_dequant_coords128(kv_head->blk_rope.scale_f16,
                             kv_head->blk_rope.idx3b, v_rope_rot);
  llb_qjl_hadamard128_inv(v_rope_rot, v_rope_orig, basis->rope.sigma1_mask);

  float q_adj[128];
  float rope_acc = 0.0f;
  for (int p = 0; p < 64; p++) {
    float invf = rope_inv_freq64 ? rope_inv_freq64[p] : 0.0f;
    float rq0, rq1;
    llb_qjl_rope_neox_pair(prep->q_rope_interleaved[2 * p + 0],
                           prep->q_rope_interleaved[2 * p + 1],
                           invf, -kpos, &rq0, &rq1);
    q_adj[2 * p + 0] = rq0;
    q_adj[2 * p + 1] = rq1;
    rope_acc += rq0 * v_rope_orig[2 * p + 0] + rq1 * v_rope_orig[2 * p + 1];
  }
  if (enable_qjl) {
    float q_adj_s[128];
    llb_qjl_orth_proj128(q_adj, q_adj_s, &basis->rope);
    float gamma_r = llb_qjl_h2f_ieee(kv_head->blk_rope.gamma_r_f16);
    uint32_t signs = kv_head->blk_rope.qjl_signs;
    float qjl_acc = 0.0f;
    for (int l = 0; l < 32; l++) {
      qjl_acc += ((signs >> l) & 1u) ? q_adj_s[4 * l] : -q_adj_s[4 * l];
    }
    rope_acc += qjl_acc * (gamma_r * LLB_QJL_SCALE_M32);
  }
  dot += rope_acc;
  if (out_v_rope_orig) {
    memcpy(out_v_rope_orig, v_rope_orig, 128u * sizeof(float));
  }
  return dot;
}

/* Complete CPU Reference Folded Global hd=512 Attention over T tokens:
 * Accumulates unrotated V in the Hadamard domain across all T tokens and runs
 * ONLY ONE inverse FWHT per unrotated block at the end of the sequence!
 */
static inline void llb_tq35_folded512_attention_cpu(
    const float q[512],
    const LlbGlobalHeadTQ35_512* kv_seq,
    int n_tokens,
    const float rope_inv_freq64[64],
    const LlbQjlBasis512* basis,
    int enable_qjl,
    float out_o[512]) {
  LlbGlobalQueryPrep512 prep;
  llb_tq35_prep_query512(q, &prep, basis);

  float mx = -3.4e38f;
  float lsum = 0.0f;
  float o_rope[128];
  float o_unrot_rot[3][128];
  memset(o_rope, 0, sizeof(o_rope));
  memset(o_unrot_rot, 0, sizeof(o_unrot_rot));

  for (int t = 0; t < n_tokens; t++) {
    float v_rope[128];
    float v_unrot_rot[3][128];
    float dot = llb_tq35_folded512_dot_step(&prep, &kv_seq[t], rope_inv_freq64,
                                            t, basis, enable_qjl,
                                            v_rope, v_unrot_rot);
    float nm = (dot > mx) ? dot : mx;
    float al = expf(mx - nm);
    float pv = expf(dot - nm);
    for (int i = 0; i < 128; i++) {
      o_rope[i] = o_rope[i] * al + pv * v_rope[i];
    }
    for (int b = 0; b < 3; b++) {
      for (int i = 0; i < 128; i++) {
        o_unrot_rot[b][i] = o_unrot_rot[b][i] * al + pv * v_unrot_rot[b][i];
      }
    }
    lsum = lsum * al + pv;
    mx = nm;
  }

  float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
  for (int i = 0; i < 128; i++) o_rope[i] *= inv_l;
  float o_unrot[3][128];
  for (int b = 0; b < 3; b++) {
    for (int i = 0; i < 128; i++) o_unrot_rot[b][i] *= inv_l;
    /* Single post-loop inverse FWHT on each unrotated 128d block! */
    llb_qjl_hadamard128_inv(o_unrot_rot[b], o_unrot[b], basis->unrot[b].sigma1_mask);
  }
  llb_tq35_merge512(o_rope, o_unrot, out_o);
}

/* ========================================================================== */
/* NVCC sm_86 Warp-Shuffle FWHT, QJL & TurboQuant-3.5 CUDA Kernels            */
/* ========================================================================== */
#ifdef __CUDACC__

static __device__ __forceinline__ float llb_cu_h2f(uint16_t h) {
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
  return r;
}

static __device__ __forceinline__ uint16_t llb_cu_f2h(float f) {
  uint16_t r;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

static __device__ __forceinline__ int llb_cu_rni(float f) {
  int r;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(f));
  return r;
}

static __device__ __forceinline__ float llb_cu_wsum(float v) {
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, m);
  }
  return v;
}

static __device__ __forceinline__ float llb_cu_wmax8(float v) {
  #pragma unroll
  for (int m = 4; m > 0; m >>= 1) {
    float p = __shfl_xor_sync(0xffffffffu, v, m);
    v = fmaxf(v, p);
  }
  return v;
}

/* 7-stage register-only 128-point Sylvester FWHT across 1 warp (0 B SMEM!) */
static __device__ __forceinline__ void llb_cu_fwht128_raw_warp(float v[4]) {
  int l = threadIdx.x & 31;
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
  #pragma unroll
  for (int stride = 1; stride <= 16; stride <<= 1) {
    bool hi = (l & stride) != 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      float peer = __shfl_xor_sync(0xffffffffu, v[i], stride);
      v[i] = hi ? (peer - v[i]) : (v[i] + peer);
    }
  }
}

static __device__ __forceinline__ void llb_cu_hadamard128_fwd_warp(
    float v[4], uint32_t sigma_nibble) {
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    if ((sigma_nibble >> i) & 1u) v[i] = -v[i];
  }
  llb_cu_fwht128_raw_warp(v);
  #pragma unroll
  for (int i = 0; i < 4; i++) v[i] *= LLB_QJL_INV_SQRT128;
}

static __device__ __forceinline__ void llb_cu_hadamard128_inv_warp(
    float v[4], uint32_t sigma_nibble) {
  llb_cu_fwht128_raw_warp(v);
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    float val = v[i] * LLB_QJL_INV_SQRT128;
    v[i] = ((sigma_nibble >> i) & 1u) ? -val : val;
  }
}

static __device__ __forceinline__ void llb_cu_orth_proj128_warp(
    const float in[4], float out[4],
    uint32_t sigma2_nibble, uint32_t sigma3_nibble) {
  #pragma unroll
  for (int i = 0; i < 4; i++) out[i] = in[i];
  llb_cu_hadamard128_fwd_warp(out, sigma2_nibble);
  llb_cu_hadamard128_fwd_warp(out, sigma3_nibble);
}

static __device__ __forceinline__ float llb_cu_tq35_mag(uint32_t mag) {
  return (mag == 0u) ? LLB_TQ35_BETA128_C0
       : (mag == 1u) ? LLB_TQ35_BETA128_C1
       : (mag == 2u) ? LLB_TQ35_BETA128_C2
                     : LLB_TQ35_BETA128_C3;
}

static __device__ __forceinline__ void llb_cu_tq35_dequant_warp(
    const LlbBlockTQ35_128* __restrict__ blk, int l, float v_rot[4]) {
  float sf = llb_cu_h2f(blk->scale_f16);
  int w = l >> 3;
  int sh = (l & 7) * 4;
  uint32_t b0 = (blk->idx3b[0 + w] >> sh) & 0xfu;
  uint32_t b1 = (blk->idx3b[4 + w] >> sh) & 0xfu;
  uint32_t bs = (blk->idx3b[8 + w] >> sh) & 0xfu;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t mag = ((b0 >> i) & 1u) | (((b1 >> i) & 1u) << 1);
    float c = llb_cu_tq35_mag(mag);
    v_rot[i] = (((bs >> i) & 1u) ? c : -c) * sf;
  }
}

/* Kernel 1: Pack N tokens of SWA hd=256 keys (H-Q8_0+1b QJL) & values (H-Q8_0)
 * Grid: (n_tokens, 2, 1) [y=0 -> block 0..127, y=1 -> block 128..255], Block: (32, 1, 1)
 */
__global__ void __launch_bounds__(32) llb_cu_pack_swa256_hq8_qjl_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    LlbSwaKeyHQ8Qjl256* __restrict__ k_out,
    LlbSwaVecHQ8_256* __restrict__ v_out,
    const LlbQjlBasis256* __restrict__ basis,
    int n_tokens) {
  int t = (int)blockIdx.x;
  int b = (int)blockIdx.y;
  int l = (int)(threadIdx.x & 31);
  if (t >= n_tokens || b >= 2) return;

  const LlbQjlBasis128* bas = &basis->blk[b];
  uint32_t s1 = (bas->sigma1_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t s2 = (bas->sigma2_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t s3 = (bas->sigma3_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;

  /* Pack Key block with H-Q8_0 + 1-bit QJL */
  const float* kp = k_in + (size_t)t * 256u + (size_t)b * 128u + (size_t)4 * l;
  float kv[4] = { kp[0], kp[1], kp[2], kp[3] };
  llb_cu_hadamard128_fwd_warp(kv, s1);

  float loc_max = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])),
                        fmaxf(fabsf(kv[2]), fabsf(kv[3])));
  /* 8 lanes x 4 floats = 32-elem sub-block scale! */
  float amax = llb_cu_wmax8(loc_max);
  uint16_t dh = llb_cu_f2h(amax / 127.0f);
  float df = llb_cu_h2f(dh);

  float rv[4];
  float r_sq_loc = 0.0f;
  int8_t qk[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    int qi = 0;
    if (df > 0.0f) {
      qi = llb_cu_rni(kv[i] / df);
      qi = max(-127, min(127, qi));
    }
    qk[i] = (int8_t)qi;
    rv[i] = kv[i] - df * (float)qi;
    r_sq_loc = fmaf(rv[i], rv[i], r_sq_loc);
  }
  uint16_t gh = llb_cu_f2h(sqrtf(llb_cu_wsum(r_sq_loc)));

  float sr[4];
  llb_cu_orth_proj128_warp(rv, sr, s2, s3);
  uint32_t nib = ((sr[0] >= 0.0f) ? 1u : 0u) |
                 ((sr[1] >= 0.0f) ? 2u : 0u) |
                 ((sr[2] >= 0.0f) ? 4u : 0u) |
                 ((sr[3] >= 0.0f) ? 8u : 0u);
  /* Pack 8 lanes' 4-bit nibbles into each 32-bit qjl_signs word */
  uint32_t word = nib << ((l & 7) * 4);
  #pragma unroll
  for (int m = 1; m <= 4; m <<= 1) {
    word |= __shfl_xor_sync(0xffffffffu, word, m);
  }

  LlbBlockHQ8Qjl128* dst_k = &k_out[t].blocks[b];
  if (l == 0) {
    dst_k->gamma_r_f16 = gh;
    dst_k->reserved = 0u;
  }
  if ((l & 7) == 0) {
    dst_k->d_f16[l >> 3] = dh;
    dst_k->qjl_signs[l >> 3] = word;
  }
  *(int32_t*)&dst_k->qs[4 * l] =
      ((int32_t)(uint8_t)qk[0]) |
      ((int32_t)(uint8_t)qk[1] << 8) |
      ((int32_t)(uint8_t)qk[2] << 16) |
      ((int32_t)(uint8_t)qk[3] << 24);

  /* Pack Value block with H-Q8_0 (4 sub-block-32 FP16 scales) */
  if (v_in && v_out) {
    const float* vp = v_in + (size_t)t * 256u + (size_t)b * 128u + (size_t)4 * l;
    float vv[4] = { vp[0], vp[1], vp[2], vp[3] };
    llb_cu_hadamard128_fwd_warp(vv, s1);
    float vmax = llb_cu_wmax8(fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])),
                                    fmaxf(fabsf(vv[2]), fabsf(vv[3]))));
    uint16_t vdh = llb_cu_f2h(vmax / 127.0f);
    float vdf = llb_cu_h2f(vdh);
    int8_t qv[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      int qi = 0;
      if (vdf > 0.0f) {
        qi = max(-127, min(127, llb_cu_rni(vv[i] / vdf)));
      }
      qv[i] = (int8_t)qi;
    }
    LlbBlockHQ8_128* dst_v = &v_out[t].blocks[b];
    if ((l & 7) == 0) {
      dst_v->d_f16[l >> 3] = vdh;
    }
    *(int32_t*)&dst_v->qs[4 * l] =
        ((int32_t)(uint8_t)qv[0]) |
        ((int32_t)(uint8_t)qv[1] << 8) |
        ((int32_t)(uint8_t)qv[2] << 16) |
        ((int32_t)(uint8_t)qv[3] << 24);
  }
}

/* Kernel 2: Fused SWA hd=256 FlashDecode over H-Q8_0+1b QJL Keys & H-Q8_0 Values
 * ZERO inner-loop FWHTs: Q transformed once before loop, O inverted once after loop!
 * Grid: (n_q_heads, 1, 1), Block: (32, 1, 1)
 */
__global__ void __launch_bounds__(32) llb_cu_flash_decode_swa256_hq8_qjl_k(
    const float* __restrict__ q_all,
    const LlbSwaKeyHQ8Qjl256* __restrict__ kv_k,
    const LlbSwaVecHQ8_256* __restrict__ kv_v,
    const LlbQjlBasis256* __restrict__ basis,
    float* __restrict__ out_all,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads) {
  int h = (int)blockIdx.x;
  int l = (int)(threadIdx.x & 31);
  if (h >= n_q_heads) return;
  int kh = h / (n_q_heads / n_kv_heads);

  uint32_t s1_0 = (basis->blk[0].sigma1_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t s2_0 = (basis->blk[0].sigma2_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t s3_0 = (basis->blk[0].sigma3_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t s1_1 = (basis->blk[1].sigma1_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t s2_1 = (basis->blk[1].sigma2_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t s3_1 = (basis->blk[1].sigma3_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;

  const float* qh = q_all + (size_t)h * 256u;
  float qhat0[4] = { qh[4 * l + 0], qh[4 * l + 1], qh[4 * l + 2], qh[4 * l + 3] };
  float qhat1[4] = { qh[128 + 4 * l + 0], qh[128 + 4 * l + 1], qh[128 + 4 * l + 2], qh[128 + 4 * l + 3] };
  llb_cu_hadamard128_fwd_warp(qhat0, s1_0);
  llb_cu_hadamard128_fwd_warp(qhat1, s1_1);
  float qs0[4], qs1[4];
  llb_cu_orth_proj128_warp(qhat0, qs0, s2_0, s3_0);
  llb_cu_orth_proj128_warp(qhat1, qs1, s2_1, s3_1);

  float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float mx = -3.4e38f, lsum = 0.0f;

  for (int t = 0; t < n_tokens; t++) {
    size_t idx = (size_t)t * (size_t)n_kv_heads + (size_t)kh;
    const LlbBlockHQ8Qjl128* kb0 = &kv_k[idx].blocks[0];
    const LlbBlockHQ8Qjl128* kb1 = &kv_k[idx].blocks[1];

    int32_t pk0 = *(const int32_t*)&kb0->qs[4 * l];
    int32_t pk1 = *(const int32_t*)&kb1->qs[4 * l];
    float mse0 = qhat0[0] * (float)(int8_t)(pk0 & 0xff) +
                 qhat0[1] * (float)(int8_t)((pk0 >> 8) & 0xff) +
                 qhat0[2] * (float)(int8_t)((pk0 >> 16) & 0xff) +
                 qhat0[3] * (float)(int8_t)((pk0 >> 24) & 0xff);
    float mse1 = qhat1[0] * (float)(int8_t)(pk1 & 0xff) +
                 qhat1[1] * (float)(int8_t)((pk1 >> 8) & 0xff) +
                 qhat1[2] * (float)(int8_t)((pk1 >> 16) & 0xff) +
                 qhat1[3] * (float)(int8_t)((pk1 >> 24) & 0xff);

    uint32_t sb0 = (kb0->qjl_signs[l >> 3] >> ((l & 7) * 4)) & 0xfu;
    uint32_t sb1 = (kb1->qjl_signs[l >> 3] >> ((l & 7) * 4)) & 0xfu;
    float qjl0 = (((sb0 & 1u) ? qs0[0] : -qs0[0]) + ((sb0 & 2u) ? qs0[1] : -qs0[1]) +
                  ((sb0 & 4u) ? qs0[2] : -qs0[2]) + ((sb0 & 8u) ? qs0[3] : -qs0[3]));
    float qjl1 = (((sb1 & 1u) ? qs1[0] : -qs1[0]) + ((sb1 & 2u) ? qs1[1] : -qs1[1]) +
                  ((sb1 & 4u) ? qs1[2] : -qs1[2]) + ((sb1 & 8u) ? qs1[3] : -qs1[3]));

    int sub = l >> 3;
    float dot_lane = mse0 * llb_cu_h2f(kb0->d_f16[sub]) +
                     qjl0 * (llb_cu_h2f(kb0->gamma_r_f16) * LLB_QJL_SCALE_M128) +
                     mse1 * llb_cu_h2f(kb1->d_f16[sub]) +
                     qjl1 * (llb_cu_h2f(kb1->gamma_r_f16) * LLB_QJL_SCALE_M128);
    float dot = llb_cu_wsum(dot_lane);

    float nm = fmaxf(mx, dot);
    float al = expf(mx - nm);
    float pv = expf(dot - nm);

    const LlbBlockHQ8_128* vb0 = &kv_v[idx].blocks[0];
    const LlbBlockHQ8_128* vb1 = &kv_v[idx].blocks[1];
    int32_t pv0 = *(const int32_t*)&vb0->qs[4 * l];
    int32_t pv1 = *(const int32_t*)&vb1->qs[4 * l];
    float sv0 = pv * llb_cu_h2f(vb0->d_f16[sub]);
    float sv1 = pv * llb_cu_h2f(vb1->d_f16[sub]);
    o0[0] = fmaf(o0[0], al, sv0 * (float)(int8_t)(pv0 & 0xff));
    o0[1] = fmaf(o0[1], al, sv0 * (float)(int8_t)((pv0 >> 8) & 0xff));
    o0[2] = fmaf(o0[2], al, sv0 * (float)(int8_t)((pv0 >> 16) & 0xff));
    o0[3] = fmaf(o0[3], al, sv0 * (float)(int8_t)((pv0 >> 24) & 0xff));
    o1[0] = fmaf(o1[0], al, sv1 * (float)(int8_t)(pv1 & 0xff));
    o1[1] = fmaf(o1[1], al, sv1 * (float)(int8_t)((pv1 >> 8) & 0xff));
    o1[2] = fmaf(o1[2], al, sv1 * (float)(int8_t)((pv1 >> 16) & 0xff));
    o1[3] = fmaf(o1[3], al, sv1 * (float)(int8_t)((pv1 >> 24) & 0xff));
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    o0[i] *= inv_l;
    o1[i] *= inv_l;
  }
  llb_cu_hadamard128_inv_warp(o0, s1_0);
  llb_cu_hadamard128_inv_warp(o1, s1_1);

  float* dst = out_all + (size_t)h * 256u;
  *(float4*)&dst[4 * l]       = make_float4(o0[0], o0[1], o0[2], o0[3]);
  *(float4*)&dst[128 + 4 * l] = make_float4(o1[0], o1[1], o1[2], o1[3]);
}

/* Kernel 3: Fused Folded Global hd=512 TurboQuant-3.5 Split-K FlashDecode
 *   - 384 unrotated dims (blk_unrot[0..2]) execute ZERO inner-loop FWHTs!
 *   - 128 RoPE dims (blk_rope) execute in-register inverse FWHT + adjoint RoPE!
 * Grid: (n_q_heads, split_k, 1), Block: (32, 1, 1)
 */
__global__ void __launch_bounds__(32) llb_cu_flash_decode_folded512_tq35_k(
    const float* __restrict__ q_all,
    const LlbGlobalHeadTQ35_512* __restrict__ kv_tq,
    const float* __restrict__ rope_inv_freq64,
    const LlbQjlBasis512* __restrict__ basis,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int split_k) {
  int h = (int)blockIdx.x;
  int sk = (int)blockIdx.y;
  int l = (int)(threadIdx.x & 31);
  if (h >= n_q_heads || sk >= split_k) return;
  int kh = h / (n_q_heads / n_kv_heads);

  int chunk = (n_tokens + split_k - 1) / split_k;
  int s0 = sk * chunk;
  int s1 = min(n_tokens, s0 + chunk);

  const float* qh = q_all + (size_t)h * 512u;
  /* Lane l holds NeoX pairs 2*l and 2*l + 1 in registers */
  float qr[4] = {
    qh[2 * l + 0], qh[256 + 2 * l + 0],
    qh[2 * l + 1], qh[256 + 2 * l + 1]
  };
  float invf0 = rope_inv_freq64[2 * l + 0];
  float invf1 = rope_inv_freq64[2 * l + 1];

  uint32_t sr_s1 = (basis->rope.sigma1_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t sr_s2 = (basis->rope.sigma2_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
  uint32_t sr_s3 = (basis->rope.sigma3_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;

  /* Pre-rotate unrotated query blocks ONCE before the KV loop! */
  float qu_hat[3][4];
  float qu_s_lane[3];
  uint32_t su_s1[3];
  #pragma unroll
  for (int b = 0; b < 3; b++) {
    su_s1[b] = (basis->unrot[b].sigma1_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
    uint32_t su_s2 = (basis->unrot[b].sigma2_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
    uint32_t su_s3 = (basis->unrot[b].sigma3_mask[l >> 3] >> ((l & 7) * 4)) & 0xfu;
    const float* src = (b == 0) ? (qh + 64 + 4 * l)
                     : (b == 1) ? ((l < 16) ? (qh + 192 + 4 * l)
                                            : (qh + 320 + 4 * (l - 16)))
                                : (qh + 384 + 4 * l);
    qu_hat[b][0] = src[0]; qu_hat[b][1] = src[1];
    qu_hat[b][2] = src[2]; qu_hat[b][3] = src[3];
    llb_cu_hadamard128_fwd_warp(qu_hat[b], su_s1[b]);
    float qs_tmp[4];
    llb_cu_orth_proj128_warp(qu_hat[b], qs_tmp, su_s2, su_s3);
    qu_s_lane[b] = qs_tmp[0]; /* Row 4*l */
  }

  float o_rope[4] = { 0, 0, 0, 0 };
  float o_unrot[3][4] = { {0,0,0,0}, {0,0,0,0}, {0,0,0,0} };
  float mx = -3.4e38f, lsum = 0.0f;

  for (int kpos = s0; kpos < s1; kpos++) {
    const LlbGlobalHeadTQ35_512* khd = &kv_tq[(size_t)kpos * (size_t)n_kv_heads + (size_t)kh];
    float dot_lane = 0.0f;
    float vu[3][4];

    /* 1. 384 Unrotated Dims: ZERO FWHTs in loop! */
    #pragma unroll
    for (int b = 0; b < 3; b++) {
      llb_cu_tq35_dequant_warp(&khd->blk_unrot[b], l, vu[b]);
      dot_lane = fmaf(qu_hat[b][0], vu[b][0],
                 fmaf(qu_hat[b][1], vu[b][1],
                 fmaf(qu_hat[b][2], vu[b][2],
                 fmaf(qu_hat[b][3], vu[b][3], dot_lane))));
      float sgn = ((khd->blk_unrot[b].qjl_signs >> l) & 1u) ? 1.0f : -1.0f;
      float gr_b = llb_cu_h2f(khd->blk_unrot[b].gamma_r_f16);
      dot_lane = fmaf(qu_s_lane[b] * sgn, gr_b * LLB_QJL_SCALE_M32, dot_lane);
    }

    /* 2. 128 RoPE Dims: 1 register inverse FWHT + adjoint R_{-kpos} */
    float vr[4];
    llb_cu_tq35_dequant_warp(&khd->blk_rope, l, vr);
    llb_cu_hadamard128_inv_warp(vr, sr_s1);

    float th0 = -(float)kpos * invf0;
    float th1 = -(float)kpos * invf1;
    float s_0, c_0, s_1, c_1;
    __sincosf(th0, &s_0, &c_0);
    __sincosf(th1, &s_1, &c_1);
    float qadj[4] = {
      fmaf(qr[0], c_0, -qr[1] * s_0),
      fmaf(qr[0], s_0,  qr[1] * c_0),
      fmaf(qr[2], c_1, -qr[3] * s_1),
      fmaf(qr[2], s_1,  qr[3] * c_1)
    };
    dot_lane = fmaf(qadj[0], vr[0],
               fmaf(qadj[1], vr[1],
               fmaf(qadj[2], vr[2],
               fmaf(qadj[3], vr[3], dot_lane))));
    float qadj_s[4];
    llb_cu_orth_proj128_warp(qadj, qadj_s, sr_s2, sr_s3);
    float rsgn = ((khd->blk_rope.qjl_signs >> l) & 1u) ? 1.0f : -1.0f;
    float gr_r = llb_cu_h2f(khd->blk_rope.gamma_r_f16);
    dot_lane = fmaf(qadj_s[0] * rsgn, gr_r * LLB_QJL_SCALE_M32, dot_lane);

    float dot = llb_cu_wsum(dot_lane);
    float nm = fmaxf(mx, dot);
    float al = expf(mx - nm);
    float pv = expf(dot - nm);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      o_rope[i]     = fmaf(o_rope[i],     al, pv * vr[i]);
      o_unrot[0][i] = fmaf(o_unrot[0][i], al, pv * vu[0][i]);
      o_unrot[1][i] = fmaf(o_unrot[1][i], al, pv * vu[1][i]);
      o_unrot[2][i] = fmaf(o_unrot[2][i], al, pv * vu[2][i]);
    }
    lsum = fmaf(lsum, al, pv);
    mx = nm;
  }

  /* Post-loop inverse FWHT on unrotated output blocks (BEFORE split-k reduce,
   * since Pi_b^T is linear: Pi_b^T(sum_sk w_sk o_sk) = sum_sk w_sk Pi_b^T(o_sk)!)
   */
  #pragma unroll
  for (int b = 0; b < 3; b++) {
    llb_cu_hadamard128_inv_warp(o_unrot[b], su_s1[b]);
  }

  size_t pid = (size_t)h * (size_t)split_k + (size_t)sk;
  if (l == 0) {
    part_ml[pid * 2u + 0u] = mx;
    part_ml[pid * 2u + 1u] = lsum;
  }
  float* dst = part_o + pid * 512u;
  dst[2 * l + 0]       = o_rope[0];
  dst[256 + 2 * l + 0] = o_rope[1];
  dst[2 * l + 1]       = o_rope[2];
  dst[256 + 2 * l + 1] = o_rope[3];
  *(float4*)&dst[64 + 4 * l] =
      make_float4(o_unrot[0][0], o_unrot[0][1], o_unrot[0][2], o_unrot[0][3]);
  if (l < 16) {
    *(float4*)&dst[192 + 4 * l] =
        make_float4(o_unrot[1][0], o_unrot[1][1], o_unrot[1][2], o_unrot[1][3]);
  } else {
    *(float4*)&dst[320 + 4 * (l - 16)] =
        make_float4(o_unrot[1][0], o_unrot[1][1], o_unrot[1][2], o_unrot[1][3]);
  }
  *(float4*)&dst[384 + 4 * l] =
      make_float4(o_unrot[2][0], o_unrot[2][1], o_unrot[2][2], o_unrot[2][3]);
}

#endif /* __CUDACC__ */

#ifdef __cplusplus
}
#endif

#endif /* LLB_GEMMA4_QJL_H */
