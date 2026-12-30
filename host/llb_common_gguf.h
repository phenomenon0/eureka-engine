// host/llb_common_gguf.h — Shared Zero-Dependency C11 GGUF v2/v3 Parser & Universal Tokenizer
// Reusable across all Effortless-Eureka-compiled architectures (muse-glimmer, llama, qwen2/qwen2vl, qwen3, gemma, ...).
// Supports GPT-2 byte-level BPE (llama4/qwen2/inkling2/minicpm5) and SentencePiece (spm) vocabularies.
#ifndef LLB_COMMON_GGUF_H
#define LLB_COMMON_GGUF_H

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

#define LLB_CG_MAX_LAYERS 160
#define LLB_CG_MAX_FILES  16

#define LLB_TY_F32   0u
#define LLB_TY_F16   1u
#define LLB_TY_Q4_0  2u
#define LLB_TY_Q4_1  3u
#define LLB_TY_Q5_0  6u
#define LLB_TY_Q5_1  7u
#define LLB_TY_Q8_0  8u
#define LLB_TY_Q2_K  10u
#define LLB_TY_Q3_K  11u
#define LLB_TY_Q4_K   12u
#define LLB_TY_Q5_K   13u
#define LLB_TY_Q6_K   14u
#define LLB_TY_IQ4_NL 20u
#define LLB_TY_IQ4_XS 23u
#define LLB_TY_BF16   30u

#define LLB_EUQ_DEFAULT_GROUP_SIZE 64u

// Load-time 0-ULP bit-exact GPU-repacked split quant layouts (in-memory only, never on-disk GGUF)
#define LLB_TY_Q8_SPLIT   108u
#define LLB_TY_Q6_K_SPLIT 110u
#define LLB_TY_Q4_K_SPLIT 112u

// Release 8 Eureka Quant (EUQ) split-plane GPU formats (in-memory & .eukc v1 cartridge;
// aligned 1:1 with quant/euq_llm.h EUQ_FMT_* + 100 offset)
#define LLB_TY_EUQ_H4    120u  // EUQ_FMT_H4_SWIZZLE (4-bit symmetric [-8..+7], 2 planes)
#define LLB_TY_EUQ_Q3H   121u  // EUQ_FMT_Q3H (3-bit Gaussian LM3, 3 planes)
#define LLB_TY_EUQ_LM4   122u  // EUQ_FMT_NF4_PRMT + EUQ_CB_LM4 (4-bit Gaussian LM4, 2 planes)
#define LLB_TY_EUQ_Q25H  123u  // EUQ_FMT_Q25H (2.5-bit DUAL25, 3 planes)

#define LLB_EUQ_PLANE_ALIGN  256ull
#define LLB_EUQ_PAGE_ALIGN   16384ull
#define LLB_EUQ_RHT_SEED     0x51A7F00Du

// Release 8 EUQ mode enum (matches Python GraphPlanConfig.euq_mode_code() 1:1)
typedef enum {
  LLB_EUQ_OFF    = 0,
  LLB_EUQ_H4     = 1,
  LLB_EUQ_LM4    = 2,
  LLB_EUQ_Q3H    = 3,
  LLB_EUQ_Q25H   = 4,
  LLB_EUQ_MIX12G = 5, // eureka-quant v2.1 EUQ-12G: LM4 on attn/output/shexp, Q3H on MoE experts / dense FFN
} LlbEuqMode;

// Release 8 GDN prefill execution mode enum (matches Python GraphPlanConfig.gdn_prefill_mode_code() 1:1)
typedef enum {
  LLB_GDN_PREFILL_AUTO       = 0,
  LLB_GDN_PREFILL_SEQ        = 1,
  LLB_GDN_PREFILL_WY_CHUNK32 = 2,
} LlbGdnPrefillMode;

// 48-byte 16B-aligned EUQ activation Q8_1 block (bit-exact with quant/euq_llm.h EuqBlockQ8_1)
#ifndef EUQ_LLM_H
#ifndef LLB_EUQ_BLOCK_Q8_1_DEFINED
#define LLB_EUQ_BLOCK_Q8_1_DEFINED
typedef struct EuqBlockQ8_1 {
  int8_t   qs[32];
  float    d;
  float    s;
  uint64_t pad;
} EuqBlockQ8_1;
#ifdef __cplusplus
static_assert(sizeof(EuqBlockQ8_1) == 48, "EuqBlockQ8_1 must be 48 bytes");
#else
_Static_assert(sizeof(EuqBlockQ8_1) == 48, "EuqBlockQ8_1 must be 48 bytes");
#endif
#endif
#endif

static inline int llb_ggml_is_euq(uint32_t ty) {
  return (ty == LLB_TY_EUQ_H4 || ty == LLB_TY_EUQ_Q3H ||
          ty == LLB_TY_EUQ_LM4 || ty == LLB_TY_EUQ_Q25H) ? 1 : 0;
}

static inline uint64_t llb_euq_align_up(uint64_t v, uint64_t align) {
  if (align <= 1ull) return v;
  uint64_t rem = v % align;
  if (rem == 0ull) return v;
  uint64_t add = align - rem;
  if (v > UINT64_MAX - add) return UINT64_MAX;
  return v + add;
}

// Compute exact EUQ split-plane byte lengths and 256B-aligned relative offsets for [n_rows, k_in].
// Exact match to quant/euq_llm.c `euq_llm_mat_layout`:
//   H4 / LM4 : p0 = N*(K/2), p1 = N*(K/G)*2, p2 = 0
//   Q3H      : p0 = N*(K/4), p1 = N*(K/G)*2, p2 = N*(K/8)
//   Q25H     : p0 = N*(K/4), p1 = N*(K/G)*2, p2 = N*(K/16)
// Returns 256B-aligned total contiguous tensor bytes, or 0 on invalid arguments / overflow.
static inline uint64_t llb_euq_plane_offsets(
    uint32_t ty, uint64_t n_rows, uint64_t k_in, uint32_t group_size,
    uint64_t* off0, uint64_t* off1, uint64_t* off2,
    uint64_t* p0_bytes, uint64_t* p1_bytes, uint64_t* p2_bytes) {
  if (off0) *off0 = 0ull;
  if (off1) *off1 = 0ull;
  if (off2) *off2 = 0ull;
  if (p0_bytes) *p0_bytes = 0ull;
  if (p1_bytes) *p1_bytes = 0ull;
  if (p2_bytes) *p2_bytes = 0ull;
  if (!llb_ggml_is_euq(ty) || n_rows == 0ull || k_in == 0ull) return 0ull;
  if (group_size != 64u && group_size != 128u) return 0ull;
  if ((k_in % (uint64_t)group_size) != 0ull) return 0ull;
  if ((ty == LLB_TY_EUQ_Q3H || ty == LLB_TY_EUQ_Q25H) && (k_in % 64ull) != 0ull) return 0ull;

  uint64_t n_grp = k_in / (uint64_t)group_size;
  if (n_rows > UINT64_MAX / n_grp) return 0ull;
  uint64_t n_sc = n_rows * n_grp;
  if (n_sc > UINT64_MAX / 2ull) return 0ull;
  uint64_t p1 = n_sc * 2ull;
  uint64_t p0 = 0ull, p2 = 0ull;

  if (ty == LLB_TY_EUQ_H4 || ty == LLB_TY_EUQ_LM4) {
    uint64_t k2 = k_in / 2ull;
    if (n_rows > UINT64_MAX / k2) return 0ull;
    p0 = n_rows * k2;
  } else if (ty == LLB_TY_EUQ_Q3H) {
    uint64_t k4 = k_in / 4ull, k8 = k_in / 8ull;
    if (n_rows > UINT64_MAX / k4 || n_rows > UINT64_MAX / k8) return 0ull;
    p0 = n_rows * k4;
    p2 = n_rows * k8;
  } else { // LLB_TY_EUQ_Q25H
    uint64_t k4 = k_in / 4ull, k16 = k_in / 16ull;
    if (n_rows > UINT64_MAX / k4 || n_rows > UINT64_MAX / k16) return 0ull;
    p0 = n_rows * k4;
    p2 = n_rows * k16;
  }

  uint64_t o1 = llb_euq_align_up(p0, LLB_EUQ_PLANE_ALIGN);
  if (o1 == UINT64_MAX || o1 > UINT64_MAX - p1) return 0ull;
  uint64_t end1 = o1 + p1;
  uint64_t o2 = 0ull, total = 0ull;
  if (p2 > 0ull) {
    o2 = llb_euq_align_up(end1, LLB_EUQ_PLANE_ALIGN);
    if (o2 == UINT64_MAX || o2 > UINT64_MAX - p2) return 0ull;
    total = llb_euq_align_up(o2 + p2, LLB_EUQ_PLANE_ALIGN);
  } else {
    total = llb_euq_align_up(end1, LLB_EUQ_PLANE_ALIGN);
  }
  if (total == UINT64_MAX) return 0ull;
  if (off0) *off0 = 0ull;
  if (off1) *off1 = o1;
  if (off2) *off2 = o2;
  if (p0_bytes) *p0_bytes = p0;
  if (p1_bytes) *p1_bytes = p1;
  if (p2_bytes) *p2_bytes = p2;
  return total;
}

static inline uint64_t llb_euq_plane_bytes(
    uint32_t ty, uint64_t n_rows, uint64_t k_in, uint32_t group_size,
    uint64_t* p0_bytes, uint64_t* p1_bytes, uint64_t* p2_bytes) {
  return llb_euq_plane_offsets(ty, n_rows, k_in, group_size, NULL, NULL, NULL, p0_bytes, p1_bytes, p2_bytes);
}

static inline int llb_euq_mode_from_str(const char* s) {
  if (!s || !*s) return -1;
  if (!strcmp(s, "off") || !strcmp(s, "none") || !strcmp(s, "0")) return LLB_EUQ_OFF;
  if (!strcmp(s, "h4") || !strcmp(s, "H4")) return LLB_EUQ_H4;
  if (!strcmp(s, "lm4") || !strcmp(s, "LM4")) return LLB_EUQ_LM4;
  if (!strcmp(s, "q3h") || !strcmp(s, "Q3H")) return LLB_EUQ_Q3H;
  if (!strcmp(s, "q25h") || !strcmp(s, "Q25H")) return LLB_EUQ_Q25H;
  if (!strcmp(s, "mix12g") || !strcmp(s, "MIX12G") || !strcmp(s, "12g")) return LLB_EUQ_MIX12G;
  return -1;
}

static inline const char* llb_euq_mode_name(int mode) {
  switch (mode) {
    case LLB_EUQ_H4:     return "h4";
    case LLB_EUQ_LM4:    return "lm4";
    case LLB_EUQ_Q3H:    return "q3h";
    case LLB_EUQ_Q25H:   return "q25h";
    case LLB_EUQ_MIX12G: return "mix12g";
    default:             return "off";
  }
}

static inline uint32_t llb_euq_ty_to_eukc_fmt(uint32_t ty, uint32_t* out_codebook_id) {
  uint32_t cb = 0u, fmt = 0u;
  switch (ty) {
    case LLB_TY_EUQ_H4:   fmt = 20u; cb = 0u; break; // EUQ_FMT_H4_SWIZZLE
    case LLB_TY_EUQ_Q3H:  fmt = 21u; cb = 5u; break; // EUQ_FMT_Q3H + EUQ_CB_LM3
    case LLB_TY_EUQ_LM4:  fmt = 22u; cb = 2u; break; // EUQ_FMT_NF4_PRMT + EUQ_CB_LM4
    case LLB_TY_EUQ_Q25H: fmt = 23u; cb = 6u; break; // EUQ_FMT_Q25H + EUQ_CB_DUAL25
    default:              fmt = 0u;  cb = 0u; break;
  }
  if (out_codebook_id) *out_codebook_id = cb;
  return fmt;
}

static inline uint32_t llb_eukc_fmt_to_euq_ty(uint32_t fmt) {
  switch (fmt) {
    case 20u: return LLB_TY_EUQ_H4;
    case 21u: return LLB_TY_EUQ_Q3H;
    case 22u: return LLB_TY_EUQ_LM4;
    case 23u: return LLB_TY_EUQ_Q25H;
    default:  return 0u;
  }
}

// Selective EUQ eligibility & quality-exemption policy (matches #166 + eureka-quant v2.1 EUQ-12G).
// Returns LLB_TY_EUQ_* target format, or 0 if the tensor MUST remain in its original GGUF format.
static inline uint32_t llb_euq_ty_for_tensor(
    int euq_mode, const char* name, uint64_t k_in, uint64_t n_rows,
    uint32_t group_size, int keep_lmhead) {
  if (euq_mode <= LLB_EUQ_OFF || !name || !name[0]) return 0u;
  uint32_t g = (group_size == 128u) ? 128u : 64u;
  if (k_in < 256ull || (k_in % (uint64_t)g) != 0ull || n_rows < 128ull) return 0u;
  // Exempt embeddings, norms, biases, 1D/conv/router/tiny GDN & Core-4 auxiliary control tensors
  if (strstr(name, "token_embd") ||
      strstr(name, "norm") || strstr(name, ".bias") ||
      strstr(name, "rope_freqs") || strstr(name, "layer_output_scale") ||
      strstr(name, "ssm_a") || strstr(name, "ssm_conv1d") ||
      strstr(name, "ssm_alpha") || strstr(name, "ssm_beta") ||
      strstr(name, "ple_conv1d") || strstr(name, "ffn_gate_inp") ||
      strstr(name, "exp_probs_b") || strstr(name, "_conv.weight") ||
      strstr(name, "attn_rel_bias") || strstr(name, "attn_rel_clip") ||
      strstr(name, "attn_q_clip") || strstr(name, "attn_sink") ||
      strstr(name, "loop_") || strstr(name, "_res_query")) {
    return 0u;
  }
  if (!strcmp(name, "output.weight")) {
    if (keep_lmhead) return 0u;
    // Cap LM head at LM4 when Q3H/Q25H/MIX12G requested to protect top-1 logit fidelity
    return (euq_mode == LLB_EUQ_H4) ? LLB_TY_EUQ_H4 : LLB_TY_EUQ_LM4;
  }
  switch (euq_mode) {
    case LLB_EUQ_H4:   return LLB_TY_EUQ_H4;
    case LLB_EUQ_LM4:  return LLB_TY_EUQ_LM4;
    case LLB_EUQ_Q3H:  return LLB_TY_EUQ_Q3H;
    case LLB_EUQ_Q25H: return LLB_TY_EUQ_Q25H;
    case LLB_EUQ_MIX12G:
      // EUQ-12G mix12g: Q3H on MoE routed experts & dense FFN; LM4 on attention/GDN/shared-expert
      if (strstr(name, "_exps.weight") ||
          strstr(name, "ffn_gate.weight") ||
          strstr(name, "ffn_up.weight") ||
          strstr(name, "ffn_down.weight")) {
        return LLB_TY_EUQ_Q3H;
      }
      return LLB_TY_EUQ_LM4;
    default:
      return 0u;
  }
}

static inline int llb_cg_type_info(uint32_t ty, int* blck_bytes, int* blck_elems) {
  switch (ty) {
    case LLB_TY_F32:    *blck_bytes = 4;   *blck_elems = 1;   return 1;
    case LLB_TY_F16:    *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case LLB_TY_BF16:   *blck_bytes = 2;   *blck_elems = 1;   return 1;
    case LLB_TY_Q4_0:   *blck_bytes = 18;  *blck_elems = 32;  return 1;
    case LLB_TY_Q4_1:   *blck_bytes = 20;  *blck_elems = 32;  return 1;
    case LLB_TY_Q5_0:   *blck_bytes = 22;  *blck_elems = 32;  return 1;
    case LLB_TY_Q5_1:   *blck_bytes = 24;  *blck_elems = 32;  return 1;
    case LLB_TY_Q8_0:   *blck_bytes = 34;  *blck_elems = 32;  return 1;
    case LLB_TY_Q2_K:   *blck_bytes = 84;  *blck_elems = 256; return 1;
    case LLB_TY_Q3_K:   *blck_bytes = 110; *blck_elems = 256; return 1;
    case LLB_TY_Q4_K:   *blck_bytes = 144; *blck_elems = 256; return 1;
    case LLB_TY_Q5_K:   *blck_bytes = 176; *blck_elems = 256; return 1;
    case LLB_TY_Q6_K:   *blck_bytes = 210; *blck_elems = 256; return 1;
    case LLB_TY_IQ4_NL: *blck_bytes = 18;  *blck_elems = 32;  return 1;
    case LLB_TY_IQ4_XS: *blck_bytes = 136; *blck_elems = 256; return 1;
    default: return 0;
  }
}

// GGML-style alias returning (block_size=blck_elems, type_size=blck_bytes)
static inline int llb_gguf_type_info(uint32_t ty, int* block_size, int* type_size) {
  int bb = 0, el = 0;
  if (!llb_cg_type_info(ty, &bb, &el)) return 0;
  if (block_size) *block_size = el;
  if (type_size)  *type_size  = bb;
  return 1;
}

// ---- Exact IEEE-754 Half/BF16 & Core-4 Quant CPU Dequantizers ---------------
// Standard ggml IQ4_NL / IQ4_XS 4-bit nonlinear codebook (exact match to ggml/llb_qwen4_fmt.h)
static const int8_t LLB_KVALUES_IQ4NL[16] = {
  -127, -104, -83, -65, -49, -35, -22, -10,
     1,   13,  25,  38,  53,  69,  89, 113
};

static inline float llb_cg_f16_to_f32(uint16_t h) {
  uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t e = (uint32_t)((h >> 10) & 0x1Fu);
  uint32_t m = (uint32_t)(h & 0x03FFu);
  uint32_t f = 0u;
  if (e == 0u) {
    if (m == 0u) {
      f = s;
    } else {
      e = 127u - 14u;
      while ((m & 0x0400u) == 0u) { m <<= 1; e--; }
      m &= 0x03FFu;
      f = s | (e << 23) | (m << 13);
    }
  } else if (e == 31u) {
    f = s | 0x7F800000u | (m << 13);
  } else {
    f = s | ((e + (127u - 15u)) << 23) | (m << 13);
  }
  float out = 0.0f;
  memcpy(&out, &f, sizeof out);
  return out;
}

static inline float llb_cg_bf16_to_f32(uint16_t b) {
  uint32_t f = ((uint32_t)b) << 16;
  float out = 0.0f;
  memcpy(&out, &f, sizeof out);
  return out;
}

static inline int llb_cg_dequant_q5_0(const void* src, float* dst, int n) {
  if (!src || !dst || n < 0 || (n % 32) != 0) return -1;
  const uint8_t* p = (const uint8_t*)src;
  int nb = n / 32;
  for (int b = 0; b < nb; b++, p += 22, dst += 32) {
    uint16_t d_bits = 0;
    uint32_t qh = 0;
    memcpy(&d_bits, p, 2);
    memcpy(&qh, p + 2, 4);
    const float d = llb_cg_f16_to_f32(d_bits);
    const uint8_t* qs = p + 6;
    for (int j = 0; j < 16; j++) {
      int xh0 = (int)(((qh >> j) << 4) & 0x10u);
      int xh1 = (int)((qh >> (j + 12)) & 0x10u);
      int q0 = ((int)(qs[j] & 0x0Fu) | xh0) - 16;
      int q1 = ((int)(qs[j] >> 4)    | xh1) - 16;
      dst[j]      = (float)q0 * d;
      dst[j + 16] = (float)q1 * d;
    }
  }
  return 0;
}

static inline int llb_cg_dequant_q5_1(const void* src, float* dst, int n) {
  if (!src || !dst || n < 0 || (n % 32) != 0) return -1;
  const uint8_t* p = (const uint8_t*)src;
  int nb = n / 32;
  for (int b = 0; b < nb; b++, p += 24, dst += 32) {
    uint16_t d_bits = 0, m_bits = 0;
    uint32_t qh = 0;
    memcpy(&d_bits, p, 2);
    memcpy(&m_bits, p + 2, 2);
    memcpy(&qh, p + 4, 4);
    const float d = llb_cg_f16_to_f32(d_bits);
    const float m = llb_cg_f16_to_f32(m_bits);
    const uint8_t* qs = p + 8;
    for (int j = 0; j < 16; j++) {
      int xh0 = (int)(((qh >> j) << 4) & 0x10u);
      int xh1 = (int)((qh >> (j + 12)) & 0x10u);
      int q0 = (int)(qs[j] & 0x0Fu) | xh0;
      int q1 = (int)(qs[j] >> 4)    | xh1;
      dst[j]      = (float)q0 * d + m;
      dst[j + 16] = (float)q1 * d + m;
    }
  }
  return 0;
}

static inline int llb_cg_dequant_iq4_nl(const void* src, float* dst, int n) {
  if (!src || !dst || n < 0 || (n % 32) != 0) return -1;
  const uint8_t* p = (const uint8_t*)src;
  int nb = n / 32;
  for (int b = 0; b < nb; b++, p += 18, dst += 32) {
    uint16_t d_bits = 0;
    memcpy(&d_bits, p, 2);
    const float d = llb_cg_f16_to_f32(d_bits);
    const uint8_t* qs = p + 2;
    for (int j = 0; j < 16; j++) {
      dst[j]      = d * (float)LLB_KVALUES_IQ4NL[qs[j] & 0x0Fu];
      dst[j + 16] = d * (float)LLB_KVALUES_IQ4NL[qs[j] >> 4];
    }
  }
  return 0;
}

static inline int llb_cg_dequant_iq4_xs(const void* src, float* dst, int n) {
  if (!src || !dst || n < 0 || (n % 256) != 0) return -1;
  const uint8_t* p = (const uint8_t*)src;
  int nb = n / 256;
  for (int b = 0; b < nb; b++, p += 136, dst += 256) {
    uint16_t d_bits = 0, scales_h = 0;
    memcpy(&d_bits, p, 2);
    memcpy(&scales_h, p + 2, 2);
    const float d = llb_cg_f16_to_f32(d_bits);
    const uint8_t* scales_l = p + 4;
    const uint8_t* qs = p + 8;
    for (int ib = 0; ib < 8; ib++) {
      int sl = (int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu);
      int sh = (int)(((scales_h >> (2 * ib)) & 0x03u) << 4);
      int ls = (sl | sh) - 32;
      const float dl = d * (float)ls;
      const uint8_t* q = qs + 16 * ib;
      float* out = dst + 32 * ib;
      for (int j = 0; j < 16; j++) {
        out[j]      = dl * (float)LLB_KVALUES_IQ4NL[q[j] & 0x0Fu];
        out[j + 16] = dl * (float)LLB_KVALUES_IQ4NL[q[j] >> 4];
      }
    }
  }
  return 0;
}

static inline int llb_cg_dequant_row(const void* src, uint32_t ty, int n, float* dst) {
  if (!src || !dst || n < 0) return -1;
  switch (ty) {
    case LLB_TY_F32:
      memcpy(dst, src, (size_t)n * sizeof(float));
      return 0;
    case LLB_TY_F16: {
      const uint8_t* p = (const uint8_t*)src;
      for (int i = 0; i < n; i++) {
        uint16_t h = 0;
        memcpy(&h, p + (size_t)i * 2u, 2);
        dst[i] = llb_cg_f16_to_f32(h);
      }
      return 0;
    }
    case LLB_TY_BF16: {
      const uint8_t* p = (const uint8_t*)src;
      for (int i = 0; i < n; i++) {
        uint16_t h = 0;
        memcpy(&h, p + (size_t)i * 2u, 2);
        dst[i] = llb_cg_bf16_to_f32(h);
      }
      return 0;
    }
    case LLB_TY_Q5_0:   return llb_cg_dequant_q5_0(src, dst, n);
    case LLB_TY_Q5_1:   return llb_cg_dequant_q5_1(src, dst, n);
    case LLB_TY_IQ4_NL: return llb_cg_dequant_iq4_nl(src, dst, n);
    case LLB_TY_IQ4_XS: return llb_cg_dequant_iq4_xs(src, dst, n);
    default: return -1;
  }
}

static inline uint64_t llb_cg_tensor_bytes(uint32_t ty, uint32_t nd, const uint64_t ne[4]) {
  int bb = 0, el = 1;
  if (!llb_cg_type_info(ty, &bb, &el) || nd == 0 || nd > 4) return 0;
  if (ne[0] == 0 || (ne[0] % (uint64_t)el) != 0) return 0;
  uint64_t nblk = ne[0] / (uint64_t)el;
  if (nblk > UINT64_MAX / (uint64_t)bb) return 0;
  uint64_t row_b = nblk * (uint64_t)bb;
  uint64_t rows = 1;
  for (uint32_t i = 1; i < nd; i++) {
    if (ne[i] == 0 || ne[i] > UINT64_MAX / rows) return 0;
    rows *= ne[i];
  }
  if (row_b > UINT64_MAX / rows) return 0;
  return row_b * rows;
}

typedef struct {
  char    arch[64];
  char    name[128];
  char    tok_model[32];
  char    tok_pre[32];
  int     n_layer;
  int     n_ctx;
  int     n_embd;
  int     n_ff;
  int     n_head;
  int     n_head_kv;
  int     head_dim;
  int     value_head_dim;
  int     rope_dim;
  int     n_vocab;
  int     n_experts;
  int     n_experts_used;
  int     expert_ffn_dim;
  int     shared_expert_ffn_dim;
  float   expert_weights_scale;
  int     has_expert_weights_scale;
  int     moe_gating_func;             // 0 = softmax, 1 = sigmoid (normalized from GGUF 1=softmax, 2=sigmoid)
  int     has_moe_gating_func;
  int     unsupported_moe_gating_func; // non-zero if GGUF specifies unsupported gating func (e.g. 3/4/unknown)
  int     expert_group_count;
  int     n_deepstack_layers;
  int     split_count;
  int     has_rope_scaling;
  float   rope_theta;
  float   rope_theta_swa;
  float   rms_eps;
  float   post_norm_eps;
  float   logit_scale;
  float   final_logit_softcapping;
  float   attn_logit_softcapping;
  int     sliding_window;
  int     swa_pattern_int;
  uint8_t is_swa[LLB_CG_MAX_LAYERS];
  int     has_swa_pattern;
  int32_t bos_token_id;
  int32_t eos_token_id;
  int32_t eot_token_id;
  int32_t pad_token_id;
  int     add_bos_token;
  int     has_add_bos;
  // Release 8 GDN / 256D / partial-RoPE / MTP metadata (0-default for non-GDN models)
  int     full_attention_interval;       // <arch>.full_attention_interval (e.g. 4)
  int     nextn_predict_layers;          // <arch>.nextn_predict_layers (trunk n_layer = block_count - nextn)
  int     ssm_conv_kernel;               // <arch>.ssm.conv_kernel (4)
  int     ssm_state_size;                // <arch>.ssm.state_size (128)
  int     ssm_group_count;               // <arch>.ssm.group_count (n_k_heads = 16)
  int     ssm_time_step_rank;            // <arch>.ssm.time_step_rank (n_v_heads = 32 | 48)
  int     ssm_inner_size;                // <arch>.ssm.inner_size (value_dim = n_v_heads * state_size)
  int     mrope_sections[4];             // <arch>.rope.dimension_sections (e.g. [11, 11, 10, 0])
  uint8_t recurrent_layer_mask[256];     // 1 = GDN layer, 0 = Full-Attention layer
  int     has_recurrent_mask;            // 1 if <arch>.attention.recurrent_layers explicitly parsed
  int     has_shared_expert;             // 1 if shared expert weights / shared_expert_ffn_dim present
  int     gdn_out_gate_silu;             // 1 for qwen35/qwen35moe/clef (rms_norm(o) * silu(z), NOT sigmoid)
  int     attn_q_interleaved_gate;       // 1 when attn_q rows == 2 * n_head * head_dim
  // Core-4 Phase-0 additive metadata (strictly appended at end; 0-default for legacy callers)
  int      euq_group_size;                         // default 64 (universal across K=704, 1152, 2048, ...)
  int      add_space_prefix;                       // tokenizer.ggml.add_space_prefix (0 for gemma4)
  int      has_add_space_prefix;                   // 1 if tokenizer.ggml.add_space_prefix was present
  // Gemma 4 fields
  int      hd_swa;                                 // attention.key_length_swa (e.g. 256)
  int      hd_full;                                // attention.key_length (e.g. 512)
  int      n_kv_global;                            // KV heads on global layers (e.g. 2 on 26B-A4B)
  int      n_head_kv_per_layer[LLB_CG_MAX_LAYERS]; // per-layer KV head count when GGUF stores array
  float    attn_scale;                             // 1.0f for Gemma 4 (QK-norm), 1/sqrt(hd) otherwise
  float    logit_softcap;                          // mirror of final_logit_softcapping (e.g. 30.0f)
  int      shared_kv_layers;                       // attention.shared_kv_layers (e.g. 18 on E4B)
  int      ple_dim;                                // embedding_length_per_layer_input (256 E4B, 128 Qwen4)
  uint64_t k_eq_v_global_mask;                     // bitmask of layers where attn_k exists & attn_v absent
  int      has_parallel_dense_moe;                 // 1 when dense FFN + MoE execute in parallel (Gemma 4 26B-A4B)
  // Qwen 4 fields
  int      hc_streams;                             // hyper_connection.count (e.g. 4)
  int      qsa_compress_ratio;                     // max non-zero attention.compress_ratios (e.g. 4)
  int      qsa_top_k;                              // attention.indexer.top_k (e.g. 2048)
  int      has_nvme_ple;                           // 1 when per_layer_token_embd.weight is NVMe-resident (Qwen 4)
  int      has_mtp_blk40;                          // 1 when embedded MTP block (blk.40.* / nextn_predict_layers>0) present
  int      gdn_out_gate_sigmoid;                   // 1 for Qwen 4 GDN sigmoid output gate (vs SiLU on Qwen3.5)
  // Inkling-2-Mini fields
  int      n_phys_layers;                          // physical block_count (e.g. 24 on Inkling)
  int      n_logical_visits;                       // logical layer visits (e.g. 48 = 6 + 12*3 + 6)
  int      loop_count;                             // loop.count (e.g. 3)
  int      loop_start;                             // loop.start (e.g. 6)
  int      loop_end;                               // loop.end (e.g. 18)
  int      loop_gate_rank;                         // loop.gate_rank (e.g. 64)
  int      has_shortconv4;                         // 1 when ShortConv4 (shortconv.l_cache / attn_k_conv) present
  int      has_attn_res;                           // 1 when AttnRes block residuals present
  int      rel_bias_extent;                        // attention.relative_extent (e.g. 1024)
} LlbCgHParams;

static inline int llb_cg_is_gdn_model(const LlbCgHParams* hp) {
  if (!hp) return 0;
  return (hp->ssm_conv_kernel > 0 && hp->ssm_state_size > 0 && hp->ssm_time_step_rank > 0) ? 1 : 0;
}

static inline int llb_cg_is_gdn_layer(const LlbCgHParams* hp, int il) {
  if (!llb_cg_is_gdn_model(hp) || il < 0 || il >= 256) return 0;
  if (hp->has_recurrent_mask) return hp->recurrent_layer_mask[il] != 0u ? 1 : 0;
  int iv = (hp->full_attention_interval > 0) ? hp->full_attention_interval : 4;
  return (((il + 1) % iv) != 0) ? 1 : 0;
}

typedef struct {
  char*          name;
  int            file_idx;
  uint64_t       abs_off;
  uint64_t       bytes;
  uint32_t       ty;
  uint32_t       nd;
  uint64_t       ne[4];
  // Core-4 Phase-0 additive multi-shard mmap fields
  uint32_t       shard_idx;
  const uint8_t* data_base;
} LlbCgTensor;

// Checked 3D expert tensor slice byte stride for shape [K, N, E].
// Passing 0 for k_exp/n_exp/e_exp accepts t->ne[d]; non-zero enforces exact shape match.
// Always validates nd==3, K block alignment, overflow safety, and slice_b * ne[2] == t->bytes.
// Returns 0 on any mismatch or overflow (fail-closed).
static inline uint64_t llb_cg_expert_stride(const LlbCgTensor* t, uint64_t k_exp, uint64_t n_exp, uint64_t e_exp) {
  if (!t || t->nd != 3) return 0;
  uint64_t k = k_exp ? k_exp : t->ne[0];
  uint64_t n = n_exp ? n_exp : t->ne[1];
  uint64_t e = e_exp ? e_exp : t->ne[2];
  if (k == 0 || n == 0 || e == 0) return 0;
  if (t->ne[0] != k || t->ne[1] != n || t->ne[2] != e) return 0;
  uint64_t ne2[4] = {k, n, 1, 1};
  uint64_t slice_b = llb_cg_tensor_bytes(t->ty, 2, ne2);
  if (slice_b == 0 || slice_b > UINT64_MAX / e) return 0;
  if (slice_b * e != t->bytes) return 0;
  return slice_b;
}

// Shared backend-neutral runtime schedule config (matches Python `ScheduleConfig` 1:1)
typedef struct {
  int q4k_imma_min_m;
  int q4k_imma_128_min_m;
  int q4k_tile_variant;         // 0 = "128x64", 1 = "64x128", 2 = "64x32"
  int q8_imma_min_m;
  int q6k_imma_min_m;
  int attn_prefill_tiled_min_m;
  int flash_decode_split_k;     // 0 = auto (fixed <=16), 1..16 explicit
  int use_m1_fused_qkv;         // 0 | 1
  int use_m1_fused_ffn;         // 0 | 1
  int cpu_tile_n;               // 4 | 8 | 16 | 32
  int vk_workgroup_x;           // 64 | 128 | 256
  int vk_subgroup_size;         // 32 | 64
} LlbScheduleSpec;

#define LLB_SCHEDULE_DEFAULT { \
  .q4k_imma_min_m = 8, \
  .q4k_imma_128_min_m = 32, \
  .q4k_tile_variant = 0, \
  .q8_imma_min_m = 8, \
  .q6k_imma_min_m = 8, \
  .attn_prefill_tiled_min_m = 16, \
  .flash_decode_split_k = 0, \
  .use_m1_fused_qkv = 1, \
  .use_m1_fused_ffn = 1, \
  .cpu_tile_n = 8, \
  .vk_workgroup_x = 128, \
  .vk_subgroup_size = 32 \
}

static inline const char* llb_cg_q4k_tile_name(int variant) {
  if (variant == 1) return "64x128";
  if (variant == 2) return "64x32";
  return "128x64";
}

// Shared backend-neutral multi-graph execution plan (matches Python `GraphPlanConfig` 1:1).
// All zeros = exact Release 4 baseline execution graph (G0).
typedef struct {
  int moe_prefill_mode;        // 0=gemv_r4, 1=grouped_imma_t32, 2=grouped_imma_t64, 3=grouped_imma_auto
  int moe_decode_mode;         // 0=r4_smem, 1=high_occ_gu_esb_down_m1
  int imma_pipeline_mode;      // 0=r4_1stage, 1=async_xw_2stage, 2=repacked_3stage_cp_async
  int q6k_imma_mode;           // 0=r4_64x32, 1=imma_128x64_2stage
  int attn_prefill_mode;       // 0=r4_simt_tiled, 1=hmma_fa2_f16
  int qkv_prefill_fusion;      // 0=separate, 1=virtual_n_fused_bias
  int qkv_m1_mixed_fusion;     // 0=same_dtype_only, 1=mixed_dtype_fused
  int rope_fast_f32;           // 0=fp64_exact, 1=fp32_sincosf
  int metal_decode_mode;       // 0=r4_scalar, 1=nr4_coalesced_fused_sg, 2=r7_half4_ksplit2_smallm
  int metal_prefill_mode;      // 0=r4_gemv, 1=simdgroup_half8x8_mma, 2=r7_xf16_dbuf_bk64_mma
  int vk_decode_mode;          // 0=r4_sred, 1=subgroup_nr2_fused_splitk
  int vk_prefill_mode;         // 0=r4_gemv, 1=smem_tiled_32x64, 2=coopmat_f16
  int vk_desc_mode;            // 0=per_dispatch_alloc, 1=persistent_baked_coalesced
  // Release 7 Hardware Ceiling Strike additive fields (all default 0 = R4/R5 bit-identical)
  int small_m_gemv_mode;       // 0=off, 1=m2_8_single_w_read, 2=m2_8_plus_moe_dedup
  int weight_repack_mode;      // 0=off, 1=q8_q6k_split, 2=q8_q6k_q4k_split
  int ffn_gu_prefill_fusion;   // 0=separate, 1=fused_gu_act_imma
  int epilogue_resnorm_fusion; // 0=separate, 1=fused_wo_down_resnorm_q8
  int graph_bucket_mode;       // 0=b1_only, 1=bucketed_m1_16_trunk
  int l2_persist_mode;         // 0=off, 1=persist_hot_acts_l2
  int lm_head_bp3_mode;        // 0=full_lm_head, 1=exact_bp3_screened_greedy
  // Release 8 EUQ + GDN additive fields (all default 0 = EUQ off, GDN auto)
  int euq_mode;                // 0=off, 1=h4, 2=lm4, 3=q3h, 4=q25h, 5=mix12g
  int euq_group_size;          // 0 or 64 => 64, 128 => 128
  int euq_keep_lmhead;         // 0=quantize lm_head (capped at LM4), 1=keep original lm_head
  int gdn_prefill_mode;        // 0=auto, 1=seq, 2=wy_chunk32
} LlbGraphPlanSpec;

#define LLB_GRAPH_PLAN_DEFAULT { \
  .moe_prefill_mode = 0, \
  .moe_decode_mode = 0, \
  .imma_pipeline_mode = 0, \
  .q6k_imma_mode = 0, \
  .attn_prefill_mode = 0, \
  .qkv_prefill_fusion = 0, \
  .qkv_m1_mixed_fusion = 0, \
  .rope_fast_f32 = 0, \
  .metal_decode_mode = 0, \
  .metal_prefill_mode = 0, \
  .vk_decode_mode = 0, \
  .vk_prefill_mode = 0, \
  .vk_desc_mode = 0, \
  .small_m_gemv_mode = 0, \
  .weight_repack_mode = 0, \
  .ffn_gu_prefill_fusion = 0, \
  .epilogue_resnorm_fusion = 0, \
  .graph_bucket_mode = 0, \
  .l2_persist_mode = 0, \
  .lm_head_bp3_mode = 0, \
  .euq_mode = 0, \
  .euq_group_size = 0, \
  .euq_keep_lmhead = 0, \
  .gdn_prefill_mode = 0 \
}

// Shared runtime CLI EUQ options parsed by generated C23 drivers before handing off to CUDA/Vulkan runtimes.
typedef struct {
  int         euq_mode;
  int         euq_group_size;
  int         euq_keep_lmhead;
  int         has_euq_override;
  int         has_group_override;
  int         has_keep_lmhead_override;
  const char* euq_save_path;
  const char* euq_load_path;
} LlbEuqCliOpts;

static inline LlbEuqCliOpts* llb_euq_global_cli_opts(void) {
  static LlbEuqCliOpts g_llb_euq_cli_opts;
  return &g_llb_euq_cli_opts;
}

static inline void llb_euq_set_global_cli_opts(const LlbEuqCliOpts* opts) {
  LlbEuqCliOpts* g = llb_euq_global_cli_opts();
  if (opts) {
    *g = *opts;
  } else {
    memset(g, 0, sizeof *g);
    g->euq_group_size = 64;
  }
}

static inline LlbEuqCliOpts* llb_euq_global_draft_cli_opts(void) {
  static LlbEuqCliOpts g_llb_euq_draft_cli_opts;
  return &g_llb_euq_draft_cli_opts;
}

static inline void llb_euq_set_global_draft_cli_opts(const LlbEuqCliOpts* opts) {
  LlbEuqCliOpts* g = llb_euq_global_draft_cli_opts();
  if (opts) {
    *g = *opts;
  } else {
    memset(g, 0, sizeof *g);
    g->euq_group_size = 64;
  }
}

// Parse `--draft-euq`, `--draft-euq-group`, `--draft-euq-keep-lmhead`, `--draft-euq-save`, `--draft-euq-load`
// from argv, apply overrides onto `draft_gplan`, and mirror into llb_euq_global_draft_cli_opts().
// Preserves pre-populated `out_opts` defaults (e.g. baked compile-time load/save paths) only when
// `draft_gplan` is supplied; callers wanting clean defaults pass zero-init or NULL `out_opts`.
// Returns 0 on success, -1 on invalid/missing flag value.
static inline int llb_euq_apply_draft_cli_overrides(
    int argc, char** argv, LlbGraphPlanSpec* draft_gplan, LlbEuqCliOpts* out_draft_opts) {
  LlbEuqCliOpts dopts;
  memset(&dopts, 0, sizeof dopts);
  if (draft_gplan) {
    dopts.euq_mode        = draft_gplan->euq_mode;
    dopts.euq_group_size  = (draft_gplan->euq_group_size == 128) ? 128 : 64;
    dopts.euq_keep_lmhead = draft_gplan->euq_keep_lmhead ? 1 : 0;
  } else {
    dopts.euq_group_size = 64;
  }
  for (int i = 1; i < argc; i++) {
    if (!argv[i]) continue;
    if (!strcmp(argv[i], "--draft-euq")) {
      if (i + 1 >= argc) return -1;
      int m = llb_euq_mode_from_str(argv[++i]);
      if (m < 0) return -1;
      dopts.euq_mode = m;
      dopts.has_euq_override = 1;
    } else if (!strcmp(argv[i], "--draft-euq-group")) {
      if (i + 1 >= argc) return -1;
      int g = atoi(argv[++i]);
      if (g != 64 && g != 128) return -1;
      dopts.euq_group_size = g;
      dopts.has_group_override = 1;
    } else if (!strcmp(argv[i], "--draft-euq-keep-lmhead")) {
      dopts.euq_keep_lmhead = 1;
      dopts.has_keep_lmhead_override = 1;
    } else if (!strcmp(argv[i], "--draft-euq-save")) {
      if (i + 1 >= argc) return -1;
      dopts.euq_save_path = argv[++i];
    } else if (!strcmp(argv[i], "--draft-euq-load")) {
      if (i + 1 >= argc) return -1;
      dopts.euq_load_path = argv[++i];
    }
  }
  if (draft_gplan) {
    if (dopts.has_euq_override) draft_gplan->euq_mode = dopts.euq_mode;
    if (dopts.has_group_override) draft_gplan->euq_group_size = dopts.euq_group_size;
    if (dopts.has_keep_lmhead_override) draft_gplan->euq_keep_lmhead = dopts.euq_keep_lmhead;
  }
  *llb_euq_global_draft_cli_opts() = dopts;
  if (out_draft_opts) *out_draft_opts = dopts;
  return 0;
}

// Parse `--euq`, `--euq-group`, `--euq-keep-lmhead`, `--euq-save`, `--euq-load` from argv
// and apply overrides onto `gplan` (plus mirror into llb_euq_global_cli_opts()).
// Also mirrors any `--draft-euq*` flags into llb_euq_global_draft_cli_opts() without
// touching `gplan`. Returns 0 on success, -1 on invalid/missing flag value.
static inline int llb_euq_apply_cli_overrides(
    int argc, char** argv, LlbGraphPlanSpec* gplan, LlbEuqCliOpts* out_opts) {
  LlbEuqCliOpts opts;
  memset(&opts, 0, sizeof opts);
  if (gplan) {
    opts.euq_mode        = gplan->euq_mode;
    opts.euq_group_size  = (gplan->euq_group_size == 128) ? 128 : 64;
    opts.euq_keep_lmhead = gplan->euq_keep_lmhead ? 1 : 0;
  } else {
    opts.euq_group_size = 64;
  }
  for (int i = 1; i < argc; i++) {
    if (!argv[i]) continue;
    if (!strcmp(argv[i], "--euq")) {
      if (i + 1 >= argc) return -1;
      int m = llb_euq_mode_from_str(argv[++i]);
      if (m < 0) return -1;
      opts.euq_mode = m;
      opts.has_euq_override = 1;
    } else if (!strcmp(argv[i], "--euq-group")) {
      if (i + 1 >= argc) return -1;
      int g = atoi(argv[++i]);
      if (g != 64 && g != 128) return -1;
      opts.euq_group_size = g;
      opts.has_group_override = 1;
    } else if (!strcmp(argv[i], "--euq-keep-lmhead")) {
      opts.euq_keep_lmhead = 1;
      opts.has_keep_lmhead_override = 1;
    } else if (!strcmp(argv[i], "--euq-save")) {
      if (i + 1 >= argc) return -1;
      opts.euq_save_path = argv[++i];
    } else if (!strcmp(argv[i], "--euq-load")) {
      if (i + 1 >= argc) return -1;
      opts.euq_load_path = argv[++i];
    }
  }
  if (llb_euq_apply_draft_cli_overrides(argc, argv, NULL, NULL) != 0) return -1;
  if (gplan) {
    if (opts.has_euq_override) gplan->euq_mode = opts.euq_mode;
    if (opts.has_group_override) gplan->euq_group_size = opts.euq_group_size;
    if (opts.has_keep_lmhead_override) gplan->euq_keep_lmhead = opts.euq_keep_lmhead;
  }
  *llb_euq_global_cli_opts() = opts;
  if (out_opts) *out_opts = opts;
  return 0;
}

typedef struct {
  int       n_vocab;
  int       n_merges;
  int       is_spm;
  int32_t   bos, eos, eot, pad, add_bos;
  uint8_t*  buf;
  uint32_t* off;
  uint16_t* len;
  uint8_t*  type;
  float*    scores;
  int32_t*  text_to_id;
  uint32_t  tok_mask;
  uint8_t*  mbuf;
  uint32_t* ml_off;
  uint16_t* ml_len;
  uint32_t* mr_off;
  uint16_t* mr_len;
  int32_t*  rank;
  uint32_t  hash_mask;
  int32_t*  special;
  int       n_special;
  int       b2cp[256];
  int       cp2b[512];
  int       loaded;
  // Core-4 Phase-0 additive SPM-BPE / Unigram tokenizer fields
  int32_t   byte_tok[256];
  int       add_space_prefix;
  int32_t   eos_lit;
  int       has_eos_lit;
} LlbCgTokenizer;

typedef struct {
  int            fds[LLB_CG_MAX_FILES];
  char*          paths[LLB_CG_MAX_FILES];
  int            n_files;
  LlbCgHParams   hp;
  LlbCgTensor*   tensors;
  size_t         n_tensors;
  int32_t*       t_ht;
  uint32_t       t_hmask;
  LlbCgTokenizer tok;
  // Core-4 Phase-0 additive multi-shard mmap handles
  uint8_t*       map_bases[LLB_CG_MAX_FILES];
  size_t         map_sizes[LLB_CG_MAX_FILES];
  uint64_t       file_sizes[LLB_CG_MAX_FILES];
} LlbCgMeta;

static inline uint32_t llb_cg_fnv1a(const void* p, size_t n) {
  const uint8_t* s = (const uint8_t*)p;
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; }
  return h;
}

static inline int llb_cg_pread_exact(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = (uint8_t*)dst;
  while (n > 0) {
    ssize_t got = pread(fd, p, n, (off_t)off);
    if (got <= 0) {
      if (got < 0 && errno == EINTR) continue;
      return -1;
    }
    p += (size_t)got;
    off += (uint64_t)got;
    n -= (size_t)got;
  }
  return 0;
}

typedef struct {
  int      fd;
  int      bad;
  uint64_t off;
  uint8_t* buf;
  size_t   n, p;
} LlbCgRd;

static inline void llb_cg_rd_get(LlbCgRd* r, void* dst, uint64_t k) {
  uint8_t* d = (uint8_t*)dst;
  while (k && !r->bad) {
    if (r->p == r->n) {
      ssize_t got = pread(r->fd, r->buf, 1u << 20, (off_t)r->off);
      if (got <= 0) { r->bad = 1; return; }
      r->off += (uint64_t)got;
      r->n = (size_t)got;
      r->p = 0;
    }
    size_t avail = r->n - r->p;
    size_t take = k < (uint64_t)avail ? (size_t)k : avail;
    if (d) { memcpy(d, r->buf + r->p, take); d += take; }
    r->p += take;
    k -= (uint64_t)take;
  }
}

static inline uint64_t llb_cg_pos(const LlbCgRd* r) { return r->off - (uint64_t)(r->n - r->p); }
static inline uint8_t  llb_cg_u8(LlbCgRd* r)  { uint8_t v = 0;  llb_cg_rd_get(r, &v, 1); return v; }
static inline uint16_t llb_cg_u16(LlbCgRd* r) { uint16_t v = 0; llb_cg_rd_get(r, &v, 2); return v; }
static inline uint32_t llb_cg_u32(LlbCgRd* r) { uint32_t v = 0; llb_cg_rd_get(r, &v, 4); return v; }
static inline int32_t  llb_cg_i32(LlbCgRd* r) { int32_t v = 0;  llb_cg_rd_get(r, &v, 4); return v; }
static inline uint64_t llb_cg_u64(LlbCgRd* r) { uint64_t v = 0; llb_cg_rd_get(r, &v, 8); return v; }
static inline float    llb_cg_f32(LlbCgRd* r) { float v = 0;    llb_cg_rd_get(r, &v, 4); return v; }
static inline double   llb_cg_f64(LlbCgRd* r) { double v = 0;   llb_cg_rd_get(r, &v, 8); return v; }

static inline char* llb_cg_str(LlbCgRd* r, int keep, uint64_t* out_len) {
  uint64_t n = llb_cg_u64(r);
  if (out_len) *out_len = n;
  if (r->bad || n > (64ull << 20)) { r->bad = 1; return NULL; }
  if (!keep) { llb_cg_rd_get(r, NULL, n); return NULL; }
  char* s = (char*)malloc((size_t)n + 1);
  if (!s) { r->bad = 1; return NULL; }
  llb_cg_rd_get(r, s, n);
  s[n] = 0;
  return s;
}

static inline void llb_cg_skip_d(LlbCgRd* r, uint32_t t, int depth) {
  if (depth > 8) { r->bad = 1; return; }
  switch (t) {
    case 0: case 1: case 7: llb_cg_rd_get(r, NULL, 1); break;
    case 2: case 3:         llb_cg_rd_get(r, NULL, 2); break;
    case 4: case 5: case 6: llb_cg_rd_get(r, NULL, 4); break;
    case 10: case 11: case 12: llb_cg_rd_get(r, NULL, 8); break;
    case 8: (void)llb_cg_str(r, 0, NULL); break;
    case 9: {
      uint32_t et = llb_cg_u32(r);
      uint64_t n = llb_cg_u64(r);
      static const uint8_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
      if (et < 13 && sz[et] > 0) {
        if (n > (1ull << 40) / (uint64_t)sz[et]) { r->bad = 1; break; }
        llb_cg_rd_get(r, NULL, n * (uint64_t)sz[et]);
      } else {
        if (n > (1ull << 24)) { r->bad = 1; break; }
        for (uint64_t i = 0; i < n && !r->bad; i++) llb_cg_skip_d(r, et, depth + 1);
      }
      break;
    }
    default: r->bad = 1; break;
  }
}

static inline void llb_cg_skip(LlbCgRd* r, uint32_t t) { llb_cg_skip_d(r, t, 0); }

static inline uint64_t llb_cg_read_u64(LlbCgRd* r, uint32_t t) {
  switch (t) {
    case 0: return llb_cg_u8(r);
    case 1: return (uint64_t)(int64_t)(int8_t)llb_cg_u8(r);
    case 2: return llb_cg_u16(r);
    case 3: return (uint64_t)(int64_t)(int16_t)llb_cg_u16(r);
    case 4: return llb_cg_u32(r);
    case 5: return (uint64_t)(int64_t)llb_cg_i32(r);
    case 7: return llb_cg_u8(r) ? 1 : 0;
    case 10: return llb_cg_u64(r);
    case 11: { int64_t v = 0; llb_cg_rd_get(r, &v, 8); return (uint64_t)v; }
    default: llb_cg_skip(r, t); return 0;
  }
}

static inline double llb_cg_read_f64(LlbCgRd* r, uint32_t t) {
  if (t == 6) return (double)llb_cg_f32(r);
  if (t == 12) return llb_cg_f64(r);
  return (double)llb_cg_read_u64(r, t);
}

// Fast <1ms probe for `general.architecture` (used by engine_gpu auto-dispatch)
static inline int llb_gguf_probe_arch(const char* path, char* out_arch, size_t cap) {
  if (!path || !*path || !out_arch || cap < 2) return -1;
  out_arch[0] = 0;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  uint8_t* buf = (uint8_t*)malloc(1u << 20);
  if (!buf) { close(fd); return -1; }
  LlbCgRd r = {fd, 0, 0, buf, 0, 0};
  char magic[4] = {0};
  llb_cg_rd_get(&r, magic, 4);
  uint32_t ver = llb_cg_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    free(buf); close(fd); return -1;
  }
  (void)llb_cg_u64(&r);
  uint64_t n_kv = llb_cg_u64(&r);
  int found = 0;
  uint64_t lim = n_kv < 128 ? n_kv : 128;
  for (uint64_t i = 0; i < lim && !r.bad; i++) {
    char* key = llb_cg_str(&r, 1, NULL);
    uint32_t t = llb_cg_u32(&r);
    if (key && !strcmp(key, "general.architecture") && t == 8) {
      char* val = llb_cg_str(&r, 1, NULL);
      if (val) { snprintf(out_arch, cap, "%s", val); found = 1; free(val); }
      free(key);
      break;
    }
    llb_cg_skip(&r, t);
    free(key);
  }
  free(buf); close(fd);
  return found ? 0 : -1;
}

// ---- Universal GPT-2 Byte-Level BPE & SentencePiece Tokenizer ---------------
static inline void llb_cg_tok_init_maps(LlbCgTokenizer* t) {
  int seen[256] = {0};
  for (int c = 0; c < 256; c++) {
    if ((c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF)) {
      t->b2cp[c] = c; seen[c] = 1;
    }
  }
  int n = 0;
  for (int c = 0; c < 256; c++) if (!seen[c]) t->b2cp[c] = 256 + n++;
  for (int i = 0; i < 512; i++) t->cp2b[i] = -1;
  for (int c = 0; c < 256; c++) t->cp2b[t->b2cp[c]] = c;
}

static inline int llb_cg_utf8_len(unsigned char b) {
  static const int lut[16] = {1,1,1,1,1,1,1,1,1,1,1,1,2,2,3,4};
  return lut[b >> 4];
}

static inline int llb_cg_cp_to_utf8(uint32_t cp, char* out) {
  if (cp <= 0x7f) { out[0] = (char)cp; return 1; }
  if (cp <= 0x7ff) { out[0] = (char)(0xc0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3f)); return 2; }
  if (cp <= 0xffff) { out[0] = (char)(0xe0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3f)); out[2] = (char)(0x80 | (cp & 0x3f)); return 3; }
  out[0] = (char)(0xf0 | (cp >> 18)); out[1] = (char)(0x80 | ((cp >> 12) & 0x3f));
  out[2] = (char)(0x80 | ((cp >> 6) & 0x3f)); out[3] = (char)(0x80 | (cp & 0x3f)); return 4;
}

static inline int llb_cg_cpts_from_utf8(const char* s, int n, uint32_t* out) {
  int off = 0, k = 0;
  while (off < n) {
    unsigned char b0 = (unsigned char)s[off];
    uint32_t cp; int len;
    if (!(b0 & 0x80)) { cp = b0; len = 1; }
    else if (!(b0 & 0x40)) { out[k++] = 0xFFFDu; off++; continue; }
    else if (!(b0 & 0x20)) {
      if (off + 1 >= n || (((unsigned char)s[off + 1]) & 0xc0) != 0x80) { out[k++] = 0xFFFDu; off++; continue; }
      cp = ((b0 & 0x1f) << 6) | ((unsigned char)s[off + 1] & 0x3f); len = 2;
    } else if (!(b0 & 0x10)) {
      if (off + 2 >= n || (((unsigned char)s[off + 1]) & 0xc0) != 0x80 || (((unsigned char)s[off + 2]) & 0xc0) != 0x80) { out[k++] = 0xFFFDu; off++; continue; }
      cp = ((b0 & 0x0f) << 12) | (((unsigned char)s[off + 1] & 0x3f) << 6) | ((unsigned char)s[off + 2] & 0x3f); len = 3;
    } else if (!(b0 & 0x08)) {
      if (off + 3 >= n || (((unsigned char)s[off + 1]) & 0xc0) != 0x80 || (((unsigned char)s[off + 2]) & 0xc0) != 0x80 || (((unsigned char)s[off + 3]) & 0xc0) != 0x80) { out[k++] = 0xFFFDu; off++; continue; }
      cp = ((b0 & 0x07) << 18) | (((unsigned char)s[off + 1] & 0x3f) << 12) | (((unsigned char)s[off + 2] & 0x3f) << 6) | ((unsigned char)s[off + 3] & 0x3f); len = 4;
    } else { out[k++] = 0xFFFDu; off++; continue; }
    out[k++] = cp; off += len;
  }
  return k;
}

static inline int llb_cg_is_letter(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0xC0 && c != 0xD7 && c != 0xF7); }
static inline int llb_cg_is_digit(uint32_t c) { return (c >= '0' && c <= '9'); }
static inline int llb_cg_is_ws(uint32_t c) { return (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'); }
static inline uint32_t llb_cg_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; }

static inline int llb_cg_split_pretok(const uint32_t* cpts, int ncp, int* lens, int digit_max) {
  int nw = 0, pos = 0, prev_end = 0;
  #define CG_ADD(end) do { int _e = (end); int _l = _e - prev_end; if (_l > 0) lens[nw++] = _l; prev_end = _e; } while (0)
  while (pos < ncp) {
    uint32_t c = cpts[pos];
    if (c == '\'' && pos + 1 < ncp) {
      uint32_t n1 = llb_cg_lower(cpts[pos + 1]);
      if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') { pos += 2; CG_ADD(pos); continue; }
      if (pos + 2 < ncp) {
        uint32_t n2 = llb_cg_lower(cpts[pos + 2]);
        if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) { pos += 3; CG_ADD(pos); continue; }
      }
    }
    if (c != '\r' && c != '\n' && !llb_cg_is_digit(c)) {
      if (llb_cg_is_letter(c) || (pos + 1 < ncp && llb_cg_is_letter(cpts[pos + 1]) && !llb_cg_is_digit(c))) {
        pos++;
        while (pos < ncp && llb_cg_is_letter(cpts[pos])) pos++;
        CG_ADD(pos);
        continue;
      }
    }
    if (llb_cg_is_digit(c)) {
      int d = 0;
      while (pos < ncp && llb_cg_is_digit(cpts[pos]) && d < digit_max) { pos++; d++; }
      CG_ADD(pos);
      continue;
    }
    if (!llb_cg_is_ws(c)) {
      while (pos < ncp && !llb_cg_is_ws(cpts[pos]) && !llb_cg_is_letter(cpts[pos]) && !llb_cg_is_digit(cpts[pos])) pos++;
      while (pos < ncp && (cpts[pos] == '\r' || cpts[pos] == '\n')) pos++;
      CG_ADD(pos);
      continue;
    }
    int num_ws = 0, last_rn = 0;
    while (pos + num_ws < ncp && llb_cg_is_ws(cpts[pos + num_ws])) {
      if (cpts[pos + num_ws] == '\r' || cpts[pos + num_ws] == '\n') last_rn = pos + num_ws + 1;
      num_ws++;
    }
    if (last_rn > 0) { pos = last_rn; CG_ADD(pos); continue; }
    if (num_ws > 1 && pos + num_ws < ncp) { pos += num_ws - 1; CG_ADD(pos); continue; }
    if (num_ws > 0) { pos += num_ws; CG_ADD(pos); continue; }
    pos++;
    CG_ADD(pos);
  }
  #undef CG_ADD
  return nw;
}

static inline int32_t llb_cg_tok_find(const LlbCgTokenizer* t, const char* s, int n) {
  if (!t->text_to_id) return -1;
  uint32_t h = llb_cg_fnv1a(s, (size_t)n) & t->tok_mask;
  for (;;) {
    int32_t id = t->text_to_id[h];
    if (id < 0) return -1;
    if ((int)t->len[id] == n && memcmp(t->buf + t->off[id], s, (size_t)n) == 0) return id;
    h = (h + 1) & t->tok_mask;
  }
}

static inline int32_t llb_cg_bpe_rank(const LlbCgTokenizer* t, const char* l, int ln, const char* r, int rn) {
  if (!t->rank) return -1;
  uint32_t h = (llb_cg_fnv1a(l, (size_t)ln) * 0x9E3779B1u ^ llb_cg_fnv1a(r, (size_t)rn)) & t->hash_mask;
  for (;;) {
    int32_t rk = t->rank[h];
    if (rk < 0) return -1;
    if ((int)t->ml_len[rk] == ln && (int)t->mr_len[rk] == rn &&
        memcmp(t->mbuf + t->ml_off[rk], l, (size_t)ln) == 0 &&
        memcmp(t->mbuf + t->mr_off[rk], r, (size_t)rn) == 0) return rk;
    h = (h + 1) & t->hash_mask;
  }
}

static inline int llb_cg_tok_finalize(LlbCgTokenizer* t) {
  if (t->n_vocab <= 0) return 0;
  llb_cg_tok_init_maps(t);
  for (int b = 0; b < 256; b++) t->byte_tok[b] = -1;
  t->eos_lit = -1;
  t->has_eos_lit = 0;
  if (!t->type) {
    t->type = (uint8_t*)malloc((size_t)t->n_vocab);
    if (!t->type) return -1;
    memset(t->type, 1, (size_t)t->n_vocab);
  }
  uint32_t bits = 1;
  while ((1u << bits) < (uint32_t)t->n_vocab * 2u + 64u) bits++;
  t->tok_mask = (1u << bits) - 1;
  t->text_to_id = (int32_t*)malloc((size_t)(t->tok_mask + 1) * sizeof(int32_t));
  if (!t->text_to_id) return -1;
  for (uint32_t i = 0; i <= t->tok_mask; i++) t->text_to_id[i] = -1;
  for (int i = 0; i < t->n_vocab; i++) {
    if (t->len[i] == 0) continue;
    uint32_t h = llb_cg_fnv1a(t->buf + t->off[i], t->len[i]) & t->tok_mask;
    int dup = 0;
    while (t->text_to_id[h] >= 0) {
      int32_t prev = t->text_to_id[h];
      if (t->len[prev] == t->len[i] &&
          memcmp(t->buf + t->off[prev], t->buf + t->off[i], t->len[i]) == 0) {
        dup = 1;
        break;
      }
      h = (h + 1) & t->tok_mask;
    }
    if (!dup) t->text_to_id[h] = i;
  }
  if (t->is_spm) {
    int32_t id_eos_lit = llb_cg_tok_find(t, "<eos>", 5);
    if (id_eos_lit >= 0) { t->eos_lit = id_eos_lit; t->has_eos_lit = 1; }
    int32_t id_eot = llb_cg_tok_find(t, "<turn|>", 7);
    if (id_eot >= 0 && t->eot < 0) t->eot = id_eot;
    int32_t id_tr = llb_cg_tok_find(t, "<|tool_response>", 16);
    if (id_tr >= 0) t->type[id_tr] = 3;
  }
  int n_sp = 0;
  for (int i = 0; i < t->n_vocab; i++) {
    if ((t->type[i] == 3 || t->type[i] == 4) && t->len[i] > 0) n_sp++;
  }
  t->n_special = n_sp;
  t->special = (int32_t*)malloc((size_t)(n_sp ? n_sp : 1) * sizeof(int32_t));
  if (!t->special) return -1;
  int si = 0;
  for (int i = 0; i < t->n_vocab; i++) {
    if ((t->type[i] == 3 || t->type[i] == 4) && t->len[i] > 0) t->special[si++] = i;
  }
  for (int i = 1; i < n_sp; i++) {
    int32_t key = t->special[i];
    uint16_t kl = t->len[key];
    int j = i - 1;
    while (j >= 0 && (t->len[t->special[j]] < kl ||
           (t->len[t->special[j]] == kl && t->special[j] > key))) {
      t->special[j + 1] = t->special[j];
      j--;
    }
    t->special[j + 1] = key;
  }
  if (t->n_merges > 0) {
    uint32_t mbits = 1;
    while ((1u << mbits) < (uint32_t)t->n_merges * 2u + 64u) mbits++;
    t->hash_mask = (1u << mbits) - 1;
    t->rank = (int32_t*)malloc((size_t)(t->hash_mask + 1) * sizeof(int32_t));
    if (!t->rank) return -1;
    for (uint32_t i = 0; i <= t->hash_mask; i++) t->rank[i] = -1;
    for (int i = 0; i < t->n_merges; i++) {
      if (t->ml_len[i] == 0 || t->mr_len[i] == 0) continue;
      uint32_t h = (llb_cg_fnv1a(t->mbuf + t->ml_off[i], t->ml_len[i]) * 0x9E3779B1u ^
                    llb_cg_fnv1a(t->mbuf + t->mr_off[i], t->mr_len[i])) & t->hash_mask;
      int dup = 0;
      while (t->rank[h] >= 0) {
        int32_t prev = t->rank[h];
        if (t->ml_len[prev] == t->ml_len[i] && t->mr_len[prev] == t->mr_len[i] &&
            memcmp(t->mbuf + t->ml_off[prev], t->mbuf + t->ml_off[i], t->ml_len[i]) == 0 &&
            memcmp(t->mbuf + t->mr_off[prev], t->mbuf + t->mr_off[i], t->mr_len[i]) == 0) {
          dup = 1;
          break;
        }
        h = (h + 1) & t->hash_mask;
      }
      if (!dup) t->rank[h] = i;
    }
  }
  static const char hex_tbl[17] = "0123456789ABCDEF";
  for (int b = 0; b < 256; b++) {
    char bstr[6] = {'<', '0', 'x', hex_tbl[b >> 4], hex_tbl[b & 15], '>'};
    t->byte_tok[b] = llb_cg_tok_find(t, bstr, 6);
  }
  t->loaded = 1;
  return 0;
}

typedef struct { const char* text; int n, prev, next; } LlbCgSym;
typedef struct { int left, right, rank; const char* lp; int ln; const char* rp; int rn; } LlbCgBigram;
typedef struct { LlbCgBigram* a; int n, cap; } LlbCgHeap;
typedef struct { int32_t* a; int n, cap; } LlbCgIVec;
typedef struct { int32_t tok; const char* base; int off, len; } LlbCgFrag;
typedef struct { LlbCgFrag* a; int n, cap; } LlbCgFVec;

static inline void llb_cg_iv_push(LlbCgIVec* v, int32_t x) {
  if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 64; v->a = (int32_t*)realloc(v->a, (size_t)v->cap * 4); }
  v->a[v->n++] = x;
}
static inline void llb_cg_fv_push(LlbCgFVec* v, LlbCgFrag f) {
  if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 16; v->a = (LlbCgFrag*)realloc(v->a, (size_t)v->cap * sizeof(LlbCgFrag)); }
  v->a[v->n++] = f;
}
static inline int llb_cg_bg_less(const LlbCgBigram* a, const LlbCgBigram* b) {
  return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}
static inline void llb_cg_heap_push(LlbCgHeap* h, LlbCgBigram b) {
  if (h->n == h->cap) { h->cap = h->cap ? h->cap * 2 : 16; h->a = (LlbCgBigram*)realloc(h->a, (size_t)h->cap * sizeof(LlbCgBigram)); }
  int i = h->n++;
  h->a[i] = b;
  while (i > 0) {
    int p = (i - 1) >> 1;
    if (llb_cg_bg_less(&h->a[i], &h->a[p])) { LlbCgBigram tmp = h->a[i]; h->a[i] = h->a[p]; h->a[p] = tmp; i = p; }
    else break;
  }
}
static inline LlbCgBigram llb_cg_heap_pop(LlbCgHeap* h) {
  LlbCgBigram top = h->a[0];
  h->a[0] = h->a[--h->n];
  int i = 0;
  for (;;) {
    int l = 2 * i + 1, r = 2 * i + 2, s = i;
    if (l < h->n && llb_cg_bg_less(&h->a[l], &h->a[s])) s = l;
    if (r < h->n && llb_cg_bg_less(&h->a[r], &h->a[s])) s = r;
    if (s == i) break;
    LlbCgBigram tmp = h->a[i]; h->a[i] = h->a[s]; h->a[s] = tmp; i = s;
  }
  return top;
}

static inline void llb_cg_bpe_word(const LlbCgTokenizer* t, const char* w, int wn, LlbCgIVec* out) {
  int ns = 0, cap = wn + 2;
  LlbCgSym* sy = (LlbCgSym*)malloc((size_t)cap * sizeof(LlbCgSym));
  if (!sy) return;
  int off = 0;
  while (off < wn) {
    int cl = llb_cg_utf8_len((unsigned char)w[off]);
    if (off + cl > wn) cl = wn - off;
    sy[ns].text = w + off; sy[ns].n = cl;
    sy[ns].prev = ns - 1; sy[ns].next = (off + cl == wn) ? -1 : ns + 1;
    off += cl; ns++;
  }
  LlbCgHeap heap = {0};
  for (int i = 1; i < ns; i++) {
    int rk = llb_cg_bpe_rank(t, sy[i - 1].text, sy[i - 1].n, sy[i].text, sy[i].n);
    if (rk >= 0) { LlbCgBigram b = {i - 1, i, rk, sy[i - 1].text, sy[i - 1].n, sy[i].text, sy[i].n}; llb_cg_heap_push(&heap, b); }
  }
  while (heap.n) {
    LlbCgBigram b = llb_cg_heap_pop(&heap);
    LlbCgSym* L = &sy[b.left]; LlbCgSym* R = &sy[b.right];
    if (L->n == 0 || R->n == 0) continue;
    if (L->n != b.ln || memcmp(L->text, b.lp, (size_t)b.ln) != 0) continue;
    if (R->n != b.rn || memcmp(R->text, b.rp, (size_t)b.rn) != 0) continue;
    L->n += R->n; R->n = 0;
    L->next = R->next;
    if (R->next >= 0) sy[R->next].prev = b.left;
    if (L->prev >= 0) {
      LlbCgSym* A = &sy[L->prev];
      int rk = llb_cg_bpe_rank(t, A->text, A->n, L->text, L->n);
      if (rk >= 0) { LlbCgBigram nb = {L->prev, b.left, rk, A->text, A->n, L->text, L->n}; llb_cg_heap_push(&heap, nb); }
    }
    if (L->next >= 0) {
      LlbCgSym* C = &sy[L->next];
      int rk = llb_cg_bpe_rank(t, L->text, L->n, C->text, C->n);
      if (rk >= 0) { LlbCgBigram nb = {b.left, L->next, rk, L->text, L->n, C->text, C->n}; llb_cg_heap_push(&heap, nb); }
    }
  }
  for (int i = 0; i < ns; i++) {
    if (sy[i].n == 0) continue;
    int32_t id = llb_cg_tok_find(t, sy[i].text, sy[i].n);
    if (id >= 0) { llb_cg_iv_push(out, id); continue; }
    for (int j = 0; j < sy[i].n; j++) {
      int32_t bid = llb_cg_tok_find(t, sy[i].text + j, 1);
      if (bid >= 0) llb_cg_iv_push(out, bid);
    }
  }
  free(heap.a); free(sy);
}

static inline void llb_cg_bpe_fragment(const LlbCgTokenizer* t, const char* s, int n, int digit_max, LlbCgIVec* out) {
  if (n <= 0) return;
  uint32_t* cpts = (uint32_t*)malloc((size_t)(n + 1) * 4);
  int* lens = (int*)malloc((size_t)(n + 1) * 4);
  char* raw = (char*)malloc((size_t)n * 4 + 8);
  char* enc = (char*)malloc((size_t)n * 8 + 16);
  if (!cpts || !lens || !raw || !enc) { free(enc); free(raw); free(lens); free(cpts); return; }
  int ncp = llb_cg_cpts_from_utf8(s, n, cpts);
  int nw = llb_cg_split_pretok(cpts, ncp, lens, digit_max);
  int cp0 = 0;
  for (int wi = 0; wi < nw; wi++) {
    int cnt = lens[wi], rn = 0;
    for (int i = 0; i < cnt; i++) rn += llb_cg_cp_to_utf8(cpts[cp0 + i], raw + rn);
    cp0 += cnt;
    int en = 0;
    for (int i = 0; i < rn; i++) en += llb_cg_cp_to_utf8((uint32_t)t->b2cp[(unsigned char)raw[i]], enc + en);
    llb_cg_bpe_word(t, enc, en, out);
  }
  free(enc); free(raw); free(lens); free(cpts);
}

// SentencePiece-BPE encoder on a single space-escaped, newline-partitioned piece
// (ported from verified Gemma-4 implementation in host/llb_gemma4_fmt.h).
static inline void llb_cg_spm_bpe_word(const LlbCgTokenizer* t, const char* w, int wn, LlbCgIVec* out) {
  if (wn <= 0) return;
  int all_nl = 1;
  for (int i = 0; i < wn; i++) {
    if (w[i] != '\n') { all_nl = 0; break; }
  }
  if (all_nl) {
    int32_t id = llb_cg_tok_find(t, w, wn);
    if (id >= 0) { llb_cg_iv_push(out, id); return; }
  }
  int ns = 0, cap = wn + 2;
  LlbCgSym* sy = (LlbCgSym*)malloc((size_t)cap * sizeof(LlbCgSym));
  if (!sy) return;
  int off = 0;
  while (off < wn) {
    int cl = llb_cg_utf8_len((unsigned char)w[off]);
    if (off + cl > wn) cl = wn - off;
    sy[ns].text = w + off; sy[ns].n = cl;
    sy[ns].prev = ns - 1; sy[ns].next = (off + cl == wn) ? -1 : ns + 1;
    off += cl; ns++;
  }
  LlbCgHeap heap = {0};
  for (int i = 1; i < ns; i++) {
    int rk = llb_cg_bpe_rank(t, sy[i - 1].text, sy[i - 1].n, sy[i].text, sy[i].n);
    if (rk >= 0) {
      LlbCgBigram b = {i - 1, i, rk, sy[i - 1].text, sy[i - 1].n, sy[i].text, sy[i].n};
      llb_cg_heap_push(&heap, b);
    }
  }
  while (heap.n) {
    LlbCgBigram b = llb_cg_heap_pop(&heap);
    LlbCgSym* L = &sy[b.left]; LlbCgSym* R = &sy[b.right];
    if (L->n == 0 || R->n == 0 || L->next != b.right) continue;
    if (L->n != b.ln || memcmp(L->text, b.lp, (size_t)b.ln) != 0) continue;
    if (R->n != b.rn || memcmp(R->text, b.rp, (size_t)b.rn) != 0) continue;
    L->n += R->n; R->n = 0;
    L->next = R->next;
    if (R->next >= 0) sy[R->next].prev = b.left;
    if (L->prev >= 0) {
      LlbCgSym* A = &sy[L->prev];
      int rk = llb_cg_bpe_rank(t, A->text, A->n, L->text, L->n);
      if (rk >= 0) {
        LlbCgBigram nb = {L->prev, b.left, rk, A->text, A->n, L->text, L->n};
        llb_cg_heap_push(&heap, nb);
      }
    }
    if (L->next >= 0) {
      LlbCgSym* C = &sy[L->next];
      int rk = llb_cg_bpe_rank(t, L->text, L->n, C->text, C->n);
      if (rk >= 0) {
        LlbCgBigram nb = {b.left, L->next, rk, L->text, L->n, C->text, C->n};
        llb_cg_heap_push(&heap, nb);
      }
    }
  }
  for (int i = 0; i >= 0; i = sy[i].next) {
    if (sy[i].n == 0) continue;
    int32_t id = llb_cg_tok_find(t, sy[i].text, sy[i].n);
    if (id >= 0) { llb_cg_iv_push(out, id); continue; }
    for (int j = 0; j < sy[i].n; j++) {
      int32_t bid = t->byte_tok[(unsigned char)sy[i].text[j]];
      if (bid < 0) bid = llb_cg_tok_find(t, sy[i].text + j, 1);
      if (bid >= 0) llb_cg_iv_push(out, bid);
    }
  }
  free(heap.a); free(sy);
}

// SentencePiece-Unigram fallback when an SPM model ships token scores without BPE merges.
static inline void llb_cg_spm_unigram_word(const LlbCgTokenizer* t, const char* w, int wn, LlbCgIVec* out) {
  if (wn <= 0) return;
  float* best = (float*)malloc((size_t)(wn + 1) * sizeof(float));
  int*   prev = (int*)malloc((size_t)(wn + 1) * sizeof(int));
  int32_t* tid = (int32_t*)malloc((size_t)(wn + 1) * sizeof(int32_t));
  if (!best || !prev || !tid) { free(tid); free(prev); free(best); return; }
  for (int i = 0; i <= wn; i++) { best[i] = -1e30f; prev[i] = -1; tid[i] = -1; }
  best[0] = 0.0f;
  for (int i = 0; i < wn; i++) {
    if (best[i] <= -1e29f) continue;
    int max_l = wn - i;
    if (max_l > 64) max_l = 64;
    int matched_any = 0;
    for (int l = 1; l <= max_l; l++) {
      int32_t id = llb_cg_tok_find(t, w + i, l);
      if (id >= 0) {
        float sc = t->scores ? t->scores[id] : -(float)l;
        float cand = best[i] + sc;
        if (cand > best[i + l]) {
          best[i + l] = cand;
          prev[i + l] = i;
          tid[i + l] = id;
        }
        matched_any = 1;
      }
    }
    if (!matched_any) {
      int32_t bid = t->byte_tok[(unsigned char)w[i]];
      float cand = best[i] - 100.0f;
      if (cand > best[i + 1]) {
        best[i + 1] = cand;
        prev[i + 1] = i;
        tid[i + 1] = bid;
      }
    }
  }
  LlbCgIVec rev = {0};
  int cur = wn;
  while (cur > 0 && prev[cur] >= 0) {
    if (tid[cur] >= 0) llb_cg_iv_push(&rev, tid[cur]);
    cur = prev[cur];
  }
  for (int i = rev.n - 1; i >= 0; i--) llb_cg_iv_push(out, rev.a[i]);
  free(rev.a); free(tid); free(prev); free(best);
}

// Escape ' ' -> U+2581 (\xe2\x96\x81), split on [^\n]+|[\n]+, and encode via SPM-BPE or SPM-Unigram.
static inline void llb_cg_spm_fragment(const LlbCgTokenizer* t, const char* s, int n,
                                       int add_prefix_space, LlbCgIVec* out) {
  if (n <= 0) return;
  size_t n_sp = add_prefix_space ? 1u : 0u;
  for (int i = 0; i < n; i++) if (s[i] == ' ') n_sp++;
  size_t elen = (size_t)n + n_sp * 2u + (add_prefix_space ? 1u : 0u);
  char* esc = (char*)malloc(elen + 1u);
  if (!esc) return;
  size_t ep = 0u;
  if (add_prefix_space && s[0] != ' ') {
    esc[ep++] = (char)0xE2u; esc[ep++] = (char)0x96u; esc[ep++] = (char)0x81u;
  }
  for (int i = 0; i < n; i++) {
    if (s[i] == ' ') {
      esc[ep++] = (char)0xE2u; esc[ep++] = (char)0x96u; esc[ep++] = (char)0x81u;
    } else {
      esc[ep++] = s[i];
    }
  }
  esc[ep] = 0;
  size_t p = 0u;
  while (p < ep) {
    int is_nl = (esc[p] == '\n');
    size_t q = p + 1u;
    while (q < ep && ((esc[q] == '\n') == is_nl)) q++;
    if (t->n_merges > 0) llb_cg_spm_bpe_word(t, esc + p, (int)(q - p), out);
    else llb_cg_spm_unigram_word(t, esc + p, (int)(q - p), out);
    p = q;
  }
  free(esc);
}

static inline int llb_cg_tok_encode(const LlbCgMeta* meta, const char* text, int parse_special, int32_t* out, int out_cap) {
  const LlbCgTokenizer* t = &meta->tok;
  if (!t->loaded || !text || out_cap < 0) return 0;
  int digit_max = (!strcmp(meta->hp.tok_pre, "qwen2")) ? 1 : 3;
  LlbCgFVec frags = {0};
  LlbCgFrag f0 = {-1, text, 0, (int)strlen(text)};
  llb_cg_fv_push(&frags, f0);
  if (parse_special || t->is_spm) {
    for (int si = 0; si < t->n_special; si++) {
      int32_t sid = t->special[si];
      if (!parse_special && t->type[sid] == 3) continue; // skip CONTROL when !parse_special
      int slen = (int)t->len[sid];
      if (slen == 0) continue;
      const char* sp = (const char*)(t->buf + t->off[sid]);
      LlbCgFVec nxt = {0};
      for (int fi = 0; fi < frags.n; fi++) {
        LlbCgFrag fr = frags.a[fi];
        if (fr.tok >= 0) { llb_cg_fv_push(&nxt, fr); continue; }
        int start = fr.off, end = fr.off + fr.len, scan = start;
        while (scan <= end - slen) {
          int m = -1;
          for (int i = scan; i + slen <= end; i++) {
            if (fr.base[i] == sp[0] && memcmp(fr.base + i, sp, (size_t)slen) == 0) { m = i; break; }
          }
          if (m < 0) break;
          if (m > start) { LlbCgFrag fl = {-1, fr.base, start, m - start}; llb_cg_fv_push(&nxt, fl); }
          { LlbCgFrag fs = {sid, NULL, 0, slen}; llb_cg_fv_push(&nxt, fs); }
          start = m + slen;
          scan = start;
        }
        if (start < end) { LlbCgFrag fr2 = {-1, fr.base, start, end - start}; llb_cg_fv_push(&nxt, fr2); }
      }
      free(frags.a);
      frags = nxt;
    }
  }
  LlbCgIVec ids = {0};
  int saw_raw = 0;
  for (int i = 0; i < frags.n; i++) {
    if (frags.a[i].tok >= 0) { llb_cg_iv_push(&ids, frags.a[i].tok); continue; }
    if (frags.a[i].len > 0) {
      if (t->is_spm) {
        int add_sp = (t->add_space_prefix && !saw_raw) ? 1 : 0;
        llb_cg_spm_fragment(t, frags.a[i].base + frags.a[i].off, frags.a[i].len, add_sp, &ids);
      } else {
        llb_cg_bpe_fragment(t, frags.a[i].base + frags.a[i].off, frags.a[i].len, digit_max, &ids);
      }
      saw_raw = 1;
    }
  }
  free(frags.a);
  int n = ids.n;
  if (n > out_cap) { free(ids.a); return -1; } // Fail closed on prompt buffer overflow
  if (n > 0 && out) memcpy(out, ids.a, (size_t)n * sizeof(int32_t));
  free(ids.a);
  return n;
}

static inline int llb_cg_tok_piece(const LlbCgTokenizer* t, int32_t id, char* out, int out_cap) {
  if (!t->loaded || id < 0 || id >= t->n_vocab || out_cap <= 0) return 0;
  int len = (int)t->len[id];
  const char* s = (const char*)(t->buf + t->off[id]);
  uint8_t ty = t->type[id];
  if (ty == 6) {
    if (len == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>' &&
        isxdigit((unsigned char)s[3]) && isxdigit((unsigned char)s[4]) && out_cap >= 2) {
      char hx[3] = {s[3], s[4], 0};
      out[0] = (char)(unsigned char)strtol(hx, NULL, 16);
      out[1] = 0;
      return 1;
    }
    out[0] = 0;
    return 0;
  }
  if (ty == 3 || ty == 2 || ty == 4) {
    int n = len < out_cap - 1 ? len : out_cap - 1;
    memcpy(out, s, (size_t)n);
    out[n] = 0;
    return n;
  }
  if (ty != 1) { out[0] = 0; return 0; }
  if (t->is_spm) {
    int n = 0;
    for (int i = 0; i < len && n + 1 < out_cap; ) {
      if (i + 2 < len && (unsigned char)s[i] == 0xE2 && (unsigned char)s[i + 1] == 0x96 && (unsigned char)s[i + 2] == 0x81) {
        out[n++] = ' '; i += 3;
      } else { out[n++] = s[i++]; }
    }
    out[n] = 0;
    return n;
  }
  uint32_t stack_cps[256];
  uint32_t* cps = (len + 1 <= 256) ? stack_cps : (uint32_t*)malloc((size_t)(len + 1) * 4);
  if (!cps) { out[0] = 0; return 0; }
  int ncp = llb_cg_cpts_from_utf8(s, len, cps);
  int n = 0;
  for (int i = 0; i < ncp && n + 1 < out_cap; i++) {
    uint32_t cp = cps[i];
    if (cp < 512 && t->cp2b[cp] >= 0) out[n++] = (char)t->cp2b[cp];
  }
  out[n] = 0;
  if (cps != stack_cps) free(cps);
  return n;
}

static inline int llb_cg_tok_is_eog(const LlbCgTokenizer* t, int32_t id) {
  return (id == t->eos || (t->eot >= 0 && id == t->eot) || (t->has_eos_lit && id == t->eos_lit));
}

// ---- Universal GGUF Open / Lookup / Multi-Shard mmap / Free -----------------
static inline void llb_cg_free(LlbCgMeta* m) {
  if (!m) return;
  for (int i = 0; i < m->n_files && i < LLB_CG_MAX_FILES; i++) {
#if !defined(_WIN32)
    if (m->map_bases[i] && m->map_sizes[i] > 0u) {
      munmap(m->map_bases[i], m->map_sizes[i]);
    }
#endif
    if (m->fds[i] >= 0) close(m->fds[i]);
    free(m->paths[i]);
  }
  for (size_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
  free(m->tensors);
  free(m->t_ht);
  free(m->tok.buf); free(m->tok.off); free(m->tok.len); free(m->tok.type); free(m->tok.scores);
  free(m->tok.text_to_id); free(m->tok.special);
  free(m->tok.mbuf); free(m->tok.ml_off); free(m->tok.ml_len);
  free(m->tok.mr_off); free(m->tok.mr_len); free(m->tok.rank);
  memset(m, 0, sizeof(*m));
}

static inline void llb_gguf_free(LlbCgMeta* m) {
  llb_cg_free(m);
}

static inline const void* llb_gguf_tensor_ptr(const LlbCgMeta* m, const LlbCgTensor* t) {
  if (!m || !t) return NULL;
  if (t->data_base) return (const void*)t->data_base;
  uint32_t sidx = t->shard_idx;
  if (sidx >= (uint32_t)m->n_files || sidx >= (uint32_t)LLB_CG_MAX_FILES) return NULL;
  if (!m->map_bases[sidx]) return NULL;
  if (t->abs_off > m->file_sizes[sidx] || t->bytes > m->file_sizes[sidx] - t->abs_off) return NULL;
  return (const void*)(m->map_bases[sidx] + t->abs_off);
}

static inline int llb_gguf_read_tensor(const LlbCgMeta* m, const LlbCgTensor* t, void* dst) {
  if (!m || !t || !dst) return -1;
  const void* ptr = llb_gguf_tensor_ptr(m, t);
  if (ptr) {
    memcpy(dst, ptr, (size_t)t->bytes);
    return 0;
  }
  if (t->file_idx < 0 || t->file_idx >= m->n_files || m->fds[t->file_idx] < 0) return -1;
  return llb_cg_pread_exact(m->fds[t->file_idx], dst, (size_t)t->bytes, t->abs_off);
}

static inline const LlbCgTensor* llb_cg_find(const LlbCgMeta* m, const char* name) {
  if (!m->t_ht || !name) return NULL;
  uint32_t h = llb_cg_fnv1a(name, strlen(name)) & m->t_hmask;
  for (;;) {
    int32_t idx = m->t_ht[h];
    if (idx < 0) return NULL;
    if (!strcmp(m->tensors[idx].name, name)) return &m->tensors[idx];
    h = (h + 1) & m->t_hmask;
  }
}

// Matches `<arch>.<field>` strictly (rejecting nested `.vision.` / `.audio.` / `.mmproj.` keys)
static inline int llb_cg_arch_key(const char* k, const char* arch, const char* field) {
  const char* dot = strchr(k, '.');
  if (!dot || dot == k) return 0;
  if (strcmp(dot + 1, field) != 0) return 0;
  size_t plen = (size_t)(dot - k);
  if ((plen == 7 && memcmp(k, "general", 7) == 0) ||
      (plen == 9 && memcmp(k, "tokenizer", 9) == 0) ||
      (plen == 5 && memcmp(k, "split", 5) == 0)) return 0;
  if (arch && arch[0]) {
    size_t alen = strlen(arch);
    if (plen != alen || memcmp(k, arch, alen) != 0) return 0;
  }
  return 1;
}

// Auto-discover sibling shard path `-XXXXX-of-YYYYY.gguf` from primary shard path.
static inline int llb_cg_build_shard_path(const char* primary_path, int shard_1based, int total_shards,
                                          char* out, size_t out_cap) {
  if (!primary_path || !out || out_cap < 32u || shard_1based < 1 || total_shards < 2) return -1;
  const char* of_pos = strstr(primary_path, "-of-");
  if (!of_pos || of_pos - primary_path < 6) return -1;
  const char* dash = of_pos - 6;
  if (*dash != '-') return -1;
  for (int k = 1; k <= 5; k++) {
    if (!isdigit((unsigned char)dash[k])) return -1;
  }
  const char* ext = strstr(of_pos + 4, ".gguf");
  if (!ext) return -1;
  size_t prefix_len = (size_t)(dash - primary_path);
  int n = snprintf(out, out_cap, "%.*s-%05d-of-%05d%s",
                   (int)prefix_len, primary_path, shard_1based, total_shards, ext);
  return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

// Parse tensor directory of a secondary shard (fidx >= 1), mmap it, and append tensors to `m`.
static inline int llb_cg_load_secondary_shard(LlbCgMeta* m, int fidx, const char* path,
                                              char* err, size_t err_cap) {
  if (fidx < 1 || fidx >= LLB_CG_MAX_FILES) {
    snprintf(err, err_cap, "shard index %d exceeds LLB_CG_MAX_FILES (%d)", fidx, LLB_CG_MAX_FILES);
    return -1;
  }
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    snprintf(err, err_cap, "open shard %d (%s): %s", fidx + 1, path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 24) {
    close(fd);
    snprintf(err, err_cap, "stat shard %d (%s) failed or file < 24 bytes", fidx + 1, path);
    return -1;
  }
  uint64_t fsz = (uint64_t)st.st_size;
  m->fds[fidx] = fd;
  m->paths[fidx] = strdup(path);
  m->file_sizes[fidx] = fsz;
  if (fidx + 1 > m->n_files) m->n_files = fidx + 1;
#if !defined(_WIN32)
  void* mp = mmap(NULL, (size_t)fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (mp != MAP_FAILED) {
    m->map_bases[fidx] = (uint8_t*)mp;
    m->map_sizes[fidx] = (size_t)fsz;
  }
#endif
  uint8_t* rbuf = (uint8_t*)malloc(1u << 20);
  if (!rbuf) { snprintf(err, err_cap, "oom rbuf for shard %d", fidx + 1); return -1; }
  LlbCgRd r = {fd, 0, 0, rbuf, 0, 0};
  char magic[4] = {0};
  llb_cg_rd_get(&r, magic, 4);
  uint32_t ver = llb_cg_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    snprintf(err, err_cap, "invalid GGUF header in shard %d (%s)", fidx + 1, path);
    free(rbuf); return -1;
  }
  uint64_t nt = llb_cg_u64(&r);
  uint64_t nkv = llb_cg_u64(&r);
  if (nt > 1000000ull || nkv > 1000000ull) {
    snprintf(err, err_cap, "implausible counts in shard %d", fidx + 1);
    free(rbuf); return -1;
  }
  uint64_t alignment = 32;
  for (uint64_t i = 0; i < nkv && !r.bad; i++) {
    char* k = llb_cg_str(&r, 1, NULL);
    uint32_t vt = llb_cg_u32(&r);
    if (!k) break;
    if (!strcmp(k, "general.alignment")) {
      uint64_t a = llb_cg_read_u64(&r, vt);
      if (a == 0 || (a & (a - 1ull)) != 0 || a > (1ull << 20)) { r.bad = 1; free(k); break; }
      alignment = a;
    } else {
      llb_cg_skip(&r, vt);
    }
    free(k);
  }
  if (r.bad) {
    snprintf(err, err_cap, "corrupt KV table in shard %d (%s)", fidx + 1, path);
    free(rbuf); return -1;
  }
  size_t old_n = m->n_tensors;
  size_t new_n = old_n + (size_t)nt;
  if (nt > 0) {
    LlbCgTensor* grown = (LlbCgTensor*)realloc(m->tensors, new_n * sizeof(LlbCgTensor));
    if (!grown) { snprintf(err, err_cap, "oom growing tensors for shard %d", fidx + 1); free(rbuf); return -1; }
    memset(grown + old_n, 0, (size_t)nt * sizeof(LlbCgTensor));
    m->tensors = grown;
  }
  for (uint64_t i = 0; i < nt && !r.bad; i++) {
    LlbCgTensor* t = &m->tensors[old_n + (size_t)i];
    t->name = llb_cg_str(&r, 1, NULL);
    t->file_idx = fidx;
    t->shard_idx = (uint32_t)fidx;
    t->nd = llb_cg_u32(&r);
    if (t->nd == 0 || t->nd > 4) { r.bad = 1; break; }
    for (uint32_t d = 0; d < t->nd; d++) t->ne[d] = llb_cg_u64(&r);
    t->ty = llb_cg_u32(&r);
    t->abs_off = llb_cg_u64(&r);
    t->bytes = llb_cg_tensor_bytes(t->ty, t->nd, t->ne);
    if (!t->name || t->bytes == 0) { r.bad = 1; break; }
    m->n_tensors++;
  }
  uint64_t data_base = (llb_cg_pos(&r) + alignment - 1ull) & ~(alignment - 1ull);
  free(rbuf);
  if (r.bad) {
    snprintf(err, err_cap, "corrupt tensor table in shard %d (%s)", fidx + 1, path);
    return -1;
  }
  for (size_t i = old_n; i < m->n_tensors; i++) {
    if (m->tensors[i].abs_off > UINT64_MAX - data_base) {
      snprintf(err, err_cap, "tensor offset overflow in shard %d: %s", fidx + 1, m->tensors[i].name);
      return -1;
    }
    m->tensors[i].abs_off += data_base;
    if (m->tensors[i].abs_off > fsz || m->tensors[i].bytes > fsz - m->tensors[i].abs_off) {
      snprintf(err, err_cap, "truncated shard %d: tensor %s exceeds file size", fidx + 1, m->tensors[i].name);
      return -1;
    }
    if (m->map_bases[fidx]) {
      m->tensors[i].data_base = m->map_bases[fidx] + m->tensors[i].abs_off;
    }
  }
  return 0;
}

static inline int llb_cg_open(LlbCgMeta* m, const char* path, char* err, size_t err_cap) {
  memset(m, 0, sizeof(*m));
  for (int i = 0; i < LLB_CG_MAX_FILES; i++) m->fds[i] = -1;
  m->hp.rope_theta = 10000.0f;
  m->hp.rms_eps = 1e-5f;
  m->hp.post_norm_eps = 1e-8f;
  m->hp.logit_scale = 1.0f;
  m->hp.expert_weights_scale = 1.0f;
  m->hp.final_logit_softcapping = 0.0f;
  m->hp.attn_logit_softcapping = 0.0f;
  m->hp.split_count = 1;
  m->hp.euq_group_size = (int)LLB_EUQ_DEFAULT_GROUP_SIZE;
  m->hp.bos_token_id = -1;
  m->hp.eos_token_id = -1;
  m->hp.eot_token_id = -1;
  m->hp.pad_token_id = -1;

  int fd = open(path, O_RDONLY);
  if (fd < 0) { snprintf(err, err_cap, "open(%s): %s", path, strerror(errno)); return -1; }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 24) {
    close(fd); snprintf(err, err_cap, "stat(%s) failed or file < 24 bytes", path); return -1;
  }
  uint64_t file_size = (uint64_t)st.st_size;
  m->fds[0] = fd;
  m->paths[0] = strdup(path);
  m->file_sizes[0] = file_size;
  m->n_files = 1;
#if !defined(_WIN32)
  {
    void* mp0 = mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp0 != MAP_FAILED) {
      m->map_bases[0] = (uint8_t*)mp0;
      m->map_sizes[0] = (size_t)file_size;
    }
  }
#endif

  uint8_t* rbuf = (uint8_t*)malloc(1u << 20);
  if (!rbuf) { snprintf(err, err_cap, "oom rbuf"); llb_cg_free(m); return -1; }
  LlbCgRd r = {fd, 0, 0, rbuf, 0, 0};

  char magic[4] = {0};
  llb_cg_rd_get(&r, magic, 4);
  uint32_t ver = llb_cg_u32(&r);
  if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (ver != 2 && ver != 3)) {
    snprintf(err, err_cap, "invalid GGUF header");
    free(rbuf); llb_cg_free(m); return -1;
  }
  uint64_t n_tensors = llb_cg_u64(&r);
  uint64_t n_kv = llb_cg_u64(&r);
  if (n_tensors > 1000000ull || n_kv > 1000000ull) {
    snprintf(err, err_cap, "implausible GGUF counts (tensors=%llu kv=%llu)",
             (unsigned long long)n_tensors, (unsigned long long)n_kv);
    free(rbuf); llb_cg_free(m); return -1;
  }
  uint64_t alignment = 32;
  uint64_t tok_type_count = 0;
  int split_no = 0;
  int has_kv_per_layer = 0;

  for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
    char* k = llb_cg_str(&r, 1, NULL);
    uint32_t vt = llb_cg_u32(&r);
    if (!k) break;
    if (!strcmp(k, "general.architecture") && vt == 8) {
      char* v = llb_cg_str(&r, 1, NULL);
      if (v) { snprintf(m->hp.arch, sizeof m->hp.arch, "%s", v); free(v); }
    } else if (!strcmp(k, "general.name") && vt == 8) {
      char* v = llb_cg_str(&r, 1, NULL);
      if (v) { snprintf(m->hp.name, sizeof m->hp.name, "%s", v); free(v); }
    } else if (!strcmp(k, "general.alignment")) {
      uint64_t a = llb_cg_read_u64(&r, vt);
      if (a == 0 || (a & (a - 1ull)) != 0 || a > (1ull << 20)) {
        r.bad = 1; free(k); break;
      }
      alignment = a;
    } else if (!strcmp(k, "split.count")) {
      m->hp.split_count = (int)llb_cg_read_u64(&r, vt);
    } else if (!strcmp(k, "split.no")) {
      split_no = (int)llb_cg_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.model") && vt == 8) {
      char* v = llb_cg_str(&r, 1, NULL);
      if (v) { snprintf(m->hp.tok_model, sizeof m->hp.tok_model, "%s", v); free(v); }
    } else if (!strcmp(k, "tokenizer.ggml.pre") && vt == 8) {
      char* v = llb_cg_str(&r, 1, NULL);
      if (v) { snprintf(m->hp.tok_pre, sizeof m->hp.tok_pre, "%s", v); free(v); }
    } else if (!strcmp(k, "tokenizer.ggml.add_space_prefix")) {
      m->hp.add_space_prefix = llb_cg_read_u64(&r, vt) ? 1 : 0;
      m->hp.has_add_space_prefix = 1;
    } else if (llb_cg_arch_key(k, m->hp.arch, "block_count")) {
      m->hp.n_layer = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "context_length")) {
      m->hp.n_ctx = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "embedding_length")) {
      m->hp.n_embd = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "embedding_length_per_layer_input")) {
      m->hp.ple_dim = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "feed_forward_length")) {
      m->hp.n_ff = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.head_count")) {
      if (vt == 9) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t al = llb_cg_u64(&r);
        int mx = 0;
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          int v = (int)llb_cg_read_u64(&r, et);
          if (v > mx) mx = v;
        }
        m->hp.n_head = mx;
      } else {
        m->hp.n_head = (int)llb_cg_read_u64(&r, vt);
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.head_count_kv")) {
      if (vt == 9) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t al = llb_cg_u64(&r);
        int mx = 0;
        has_kv_per_layer = 1;
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          int v = (int)llb_cg_read_u64(&r, et);
          if (j < LLB_CG_MAX_LAYERS) m->hp.n_head_kv_per_layer[j] = v;
          if (v > mx) mx = v;
        }
        m->hp.n_head_kv = mx;
      } else {
        m->hp.n_head_kv = (int)llb_cg_read_u64(&r, vt);
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.key_length")) {
      m->hp.head_dim = (int)llb_cg_read_u64(&r, vt);
      m->hp.hd_full = m->hp.head_dim;
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.key_length_swa")) {
      m->hp.hd_swa = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.value_length")) {
      m->hp.value_head_dim = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.shared_kv_layers")) {
      m->hp.shared_kv_layers = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "hyper_connection.count")) {
      m->hp.hc_streams = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.indexer.top_k")) {
      m->hp.qsa_top_k = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.compress_ratios")) {
      if (vt == 9) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t al = llb_cg_u64(&r);
        int mx = 0;
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          int v = (int)llb_cg_read_u64(&r, et);
          if (v > mx) mx = v;
        }
        m->hp.qsa_compress_ratio = mx;
      } else {
        m->hp.qsa_compress_ratio = (int)llb_cg_read_u64(&r, vt);
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "loop.count")) {
      m->hp.loop_count = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "loop.start")) {
      m->hp.loop_start = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "loop.end")) {
      m->hp.loop_end = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "loop.gate_rank")) {
      m->hp.loop_gate_rank = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "shortconv.l_cache")) {
      if (llb_cg_read_u64(&r, vt) > 0ull) m->hp.has_shortconv4 = 1;
    } else if (llb_cg_arch_key(k, m->hp.arch, "attn_res.block_size")) {
      if (llb_cg_read_u64(&r, vt) > 0ull) m->hp.has_attn_res = 1;
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.relative_extent")) {
      m->hp.rel_bias_extent = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "rope.dimension_count")) {
      m->hp.rope_dim = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "rope.dimension_sections")) {
      if (vt == 9) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t al = llb_cg_u64(&r);
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          uint64_t v = llb_cg_read_u64(&r, et);
          if (j < 4u) m->hp.mrope_sections[j] = (int)v;
        }
      } else {
        llb_cg_skip(&r, vt);
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "full_attention_interval")) {
      m->hp.full_attention_interval = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "nextn_predict_layers")) {
      m->hp.nextn_predict_layers = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "ssm.conv_kernel")) {
      m->hp.ssm_conv_kernel = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "ssm.state_size")) {
      m->hp.ssm_state_size = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "ssm.group_count")) {
      m->hp.ssm_group_count = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "ssm.time_step_rank")) {
      m->hp.ssm_time_step_rank = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "ssm.inner_size")) {
      m->hp.ssm_inner_size = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.recurrent_layers")) {
      if (vt == 9) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t al = llb_cg_u64(&r);
        m->hp.has_recurrent_mask = 1;
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          uint64_t v = llb_cg_read_u64(&r, et);
          if (j < 256u) m->hp.recurrent_layer_mask[j] = v ? 1u : 0u;
        }
      } else {
        llb_cg_skip(&r, vt);
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "vocab_size")) {
      m->hp.n_vocab = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "expert_count")) {
      m->hp.n_experts = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "expert_used_count")) {
      m->hp.n_experts_used = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "expert_feed_forward_length")) {
      m->hp.expert_ffn_dim = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "expert_shared_feed_forward_length")) {
      m->hp.shared_expert_ffn_dim = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "expert_weights_scale")) {
      double sc = llb_cg_read_f64(&r, vt);
      if (isnan(sc) || isinf(sc) || sc < 0.0) {
        r.bad = 1; free(k); break;
      }
      if (sc > 0.0) {
        m->hp.expert_weights_scale = (float)sc;
        m->hp.has_expert_weights_scale = 1;
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "expert_gating_func")) {
      if (vt == 8) {
        char* v = llb_cg_str(&r, 1, NULL);
        if (v) {
          if (!strcmp(v, "softmax")) { m->hp.moe_gating_func = 0; m->hp.has_moe_gating_func = 1; }
          else if (!strcmp(v, "sigmoid")) { m->hp.moe_gating_func = 1; m->hp.has_moe_gating_func = 1; }
          else if (v[0] && strcmp(v, "none") != 0) { m->hp.unsupported_moe_gating_func = 99; }
          free(v);
        }
      } else {
        uint64_t gf = llb_cg_read_u64(&r, vt);
        if (gf == 1ull) { m->hp.moe_gating_func = 0; m->hp.has_moe_gating_func = 1; }
        else if (gf == 2ull) { m->hp.moe_gating_func = 1; m->hp.has_moe_gating_func = 1; }
        else if (gf != 0ull) { m->hp.unsupported_moe_gating_func = (int)(gf > 255ull ? 255ull : gf); }
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "expert_group_count")) {
      m->hp.expert_group_count = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "n_deepstack_layers")) {
      m->hp.n_deepstack_layers = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "rope.freq_base")) {
      m->hp.rope_theta = (float)llb_cg_read_f64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "rope.freq_base_swa")) {
      m->hp.rope_theta_swa = (float)llb_cg_read_f64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "rope.scaling.type") && vt == 8) {
      char* v = llb_cg_str(&r, 1, NULL);
      if (v) {
        if (v[0] && strcmp(v, "none") != 0) m->hp.has_rope_scaling = 1;
        free(v);
      }
    } else if (llb_cg_arch_key(k, m->hp.arch, "rope.scaling.factor")) {
      double f = llb_cg_read_f64(&r, vt);
      if (f > 0.0 && fabs(f - 1.0) > 1e-6) m->hp.has_rope_scaling = 1;
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.layer_norm_rms_epsilon")) {
      m->hp.rms_eps = (float)llb_cg_read_f64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "logit_scale")) {
      m->hp.logit_scale = (float)llb_cg_read_f64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "final_logit_softcapping")) {
      m->hp.final_logit_softcapping = (float)llb_cg_read_f64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.logit_softcapping")) {
      m->hp.attn_logit_softcapping = (float)llb_cg_read_f64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.sliding_window")) {
      m->hp.sliding_window = (int)llb_cg_read_u64(&r, vt);
    } else if (llb_cg_arch_key(k, m->hp.arch, "attention.sliding_window_pattern")) {
      if (vt == 9) {
        uint32_t et = llb_cg_u32(&r);
        uint64_t al = llb_cg_u64(&r);
        m->hp.has_swa_pattern = 1;
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          uint64_t v = llb_cg_read_u64(&r, et);
          if (j < LLB_CG_MAX_LAYERS) m->hp.is_swa[j] = v ? 1u : 0u;
        }
      } else {
        int pat = (int)llb_cg_read_u64(&r, vt);
        if (pat > 0) {
          m->hp.swa_pattern_int = pat;
          m->hp.has_swa_pattern = 1;
          for (int j = 0; j < LLB_CG_MAX_LAYERS; j++) m->hp.is_swa[j] = ((j + 1) % pat != 0) ? 1u : 0u;
        }
      }
    } else if (!strcmp(k, "tokenizer.ggml.bos_token_id")) {
      m->hp.bos_token_id = (int32_t)llb_cg_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.eos_token_id")) {
      m->hp.eos_token_id = (int32_t)llb_cg_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.eot_token_id")) {
      m->hp.eot_token_id = (int32_t)llb_cg_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.padding_token_id")) {
      m->hp.pad_token_id = (int32_t)llb_cg_read_u64(&r, vt);
    } else if (!strcmp(k, "tokenizer.ggml.add_bos_token")) {
      m->hp.add_bos_token = llb_cg_read_u64(&r, vt) ? 1 : 0;
      m->hp.has_add_bos = 1;
    } else if (!strcmp(k, "tokenizer.ggml.tokens") && vt == 9) {
      uint32_t et = llb_cg_u32(&r);
      uint64_t al = llb_cg_u64(&r);
      if (et == 8 && al > 0 && al <= 2000000ull) {
        m->tok.n_vocab = (int)al;
        m->tok.off = (uint32_t*)malloc((size_t)al * 4);
        m->tok.len = (uint16_t*)malloc((size_t)al * 2);
        size_t cap = (size_t)al * 12 + 4096, used = 0;
        m->tok.buf = (uint8_t*)malloc(cap);
        if (!m->tok.off || !m->tok.len || !m->tok.buf) { r.bad = 1; free(k); break; }
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          uint64_t sl = 0;
          char* sv = llb_cg_str(&r, 1, &sl);
          if (!sv) { r.bad = 1; break; }
          if (sl > 65535) sl = 65535;
          if (used + (size_t)sl + 1 > cap) {
            while (used + (size_t)sl + 1 > cap) cap *= 2;
            uint8_t* nb = (uint8_t*)realloc(m->tok.buf, cap);
            if (!nb) { free(sv); r.bad = 1; break; }
            m->tok.buf = nb;
          }
          m->tok.off[j] = (uint32_t)used; m->tok.len[j] = (uint16_t)sl;
          memcpy(m->tok.buf + used, sv, (size_t)sl);
          used += (size_t)sl;
          free(sv);
        }
      } else {
        for (uint64_t j = 0; j < al && !r.bad; j++) llb_cg_skip(&r, et);
      }
    } else if (!strcmp(k, "tokenizer.ggml.token_type") && vt == 9) {
      uint32_t et = llb_cg_u32(&r);
      uint64_t al = llb_cg_u64(&r);
      if (al > 2000000ull) { r.bad = 1; free(k); break; }
      tok_type_count = al;
      free(m->tok.type);
      m->tok.type = (uint8_t*)malloc((size_t)(al ? al : 1));
      if (!m->tok.type) { r.bad = 1; free(k); break; }
      for (uint64_t j = 0; j < al && !r.bad; j++) m->tok.type[j] = (uint8_t)llb_cg_read_u64(&r, et);
    } else if (!strcmp(k, "tokenizer.ggml.scores") && vt == 9) {
      uint32_t et = llb_cg_u32(&r);
      uint64_t al = llb_cg_u64(&r);
      if (al > 0 && al <= 2000000ull) {
        free(m->tok.scores);
        m->tok.scores = (float*)malloc((size_t)al * sizeof(float));
        if (!m->tok.scores) { r.bad = 1; free(k); break; }
        for (uint64_t j = 0; j < al && !r.bad; j++) m->tok.scores[j] = (float)llb_cg_read_f64(&r, et);
      } else {
        for (uint64_t j = 0; j < al && !r.bad; j++) llb_cg_skip(&r, et);
      }
    } else if (!strcmp(k, "tokenizer.ggml.merges") && vt == 9) {
      uint32_t et = llb_cg_u32(&r);
      uint64_t al = llb_cg_u64(&r);
      if (et == 8 && al > 0 && al <= 4000000ull) {
        m->tok.n_merges = (int)al;
        m->tok.ml_off = (uint32_t*)malloc((size_t)al * 4);
        m->tok.ml_len = (uint16_t*)malloc((size_t)al * 2);
        m->tok.mr_off = (uint32_t*)malloc((size_t)al * 4);
        m->tok.mr_len = (uint16_t*)malloc((size_t)al * 2);
        size_t cap = (size_t)al * 16 + 4096, used = 0;
        m->tok.mbuf = (uint8_t*)malloc(cap);
        if (!m->tok.ml_off || !m->tok.ml_len || !m->tok.mr_off || !m->tok.mr_len || !m->tok.mbuf) {
          r.bad = 1; free(k); break;
        }
        for (uint64_t j = 0; j < al && !r.bad; j++) {
          uint64_t sl = 0;
          char* sv = llb_cg_str(&r, 1, &sl);
          if (!sv) { r.bad = 1; break; }
          char* sp = (sl >= 3) ? (char*)memchr(sv + 1, ' ', (size_t)(sl - 1)) : (char*)memchr(sv, ' ', (size_t)sl);
          size_t l1 = sp ? (size_t)(sp - sv) : 0u;
          size_t l2 = sp ? (size_t)sl - l1 - 1u : 0u;
          if (used + l1 + l2 + 2 > cap) {
            while (used + l1 + l2 + 2 > cap) cap *= 2;
            uint8_t* nb = (uint8_t*)realloc(m->tok.mbuf, cap);
            if (!nb) { free(sv); r.bad = 1; break; }
            m->tok.mbuf = nb;
          }
          m->tok.ml_off[j] = (uint32_t)used; m->tok.ml_len[j] = (uint16_t)l1;
          if (l1) memcpy(m->tok.mbuf + used, sv, l1);
          used += l1;
          m->tok.mr_off[j] = (uint32_t)used; m->tok.mr_len[j] = (uint16_t)l2;
          if (l2) memcpy(m->tok.mbuf + used, sp + 1, l2);
          used += l2;
          free(sv);
        }
      } else {
        for (uint64_t j = 0; j < al && !r.bad; j++) llb_cg_skip(&r, et);
      }
    } else {
      llb_cg_skip(&r, vt);
    }
    free(k);
  }

  if (r.bad) { snprintf(err, err_cap, "corrupt GGUF KV table"); free(rbuf); llb_cg_free(m); return -1; }
  if (m->tok.type && m->tok.n_vocab > 0 && tok_type_count != (uint64_t)m->tok.n_vocab) {
    snprintf(err, err_cap, "tokenizer.ggml.token_type count (%llu) != tokens count (%d)",
             (unsigned long long)tok_type_count, m->tok.n_vocab);
    free(rbuf); llb_cg_free(m); return -1;
  }

  m->n_tensors = (size_t)n_tensors;
  m->tensors = (LlbCgTensor*)calloc(m->n_tensors ? m->n_tensors : 1, sizeof(LlbCgTensor));
  if (!m->tensors) { snprintf(err, err_cap, "oom tensors"); free(rbuf); llb_cg_free(m); return -1; }
  for (size_t i = 0; i < m->n_tensors && !r.bad; i++) {
    LlbCgTensor* t = &m->tensors[i];
    t->name = llb_cg_str(&r, 1, NULL);
    t->file_idx = 0;
    t->shard_idx = 0u;
    t->nd = llb_cg_u32(&r);
    if (t->nd == 0 || t->nd > 4) { r.bad = 1; break; }
    for (uint32_t d = 0; d < t->nd; d++) t->ne[d] = llb_cg_u64(&r);
    t->ty = llb_cg_u32(&r);
    t->abs_off = llb_cg_u64(&r);
    t->bytes = llb_cg_tensor_bytes(t->ty, t->nd, t->ne);
    if (!t->name || t->bytes == 0) { r.bad = 1; break; }
  }
  uint64_t data_base = (llb_cg_pos(&r) + alignment - 1ull) & ~(alignment - 1ull);
  free(rbuf);
  if (r.bad) { snprintf(err, err_cap, "corrupt GGUF tensor table (unsupported type, bad nd, or invalid shape)"); llb_cg_free(m); return -1; }

  for (size_t i = 0; i < m->n_tensors; i++) {
    if (m->tensors[i].abs_off > UINT64_MAX - data_base) {
      snprintf(err, err_cap, "tensor offset overflow: %s", m->tensors[i].name);
      llb_cg_free(m); return -1;
    }
    m->tensors[i].abs_off += data_base;
    if (m->tensors[i].abs_off > file_size || m->tensors[i].bytes > file_size - m->tensors[i].abs_off) {
      snprintf(err, err_cap, "truncated GGUF: tensor %s exceeds file size (%llu + %llu > %llu)",
               m->tensors[i].name, (unsigned long long)m->tensors[i].abs_off,
               (unsigned long long)m->tensors[i].bytes, (unsigned long long)file_size);
      llb_cg_free(m); return -1;
    }
    if (m->map_bases[0]) {
      m->tensors[i].data_base = m->map_bases[0] + m->tensors[i].abs_off;
    }
  }

  // Multi-shard auto-discovery (`-00001-of-0000N.gguf` -> `-00002-of-0000N.gguf` .. N)
  if (m->hp.split_count > 1) {
    if (m->hp.split_count > LLB_CG_MAX_FILES) {
      snprintf(err, err_cap, "multi-shard GGUF split.count=%d exceeds LLB_CG_MAX_FILES=%d",
               m->hp.split_count, LLB_CG_MAX_FILES);
      llb_cg_free(m); return -1;
    }
    int primary_1based = split_no + 1;
    int next_fidx = 1;
    for (int s = 1; s <= m->hp.split_count; s++) {
      if (s == primary_1based) continue;
      char spath[1024];
      if (llb_cg_build_shard_path(path, s, m->hp.split_count, spath, sizeof spath) != 0) {
        snprintf(err, err_cap, "cannot derive shard %d/%d filename from %s", s, m->hp.split_count, path);
        llb_cg_free(m); return -1;
      }
      if (llb_cg_load_secondary_shard(m, next_fidx, spath, err, err_cap) != 0) {
        llb_cg_free(m); return -1;
      }
      next_fidx++;
    }
  }

  // Build unified tensor lookup hash table across all shards
  uint32_t tbits = 1;
  while ((1u << tbits) < (uint32_t)(m->n_tensors * 2 + 8)) tbits++;
  m->t_hmask = (1u << tbits) - 1;
  m->t_ht = (int32_t*)malloc((size_t)(m->t_hmask + 1) * sizeof(int32_t));
  if (!m->t_ht) { snprintf(err, err_cap, "oom tensor hash"); llb_cg_free(m); return -1; }
  for (uint32_t i = 0; i <= m->t_hmask; i++) m->t_ht[i] = -1;
  for (size_t i = 0; i < m->n_tensors; i++) {
    uint32_t h = llb_cg_fnv1a(m->tensors[i].name, strlen(m->tensors[i].name)) & m->t_hmask;
    while (m->t_ht[h] >= 0) h = (h + 1) & m->t_hmask;
    m->t_ht[h] = (int32_t)i;
  }

  // Exclude MTP nextn_predict_layers (e.g. blk.40 / blk.64) from trunk layer count
  if (m->hp.nextn_predict_layers > 0 && m->hp.n_layer > m->hp.nextn_predict_layers) {
    m->hp.n_layer -= m->hp.nextn_predict_layers;
  }
  if (m->hp.n_layer <= 0 || m->hp.n_layer > LLB_CG_MAX_LAYERS) {
    snprintf(err, err_cap, "invalid block_count=%d (supported 1..%d)", m->hp.n_layer, LLB_CG_MAX_LAYERS);
    llb_cg_free(m); return -1;
  }
  // Populate GDN defaults & derived flags (qwen35 / qwen35moe / clef / qwen4exp)
  if (!strcmp(m->hp.arch, "qwen35") || !strcmp(m->hp.arch, "qwen35moe") || !strcmp(m->hp.arch, "clef")) {
    m->hp.gdn_out_gate_silu = 1;
    if (m->hp.full_attention_interval <= 0 && !m->hp.has_recurrent_mask) {
      m->hp.full_attention_interval = 4;
    }
  } else if (!strcmp(m->hp.arch, "qwen4exp")) {
    m->hp.gdn_out_gate_sigmoid = 1;
    m->hp.gdn_out_gate_silu = 0;
    if (m->hp.full_attention_interval <= 0 && !m->hp.has_recurrent_mask) {
      m->hp.full_attention_interval = 4;
    }
    if (llb_cg_find(m, "per_layer_token_embd.weight") != NULL) m->hp.has_nvme_ple = 1;
    if (m->hp.nextn_predict_layers > 0 ||
        llb_cg_find(m, "blk.40.ffn_gate_exps.weight") != NULL ||
        llb_cg_find(m, "blk.40.attn_q.weight") != NULL) {
      m->hp.has_mtp_blk40 = 1;
    }
  }
  if (m->hp.ssm_inner_size <= 0 && m->hp.ssm_time_step_rank > 0 && m->hp.ssm_state_size > 0) {
    m->hp.ssm_inner_size = m->hp.ssm_time_step_rank * m->hp.ssm_state_size;
  }
  if (llb_cg_is_gdn_model(&m->hp) && !m->hp.has_recurrent_mask) {
    int iv = (m->hp.full_attention_interval > 0) ? m->hp.full_attention_interval : 4;
    int lim = (m->hp.n_layer < 256) ? m->hp.n_layer : 256;
    for (int j = 0; j < lim; j++) {
      m->hp.recurrent_layer_mask[j] = (((j + 1) % iv) != 0) ? 1u : 0u;
    }
  }
  if (m->hp.n_experts > 0 && m->hp.expert_ffn_dim <= 0) {
    if (m->hp.n_ff > 0) {
      m->hp.expert_ffn_dim = m->hp.n_ff;
    } else {
      const LlbCgTensor* ge = llb_cg_find(m, "blk.0.ffn_gate_exps.weight");
      if (ge && ge->nd == 3 && ge->ne[1] > 0) {
        m->hp.expert_ffn_dim = (int)ge->ne[1];
      } else {
        const LlbCgTensor* gue = llb_cg_find(m, "blk.0.ffn_gate_up_exps.weight");
        if (gue && gue->nd == 3 && gue->ne[1] >= 2) m->hp.expert_ffn_dim = (int)(gue->ne[1] / 2ull);
      }
    }
  }
  if (m->hp.n_experts > 0 && m->hp.shared_expert_ffn_dim <= 0) {
    const LlbCgTensor* se = llb_cg_find(m, "blk.0.ffn_gate_shexp.weight");
    if (se && se->nd == 2 && se->ne[1] > 0) m->hp.shared_expert_ffn_dim = (int)se->ne[1];
  }
  if (m->hp.shared_expert_ffn_dim > 0 || llb_cg_find(m, "blk.0.ffn_gate_shexp.weight") != NULL) {
    m->hp.has_shared_expert = 1;
  }
  int eff_ff = (m->hp.n_experts > 0) ? m->hp.expert_ffn_dim : m->hp.n_ff;
  if (m->hp.n_embd <= 0 || eff_ff <= 0 || m->hp.n_head <= 0) {
    snprintf(err, err_cap, "missing/invalid hparams (D=%d FF=%d exp_FF=%d H=%d)",
             m->hp.n_embd, m->hp.n_ff, m->hp.expert_ffn_dim, m->hp.n_head);
    llb_cg_free(m); return -1;
  }
  if (m->hp.head_dim <= 0) m->hp.head_dim = m->hp.n_embd / m->hp.n_head;
  if (m->hp.hd_full <= 0) m->hp.hd_full = m->hp.head_dim;
  if (m->hp.value_head_dim <= 0) m->hp.value_head_dim = m->hp.head_dim;
  if (m->hp.n_head_kv <= 0) m->hp.n_head_kv = m->hp.n_head;
  if (m->hp.rope_dim <= 0 && strcmp(m->hp.arch, "inkling2_loop") != 0) m->hp.rope_dim = m->hp.head_dim;
  // Core-4 derived metadata (Gemma 4 / Inkling / universal)
  m->hp.logit_softcap = m->hp.final_logit_softcapping;
  m->hp.n_phys_layers = m->hp.n_layer;
  if (!strcmp(m->hp.arch, "gemma4")) {
    m->hp.attn_scale = 1.0f;
    if (has_kv_per_layer) {
      int min_glob = 0;
      for (int il = 0; il < m->hp.n_layer && il < LLB_CG_MAX_LAYERS; il++) {
        if (!m->hp.is_swa[il] && m->hp.n_head_kv_per_layer[il] > 0) {
          if (min_glob == 0 || m->hp.n_head_kv_per_layer[il] < min_glob) {
            min_glob = m->hp.n_head_kv_per_layer[il];
          }
        }
      }
      m->hp.n_kv_global = (min_glob > 0) ? min_glob : m->hp.n_head_kv;
    } else {
      m->hp.n_kv_global = m->hp.n_head_kv;
    }
    uint64_t keqv_mask = 0ull;
    int lim_mask = m->hp.n_layer < 64 ? m->hp.n_layer : 64;
    for (int il = 0; il < lim_mask; il++) {
      char kn[64], vn[64];
      snprintf(kn, sizeof kn, "blk.%d.attn_k.weight", il);
      snprintf(vn, sizeof vn, "blk.%d.attn_v.weight", il);
      if (llb_cg_find(m, kn) != NULL && llb_cg_find(m, vn) == NULL) {
        keqv_mask |= (1ull << il);
      }
    }
    m->hp.k_eq_v_global_mask = keqv_mask;
    if (llb_cg_find(m, "blk.0.ffn_gate.weight") != NULL &&
        (llb_cg_find(m, "blk.0.ffn_gate_up_exps.weight") != NULL ||
         llb_cg_find(m, "blk.0.ffn_gate_exps.weight") != NULL)) {
      m->hp.has_parallel_dense_moe = 1;
    }
    m->hp.n_logical_visits = m->hp.n_layer;
  } else if (!strcmp(m->hp.arch, "inkling2_loop")) {
    m->hp.attn_scale = (m->hp.head_dim > 0) ? (1.0f / sqrtf((float)m->hp.head_dim)) : 1.0f;
    if (m->hp.loop_count > 1 && m->hp.loop_end > m->hp.loop_start) {
      m->hp.n_logical_visits = m->hp.n_phys_layers +
          (m->hp.loop_count - 1) * (m->hp.loop_end - m->hp.loop_start);
    } else {
      m->hp.n_logical_visits = m->hp.n_phys_layers;
    }
    if (llb_cg_find(m, "blk.0.attn_k_conv.weight") != NULL) m->hp.has_shortconv4 = 1;
    if (llb_cg_find(m, "blk.0.ffn_res_query.weight") != NULL) m->hp.has_attn_res = 1;
  } else {
    m->hp.attn_scale = (m->hp.head_dim > 0) ? (1.0f / sqrtf((float)m->hp.head_dim)) : 1.0f;
    m->hp.n_logical_visits = m->hp.n_layer;
  }
  // Detect interleaved Q+gate projection (attn_q rows == 2 * n_head * head_dim)
  for (int il = 0; il < m->hp.n_layer; il++) {
    if (llb_cg_is_gdn_layer(&m->hp, il)) continue;
    char qn[64];
    snprintf(qn, sizeof qn, "blk.%d.attn_q.weight", il);
    const LlbCgTensor* tq = llb_cg_find(m, qn);
    if (tq && tq->nd >= 2 && m->hp.n_head > 0 && m->hp.head_dim > 0) {
      uint64_t expected_2q = 2ull * (uint64_t)m->hp.n_head * (uint64_t)m->hp.head_dim;
      if (tq->ne[1] == expected_2q) m->hp.attn_q_interleaved_gate = 1;
      break;
    }
  }
  if (m->hp.n_vocab <= 0) {
    const LlbCgTensor* te = llb_cg_find(m, "token_embd.weight");
    if (te && te->nd >= 2) m->hp.n_vocab = (int)te->ne[1];
  }
  if (m->hp.head_dim <= 0 || m->hp.n_vocab <= 0) {
    snprintf(err, err_cap, "invalid head_dim=%d or vocab_size=%d", m->hp.head_dim, m->hp.n_vocab);
    llb_cg_free(m); return -1;
  }
  if (!m->hp.has_add_bos) m->hp.add_bos_token = (m->hp.bos_token_id >= 0) ? 1 : 0;
  m->tok.is_spm = (!strcmp(m->hp.tok_model, "llama") ||
                   !strcmp(m->hp.tok_model, "gemma4") ||
                   !strcmp(m->hp.tok_model, "gemma") ||
                   !strcmp(m->hp.tok_model, "spm")) ? 1 : 0;
  m->tok.add_space_prefix = m->hp.has_add_space_prefix
      ? m->hp.add_space_prefix
      : ((!strcmp(m->hp.tok_model, "llama")) ? 1 : 0);
  m->tok.bos = m->hp.bos_token_id;
  m->tok.eos = m->hp.eos_token_id;
  m->tok.eot = m->hp.eot_token_id;
  m->tok.pad = m->hp.pad_token_id;
  m->tok.add_bos = m->hp.add_bos_token;
  if (m->tok.n_vocab > 0 && llb_cg_tok_finalize(&m->tok) != 0) {
    snprintf(err, err_cap, "oom tokenizer finalize");
    llb_cg_free(m); return -1;
  }
  return 0;
}

// ============================================================================
// Self-Contained `.eukc` v1 Cartridge Binary Reader & Streaming Writer
// Matches `quant/euq_cartridge.h` binary layout 1:1 (4096B header, "EUKC" magic
// 0x434B5545u, Castagnoli CRC32C, 256B tensor descriptors, 16 KiB arena start).
// ============================================================================

#define LLB_EUKC_MAGIC          0x434B5545u  // "EUKC" little-endian
#define LLB_EUKC_VERSION_MAJOR  1u
#define LLB_EUKC_VERSION_MINOR  0u
#define LLB_EUKC_HEADER_BYTES   4096u
#define LLB_EUKC_PAGE_ALIGN     16384ull
#define LLB_EUKC_TENSOR_ALIGN   256ull
#define LLB_EUKC_MAX_PLANES     6u
#define LLB_EUKC_MAX_TENSORS    (1u << 20)

#define LLB_EUKC_HFLAG_HAS_QUALITY_GATE (1u << 0)
#define LLB_EUKC_HFLAG_HAS_DATA_CRC     (1u << 1)
#define LLB_EUKC_TFLAG_HADAMARD         (1u << 0)
#define LLB_EUKC_TFLAG_WARP_SWIZZLE     (1u << 1)
#define LLB_EUKC_TFLAG_SPLIT_PLANE      (1u << 9)
#define LLB_EUKC_TFLAG_G128             (1u << 11)
#define LLB_EUKC_ABI_ALL                0x1Fu
#define LLB_EUKC_DOMAIN_LLM             1u
#define LLB_EUKC_VERDICT_TOLERANCE_PASS 2u
#define LLB_EUKC_VERDICT_REJECTED       3u

typedef struct {
  float    sqnr_db;
  float    cosine_sim;
  float    rms_rel_err;
  float    max_abs_err;
  float    effective_bpw;
  float    aux_metric;
  uint32_t quality_flags;
  uint32_t reserved;
} LlbEukcTensorQuality;

typedef struct {
  uint32_t verdict_class;
  uint32_t metric_mask;
  float    mean_sqnr_db;
  float    min_sqnr_db;
  float    mean_cosine;
  float    min_cosine;
  float    avg_effective_bpw;
  float    compression_ratio;
  float    min_accept_sqnr_db;
  float    min_accept_cosine;
  float    max_accept_kl;
  float    min_accept_psnr_db;
  float    min_accept_iou;
  float    kl_div_mean;
  float    kl_div_p99;
  float    top1_agree_pct;
  float    psnr_db;
  float    ssim;
  float    temporal_flicker_l1;
  float    dt_psnr_db;
  float    mask_iou;
  float    presence_gap;
  float    box_iou;
  float    pose_oks;
  float    obb_angle_deg;
  float    depth_abs_rel;
  float    reserved_f[6];
} LlbEukcCartridgeQuality;

typedef struct {
  char                 name[64];
  uint64_t             name_hash;
  uint64_t             byte_offset;
  uint64_t             byte_size;
  uint64_t             shape[4];
  uint32_t             plane_off[6];
  uint32_t             plane_size[6];
  uint32_t             fmt;
  uint32_t             flags;
  uint32_t             ndim;
  uint32_t             group_size;
  uint32_t             hadamard_blk;
  uint32_t             rht_seed;
  uint32_t             aux_param0;
  uint32_t             aux_param1;
  float                aux_f32;
  uint32_t             aux_param2;
  uint32_t             data_crc32c;
  uint32_t             abi_mask;
  uint32_t             reserved_d[2];
  LlbEukcTensorQuality quality;
} LlbEukcTensorDesc;

typedef struct {
  uint32_t                magic;
  uint16_t                version_major;
  uint16_t                version_minor;
  uint32_t                header_bytes;
  uint32_t                flags;
  uint32_t                domain;
  uint32_t                abi_mask;
  uint32_t                n_tensors;
  uint32_t                toc_crc32c;
  uint64_t                file_bytes;
  uint64_t                source_bytes;
  uint64_t                meta_offset;
  uint64_t                meta_bytes;
  uint64_t                toc_offset;
  uint64_t                toc_bytes;
  uint64_t                arena_offset;
  uint64_t                arena_bytes;
  uint8_t                 source_sha256[32];
  char                    arch[64];
  char                    profile[64];
  LlbEukcCartridgeQuality quality;
  uint8_t                 reserved[3708];
  uint32_t                header_crc32c;
} LlbEukcHeader;

#ifdef __cplusplus
static_assert(sizeof(LlbEukcTensorQuality) == 32, "LlbEukcTensorQuality must be 32 bytes");
static_assert(sizeof(LlbEukcCartridgeQuality) == 128, "LlbEukcCartridgeQuality must be 128 bytes");
static_assert(sizeof(LlbEukcTensorDesc) == 256, "LlbEukcTensorDesc must be 256 bytes");
static_assert(sizeof(LlbEukcHeader) == 4096, "LlbEukcHeader must be 4096 bytes");
static_assert(offsetof(LlbEukcHeader, header_crc32c) == 4092, "header_crc32c must sit at offset 4092");
#else
_Static_assert(sizeof(LlbEukcTensorQuality) == 32, "LlbEukcTensorQuality must be 32 bytes");
_Static_assert(sizeof(LlbEukcCartridgeQuality) == 128, "LlbEukcCartridgeQuality must be 128 bytes");
_Static_assert(sizeof(LlbEukcTensorDesc) == 256, "LlbEukcTensorDesc must be 256 bytes");
_Static_assert(sizeof(LlbEukcHeader) == 4096, "LlbEukcHeader must be 4096 bytes");
_Static_assert(offsetof(LlbEukcHeader, header_crc32c) == 4092, "header_crc32c must sit at offset 4092");
#endif

static inline uint64_t llb_eukc_fnv64(const char* s) {
  uint64_t h = 14695981039346656037ull;
  if (!s) return h;
  while (*s) {
    h ^= (uint8_t)(*s++);
    h *= 1099511628211ull;
  }
  return h;
}

// Castagnoli CRC32C (polynomial 0x82F63B78u, bit-exact with quant/euq_cartridge.h)
static inline uint32_t llb_eukc_crc32c(uint32_t crc, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  crc = ~crc;
  for (size_t i = 0; i < len; i++) {
    crc ^= p[i];
    for (int b = 0; b < 8; b++) {
      uint32_t mask = (crc & 1u) ? 0xFFFFFFFFu : 0u;
      crc = (crc >> 1) ^ (0x82F63B78u & mask);
    }
  }
  return ~crc;
}

static inline int llb_eukc_range_valid(uint64_t off, uint64_t len, uint64_t total) {
  return (off <= total && len <= total - off) ? 1 : 0;
}

static inline int llb_eukc_pwrite_exact(int fd, const void* src, size_t n, uint64_t off) {
  const uint8_t* p = (const uint8_t*)src;
  while (n > 0u) {
    ssize_t w = pwrite(fd, p, n, (off_t)off);
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      return -1;
    }
    p += (size_t)w;
    off += (uint64_t)w;
    n -= (size_t)w;
  }
  return 0;
}

static inline int llb_eukc_pwrite_zeros(int fd, uint64_t count, uint64_t off) {
  static const uint8_t z[4096] = {0};
  while (count > 0ull) {
    size_t chunk = (count > sizeof z) ? sizeof z : (size_t)count;
    if (llb_eukc_pwrite_exact(fd, z, chunk, off) != 0) return -1;
    off += (uint64_t)chunk;
    count -= (uint64_t)chunk;
  }
  return 0;
}

// Streaming O(1)-RAM `.eukc` v1 writer: reserves TOC slot capacity up front, writes
// tensor payloads directly into the 16 KiB-aligned arena, and seals TOC + Header CRC32C on finish.
typedef struct {
  int                fd;
  LlbEukcHeader      hdr;
  LlbEukcTensorDesc* toc;
  uint32_t           max_tensors;
  uint32_t           n_tensors;
  uint64_t           arena_cur;
} LlbEukcWriter;

static inline void llb_eukc_write_abort(LlbEukcWriter* w) {
  if (!w) return;
  if (w->fd >= 0) { close(w->fd); w->fd = -1; }
  free(w->toc);
  memset(w, 0, sizeof *w);
  w->fd = -1;
}

static inline int llb_eukc_write_open(
    LlbEukcWriter* w, const char* path, const char* arch, const char* profile,
    uint64_t source_bytes, uint32_t max_tensors, const char* meta_json,
    char* err, size_t err_cap) {
  if (!w || !path || !path[0]) {
    if (err && err_cap) snprintf(err, err_cap, "eukc write_open: invalid args");
    return -1;
  }
  memset(w, 0, sizeof *w);
  w->fd = -1;
  uint32_t cap = (max_tensors > 0u) ? max_tensors : 4096u;
  if (cap > LLB_EUKC_MAX_TENSORS) {
    if (err && err_cap) snprintf(err, err_cap, "eukc write_open: max_tensors %u exceeds limit", cap);
    return -1;
  }
  int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0644);
  if (fd < 0) {
    if (err && err_cap) snprintf(err, err_cap, "eukc open(%.160s): %.64s", path, strerror(errno));
    return -1;
  }
  w->toc = (LlbEukcTensorDesc*)calloc((size_t)cap, sizeof(LlbEukcTensorDesc));
  if (!w->toc) {
    close(fd);
    if (err && err_cap) snprintf(err, err_cap, "eukc write_open: oom toc");
    return -1;
  }
  w->fd = fd;
  w->max_tensors = cap;
  w->hdr.magic         = LLB_EUKC_MAGIC;
  w->hdr.version_major = LLB_EUKC_VERSION_MAJOR;
  w->hdr.version_minor = LLB_EUKC_VERSION_MINOR;
  w->hdr.header_bytes  = LLB_EUKC_HEADER_BYTES;
  w->hdr.flags         = LLB_EUKC_HFLAG_HAS_DATA_CRC;
  w->hdr.domain        = LLB_EUKC_DOMAIN_LLM;
  w->hdr.abi_mask      = LLB_EUKC_ABI_ALL;
  w->hdr.source_bytes  = source_bytes;
  w->hdr.quality.verdict_class = LLB_EUKC_VERDICT_TOLERANCE_PASS;
  if (arch) snprintf(w->hdr.arch, sizeof w->hdr.arch, "%s", arch);
  if (profile) snprintf(w->hdr.profile, sizeof w->hdr.profile, "%s", profile);

  uint64_t pos = LLB_EUKC_HEADER_BYTES;
  size_t mlen = meta_json ? strlen(meta_json) : 0u;
  if (mlen > 0u) {
    w->hdr.meta_offset = pos;
    w->hdr.meta_bytes  = (uint64_t)mlen;
    if (llb_eukc_pwrite_exact(fd, meta_json, mlen, pos) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "eukc write meta failed");
      llb_eukc_write_abort(w);
      return -1;
    }
    pos += (uint64_t)mlen;
  }
  uint64_t toc_off = llb_euq_align_up(pos, LLB_EUKC_TENSOR_ALIGN);
  uint64_t toc_reserved = (uint64_t)cap * (uint64_t)sizeof(LlbEukcTensorDesc);
  uint64_t arena_off = llb_euq_align_up(toc_off + toc_reserved, LLB_EUKC_PAGE_ALIGN);
  if (toc_off == UINT64_MAX || arena_off == UINT64_MAX) {
    if (err && err_cap) snprintf(err, err_cap, "eukc header layout overflow");
    llb_eukc_write_abort(w);
    return -1;
  }
  w->hdr.toc_offset   = toc_off;
  w->hdr.arena_offset = arena_off;
  w->arena_cur        = 0ull;
  // Zero-fill header + reserved TOC + alignment gap so the file is deterministic even before finish
  if (llb_eukc_pwrite_zeros(fd, LLB_EUKC_HEADER_BYTES, 0ull) != 0 ||
      llb_eukc_pwrite_zeros(fd, arena_off - (mlen ? (LLB_EUKC_HEADER_BYTES + (uint64_t)mlen) : LLB_EUKC_HEADER_BYTES),
                            mlen ? (LLB_EUKC_HEADER_BYTES + (uint64_t)mlen) : LLB_EUKC_HEADER_BYTES) != 0) {
    if (err && err_cap) snprintf(err, err_cap, "eukc zero-init failed");
    llb_eukc_write_abort(w);
    return -1;
  }
  return 0;
}

static inline int llb_eukc_write_add_tensor(
    LlbEukcWriter* w, const char* name, uint32_t euq_ty, uint32_t flags,
    uint32_t ndim, const uint64_t shape[4], uint32_t group_size,
    uint32_t hadamard_blk, uint32_t rht_seed,
    const void* const planes[LLB_EUKC_MAX_PLANES],
    const uint64_t plane_sizes[LLB_EUKC_MAX_PLANES],
    char* err, size_t err_cap) {
  if (!w || w->fd < 0 || !name || !name[0] || ndim == 0u || ndim > 4u) {
    if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: invalid args");
    return -1;
  }
  if (strlen(name) >= sizeof(w->toc[0].name)) {
    if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: name too long (%.60s)", name);
    return -1;
  }
  if (w->n_tensors >= w->max_tensors) {
    if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: exceeded max_tensors=%u", w->max_tensors);
    return -1;
  }
  LlbEukcTensorDesc d;
  memset(&d, 0, sizeof d);
  snprintf(d.name, sizeof d.name, "%s", name);
  d.name_hash = llb_eukc_fnv64(d.name);
  if (llb_ggml_is_euq(euq_ty)) {
    uint32_t cb = 0u;
    d.fmt = llb_euq_ty_to_eukc_fmt(euq_ty, &cb);
    d.aux_param0 = cb;
  } else {
    d.fmt = euq_ty;
  }
  d.flags        = flags;
  d.ndim         = ndim;
  d.group_size   = group_size ? group_size : LLB_EUQ_DEFAULT_GROUP_SIZE;
  if (d.group_size == 128u) d.flags |= LLB_EUKC_TFLAG_G128;
  d.hadamard_blk = hadamard_blk;
  d.rht_seed     = rht_seed ? rht_seed : LLB_EUQ_RHT_SEED;
  d.abi_mask     = LLB_EUKC_ABI_ALL;
  for (uint32_t i = 0u; i < 4u; i++) d.shape[i] = shape ? shape[i] : 0ull;

  uint64_t base_off = llb_euq_align_up(w->arena_cur, LLB_EUKC_TENSOR_ALIGN);
  if (base_off == UINT64_MAX) {
    if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: arena offset overflow");
    return -1;
  }
  if (base_off > w->arena_cur) {
    if (llb_eukc_pwrite_zeros(w->fd, base_off - w->arena_cur, w->hdr.arena_offset + w->arena_cur) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: pad write failed");
      return -1;
    }
  }
  d.byte_offset = base_off;

  uint64_t cur = 0ull;
  uint32_t crc = 0u;
  static const uint8_t zpad[256] = {0};
  for (uint32_t p = 0u; p < LLB_EUKC_MAX_PLANES; p++) {
    uint64_t psz = (planes && plane_sizes && planes[p]) ? plane_sizes[p] : 0ull;
    if (psz == 0ull) continue;
    uint64_t poff = llb_euq_align_up(cur, LLB_EUKC_TENSOR_ALIGN);
    if (poff == UINT64_MAX || poff > UINT32_MAX || psz > UINT32_MAX || poff + psz > UINT32_MAX) {
      if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: plane %u exceeds 32-bit relative offset", p);
      return -1;
    }
    if (poff > cur) {
      size_t gap = (size_t)(poff - cur);
      if (llb_eukc_pwrite_exact(w->fd, zpad, gap, w->hdr.arena_offset + base_off + cur) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: plane gap write failed");
        return -1;
      }
      crc = llb_eukc_crc32c(crc, zpad, gap);
      cur = poff;
    }
    d.plane_off[p]  = (uint32_t)cur;
    d.plane_size[p] = (uint32_t)psz;
    if (llb_eukc_pwrite_exact(w->fd, planes[p], (size_t)psz, w->hdr.arena_offset + base_off + cur) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: plane %u write failed", p);
      return -1;
    }
    crc = llb_eukc_crc32c(crc, planes[p], (size_t)psz);
    cur += psz;
  }
  uint64_t total = llb_euq_align_up(cur, LLB_EUKC_TENSOR_ALIGN);
  if (total == UINT64_MAX) {
    if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: total size overflow");
    return -1;
  }
  if (total > cur) {
    size_t tail = (size_t)(total - cur);
    if (llb_eukc_pwrite_exact(w->fd, zpad, tail, w->hdr.arena_offset + base_off + cur) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "eukc add_tensor: tail pad write failed");
      return -1;
    }
    crc = llb_eukc_crc32c(crc, zpad, tail);
  }
  d.byte_size   = total;
  d.data_crc32c = crc;
  w->toc[w->n_tensors++] = d;
  w->arena_cur = base_off + total;
  return 0;
}

static inline int llb_eukc_write_finish(LlbEukcWriter* w, char* err, size_t err_cap) {
  if (!w || w->fd < 0) {
    if (err && err_cap) snprintf(err, err_cap, "eukc write_finish: writer not open");
    return -1;
  }
  w->hdr.n_tensors   = w->n_tensors;
  w->hdr.toc_bytes   = (uint64_t)w->n_tensors * (uint64_t)sizeof(LlbEukcTensorDesc);
  w->hdr.arena_bytes = llb_euq_align_up(w->arena_cur, LLB_EUKC_TENSOR_ALIGN);
  if (w->hdr.arena_bytes == UINT64_MAX || w->hdr.arena_offset > UINT64_MAX - w->hdr.arena_bytes) {
    if (err && err_cap) snprintf(err, err_cap, "eukc write_finish: file size overflow");
    llb_eukc_write_abort(w);
    return -1;
  }
  if (w->hdr.arena_bytes > w->arena_cur) {
    if (llb_eukc_pwrite_zeros(w->fd, w->hdr.arena_bytes - w->arena_cur,
                              w->hdr.arena_offset + w->arena_cur) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "eukc write_finish: arena tail pad failed");
      llb_eukc_write_abort(w);
      return -1;
    }
  }
  w->hdr.file_bytes = w->hdr.arena_offset + w->hdr.arena_bytes;
  if (w->hdr.source_bytes > 0ull && w->hdr.file_bytes > 0ull) {
    w->hdr.quality.compression_ratio =
        (float)((double)w->hdr.source_bytes / (double)w->hdr.file_bytes);
  }
  if (w->hdr.toc_bytes > 0ull) {
    w->hdr.toc_crc32c = llb_eukc_crc32c(0u, w->toc, (size_t)w->hdr.toc_bytes);
    if (llb_eukc_pwrite_exact(w->fd, w->toc, (size_t)w->hdr.toc_bytes, w->hdr.toc_offset) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "eukc write_finish: TOC write failed");
      llb_eukc_write_abort(w);
      return -1;
    }
  } else {
    w->hdr.toc_crc32c = llb_eukc_crc32c(0u, "", 0u);
  }
  w->hdr.header_crc32c = llb_eukc_crc32c(0u, &w->hdr, offsetof(LlbEukcHeader, header_crc32c));
  if (llb_eukc_pwrite_exact(w->fd, &w->hdr, sizeof(w->hdr), 0ull) != 0) {
    if (err && err_cap) snprintf(err, err_cap, "eukc write_finish: header write failed");
    llb_eukc_write_abort(w);
    return -1;
  }
  int rc = close(w->fd);
  w->fd = -1;
  free(w->toc);
  w->toc = NULL;
  if (rc != 0) {
    if (err && err_cap) snprintf(err, err_cap, "eukc write_finish: close failed");
    return -1;
  }
  return 0;
}

// Zero-copy `mmap` `.eukc` v1 reader with Castagnoli CRC32C verification & O(1) lookup.
typedef struct {
  int                      fd;
  uint8_t*                 map_base;
  size_t                   map_size;
  int                      is_mmap;
  LlbEukcHeader            hdr;
  const LlbEukcTensorDesc* toc;
  const char*              meta_json;
  int32_t*                 ht_slots;
  uint32_t                 ht_cap;
} LlbEukcFile;

static inline void llb_eukc_close(LlbEukcFile* f) {
  if (!f) return;
  free(f->ht_slots);
  f->ht_slots = NULL;
  f->ht_cap = 0u;
  if (f->map_base) {
#if !defined(_WIN32)
    if (f->is_mmap) munmap(f->map_base, f->map_size);
    else free(f->map_base);
#else
    free(f->map_base);
#endif
    f->map_base = NULL;
  }
  if (f->fd >= 0) { close(f->fd); f->fd = -1; }
  memset(&f->hdr, 0, sizeof f->hdr);
  f->toc = NULL;
  f->meta_json = NULL;
  f->map_size = 0u;
  f->is_mmap = 0;
}

static inline const void* llb_eukc_tensor_data(const LlbEukcFile* f, const LlbEukcTensorDesc* d) {
  if (!f || !d || !f->map_base) return NULL;
  uint64_t abs_off = f->hdr.arena_offset + d->byte_offset;
  if (!llb_eukc_range_valid(abs_off, d->byte_size, (uint64_t)f->map_size)) return NULL;
  return f->map_base + abs_off;
}

static inline const void* llb_eukc_tensor_plane(const LlbEukcFile* f, const LlbEukcTensorDesc* d, uint32_t plane_idx) {
  if (!f || !d || !f->map_base || plane_idx >= LLB_EUKC_MAX_PLANES) return NULL;
  if (d->plane_size[plane_idx] == 0u) return NULL;
  if (!llb_eukc_range_valid((uint64_t)d->plane_off[plane_idx], (uint64_t)d->plane_size[plane_idx], d->byte_size)) {
    return NULL;
  }
  uint64_t abs_off = f->hdr.arena_offset + d->byte_offset + (uint64_t)d->plane_off[plane_idx];
  if (!llb_eukc_range_valid(abs_off, (uint64_t)d->plane_size[plane_idx], (uint64_t)f->map_size)) return NULL;
  return f->map_base + abs_off;
}

static inline const LlbEukcTensorDesc* llb_eukc_find(const LlbEukcFile* f, const char* name) {
  if (!f || !name || !f->toc || !f->ht_slots || f->ht_cap == 0u) return NULL;
  uint64_t h = llb_eukc_fnv64(name);
  uint32_t mask = f->ht_cap - 1u;
  uint32_t slot = (uint32_t)h & mask;
  for (uint32_t probes = 0u; probes < f->ht_cap; probes++) {
    int32_t idx = f->ht_slots[slot];
    if (idx < 0) return NULL;
    const LlbEukcTensorDesc* d = &f->toc[idx];
    if (d->name_hash == h && strncmp(d->name, name, sizeof d->name) == 0) return d;
    slot = (slot + 1u) & mask;
  }
  return NULL;
}

static inline int llb_eukc_open(LlbEukcFile* f, const char* path, int verify_data_crc,
                                char* err, size_t err_cap) {
  if (!f || !path || !path[0]) {
    if (err && err_cap) snprintf(err, err_cap, "eukc open: invalid args");
    return -1;
  }
  memset(f, 0, sizeof *f);
  f->fd = -1;
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    if (err && err_cap) snprintf(err, err_cap, "eukc open(%.160s): %.64s", path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(LlbEukcHeader)) {
    close(fd);
    if (err && err_cap) snprintf(err, err_cap, "eukc file too small");
    return -1;
  }
  size_t fsz = (size_t)st.st_size;
#if !defined(_WIN32)
  void* base = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (base == MAP_FAILED) {
    close(fd);
    if (err && err_cap) snprintf(err, err_cap, "eukc mmap failed: %.64s", strerror(errno));
    return -1;
  }
  f->fd = fd;
  f->map_base = (uint8_t*)base;
  f->map_size = fsz;
  f->is_mmap = 1;
#else
  uint8_t* base = (uint8_t*)malloc(fsz);
  if (!base || llb_cg_pread_exact(fd, base, fsz, 0ull) != 0) {
    free(base); close(fd);
    if (err && err_cap) snprintf(err, err_cap, "eukc read failed");
    return -1;
  }
  close(fd);
  f->map_base = base;
  f->map_size = fsz;
  f->is_mmap = 0;
#endif

  memcpy(&f->hdr, f->map_base, sizeof(LlbEukcHeader));
  if (f->hdr.magic != LLB_EUKC_MAGIC ||
      f->hdr.version_major != LLB_EUKC_VERSION_MAJOR ||
      f->hdr.header_bytes != LLB_EUKC_HEADER_BYTES) {
    if (err && err_cap) snprintf(err, err_cap, "eukc invalid magic/version (0x%08x v%u.%u)",
                                 f->hdr.magic, (unsigned)f->hdr.version_major, (unsigned)f->hdr.version_minor);
    llb_eukc_close(f);
    return -1;
  }
  uint32_t hcrc = llb_eukc_crc32c(0u, f->map_base, offsetof(LlbEukcHeader, header_crc32c));
  if (hcrc != f->hdr.header_crc32c) {
    if (err && err_cap) snprintf(err, err_cap, "eukc header CRC32C mismatch");
    llb_eukc_close(f);
    return -1;
  }
  if (f->hdr.file_bytes != (uint64_t)fsz || f->hdr.n_tensors > LLB_EUKC_MAX_TENSORS) {
    if (err && err_cap) snprintf(err, err_cap, "eukc size/count mismatch");
    llb_eukc_close(f);
    return -1;
  }
  if (f->hdr.quality.verdict_class == LLB_EUKC_VERDICT_REJECTED) {
    if (err && err_cap) snprintf(err, err_cap, "eukc cartridge marked REJECTED");
    llb_eukc_close(f);
    return -1;
  }
  uint64_t expected_toc = (uint64_t)f->hdr.n_tensors * (uint64_t)sizeof(LlbEukcTensorDesc);
  if (f->hdr.toc_bytes != expected_toc ||
      (f->hdr.toc_offset % LLB_EUKC_TENSOR_ALIGN) != 0ull ||
      !llb_eukc_range_valid(f->hdr.toc_offset, f->hdr.toc_bytes, (uint64_t)fsz)) {
    if (err && err_cap) snprintf(err, err_cap, "eukc invalid TOC range");
    llb_eukc_close(f);
    return -1;
  }
  if (f->hdr.meta_bytes > 0ull) {
    if (!llb_eukc_range_valid(f->hdr.meta_offset, f->hdr.meta_bytes, (uint64_t)fsz)) {
      if (err && err_cap) snprintf(err, err_cap, "eukc invalid metadata range");
      llb_eukc_close(f);
      return -1;
    }
    f->meta_json = (const char*)(f->map_base + f->hdr.meta_offset);
  }
  if ((f->hdr.arena_offset % LLB_EUKC_PAGE_ALIGN) != 0ull ||
      !llb_eukc_range_valid(f->hdr.arena_offset, f->hdr.arena_bytes, (uint64_t)fsz)) {
    if (err && err_cap) snprintf(err, err_cap, "eukc invalid/unaligned 16 KiB arena");
    llb_eukc_close(f);
    return -1;
  }
  f->toc = (const LlbEukcTensorDesc*)(f->map_base + f->hdr.toc_offset);
  uint32_t tcrc = llb_eukc_crc32c(0u, f->toc, (size_t)f->hdr.toc_bytes);
  if (tcrc != f->hdr.toc_crc32c) {
    if (err && err_cap) snprintf(err, err_cap, "eukc TOC CRC32C mismatch");
    llb_eukc_close(f);
    return -1;
  }

  uint32_t cap = 16u;
  uint64_t min_cap = (uint64_t)f->hdr.n_tensors * 2ull + 8ull;
  while ((uint64_t)cap < min_cap && cap < (1u << 22)) cap <<= 1u;
  f->ht_slots = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
  if (!f->ht_slots) {
    if (err && err_cap) snprintf(err, err_cap, "eukc oom hash table");
    llb_eukc_close(f);
    return -1;
  }
  for (uint32_t i = 0u; i < cap; i++) f->ht_slots[i] = -1;
  f->ht_cap = cap;
  uint32_t mask = cap - 1u;

  for (uint32_t i = 0u; i < f->hdr.n_tensors; i++) {
    const LlbEukcTensorDesc* d = &f->toc[i];
    if (d->name[sizeof(d->name) - 1u] != '\0' || d->name[0] == '\0' ||
        d->name_hash != llb_eukc_fnv64(d->name) ||
        d->ndim == 0u || d->ndim > 4u ||
        (d->byte_offset % LLB_EUKC_TENSOR_ALIGN) != 0ull ||
        !llb_eukc_range_valid(d->byte_offset, d->byte_size, f->hdr.arena_bytes)) {
      if (err && err_cap) snprintf(err, err_cap, "eukc invalid tensor %u descriptor", i);
      llb_eukc_close(f);
      return -1;
    }
    for (uint32_t p = 0u; p < LLB_EUKC_MAX_PLANES; p++) {
      if (d->plane_size[p] > 0u) {
        if ((d->plane_off[p] % 16u) != 0u ||
            !llb_eukc_range_valid((uint64_t)d->plane_off[p], (uint64_t)d->plane_size[p], d->byte_size)) {
          if (err && err_cap) snprintf(err, err_cap, "eukc invalid tensor %u plane %u", i, p);
          llb_eukc_close(f);
          return -1;
        }
      }
    }
    if (verify_data_crc && (f->hdr.flags & LLB_EUKC_HFLAG_HAS_DATA_CRC)) {
      const void* data = llb_eukc_tensor_data(f, d);
      if (!data || llb_eukc_crc32c(0u, data, (size_t)d->byte_size) != d->data_crc32c) {
        if (err && err_cap) snprintf(err, err_cap, "eukc tensor %u (%s) payload CRC32C mismatch", i, d->name);
        llb_eukc_close(f);
        return -1;
      }
    }
    uint32_t slot = (uint32_t)d->name_hash & mask;
    for (;;) {
      int32_t cur = f->ht_slots[slot];
      if (cur < 0) { f->ht_slots[slot] = (int32_t)i; break; }
      if (f->toc[cur].name_hash == d->name_hash &&
          strncmp(f->toc[cur].name, d->name, sizeof d->name) == 0) {
        if (err && err_cap) snprintf(err, err_cap, "eukc duplicate tensor '%s'", d->name);
        llb_eukc_close(f);
        return -1;
      }
      slot = (slot + 1u) & mask;
    }
  }
  return 0;
}

#endif // LLB_COMMON_GGUF_H
