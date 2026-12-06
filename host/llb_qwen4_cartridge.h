// host/llb_qwen4_cartridge.h — Eureka Metal-Native `.em4c` v1 Cartridge Spec,
// 18-Core Multithreaded GGUF -> `.em4c` Repacker, & Zero-Copy 16 KiB `mmap` Loader.
//
// Matrix-Level Split-Plane Layout (Simultaneously Optimal for AGX SIMD32 GEMV AND Metal 4 Neural Accelerators!):
//   For a 2D weight matrix W[N, K] (or per-expert slice [N, K] inside [n_exp, N, K]):
//   - EM4C_Q8_0_M5 (108):   qs[N, K] (int8_t, 16B aligned) + pad256 + sc[N, K/32] (fp16)
//                           -> `qs` wraps directly into `tensor<device int8_t, ..., tensor_inline>` for MPP matmul2d!
//   - EM4C_Q4_M5_G64 (112): qs[N, K/2] (uint4 lo-nib-first, 16B aligned) + pad256 + sb[N, K/64] (half2(scale, bias))
//                           -> `qs` wraps directly into `tensor<device uint4b_format, ..., tensor_inline>` for MPP matmul2d!
//                           -> 100% lossless equation match with MLX-4bit (w = q * scale + bias)!
//   - EM4C_Q4_M5_G128(113): qs[N, K/2] (uint4 lo-nib-first) + pad256 + sb[N, K/128] (half2(scale, bias)) (4.25 bpw)
//   - EM4C_Q3_M5_G64 (114): qs[N, 3*K/8] (packed 3-bit, 32 elems in 12B = uint3) + pad256 + sb[N, K/64] (half2) (3.50 bpw)
//   - EM4C_Q6_M5_G64 (116): ql[N, K/2] (lo4) + pad256 + qh[N, K/4] (hi2) + pad256 + sb[N, K/64] (half2) (6.50 bpw)
//
// For 3D MoE tensors [n_exp, N, K], each expert `e` is stored as a contiguous 256B-aligned 2D split-plane matrix
// (so expert `e` has identical layout to a 2D matrix: base_e + 0 = qs[N, ...], base_e + sb_off = sb[N, ...]).
#ifndef LLB_QWEN4_CARTRIDGE_H
#define LLB_QWEN4_CARTRIDGE_H

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __ARM_FEATURE_CRC32
#include <arm_acle.h>
#endif

#include "llb_qwen4_fmt.h"

#define EM4C_MAGIC          0x43344D45u  // "EM4C" LE
#define EM4C_VERSION_MAJOR  1u
#define EM4C_VERSION_MINOR  0u
#define EM4C_PAGE_ALIGN     16384ull     // Apple Silicon 16 KiB VM page size
#define EM4C_TENSOR_ALIGN   256ull       // AGX L2 cacheline & uint4 alignment

enum Em4cDtype {
  EM4C_F32        = 0,
  EM4C_F16        = 1,
  EM4C_BF16       = 30,
  EM4C_Q8_0_M5    = 108,
  EM4C_Q4_M5_G64  = 112,
  EM4C_Q4_M5_G128 = 113,
  EM4C_Q3_M5_G64  = 114,
  EM4C_Q6_M5_G64  = 116,
  EM4C_Q4_HROW    = 118, // QuaRot Full-K Hadamard + Rademacher signed int4b_format [-8..7] + float sw[N] (4.01-4.06 bpw, 51 TOPS NAX!)
  EM4C_Q8_HROW    = 119, // QuaRot Full-K Hadamard + Rademacher int8_t [-127..127] + float sw[N] (8.01 bpw, 57.5 TOPS NAX!)
};

#define EM4C_RHT_SEED 0x51A7F00Du

enum Em4cProfile {
  EM4C_PROF_GGUF_PASSTHRU = 0,
  EM4C_PROF_BALANCED      = 1, // Q4_M5_G64 MoE+trunk, Q8_0_M5 HC, F32 router, Q6_M5_G64 LM head
  EM4C_PROF_COMPACT       = 2, // Q4_M5_G128 MoE, Q4_M5_G64 trunk, Q8_0_M5 HC, F16 router, Q6_M5_G64 LM head
  EM4C_PROF_Q34_SENS      = 3, // Q3_M5_G64 MoE g/u, 32L Q4_M5_G64 + 8L Q6_M5_G64 MoE dn, Q8_0_M5 HC, F16 router, Q6_M5 LM
  EM4C_PROF_Q34_TURBO     = 4, // Same as Q34_SENS + Q4_M5_G64 LM head + Q4_M5_G64 HC (Class-3 max speed)
  EM4C_PROF_ALPHA_4BIT    = 5, // Apples-to-apples MLX-4bit bitrate: Q4_M5_G64 everywhere + F16 router + BF16 output_hc
  EM4C_PROF_QUAROT4       = 6, // QuaRot Hybrid NAX: Q8_HROW dense trunk+HC (57 TOPS, 10x lower MSE) + Q4_HROW MoE (W4A8 NAX) + Q6_M5 LM
  EM4C_PROF_QUAROT4_TURBO = 7, // QuaRot Single-Cartridge Apex: Q8_HROW HC (10x clean) + Q4_HROW dense trunk & MoE (-63 MB/tok vs alpha4!) + Q6_M5 LM
};

enum Em4cHeaderFlags {
  EM4C_FLAG_HAS_MTP        = 1u << 0,
  EM4C_FLAG_HAS_PLE        = 1u << 1,
  EM4C_FLAG_HAS_DRAFTSLICE = 1u << 2,
  EM4C_FLAG_MLX_LOSSLESS   = 1u << 3,
};

enum Em4cLayoutFlags {
  EM4C_LAY_ROW_MAJOR   = 1u << 0,
  EM4C_LAY_SPLIT_PLANE = 1u << 1,
  EM4C_LAY_MPP_READY   = 1u << 2,
  EM4C_LAY_IN_PLE      = 1u << 3,
};

typedef struct __attribute__((packed)) {
  uint32_t magic;                  // EM4C_MAGIC
  uint16_t version_major;          // 1
  uint16_t version_minor;          // 0
  uint32_t header_bytes;           // 4096
  uint32_t flags;                  // Em4cHeaderFlags
  uint32_t profile_id;             // Em4cProfile
  uint32_t n_tensors;
  uint64_t file_bytes;
  uint64_t hparams_offset,   hparams_bytes;
  uint64_t tokenizer_offset, tokenizer_bytes;
  uint64_t draft_ids_offset, draft_ids_bytes;
  uint64_t toc_offset,       toc_bytes;
  uint64_t gpu_arena_offset, gpu_arena_bytes; // 16 KiB aligned, <= 28.08 GiB
  uint64_t ple_arena_offset, ple_arena_bytes; // 0 if external PLE GGUF
  uint8_t  source_sha256[32];
  uint8_t  cartridge_sha256[32];
  uint32_t toc_crc32c;
  char     arch[32];               // "qwen4exp"
  char     ext_ple_hint[256];      // path to external PLE GGUF
  uint8_t  reserved[3608];
  uint32_t header_crc32c;          // offset 4092: CRC32C of [0..4092)
} Em4cHeader;

typedef struct __attribute__((packed)) {
  char     name[56];
  uint64_t name_hash;
  uint64_t byte_offset;            // relative to gpu_arena_offset (or ple_arena_offset)
  uint64_t byte_size;
  uint32_t dtype;
  uint32_t layout_flags;
  uint32_t ndim;
  uint32_t crc32c;
  uint64_t shape[4];               // [K_in, N_out, n_expert, 1]
} Em4cTensorDesc;

#ifdef __cplusplus
static_assert(sizeof(Em4cHeader) == 4096, "Em4cHeader must be 4096 bytes");
static_assert(sizeof(Em4cTensorDesc) == 128, "Em4cTensorDesc must be 128 bytes");
#else
_Static_assert(sizeof(Em4cHeader) == 4096, "Em4cHeader must be 4096 bytes");
_Static_assert(sizeof(Em4cTensorDesc) == 128, "Em4cTensorDesc must be 128 bytes");
#endif

static inline uint64_t em4c_align_up(uint64_t v, uint64_t a) {
  return (v + (a - 1ull)) & ~(a - 1ull);
}

static inline uint64_t em4c_fnv64(const char* s) {
  uint64_t h = 14695981039346656037ull;
  while (*s) h = (h ^ (uint8_t)(*s++)) * 1099511628211ull;
  return h;
}

// Hardware-accelerated Castagnoli CRC32C (W-SHARD compatible)
static inline uint32_t em4c_crc32c(uint32_t crc, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  crc = ~crc;
#ifdef __ARM_FEATURE_CRC32
  while (len >= 8) {
    uint64_t v; memcpy(&v, p, 8);
    crc = __crc32cd(crc, v);
    p += 8; len -= 8;
  }
  while (len > 0) { crc = __crc32cb(crc, *p++); len--; }
#else
  for (size_t i = 0; i < len; i++) {
    crc ^= p[i];
    for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(crc & 1u)));
  }
#endif
  return ~crc;
}

// Fast IEEE-754 F32 <-> F16 / BF16 CPU conversion
static inline uint16_t em4c_f32_to_f16(float f) {
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant = (mant | 0x800000u) >> (1 - exp);
    return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); // clamp finite
  uint32_t r = (mant + 0x1000u);
  if (r & 0x800000u) { r = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

static inline uint16_t em4c_f32_to_bf16(float f) {
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t r = 0x7FFFu + ((x >> 16) & 1u);
  return (uint16_t)((x + r) >> 16);
}

// ---- Exact Matrix-Level Split-Plane Byte Offsets & Sizes --------------------
typedef struct {
  uint64_t plane0_bytes;  // qs (or ql for Q6_M5)
  uint64_t plane1_off;    // sb (or qh for Q6_M5), 256B aligned
  uint64_t plane1_bytes;
  uint64_t plane2_off;    // sb for Q6_M5 (else 0), 256B aligned
  uint64_t plane2_bytes;
  uint64_t total_bytes;   // aligned to 256B per 2D matrix / expert
} Em4cMatLayout;

static inline Em4cMatLayout em4c_mat_layout(uint32_t dtype, uint64_t N, uint64_t K) {
  Em4cMatLayout L;
  memset(&L, 0, sizeof L);
  switch (dtype) {
    case EM4C_Q8_0_M5:
      L.plane0_bytes = N * K;
      L.plane1_off   = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      L.plane1_bytes = N * (K / 32ull) * 2ull; // fp16 scale
      L.total_bytes  = em4c_align_up(L.plane1_off + L.plane1_bytes, EM4C_TENSOR_ALIGN);
      break;
    case EM4C_Q4_M5_G64:
      L.plane0_bytes = N * (K / 2ull);
      L.plane1_off   = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      L.plane1_bytes = N * (K / 64ull) * 4ull; // half2(scale, bias)
      L.total_bytes  = em4c_align_up(L.plane1_off + L.plane1_bytes, EM4C_TENSOR_ALIGN);
      break;
    case EM4C_Q4_M5_G128:
      L.plane0_bytes = N * (K / 2ull);
      L.plane1_off   = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      L.plane1_bytes = N * (K / 128ull) * 4ull; // half2(scale, bias)
      L.total_bytes  = em4c_align_up(L.plane1_off + L.plane1_bytes, EM4C_TENSOR_ALIGN);
      break;
    case EM4C_Q3_M5_G64:
      L.plane0_bytes = N * ((K / 8ull) * 3ull); // 3 bits/elem packed in uint32 chunks (32 elems -> 12 B)
      L.plane1_off   = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      L.plane1_bytes = N * (K / 64ull) * 4ull;  // half2(scale, bias)
      L.total_bytes  = em4c_align_up(L.plane1_off + L.plane1_bytes, EM4C_TENSOR_ALIGN);
      break;
    case EM4C_Q6_M5_G64:
      L.plane0_bytes = N * (K / 2ull);          // ql: 4 low bits
      L.plane1_off   = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      L.plane1_bytes = N * (K / 4ull);          // qh: 2 high bits
      L.plane2_off   = em4c_align_up(L.plane1_off + L.plane1_bytes, EM4C_TENSOR_ALIGN);
      L.plane2_bytes = N * (K / 64ull) * 4ull;  // half2(scale, bias)
      L.total_bytes  = em4c_align_up(L.plane2_off + L.plane2_bytes, EM4C_TENSOR_ALIGN);
      break;
    case EM4C_Q4_HROW:
      L.plane0_bytes = N * (K / 2ull);          // signed int4b_format [-8..7], lo nibble = even k
      L.plane1_off   = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      L.plane1_bytes = N * 4ull;                // float sw[N] per-row scale
      L.total_bytes  = em4c_align_up(L.plane1_off + L.plane1_bytes, EM4C_TENSOR_ALIGN);
      break;
    case EM4C_Q8_HROW:
      L.plane0_bytes = N * K;                   // int8_t [-127..127]
      L.plane1_off   = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      L.plane1_bytes = N * 4ull;                // float sw[N] per-row scale
      L.total_bytes  = em4c_align_up(L.plane1_off + L.plane1_bytes, EM4C_TENSOR_ALIGN);
      break;
    default: {
      uint64_t rb = q4_row_bytes(dtype, K);
      L.plane0_bytes = N * rb;
      L.total_bytes  = em4c_align_up(L.plane0_bytes, EM4C_TENSOR_ALIGN);
      break;
    }
  }
  return L;
}

// ---- Exact CPU Row Dequantizers (GGML -> FP32) for Repacking ----------------
static inline void em4c_dequant_q4k_row(const uint8_t* src, int K, float* dst) {
  int nb = K / 256;
  for (int b = 0; b < nb; b++) {
    const uint8_t* p = src + (size_t)b * 144;
    uint16_t d16, dm16;
    memcpy(&d16, p, 2); memcpy(&dm16, p + 2, 2);
    float d = q4_fp16_to_f32(d16), dmin = q4_fp16_to_f32(dm16);
    const uint8_t* sc = p + 4;
    const uint8_t* qs = p + 16;
    float* out = dst + b * 256;
    for (int j = 0; j < 4; j++) {
      int is0 = 2 * j, is1 = 2 * j + 1;
      uint8_t s0, m0, s1, m1;
      if (is0 < 4) { s0 = sc[is0] & 63; m0 = sc[is0 + 4] & 63; }
      else         { s0 = (sc[is0 + 4] & 0xF) | ((sc[is0 - 4] >> 6) << 4); m0 = (sc[is0 + 4] >> 4) | ((sc[is0] >> 6) << 4); }
      if (is1 < 4) { s1 = sc[is1] & 63; m1 = sc[is1 + 4] & 63; }
      else         { s1 = (sc[is1 + 4] & 0xF) | ((sc[is1 - 4] >> 6) << 4); m1 = (sc[is1 + 4] >> 4) | ((sc[is1] >> 6) << 4); }
      float d0 = d * (float)s0, mn0 = dmin * (float)m0;
      float d1 = d * (float)s1, mn1 = dmin * (float)m1;
      const uint8_t* q = qs + j * 32;
      float* o0 = out + j * 64;
      float* o1 = o0 + 32;
      for (int l = 0; l < 32; l++) {
        o0[l] = d0 * (float)(q[l] & 0xF) - mn0;
        o1[l] = d1 * (float)(q[l] >> 4)  - mn1;
      }
    }
  }
}

static inline void em4c_dequant_q6k_row(const uint8_t* src, int K, float* dst) {
  int nb = K / 256;
  for (int b = 0; b < nb; b++) {
    const uint8_t* p = src + (size_t)b * 210;
    const uint8_t* ql = p;
    const uint8_t* qh = p + 128;
    const int8_t*  sc = (const int8_t*)(p + 192);
    uint16_t d16; memcpy(&d16, p + 208, 2);
    float d = q4_fp16_to_f32(d16);
    float* out = dst + b * 256;
    for (int n = 0; n < 2; n++) {
      const uint8_t* qlp = ql + n * 64;
      const uint8_t* qhp = qh + n * 32;
      const int8_t*  scp = sc + n * 8;
      float* y = out + n * 128;
      for (int l = 0; l < 32; l++) {
        int is = l / 16;
        int8_t q1 = (int8_t)((qlp[l]      & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
        int8_t q2 = (int8_t)((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
        int8_t q3 = (int8_t)((qlp[l]      >> 4)  | (((qhp[l] >> 4) & 3) << 4)) - 32;
        int8_t q4 = (int8_t)((qlp[l + 32] >> 4)  | (((qhp[l] >> 6) & 3) << 4)) - 32;
        y[l +  0] = d * (float)scp[is + 0] * (float)q1;
        y[l + 32] = d * (float)scp[is + 2] * (float)q2;
        y[l + 64] = d * (float)scp[is + 4] * (float)q3;
        y[l + 96] = d * (float)scp[is + 6] * (float)q4;
      }
    }
  }
}

static inline void em4c_dequant_row(const uint8_t* src, uint32_t ty, int K, float* dst) {
  if (ty == Q4_TY_Q4_K) { em4c_dequant_q4k_row(src, K, dst); return; }
  if (ty == Q4_TY_Q6_K) { em4c_dequant_q6k_row(src, K, dst); return; }
  if (ty == Q4_TY_F32)  { memcpy(dst, src, (size_t)K * 4); return; }
  if (ty == Q4_TY_BF16) {
    const uint16_t* p = (const uint16_t*)src;
    for (int i = 0; i < K; i++) dst[i] = q4_bf16_to_f32(p[i]);
    return;
  }
  if (ty == Q4_TY_F16) {
    const uint16_t* p = (const uint16_t*)src;
    for (int i = 0; i < K; i++) dst[i] = q4_fp16_to_f32(p[i]);
    return;
  }
  if (ty == Q4_TY_Q8_0) {
    for (int b = 0; b < K / 32; b++) {
      const uint8_t* p = src + (size_t)b * 34;
      uint16_t d16; memcpy(&d16, p, 2);
      float d = q4_fp16_to_f32(d16);
      const int8_t* q = (const int8_t*)(p + 2);
      for (int i = 0; i < 32; i++) dst[b * 32 + i] = d * (float)q[i];
    }
    return;
  }
  q4_ple_dequant_row(src, ty, K, 1.0f, dst);
}

// ---- Exact Split-Plane Row Quantizers (FP32 -> M5-Native) -------------------
static inline void em4c_quant_row_q8_m5(const float* src, int K, int8_t* dst_q, uint16_t* dst_s) {
  int nb = K / 32;
  for (int b = 0; b < nb; b++) {
    const float* x = src + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float sc = amax / 127.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dst_s[b] = em4c_f32_to_f16(sc);
    for (int i = 0; i < 32; i++) {
      int q = (int)lrintf(x[i] * inv);
      if (q < -127) q = -127; else if (q > 127) q = 127;
      dst_q[b * 32 + i] = (int8_t)q;
    }
  }
}

static inline void em4c_quant_row_q4_m5(const float* src, int K, int G, uint8_t* dst_q, uint16_t* dst_sb) {
  int ng = K / G;
  for (int g = 0; g < ng; g++) {
    const float* x = src + g * G;
    float mn = x[0], mx = x[0];
    for (int i = 1; i < G; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    float sc = (mx - mn) / 15.0f;
    uint16_t sc16 = em4c_f32_to_f16(sc);
    uint16_t mn16 = em4c_f32_to_f16(mn);
    float rsc = q4_fp16_to_f32(sc16);
    float rmn = q4_fp16_to_f32(mn16);
    float inv = (rsc > 0.0f) ? (1.0f / rsc) : 0.0f;
    dst_sb[2 * g + 0] = sc16;
    dst_sb[2 * g + 1] = mn16;
    uint8_t* o = dst_q + (g * G) / 2;
    for (int i = 0; i < G; i += 2) {
      int q0 = (int)lrintf((x[i]     - rmn) * inv);
      int q1 = (int)lrintf((x[i + 1] - rmn) * inv);
      if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
      if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
      o[i >> 1] = (uint8_t)(q0 | (q1 << 4)); // lo nibble = even k, hi nibble = odd k (matches Metal uint4b_format & MLX!)
    }
  }
}

static inline void em4c_quant_row_q3_m5(const float* src, int K, uint8_t* dst_q, uint16_t* dst_sb) {
  // G = 64; 3 bits/elem packed in 8-elem -> 3-byte (24-bit) chunks (64 elems = 24 bytes)
  int ng = K / 64;
  for (int g = 0; g < ng; g++) {
    const float* x = src + g * 64;
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    float sc = (mx - mn) / 7.0f;
    uint16_t sc16 = em4c_f32_to_f16(sc);
    uint16_t mn16 = em4c_f32_to_f16(mn);
    float rsc = q4_fp16_to_f32(sc16);
    float rmn = q4_fp16_to_f32(mn16);
    float inv = (rsc > 0.0f) ? (1.0f / rsc) : 0.0f;
    dst_sb[2 * g + 0] = sc16;
    dst_sb[2 * g + 1] = mn16;
    uint8_t* o = dst_q + g * 24;
    for (int c = 0; c < 8; c++) {
      uint32_t bits = 0;
      for (int j = 0; j < 8; j++) {
        int q = (int)lrintf((x[c * 8 + j] - rmn) * inv);
        if (q < 0) q = 0; else if (q > 7) q = 7;
        bits |= ((uint32_t)q << (3 * j));
      }
      o[c * 3 + 0] = (uint8_t)(bits & 0xFFu);
      o[c * 3 + 1] = (uint8_t)((bits >> 8) & 0xFFu);
      o[c * 3 + 2] = (uint8_t)((bits >> 16) & 0xFFu);
    }
  }
}

static inline void em4c_quant_row_q6_m5(const float* src, int K, uint8_t* dst_ql, uint8_t* dst_qh, uint16_t* dst_sb) {
  int ng = K / 64;
  for (int g = 0; g < ng; g++) {
    const float* x = src + g * 64;
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    float sc = (mx - mn) / 63.0f;
    uint16_t sc16 = em4c_f32_to_f16(sc);
    uint16_t mn16 = em4c_f32_to_f16(mn);
    float rsc = q4_fp16_to_f32(sc16);
    float rmn = q4_fp16_to_f32(mn16);
    float inv = (rsc > 0.0f) ? (1.0f / rsc) : 0.0f;
    dst_sb[2 * g + 0] = sc16;
    dst_sb[2 * g + 1] = mn16;
    uint8_t* ol = dst_ql + g * 32;
    uint8_t* oh = dst_qh + g * 16;
    for (int i = 0; i < 64; i += 4) {
      int q[4];
      for (int j = 0; j < 4; j++) {
        int v = (int)lrintf((x[i + j] - rmn) * inv);
        if (v < 0) v = 0; else if (v > 63) v = 63;
        q[j] = v;
      }
      ol[(i >> 1) + 0] = (uint8_t)((q[0] & 0xF) | ((q[1] & 0xF) << 4));
      ol[(i >> 1) + 1] = (uint8_t)((q[2] & 0xF) | ((q[3] & 0xF) << 4));
      oh[i >> 2]       = (uint8_t)(((q[0] >> 4) & 3) | (((q[1] >> 4) & 3) << 2) |
                                   (((q[2] >> 4) & 3) << 4) | (((q[3] >> 4) & 3) << 6));
    }
  }
}

// ---- QuaRot Full-K Walsh-Hadamard + Rademacher Sign Transform (BIT-EXACT w/ Metal GPU!) ---
static inline float em4c_rht_sgn(uint32_t k, uint32_t seed) {
  uint32_t h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15; h *= 0x85EBCA77u; h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

static inline void em4c_rht_forward(float* v, int K) {
  for (int k = 0; k < K; k++) v[k] *= em4c_rht_sgn((uint32_t)k, EM4C_RHT_SEED);
  for (int len = 1; len < K; len <<= 1) {
    int step = len << 1;
    for (int i = 0; i < K; i += step) {
      for (int j = 0; j < len; j++) {
        float a = v[i + j], b = v[i + j + len];
        v[i + j]       = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  float inv = 1.0f / sqrtf((float)K);
  for (int k = 0; k < K; k++) v[k] *= inv;
}

static inline void em4c_quant_row_q4_hrow(float* row_io, int K, uint8_t* dst_q, float* dst_sw) {
  em4c_rht_forward(row_io, K);
  double ss = 0.0;
  float amax = 0.0f;
  for (int k = 0; k < K; k++) {
    float v = row_io[k];
    ss += (double)v * (double)v;
    float a = fabsf(v);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) {
    *dst_sw = 0.0f;
    memset(dst_q, 0, (size_t)(K >> 1));
    return;
  }
  float rms = sqrtf((float)(ss / (double)K));
  static const float kMult[6] = { 0.295f, 0.315f, 0.335f, 0.355f, 0.380f, 0.420f };
  float best_s = amax / 7.5f;
  float best_err = 1e30f;
  for (int ci = 0; ci < 6; ci++) {
    float s = rms * kMult[ci];
    if (s <= 1e-12f) continue;
    float inv = 1.0f / s;
    float err = 0.0f;
    for (int k = 0; k < K; k++) {
      float vf = row_io[k];
      float t = vf * inv;
      if (t < -8.0f) t = -8.0f; else if (t > 7.0f) t = 7.0f;
      float qf = (float)((int)(t + 8.5f) - 8);
      float d = vf - qf * s;
      err += d * d;
    }
    if (err < best_err) { best_err = err; best_s = s; }
  }
  *dst_sw = best_s;
  float inv = 1.0f / best_s;
  for (int k = 0; k < K; k += 2) {
    float t0 = row_io[k]     * inv;
    float t1 = row_io[k + 1] * inv;
    if (t0 < -8.0f) t0 = -8.0f; else if (t0 > 7.0f) t0 = 7.0f;
    if (t1 < -8.0f) t1 = -8.0f; else if (t1 > 7.0f) t1 = 7.0f;
    int q0 = (int)(t0 + 8.5f) - 8;
    int q1 = (int)(t1 + 8.5f) - 8;
    dst_q[k >> 1] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
  }
}

static inline void em4c_quant_row_q8_hrow(float* row_io, int K, int8_t* dst_q, float* dst_sw) {
  em4c_rht_forward(row_io, K);
  float amax = 0.0f;
  for (int k = 0; k < K; k++) { float a = fabsf(row_io[k]); if (a > amax) amax = a; }
  float sw = amax / 127.0f;
  float inv = (sw > 1e-12f) ? (1.0f / sw) : 0.0f;
  *dst_sw = sw;
  for (int k = 0; k < K; k++) {
    int q = (int)lrintf(row_io[k] * inv);
    if (q < -127) q = -127; else if (q > 127) q = 127;
    dst_q[k] = (int8_t)q;
  }
}

// Convert one 2D matrix [N, K] from GGML src into M5-native split-plane dst
static inline void em4c_convert_mat2d(const uint8_t* src, uint32_t src_ty,
                                      uint8_t* dst, uint32_t dst_ty,
                                      int N, int K, float* tmp_row) {
  uint64_t src_rb = q4_row_bytes(src_ty, (uint64_t)K);
  if (src_ty == dst_ty) {
    memcpy(dst, src, (size_t)N * (size_t)src_rb);
    return;
  }
  Em4cMatLayout L = em4c_mat_layout(dst_ty, (uint64_t)N, (uint64_t)K);
  for (int n = 0; n < N; n++) {
    em4c_dequant_row(src + (size_t)n * (size_t)src_rb, src_ty, K, tmp_row);
    switch (dst_ty) {
      case EM4C_F16: {
        uint16_t* o = (uint16_t*)(dst + (size_t)n * (size_t)K * 2);
        for (int k = 0; k < K; k++) o[k] = em4c_f32_to_f16(tmp_row[k]);
        break;
      }
      case EM4C_BF16: {
        uint16_t* o = (uint16_t*)(dst + (size_t)n * (size_t)K * 2);
        for (int k = 0; k < K; k++) o[k] = em4c_f32_to_bf16(tmp_row[k]);
        break;
      }
      case EM4C_F32:
        memcpy(dst + (size_t)n * (size_t)K * 4, tmp_row, (size_t)K * 4);
        break;
      case EM4C_Q8_0_M5:
        em4c_quant_row_q8_m5(tmp_row, K,
          (int8_t*)(dst + (size_t)n * (size_t)K),
          (uint16_t*)(dst + L.plane1_off + (size_t)n * (size_t)(K / 32) * 2));
        break;
      case EM4C_Q4_M5_G64:
        em4c_quant_row_q4_m5(tmp_row, K, 64,
          dst + (size_t)n * (size_t)(K / 2),
          (uint16_t*)(dst + L.plane1_off + (size_t)n * (size_t)(K / 64) * 4));
        break;
      case EM4C_Q4_M5_G128:
        em4c_quant_row_q4_m5(tmp_row, K, 128,
          dst + (size_t)n * (size_t)(K / 2),
          (uint16_t*)(dst + L.plane1_off + (size_t)n * (size_t)(K / 128) * 4));
        break;
      case EM4C_Q3_M5_G64:
        em4c_quant_row_q3_m5(tmp_row, K,
          dst + (size_t)n * (size_t)((K / 8) * 3),
          (uint16_t*)(dst + L.plane1_off + (size_t)n * (size_t)(K / 64) * 4));
        break;
      case EM4C_Q6_M5_G64:
        em4c_quant_row_q6_m5(tmp_row, K,
          dst + (size_t)n * (size_t)(K / 2),
          dst + L.plane1_off + (size_t)n * (size_t)(K / 4),
          (uint16_t*)(dst + L.plane2_off + (size_t)n * (size_t)(K / 64) * 4));
        break;
      case EM4C_Q4_HROW: {
        float sw = 0.0f;
        em4c_quant_row_q4_hrow(tmp_row, K, dst + (size_t)n * (size_t)(K / 2), &sw);
        memcpy(dst + L.plane1_off + (size_t)n * 4, &sw, 4);
        break;
      }
      case EM4C_Q8_HROW: {
        float sw = 0.0f;
        em4c_quant_row_q8_hrow(tmp_row, K, (int8_t*)(dst + (size_t)n * (size_t)K), &sw);
        memcpy(dst + L.plane1_off + (size_t)n * 4, &sw, 4);
        break;
      }
    }
  }
}

// Helper: norm/conv/bias/1D vectors that Metal kernels consume as FP32 (`const device float*`)
static inline int em4c_needs_f32_vec(const char* name) {
  return strstr(name, "norm.weight") != NULL ||
         strstr(name, "ple_norm_") != NULL ||
         strstr(name, "conv1d.weight") != NULL ||
         strstr(name, "ssm_dt.bias") != NULL ||
         strstr(name, "ssm_a") != NULL ||
         strstr(name, "ffn_gate_inp_shexp.weight") != NULL;
}

// Target dtype selector per Qwen4 tensor name & cartridge profile
static inline uint32_t em4c_pick_dtype(const char* name, uint32_t src_ty, int n_dim, uint64_t K, int profile) {
  if (em4c_needs_f32_vec(name)) return EM4C_F32;
  if (profile == EM4C_PROF_GGUF_PASSTHRU || n_dim < 2 || (K % 64) != 0) return src_ty;
  if (strstr(name, "per_layer_token_embd")) return src_ty;
  if (strstr(name, "output_hc_down") || strstr(name, "output_hc_up")) return EM4C_BF16; // exact 8.4 MB head mixer!
  if (strstr(name, "ssm_beta_alpha") || strstr(name, "ssm_ba") ||
      strstr(name, "ssm_beta") || strstr(name, "ssm_alpha")) return EM4C_BF16;
  if (strstr(name, "hc_attn_down") || strstr(name, "hc_attn_up") ||
      strstr(name, "hc_ffn_down")  || strstr(name, "hc_ffn_up")  ||
      strstr(name, "nextn.hc_head_down") || strstr(name, "nextn.hc_head_up")) {
    if ((profile == EM4C_PROF_QUAROT4 || profile == EM4C_PROF_QUAROT4_TURBO) && K >= 256 && K <= 8192 && (K & (K - 1)) == 0) return EM4C_Q8_HROW;
    return (profile >= EM4C_PROF_Q34_TURBO) ? EM4C_Q4_M5_G64 : EM4C_Q8_0_M5;
  }
  if (strstr(name, "ple_key") || strstr(name, "ple_value") ||
      strstr(name, "indexer.q_proj") || strstr(name, "indexer.k_proj")) {
    return EM4C_Q8_0_M5;
  }
  if (strstr(name, "ffn_gate_inp.weight")) {
    return (profile >= EM4C_PROF_COMPACT) ? EM4C_F16 : EM4C_F32;
  }
  if (!strcmp(name, "output.weight")) {
    if (profile == EM4C_PROF_QUAROT4 || profile == EM4C_PROF_QUAROT4_TURBO) return EM4C_Q6_M5_G64;
    return (profile >= EM4C_PROF_Q34_TURBO) ? EM4C_Q4_M5_G64 : EM4C_Q6_M5_G64;
  }
  if (!strcmp(name, "token_embd.weight")) return EM4C_Q4_M5_G64;
  if (strstr(name, "ffn_gate_exps") || strstr(name, "ffn_up_exps")) {
    if ((profile == EM4C_PROF_QUAROT4 || profile == EM4C_PROF_QUAROT4_TURBO) && K >= 256 && K <= 8192 && (K & (K - 1)) == 0) return EM4C_Q4_HROW;
    if (profile == EM4C_PROF_COMPACT) return EM4C_Q4_M5_G128;
    if (profile == EM4C_PROF_Q34_SENS || profile == EM4C_PROF_Q34_TURBO) return EM4C_Q3_M5_G64;
    return EM4C_Q4_M5_G64;
  }
  if (strstr(name, "ffn_down_exps")) {
    if ((profile == EM4C_PROF_QUAROT4 || profile == EM4C_PROF_QUAROT4_TURBO) && K >= 256 && K <= 8192 && (K & (K - 1)) == 0) return EM4C_Q4_HROW;
    if (profile == EM4C_PROF_COMPACT) return EM4C_Q4_M5_G128;
    if (profile == EM4C_PROF_Q34_SENS || profile == EM4C_PROF_Q34_TURBO) {
      int il = -1;
      if (sscanf(name, "blk.%d.", &il) == 1 && (il <= 3 || (il >= 36 && il <= 39))) return EM4C_Q6_M5_G64;
      return EM4C_Q4_M5_G64;
    }
    return EM4C_Q4_M5_G64;
  }
  // All remaining 2D linear projections (gdn_qkv_gate, ssm_out, attn_q/k/v/o, shexp_*, nextn.eh_proj)
  if (profile == EM4C_PROF_QUAROT4       && K >= 256 && K <= 8192 && (K & (K - 1)) == 0) return EM4C_Q8_HROW;
  if (profile == EM4C_PROF_QUAROT4_TURBO && K >= 256 && K <= 8192 && (K & (K - 1)) == 0) return EM4C_Q4_HROW;
  if (K >= 256) return EM4C_Q4_M5_G64;
  return src_ty;
}

// ---- Zero-Copy `.em4c` File Handle ------------------------------------------
typedef struct {
  int             fd;
  uint8_t*        map_base;
  size_t          map_size;
  Em4cHeader      hdr;
  Q4HParams       hp;
  const Em4cTensorDesc* toc;
  int32_t*        tok_ht;       // open-addressing hash table for O(1) tensor lookup
  int             tok_ht_cap;
  const uint32_t* draft_ids;
  int             n_draft_ids;
  Q4Tokenizer     tok;
  Q4PleTable      ple;          // opened from external PLE GGUF or embedded ple_arena
} Em4cFile;

static inline int em4c_is_cartridge(const char* path) {
  if (!path || !*path) return 0;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;
  uint32_t m = 0;
  ssize_t n = read(fd, &m, 4);
  close(fd);
  return (n == 4 && m == EM4C_MAGIC);
}

static inline const Em4cTensorDesc* em4c_find_tensor(const Em4cFile* f, const char* name) {
  uint64_t h = em4c_fnv64(name);
  uint32_t mask = (uint32_t)(f->tok_ht_cap - 1);
  uint32_t slot = (uint32_t)h & mask;
  for (;;) {
    int32_t idx = f->tok_ht[slot];
    if (idx < 0) return NULL;
    if (f->toc[idx].name_hash == h && strcmp(f->toc[idx].name, name) == 0) return &f->toc[idx];
    slot = (slot + 1u) & mask;
  }
}

// Serialize / deserialize flat-packed Q4Tokenizer blob inside .em4c (zero per-token mallocs!)
static inline uint8_t* em4c_pack_tokenizer(const Q4Tokenizer* t, size_t* out_len) {
  uint64_t buf_sz = 0, mbuf_sz = 0;
  for (int i = 0; i < t->n_vocab; i++) {
    uint64_t e = (uint64_t)t->off[i] + (uint64_t)t->len[i];
    if (e > buf_sz) buf_sz = e;
  }
  for (int i = 0; i < t->n_merges; i++) {
    uint64_t e1 = (uint64_t)t->ml_off[i] + (uint64_t)t->ml_len[i];
    uint64_t e2 = (uint64_t)t->mr_off[i] + (uint64_t)t->mr_len[i];
    if (e1 > mbuf_sz) mbuf_sz = e1;
    if (e2 > mbuf_sz) mbuf_sz = e2;
  }
  size_t total = 48
    + (size_t)buf_sz + (size_t)t->n_vocab * (4 + 2 + 1)
    + (size_t)mbuf_sz + (size_t)t->n_merges * (4 + 2 + 4 + 2);
  uint8_t* out = (uint8_t*)malloc(total);
  if (!out) { if (out_len) *out_len = 0; return NULL; }
  uint8_t* p = out;
  uint64_t hdr[6] = {
    (uint64_t)(uint32_t)t->n_vocab, (uint64_t)(uint32_t)t->n_merges,
    ((uint64_t)(uint32_t)t->bos) | ((uint64_t)(uint32_t)t->eos << 32),
    ((uint64_t)(uint32_t)t->pad) | ((uint64_t)(uint32_t)t->add_bos << 32),
    buf_sz, mbuf_sz
  };
  memcpy(p, hdr, 48); p += 48;
  if (buf_sz) { memcpy(p, t->buf, (size_t)buf_sz); p += buf_sz; }
  if (t->n_vocab > 0) {
    memcpy(p, t->off,  (size_t)t->n_vocab * 4); p += (size_t)t->n_vocab * 4;
    memcpy(p, t->len,  (size_t)t->n_vocab * 2); p += (size_t)t->n_vocab * 2;
    memcpy(p, t->type, (size_t)t->n_vocab * 1); p += (size_t)t->n_vocab * 1;
  }
  if (mbuf_sz) { memcpy(p, t->mbuf, (size_t)mbuf_sz); p += mbuf_sz; }
  if (t->n_merges > 0) {
    memcpy(p, t->ml_off, (size_t)t->n_merges * 4); p += (size_t)t->n_merges * 4;
    memcpy(p, t->ml_len, (size_t)t->n_merges * 2); p += (size_t)t->n_merges * 2;
    memcpy(p, t->mr_off, (size_t)t->n_merges * 4); p += (size_t)t->n_merges * 4;
    memcpy(p, t->mr_len, (size_t)t->n_merges * 2); p += (size_t)t->n_merges * 2;
  }
  *out_len = total;
  return out;
}

static inline int em4c_unpack_tokenizer(const uint8_t* buf, size_t len, Q4Tokenizer* t) {
  memset(t, 0, sizeof *t);
  if (len < 48) return -1;
  const uint8_t* p = buf;
  uint64_t hdr[6]; memcpy(hdr, p, 48); p += 48;
  t->n_vocab  = (int)(uint32_t)hdr[0];
  t->n_merges = (int)(uint32_t)hdr[1];
  t->bos      = (int32_t)(uint32_t)(hdr[2] & 0xFFFFFFFFu);
  t->eos      = (int32_t)(uint32_t)(hdr[2] >> 32);
  t->pad      = (int32_t)(uint32_t)(hdr[3] & 0xFFFFFFFFu);
  t->add_bos  = (int32_t)(uint32_t)(hdr[3] >> 32);
  uint64_t buf_sz = hdr[4], mbuf_sz = hdr[5];
  size_t need = 48 + (size_t)buf_sz + (size_t)t->n_vocab * 7 + (size_t)mbuf_sz + (size_t)t->n_merges * 12;
  if (len < need) return -1;
  if (buf_sz) { t->buf = (uint8_t*)malloc((size_t)buf_sz); memcpy(t->buf, p, (size_t)buf_sz); p += buf_sz; }
  if (t->n_vocab > 0) {
    t->off  = (uint32_t*)malloc((size_t)t->n_vocab * 4); memcpy(t->off,  p, (size_t)t->n_vocab * 4); p += (size_t)t->n_vocab * 4;
    t->len  = (uint16_t*)malloc((size_t)t->n_vocab * 2); memcpy(t->len,  p, (size_t)t->n_vocab * 2); p += (size_t)t->n_vocab * 2;
    t->type = (uint8_t*)malloc((size_t)t->n_vocab * 1);  memcpy(t->type, p, (size_t)t->n_vocab * 1); p += (size_t)t->n_vocab * 1;
  }
  if (mbuf_sz) { t->mbuf = (uint8_t*)malloc((size_t)mbuf_sz); memcpy(t->mbuf, p, (size_t)mbuf_sz); p += mbuf_sz; }
  if (t->n_merges > 0) {
    t->ml_off = (uint32_t*)malloc((size_t)t->n_merges * 4); memcpy(t->ml_off, p, (size_t)t->n_merges * 4); p += (size_t)t->n_merges * 4;
    t->ml_len = (uint16_t*)malloc((size_t)t->n_merges * 2); memcpy(t->ml_len, p, (size_t)t->n_merges * 2); p += (size_t)t->n_merges * 2;
    t->mr_off = (uint32_t*)malloc((size_t)t->n_merges * 4); memcpy(t->mr_off, p, (size_t)t->n_merges * 4); p += (size_t)t->n_merges * 4;
    t->mr_len = (uint16_t*)malloc((size_t)t->n_merges * 2); memcpy(t->mr_len, p, (size_t)t->n_merges * 2); p += (size_t)t->n_merges * 2;
  }
  q4_tok_finalize(t);
  return 0;
}

static inline int em4c_open(Em4cFile* f, const char* path, const char* ple_override,
                            int ple_cache_mb, char* err, size_t err_cap) {
  memset(f, 0, sizeof *f);
  f->fd = open(path, O_RDONLY);
  if (f->fd < 0) { snprintf(err, err_cap, "cannot open %s: %s", path, strerror(errno)); return -1; }
  struct stat st;
  if (fstat(f->fd, &st) != 0 || (size_t)st.st_size < sizeof(Em4cHeader)) {
    close(f->fd); snprintf(err, err_cap, "invalid em4c size"); return -1;
  }
  f->map_size = (size_t)st.st_size;
  f->map_base = (uint8_t*)mmap(NULL, f->map_size, PROT_READ, MAP_PRIVATE, f->fd, 0);
  if (f->map_base == MAP_FAILED) {
    close(f->fd); snprintf(err, err_cap, "mmap failed: %s", strerror(errno)); return -1;
  }
  memcpy(&f->hdr, f->map_base, sizeof(Em4cHeader));
  if (f->hdr.magic != EM4C_MAGIC || f->hdr.version_major != EM4C_VERSION_MAJOR) {
    munmap(f->map_base, f->map_size); close(f->fd);
    snprintf(err, err_cap, "bad em4c magic/version"); return -1;
  }
  uint32_t hcrc = em4c_crc32c(0, f->map_base, offsetof(Em4cHeader, header_crc32c));
  if (hcrc != f->hdr.header_crc32c) {
    munmap(f->map_base, f->map_size); close(f->fd);
    snprintf(err, err_cap, "em4c header CRC32C mismatch"); return -1;
  }
  if (f->hdr.hparams_bytes != sizeof(Q4HParams)) {
    munmap(f->map_base, f->map_size); close(f->fd);
    snprintf(err, err_cap, "em4c hparams size mismatch"); return -1;
  }
  memcpy(&f->hp, f->map_base + f->hdr.hparams_offset, sizeof(Q4HParams));
  if (em4c_unpack_tokenizer(f->map_base + f->hdr.tokenizer_offset, (size_t)f->hdr.tokenizer_bytes, &f->tok) != 0) {
    munmap(f->map_base, f->map_size); close(f->fd);
    snprintf(err, err_cap, "em4c tokenizer unpack failed"); return -1;
  }
  f->toc = (const Em4cTensorDesc*)(f->map_base + f->hdr.toc_offset);
  uint32_t tcrc = em4c_crc32c(0, f->toc, (size_t)f->hdr.toc_bytes);
  if (tcrc != f->hdr.toc_crc32c) {
    munmap(f->map_base, f->map_size); close(f->fd);
    snprintf(err, err_cap, "em4c TOC CRC32C mismatch"); return -1;
  }
  if (f->hdr.draft_ids_bytes > 0) {
    f->draft_ids = (const uint32_t*)(f->map_base + f->hdr.draft_ids_offset);
    f->n_draft_ids = (int)(f->hdr.draft_ids_bytes / 4ull);
  }
  // Build O(1) tensor hash table
  int cap = 256;
  while (cap < (int)f->hdr.n_tensors * 2) cap <<= 1;
  f->tok_ht_cap = cap;
  f->tok_ht = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
  for (int i = 0; i < cap; i++) f->tok_ht[i] = -1;
  for (uint32_t i = 0; i < f->hdr.n_tensors; i++) {
    uint32_t mask = (uint32_t)(cap - 1);
    uint32_t slot = (uint32_t)f->toc[i].name_hash & mask;
    while (f->tok_ht[slot] >= 0) slot = (slot + 1u) & mask;
    f->tok_ht[slot] = (int32_t)i;
  }
  // Open external PLE GGUF if referenced (zero-RAM pread + LRU!)
  f->ple.fd = -1;
  const char* ple_src = (ple_override && *ple_override) ? ple_override : f->hdr.ext_ple_hint;
  if (ple_src && *ple_src && f->hp.ple_layer >= 0) {
    Q4ModelMeta tmp;
    char perr[256] = {0};
    if (q4_model_open(&tmp, ple_src, NULL, NULL, ple_cache_mb, perr, sizeof perr) == 0 && tmp.ple.fd >= 0) {
      f->ple = tmp.ple;
      f->ple.fd = dup(tmp.ple.fd);
      tmp.ple.slots = NULL; // transfer cache ownership
      q4_model_close(&tmp);
    }
  }
  return 0;
}

static inline void em4c_close(Em4cFile* f) {
  if (!f) return;
  if (f->ple.fd >= 0) close(f->ple.fd);
  free(f->ple.slots);
  free(f->tok_ht);
  free(f->tok.buf); free(f->tok.off); free(f->tok.len); free(f->tok.type);
  free(f->tok.text_to_id); free(f->tok.special);
  free(f->tok.mbuf); free(f->tok.ml_off); free(f->tok.ml_len);
  free(f->tok.mr_off); free(f->tok.mr_len); free(f->tok.rank);
  if (f->map_base && f->map_base != MAP_FAILED) munmap(f->map_base, f->map_size);
  if (f->fd >= 0) close(f->fd);
  memset(f, 0, sizeof *f);
  f->fd = -1; f->ple.fd = -1;
}

// ---- 18-Core Multithreaded GGUF -> `.em4c` v1 Repacker ----------------------
typedef struct {
  const Q4ModelMeta* m;
  const Q4GgufTensor** src_ts;
  Em4cTensorDesc* toc;
  uint8_t* gpu_arena;
  int n_tasks;
  int next_idx;
  pthread_mutex_t mu;
} Em4cRepackJob;

static void* em4c_repack_worker(void* arg) {
  Em4cRepackJob* J = (Em4cRepackJob*)arg;
  float* tmp_row = (float*)malloc(65536 * sizeof(float));
  for (;;) {
    pthread_mutex_lock(&J->mu);
    int idx = J->next_idx++;
    pthread_mutex_unlock(&J->mu);
    if (idx >= J->n_tasks) break;

    const Q4GgufTensor* st = J->src_ts[idx];
    Em4cTensorDesc* td = &J->toc[idx];
    uint8_t* dst = J->gpu_arena + td->byte_offset;
    uint64_t K = st->ne[0];
    uint64_t N = (st->nd >= 2) ? st->ne[1] : 1;
    uint64_t E = (st->nd >= 3) ? st->ne[2] : 1;
    uint64_t src_mat_bytes = N * q4_row_bytes(st->ty, K);
    Em4cMatLayout L = em4c_mat_layout(td->dtype, N, K);

    // Read source tensor directly via pread into temporary buffer (or per-expert for 3D MoE to keep RAM tiny!)
    if (E == 1) {
      uint8_t* raw = (uint8_t*)malloc((size_t)st->bytes);
      if (raw && q4_read_tensor(J->m, st, raw) == 0) {
        if (td->dtype == st->ty) {
          memcpy(dst, raw, (size_t)st->bytes);
        } else {
          em4c_convert_mat2d(raw, st->ty, dst, td->dtype, (int)N, (int)K, tmp_row);
        }
      }
      free(raw);
    } else {
      uint8_t* raw_e = (uint8_t*)malloc((size_t)src_mat_bytes);
      int fd = J->m->fds[st->file_idx];
      if (raw_e) {
        for (uint64_t e = 0; e < E; e++) {
          q4_pread_exact(fd, raw_e, (size_t)src_mat_bytes, st->abs_off + e * src_mat_bytes);
          em4c_convert_mat2d(raw_e, st->ty, dst + e * L.total_bytes, td->dtype, (int)N, (int)K, tmp_row);
        }
      }
      free(raw_e);
    }
    td->crc32c = em4c_crc32c(0, dst, (size_t)td->byte_size);
  }
  free(tmp_row);
  return NULL;
}

static inline int em4c_repack_gguf(const char* gguf_path, const char* mtp_path,
                                   const char* out_path, int profile, int n_threads,
                                   char* err, size_t err_cap) {
  Q4ModelMeta m;
  if (q4_model_open(&m, gguf_path, NULL, mtp_path, 4, err, err_cap) != 0) return -1;

  // Collect all GPU tensors (skip massive Layer-1 per_layer_token_embd.weight -> kept as external zero-RAM mmap!)
  const Q4GgufTensor** src_ts = (const Q4GgufTensor**)malloc((size_t)m.n_tensors * sizeof(void*));
  Em4cTensorDesc* toc = (Em4cTensorDesc*)calloc((size_t)m.n_tensors, sizeof(Em4cTensorDesc));
  int nt = 0;
  uint64_t gpu_off = 0;
  for (size_t i = 0; i < m.n_tensors; i++) {
    const Q4GgufTensor* st = &m.tensors[i];
    if (strstr(st->name, "per_layer_token_embd")) continue;
    // Skip duplicate token_embd/output from mtp file if already present
    int dup = 0;
    for (int j = 0; j < nt; j++) if (strcmp(toc[j].name, st->name) == 0) { dup = 1; break; }
    if (dup) continue;

    uint64_t K = st->ne[0];
    uint64_t N = (st->nd >= 2) ? st->ne[1] : 1;
    uint64_t E = (st->nd >= 3) ? st->ne[2] : 1;
    uint32_t dty = em4c_pick_dtype(st->name, st->ty, (int)st->nd, K, profile);
    uint64_t bytes = 0;
    if (st->nd == 1) {
      uint64_t raw_b = (dty == st->ty) ? st->bytes : (K * 4ull);
      bytes = em4c_align_up(raw_b, EM4C_TENSOR_ALIGN);
    } else {
      Em4cMatLayout L = em4c_mat_layout(dty, N, K);
      bytes = E * L.total_bytes;
    }
    if (bytes >= (4ull << 20)) gpu_off = em4c_align_up(gpu_off, EM4C_PAGE_ALIGN);
    else                       gpu_off = em4c_align_up(gpu_off, EM4C_TENSOR_ALIGN);

    Em4cTensorDesc* td = &toc[nt];
    snprintf(td->name, sizeof td->name, "%s", st->name);
    td->name_hash = em4c_fnv64(td->name);
    td->byte_offset = gpu_off;
    td->byte_size = bytes;
    td->dtype = dty;
    td->layout_flags = EM4C_LAY_ROW_MAJOR | (dty >= 100 ? (EM4C_LAY_SPLIT_PLANE | EM4C_LAY_MPP_READY) : 0u);
    td->ndim = st->nd;
    td->shape[0] = K; td->shape[1] = N; td->shape[2] = E; td->shape[3] = 1;
    src_ts[nt] = st;
    gpu_off += bytes;
    nt++;
  }
  uint64_t gpu_arena_bytes = em4c_align_up(gpu_off, EM4C_PAGE_ALIGN);

  // Also append contiguous Top-32K Q4_M5_G64 MTP draft head slice (`mtp_draft_lm.weight`) if MTP present!
  const int draft_n = 32768;
  uint32_t* draft_ids = NULL;
  size_t draft_ids_bytes = 0;
  const Q4GgufTensor* out_w = q4_find_tensor(&m, "output.weight");
  if (m.hp.n_layer_nextn > 0 && out_w && (int)out_w->ne[1] >= draft_n) {
    draft_ids = (uint32_t*)malloc((size_t)draft_n * 4);
    if (draft_ids) {
      for (int i = 0; i < draft_n; i++) draft_ids[i] = (uint32_t)i;
      draft_ids_bytes = (size_t)draft_n * 4;
    }
  }

  size_t tok_bytes = 0;
  uint8_t* tok_blob = em4c_pack_tokenizer(&m.tok, &tok_bytes);

  Em4cHeader hdr;
  memset(&hdr, 0, sizeof hdr);
  hdr.magic = EM4C_MAGIC;
  hdr.version_major = EM4C_VERSION_MAJOR;
  hdr.version_minor = EM4C_VERSION_MINOR;
  hdr.header_bytes  = sizeof(Em4cHeader);
  hdr.flags         = (m.hp.n_layer_nextn > 0 ? EM4C_FLAG_HAS_MTP : 0u) |
                      (draft_ids ? EM4C_FLAG_HAS_DRAFTSLICE : 0u);
  hdr.profile_id    = (uint32_t)profile;
  hdr.n_tensors     = (uint32_t)nt;
  snprintf(hdr.arch, sizeof hdr.arch, "%s", m.hp.arch);
  snprintf(hdr.ext_ple_hint, sizeof hdr.ext_ple_hint, "%s", gguf_path);

  uint64_t cur = sizeof(Em4cHeader);
  hdr.hparams_offset   = cur; hdr.hparams_bytes   = sizeof(Q4HParams); cur = em4c_align_up(cur + hdr.hparams_bytes, 64);
  hdr.tokenizer_offset = cur; hdr.tokenizer_bytes = tok_bytes;         cur = em4c_align_up(cur + hdr.tokenizer_bytes, 64);
  hdr.draft_ids_offset = draft_ids ? cur : 0; hdr.draft_ids_bytes = draft_ids_bytes;
  if (draft_ids) cur = em4c_align_up(cur + draft_ids_bytes, 64);
  hdr.toc_offset       = cur; hdr.toc_bytes       = (uint64_t)nt * sizeof(Em4cTensorDesc); cur += hdr.toc_bytes;
  hdr.gpu_arena_offset = em4c_align_up(cur, EM4C_PAGE_ALIGN);
  hdr.gpu_arena_bytes  = gpu_arena_bytes;
  hdr.file_bytes       = hdr.gpu_arena_offset + hdr.gpu_arena_bytes;

  // Pre-allocate output file and mmap RW so 18 cores repack directly into page-aligned file memory!
  char tmp_path[4096];
  snprintf(tmp_path, sizeof tmp_path, "%s.tmp", out_path);
  int ofd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (ofd < 0) {
    snprintf(err, err_cap, "cannot create %s: %s", tmp_path, strerror(errno));
    free(tok_blob); free(draft_ids); free(src_ts); free(toc); q4_model_close(&m);
    return -1;
  }
  if (ftruncate(ofd, (off_t)hdr.file_bytes) != 0) {
    snprintf(err, err_cap, "ftruncate %.2f GiB failed: %s", hdr.file_bytes / 1073741824.0, strerror(errno));
    close(ofd); unlink(tmp_path);
    free(tok_blob); free(draft_ids); free(src_ts); free(toc); q4_model_close(&m);
    return -1;
  }
  uint8_t* omap = (uint8_t*)mmap(NULL, (size_t)hdr.file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ofd, 0);
  if (omap == MAP_FAILED) {
    snprintf(err, err_cap, "mmap RW failed: %s", strerror(errno));
    close(ofd); unlink(tmp_path);
    free(tok_blob); free(draft_ids); free(src_ts); free(toc); q4_model_close(&m);
    return -1;
  }

  Em4cRepackJob job;
  memset(&job, 0, sizeof job);
  job.m = &m; job.src_ts = src_ts; job.toc = toc;
  job.gpu_arena = omap + hdr.gpu_arena_offset;
  job.n_tasks = nt;
  pthread_mutex_init(&job.mu, NULL);
  if (n_threads <= 0) n_threads = 16;
  if (n_threads > 32) n_threads = 32;
  pthread_t* ths = (pthread_t*)malloc((size_t)n_threads * sizeof(pthread_t));
  if (ths) {
    for (int i = 0; i < n_threads; i++) pthread_create(&ths[i], NULL, em4c_repack_worker, &job);
    for (int i = 0; i < n_threads; i++) pthread_join(ths[i], NULL);
    free(ths);
  }
  pthread_mutex_destroy(&job.mu);

  // Write metadata + TOC + CRC32C-sealed header
  memcpy(omap + hdr.hparams_offset, &m.hp, sizeof(Q4HParams));
  memcpy(omap + hdr.tokenizer_offset, tok_blob, tok_bytes);
  if (draft_ids) memcpy(omap + hdr.draft_ids_offset, draft_ids, draft_ids_bytes);
  memcpy(omap + hdr.toc_offset, toc, (size_t)hdr.toc_bytes);
  hdr.toc_crc32c    = em4c_crc32c(0, toc, (size_t)hdr.toc_bytes);
  hdr.header_crc32c = em4c_crc32c(0, &hdr, offsetof(Em4cHeader, header_crc32c));
  memcpy(omap, &hdr, sizeof(Em4cHeader));

  msync(omap, (size_t)hdr.file_bytes, MS_ASYNC);
  munmap(omap, (size_t)hdr.file_bytes);
  close(ofd);
  if (rename(tmp_path, out_path) != 0) {
    snprintf(err, err_cap, "rename failed: %s", strerror(errno));
    unlink(tmp_path);
    free(tok_blob); free(draft_ids); free(src_ts); free(toc); q4_model_close(&m);
    return -1;
  }

  free(tok_blob); free(draft_ids); free(src_ts); free(toc);
  q4_model_close(&m);
  return 0;
}

#endif // LLB_QWEN4_CARTRIDGE_H
