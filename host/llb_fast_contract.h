// host/llb_fast_contract.h — Start-Elite Runtime Dispatch Accounting & Contract
// Pure C11 / C23 / C++17 / ObjC++ header. ZERO CUDA/Vulkan/Metal/POSIX headers.
//
// Shared by CUDA (`llb_common_cuda_serve.h`, `llb_common_cuda_r8.h`), Vulkan,
// and generated Metal (`metal_serve_r9.py`) serving code.
//
// Design invariants (Astra Start-Elite Spec Section 1.1):
//   - Zero global mutable state: embed `LlbFastContract` per runtime/engine.
//   - Zero overhead during CUDA Graph replay: record dispatch records at eager
//     launch and graph-capture time ONLY (NO host callbacks inside CUDA graphs).
//     On replay, call `llb_fast_contract_account_graph_replay()` once per
//     `cuGraphLaunch` to add the pre-validated graph manifest counts in O(1).
//   - Production fast mode returns `LLB_ERR_FAST_CONTRACT` on any contract
//     violation. Explicit `--allow-slow` (`allow_slow=1`) is diagnostic-only and
//     permanently marks `keep_eligible = false` in `dispatch.json`.
//   - Preserves `--exact` (`exact_mode=1`) strictly as the numerical oracle.
#ifndef LLB_FAST_CONTRACT_H
#define LLB_FAST_CONTRACT_H

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Frozen Error Codes -----------------------------------------------------
#ifndef LLB_ERR_FAST_CONTRACT
#define LLB_ERR_FAST_CONTRACT (-73)
#endif

#ifndef LLB_ERR_UNSUPPORTED_FAST_SHAPE
#define LLB_ERR_UNSUPPORTED_FAST_SHAPE (-74)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LLB_FC_INLINE static inline __attribute__((unused))
#else
#define LLB_FC_INLINE static inline
#endif

// ---- Capacity Limits (fixed-size, zero heap allocation) ---------------------
#ifndef LLB_FAST_CONTRACT_MAX_RECORDS
#define LLB_FAST_CONTRACT_MAX_RECORDS 4096u
#endif

#ifndef LLB_FAST_CONTRACT_MAX_KERNELS
#define LLB_FAST_CONTRACT_MAX_KERNELS 256u
#endif

#ifndef LLB_FAST_CONTRACT_MAX_GRAPHS
#define LLB_FAST_CONTRACT_MAX_GRAPHS 32u
#endif

#ifndef LLB_FAST_CONTRACT_MAX_EQUIV
#define LLB_FAST_CONTRACT_MAX_EQUIV 64u
#endif

// ---- Canonical Dispatch Tier Enum (exact match to fast_contract.py) ---------
typedef enum {
  FT_DECODE_GEMV = 0,
  FT_SMALL_M = 1,
  FT_MMA16 = 2,
  FT_MMA = 3,
  FT_HMMA = 4,
  FT_IMMA = 5,
  FT_MOE_DECODE = 6,
  FT_MOE_GROUPED = 7,
  FT_FLASH_HMMA = 8,
  FT_FUSED_QKV = 9,
  FT_FUSED_GATE_UP = 10,
  FT_GENERIC = 11,
  FT_COUNT = 12
} LlbFastTier;

// ---- Canonical Op, Quant, M-Bucket, Backend Enums ---------------------------
typedef enum {
  LLB_FOP_LINEAR = 0,
  LLB_FOP_MOE = 1,
  LLB_FOP_ATTENTION = 2,
  LLB_FOP_NORM_ACT = 3,
  LLB_FOP_LM_HEAD = 4,
  LLB_FOP_EMBED = 5,
  LLB_FOP_GDN = 6,
  LLB_FOP_UNKNOWN = 7,
  LLB_FOP_COUNT = 8
} LlbFastOp;

typedef enum {
  LLB_FQUANT_UNKNOWN = 0,
  LLB_FQUANT_F32 = 1,
  LLB_FQUANT_F16 = 2,
  LLB_FQUANT_BF16 = 3,
  LLB_FQUANT_Q4_0 = 4,
  LLB_FQUANT_Q4_1 = 5,
  LLB_FQUANT_Q5_0 = 6,
  LLB_FQUANT_Q5_1 = 7,
  LLB_FQUANT_Q8_0 = 8,
  LLB_FQUANT_Q2_K = 9,
  LLB_FQUANT_Q3_K = 10,
  LLB_FQUANT_Q4_K = 11,
  LLB_FQUANT_Q5_K = 12,
  LLB_FQUANT_Q6_K = 13,
  LLB_FQUANT_IQ4_NL = 14,
  LLB_FQUANT_IQ4_XS = 15,
  LLB_FQUANT_EUQ_H4 = 16,
  LLB_FQUANT_EUQ_LM4 = 17,
  LLB_FQUANT_EUQ_Q3H = 18,
  LLB_FQUANT_EUQ_Q25H = 19,
  LLB_FQUANT_D64 = 20,
  LLB_FQUANT_D128 = 21,
  LLB_FQUANT_D256 = 22,
  LLB_FQUANT_D512 = 23,
  LLB_FQUANT_COUNT = 24
} LlbFastQuant;

typedef enum {
  LLB_FMB_1 = 0,
  LLB_FMB_2_8 = 1,
  LLB_FMB_9_16 = 2,
  LLB_FMB_17_32 = 3,
  LLB_FMB_33_PLUS = 4,
  LLB_FMB_COUNT = 5
} LlbFastMBucket;

typedef enum {
  LLB_FBACKEND_CUDA = 0,
  LLB_FBACKEND_METAL = 1,
  LLB_FBACKEND_VULKAN = 2,
  LLB_FBACKEND_CPU = 3,
  LLB_FBACKEND_COUNT = 4
} LlbFastBackend;

// ---- Core Accounting Structures (Astra Section 1.1) -------------------------
typedef struct {
  uint32_t op, quant, m_bucket, backend;
  uint32_t required_tier, actual_tier;
  uint32_t layer, kernel_id;
  uint64_t calls, logical_rows;
} LlbDispatchRecord;

typedef struct {
  uint64_t launches[FT_COUNT];
  uint64_t prefill_grid_y_m_gemv;
  uint64_t generic_moe;
  uint64_t metal_smallm_missed;
  uint64_t metal_mma16_missed;
  uint64_t flash_hmma_missed;
  uint64_t tensor_core_missed;
  uint64_t unclassified_launches;
  uint64_t required_ops;
  uint64_t covered_ops;
  uint64_t graph_captures;
  uint64_t graph_replays;
  uint64_t graph_recaptures;
  uint64_t eager_graph_fallbacks;
  uint64_t violations;
} LlbFastCounters;

typedef struct {
  uint32_t kernel_id;
  uint32_t declared_tier;
  uint64_t calls;
  char name[96];
} LlbFastKernelEntry;

typedef struct {
  uint32_t op;
  uint32_t quant;
  uint32_t m_bucket;
  uint32_t backend;
  uint32_t equivalent_tier;
} LlbFastEquivEntry;

typedef struct {
  int valid;
  uint32_t bucket_id;
  uint64_t graph_hash;
  uint64_t launches[FT_COUNT];
  uint64_t prefill_grid_y_m_gemv;
  uint64_t generic_moe;
  uint64_t metal_smallm_missed;
  uint64_t metal_mma16_missed;
  uint64_t flash_hmma_missed;
  uint64_t tensor_core_missed;
  uint64_t unclassified_launches;
  uint64_t required_ops;
  uint64_t covered_ops;
  uint64_t violations;
  uint64_t replays;
} LlbFastGraphManifest;

typedef struct {
  int valid;
  uint64_t total_weight_bytes;
  uint32_t euq_converted_tensors;
  char euq_mode[32];
  char manifest_sha256[65];
} LlbFastLoaderManifest;

typedef struct {
  uint32_t backend;
  int allow_slow;
  int exact_mode;
  int in_graph_capture;
  uint32_t active_graph_bucket;
  uint64_t expected_required_ops;
  LlbFastLoaderManifest loader_manifest;
  LlbFastCounters counters;
  LlbDispatchRecord records[LLB_FAST_CONTRACT_MAX_RECORDS];
  uint32_t record_count;
  uint32_t record_overflow;
  LlbFastKernelEntry kernels[LLB_FAST_CONTRACT_MAX_KERNELS];
  uint32_t kernel_count;
  LlbFastEquivEntry equivalents[LLB_FAST_CONTRACT_MAX_EQUIV];
  uint32_t equivalent_count;
  LlbFastGraphManifest graphs[LLB_FAST_CONTRACT_MAX_GRAPHS];
} LlbFastContract;

// ---- String Names & Mapping Helpers -----------------------------------------
LLB_FC_INLINE const char *llb_fast_tier_name(uint32_t tier) {
  static const char *const kNames[FT_COUNT] = {
      "DECODE_GEMV", "SMALL_M",       "MMA16",        "MMA",
      "HMMA",        "IMMA",          "MOE_DECODE",   "MOE_GROUPED",
      "FLASH_HMMA",  "FUSED_QKV",     "FUSED_GATE_UP", "GENERIC"};
  return (tier < (uint32_t)FT_COUNT) ? kNames[tier] : "UNKNOWN";
}

LLB_FC_INLINE const char *llb_fast_op_name(uint32_t op) {
  static const char *const kNames[LLB_FOP_COUNT] = {
      "linear",  "moe",   "attention", "norm_act",
      "lm_head", "embed", "gdn",       "unknown"};
  return (op < (uint32_t)LLB_FOP_COUNT) ? kNames[op] : "unknown";
}

LLB_FC_INLINE const char *llb_fast_quant_name(uint32_t q) {
  static const char *const kNames[LLB_FQUANT_COUNT] = {
      "UNKNOWN", "F32",    "F16",    "BF16",   "Q4_0",   "Q4_1",
      "Q5_0",    "Q5_1",   "Q8_0",   "Q2_K",   "Q3_K",   "Q4_K",
      "Q5_K",    "Q6_K",   "IQ4_NL", "IQ4_XS", "h4",     "lm4",
      "q3h",     "q25h",   "D64",    "D128",   "D256",   "D512"};
  return (q < (uint32_t)LLB_FQUANT_COUNT) ? kNames[q] : "UNKNOWN";
}

LLB_FC_INLINE const char *llb_fast_m_bucket_name(uint32_t mb) {
  static const char *const kNames[LLB_FMB_COUNT] = {
      "1", "2:8", "9:16", "17:32", "33+"};
  return (mb < (uint32_t)LLB_FMB_COUNT) ? kNames[mb] : "unknown";
}

LLB_FC_INLINE const char *llb_fast_backend_name(uint32_t b) {
  static const char *const kNames[LLB_FBACKEND_COUNT] = {
      "cuda", "metal", "vulkan", "cpu"};
  return (b < (uint32_t)LLB_FBACKEND_COUNT) ? kNames[b] : "unknown";
}

LLB_FC_INLINE uint32_t llb_fast_m_bucket(uint32_t m) {
  if (m <= 1u)
    return (uint32_t)LLB_FMB_1;
  if (m <= 8u)
    return (uint32_t)LLB_FMB_2_8;
  if (m <= 16u)
    return (uint32_t)LLB_FMB_9_16;
  if (m <= 32u)
    return (uint32_t)LLB_FMB_17_32;
  return (uint32_t)LLB_FMB_33_PLUS;
}

LLB_FC_INLINE uint32_t llb_fast_quant_from_ggml_ty(uint32_t ggml_ty) {
  switch (ggml_ty) {
  case 0u:   return (uint32_t)LLB_FQUANT_F32;
  case 1u:   return (uint32_t)LLB_FQUANT_F16;
  case 2u:   return (uint32_t)LLB_FQUANT_Q4_0;
  case 3u:   return (uint32_t)LLB_FQUANT_Q4_1;
  case 6u:   return (uint32_t)LLB_FQUANT_Q5_0;
  case 7u:   return (uint32_t)LLB_FQUANT_Q5_1;
  case 8u:   return (uint32_t)LLB_FQUANT_Q8_0;
  case 108u: return (uint32_t)LLB_FQUANT_Q8_0;
  case 10u:  return (uint32_t)LLB_FQUANT_Q2_K;
  case 11u:  return (uint32_t)LLB_FQUANT_Q3_K;
  case 12u:  return (uint32_t)LLB_FQUANT_Q4_K;
  case 13u:  return (uint32_t)LLB_FQUANT_Q5_K;
  case 14u:  return (uint32_t)LLB_FQUANT_Q6_K;
  case 20u:  return (uint32_t)LLB_FQUANT_IQ4_NL;
  case 23u:  return (uint32_t)LLB_FQUANT_IQ4_XS;
  case 30u:  return (uint32_t)LLB_FQUANT_BF16;
  case 120u: return (uint32_t)LLB_FQUANT_EUQ_H4;
  case 121u: return (uint32_t)LLB_FQUANT_EUQ_Q3H;
  case 122u: return (uint32_t)LLB_FQUANT_EUQ_LM4;
  case 123u: return (uint32_t)LLB_FQUANT_EUQ_Q25H;
  default:   return (uint32_t)LLB_FQUANT_UNKNOWN;
  }
}

LLB_FC_INLINE uint32_t llb_fast_quant_from_head_dim(uint32_t head_dim) {
  switch (head_dim) {
  case 64u:  return (uint32_t)LLB_FQUANT_D64;
  case 128u: return (uint32_t)LLB_FQUANT_D128;
  case 256u: return (uint32_t)LLB_FQUANT_D256;
  case 512u: return (uint32_t)LLB_FQUANT_D512;
  default:   return (uint32_t)LLB_FQUANT_UNKNOWN;
  }
}

// Deterministic FNV-1a 32-bit kernel ID (never returns 0 for non-empty names).
LLB_FC_INLINE uint32_t llb_fast_kernel_id_hash(const char *name) {
  if (!name || !name[0])
    return 0u;
  uint32_t h = 2166136261u;
  for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
    h ^= (uint32_t)(*p);
    h *= 16777619u;
  }
  return (h == 0u) ? 1u : h;
}

LLB_FC_INLINE uint64_t llb_fast_fnv1a64_mix(uint64_t h, uint64_t v) {
  for (unsigned i = 0u; i < 8u; ++i) {
    h ^= (v >> (i * 8u)) & 0xFFull;
    h *= 1099511628211ull;
  }
  return h;
}

// ---- Lifecycle & Kernel Registry --------------------------------------------
LLB_FC_INLINE void llb_fast_contract_init(LlbFastContract *fc, uint32_t backend,
                                          int allow_slow, int exact_mode) {
  if (!fc)
    return;
  memset(fc, 0, sizeof(*fc));
  fc->backend = backend;
  fc->allow_slow = allow_slow ? 1 : 0;
  fc->exact_mode = exact_mode ? 1 : 0;
}

LLB_FC_INLINE void llb_fast_contract_set_expected_ops(LlbFastContract *fc,
                                                      uint64_t expected_ops) {
  if (!fc)
    return;
  fc->expected_required_ops = expected_ops;
}

LLB_FC_INLINE void llb_fast_contract_expect_op(LlbFastContract *fc,
                                               uint64_t logical_ops) {
  if (!fc)
    return;
  fc->expected_required_ops += (logical_ops > 0ull) ? logical_ops : 1ull;
}

LLB_FC_INLINE void llb_fast_contract_set_loader_manifest_ex(
    LlbFastContract *fc, uint64_t total_weight_bytes,
    uint32_t euq_converted_tensors, const char *euq_mode,
    const char *manifest_sha256) {
  if (!fc)
    return;
  memset(&fc->loader_manifest, 0, sizeof(fc->loader_manifest));
  fc->loader_manifest.valid = 1;
  fc->loader_manifest.total_weight_bytes = total_weight_bytes;
  fc->loader_manifest.euq_converted_tensors = euq_converted_tensors;
  if (euq_mode && euq_mode[0]) {
    size_t n = strlen(euq_mode);
    if (n >= sizeof(fc->loader_manifest.euq_mode))
      n = sizeof(fc->loader_manifest.euq_mode) - 1u;
    memcpy(fc->loader_manifest.euq_mode, euq_mode, n);
    fc->loader_manifest.euq_mode[n] = '\0';
  }
  if (manifest_sha256 && manifest_sha256[0]) {
    size_t n = strlen(manifest_sha256);
    if (n >= sizeof(fc->loader_manifest.manifest_sha256))
      n = sizeof(fc->loader_manifest.manifest_sha256) - 1u;
    memcpy(fc->loader_manifest.manifest_sha256, manifest_sha256, n);
    fc->loader_manifest.manifest_sha256[n] = '\0';
  }
}

LLB_FC_INLINE void llb_fast_contract_set_loader_manifest(
    LlbFastContract *fc, uint64_t total_weight_bytes,
    uint32_t euq_converted_tensors, const char *manifest_sha256) {
  llb_fast_contract_set_loader_manifest_ex(
      fc, total_weight_bytes, euq_converted_tensors, NULL, manifest_sha256);
}

LLB_FC_INLINE uint32_t llb_fast_contract_register_kernel(LlbFastContract *fc,
                                                         const char *name,
                                                         uint32_t tier) {
  if (!fc || !name || !name[0] || tier >= (uint32_t)FT_COUNT)
    return 0u;
  uint32_t kid = llb_fast_kernel_id_hash(name);
  for (uint32_t i = 0u; i < fc->kernel_count; ++i) {
    if (fc->kernels[i].kernel_id == kid &&
        strcmp(fc->kernels[i].name, name) == 0) {
      fc->kernels[i].declared_tier = tier;
      return kid;
    }
  }
  if (fc->kernel_count < LLB_FAST_CONTRACT_MAX_KERNELS) {
    LlbFastKernelEntry *e = &fc->kernels[fc->kernel_count++];
    e->kernel_id = kid;
    e->declared_tier = tier;
    e->calls = 0ull;
    size_t n = strlen(name);
    if (n >= sizeof(e->name))
      n = sizeof(e->name) - 1u;
    memcpy(e->name, name, n);
    e->name[n] = '\0';
  }
  return kid;
}

LLB_FC_INLINE LlbFastKernelEntry *
llb_fast_contract_find_kernel_mut(LlbFastContract *fc, uint32_t kernel_id) {
  if (!fc || kernel_id == 0u)
    return NULL;
  for (uint32_t i = 0u; i < fc->kernel_count; ++i) {
    if (fc->kernels[i].kernel_id == kernel_id)
      return &fc->kernels[i];
  }
  return NULL;
}

LLB_FC_INLINE uint32_t
llb_fast_contract_unused_kernel_count(const LlbFastContract *fc) {
  if (!fc)
    return 0u;
  uint32_t unused = 0u;
  for (uint32_t i = 0u; i < fc->kernel_count; ++i) {
    if (fc->kernels[i].declared_tier != (uint32_t)FT_GENERIC &&
        fc->kernels[i].calls == 0ull) {
      unused++;
    }
  }
  return unused;
}

LLB_FC_INLINE const char *
llb_fast_contract_kernel_name(const LlbFastContract *fc, uint32_t kernel_id) {
  if (!fc || kernel_id == 0u)
    return "";
  for (uint32_t i = 0u; i < fc->kernel_count; ++i) {
    if (fc->kernels[i].kernel_id == kernel_id)
      return fc->kernels[i].name;
  }
  return "";
}

LLB_FC_INLINE int llb_fast_contract_kernel_is_registered(
    const LlbFastContract *fc, uint32_t kernel_id) {
  if (!fc || kernel_id == 0u)
    return 0;
  for (uint32_t i = 0u; i < fc->kernel_count; ++i) {
    if (fc->kernels[i].kernel_id == kernel_id)
      return 1;
  }
  return 0;
}

// Register an explicitly qualified equivalent accelerated tier (NEVER allows
// FT_GENERIC, and NEVER allows FT_DECODE_GEMV on prefill M >= 2).
LLB_FC_INLINE int llb_fast_contract_register_equivalent(
    LlbFastContract *fc, uint32_t op, uint32_t quant, uint32_t m_bucket,
    uint32_t backend, uint32_t equivalent_tier) {
  if (!fc || equivalent_tier >= (uint32_t)FT_COUNT ||
      equivalent_tier == (uint32_t)FT_GENERIC) {
    return LLB_ERR_FAST_CONTRACT;
  }
  if (op == (uint32_t)LLB_FOP_LINEAR && m_bucket != (uint32_t)LLB_FMB_1 &&
      equivalent_tier == (uint32_t)FT_DECODE_GEMV) {
    return LLB_ERR_FAST_CONTRACT;
  }
  for (uint32_t i = 0u; i < fc->equivalent_count; ++i) {
    const LlbFastEquivEntry *e = &fc->equivalents[i];
    if (e->op == op && e->quant == quant && e->m_bucket == m_bucket &&
        e->backend == backend && e->equivalent_tier == equivalent_tier) {
      return 0;
    }
  }
  if (fc->equivalent_count >= LLB_FAST_CONTRACT_MAX_EQUIV)
    return LLB_ERR_FAST_CONTRACT;
  LlbFastEquivEntry *dst = &fc->equivalents[fc->equivalent_count++];
  dst->op = op;
  dst->quant = quant;
  dst->m_bucket = m_bucket;
  dst->backend = backend;
  dst->equivalent_tier = equivalent_tier;
  return 0;
}

// ---- Canonical Policy Table (1:1 mirror of fast_contract.py REQUIRED) -------
LLB_FC_INLINE int llb_fast_quant_is_euq(uint32_t q) {
  return (q == (uint32_t)LLB_FQUANT_EUQ_H4 ||
          q == (uint32_t)LLB_FQUANT_EUQ_LM4 ||
          q == (uint32_t)LLB_FQUANT_EUQ_Q3H ||
          q == (uint32_t)LLB_FQUANT_EUQ_Q25H)
             ? 1
             : 0;
}

LLB_FC_INLINE int llb_fast_quant_is_ext(uint32_t q) {
  return (q == (uint32_t)LLB_FQUANT_Q5_0 || q == (uint32_t)LLB_FQUANT_Q5_1 ||
          q == (uint32_t)LLB_FQUANT_IQ4_NL || q == (uint32_t)LLB_FQUANT_IQ4_XS)
             ? 1
             : 0;
}

LLB_FC_INLINE int llb_fast_quant_is_native_core(uint32_t q) {
  return (q == (uint32_t)LLB_FQUANT_Q4_K || q == (uint32_t)LLB_FQUANT_Q5_K ||
          q == (uint32_t)LLB_FQUANT_Q6_K || q == (uint32_t)LLB_FQUANT_Q8_0)
             ? 1
             : 0;
}

LLB_FC_INLINE int llb_fast_quant_is_native_or_euq(uint32_t q) {
  return (llb_fast_quant_is_native_core(q) || llb_fast_quant_is_ext(q) ||
          llb_fast_quant_is_euq(q))
             ? 1
             : 0;
}

LLB_FC_INLINE int llb_fast_quant_is_vk_extra_dense(uint32_t q) {
  return (q == (uint32_t)LLB_FQUANT_Q4_0 || q == (uint32_t)LLB_FQUANT_F16 ||
          q == (uint32_t)LLB_FQUANT_BF16)
             ? 1
             : 0;
}

LLB_FC_INLINE int llb_fast_quant_is_attn_hd(uint32_t q) {
  return (q == (uint32_t)LLB_FQUANT_D64 || q == (uint32_t)LLB_FQUANT_D128 ||
          q == (uint32_t)LLB_FQUANT_D256 || q == (uint32_t)LLB_FQUANT_D512)
             ? 1
             : 0;
}

// Returns required LlbFastTier for (op, quant, m_bucket, backend), or
// FT_COUNT if no specific accelerated tier is mandated for this tuple.
LLB_FC_INLINE uint32_t llb_fast_contract_required_tier(uint32_t op,
                                                       uint32_t quant,
                                                       uint32_t m_bucket,
                                                       uint32_t backend) {
  const int is_pp = (m_bucket != (uint32_t)LLB_FMB_1);
  if (op == (uint32_t)LLB_FOP_LINEAR || op == (uint32_t)LLB_FOP_LM_HEAD) {
    if (backend == (uint32_t)LLB_FBACKEND_CUDA) {
      if (!is_pp && llb_fast_quant_is_native_or_euq(quant))
        return (uint32_t)FT_DECODE_GEMV;
      if (is_pp && llb_fast_quant_is_ext(quant))
        return (uint32_t)FT_HMMA;
      if (is_pp && (llb_fast_quant_is_euq(quant) ||
                    llb_fast_quant_is_native_core(quant)))
        return (uint32_t)FT_IMMA;
    } else if (backend == (uint32_t)LLB_FBACKEND_METAL) {
      if (!is_pp && llb_fast_quant_is_native_or_euq(quant))
        return (uint32_t)FT_DECODE_GEMV;
      if (llb_fast_quant_is_euq(quant)) {
        if (m_bucket == (uint32_t)LLB_FMB_2_8)
          return (uint32_t)FT_SMALL_M;
        if (m_bucket == (uint32_t)LLB_FMB_9_16)
          return (uint32_t)FT_MMA16;
        if (m_bucket == (uint32_t)LLB_FMB_17_32 ||
            m_bucket == (uint32_t)LLB_FMB_33_PLUS)
          return (uint32_t)FT_MMA;
      }
      if (quant == (uint32_t)LLB_FQUANT_Q4_K &&
          m_bucket == (uint32_t)LLB_FMB_2_8) {
        return (uint32_t)FT_SMALL_M;
      }
      if (llb_fast_quant_is_native_core(quant) &&
          (m_bucket == (uint32_t)LLB_FMB_9_16 ||
           m_bucket == (uint32_t)LLB_FMB_17_32 ||
           m_bucket == (uint32_t)LLB_FMB_33_PLUS)) {
        return (uint32_t)FT_MMA;
      }
    } else if (backend == (uint32_t)LLB_FBACKEND_VULKAN) {
      if (!is_pp && (llb_fast_quant_is_native_or_euq(quant) ||
                     llb_fast_quant_is_vk_extra_dense(quant)))
        return (uint32_t)FT_DECODE_GEMV;
      if (llb_fast_quant_is_euq(quant)) {
        if (m_bucket == (uint32_t)LLB_FMB_2_8)
          return (uint32_t)FT_SMALL_M;
        if (is_pp)
          return (uint32_t)FT_IMMA;
      }
      if (is_pp && (llb_fast_quant_is_native_core(quant) ||
                    llb_fast_quant_is_ext(quant) ||
                    llb_fast_quant_is_vk_extra_dense(quant)))
        return (uint32_t)FT_HMMA;
    }
  } else if (op == (uint32_t)LLB_FOP_MOE) {
    if ((backend == (uint32_t)LLB_FBACKEND_CUDA ||
         backend == (uint32_t)LLB_FBACKEND_VULKAN) &&
        llb_fast_quant_is_native_or_euq(quant)) {
      return is_pp ? (uint32_t)FT_MOE_GROUPED : (uint32_t)FT_MOE_DECODE;
    }
    if (backend == (uint32_t)LLB_FBACKEND_METAL &&
        llb_fast_quant_is_native_or_euq(quant)) {
      if (m_bucket == (uint32_t)LLB_FMB_1 ||
          m_bucket == (uint32_t)LLB_FMB_2_8 ||
          m_bucket == (uint32_t)LLB_FMB_9_16) {
        return (uint32_t)FT_MOE_DECODE;
      }
      return (uint32_t)FT_MOE_GROUPED;
    }
  } else if (op == (uint32_t)LLB_FOP_ATTENTION) {
    if ((backend == (uint32_t)LLB_FBACKEND_CUDA ||
         backend == (uint32_t)LLB_FBACKEND_METAL ||
         backend == (uint32_t)LLB_FBACKEND_VULKAN) &&
        is_pp && llb_fast_quant_is_attn_hd(quant)) {
      return (uint32_t)FT_FLASH_HMMA;
    }
  }
  return (uint32_t)FT_COUNT;
}

LLB_FC_INLINE int llb_fast_tier_is_tensor_core(uint32_t tier) {
  return (tier == (uint32_t)FT_HMMA || tier == (uint32_t)FT_IMMA ||
          tier == (uint32_t)FT_MMA || tier == (uint32_t)FT_MMA16 ||
          tier == (uint32_t)FT_MOE_GROUPED ||
          tier == (uint32_t)FT_FLASH_HMMA)
             ? 1
             : 0;
}

LLB_FC_INLINE int llb_fast_contract_tier_satisfies(
    const LlbFastContract *fc, uint32_t op, uint32_t quant, uint32_t m_bucket,
    uint32_t backend, uint32_t required_tier, uint32_t actual_tier) {
  if (actual_tier >= (uint32_t)FT_COUNT)
    return 0;
  if (required_tier == (uint32_t)FT_COUNT)
    return (actual_tier != (uint32_t)FT_GENERIC) ? 1 : 0;
  if (actual_tier == required_tier)
    return 1;
  if (actual_tier == (uint32_t)FT_GENERIC)
    return 0;
  // Fused linear ops (QKV / Gate+Up) cover linear tiers when not generic.
  if ((op == (uint32_t)LLB_FOP_LINEAR || op == (uint32_t)LLB_FOP_LM_HEAD) &&
      (actual_tier == (uint32_t)FT_FUSED_QKV ||
       actual_tier == (uint32_t)FT_FUSED_GATE_UP)) {
    if (required_tier == (uint32_t)FT_DECODE_GEMV ||
        required_tier == (uint32_t)FT_HMMA ||
        required_tier == (uint32_t)FT_IMMA ||
        required_tier == (uint32_t)FT_SMALL_M ||
        required_tier == (uint32_t)FT_MMA16 ||
        required_tier == (uint32_t)FT_MMA) {
      return 1;
    }
  }
  // IMMA satisfies HMMA (and Vulkan 2:8 SMALL_M) on CUDA & Vulkan linear prefill.
  if ((backend == (uint32_t)LLB_FBACKEND_CUDA ||
       backend == (uint32_t)LLB_FBACKEND_VULKAN) &&
      required_tier == (uint32_t)FT_HMMA &&
      actual_tier == (uint32_t)FT_IMMA) {
    return 1;
  }
  if (backend == (uint32_t)LLB_FBACKEND_VULKAN &&
      required_tier == (uint32_t)FT_SMALL_M &&
      actual_tier == (uint32_t)FT_IMMA) {
    return 1;
  }
  // Explicit capability-registered equivalents.
  if (fc) {
    for (uint32_t i = 0u; i < fc->equivalent_count; ++i) {
      const LlbFastEquivEntry *e = &fc->equivalents[i];
      if (e->op == op && e->quant == quant && e->m_bucket == m_bucket &&
          e->backend == backend && e->equivalent_tier == actual_tier) {
        return 1;
      }
    }
  }
  return 0;
}

// ---- Graph Capture / Replay Helpers (ZERO host callbacks inside graphs!) ----
LLB_FC_INLINE int llb_fast_contract_begin_graph_capture(LlbFastContract *fc,
                                                        uint32_t bucket_id) {
  if (!fc || bucket_id >= LLB_FAST_CONTRACT_MAX_GRAPHS)
    return LLB_ERR_FAST_CONTRACT;
  LlbFastGraphManifest *gm = &fc->graphs[bucket_id];
  int was_valid = gm->valid;
  uint64_t prev_replays = gm->replays;
  memset(gm, 0, sizeof(*gm));
  gm->bucket_id = bucket_id;
  gm->graph_hash = 14695981039346656037ull;
  gm->replays = prev_replays;
  if (was_valid) {
    fc->counters.graph_recaptures++;
    fc->counters.violations++;
  }
  fc->in_graph_capture = 1;
  fc->active_graph_bucket = bucket_id;
  return 0;
}

LLB_FC_INLINE int llb_fast_contract_end_graph_capture(LlbFastContract *fc,
                                                      uint32_t bucket_id) {
  if (!fc || bucket_id >= LLB_FAST_CONTRACT_MAX_GRAPHS ||
      !fc->in_graph_capture || fc->active_graph_bucket != bucket_id) {
    return LLB_ERR_FAST_CONTRACT;
  }
  LlbFastGraphManifest *gm = &fc->graphs[bucket_id];
  gm->valid = 1;
  fc->in_graph_capture = 0;
  fc->counters.graph_captures++;
  if (gm->violations > 0ull && !fc->allow_slow && !fc->exact_mode)
    return LLB_ERR_FAST_CONTRACT;
  return 0;
}

// O(1) CPU-side replay accounting called once per `cuGraphLaunch` (outside graph).
LLB_FC_INLINE int llb_fast_contract_account_graph_replay(LlbFastContract *fc,
                                                         uint32_t bucket_id,
                                                         uint64_t calls) {
  if (!fc || bucket_id >= LLB_FAST_CONTRACT_MAX_GRAPHS || calls == 0ull)
    return LLB_ERR_FAST_CONTRACT;
  LlbFastGraphManifest *gm = &fc->graphs[bucket_id];
  if (!gm->valid) {
    fc->counters.eager_graph_fallbacks += calls;
    fc->counters.violations += calls;
    return (fc->allow_slow || fc->exact_mode) ? 0 : LLB_ERR_FAST_CONTRACT;
  }
  gm->replays += calls;
  fc->counters.graph_replays += calls;
  for (uint32_t t = 0u; t < (uint32_t)FT_COUNT; ++t) {
    fc->counters.launches[t] += gm->launches[t] * calls;
  }
  fc->counters.prefill_grid_y_m_gemv += gm->prefill_grid_y_m_gemv * calls;
  fc->counters.generic_moe += gm->generic_moe * calls;
  fc->counters.metal_smallm_missed += gm->metal_smallm_missed * calls;
  fc->counters.metal_mma16_missed += gm->metal_mma16_missed * calls;
  fc->counters.flash_hmma_missed += gm->flash_hmma_missed * calls;
  fc->counters.tensor_core_missed += gm->tensor_core_missed * calls;
  fc->counters.unclassified_launches += gm->unclassified_launches * calls;
  fc->counters.required_ops += gm->required_ops * calls;
  fc->counters.covered_ops += gm->covered_ops * calls;
  fc->counters.violations += gm->violations * calls;
  if (gm->violations > 0ull && !fc->allow_slow && !fc->exact_mode)
    return LLB_ERR_FAST_CONTRACT;
  return 0;
}

LLB_FC_INLINE int llb_fast_contract_record_graph_fallback(LlbFastContract *fc,
                                                          uint32_t m) {
  (void)m;
  if (!fc)
    return LLB_ERR_FAST_CONTRACT;
  fc->counters.eager_graph_fallbacks++;
  fc->counters.violations++;
  return (fc->allow_slow || fc->exact_mode) ? 0 : LLB_ERR_FAST_CONTRACT;
}

// ---- Core Dispatch Recorder (eager & capture-time only) ---------------------
LLB_FC_INLINE int llb_fast_contract_record(LlbFastContract *fc, uint32_t op,
                                           uint32_t quant, uint32_t m_rows,
                                           uint32_t actual_tier, uint32_t layer,
                                           uint32_t kernel_id,
                                           uint32_t logical_ops_covered) {
  if (!fc)
    return LLB_ERR_FAST_CONTRACT;
  const uint32_t m_bucket = llb_fast_m_bucket(m_rows);
  const uint32_t backend = fc->backend;
  const uint32_t required_tier =
      llb_fast_contract_required_tier(op, quant, m_bucket, backend);
  const uint64_t cov_units =
      (logical_ops_covered > 0u) ? (uint64_t)logical_ops_covered : 1ull;

  int ok = 1;
  uint64_t inc_prefill_gemv = 0ull;
  uint64_t inc_generic_moe = 0ull;
  uint64_t inc_metal_sm = 0ull;
  uint64_t inc_metal_m16 = 0ull;
  uint64_t inc_flash_hmma = 0ull;
  uint64_t inc_tc_missed = 0ull;
  uint64_t inc_unclassified = 0ull;

  if (actual_tier >= (uint32_t)FT_COUNT || kernel_id == 0u) {
    inc_unclassified = 1ull;
    ok = 0;
  } else if (fc->kernel_count > 0u) {
    LlbFastKernelEntry *ke = llb_fast_contract_find_kernel_mut(fc, kernel_id);
    if (!ke || ke->declared_tier != actual_tier) {
      inc_unclassified = 1ull;
      ok = 0;
    } else {
      ke->calls += 1ull;
    }
  }

  const int satisfied = llb_fast_contract_tier_satisfies(
      fc, op, quant, m_bucket, backend, required_tier, actual_tier);
  if (!satisfied) {
    ok = 0;
    if ((op == (uint32_t)LLB_FOP_LINEAR || op == (uint32_t)LLB_FOP_LM_HEAD) &&
        m_bucket != (uint32_t)LLB_FMB_1 &&
        (actual_tier == (uint32_t)FT_DECODE_GEMV ||
         actual_tier == (uint32_t)FT_GENERIC)) {
      inc_prefill_gemv = 1ull;
    }
    if (op == (uint32_t)LLB_FOP_MOE &&
        (actual_tier == (uint32_t)FT_GENERIC ||
         actual_tier == (uint32_t)FT_DECODE_GEMV)) {
      inc_generic_moe = 1ull;
    }
    if (backend == (uint32_t)LLB_FBACKEND_METAL &&
        required_tier == (uint32_t)FT_SMALL_M) {
      inc_metal_sm = 1ull;
    }
    if (backend == (uint32_t)LLB_FBACKEND_METAL &&
        required_tier == (uint32_t)FT_MMA16) {
      inc_metal_m16 = 1ull;
    }
    if (required_tier == (uint32_t)FT_FLASH_HMMA) {
      inc_flash_hmma = 1ull;
    }
    if (llb_fast_tier_is_tensor_core(required_tier) &&
        !llb_fast_tier_is_tensor_core(actual_tier)) {
      inc_tc_missed = 1ull;
    }
  }

  const uint64_t req_units =
      (required_tier != (uint32_t)FT_COUNT) ? cov_units : 0ull;
  const uint64_t sat_units = (req_units > 0ull && ok) ? cov_units : 0ull;
  const uint64_t viol_units = ok ? 0ull : 1ull;

  // Record/merge compact dispatch record keyed by (op,quant,m_bucket,backend,
  // required_tier,actual_tier,layer,kernel_id).
  uint32_t req_rec =
      (required_tier < (uint32_t)FT_COUNT) ? required_tier : (uint32_t)FT_GENERIC;
  uint32_t act_rec =
      (actual_tier < (uint32_t)FT_COUNT) ? actual_tier : (uint32_t)FT_GENERIC;
  int merged = 0;
  for (uint32_t i = 0u; i < fc->record_count; ++i) {
    LlbDispatchRecord *r = &fc->records[i];
    if (r->op == op && r->quant == quant && r->m_bucket == m_bucket &&
        r->backend == backend && r->required_tier == req_rec &&
        r->actual_tier == act_rec && r->layer == layer &&
        r->kernel_id == kernel_id) {
      r->calls += 1ull;
      r->logical_rows += (uint64_t)m_rows * cov_units;
      merged = 1;
      break;
    }
  }
  if (!merged) {
    if (fc->record_count < LLB_FAST_CONTRACT_MAX_RECORDS) {
      LlbDispatchRecord *r = &fc->records[fc->record_count++];
      r->op = op;
      r->quant = quant;
      r->m_bucket = m_bucket;
      r->backend = backend;
      r->required_tier = req_rec;
      r->actual_tier = act_rec;
      r->layer = layer;
      r->kernel_id = kernel_id;
      r->calls = 1ull;
      r->logical_rows = (uint64_t)m_rows * cov_units;
    } else {
      fc->record_overflow++;
    }
  }

  if (fc->in_graph_capture &&
      fc->active_graph_bucket < LLB_FAST_CONTRACT_MAX_GRAPHS) {
    // Capture-time accounting goes into the graph manifest; replay adds it in O(1).
    LlbFastGraphManifest *gm = &fc->graphs[fc->active_graph_bucket];
    if (actual_tier < (uint32_t)FT_COUNT)
      gm->launches[actual_tier] += 1ull;
    gm->prefill_grid_y_m_gemv += inc_prefill_gemv;
    gm->generic_moe += inc_generic_moe;
    gm->metal_smallm_missed += inc_metal_sm;
    gm->metal_mma16_missed += inc_metal_m16;
    gm->flash_hmma_missed += inc_flash_hmma;
    gm->tensor_core_missed += inc_tc_missed;
    gm->unclassified_launches += inc_unclassified;
    gm->required_ops += req_units;
    gm->covered_ops += sat_units;
    gm->violations += viol_units;
    uint64_t sig = ((uint64_t)op << 48) | ((uint64_t)quant << 40) |
                   ((uint64_t)m_bucket << 32) | ((uint64_t)act_rec << 24) |
                   ((uint64_t)(layer & 0xFFu) << 16) |
                   (uint64_t)(kernel_id & 0xFFFFu);
    gm->graph_hash = llb_fast_fnv1a64_mix(gm->graph_hash, sig);
    gm->graph_hash = llb_fast_fnv1a64_mix(gm->graph_hash, (uint64_t)kernel_id);
  } else {
    if (actual_tier < (uint32_t)FT_COUNT)
      fc->counters.launches[actual_tier] += 1ull;
    fc->counters.prefill_grid_y_m_gemv += inc_prefill_gemv;
    fc->counters.generic_moe += inc_generic_moe;
    fc->counters.metal_smallm_missed += inc_metal_sm;
    fc->counters.metal_mma16_missed += inc_metal_m16;
    fc->counters.flash_hmma_missed += inc_flash_hmma;
    fc->counters.tensor_core_missed += inc_tc_missed;
    fc->counters.unclassified_launches += inc_unclassified;
    fc->counters.required_ops += req_units;
    fc->counters.covered_ops += sat_units;
    fc->counters.violations += viol_units;
  }

  if (!ok && !fc->allow_slow && !fc->exact_mode)
    return LLB_ERR_FAST_CONTRACT;
  return 0;
}

// ---- Final Contract Gate Check ----------------------------------------------
LLB_FC_INLINE int llb_fast_contract_check(const LlbFastContract *fc) {
  if (!fc)
    return LLB_ERR_FAST_CONTRACT;
  const LlbFastCounters *c = &fc->counters;
  if (fc->allow_slow || fc->exact_mode)
    return LLB_ERR_FAST_CONTRACT;
  if (c->required_ops == 0ull || c->covered_ops != c->required_ops)
    return LLB_ERR_FAST_CONTRACT;
  if (fc->expected_required_ops == 0ull ||
      c->covered_ops != fc->expected_required_ops ||
      c->required_ops != fc->expected_required_ops) {
    return LLB_ERR_FAST_CONTRACT;
  }
  if (fc->record_overflow != 0u)
    return LLB_ERR_FAST_CONTRACT;
  if (c->violations != 0ull || c->prefill_grid_y_m_gemv != 0ull ||
      c->generic_moe != 0ull || c->metal_smallm_missed != 0ull ||
      c->metal_mma16_missed != 0ull || c->flash_hmma_missed != 0ull ||
      c->tensor_core_missed != 0ull || c->unclassified_launches != 0ull ||
      c->graph_recaptures != 0ull || c->eager_graph_fallbacks != 0ull) {
    return LLB_ERR_FAST_CONTRACT;
  }
  for (uint32_t i = 0u; i < fc->record_count; ++i) {
    if (fc->records[i].actual_tier == (uint32_t)FT_GENERIC)
      return LLB_ERR_FAST_CONTRACT;
  }
  return 0;
}

// ---- JSON Serialization (`dispatch.json`) -----------------------------------
LLB_FC_INLINE void llb_fast_contract_fprint_escaped(FILE *fp, const char *s) {
  fputc('"', fp);
  if (s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
      if (*p == '"' || *p == '\\') {
        fputc('\\', fp);
        fputc((int)*p, fp);
      } else if (*p >= 0x20u) {
        fputc((int)*p, fp);
      }
    }
  }
  fputc('"', fp);
}

LLB_FC_INLINE int llb_fast_contract_dump_json(const LlbFastContract *fc,
                                              FILE *fp) {
  if (!fc || !fp)
    return LLB_ERR_FAST_CONTRACT;
  const LlbFastCounters *c = &fc->counters;
  const int check_ok = (llb_fast_contract_check(fc) == 0);
  const int keep_eligible = (!fc->allow_slow && !fc->exact_mode && check_ok);

  if (fprintf(fp,
              "{\n"
              "  \"schema_version\": 1,\n"
              "  \"backend\": \"%s\",\n"
              "  \"allow_slow\": %s,\n"
              "  \"exact_mode\": %s,\n"
              "  \"ok\": %s,\n"
              "  \"keep_eligible\": %s,\n"
              "  \"counters\": {\n"
              "    \"launches\": {",
              llb_fast_backend_name(fc->backend),
              fc->allow_slow ? "true" : "false",
              fc->exact_mode ? "true" : "false", check_ok ? "true" : "false",
              keep_eligible ? "true" : "false") < 0) {
    return -1;
  }
  for (uint32_t t = 0u; t < (uint32_t)FT_COUNT; ++t) {
    if (fprintf(fp, "%s\"%s\": %" PRIu64, (t > 0u) ? ", " : "",
                llb_fast_tier_name(t), c->launches[t]) < 0) {
      return -1;
    }
  }
  if (fprintf(fp,
              "},\n"
              "    \"prefill_grid_y_m_gemv\": %" PRIu64 ",\n"
              "    \"generic_moe\": %" PRIu64 ",\n"
              "    \"metal_smallm_missed\": %" PRIu64 ",\n"
              "    \"metal_mma16_missed\": %" PRIu64 ",\n"
              "    \"flash_hmma_missed\": %" PRIu64 ",\n"
              "    \"tensor_core_missed\": %" PRIu64 ",\n"
              "    \"unclassified_launches\": %" PRIu64 ",\n"
              "    \"required_ops\": %" PRIu64 ",\n"
              "    \"covered_ops\": %" PRIu64 ",\n"
              "    \"expected_required_ops\": %" PRIu64 ",\n"
              "    \"graph_captures\": %" PRIu64 ",\n"
              "    \"graph_replays\": %" PRIu64 ",\n"
              "    \"graph_recaptures\": %" PRIu64 ",\n"
              "    \"eager_graph_fallbacks\": %" PRIu64 ",\n"
              "    \"violations\": %" PRIu64 "\n"
              "  },\n"
              "  \"kernels\": [\n",
              c->prefill_grid_y_m_gemv, c->generic_moe, c->metal_smallm_missed,
              c->metal_mma16_missed, c->flash_hmma_missed,
              c->tensor_core_missed, c->unclassified_launches, c->required_ops,
              c->covered_ops, fc->expected_required_ops, c->graph_captures,
              c->graph_replays, c->graph_recaptures, c->eager_graph_fallbacks,
              c->violations) < 0) {
    return -1;
  }
  for (uint32_t i = 0u; i < fc->kernel_count; ++i) {
    const LlbFastKernelEntry *k = &fc->kernels[i];
    if (fprintf(fp,
                "    {\"kernel_id\": %" PRIu32
                ", \"tier\": \"%s\", \"calls\": %" PRIu64
                ", \"executed\": %s, \"name\": ",
                k->kernel_id, llb_fast_tier_name(k->declared_tier), k->calls,
                (k->calls > 0ull) ? "true" : "false") < 0) {
      return -1;
    }
    llb_fast_contract_fprint_escaped(fp, k->name);
    if (fprintf(fp, "}%s\n", (i + 1u < fc->kernel_count) ? "," : "") < 0)
      return -1;
  }
  if (fprintf(fp, "  ],\n  \"equivalents\": [\n") < 0)
    return -1;
  for (uint32_t i = 0u; i < fc->equivalent_count; ++i) {
    const LlbFastEquivEntry *eq = &fc->equivalents[i];
    if (fprintf(fp,
                "    {\"op\": \"%s\", \"quant\": \"%s\", \"m_bucket\": \"%s\", "
                "\"backend\": \"%s\", \"tier\": \"%s\"}%s\n",
                llb_fast_op_name(eq->op), llb_fast_quant_name(eq->quant),
                llb_fast_m_bucket_name(eq->m_bucket),
                llb_fast_backend_name(eq->backend),
                llb_fast_tier_name(eq->equivalent_tier),
                (i + 1u < fc->equivalent_count) ? "," : "") < 0) {
      return -1;
    }
  }
  if (fprintf(fp, "  ],\n  \"graphs\": [\n") < 0)
    return -1;
  int first_g = 1;
  for (uint32_t i = 0u; i < LLB_FAST_CONTRACT_MAX_GRAPHS; ++i) {
    const LlbFastGraphManifest *gm = &fc->graphs[i];
    if (!gm->valid)
      continue;
    if (fprintf(fp,
                "%s    {\"bucket_id\": %" PRIu32
                ", \"graph_hash\": \"%016" PRIx64 "\", \"replays\": %" PRIu64
                ", \"required_ops\": %" PRIu64 ", \"covered_ops\": %" PRIu64
                ", \"violations\": %" PRIu64 ", \"launches\": {",
                first_g ? "" : ",\n", gm->bucket_id, gm->graph_hash,
                gm->replays, gm->required_ops, gm->covered_ops,
                gm->violations) < 0) {
      return -1;
    }
    for (uint32_t t = 0u; t < (uint32_t)FT_COUNT; ++t) {
      if (fprintf(fp, "%s\"%s\": %" PRIu64, (t > 0u) ? ", " : "",
                  llb_fast_tier_name(t), gm->launches[t]) < 0) {
        return -1;
      }
    }
    if (fprintf(fp, "}}") < 0)
      return -1;
    first_g = 0;
  }
  if (fprintf(fp, "%s  ],\n", first_g ? "" : "\n") < 0)
    return -1;
  if (fc->loader_manifest.valid) {
    const LlbFastLoaderManifest *lm = &fc->loader_manifest;
    if (fprintf(fp,
                "  \"loader_manifest\": {\n"
                "    \"backend\": \"%s\",\n"
                "    \"vram_bytes\": %" PRIu64 ",\n"
                "    \"total_weight_bytes\": %" PRIu64 ",\n"
                "    \"euq_converted_tensors\": %" PRIu32 ",\n"
                "    \"converted_tensors\": %" PRIu32 ",\n"
                "    \"euq_mode\": ",
                llb_fast_backend_name(fc->backend), lm->total_weight_bytes,
                lm->total_weight_bytes, lm->euq_converted_tensors,
                lm->euq_converted_tensors) < 0) {
      return -1;
    }
    llb_fast_contract_fprint_escaped(fp, lm->euq_mode);
    if (fprintf(fp, ",\n    \"manifest_sha256\": ") < 0)
      return -1;
    llb_fast_contract_fprint_escaped(fp, lm->manifest_sha256);
    if (fprintf(fp, "\n  },\n") < 0)
      return -1;
  }
  if (fprintf(fp, "  \"record_overflow\": %" PRIu32 ",\n  \"records\": [\n",
              fc->record_overflow) < 0) {
    return -1;
  }
  for (uint32_t i = 0u; i < fc->record_count; ++i) {
    const LlbDispatchRecord *r = &fc->records[i];
    const char *kname = llb_fast_contract_kernel_name(fc, r->kernel_id);
    if (fprintf(fp,
                "    {\"op\": \"%s\", \"quant\": \"%s\", \"m_bucket\": \"%s\", "
                "\"backend\": \"%s\", \"required_tier\": \"%s\", "
                "\"actual_tier\": \"%s\", \"layer\": %" PRIu32
                ", \"kernel_id\": %" PRIu32 ", \"kernel_name\": ",
                llb_fast_op_name(r->op), llb_fast_quant_name(r->quant),
                llb_fast_m_bucket_name(r->m_bucket),
                llb_fast_backend_name(r->backend),
                llb_fast_tier_name(r->required_tier),
                llb_fast_tier_name(r->actual_tier), r->layer,
                r->kernel_id) < 0) {
      return -1;
    }
    llb_fast_contract_fprint_escaped(fp, kname);
    if (fprintf(fp, ", \"calls\": %" PRIu64 ", \"logical_rows\": %" PRIu64 "}%s\n",
                r->calls, r->logical_rows,
                (i + 1u < fc->record_count) ? "," : "") < 0) {
      return -1;
    }
  }
  if (fprintf(fp, "  ]\n}\n") < 0)
    return -1;
  return 0;
}

LLB_FC_INLINE int llb_fast_contract_write_json_file(const LlbFastContract *fc,
                                                    const char *path) {
  if (!fc || !path || !path[0])
    return LLB_ERR_FAST_CONTRACT;
  FILE *fp = fopen(path, "wb");
  if (!fp)
    return -1;
  int rc = llb_fast_contract_dump_json(fc, fp);
  if (fclose(fp) != 0 && rc == 0)
    rc = -1;
  return rc;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_FAST_CONTRACT_H
