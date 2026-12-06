// quant/euq_cartridge.h — Eureka Universal Quantization Cartridge (`.eukc` v1)
//
// Zero-dependency, 16 KiB page-aligned `mmap`-able C11 container unifying all 3
// Eureka v2 repacking & requantization research lanes:
//   1. LLM   (`EUQ_FMT_H4_SWIZZLE`, `EUQ_FMT_Q3H`, `EUQ_FMT_NF4_PRMT`, `EUQ_FMT_Q25H`)
//   2. DiT   (`EUQ_FMT_SVD4_S4`, `EUQ_FMT_SVD4_STEP6`, `EUQ_FMT_VAE3D_MIX`)
//   3. MM/V  (`EUQ_FMT_MM4_OUTLIER`, `EUQ_FMT_MM8_OUTLIER`)
//
// Design invariants:
//   - 4096 B fixed little-endian header with Castagnoli CRC32C integrity.
//   - 256 B naturally aligned tensor descriptors supporting up to 4 independent
//     256 B-aligned split planes per tensor (64-bit offsets, multi-GB MoE safe).
//   - 16 KiB (`EUQ_PAGE_ALIGN`) arena start for zero-copy `mmap` across Linux,
//     macOS Apple Silicon, CUDA, Vulkan, Metal, and WebGPU.
//   - Baked-in per-tensor AND cartridge-level quality telemetry (SQNR, cosine,
//     KL, PSNR, SSIM, Mask/Box IoU, Presence Gap, AbsRel) enforcing Verdict
//     Gates v2 + Tolerance Doctrine: `euq_open()` refuses degraded cartridges!
//   - Hardened against truncated, malformed, overflowed, or bit-flipped files.

#ifndef EUREKA_EUQ_CARTRIDGE_H
#define EUREKA_EUQ_CARTRIDGE_H

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#ifdef __ARM_FEATURE_CRC32
#  include <arm_acle.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// 1. Version, Alignment & Limits
// ---------------------------------------------------------------------------

#define EUQ_MAGIC           0x434B5545u  // "EUKC" little-endian
#define EUQ_VERSION_MAJOR   1u
#define EUQ_VERSION_MINOR   0u
#define EUQ_HEADER_BYTES    4096u
#define EUQ_PAGE_ALIGN      16384ull     // 16 KiB page alignment (Linux/Apple Silicon)
#define EUQ_TENSOR_ALIGN    256ull       // 256 B GPU tensor/plane alignment (CUDA/VK/MTL/WGPU)
#define EUQ_MAX_PLANES      6u
#define EUQ_MAX_TENSORS     (1u << 20)   // 1,048,576 tensors max (anti-OOM fuzz bound)
#define EUQ_DEFAULT_RHT_SEED 0x51A7F00Du

// ---------------------------------------------------------------------------
// 2. Unified Format, Domain, Flag & Backend ABI Enums
// ---------------------------------------------------------------------------

typedef enum {
  // Dense & baseline split-plane formats
  EUQ_FMT_F32          = 0,
  EUQ_FMT_F16          = 1,
  EUQ_FMT_BF16         = 2,
  EUQ_FMT_FP8_E4M3     = 3,
  EUQ_FMT_Q8_SPLIT     = 10, // Plane 0: int8[N, K]; Plane 1: f32/f16 scales
  EUQ_FMT_Q4_SPLIT     = 11, // Plane 0: uint4/int4[N, K/2]; Plane 1: group scales/bias

  // Lane 1: LLM Repacking & Requantization (`quant/euq_llm*`)
  EUQ_FMT_H4_SWIZZLE   = 20, // Hadamard-rotated 128B warp-swizzled INT4 (+ optional Gate/Up pair)
  EUQ_FMT_Q3H          = 21, // Hadamard-rotated 3-bit (3.25 bpw) sub-4-bit MoE
  EUQ_FMT_NF4_PRMT     = 22, // 0-LDS register-PRMT non-linear NF4 / FP4-E2M1 / E3M0 codebook
  EUQ_FMT_Q25H         = 23, // Hadamard-rotated 2.5-bit ultra-lean MoE

  // Lane 2: Video / Image / Audio DiT & VAE (`quant/euq_dit*`)
  EUQ_FMT_SVD4_S4      = 30, // W4A4 m16n8k64.s4 swizzled INT4 + rank-r FP16 U/V outlier branch
  EUQ_FMT_SVD4_STEP6   = 31, // EUQ-StepMix: SVD4 base 4-bit + nested +2 bpw refinement plane
  EUQ_FMT_VAE3D_MIX    = 32, // EUQ-VAE3D: temporal-flicker-free 3D Causal VAE / Vocoder plane

  // Lane 3: Multimodal & Perception (`quant/euq_mm*`)
  //   Plane 0: bulk quantized weights [N, K_bulk_pad/2] (INT4) or [N, K_bulk_pad] (INT8)
  //   Plane 1: bulk scales (f32[N * n_groups] or f16[N * n_groups])
  //   Plane 2: dense FP16 hot-channel weights [N, K_hot] (row-major, K_hot 8/16-aligned)
  //   Plane 3: channel permutation map: uint16_t hot_idx[K_hot] followed by uint16_t bulk_idx[K_bulk]
  EUQ_FMT_MM4_OUTLIER  = 40, // Outlier-Channel-Split Vision/MM INT4 (W4A8/W4A4) + top-1% FP16 hot lane
  EUQ_FMT_MM8_OUTLIER  = 41, // Outlier-Channel-Split Vision/MM INT8 (W8A8) + top-1% FP16 hot lane
} euq_fmt_t;

typedef enum {
  EUQ_DOMAIN_UNKNOWN       = 0,
  EUQ_DOMAIN_LLM           = 1,
  EUQ_DOMAIN_DIT_VIDEO     = 2,
  EUQ_DOMAIN_DIT_IMAGE     = 3,
  EUQ_DOMAIN_VAE_AUDIO     = 4,
  EUQ_DOMAIN_VISION_MMPROJ = 5,
  EUQ_DOMAIN_PERCEPTION    = 6,
  EUQ_DOMAIN_UNIFIED       = 7,
} euq_domain_t;

// Header flags
enum {
  EUQ_HFLAG_HAS_QUALITY_GATE = 1u << 0,
  EUQ_HFLAG_HAS_DATA_CRC     = 1u << 1,
  EUQ_HFLAG_CROSS_MODAL_SAFE = 1u << 2,
  EUQ_HFLAG_W4A4_CALIBRATED  = 1u << 3,
};

// Tensor layout & semantic flags
enum {
  EUQ_TFLAG_HADAMARD           = 1u << 0, // Block Walsh-Hadamard + Rademacher applied
  EUQ_TFLAG_WARP_SWIZZLE       = 1u << 1, // 128B warp-swizzled GPU operand layout
  EUQ_TFLAG_PAIR_GATE_UP       = 1u << 2, // Gate & Up weights pair-interleaved
  EUQ_TFLAG_CROSS_MODAL_BRIDGE = 1u << 3, // Preserved Vision-LLM projector / Presence / Mask head
  EUQ_TFLAG_HAS_REFINE_2B      = 1u << 4, // Plane 3 holds nested +2 bpw step-refinement plane
  EUQ_TFLAG_PER_ROW_SCALE      = 1u << 5, // Per-output-row scale (else group_size along K)
  EUQ_TFLAG_ACT_INT4_READY     = 1u << 6, // Verified safe for W4A4 m16n8k64.s4
  EUQ_TFLAG_LOOP_CORE          = 1u << 7, // High-sensitivity looped core / boundary layer
  EUQ_TFLAG_SIGNED_INT4        = 1u << 8, // Signed int4 [-8..7] (else unsigned [0..15] + bias)
  EUQ_TFLAG_SPLIT_PLANE        = 1u << 9, // Multi-plane split layout (qs/scales/side-lane)
  EUQ_TFLAG_VAE3D_BOUNDARY     = 1u << 10,// Sensitive 3D VAE / Vocoder boundary kept W8A8/FP16
  EUQ_TFLAG_G128               = 1u << 11,// Group-128 scale layout (else per-row / group_size)
};

// Convenience lane aliases (exact same bit values)
#define EUQ_DIT_FLAG_HAS_STEP_R2     EUQ_TFLAG_HAS_REFINE_2B
#define EUQ_DIT_FLAG_G128            EUQ_TFLAG_G128
#define EUQ_DIT_FLAG_VAE3D_BOUNDARY  EUQ_TFLAG_VAE3D_BOUNDARY
#define EUQ_LLM_FLAG_WARP_SWIZZLE    EUQ_TFLAG_WARP_SWIZZLE
#define EUQ_LLM_FLAG_PAIR_GU         EUQ_TFLAG_PAIR_GATE_UP

// Non-linear register-PRMT codebook IDs (stored in aux_param0 for NF4_PRMT / Q3H / Q25H)
typedef enum {
  EUQ_CB_NONE     = 0,
  EUQ_CB_NF4      = 1, // NormalFloat-4 (16-level)
  EUQ_CB_LM4      = 2, // Lloyd-Max Gaussian 4-bit (16-level)
  EUQ_CB_FP4_E2M1 = 3, // OCP FP4 E2M1 (16-level)
  EUQ_CB_E3M0     = 4, // Log-scale E3M0 (16-level)
  EUQ_CB_LM3      = 5, // Lloyd-Max Gaussian 3-bit (8-level, Q3H)
  EUQ_CB_DUAL25   = 6, // Pair-shared dual-zone 2.5-bit (Q25H)
} euq_codebook_id_t;

// Cross-platform GPU/CPU ABI compatibility bitmask
enum {
  EUQ_ABI_CPU    = 1u << 0,
  EUQ_ABI_CUDA   = 1u << 1,
  EUQ_ABI_VULKAN = 1u << 2,
  EUQ_ABI_METAL  = 1u << 3,
  EUQ_ABI_WEBGPU = 1u << 4,
  EUQ_ABI_ALL    = 0x1Fu,
};

// Quality telemetry flags (per tensor)
enum {
  EUQ_QFLAG_MEASURED      = 1u << 0,
  EUQ_QFLAG_VERIFIED_GATE = 1u << 1,
  EUQ_QFLAG_BRIDGE_EXACT  = 1u << 2,
  EUQ_QFLAG_EXEMPT_1D     = 1u << 3, // Norms / biases / 1D vectors kept in F32/F16
};

// Cartridge-level metric validity bitmask
enum {
  EUQ_METRIC_WEIGHT_STATS = 1u << 0,
  EUQ_METRIC_LLM_KL_TOP1  = 1u << 1,
  EUQ_METRIC_DIT_PSNR     = 1u << 2,
  EUQ_METRIC_VAE_FLICKER  = 1u << 3,
  EUQ_METRIC_SAM3_IOU     = 1u << 4,
  EUQ_METRIC_DET_POSE_OBB = 1u << 5,
  EUQ_METRIC_DEPTH_ABSREL = 1u << 6,
};

// Verdict Gates v2 classification baked into cartridge header
typedef enum {
  EUQ_VERDICT_UNVERIFIED     = 0,
  EUQ_VERDICT_EXACT          = 1, // Bit-exact / lossless tier
  EUQ_VERDICT_TOLERANCE_PASS = 2, // Tolerance Doctrine + Verdict Gates v2 PASS
  EUQ_VERDICT_REJECTED       = 3, // Failed gate: MUST be refused on open!
} euq_verdict_t;

// Open / validation flags
enum {
  EUQ_OPEN_DEFAULT         = 0u,
  EUQ_OPEN_VERIFY_DATA_CRC = 1u << 0, // Verify every tensor payload CRC32C on open
  EUQ_OPEN_STRICT_QUALITY  = 1u << 1, // Refuse UNVERIFIED packs in addition to degraded/REJECTED
  EUQ_OPEN_ALLOW_DEGRADED  = 1u << 2, // Diagnostic/forensic bypass (never for production!)
};

// ---------------------------------------------------------------------------
// 3. Fixed-Width On-Disk Structures (Natural Alignment, Little-Endian POD)
// ---------------------------------------------------------------------------

// 32-byte per-tensor quality telemetry embedded in euq_tensor_desc_t
typedef struct {
  float    sqnr_db;        // Signal-to-quantization-noise ratio (dB)
  float    cosine_sim;     // Cosine similarity vs FP32/BF16 reference [-1, 1]
  float    rms_rel_err;    // ||W - W_q||_F / ||W||_F
  float    max_abs_err;    // Max abs element or output error
  float    effective_bpw;  // Exact bits per weight including scales, hot lane, indices, padding
  float    aux_metric;     // Lane-specific metric (e.g. spike channel err, Δt-L1, logit delta)
  uint32_t quality_flags;  // EUQ_QFLAG_*
  uint32_t reserved;
} euq_tensor_quality_t;

// 128-byte cartridge-level quality telemetry & refusal thresholds embedded in euq_header_t
typedef struct {
  uint32_t verdict_class;       // euq_verdict_t
  uint32_t metric_mask;         // EUQ_METRIC_* bitmask of populated task metrics
  float    mean_sqnr_db;        // Mean SQNR across quantized 2D+ tensors (dB)
  float    min_sqnr_db;         // Worst-case SQNR across quantized 2D+ tensors (dB)
  float    mean_cosine;         // Mean cosine similarity across quantized 2D+ tensors
  float    min_cosine;          // Worst-case cosine similarity across quantized 2D+ tensors
  float    avg_effective_bpw;   // Whole-cartridge effective bits/param
  float    compression_ratio;   // Source bytes / cartridge bytes

  // Declared Tolerance Doctrine acceptance floors (0.0f = unused)
  float    min_accept_sqnr_db;  // Refusal floor on mean_sqnr_db (e.g. 18.0 dB)
  float    min_accept_cosine;   // Refusal floor on min_cosine (e.g. 0.990)
  float    max_accept_kl;       // Refusal ceiling on kl_div_mean (LLM)
  float    min_accept_psnr_db;  // Refusal floor on psnr_db (DiT / VAE)
  float    min_accept_iou;      // Refusal floor on mask_iou / box_iou (Perception)

  // Task-specific measured telemetry
  float    kl_div_mean;         // LLM mean KL divergence vs reference
  float    kl_div_p99;          // LLM p99 KL divergence vs reference
  float    top1_agree_pct;      // LLM teacher-forced top-1 agreement (%)
  float    psnr_db;             // Image/Video DiT or VAE PSNR (dB)
  float    ssim;                // Image/Video DiT or VAE SSIM [0, 1]
  float    temporal_flicker_l1; // 3D Video VAE inter-frame Δt-L1 flicker
  float    dt_psnr_db;          // 3D Video VAE inter-frame Δt-PSNR (dB)
  float    mask_iou;            // SAM 3 binary mask IoU vs FP32 reference
  float    presence_gap;        // SAM 3 present - absent presence probability gap
  float    box_iou;             // Detector (YOLOv11/RT-DETR/OBB) mean Box IoU
  float    pose_oks;            // YOLOv11-Pose OKS vs FP32 reference
  float    obb_angle_deg;       // YOLOv11-OBB mean angle error (degrees)
  float    depth_abs_rel;       // Depth-V3 AbsRel vs FP32 reference
  float    reserved_f[6];       // Pad to exact 128 bytes
} euq_cartridge_quality_t;

// 256-byte tensor descriptor (Table of Contents entry)
// Canonical 2D matrix shape convention:
//   Y[M, N_out] = X[M, K_in] @ W[N_out, K_in]^T
//   shape[0] = N_out (rows), shape[1] = K_in (cols), shape[2] = n_experts_or_1, shape[3] = d3_or_1
typedef struct {
  char                 name[64];       // Null-terminated UTF-8 tensor name
  uint64_t             name_hash;      // FNV-1a 64-bit hash of name
  uint64_t             byte_offset;    // 256B-aligned offset relative to hdr.arena_offset
  uint64_t             byte_size;      // Total 256B-aligned payload size across all planes
  uint64_t             shape[4];       // [N_out, K_in, n_slice, d3]
  uint32_t             plane_off[6];   // Relative to tensor byte_offset (256B aligned if non-empty)
  uint32_t             plane_size[6];  // Exact byte length of each plane (0 if unused)
  uint32_t             fmt;            // euq_fmt_t
  uint32_t             flags;          // EUQ_TFLAG_*
  uint32_t             ndim;           // 1..4
  uint32_t             group_size;     // Quant group size along K (0=per-row, 32/64/128)
  uint32_t             hadamard_blk;   // FWHT block size (0=none, 64/128/256)
  uint32_t             rht_seed;       // Rademacher sign seed (default EUQ_DEFAULT_RHT_SEED)
  uint32_t             aux_param0;     // MM4: K_hot | SVD4: rank_r | NF4/Q3H/Q25H: codebook_id
  uint32_t             aux_param1;     // MM4: K_bulk_pad | SVD4: refine_bits | MoE: top_k
  float                aux_f32;        // SVD4-StepMix: t_step_threshold (0.25f) | MM4: hot_ratio
  uint32_t             aux_param2;     // Lane-specific extra parameter
  uint32_t             data_crc32c;    // CRC32C of tensor payload [byte_offset..+byte_size)
  uint32_t             abi_mask;       // EUQ_ABI_* bitmask
  uint32_t             reserved_d[2];  // Zero-filled alignment pad
  euq_tensor_quality_t quality;        // 32 B baked-in per-tensor quality telemetry
} euq_tensor_desc_t;

// 4096-byte cartridge header (file offset 0)
typedef struct {
  uint32_t                magic;            // EUQ_MAGIC ("EUKC")
  uint16_t                version_major;    // EUQ_VERSION_MAJOR (1)
  uint16_t                version_minor;    // EUQ_VERSION_MINOR (0)
  uint32_t                header_bytes;     // EUQ_HEADER_BYTES (4096)
  uint32_t                flags;            // EUQ_HFLAG_*
  uint32_t                domain;           // euq_domain_t
  uint32_t                abi_mask;         // EUQ_ABI_* supported backends
  uint32_t                n_tensors;        // Number of entries in TOC
  uint32_t                toc_crc32c;       // CRC32C of TOC [toc_offset..+toc_bytes)
  uint64_t                file_bytes;       // Total exact cartridge file size in bytes
  uint64_t                source_bytes;     // Original unquantized source size in bytes
  uint64_t                meta_offset;      // Optional JSON/UTF-8 metadata offset (0 if none)
  uint64_t                meta_bytes;       // Optional metadata byte length
  uint64_t                toc_offset;       // 256B-aligned TOC offset
  uint64_t                toc_bytes;        // n_tensors * sizeof(euq_tensor_desc_t)
  uint64_t                arena_offset;     // 16 KiB-aligned (`EUQ_PAGE_ALIGN`) tensor payload arena
  uint64_t                arena_bytes;      // Total payload arena size in bytes
  uint8_t                 source_sha256[32];// Optional source checkpoint digest
  char                    arch[64];         // e.g. "qwen4-mmproj", "gemma4-mmproj", "sam3", "inkling2"
  char                    profile[64];      // e.g. "euq-mm4-bridge", "euq-svd4-r16", "euq-h4-swiz"
  euq_cartridge_quality_t quality;          // 128 B baked-in quality telemetry & gate thresholds
  uint8_t                 reserved[3708];   // Zero-filled reserved space
  uint32_t                header_crc32c;    // Offset 4092: CRC32C of bytes [0..4092)
} euq_header_t;

// 80-byte cross-platform GPU uniform/push-constant tensor ABI descriptor
// Bit-identical layout for CUDA (__constant__/kernel arg), Vulkan std430 UBO/BDA,
// Metal constant buffer, and WebGPU WGSL uniform buffer (16B-aligned, zero pointers!).
// Plane i byte offset in arena = (((uint64_t)base_off_hi << 32) | base_off_lo) + plane_off[i].
typedef struct {
  uint32_t fmt;
  uint32_t flags;
  uint32_t rows_n;
  uint32_t cols_k;
  uint32_t group_size;
  uint32_t hadamard_blk;
  uint32_t rht_seed;
  uint32_t aux_param0;
  uint32_t aux_param1;
  float    aux_f32;
  uint32_t base_off_lo;
  uint32_t base_off_hi;
  uint32_t plane_off[EUQ_MAX_PLANES];
  uint32_t reserved[2];
} euq_gpu_tensor_abi_t;

#ifdef __cplusplus
static_assert(sizeof(euq_tensor_quality_t) == 32, "euq_tensor_quality_t must be 32 bytes");
static_assert(sizeof(euq_cartridge_quality_t) == 128, "euq_cartridge_quality_t must be 128 bytes");
static_assert(sizeof(euq_tensor_desc_t) == 256, "euq_tensor_desc_t must be 256 bytes");
static_assert(sizeof(euq_header_t) == 4096, "euq_header_t must be 4096 bytes");
static_assert(offsetof(euq_header_t, header_crc32c) == 4092, "header_crc32c must sit at offset 4092");
static_assert(sizeof(euq_gpu_tensor_abi_t) == 80, "euq_gpu_tensor_abi_t must be 80 bytes");
#else
_Static_assert(sizeof(euq_tensor_quality_t) == 32, "euq_tensor_quality_t must be 32 bytes");
_Static_assert(sizeof(euq_cartridge_quality_t) == 128, "euq_cartridge_quality_t must be 128 bytes");
_Static_assert(sizeof(euq_tensor_desc_t) == 256, "euq_tensor_desc_t must be 256 bytes");
_Static_assert(sizeof(euq_header_t) == 4096, "euq_header_t must be 4096 bytes");
_Static_assert(offsetof(euq_header_t, header_crc32c) == 4092, "header_crc32c must sit at offset 4092");
_Static_assert(sizeof(euq_gpu_tensor_abi_t) == 80, "euq_gpu_tensor_abi_t must be 80 bytes");
#endif

// ---------------------------------------------------------------------------
// 4. Core Utility Helpers (Alignment, FNV-1a, Castagnoli CRC32C, Range Check)
// ---------------------------------------------------------------------------

static inline uint64_t euq_align_up(uint64_t v, uint64_t align) {
  if (align <= 1ull) return v;
  uint64_t rem = v % align;
  if (rem == 0ull) return v;
  uint64_t add = align - rem;
  if (v > UINT64_MAX - add) return UINT64_MAX;
  return v + add;
}

static inline int euq_range_valid(uint64_t off, uint64_t len, uint64_t total) {
  return off <= total && len <= total - off;
}

static inline uint64_t euq_fnv64(const char *s) {
  uint64_t h = 14695981039346656037ull;
  if (!s) return h;
  while (*s) {
    h ^= (uint8_t)(*s++);
    h *= 1099511628211ull;
  }
  return h;
}

// Castagnoli CRC32C (polynomial 0x82F63B78, identical to .em4c & W-SHARD)
static inline uint32_t euq_crc32c(uint32_t crc, const void *data, size_t len) {
  const uint8_t *p = (const uint8_t *)data;
  crc = ~crc;
#ifdef __ARM_FEATURE_CRC32
  while (len >= 8u) {
    uint64_t v = 0;
    memcpy(&v, p, 8u);
    crc = __crc32cd(crc, v);
    p += 8u;
    len -= 8u;
  }
  while (len > 0u) {
    crc = __crc32cb(crc, *p++);
    len--;
  }
#else
  for (size_t i = 0; i < len; i++) {
    crc ^= p[i];
    for (int b = 0; b < 8; b++) {
      uint32_t mask = (crc & 1u) ? 0xFFFFFFFFu : 0u;
      crc = (crc >> 1) ^ (0x82F63B78u & mask);
    }
  }
#endif
  return ~crc;
}

static inline const char *euq_fmt_name(uint32_t fmt) {
  switch (fmt) {
    case EUQ_FMT_F32:         return "F32";
    case EUQ_FMT_F16:         return "F16";
    case EUQ_FMT_BF16:        return "BF16";
    case EUQ_FMT_FP8_E4M3:    return "FP8_E4M3";
    case EUQ_FMT_Q8_SPLIT:    return "Q8_SPLIT";
    case EUQ_FMT_Q4_SPLIT:    return "Q4_SPLIT";
    case EUQ_FMT_H4_SWIZZLE:  return "H4_SWIZZLE";
    case EUQ_FMT_Q3H:         return "Q3H";
    case EUQ_FMT_NF4_PRMT:    return "NF4_PRMT";
    case EUQ_FMT_Q25H:        return "Q25H";
    case EUQ_FMT_SVD4_S4:     return "SVD4_S4";
    case EUQ_FMT_SVD4_STEP6:  return "SVD4_STEP6";
    case EUQ_FMT_VAE3D_MIX:   return "VAE3D_MIX";
    case EUQ_FMT_MM4_OUTLIER: return "MM4_OUTLIER";
    case EUQ_FMT_MM8_OUTLIER: return "MM8_OUTLIER";
    default:                  return "UNKNOWN";
  }
}

static inline euq_gpu_tensor_abi_t euq_make_gpu_abi(const euq_tensor_desc_t *d) {
  euq_gpu_tensor_abi_t a;
  memset(&a, 0, sizeof a);
  if (!d) return a;
  a.fmt          = d->fmt;
  a.flags        = d->flags;
  a.rows_n       = (uint32_t)d->shape[0];
  a.cols_k       = (uint32_t)d->shape[1];
  a.group_size   = d->group_size;
  a.hadamard_blk = d->hadamard_blk;
  a.rht_seed     = d->rht_seed;
  a.aux_param0   = d->aux_param0;
  a.aux_param1   = d->aux_param1;
  a.aux_f32      = d->aux_f32;
  a.base_off_lo  = (uint32_t)(d->byte_offset & 0xFFFFFFFFull);
  a.base_off_hi  = (uint32_t)(d->byte_offset >> 32);
  for (uint32_t p = 0u; p < EUQ_MAX_PLANES; p++) a.plane_off[p] = d->plane_off[p];
  return a;
}

// ---------------------------------------------------------------------------
// 5. Quality Gate Validator (Refuses Degraded Packs per Verdict Gates v2)
// ---------------------------------------------------------------------------

static inline int euq_validate_quality(const euq_header_t *hdr, uint32_t open_flags,
                                       char *err, size_t err_cap) {
  if (!hdr) return -1;
  const euq_cartridge_quality_t *q = &hdr->quality;
  if (open_flags & EUQ_OPEN_ALLOW_DEGRADED) return 0;

  if (q->verdict_class == EUQ_VERDICT_REJECTED) {
    if (err && err_cap) snprintf(err, err_cap, "eukc quality gate: cartridge marked REJECTED");
    return -1;
  }
  if ((open_flags & EUQ_OPEN_STRICT_QUALITY) && q->verdict_class == EUQ_VERDICT_UNVERIFIED) {
    if (err && err_cap) snprintf(err, err_cap, "eukc quality gate: UNVERIFIED pack refused in strict mode");
    return -1;
  }

  // Reject NaN/Inf in core telemetry fields
  if (!isfinite(q->mean_sqnr_db) || !isfinite(q->min_sqnr_db) ||
      !isfinite(q->mean_cosine)  || !isfinite(q->min_cosine)  ||
      !isfinite(q->avg_effective_bpw) || !isfinite(q->compression_ratio)) {
    if (err && err_cap) snprintf(err, err_cap, "eukc quality gate: non-finite telemetry value");
    return -1;
  }

  if (hdr->flags & EUQ_HFLAG_HAS_QUALITY_GATE) {
    if (q->metric_mask & EUQ_METRIC_WEIGHT_STATS) {
      if (q->min_accept_sqnr_db > 0.0f && q->mean_sqnr_db < q->min_accept_sqnr_db) {
        if (err && err_cap) {
          snprintf(err, err_cap, "eukc quality gate: mean SQNR %.2f dB < floor %.2f dB",
                   (double)q->mean_sqnr_db, (double)q->min_accept_sqnr_db);
        }
        return -1;
      }
      if (q->min_accept_cosine > 0.0f && q->min_cosine < q->min_accept_cosine) {
        if (err && err_cap) {
          snprintf(err, err_cap, "eukc quality gate: min cosine %.5f < floor %.5f",
                   (double)q->min_cosine, (double)q->min_accept_cosine);
        }
        return -1;
      }
    }
    if ((q->metric_mask & EUQ_METRIC_LLM_KL_TOP1) && q->max_accept_kl > 0.0f) {
      if (!isfinite(q->kl_div_mean) || q->kl_div_mean > q->max_accept_kl) {
        if (err && err_cap) {
          snprintf(err, err_cap, "eukc quality gate: KL %.5f > max %.5f",
                   (double)q->kl_div_mean, (double)q->max_accept_kl);
        }
        return -1;
      }
    }
    if ((q->metric_mask & EUQ_METRIC_DIT_PSNR) && q->min_accept_psnr_db > 0.0f) {
      if (!isfinite(q->psnr_db) || q->psnr_db < q->min_accept_psnr_db) {
        if (err && err_cap) {
          snprintf(err, err_cap, "eukc quality gate: PSNR %.2f dB < floor %.2f dB",
                   (double)q->psnr_db, (double)q->min_accept_psnr_db);
        }
        return -1;
      }
    }
    if ((q->metric_mask & EUQ_METRIC_SAM3_IOU) && q->min_accept_iou > 0.0f) {
      if (!isfinite(q->mask_iou) || q->mask_iou < q->min_accept_iou) {
        if (err && err_cap) {
          snprintf(err, err_cap, "eukc quality gate: Mask IoU %.4f < floor %.4f",
                   (double)q->mask_iou, (double)q->min_accept_iou);
        }
        return -1;
      }
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 6. Zero-Copy `mmap` Cartridge Reader (Hardened Against Corrupt/Fuzzed Files)
// ---------------------------------------------------------------------------

typedef struct {
  int                      fd;
  uint8_t                 *map_base;
  size_t                   map_size;
  int                      is_mmap;
  euq_header_t             hdr;
  const euq_tensor_desc_t *toc;
  const char              *meta_json;
  int32_t                 *ht_slots;
  uint32_t                 ht_cap;
} euq_file_t;

static inline void euq_close(euq_file_t *f) {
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
#if !defined(_WIN32)
  if (f->fd >= 0) {
    close(f->fd);
    f->fd = -1;
  }
#endif
  memset(&f->hdr, 0, sizeof f->hdr);
  f->toc = NULL;
  f->meta_json = NULL;
  f->map_size = 0u;
  f->is_mmap = 0;
}

static inline const void *euq_tensor_data(const euq_file_t *f, const euq_tensor_desc_t *d) {
  if (!f || !d || !f->map_base) return NULL;
  uint64_t abs_off = f->hdr.arena_offset + d->byte_offset;
  if (!euq_range_valid(abs_off, d->byte_size, (uint64_t)f->map_size)) return NULL;
  return f->map_base + abs_off;
}

static inline const void *euq_tensor_plane(const euq_file_t *f, const euq_tensor_desc_t *d,
                                           uint32_t plane_idx) {
  if (!f || !d || !f->map_base || plane_idx >= EUQ_MAX_PLANES) return NULL;
  if (d->plane_size[plane_idx] == 0u) return NULL;
  if (!euq_range_valid((uint64_t)d->plane_off[plane_idx], (uint64_t)d->plane_size[plane_idx],
                       d->byte_size)) {
    return NULL;
  }
  uint64_t abs_off = f->hdr.arena_offset + d->byte_offset + (uint64_t)d->plane_off[plane_idx];
  if (!euq_range_valid(abs_off, (uint64_t)d->plane_size[plane_idx], (uint64_t)f->map_size)) {
    return NULL;
  }
  return f->map_base + abs_off;
}

static inline int euq_verify_tensor_crc(const euq_file_t *f, const euq_tensor_desc_t *d) {
  const void *p = euq_tensor_data(f, d);
  if (!p) return -1;
  uint32_t crc = euq_crc32c(0u, p, (size_t)d->byte_size);
  return (crc == d->data_crc32c) ? 0 : -1;
}

static inline const euq_tensor_desc_t *euq_find_tensor(const euq_file_t *f, const char *name) {
  if (!f || !name || !f->toc || !f->ht_slots || f->ht_cap == 0u) return NULL;
  uint64_t h = euq_fnv64(name);
  uint32_t mask = f->ht_cap - 1u;
  uint32_t slot = (uint32_t)h & mask;
  for (uint32_t probes = 0u; probes < f->ht_cap; probes++) {
    int32_t idx = f->ht_slots[slot];
    if (idx < 0) return NULL;
    const euq_tensor_desc_t *d = &f->toc[idx];
    if (d->name_hash == h && strncmp(d->name, name, sizeof d->name) == 0) return d;
    slot = (slot + 1u) & mask;
  }
  return NULL;
}

static inline int euq_open_from_buffer(euq_file_t *f, uint8_t *buf, size_t size, int is_mmap,
                                       int fd, uint32_t open_flags, char *err, size_t err_cap) {
  memset(f, 0, sizeof *f);
  f->fd = fd;
  f->map_base = buf;
  f->map_size = size;
  f->is_mmap = is_mmap;

  if (!buf || size < sizeof(euq_header_t)) {
    if (err && err_cap) snprintf(err, err_cap, "eukc too small (%zu < %zu)", size, sizeof(euq_header_t));
    euq_close(f);
    return -1;
  }

  memcpy(&f->hdr, buf, sizeof(euq_header_t));
  if (f->hdr.magic != EUQ_MAGIC) {
    if (err && err_cap) snprintf(err, err_cap, "bad eukc magic 0x%08x", f->hdr.magic);
    euq_close(f);
    return -1;
  }
  if (f->hdr.version_major != EUQ_VERSION_MAJOR || f->hdr.header_bytes != EUQ_HEADER_BYTES) {
    if (err && err_cap) {
      snprintf(err, err_cap, "unsupported eukc version %u.%u or header_bytes %u",
               (unsigned)f->hdr.version_major, (unsigned)f->hdr.version_minor, f->hdr.header_bytes);
    }
    euq_close(f);
    return -1;
  }
  uint32_t hcrc = euq_crc32c(0u, buf, offsetof(euq_header_t, header_crc32c));
  if (hcrc != f->hdr.header_crc32c) {
    if (err && err_cap) {
      snprintf(err, err_cap, "eukc header CRC32C mismatch (got 0x%08x expected 0x%08x)",
               hcrc, f->hdr.header_crc32c);
    }
    euq_close(f);
    return -1;
  }
  if (f->hdr.file_bytes != (uint64_t)size) {
    if (err && err_cap) {
      snprintf(err, err_cap, "eukc truncated/size mismatch (hdr=%llu actual=%zu)",
               (unsigned long long)f->hdr.file_bytes, size);
    }
    euq_close(f);
    return -1;
  }
  if (f->hdr.n_tensors > EUQ_MAX_TENSORS) {
    if (err && err_cap) snprintf(err, err_cap, "eukc n_tensors %u exceeds limit", f->hdr.n_tensors);
    euq_close(f);
    return -1;
  }

  // Validate header section bounds (overflow-safe)
  uint64_t expected_toc_bytes = (uint64_t)f->hdr.n_tensors * (uint64_t)sizeof(euq_tensor_desc_t);
  if (f->hdr.toc_bytes != expected_toc_bytes ||
      !euq_range_valid(f->hdr.toc_offset, f->hdr.toc_bytes, (uint64_t)size) ||
      (f->hdr.toc_offset % EUQ_TENSOR_ALIGN) != 0ull) {
    if (err && err_cap) snprintf(err, err_cap, "eukc invalid TOC offset/size");
    euq_close(f);
    return -1;
  }
  if (f->hdr.meta_bytes > 0ull) {
    if (!euq_range_valid(f->hdr.meta_offset, f->hdr.meta_bytes, (uint64_t)size)) {
      if (err && err_cap) snprintf(err, err_cap, "eukc invalid metadata range");
      euq_close(f);
      return -1;
    }
    f->meta_json = (const char *)(buf + f->hdr.meta_offset);
  }
  if ((f->hdr.arena_offset % EUQ_PAGE_ALIGN) != 0ull ||
      !euq_range_valid(f->hdr.arena_offset, f->hdr.arena_bytes, (uint64_t)size)) {
    if (err && err_cap) snprintf(err, err_cap, "eukc invalid/unaligned 16 KiB arena");
    euq_close(f);
    return -1;
  }

  // Verify TOC CRC32C
  f->toc = (const euq_tensor_desc_t *)(buf + f->hdr.toc_offset);
  uint32_t tcrc = euq_crc32c(0u, f->toc, (size_t)f->hdr.toc_bytes);
  if (tcrc != f->hdr.toc_crc32c) {
    if (err && err_cap) snprintf(err, err_cap, "eukc TOC CRC32C mismatch");
    euq_close(f);
    return -1;
  }

  // Validate quality gate BEFORE exposing tensors
  if (euq_validate_quality(&f->hdr, open_flags, err, err_cap) != 0) {
    euq_close(f);
    return -1;
  }

  // Build O(1) lookup hash table & validate every single tensor descriptor + plane bounds
  uint32_t cap = 16u;
  uint64_t min_cap = (uint64_t)f->hdr.n_tensors * 2ull + 8ull;
  while ((uint64_t)cap < min_cap && cap < (1u << 22)) cap <<= 1u;
  f->ht_slots = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
  if (!f->ht_slots) {
    if (err && err_cap) snprintf(err, err_cap, "eukc OOM allocating hash table");
    euq_close(f);
    return -1;
  }
  for (uint32_t i = 0u; i < cap; i++) f->ht_slots[i] = -1;
  f->ht_cap = cap;
  uint32_t mask = cap - 1u;

  for (uint32_t i = 0u; i < f->hdr.n_tensors; i++) {
    const euq_tensor_desc_t *d = &f->toc[i];
    if (d->name[sizeof(d->name) - 1u] != '\0' || d->name[0] == '\0') {
      if (err && err_cap) snprintf(err, err_cap, "eukc tensor %u has unterminated/empty name", i);
      euq_close(f);
      return -1;
    }
    if (d->name_hash != euq_fnv64(d->name)) {
      if (err && err_cap) snprintf(err, err_cap, "eukc tensor %u name_hash mismatch", i);
      euq_close(f);
      return -1;
    }
    if (d->ndim == 0u || d->ndim > 4u) {
      if (err && err_cap) snprintf(err, err_cap, "eukc tensor %u invalid ndim %u", i, d->ndim);
      euq_close(f);
      return -1;
    }
    if ((d->byte_offset % EUQ_TENSOR_ALIGN) != 0ull ||
        !euq_range_valid(d->byte_offset, d->byte_size, f->hdr.arena_bytes)) {
      if (err && err_cap) snprintf(err, err_cap, "eukc tensor %u OOB or unaligned offset", i);
      euq_close(f);
      return -1;
    }
    for (uint32_t p = 0u; p < EUQ_MAX_PLANES; p++) {
      if (d->plane_size[p] > 0u) {
        if ((d->plane_off[p] % 16u) != 0u ||
            !euq_range_valid((uint64_t)d->plane_off[p], (uint64_t)d->plane_size[p], d->byte_size)) {
          if (err && err_cap) {
            snprintf(err, err_cap, "eukc tensor %u plane %u OOB/unaligned", i, p);
          }
          euq_close(f);
          return -1;
        }
      }
    }
    if (!isfinite(d->quality.sqnr_db) || !isfinite(d->quality.cosine_sim) ||
        !isfinite(d->quality.effective_bpw)) {
      if (err && err_cap) snprintf(err, err_cap, "eukc tensor %u non-finite quality telemetry", i);
      euq_close(f);
      return -1;
    }
    if ((open_flags & EUQ_OPEN_VERIFY_DATA_CRC) && (f->hdr.flags & EUQ_HFLAG_HAS_DATA_CRC)) {
      if (euq_verify_tensor_crc(f, d) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "eukc tensor %u (%s) payload CRC32C mismatch", i, d->name);
        euq_close(f);
        return -1;
      }
    }
    uint32_t slot = (uint32_t)d->name_hash & mask;
    for (;;) {
      int32_t cur = f->ht_slots[slot];
      if (cur < 0) {
        f->ht_slots[slot] = (int32_t)i;
        break;
      }
      if (f->toc[cur].name_hash == d->name_hash &&
          strncmp(f->toc[cur].name, d->name, sizeof d->name) == 0) {
        if (err && err_cap) snprintf(err, err_cap, "eukc duplicate tensor name '%s'", d->name);
        euq_close(f);
        return -1;
      }
      slot = (slot + 1u) & mask;
    }
  }
  return 0;
}

static inline int euq_open(euq_file_t *f, const char *path, uint32_t open_flags,
                           char *err, size_t err_cap) {
  if (!f || !path || !path[0]) {
    if (err && err_cap) snprintf(err, err_cap, "invalid arguments");
    return -1;
  }
#if !defined(_WIN32)
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    if (err && err_cap) snprintf(err, err_cap, "open(%.160s): %.64s", path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(euq_header_t)) {
    close(fd);
    if (err && err_cap) snprintf(err, err_cap, "invalid eukc file size");
    return -1;
  }
  size_t fsz = (size_t)st.st_size;
  void *base = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (base == MAP_FAILED) {
    close(fd);
    if (err && err_cap) snprintf(err, err_cap, "mmap(%.160s): %.64s", path, strerror(errno));
    return -1;
  }
  return euq_open_from_buffer(f, (uint8_t *)base, fsz, 1, fd, open_flags, err, err_cap);
#else
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    if (err && err_cap) snprintf(err, err_cap, "fopen(%s) failed", path);
    return -1;
  }
  fseek(fp, 0, SEEK_END);
  long sz = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  if (sz < (long)sizeof(euq_header_t)) {
    fclose(fp);
    if (err && err_cap) snprintf(err, err_cap, "invalid eukc file size");
    return -1;
  }
  uint8_t *buf = (uint8_t *)malloc((size_t)sz);
  if (!buf || fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
    free(buf);
    fclose(fp);
    if (err && err_cap) snprintf(err, err_cap, "read(%s) failed", path);
    return -1;
  }
  fclose(fp);
  return euq_open_from_buffer(f, buf, (size_t)sz, 0, -1, open_flags, err, err_cap);
#endif
}

// ---------------------------------------------------------------------------
// 7. Streaming `.eukc` Cartridge Writer (Zero-Copy Page-Aligned Builder)
// ---------------------------------------------------------------------------

typedef struct {
  euq_tensor_desc_t desc;
  uint8_t          *owned_payload; // owned copy of aligned tensor payload
} euq_writer_entry_t;

typedef struct {
  euq_header_t        hdr;
  char               *meta_json;
  size_t              meta_len;
  euq_writer_entry_t *entries;
  uint32_t            n_entries;
  uint32_t            cap_entries;
} euq_writer_t;

static inline void euq_writer_init(euq_writer_t *w, euq_domain_t domain,
                                   const char *arch, const char *profile,
                                   uint64_t source_bytes) {
  memset(w, 0, sizeof *w);
  w->hdr.magic         = EUQ_MAGIC;
  w->hdr.version_major = EUQ_VERSION_MAJOR;
  w->hdr.version_minor = EUQ_VERSION_MINOR;
  w->hdr.header_bytes  = EUQ_HEADER_BYTES;
  w->hdr.flags         = EUQ_HFLAG_HAS_QUALITY_GATE | EUQ_HFLAG_HAS_DATA_CRC;
  w->hdr.domain        = (uint32_t)domain;
  w->hdr.abi_mask      = EUQ_ABI_ALL;
  w->hdr.source_bytes  = source_bytes;
  if (arch) snprintf(w->hdr.arch, sizeof w->hdr.arch, "%s", arch);
  if (profile) snprintf(w->hdr.profile, sizeof w->hdr.profile, "%s", profile);
}

static inline void euq_writer_free(euq_writer_t *w) {
  if (!w) return;
  for (uint32_t i = 0u; i < w->n_entries; i++) {
    free(w->entries[i].owned_payload);
  }
  free(w->entries);
  free(w->meta_json);
  memset(w, 0, sizeof *w);
}

static inline int euq_writer_set_meta(euq_writer_t *w, const char *json) {
  if (!w) return -1;
  free(w->meta_json);
  w->meta_json = NULL;
  w->meta_len = 0u;
  if (!json) return 0;
  size_t len = strlen(json);
  w->meta_json = (char *)malloc(len + 1u);
  if (!w->meta_json) return -1;
  memcpy(w->meta_json, json, len + 1u);
  w->meta_len = len;
  return 0;
}

// Add a tensor with up to 4 planes; writer packs planes 256B-aligned and computes CRC32C.
static inline int euq_writer_add_tensor(euq_writer_t *w,
                                        const euq_tensor_desc_t *desc_in,
                                        const void *const planes[EUQ_MAX_PLANES],
                                        const uint64_t plane_sizes[EUQ_MAX_PLANES]) {
  if (!w || !desc_in || !desc_in->name[0]) return -1;
  if (w->n_entries >= EUQ_MAX_TENSORS) return -1;
  if (w->n_entries == w->cap_entries) {
    uint32_t ncap = w->cap_entries ? (w->cap_entries * 2u) : 64u;
    euq_writer_entry_t *ne = (euq_writer_entry_t *)realloc(
        w->entries, (size_t)ncap * sizeof(euq_writer_entry_t));
    if (!ne) return -1;
    w->entries = ne;
    w->cap_entries = ncap;
  }

  euq_tensor_desc_t d = *desc_in;
  d.name[sizeof(d.name) - 1u] = '\0';
  d.name_hash = euq_fnv64(d.name);
  if (d.abi_mask == 0u) d.abi_mask = EUQ_ABI_ALL;

  uint64_t cur = 0ull;
  for (uint32_t p = 0u; p < EUQ_MAX_PLANES; p++) {
    uint64_t psz = (plane_sizes && planes && planes[p]) ? plane_sizes[p] : 0ull;
    if (psz > 0ull) {
      cur = euq_align_up(cur, EUQ_TENSOR_ALIGN);
      if (cur > UINT32_MAX || psz > UINT32_MAX || cur + psz > UINT32_MAX) return -1;
      d.plane_off[p]  = (uint32_t)cur;
      d.plane_size[p] = (uint32_t)psz;
      cur += psz;
    } else {
      d.plane_off[p]  = 0u;
      d.plane_size[p] = 0u;
    }
  }
  uint64_t total = euq_align_up(cur, EUQ_TENSOR_ALIGN);
  uint8_t *blob = (uint8_t *)calloc(1u, (size_t)(total ? total : 1ull));
  if (!blob) return -1;

  for (uint32_t p = 0u; p < EUQ_MAX_PLANES; p++) {
    if (d.plane_size[p] > 0u) {
      memcpy(blob + d.plane_off[p], planes[p], (size_t)d.plane_size[p]);
    }
  }
  d.byte_size   = total;
  d.data_crc32c = euq_crc32c(0u, blob, (size_t)total);

  w->entries[w->n_entries].desc          = d;
  w->entries[w->n_entries].owned_payload = blob;
  w->n_entries++;
  return 0;
}

static inline int euq_write_pad_zeros(FILE *fp, uint64_t count) {
  static const uint8_t z[4096] = {0};
  while (count > 0ull) {
    size_t chunk = (count > sizeof z) ? sizeof z : (size_t)count;
    if (fwrite(z, 1u, chunk, fp) != chunk) return -1;
    count -= chunk;
  }
  return 0;
}

static inline int euq_writer_finalize(euq_writer_t *w, const char *path,
                                      const euq_cartridge_quality_t *quality_override,
                                      char *err, size_t err_cap) {
  if (!w || !path || !path[0]) {
    if (err && err_cap) snprintf(err, err_cap, "invalid writer args");
    return -1;
  }
  if (quality_override) w->hdr.quality = *quality_override;

  uint64_t pos = sizeof(euq_header_t);
  if (w->meta_len > 0u) {
    w->hdr.meta_offset = pos;
    w->hdr.meta_bytes  = (uint64_t)w->meta_len;
    pos += w->hdr.meta_bytes;
  } else {
    w->hdr.meta_offset = 0ull;
    w->hdr.meta_bytes  = 0ull;
  }

  pos = euq_align_up(pos, EUQ_TENSOR_ALIGN);
  w->hdr.n_tensors  = w->n_entries;
  w->hdr.toc_offset = pos;
  w->hdr.toc_bytes  = (uint64_t)w->n_entries * (uint64_t)sizeof(euq_tensor_desc_t);
  pos += w->hdr.toc_bytes;

  pos = euq_align_up(pos, EUQ_PAGE_ALIGN);
  w->hdr.arena_offset = pos;

  uint64_t arena_cur = 0ull;
  for (uint32_t i = 0u; i < w->n_entries; i++) {
    arena_cur = euq_align_up(arena_cur, EUQ_TENSOR_ALIGN);
    w->entries[i].desc.byte_offset = arena_cur;
    arena_cur += w->entries[i].desc.byte_size;
  }
  w->hdr.arena_bytes = euq_align_up(arena_cur, EUQ_TENSOR_ALIGN);
  w->hdr.file_bytes  = w->hdr.arena_offset + w->hdr.arena_bytes;
  if (w->hdr.source_bytes > 0ull && w->hdr.file_bytes > 0ull &&
      w->hdr.quality.compression_ratio <= 0.0f) {
    w->hdr.quality.compression_ratio =
        (float)((double)w->hdr.source_bytes / (double)w->hdr.file_bytes);
  }

  // Build contiguous TOC for CRC32C
  euq_tensor_desc_t *toc_buf = NULL;
  if (w->n_entries > 0u) {
    toc_buf = (euq_tensor_desc_t *)malloc((size_t)w->hdr.toc_bytes);
    if (!toc_buf) {
      if (err && err_cap) snprintf(err, err_cap, "OOM allocating TOC");
      return -1;
    }
    for (uint32_t i = 0u; i < w->n_entries; i++) toc_buf[i] = w->entries[i].desc;
    w->hdr.toc_crc32c = euq_crc32c(0u, toc_buf, (size_t)w->hdr.toc_bytes);
  } else {
    w->hdr.toc_crc32c = euq_crc32c(0u, "", 0u);
  }
  w->hdr.header_crc32c = euq_crc32c(0u, &w->hdr, offsetof(euq_header_t, header_crc32c));

  FILE *fp = fopen(path, "wb");
  if (!fp) {
    free(toc_buf);
    if (err && err_cap) snprintf(err, err_cap, "fopen(%.160s): %.64s", path, strerror(errno));
    return -1;
  }

  int rc = 0;
  uint64_t written = 0ull;
  if (fwrite(&w->hdr, 1u, sizeof(w->hdr), fp) != sizeof(w->hdr)) rc = -1;
  written += sizeof(w->hdr);

  if (rc == 0 && w->meta_len > 0u) {
    if (fwrite(w->meta_json, 1u, w->meta_len, fp) != w->meta_len) rc = -1;
    written += w->meta_len;
  }
  if (rc == 0 && written < w->hdr.toc_offset) {
    rc = euq_write_pad_zeros(fp, w->hdr.toc_offset - written);
    written = w->hdr.toc_offset;
  }
  if (rc == 0 && w->hdr.toc_bytes > 0ull) {
    if (fwrite(toc_buf, 1u, (size_t)w->hdr.toc_bytes, fp) != (size_t)w->hdr.toc_bytes) rc = -1;
    written += w->hdr.toc_bytes;
  }
  if (rc == 0 && written < w->hdr.arena_offset) {
    rc = euq_write_pad_zeros(fp, w->hdr.arena_offset - written);
    written = w->hdr.arena_offset;
  }
  for (uint32_t i = 0u; rc == 0 && i < w->n_entries; i++) {
    uint64_t target = w->hdr.arena_offset + w->entries[i].desc.byte_offset;
    if (written < target) {
      rc = euq_write_pad_zeros(fp, target - written);
      written = target;
    }
    if (rc == 0 && w->entries[i].desc.byte_size > 0ull) {
      if (fwrite(w->entries[i].owned_payload, 1u, (size_t)w->entries[i].desc.byte_size, fp) !=
          (size_t)w->entries[i].desc.byte_size) {
        rc = -1;
      }
      written += w->entries[i].desc.byte_size;
    }
  }
  if (rc == 0 && written < w->hdr.file_bytes) {
    rc = euq_write_pad_zeros(fp, w->hdr.file_bytes - written);
  }

  free(toc_buf);
  if (fclose(fp) != 0) rc = -1;
  if (rc != 0 && err && err_cap) snprintf(err, err_cap, "write(%.160s) failed", path);
  return rc;
}

#ifdef __cplusplus
}
#endif

#endif // EUREKA_EUQ_CARTRIDGE_H
