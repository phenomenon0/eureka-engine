// quant/euq_mm.h — EUQ-MM4 / EUQ-MM8 Outlier-Channel-Split Multimodal & Perception Requantization
//
// Solves ViT / Multimodal Vision Encoder [CLS] & register-token channel spikes (100x-500x):
//   1. Outlier-Channel-Split: extracts top-1%..1.5% hot input channels (K_hot, 16-aligned) into a
//      coalesced dense FP16 side-lane; rotates remaining bulk channels (K_bulk -> K_bulk_pad, 64-aligned)
//      via orthogonal Block-64 Walsh-Hadamard + Rademacher Sign Transform (FWHT-64) and quantizes to
//      signed INT4 [-7..+7] (EUQ-MM4: W4A8 284-TOPS & W4A4 568-TOPS IMMA) or INT8 (EUQ-MM8).
//   2. Cross-Modal Attention-Bridge Preservation: automatically retains vision-to-LLM projector
//      layers (`mm.*`, `multi_modal_projector`, `merger`), SAM 3 Presence Head / Mask Decoder /
//      Prompt Encoder, and Detector / Pose / OBB / Depth prediction heads in high precision
//      (`EUQ_FMT_MM8_OUTLIER` or `EUQ_FMT_F16`).

#ifndef EUREKA_EUQ_MM_H
#define EUREKA_EUQ_MM_H

#include "euq_cartridge.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// 1. Configuration, Packed Tensor & Telemetry Types
// ---------------------------------------------------------------------------

typedef struct {
  float    hot_frac;            // Fraction of K in FP16 hot side-lane (default 0.012f = 1.2%)
  int      min_hot_channels;    // Minimum K_hot (default 16, always rounded up to multiple of 16)
  int      group_size;          // Bulk scale granularity along K: 0 = per-row (fastest IMMA), 64 = per-block-64
  int      hadamard_blk;        // Orthogonal rotation block size (default 64; 0 = disabled)
  uint32_t rht_seed;            // Rademacher sign seed (default EUQ_DEFAULT_RHT_SEED)
  int      use_mse_clip;        // 1 = MSE-optimal clipping search per row/group; 0 = absmax
  int      preserve_bridges;    // 1 = keep cross-modal projectors & perception heads in MM8/FP16
  int      compress_pos_embd;   // 1 = store huge F32 position embeddings as FP16 (0 = keep raw)
  uint32_t bulk_fmt;            // EUQ_FMT_MM4_OUTLIER (default) or EUQ_FMT_MM8_OUTLIER
  uint32_t bridge_fmt;          // EUQ_FMT_MM8_OUTLIER (default) or EUQ_FMT_F16
} euq_mm_config_t;

typedef struct {
  int       N;                  // Logical output rows
  int       K;                  // Logical input cols
  int       N_pad;              // align_up(N, 16)
  int       K_hot;              // Hot channel count (multiple of 16, 0 if disabled)
  int       K_bulk;             // K - K_hot
  int       K_bulk_pad;         // align_up(K_bulk, 64)
  int       group_size;         // 0 (per-row) or 64
  int       hadamard_blk;       // 0 or 64
  uint32_t  rht_seed;
  uint32_t  fmt;                // EUQ_FMT_MM4_OUTLIER or EUQ_FMT_MM8_OUTLIER
  uint32_t  flags;              // EUQ_TFLAG_*
  int       owns_memory;        // 1 if heap-owned, 0 if zero-copy mmap view into .eukc

  // Plane 0: Bulk quantized weights [N_pad, K_bulk_pad/2] (MM4) or [N_pad, K_bulk_pad] (MM8)
  uint8_t  *bulk_q;
  size_t    bulk_q_bytes;

  // Plane 1: Bulk scales: float[N_pad] if group_size==0, else float[N_pad * (K_bulk_pad/group_size)]
  float    *bulk_scales;
  size_t    bulk_scales_bytes;

  // Plane 2: Dense FP16 hot-channel weights [N_pad, K_hot] (row-major)
  uint16_t *hot_w_f16;
  size_t    hot_w_bytes;

  // Plane 3: Channel map: uint16_t hot_idx[K_hot] followed by uint16_t bulk_idx[K_bulk]
  uint16_t *chan_map;
  size_t    chan_map_bytes;
} euq_mm_packed_t;

typedef struct {
  float sqnr_db;
  float cosine_sim;
  float rms_rel_err;
  float max_abs_err;
  float mean_abs_err;
  float effective_bpw;
} euq_mm_metrics_t;

typedef struct {
  uint32_t n_tensors;
  uint32_t n_mm4_tensors;
  uint32_t n_bridge_tensors;
  uint32_t n_dense_tensors;
  uint64_t source_bytes;
  uint64_t eukc_bytes;
  double   compression_ratio;
  double   avg_effective_bpw;
  double   mean_weight_sqnr_db;
  double   min_weight_sqnr_db;
  double   mean_weight_cosine;
  double   min_weight_cosine;
  double   repack_ms;
} euq_mm_model_stats_t;

// ---------------------------------------------------------------------------
// 2. Scalar Helpers & Orthogonal Block-64 FWHT (Bit-Exact CPU <-> CUDA)
// ---------------------------------------------------------------------------

static inline euq_mm_config_t euq_mm_default_config(void) {
  euq_mm_config_t c;
  c.hot_frac          = 0.012f;
  c.min_hot_channels  = 16;
  c.group_size        = 0;
  c.hadamard_blk      = 64;
  c.rht_seed          = EUQ_DEFAULT_RHT_SEED;
  c.use_mse_clip      = 1;
  c.preserve_bridges  = 1;
  c.compress_pos_embd = 1;
  c.bulk_fmt          = EUQ_FMT_MM4_OUTLIER;
  c.bridge_fmt        = EUQ_FMT_MM8_OUTLIER;
  return c;
}

static inline float euq_mm_rht_sgn(uint32_t k, uint32_t seed) {
  uint32_t h = (k ^ seed) * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1u) ? 1.0f : -1.0f;
}

uint16_t euq_mm_f32_to_f16(float f);
float    euq_mm_f16_to_f32(uint16_t h);
float    euq_mm_bf16_to_f32(uint16_t b);

// In-place orthogonal Block-64 Walsh-Hadamard + Rademacher Sign Transform (len % 64 == 0).
// Forward: v <- H_64 * diag(sgn) * v
// Inverse: v <- diag(sgn) * H_64 * v (exact inverse since H_64 is symmetric orthogonal!)
void euq_mm_fwht64_forward(float *v, int len, uint32_t seed);
void euq_mm_fwht64_inverse(float *v, int len, uint32_t seed);

// Returns 1 if tensor name is a Cross-Modal Attention Bridge or Perception Decision Head.
int euq_mm_is_bridge_tensor(const char *name);

// ---------------------------------------------------------------------------
// 3. Packing, Unpacking, CPU Reference Forward & Quality Metrics
// ---------------------------------------------------------------------------

// Pack a 2D row-major matrix W[N, K] into EUQ-MM4 or EUQ-MM8 split-plane format.
// act_rms: optional calibration activation channel RMS [K] (NULL = weight-only outlier scoring).
int  euq_mm_pack_matrix(const float *W, int N, int K, const float *act_rms,
                        const euq_mm_config_t *cfg, euq_mm_packed_t *out);
void euq_mm_free_packed(euq_mm_packed_t *p);

// Exact effective bits-per-weight including all 4 planes.
float euq_mm_effective_bpw(const euq_mm_packed_t *p);

// Reconstruct approximate W_out[N, K] (FP32) from packed EUQ-MM4/MM8 tensor.
int euq_mm_dequant_cpu(const euq_mm_packed_t *p, float *W_out);

// Exact CPU reference GEMM matching the GPU kernels:
//   Y[M, N] = X_hot[M, K_hot] @ W_hot^T + Q_act(FWHT(X_bulk)) @ W_bulk^T + bias
// act_bits: 8 for W4A8 / W8A8, 4 for W4A4, 0 for FP32 unquantized activations (weight-only).
int euq_mm_linear_cpu(const float *X, const euq_mm_packed_t *p, const float *bias,
                      float *Y, int M, int act_bits);

// Compute SQNR (dB), cosine similarity, RMS relative error, max/mean abs error.
void euq_mm_eval_metrics(const float *ref, const float *hat, size_t n, euq_mm_metrics_t *out);

// ---------------------------------------------------------------------------
// 4. `.eukc` Integration & Real GGUF Multimodal Repacker
// ---------------------------------------------------------------------------

int euq_mm_add_to_writer(euq_writer_t *w, const char *name, const euq_mm_packed_t *p,
                         const euq_tensor_quality_t *q, uint32_t extra_flags);

// Create a zero-copy view over an mmap'd `.eukc` tensor (valid while `f` remains open).
int euq_mm_view_from_eukc(const euq_file_t *f, const euq_tensor_desc_t *d,
                          euq_mm_packed_t *out_view);

// Repack a real GGUF multimodal vision encoder (e.g. mmproj-Qwen4 BF16, mmproj-Gemma4 F16)
// into a verified 16 KiB page-aligned `.eukc` v1 cartridge with baked-in quality telemetry.
int euq_mm_repack_gguf_to_eukc(const char *gguf_path, const char *eukc_path,
                               const euq_mm_config_t *cfg,
                               euq_mm_model_stats_t *out_stats,
                               char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif // EUREKA_EUQ_MM_H
