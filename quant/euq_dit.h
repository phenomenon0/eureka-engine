// quant/euq_dit.h — Eureka v2 Novel Video, Image & Audio DiT/VAE Repacking & Requantization
//
// Implements 3 clean-room multimodal quantization schemes aligned with `.eukc` v1:
//   1. EUQ-SVD4    : SmoothQuant + truncated SVD low-rank FP16 outlier branch (r=16/32)
//                    + block-64 FWHT Hadamard rotation + 128B warp-swizzled m16n8k64.s4 W4A4
//   2. EUQ-StepMix : Timestep-progressive nested residual cartridge (base 4-bit EUQ-SVD4
//                    for early noisy steps t >= t_thresh, plus optional +2 bpw signed residual
//                    plane reconstructed in registers as q6 = (q4<<2) + (u2-2) for W6A8
//                    m16n8k32.s8 final detail steps with zero weight reload and 0 extra scales)
//   3. EUQ-VAE3D   : Temporal-flicker-free 3D Causal Video VAE & Conv1D+Snake Audio Vocoder
//                    mixed-precision requantization with spatial + inter-frame Δt flicker gates
//
// Zero external dependencies; strict C11 / C++17 / CUDA compatible.
#ifndef EUQ_DIT_H
#define EUQ_DIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* 1. Constants, `.eukc` v1 Aligned Descriptor IDs & Layout Flags            */
/* ========================================================================= */

#define EUQ_DIT_FWHT_BLOCK       64u
#define EUQ_DIT_RHT_SEED         0x51A7F00Du
#define EUQ_DIT_TILE_N           16u
#define EUQ_DIT_TILE_K           128u
#define EUQ_DIT_PLANE_ALIGN      256u
#define EUQ_DIT_TENSOR_ALIGN     256u
#define EUQ_DIT_PAGE_ALIGN       16384u

/* Exact `.eukc` v1 format IDs (1:1 synced with quant/euq_cartridge.h). */
#define EUQ_FMT_SVD4_S4_ID       30u  /* EUQ_FMT_SVD4_S4 */
#define EUQ_FMT_STEPMIX_S4_R2_ID 31u  /* EUQ_FMT_SVD4_STEP6 */
#define EUQ_FMT_VAE3D_MIX_ID     32u  /* EUQ_FMT_VAE3D_MIX */

typedef enum {
  EUQ_DIT_MODE_FP16         = 0,
  EUQ_DIT_MODE_W8A8         = 1,
  EUQ_DIT_MODE_W4A8         = 2,
  EUQ_DIT_MODE_NAIVE_W4A4   = 3,
  EUQ_DIT_MODE_SVD4_ROW     = 4,
  EUQ_DIT_MODE_SVD4_G128    = 5,
  EUQ_DIT_MODE_STEPMIX_W6A8 = 6
} EuqDitMode;

/* Exact bit-compatible tensor flags matching quant/euq_cartridge.h (EUQ_TFLAG_*). */
#ifndef EUQ_DIT_FLAG_HAS_FWHT64
#  define EUQ_DIT_FLAG_HAS_FWHT64     (1u << 0)  /* EUQ_TFLAG_HADAMARD */
#endif
#ifndef EUQ_DIT_FLAG_WARP_SWIZZLE
#  define EUQ_DIT_FLAG_WARP_SWIZZLE   (1u << 1)  /* EUQ_TFLAG_WARP_SWIZZLE */
#endif
#ifndef EUQ_DIT_FLAG_HAS_STEP_R2
#  define EUQ_DIT_FLAG_HAS_STEP_R2    (1u << 4)  /* EUQ_TFLAG_HAS_REFINE_2B */
#endif
#ifndef EUQ_DIT_FLAG_PER_ROW_SCALE
#  define EUQ_DIT_FLAG_PER_ROW_SCALE  (1u << 5)  /* EUQ_TFLAG_PER_ROW_SCALE */
#endif
#ifndef EUQ_DIT_FLAG_ACT_INT4_READY
#  define EUQ_DIT_FLAG_ACT_INT4_READY (1u << 6)  /* EUQ_TFLAG_ACT_INT4_READY */
#endif
#ifndef EUQ_DIT_FLAG_SIGNED_INT4
#  define EUQ_DIT_FLAG_SIGNED_INT4    (1u << 8)  /* EUQ_TFLAG_SIGNED_INT4 */
#endif
#ifndef EUQ_DIT_FLAG_SPLIT_PLANE
#  define EUQ_DIT_FLAG_SPLIT_PLANE    (1u << 9)  /* EUQ_TFLAG_SPLIT_PLANE */
#endif
#ifndef EUQ_DIT_FLAG_VAE3D_BOUNDARY
#  define EUQ_DIT_FLAG_VAE3D_BOUNDARY (1u << 10) /* EUQ_TFLAG_VAE3D_BOUNDARY */
#endif
#ifndef EUQ_DIT_FLAG_G128
#  define EUQ_DIT_FLAG_G128           (1u << 11) /* EUQ_TFLAG_G128 */
#endif
/* Lane-local semantic flags (upper bits, zero overlap with EUQ_TFLAG_0..15) */
#define EUQ_DIT_FLAG_HAS_SMOOTH       (1u << 16)
#define EUQ_DIT_FLAG_HAS_SVD          (1u << 17)

typedef enum {
  EUQ_VAE_LAYER_BOUNDARY_IN    = 0, /* conv_in / decoder.conv1 / conv_pre -> keep FP16/W8A8 */
  EUQ_VAE_LAYER_BOUNDARY_OUT   = 1, /* conv_out / decoder.head.2 / conv_post -> keep FP16 */
  EUQ_VAE_LAYER_TEMPORAL_UP    = 2, /* time_conv / causal temporal up (kurt > 100) -> keep FP16/W8A8 */
  EUQ_VAE_LAYER_INTERIOR_3D    = 3, /* 3D/2D interior residual convs -> safe for EUQ-SVD4 / W4A8 */
  EUQ_VAE_LAYER_AUDIO_RESBLOCK = 4  /* Conv1D vocoder resblocks -> safe for W4A8/SVD4, Snake alpha FP32 */
} EuqVaeLayerKind;

/* ========================================================================= */
/* 2. Packed Split-Plane Cartridge Structures                                */
/* ========================================================================= */

typedef struct {
  int      rank;              /* 0, 16, or 32 */
  int      group_size;        /* 0 (per-row) or 128 (per-128-element group) */
  uint32_t flags;             /* bitmask of EuqDitFlags */
  uint32_t rht_seed;          /* Rademacher sign seed for block-64 FWHT */
  float    smooth_alpha;      /* SmoothQuant migration exponent (default 0.5f) */
  float    t_step_threshold;  /* EUQ-StepMix detail threshold (default 0.25f) */
  int      svd_power_iters;   /* Randomized SVD power iterations (default 2) */
} EuqSvd4Config;

/* `.eukc` v1 compatible split-plane tensor descriptor & telemetry record. */
typedef struct {
  uint32_t fmt_id;            /* EUQ_FMT_SVD4_S4_ID / EUQ_FMT_STEPMIX_S4_R2_ID */
  uint32_t flags;             /* EuqDitFlags */
  uint32_t n_rows;            /* logical N (output channels) */
  uint32_t k_cols;            /* logical K (input channels) */
  uint32_t n_pad;             /* align16(N) */
  uint32_t k_pad;             /* align128(K) */
  uint16_t rank_r;            /* 0, 16, or 32 */
  uint16_t group_size;        /* 0 or 128 */
  uint16_t fwht_block;        /* 64 or 0 */
  uint16_t reserved0;
  uint32_t rht_seed;
  float    t_step_threshold;
  uint64_t q4_off;            /* plane 0: [N_pad/16, K_pad/128, 16, 64B] */
  uint64_t scales_off;        /* plane 1: [K_pad/128, N_pad] FP16 or [N_pad] FP32 */
  uint64_t smooth_off;        /* plane 2: [K_pad] FP32 1/s_j */
  uint64_t svd_u_off;         /* plane 3a: [N_pad, R] FP16 */
  uint64_t svd_v_off;         /* plane 3b: [R, K_pad] FP16 (V_eff = V * diag(1/s)) */
  uint64_t step_r2_off;       /* plane 4 (optional): [N_pad/16, K_pad/128, 16, 32B] */
  uint64_t total_bytes;       /* 256B-aligned total payload bytes */
  uint32_t payload_crc32;     /* Castagnoli CRC32C over serialized split-plane payload */
  float    bpw_base;          /* effective bits/weight for W4A4 base path */
  float    bpw_stepmix;       /* effective bits/weight including +2 bpw refinement */
  float    sqnr_db;           /* measured telemetry */
  float    cosine;
  float    psnr_db;
  float    ssim;
  float    dt_psnr_db;
} EuqDitCartridgeDesc;

typedef struct {
  int      N;
  int      K;
  int      N_pad;
  int      K_pad;
  int      rank;
  int      group_size;
  uint32_t flags;
  uint32_t rht_seed;
  float    smooth_alpha;
  float    t_step_threshold;

  /* 256B-aligned split-plane buffers */
  uint8_t  *q4_tiles;         /* [N_pad/16, K_pad/128, 16, 64] swizzled signed s4 */
  uint16_t *w_scales_f16;     /* [K_pad/128, N_pad] FP16 (when group_size == 128) */
  float    *w_scales_f32;     /* [N_pad] FP32 (when group_size == 0) */
  float    *smooth_s_inv;     /* [K_pad] FP32 (1 / s_j) */
  uint16_t *svd_u_f16;        /* [N_pad, rank] FP16 */
  uint16_t *svd_v_f16;        /* [rank, K_pad] FP16 (V_eff = V * diag(s_inv)) */
  uint8_t  *step_r2_tiles;    /* [N_pad/16, K_pad/128, 16, 32] optional u2 in {0..3} */
} EuqSvd4Tensor;

typedef struct {
  double mse;
  double rmse;
  double psnr_db;
  double ssim;
  double cosine;
  double sqnr_db;
  double max_abs_err;
  double rel_l2;
} EuqQualityMetrics;

typedef struct {
  EuqQualityMetrics spatial;
  double dt_l1_mean;          /* mean |dY_q - dY_ref| over inter-frame diffs */
  double dt_l1_max;           /* peak inter-frame diff error */
  double dt_psnr_db;          /* PSNR of frame-to-frame difference Y[t]-Y[t-1] */
  double flicker_ratio;       /* RMS(dY_q - dY_ref) / RMS(dY_ref) */
  double audio_si_sdr_db;     /* scale-invariant SDR for audio vocoder */
  double audio_lsd_db;        /* log-spectral distance (dB) for audio vocoder */
} EuqTemporalMetrics;

/* ========================================================================= */
/* 3. Numeric, Alignment, Swizzle & Integrity Helpers                        */
/* ========================================================================= */

static inline int euq_dit_align_up_i(int v, int a) {
  return (v + a - 1) / a * a;
}

static inline size_t euq_dit_align_up_z(size_t v, size_t a) {
  return (v + a - 1u) / a * a;
}

/* Exact 64-byte row XOR swizzle matching Ampere ldmatrix.x4 & cp.async.16 */
static inline int euq_dit_swiz64_b_host(int r, int c16) {
  return (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
}

uint16_t euq_dit_f32_to_f16(float f);
float    euq_dit_f16_to_f32(uint16_t h);
float    euq_dit_bf16_to_f32(uint16_t b);
float    euq_dit_fp8_e4m3_to_f32(uint8_t b);
uint32_t euq_dit_crc32c(const void *data, size_t len);
uint64_t euq_dit_splitmix64(uint64_t *state);
float    euq_dit_randn_f32(uint64_t *state);

/* ========================================================================= */
/* 4. Core Transform & Factorization Primitives                              */
/* ========================================================================= */

/* Deterministic Rademacher sign (+1.0f or -1.0f) for index k and seed. */
float euq_dit_rht_sign(uint32_t seed, int k);

/* Orthonormal 64-point Fast Walsh-Hadamard Transform (in-place, scaled by 1/8). */
void euq_dit_fwht64_inplace(float v[64]);

/* Apply Rademacher signs + block-64 FWHT along rows [0..rows-1] of length K (K%64==0). */
void euq_dit_rht64_rows(float *mat, int rows, int K, uint32_t seed);

/* Compute SmoothQuant migration factors s[K] and s_inv[K] from activation & weight peaks. */
void euq_dit_compute_smooth_scales(
    const float *act_col_absmax, const float *W, int N, int K,
    float alpha, float *s_out, float *s_inv_out);

/* Randomized truncated SVD: W[N, K] ~= U[N, rank] @ V[rank, K] (factors absorb sqrt(sigma)). */
int euq_dit_randomized_svd(
    const float *W, int N, int K, int rank, int power_iters, uint64_t seed,
    float *U_out, float *V_out);

/* ========================================================================= */
/* 5. EUQ-SVD4 & EUQ-StepMix Packing, Serialization & CPU Reference          */
/* ========================================================================= */

EuqSvd4Config euq_svd4_default_config(int rank, int group_size, int enable_step_r2);

/* Pack FP32 weight W[N, K] into 128B warp-swizzled EUQ-SVD4 (+ optional StepMix +2b). */
int euq_svd4_pack(
    const float *W, const float *act_col_absmax, int N, int K,
    const EuqSvd4Config *cfg, EuqSvd4Tensor *out);

void euq_svd4_free(EuqSvd4Tensor *t);

/* Compute effective bits per weight (base W4A4 vs StepMix W4+2). */
void euq_svd4_effective_bpw(const EuqSvd4Tensor *t, double *bpw_base, double *bpw_stepmix);

/* Build `.eukc` v1 aligned split-plane descriptor & optionally serialize to contiguous blob. */
int euq_svd4_build_cartridge_desc(
    const EuqSvd4Tensor *t, EuqDitCartridgeDesc *desc_out,
    uint8_t *blob_out, size_t blob_cap);

/* Validate serialized split-plane blob integrity (alignment, bounds, CRC32C). */
int euq_svd4_verify_cartridge_blob(
    const EuqDitCartridgeDesc *desc, const uint8_t *blob, size_t blob_len);

/* CPU reference forward passes (exact bit-for-bit algorithmic ground truth for GPU tests). */
int euq_svd4_ref_forward_w4a4(
    const float *X, const EuqSvd4Tensor *W, const float *bias,
    int M, float *Y_out);

int euq_svd4_ref_forward_w6a8(
    const float *X, const EuqSvd4Tensor *W, const float *bias,
    int M, float *Y_out);

/* Baseline reference forward passes for paired quality comparisons. */
int euq_dit_ref_forward_fp32(const float *X, const float *W, const float *bias, int M, int N, int K, float *Y);
int euq_dit_ref_forward_fp16(const float *X, const float *W, const float *bias, int M, int N, int K, float *Y);
int euq_dit_ref_forward_w8a8(const float *X, const float *W, const float *bias, int M, int N, int K, float *Y);
int euq_dit_ref_forward_w4a8(const float *X, const float *W, const float *bias, int M, int N, int K, int group_size, float *Y);
int euq_dit_ref_forward_naive_w4a4(const float *X, const float *W, const float *bias, int M, int N, int K, int group_size, float *Y);

/* ========================================================================= */
/* 6. Quality Metrics & EUQ-VAE3D (3D Causal Video VAE & Conv1D+Snake)       */
/* ========================================================================= */

void euq_dit_compute_quality_metrics(
    const float *ref, const float *cand, int n_elems, int width_hint,
    EuqQualityMetrics *out);

void euq_dit_compute_temporal_metrics(
    const float *ref, const float *cand, int T, int H, int W, int C,
    EuqTemporalMetrics *out);

void euq_dit_compute_audio_metrics(
    const float *ref, const float *cand, int n_samples,
    EuqTemporalMetrics *out);

/* Classify a 3D VAE or Audio Vocoder layer from name, shape & weight kurtosis. */
EuqVaeLayerKind euq_vae3d_classify_layer(
    const char *layer_name, int c_out, int c_in, int kt, int kh, int kw,
    double weight_kurtosis);

/* Causal 3D Conv (left temporal padding kt-1, symmetric spatial padding) via im2col+GEMM. */
int euq_vae3d_eval_conv3d(
    const float *X_thwc, const float *W_co_ci_kt_kh_kw, const float *bias,
    int T, int H, int W_dim, int Cin, int Cout, int kt, int kh, int kw,
    EuqDitMode mode, int svd_rank,
    float *Y_out, EuqTemporalMetrics *metrics_vs_ref, const float *Y_ref);

/* 1D Audio Vocoder Conv1D + Snake activation: y = z + (1/alpha) * sin^2(alpha * z). */
int euq_audio_eval_conv1d_snake(
    const float *X_tc, const float *W_co_ci_k, const float *bias,
    const float *snake_alpha,
    int T_len, int Cin, int Cout, int k_size, int dilation,
    EuqDitMode mode, int svd_rank,
    float *Y_out, EuqTemporalMetrics *metrics_vs_ref, const float *Y_ref);

/* ========================================================================= */
/* 7. Minimal Bounds-Checked Safetensors Reader (Real Weight Evaluation)     */
/* ========================================================================= */

typedef struct {
  char     name[256];
  int      dtype;       /* 0=F32, 1=F16, 2=BF16, 3=F8_E4M3, -1=other */
  int      ndim;
  int64_t  shape[6];
  uint64_t data_off;    /* relative to file start */
  uint64_t data_bytes;
} EuqStTensorInfo;

typedef struct {
  int              fd;
  uint8_t         *mapped;
  size_t           file_size;
  uint64_t         data_base;
  EuqStTensorInfo *tensors;
  int              n_tensors;
} EuqSafetensors;

int  euq_dit_st_open(const char *path, EuqSafetensors *out);
void euq_dit_st_close(EuqSafetensors *st);
const EuqStTensorInfo *euq_dit_st_find(const EuqSafetensors *st, const char *name);
int  euq_dit_st_read_f32(const EuqSafetensors *st, const EuqStTensorInfo *info, float *dst, size_t max_elems);

#ifdef __cplusplus
}
#endif

#endif /* EUQ_DIT_H */
