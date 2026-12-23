// include/euq_imix.h — EUQ-iMix (Activation/imatrix-Weighted Hadamard Quantization)
// & EUQ-NVFP4+ (Blackwell OMMA.SF / tcgen05 Wire-Compatible Enhanced NVFP4)
//
// Zero-dependency strict C11 library implementing:
//   1. Exact OCP IEEE-754 FP4 E2M1 + FP8 E4M3FN (UE4M3) micro-block (g=16) codecs:
//      - Stock RTN NVFP4 (4.50 bpw baseline)
//      - Published NVFP4 4/6 (Four-Over-Six, 4.50 bpw baseline)
//      - EUQ-NVFP4+ (4.50 bpw): diagonal iMix channel scaling + Block-FWHT +
//        exact UE4M3 candidate-tick scale search + weighted Hadamard coordinate
//        descent (iMix-CD), supporting both W4A16 decode & W4A4 Blackwell prefill.
//   2. EUQ-iMix `.eukc v1` drop-in packers (ZERO decode kernel change, ZERO extra
//      bytes): EUQ-iMix-LM4 (4.25 bpw), EUQ-iMix-H4 (4.25 bpw), EUQ-iMix-Q3H
//      (3.25 bpw), EUQ-iMix-Q25H (2.75 bpw), and EUQ-iMix-Q8_SPLIT (8.25 bpw),
//      bit-exact compatible with `euq_llm_gemv_q8` / `euq_llm_dequant_matrix`
//      and all CUDA / Metal / Vulkan / WebGPU `.eukc v1` kernels.

#ifndef EUQ_IMIX_H
#define EUQ_IMIX_H

#include "euq_llm.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Exact OCP FP4 E2M1 & FP8 E4M3FN (Non-Negative Block Scales) ------------
// E4M3FN unsigned positive domain: 0x00..0x7E -> [0.0, 448.0]; 0x7F is NaN.
uint8_t euq_f32_to_e4m3fn_u(float v);
float   euq_e4m3fn_u_to_f32(uint8_t b);

// OCP FP4 E2M1 IEEE round-to-nearest-even nibble [0..15] -> {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
uint8_t euq_f32_to_fp4_e2m1(float v);
float   euq_fp4_e2m1_to_f32(uint8_t q);

// ---- Block-FWHT Supporting B in {0, 16, 64, 128} ----------------------------
// B=64 and B=128 match `euq_fwht_forward/inverse` bit-for-bit; B=16 adds
// 1-group Blackwell NVFP4 micro-block Hadamard rotation.
int euq_imix_fwht_forward(float* v, uint64_t K, uint32_t block_size, uint32_t seed);
int euq_imix_fwht_inverse(float* v, uint64_t K, uint32_t block_size, uint32_t seed);

// ---- Calibration `imatrix` Helper -------------------------------------------
// Computes per-channel RMS `act_rms[k] = sqrt(mean_m X[m, k]^2)` from X[M, K].
// Replaces any non-finite input with 0.0f safely.
int euq_imix_compute_act_rms(const float* X, uint64_t M, uint64_t K, float* out_rms);

// Computes bounded normalized diagonal channel scales:
//   s_j = clamp((rms_j / median_rms)^alpha, s_min, s_max)
int euq_imix_channel_scales(const float* act_rms, uint64_t K, float alpha,
                            float s_min, float s_max, float* out_s);

// ---- Blackwell NVFP4 (4.50 bpw, g=16 E2M1 + E4M3FN + FP32 global_scale) -----
typedef enum EuqNvfp4Mode {
  EUQ_NVFP4_STOCK_RTN     = 0, // Stock RTN NVFP4 (amax/6, g=16, 4.50 bpw)
  EUQ_NVFP4_FOUR_OVER_SIX = 1, // Published 4/6 NVFP4 (best of amax/6 vs amax/4, 4.50 bpw)
  EUQ_NVFP4_EUQ_PLUS      = 2, // EUQ-NVFP4+ (iMix + FWHT + UE4M3 tick search + iMix-CD, 4.50 bpw)
} EuqNvfp4Mode;

typedef struct EuqNvfp4Opts {
  EuqNvfp4Mode mode;
  uint32_t     hadamard_blk;   // 0, 16, 64, or 128 (EUQ_PLUS default: 64; RTN/4-6: 0)
  uint32_t     rht_seed;       // default EUQ_LLM_RHT_SEED
  int          w4a4_mode;      // 0 = optimize for W4A16/W4A8 decode; 1 = optimize for Blackwell W4A4
  float        alpha_override; // < 0 => auto grid-search in [0, 1]; >= 0 => fixed alpha
  float        s_min;          // default 0.125f
  float        s_max;          // default 64.0f
  int          cd_iters;       // weighted Hadamard coordinate descent sweeps (default 3)
} EuqNvfp4Opts;

typedef struct EuqNvfp4Matrix {
  uint64_t N;
  uint64_t K;
  uint32_t mode;
  uint32_t hadamard_blk;
  uint32_t rht_seed;
  float    global_scale;
  float    chosen_alpha;
  double   effective_bpw;
  uint8_t* qs;          // [N * (K / 2)] packed E2M1 nibbles (lo nibble = even col)
  uint8_t* scales;      // [N * (K / 16)] FP8 E4M3FN block scales
  float*   chan_scale;  // [K] folded diagonal iMix scales s_j (1.0 if none)
} EuqNvfp4Matrix;

void euq_nvfp4_opts_default(EuqNvfp4Mode mode, EuqNvfp4Opts* opts);
int  euq_nvfp4_quantize(const float* W_f32, uint64_t N, uint64_t K,
                        const float* act_rms, const EuqNvfp4Opts* opts,
                        EuqNvfp4Matrix* out);
void euq_nvfp4_free(EuqNvfp4Matrix* m);

// Exact dequantizer back to original FP32 weight space [N, K]
int euq_nvfp4_dequant(const EuqNvfp4Matrix* m, float* dst_f32);

// Y[M, N] = X[M, K] @ W_hat^T (W4A16: FP32/FP16 activations, exact NVFP4 weights)
int euq_nvfp4_matmul_w4a16(const EuqNvfp4Matrix* m, const float* X, uint64_t M, float* Y);

// Y[M, N] = Q_nvfp4(X_rot)[M, K] @ Q_nvfp4(W_rot)^T (Blackwell native W4A4!)
// Applies matching mode to activations: RTN for STOCK_RTN, 4/6 for FOUR_OVER_SIX,
// and (x / chan_scale -> Block-FWHT -> optimal UE4M3 tick search) for EUQ_PLUS.
int euq_nvfp4_matmul_w4a4(const EuqNvfp4Matrix* m, const float* X, uint64_t M, float* Y);

// ---- EUQ-iMix Drop-In `.eukc v1` LLM Matrix Packer --------------------------
typedef struct EuqImixOpts {
  float alpha_override; // < 0 => auto grid-search in [0, 1]; 0.0 => zero RMSNorm change (pure iMix-CD)
  float s_min;          // default 0.125f
  float s_max;          // default 64.0f
  int   cd_iters;       // weighted Hadamard coordinate descent sweeps (default 3)
  int   w4a4_mode;      // 0 = W4A16/W4A8 decode (default), 1 = W4A4 sensitivity
} EuqImixOpts;

typedef struct EuqImixStats {
  float  chosen_alpha;
  double effective_bpw;
  double weighted_sqnr_db;   // Exact diag(act_rms^2)-weighted output SQNR (dB)
  double unweighted_sqnr_db; // Unweighted weight SQNR (dB)
  double weighted_mse;       // Total diag(act_rms^2)-weighted squared error
} EuqImixStats;

void euq_imix_opts_default(EuqImixOpts* opts);

// Packs W_f32 [N, K] into exact `.eukc v1` split-plane EUQ bytes (100% compatible
// with `euq_llm_gemv_q8`, `euq_llm_dequant_matrix`, and all existing GPU kernels!).
// - `act_rms`: optional [K] per-channel activation RMS (`imatrix` sqrt(E[x_j^2]));
//   NULL uses uniform weights (falls back cleanly to dense scale search).
// - `out_chan_scale`: optional [K] output receiving folded s_j (caller folds 1/s_j
//   into preceding RMSNorm; when alpha==0, all s_j == 1.0f).
// - `out_stats`: optional telemetry summary.
int euq_imix_pack_llm_matrix(const float* W_f32, uint64_t N, uint64_t K,
                             const float* act_rms, const EuqLlmSpec* spec,
                             const EuqImixOpts* opts, uint8_t* dst, size_t dst_cap,
                             float* out_chan_scale, EuqImixStats* out_stats);

// Evaluates exact output metrics Y[M, N] vs Y_ref[M, N]
void euq_imix_eval_output(const float* Y_ref, const float* Y_hat, size_t n,
                          double effective_bpw, EuqLlmQuality* out);

// ---- Row-Level iMix-CD Refinement & Compact EIMX v1 imatrix Loader ----------
// Precomputes B x B Sylvester WHT matrix for B in {16, 64, 128} (caller free()s).
float* euq_imix_build_wht_matrix(uint32_t B);

// Refines an already-quantized rotated row (codes + FP16 group scales) in place via
// exact diagonal-imatrix-weighted Hadamard coordinate descent (`u_row[k] = act_rms[k]^2`).
// Optionally writes refined dequantized rotated values into `dq_rot_out[K]`.
void euq_imix_refine_row_u(const float* row_rot, uint64_t K, const float* u_row,
                           const float* W_mat, const EuqLlmSpec* spec,
                           const uint16_t* sc_h16, uint8_t* code_buf,
                           uint8_t* zone_buf, int cd_iters, float* dq_rot_out);

#define EUQ_EIMX_MAGIC 0x584D4945u // "EIMX" little-endian

typedef struct EuqImatrix {
  uint32_t n_phys;
  uint32_t hidden;
  uint32_t o_k;
  uint32_t inter;
  uint32_t n_tokens;
  float*   attn_q_u;  // [n_phys * hidden] squared RMS (d_j = E[x_j^2])
  float*   attn_k_u;  // [n_phys * hidden]
  float*   attn_v_u;  // [n_phys * hidden]
  float*   wo_u;      // [n_phys * o_k]
  float*   moe_gu_u;  // [n_phys * hidden]
  float*   moe_dn_u;  // [n_phys * inter]
  float*   unemb_u;   // [hidden]
} EuqImatrix;

int  euq_imatrix_load(const char* path, EuqImatrix* out, char* err, size_t err_cap);
void euq_imatrix_free(EuqImatrix* im);

#ifdef __cplusplus
}
#endif

#endif // EUQ_IMIX_H
