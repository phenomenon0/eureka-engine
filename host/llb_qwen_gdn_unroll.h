// host/llb_qwen_gdn_unroll.h — Selective Landauer–Sherman–Morrison Exact GDN Micro-Unroller
// for Qwen3.5-9B / Qwen4 Hybrid Transformer-SSM (Wave 2, W2-4 v2 — Astra Round 1B/2 Hardened).
//
// Dual C11 + CUDA header:
//   - Compiles as pure standalone C11 (`-std=c11 -Wall -Wextra -Werror`, zero CUDA headers) with:
//       * Exact memory & HBM write-traffic accounting against both live `S_ring[6]` (288 MiB,
//         `Q4_MTP_MAX_K=6`) and 8-slot `S_ring[8]` (384 MiB), `Q8_0` (114 MiB), and 48 MiB `S_0`
//         pre-round forward-replay fallback (61.55 MiB total)
//       * 16-slot zero-copy `conv_hist` ring (`(hist_pos + t) & 15`, 0-byte rollback for L <= 12)
//       * Per-step Landauer log (`k_t, v_t, alpha_t, beta_t` = 582.0 KiB/tok across 24 GDN layers)
//       * Exact Small-Subspace QR + Symmetric-Jacobi Restricted Operator-Norm Guard:
//           K = span{k_0, ..., k_{L-1}} (dim r <= L <= 12), Q in R^{128 x r} via 2-pass MGS QR,
//           restricted inverse product P = B~_{L-1} ... B~_0 in R^{r x r},
//           kappa_h(L) = max(sigma_max(P), prod_{t=0..L-1} alpha_t^{-1})
//         Defeats all non-adjacent alternating orthogonal key counterexamples (Astra Round 1B & 2)
//         without phantom d=128 rank-1 product inflation!
//       * Transactional Pre-Mutation Capacity Check across batch, appended-batch (`t_base > 0`),
//         and streaming modes: either rejects cleanly with `LLB_GDN_ERR_POOL_EXCEED` BEFORE any
//         float of `S` is mutated (`allow_s0_fallback == 0`), or atomically switches to the
//         pre-round 48 MiB `S_0` forward-replay anchor (`allow_s0_fallback == 1`, zero discarded
//         erasers ever entering Sherman-Morrison inversion!)
//       * IEEE-754 FP64 ground-truth oracle & IEEE-754 FP32 CPU reference engine.
//   - When compiled under NVCC (`__CUDACC__`), exposes zero-spill `sm_86` CUDA kernels with
//     deterministic prefix-sum slot assignment, matched 8-lane key-norm reduction, `d_S0_anchor`
//     overflow fallback, and 24-layer 16-slot `q4_gdn_conv_silu_ring16_cuda`.
#ifndef LLB_QWEN_GDN_UNROLL_H
#define LLB_QWEN_GDN_UNROLL_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Constants & Status Codes -----------------------------------------------
#define LLB_GDN_Q35_LAYERS           24u
#define LLB_GDN_Q35_K_HEADS          16u
#define LLB_GDN_Q35_V_HEADS          32u
#define LLB_GDN_Q35_TOTAL_HEADS      (LLB_GDN_Q35_LAYERS * LLB_GDN_Q35_V_HEADS) /* 768 */
#define LLB_GDN_Q35_HEAD_DIM         128u
#define LLB_GDN_Q35_CONV_DIM         8192u /* (16 + 16 + 32) * 128 */
#define LLB_GDN_Q35_CONV_KERN        4u
#define LLB_GDN_CONV_RING_BASE       4u
#define LLB_GDN_CONV_RING_EXPANDED   16u
#define LLB_GDN_LIVE_MTP_RING_SLOTS  6u    /* Shipping Q4_MTP_MAX_K=6 extra S_ring (288 MiB) */
#define LLB_GDN_DEFAULT_MAX_STEPS    8u    /* M=8 MTP verify window */
#define LLB_GDN_MAX_QR_STEPS         12u   /* Max horizon supported by fixed QR workspace */
#define LLB_GDN_DEFAULT_MAX_ERASERS  96u   /* 96 * 64 KiB = 6.00 MiB sparse FP32 cap */
#define LLB_GDN_DEFAULT_KAPPA_MAX    1000.0f
#define LLB_GDN_DEFAULT_ALPHA_THRESH 0.15f
#define LLB_GDN_DENOM_FLOOR          1e-5
#define LLB_GDN_DENOM_FLOOR_F32      1e-5f
#define LLB_GDN_L2_EPS               1e-6f

typedef enum {
  LLB_GDN_OK               =  0,
  LLB_GDN_ERR_ARG          = -1,
  LLB_GDN_ERR_OOM          = -2,
  LLB_GDN_ERR_POOL_EXCEED  = -3,
  LLB_GDN_ERR_RANGE        = -4,
  LLB_GDN_ERR_CUDA         = -5
} LlbGdnStatus;

// ---- Configuration & Exact Memory Accounting --------------------------------
typedef struct {
  uint32_t n_layers;          // 24 on Qwen3.5-9B
  uint32_t n_k_heads;         // 16
  uint32_t n_v_heads;         // 32
  uint32_t head_dim;          // 128
  uint32_t conv_dim;          // 8192
  uint32_t max_steps;         // 8 (supports M <= 12)
  uint32_t max_erasers;       // 96 (or 64 / 256 / 384) across all n_layers * n_v_heads
  uint32_t conv_ring_slots;   // 16 (expanded from 4 -> +9.00 MiB delta, 0-copy rollback)
  float    kappa_max;         // 1000.0f
  float    alpha_thresh;      // 0.15f (per-step fast-decay guard)
  int      allow_s0_fallback; // 1 = atomic 48 MiB S_0 forward-replay on pool overflow; 0 = fail-closed
} LlbGdnUnrollConfig;

typedef struct {
  size_t state_matrix_bytes_per_head; // 65,536 B (64 KiB)
  size_t state_bytes_per_layer;       // 2,097,152 B (2.00 MiB)
  size_t full_state_fp32_bytes;       // 50,331,648 B (48.00 MiB S; +3.00 MiB conv4 = 51.00 MiB)
  size_t s_ring_live6_fp32_bytes;     // 301,989,888 B (288.00 MiB live Q4_MTP_MAX_K=6 baseline)
  size_t s_ring_m_fp32_bytes;         // 402,653,184 B (384.00 MiB for M=8)
  size_t s_ring_m_hbm_write_bytes;    // 352,321,536 B (336.00 MiB written per M=8 round)
  size_t q8_0_m_ring_bytes;           // 119,537,664 B (114.00 MiB for 8 x 14.25 MiB frames)

  size_t log_bytes_per_layer_tok;     // 24,832 B (24.25 KiB)
  size_t log_bytes_per_tok;           // 595,968 B (582.00 KiB exact)
  size_t log_total_bytes;             // 4,767,744 B (4.546875 MiB for M=8)
  size_t sparse_eraser_pool_bytes;    // 6,291,456 B (6.00 MiB at 96 heads; 4.00 MiB at 64 heads)
  size_t conv_ring_delta_bytes;       // 9,437,184 B (9.00 MiB for +12 slots across 24 layers)
  size_t selective_hybrid_total_bytes;// 20,496,384 B (19.546875 MiB at 96 heads; 17.546875 MiB at 64)
  size_t s0_fallback_total_bytes;     // 64,536,576 B (61.546875 MiB: 48 MiB S_0 + log + conv delta)
} LlbGdnUnrollFootprint;

static inline void llb_gdn_default_q35_config(LlbGdnUnrollConfig* cfg) {
  if (!cfg) return;
  cfg->n_layers          = LLB_GDN_Q35_LAYERS;
  cfg->n_k_heads         = LLB_GDN_Q35_K_HEADS;
  cfg->n_v_heads         = LLB_GDN_Q35_V_HEADS;
  cfg->head_dim          = LLB_GDN_Q35_HEAD_DIM;
  cfg->conv_dim          = LLB_GDN_Q35_CONV_DIM;
  cfg->max_steps         = LLB_GDN_DEFAULT_MAX_STEPS;
  cfg->max_erasers       = LLB_GDN_DEFAULT_MAX_ERASERS;
  cfg->conv_ring_slots   = LLB_GDN_CONV_RING_EXPANDED;
  cfg->kappa_max         = LLB_GDN_DEFAULT_KAPPA_MAX;
  cfg->alpha_thresh      = LLB_GDN_DEFAULT_ALPHA_THRESH;
  cfg->allow_s0_fallback = 1;
}

static inline void llb_gdn_compute_footprint(const LlbGdnUnrollConfig* cfg,
                                             LlbGdnUnrollFootprint* out) {
  if (!cfg || !out) return;
  memset(out, 0, sizeof(*out));
  size_t d   = (size_t)cfg->head_dim;
  size_t nk  = (size_t)cfg->n_k_heads;
  size_t nv  = (size_t)cfg->n_v_heads;
  size_t nl  = (size_t)cfg->n_layers;
  size_t M   = (size_t)cfg->max_steps;

  out->state_matrix_bytes_per_head = d * d * sizeof(float);
  out->state_bytes_per_layer       = nv * out->state_matrix_bytes_per_head;
  out->full_state_fp32_bytes       = nl * out->state_bytes_per_layer;
  out->s_ring_live6_fp32_bytes     = (size_t)LLB_GDN_LIVE_MTP_RING_SLOTS * out->full_state_fp32_bytes;
  out->s_ring_m_fp32_bytes         = M * out->full_state_fp32_bytes;
  out->s_ring_m_hbm_write_bytes    = (M > 1u ? (M - 1u) : 0u) * out->full_state_fp32_bytes;

  // HYBRID_Q8 frame on Qwen3.5-9B: 24 * (16384 * 34 B Q8_0 S + 4 * 8192 * 2 B FP16 conv) = 14,942,208 B (14.25 MiB)
  size_t q8_s_layer   = ((nv * d * d + 31u) / 32u) * 34u;
  size_t f16_conv_lay = (size_t)LLB_GDN_CONV_RING_BASE * (size_t)cfg->conv_dim * sizeof(uint16_t);
  out->q8_0_m_ring_bytes = M * nl * (q8_s_layer + f16_conv_lay);

  out->log_bytes_per_layer_tok = (nk * d + nv * d + nv + nv) * sizeof(float);
  out->log_bytes_per_tok       = nl * out->log_bytes_per_layer_tok;
  out->log_total_bytes         = M * out->log_bytes_per_tok;

  out->sparse_eraser_pool_bytes = (size_t)cfg->max_erasers * out->state_matrix_bytes_per_head;
  size_t extra_conv_slots = (cfg->conv_ring_slots > LLB_GDN_CONV_RING_BASE)
      ? (size_t)(cfg->conv_ring_slots - LLB_GDN_CONV_RING_BASE)
      : 0u;
  out->conv_ring_delta_bytes = nl * extra_conv_slots * (size_t)cfg->conv_dim * sizeof(float);

  out->selective_hybrid_total_bytes =
      out->log_total_bytes + out->sparse_eraser_pool_bytes + out->conv_ring_delta_bytes;
  out->s0_fallback_total_bytes =
      out->full_state_fp32_bytes + out->log_total_bytes + out->conv_ring_delta_bytes;
}

// ---- Exact Math Primitives Matching host/llb_qwen4.cuh:1565-1679 ------------
static inline float llb_gdn_silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

static inline float llb_gdn_sigmoid_f32(float x) {
  if (x >= 0.0f) {
    float z = expf(-x);
    return 1.0f / (1.0f + z);
  } else {
    float z = expf(x);
    return z / (1.0f + z);
  }
}

static inline float llb_gdn_softplus_f32(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}

static inline float llb_gdn_compute_alpha_f32(float a_raw, float dt_bias, float ssm_a) {
  return expf(llb_gdn_softplus_f32(a_raw + dt_bias) * ssm_a);
}

static inline double llb_gdn_sigmoid_f64(double x) {
  if (x >= 0.0) {
    double z = exp(-x);
    return 1.0 / (1.0 + z);
  } else {
    double z = exp(x);
    return z / (1.0 + z);
  }
}

static inline double llb_gdn_softplus_f64(double x) {
  if (x > 35.0) return x;
  if (x < -35.0) return exp(x);
  return log1p(exp(x));
}

static inline double llb_gdn_compute_alpha_f64(double a_raw, double dt_bias, double ssm_a) {
  return exp(llb_gdn_softplus_f64(a_raw + dt_bias) * ssm_a);
}

static inline void llb_gdn_l2_norm_f32(float* v, uint32_t head_dim, float eps) {
  float ss = 0.0f;
  for (uint32_t d = 0u; d < head_dim; d++) ss += v[d] * v[d];
  float inv = 1.0f / sqrtf(ss + eps);
  for (uint32_t d = 0u; d < head_dim; d++) v[d] *= inv;
}

static inline void llb_gdn_l2_norm_f64(double* v, uint32_t head_dim, double eps) {
  double ss = 0.0;
  for (uint32_t d = 0u; d < head_dim; d++) ss += v[d] * v[d];
  double inv = 1.0 / sqrt(ss + eps);
  for (uint32_t d = 0u; d < head_dim; d++) v[d] *= inv;
}

// Exact 8-lane `float4` tree self-dot matching CUDA `q4_gdn_unroll_sm` (`__shfl_xor_sync` 4,2,1)
// so classifier and inverse kernel observe identical FP32 rounded key norms for hd == 128!
static inline float llb_gdn_dot_self_warp8_f32(const float* kc, uint32_t hd) {
  if (hd == 128u) {
    float lane[8];
    for (uint32_t s8 = 0u; s8 < 8u; s8++) {
      float acc = 0.0f;
      for (uint32_t i = 0u; i < 4u; i++) {
        uint32_t base = (s8 + 8u * i) * 4u;
        acc = fmaf(kc[base + 0u], kc[base + 0u],
              fmaf(kc[base + 1u], kc[base + 1u],
              fmaf(kc[base + 2u], kc[base + 2u],
              fmaf(kc[base + 3u], kc[base + 3u], acc))));
      }
      lane[s8] = acc;
    }
    for (uint32_t s8 = 0u; s8 < 4u; s8++) lane[s8] += lane[s8 + 4u];
    for (uint32_t s8 = 0u; s8 < 2u; s8++) lane[s8] += lane[s8 + 2u];
    return lane[0] + lane[1];
  }
  float kk = 0.0f;
  for (uint32_t d = 0u; d < hd; d++) kk = fmaf(kc[d], kc[d], kk);
  return kk;
}

// ---- Exact Small-Subspace QR + Jacobi SVD Operator-Norm Guard ---------------
// Computes the EXACT spectral 2-norm ||B_{t_end-1} B_{t_end-2} ... B_{t_start}||_2 where
//   B_t = alpha_t^{-1} (I_d + gamma_t k_t k_t^T),  gamma_t = beta_t / (1 - beta_t ||k_t||^2).
// Because every B_t acts as isotropic scaling alpha_t^{-1} I on K^perp where
// K = span{k_{t_start}, ..., k_{t_end-1}} (dim r <= L <= 12), building an orthonormal basis
// Q in R^{hd x r} via 2-pass reorthogonalized Modified Gram-Schmidt reduces the exact d x d
// operator norm to the maximum singular value of an r x r matrix P (r <= 12), solved via
// cyclic symmetric Jacobi rotations on G = P^T P!
static inline double llb_gdn_jacobi_sigma_max_r(const double P[LLB_GDN_MAX_QR_STEPS][LLB_GDN_MAX_QR_STEPS],
                                                uint32_t r) {
  if (r == 0u) return 0.0;
  double G[LLB_GDN_MAX_QR_STEPS][LLB_GDN_MAX_QR_STEPS];
  double col_max_sq = 0.0;
  for (uint32_t i = 0u; i < r; i++) {
    for (uint32_t j = i; j < r; j++) {
      double acc = 0.0;
      for (uint32_t m = 0u; m < r; m++) acc += P[m][i] * P[m][j];
      G[i][j] = acc;
      G[j][i] = acc;
    }
    if (G[i][i] > col_max_sq) col_max_sq = G[i][i];
  }
  if (r == 1u) return (G[0][0] > 0.0) ? sqrt(G[0][0]) : 0.0;

  for (uint32_t sweep = 0u; sweep < 24u; sweep++) {
    double max_off = 0.0;
    for (uint32_t p = 0u; p < r; p++) {
      for (uint32_t q = p + 1u; q < r; q++) {
        double gpq = fabs(G[p][q]);
        if (gpq > max_off) max_off = gpq;
        double scale = 1e-15 * sqrt(fabs(G[p][p]) * fabs(G[q][q]));
        if (gpq <= scale || gpq <= 1e-300) continue;

        double tau = (G[q][q] - G[p][p]) / (2.0 * G[p][q]);
        double t_rot = (tau >= 0.0)
            ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t_rot * t_rot);
        double s = t_rot * c;

        double g_pp = G[p][p];
        double g_qq = G[q][q];
        double g_pq = G[p][q];
        G[p][p] = g_pp - t_rot * g_pq;
        G[q][q] = g_qq + t_rot * g_pq;
        G[p][q] = 0.0;
        G[q][p] = 0.0;

        for (uint32_t k = 0u; k < r; k++) {
          if (k == p || k == q) continue;
          double g_kp = G[k][p];
          double g_kq = G[k][q];
          G[k][p] = c * g_kp - s * g_kq;
          G[p][k] = G[k][p];
          G[k][q] = s * g_kp + c * g_kq;
          G[q][k] = G[k][q];
        }
      }
    }
    if (max_off <= 1e-14 * col_max_sq) break;
  }

  // Rigorous Gerschgorin Circle Theorem upper bound on lambda_max(G):
  // Orthogonal Jacobi similarity preserves eigenvalues; max_i (G[i][i] + sum_{j!=i} |G[i][j]|)
  // unconditionally bounds any remaining off-diagonal error!
  double lam_max = 0.0;
  for (uint32_t i = 0u; i < r; i++) {
    double off_sum = 0.0;
    for (uint32_t j = 0u; j < r; j++) {
      if (j != i) off_sum += fabs(G[i][j]);
    }
    double disk_hi = G[i][i] + off_sum;
    if (disk_hi > lam_max) lam_max = disk_hi;
  }
  return (lam_max > 0.0) ? sqrt(lam_max) : 0.0;
}

#define LLB_GDN_CERT_REL_MARGIN_PER_STEP 1.0e-11

static inline double llb_gdn_subspace_qr_kappa(
    const float* k_base,
    size_t       k_step_stride,
    size_t       k_head_offset,
    const float* alpha_base,
    const float* beta_base,
    size_t       ab_step_stride,
    size_t       ab_head_offset,
    uint32_t     t_start,
    uint32_t     t_end,
    uint32_t     hd,
    float        alpha_thresh,
    float        kappa_max,
    int*         out_need_spill) {
  int spill = 0;
  if (t_end <= t_start || (t_end - t_start) > LLB_GDN_MAX_QR_STEPS || hd == 0u || hd > 256u) {
    if (out_need_spill) *out_need_spill = 1;
    return 1e30;
  }

  uint32_t L = t_end - t_start;
  double alpha_arr[LLB_GDN_MAX_QR_STEPS];
  double gamma_arr[LLB_GDN_MAX_QR_STEPS];
  double inv_denom_arr[LLB_GDN_MAX_QR_STEPS];
  double knorm_arr[LLB_GDN_MAX_QR_STEPS];
  double bnorm_arr[LLB_GDN_MAX_QR_STEPS];
  int    any_alpha_gt_1 = 0;

  for (uint32_t s = 0u; s < L; s++) {
    uint32_t t = t_start + s;
    float dec = alpha_base[(size_t)t * ab_step_stride + ab_head_offset];
    float bet = beta_base[(size_t)t * ab_step_stride + ab_head_offset];
    const float* kc = k_base + (size_t)t * k_step_stride + k_head_offset;

    if (!isfinite(dec) || !isfinite(bet) || dec <= 1e-6f || bet < 0.0f) {
      if (out_need_spill) *out_need_spill = 1;
      return 1e30;
    }
    if (dec < alpha_thresh) spill = 1;
    if (dec > 1.0f) any_alpha_gt_1 = 1;

    float kk_f32 = llb_gdn_dot_self_warp8_f32(kc, hd);
    float denom_f32 = fmaf(-bet, kk_f32, 1.0f);
    double kk_f64 = 0.0;
    for (uint32_t d = 0u; d < hd; d++) kk_f64 += (double)kc[d] * (double)kc[d];
    double denom_f64 = 1.0 - (double)bet * kk_f64;

    if (!isfinite(denom_f32) || !isfinite(denom_f64) ||
        denom_f32 <= LLB_GDN_DENOM_FLOOR_F32 || denom_f64 <= LLB_GDN_DENOM_FLOOR) {
      if (out_need_spill) *out_need_spill = 1;
      return 1e30;
    }

    // Construct the mathematical expansion coefficient consistently in IEEE-754 FP64
    // (Astra Round 3A §2: perturbing individual rank-1 gammas is non-monotone for non-commuting products!)
    alpha_arr[s]     = (double)dec;
    inv_denom_arr[s] = 1.0 / denom_f64;
    gamma_arr[s]     = (double)bet * inv_denom_arr[s];
    knorm_arr[s]     = sqrt(kk_f64);
    bnorm_arr[s]     = (1.0 + gamma_arr[s] * kk_f64) / alpha_arr[s];
  }

  // Build orthonormal basis Q[0..r-1][0..hd-1] of span{k_{t_start}, ..., k_{t_end-1}}
  double Q[LLB_GDN_MAX_QR_STEPS][256];
  uint32_t r = 0u;
  for (uint32_t s = 0u; s < L; s++) {
    uint32_t t = t_start + s;
    const float* kc = k_base + (size_t)t * k_step_stride + k_head_offset;
    double v[256];
    for (uint32_t d = 0u; d < hd; d++) v[d] = (double)kc[d];

    // 2-pass Modified Gram-Schmidt reorthogonalization
    for (int pass = 0; pass < 2; pass++) {
      for (uint32_t m = 0u; m < r; m++) {
        double dot = 0.0;
        for (uint32_t d = 0u; d < hd; d++) dot += Q[m][d] * v[d];
        for (uint32_t d = 0u; d < hd; d++) v[d] -= dot * Q[m][d];
      }
    }
    double nrm2 = 0.0;
    for (uint32_t d = 0u; d < hd; d++) nrm2 += v[d] * v[d];
    if (nrm2 > 1e-24) {
      double inv_nrm = 1.0 / sqrt(nrm2);
      for (uint32_t d = 0u; d < hd; d++) Q[r][d] = v[d] * inv_nrm;
      r++;
    }
  }

  // Precompute r-dimensional coordinate vectors u_s = Q^T k_{t_start + s} AND
  // measure orthogonal QR projection residual ||k_s - Q u_s||_2 for rigorous error certification!
  double U[LLB_GDN_MAX_QR_STEPS][LLB_GDN_MAX_QR_STEPS];
  double delta_b_arr[LLB_GDN_MAX_QR_STEPS];
  for (uint32_t s = 0u; s < L; s++) {
    uint32_t t = t_start + s;
    const float* kc = k_base + (size_t)t * k_step_stride + k_head_offset;
    double u2 = 0.0;
    for (uint32_t m = 0u; m < r; m++) {
      double dot = 0.0;
      for (uint32_t d = 0u; d < hd; d++) dot += Q[m][d] * (double)kc[d];
      U[s][m] = dot;
      u2 += dot * dot;
    }
    double res2 = 0.0;
    for (uint32_t d = 0u; d < hd; d++) {
      double proj = 0.0;
      for (uint32_t m = 0u; m < r; m++) proj += Q[m][d] * U[s][m];
      double err_d = (double)kc[d] - proj;
      res2 += err_d * err_d;
    }
    double res_nrm = sqrt(res2);
    double u_nrm   = sqrt(u2);
    delta_b_arr[s] = (gamma_arr[s] / alpha_arr[s]) * res_nrm * (knorm_arr[s] + 1.0000001 * u_nrm);
  }

  // Accumulate P = B~_{L-1} ... B~_0 in R^{r x r} (and check suffixes if any alpha_t > 1)
  uint32_t suffix_limit = any_alpha_gt_1 ? L : 1u;
  double best_kap = 0.0;

  for (uint32_t s0 = 0u; s0 < suffix_limit; s0++) {
    double P[LLB_GDN_MAX_QR_STEPS][LLB_GDN_MAX_QR_STEPS];
    for (uint32_t i = 0u; i < r; i++) {
      for (uint32_t j = 0u; j < r; j++) P[i][j] = (i == j) ? 1.0 : 0.0;
    }
    double suf_perp = 1.0;
    for (uint32_t s = s0; s < L; s++) {
      double inv_a = 1.0 / alpha_arr[s];
      double gam   = gamma_arr[s];
      suf_perp *= inv_a;
      double w[LLB_GDN_MAX_QR_STEPS];
      for (uint32_t j = 0u; j < r; j++) {
        double acc = 0.0;
        for (uint32_t m = 0u; m < r; m++) acc += U[s][m] * P[m][j];
        w[j] = acc;
      }
      for (uint32_t i = 0u; i < r; i++) {
        double ui_gam = gam * U[s][i];
        for (uint32_t j = 0u; j < r; j++) {
          P[i][j] = inv_a * (P[i][j] + ui_gam * w[j]);
        }
      }
    }
    double qr_prod_err   = 0.0;
    double inv_denom_sum = 0.0;
    for (uint32_t s = s0; s < L; s++) {
      inv_denom_sum += inv_denom_arr[s];
      double prod_other = 1.0;
      for (uint32_t m = s0; m < L; m++) {
        if (m != s) prod_other *= bnorm_arr[m];
      }
      qr_prod_err += delta_b_arr[s] * prod_other;
    }
    double sig = llb_gdn_jacobi_sigma_max_r(P, r);
    double raw_kap = (r < hd && suf_perp > sig) ? suf_perp : sig;
    double cert_rel_err = LLB_GDN_CERT_REL_MARGIN_PER_STEP * (double)(L - s0) +
                          512.0 * 2.2204460492503131e-16 * inv_denom_sum;
    double cert_kap = (raw_kap + qr_prod_err) * (1.0 + cert_rel_err);
    if (cert_kap > best_kap) best_kap = cert_kap;
  }

  // Spill whenever the certified upper bound reaches or exceeds kappa_max
  if (!isfinite(best_kap) || best_kap >= (double)kappa_max) spill = 1;
  if (out_need_spill) *out_need_spill = spill;
  return best_kap;
}

// ---- 16-Slot Zero-Copy Causal Conv1D + SiLU Ring ----------------------------
static inline void llb_gdn_conv_silu_ring16_f32(
    const float* qkv_in, uint32_t qkv_stride, const float* conv_w,
    float* conv_hist16, int hist_pos, float* conv_out,
    uint32_t M, uint32_t conv_dim) {
  for (uint32_t c = 0u; c < conv_dim; c++) {
    const float* w = conv_w + (size_t)c * 4u;
    float h0 = (hist_pos >= 3) ? conv_hist16[(size_t)((hist_pos - 3) & 15) * conv_dim + c] : 0.0f;
    float h1 = (hist_pos >= 2) ? conv_hist16[(size_t)((hist_pos - 2) & 15) * conv_dim + c] : 0.0f;
    float h2 = (hist_pos >= 1) ? conv_hist16[(size_t)((hist_pos - 1) & 15) * conv_dim + c] : 0.0f;
    for (uint32_t t = 0u; t < M; t++) {
      float x = qkv_in[(size_t)t * qkv_stride + c];
      float u = h0 * w[0] + h1 * w[1] + h2 * w[2] + x * w[3];
      conv_out[(size_t)t * conv_dim + c] = llb_gdn_silu_f32(u);
      conv_hist16[(size_t)((hist_pos + (int)t) & 15) * conv_dim + c] = x;
      h0 = h1;
      h1 = h2;
      h2 = x;
    }
  }
}

// ---- IEEE-754 FP64 Ground-Truth GDN Forward Oracle --------------------------
static inline void llb_gdn_forward_oracle_f64(
    double* S,
    const double* q_seq,
    const double* k_seq,
    const double* v_seq,
    const double* alpha_seq,
    const double* beta_seq,
    double* out_seq,
    uint32_t M,
    const LlbGdnUnrollConfig* cfg) {
  uint32_t nl = cfg->n_layers;
  uint32_t nk = cfg->n_k_heads;
  uint32_t nv = cfg->n_v_heads;
  uint32_t hd = cfg->head_dim;
  double q_scale = 1.0 / sqrt((double)hd);

  for (uint32_t t = 0u; t < M; t++) {
    for (uint32_t l = 0u; l < nl; l++) {
      for (uint32_t hv = 0u; hv < nv; hv++) {
        uint32_t hk = hv % nk;
        double dec = alpha_seq[((size_t)t * nl + l) * nv + hv];
        double bet = beta_seq[((size_t)t * nl + l) * nv + hv];
        const double* kc = k_seq + (((size_t)t * nl + l) * nk + hk) * hd;
        const double* qc = q_seq ? (q_seq + (((size_t)t * nl + l) * nk + hk) * hd) : NULL;
        const double* vc = v_seq + (((size_t)t * nl + l) * nv + hv) * hd;
        double* S_mat    = S + (((size_t)l * nv + hv) * hd) * hd;

        double kq = 0.0;
        if (qc && out_seq) {
          for (uint32_t d = 0u; d < hd; d++) kq += kc[d] * qc[d];
        }

        for (uint32_t j = 0u; j < hd; j++) {
          double* srow = S_mat + (size_t)j * hd;
          double sk = 0.0;
          double sq = 0.0;
          for (uint32_t d = 0u; d < hd; d++) {
            double s_dec = srow[d] * dec;
            srow[d] = s_dec;
            sk += s_dec * kc[d];
            if (qc && out_seq) sq += s_dec * qc[d];
          }
          double delta = (vc[j] - sk) * bet;
          for (uint32_t d = 0u; d < hd; d++) {
            srow[d] += delta * kc[d];
          }
          if (qc && out_seq) {
            out_seq[(((size_t)t * nl + l) * nv + hv) * hd + j] = (sq + delta * kq) * q_scale;
          }
        }
      }
    }
  }
}

// ---- Per-Head Selective Landauer–Sherman–Morrison State & Engine ------------
typedef struct {
  LlbGdnUnrollConfig cfg;

  // Per-step Landauer log across all layers: [max_steps, n_layers, ...]
  float*    k_log;            // [max_steps, n_layers, n_k_heads, hd]
  float*    v_log;            // [max_steps, n_layers, n_v_heads, hd]
  float*    alpha_log;        // [max_steps, n_layers, n_v_heads]
  float*    beta_log;         // [max_steps, n_layers, n_v_heads]

  // Sparse exact-FP32 eraser pool: [max_erasers, hd, hd]
  float*    eraser_pool;
  int32_t*  head_to_pool_idx; // [n_layers * n_v_heads]: -1 = reversible SM head, >=0 = pool slot
  int32_t*  head_spill_step;  // [n_layers * n_v_heads]: step t_sp BEFORE which S was saved
  uint32_t* layer_eraser_mask;// [n_layers]: bit hv == 1 iff spilled at step 0
  double*   head_kappa;       // [n_layers * n_v_heads]: exact QR subspace operator norm

  // Optional 48 MiB pre-round S_0 forward-replay anchor for transactional overflow fallback
  float*    s0_anchor;
  int       s0_anchor_valid;
  int       s0_fallback_active;

  // 16-slot zero-copy causal conv1d ring: [n_layers, conv_ring_slots, conv_dim]
  float*    conv_ring;

  uint32_t  steps_logged;
  uint32_t  erasers_used;
  uint32_t  last_candidates_needed; // Total distinct heads demanding protection (un-truncated!)
} LlbGdnUnrollWorkspace;

static inline int llb_gdn_workspace_init(LlbGdnUnrollWorkspace* ws,
                                         const LlbGdnUnrollConfig* cfg) {
  if (!ws || !cfg || cfg->n_layers == 0u || cfg->n_k_heads == 0u ||
      cfg->n_v_heads == 0u || cfg->n_v_heads > 32u ||
      (cfg->n_v_heads % cfg->n_k_heads) != 0u ||
      cfg->head_dim == 0u || cfg->head_dim > 256u ||
      cfg->max_steps == 0u || cfg->max_steps > LLB_GDN_MAX_QR_STEPS) {
    return LLB_GDN_ERR_ARG;
  }
  memset(ws, 0, sizeof(*ws));
  ws->cfg = *cfg;

  size_t M   = (size_t)cfg->max_steps;
  size_t nl  = (size_t)cfg->n_layers;
  size_t nk  = (size_t)cfg->n_k_heads;
  size_t nv  = (size_t)cfg->n_v_heads;
  size_t hd  = (size_t)cfg->head_dim;
  size_t tot_heads = nl * nv;
  size_t pool_slots = (cfg->max_erasers > 0u) ? (size_t)cfg->max_erasers : 1u;

  ws->k_log             = (float*)calloc(M * nl * nk * hd, sizeof(float));
  ws->v_log             = (float*)calloc(M * nl * nv * hd, sizeof(float));
  ws->alpha_log         = (float*)calloc(M * tot_heads, sizeof(float));
  ws->beta_log          = (float*)calloc(M * tot_heads, sizeof(float));
  ws->eraser_pool       = (float*)calloc(pool_slots * hd * hd, sizeof(float));
  ws->head_to_pool_idx  = (int32_t*)malloc(tot_heads * sizeof(int32_t));
  ws->head_spill_step   = (int32_t*)malloc(tot_heads * sizeof(int32_t));
  ws->layer_eraser_mask = (uint32_t*)calloc(nl, sizeof(uint32_t));
  ws->head_kappa        = (double*)malloc(tot_heads * sizeof(double));
  ws->conv_ring         = (float*)calloc(nl * (size_t)cfg->conv_ring_slots * (size_t)cfg->conv_dim,
                                         sizeof(float));
  if (cfg->allow_s0_fallback) {
    ws->s0_anchor = (float*)malloc(tot_heads * hd * hd * sizeof(float));
  }

  if (!ws->k_log || !ws->v_log || !ws->alpha_log || !ws->beta_log ||
      !ws->eraser_pool || !ws->head_to_pool_idx || !ws->head_spill_step ||
      !ws->layer_eraser_mask || !ws->head_kappa || !ws->conv_ring ||
      (cfg->allow_s0_fallback && !ws->s0_anchor)) {
    free(ws->k_log); free(ws->v_log); free(ws->alpha_log); free(ws->beta_log);
    free(ws->eraser_pool); free(ws->head_to_pool_idx); free(ws->head_spill_step);
    free(ws->layer_eraser_mask); free(ws->head_kappa); free(ws->conv_ring);
    free(ws->s0_anchor);
    memset(ws, 0, sizeof(*ws));
    return LLB_GDN_ERR_OOM;
  }

  for (size_t h = 0u; h < tot_heads; h++) {
    ws->head_to_pool_idx[h] = -1;
    ws->head_spill_step[h]  = -1;
    ws->head_kappa[h]       = 1.0;
  }
  return LLB_GDN_OK;
}

static inline void llb_gdn_workspace_free(LlbGdnUnrollWorkspace* ws) {
  if (!ws) return;
  free(ws->k_log);
  free(ws->v_log);
  free(ws->alpha_log);
  free(ws->beta_log);
  free(ws->eraser_pool);
  free(ws->head_to_pool_idx);
  free(ws->head_spill_step);
  free(ws->layer_eraser_mask);
  free(ws->head_kappa);
  free(ws->conv_ring);
  free(ws->s0_anchor);
  memset(ws, 0, sizeof(*ws));
}

static inline void llb_gdn_round_begin(LlbGdnUnrollWorkspace* ws) {
  if (!ws) return;
  size_t tot_heads = (size_t)ws->cfg.n_layers * (size_t)ws->cfg.n_v_heads;
  for (size_t h = 0u; h < tot_heads; h++) {
    ws->head_to_pool_idx[h] = -1;
    ws->head_spill_step[h]  = -1;
    ws->head_kappa[h]       = 1.0;
  }
  memset(ws->layer_eraser_mask, 0, (size_t)ws->cfg.n_layers * sizeof(uint32_t));
  ws->s0_anchor_valid        = 0;
  ws->s0_fallback_active     = 0;
  ws->steps_logged           = 0u;
  ws->erasers_used           = 0u;
  ws->last_candidates_needed = 0u;
}

// Helper: single-head FP32 forward step from logged (kc, vc, dec, bet)
static inline void llb_gdn_head_step_f32(float* S_mat, const float* kc, const float* qc,
                                         const float* vc, float dec, float bet,
                                         float* out_vec, uint32_t hd) {
  float kq = 0.0f;
  float q_scale = 1.0f / sqrtf((float)hd);
  if (qc && out_vec) {
    for (uint32_t d = 0u; d < hd; d++) kq = fmaf(kc[d], qc[d], kq);
  }
  for (uint32_t j = 0u; j < hd; j++) {
    float* srow = S_mat + (size_t)j * hd;
    float sk = 0.0f;
    float sq = 0.0f;
    for (uint32_t d = 0u; d < hd; d++) {
      float s_dec = srow[d] * dec;
      srow[d] = s_dec;
      sk = fmaf(s_dec, kc[d], sk);
      if (qc && out_vec) sq = fmaf(s_dec, qc[d], sq);
    }
    float delta = (vc[j] - sk) * bet;
    for (uint32_t d = 0u; d < hd; d++) {
      srow[d] = fmaf(delta, kc[d], srow[d]);
    }
    if (qc && out_vec) {
      out_vec[j] = fmaf(delta, kq, sq) * q_scale;
    }
  }
}

// Helper: single-head Exact Sherman-Morrison inverse step rewinding `S_mat` across step `t`
static inline void llb_gdn_head_unroll_step_sm_f32(float* S_mat, const float* kc,
                                                   const float* vc, float dec, float bet,
                                                   uint32_t hd) {
  float kk      = llb_gdn_dot_self_warp8_f32(kc, hd);
  float denom   = fmaf(-bet, kk, 1.0f);
  float inv_dec = 1.0f / dec;

  for (uint32_t j = 0u; j < hd; j++) {
    float* srow = S_mat + (size_t)j * hd;
    float sk_new = 0.0f;
    for (uint32_t d = 0u; d < hd; d++) {
      sk_new = fmaf(srow[d], kc[d], sk_new);
    }
    float delta = (vc[j] - sk_new) * bet / denom;
    for (uint32_t d = 0u; d < hd; d++) {
      srow[d] = fmaf(-delta, kc[d], srow[d]) * inv_dec;
    }
  }
}

// Execute `M_steps` forward transitions on FP32 `S`, logging (k, v, alpha, beta) and
// applying the Transactional Exact Key-Subspace QR Operator-Norm Guard BEFORE mutating `S`!
static inline int llb_gdn_selective_forward_f32(
    LlbGdnUnrollWorkspace* ws,
    float* S,
    const float* q_seq,
    const float* k_seq,
    const float* v_seq,
    const float* alpha_seq,
    const float* beta_seq,
    float* out_seq,
    uint32_t M_steps,
    int preclassify_batch) {
  if (!ws || !S || !k_seq || !v_seq || !alpha_seq || !beta_seq) return LLB_GDN_ERR_ARG;
  if (M_steps == 0u) return LLB_GDN_OK;
  if (ws->steps_logged + M_steps > ws->cfg.max_steps ||
      ws->steps_logged + M_steps > LLB_GDN_MAX_QR_STEPS) {
    return LLB_GDN_ERR_RANGE;
  }

  uint32_t nl = ws->cfg.n_layers;
  uint32_t nk = ws->cfg.n_k_heads;
  uint32_t nv = ws->cfg.n_v_heads;
  uint32_t hd = ws->cfg.head_dim;
  size_t head_elems = (size_t)hd * (size_t)hd;
  size_t tot_heads  = (size_t)nl * (size_t)nv;
  uint32_t t_base   = ws->steps_logged;
  uint32_t t_end    = t_base + M_steps;

  // Stage inputs into Landauer log at [t_base .. t_end - 1] (ws->steps_logged is NOT updated yet!)
  for (uint32_t s = 0u; s < M_steps; s++) {
    uint32_t t = t_base + s;
    memcpy(ws->k_log + (size_t)t * nl * nk * hd,
           k_seq     + (size_t)s * nl * nk * hd,
           nl * nk * hd * sizeof(float));
    memcpy(ws->v_log + (size_t)t * nl * nv * hd,
           v_seq     + (size_t)s * nl * nv * hd,
           nl * nv * hd * sizeof(float));
    memcpy(ws->alpha_log + (size_t)t * nl * nv,
           alpha_seq     + (size_t)s * nl * nv,
           nl * nv * sizeof(float));
    memcpy(ws->beta_log  + (size_t)t * nl * nv,
           beta_seq      + (size_t)s * nl * nv,
           nl * nv * sizeof(float));
  }

  // Pre-scan cumulative QR subspace operator norm for EVERY unspilled head BEFORE mutating `S`!
  int32_t* plan_spill_step = (int32_t*)malloc(tot_heads * sizeof(int32_t));
  double*  plan_kappa      = (double*)malloc(tot_heads * sizeof(double));
  if (!plan_spill_step || !plan_kappa) {
    free(plan_spill_step);
    free(plan_kappa);
    return LLB_GDN_ERR_OOM;
  }

  // Always initialize `plan_spill_step` and `plan_kappa` (even if `s0_fallback_active` was
  // already triggered in an earlier appended/streaming step of this round — Astra Round 3A §2!)
  for (size_t gh = 0u; gh < tot_heads; gh++) {
    plan_spill_step[gh] = -1;
    plan_kappa[gh]      = ws->head_kappa[gh];
  }

  uint32_t new_spills = 0u;
  if (!ws->s0_fallback_active) {
    size_t k_step_stride  = (size_t)nl * (size_t)nk * (size_t)hd;
    size_t ab_step_stride = tot_heads;

    for (uint32_t l = 0u; l < nl; l++) {
      for (uint32_t hv = 0u; hv < nv; hv++) {
        uint32_t hk  = hv % nk;
        size_t ghead = (size_t)l * (size_t)nv + (size_t)hv;

        if (ws->head_to_pool_idx[ghead] >= 0) {
          // Already anchored earlier in this round; never requires a second anchor slot!
          continue;
        }

        size_t k_off  = ((size_t)l * (size_t)nk + (size_t)hk) * (size_t)hd;
        size_t ab_off = ghead;

        if (preclassify_batch) {
          int spill = 0;
          double kap = llb_gdn_subspace_qr_kappa(
              ws->k_log, k_step_stride, k_off,
              ws->alpha_log, ws->beta_log, ab_step_stride, ab_off,
              0u, t_end, hd, ws->cfg.alpha_thresh, ws->cfg.kappa_max, &spill);
          plan_kappa[ghead] = kap;
          if (spill) {
            plan_spill_step[ghead] = (int32_t)t_base;
            new_spills++;
          }
        } else {
          // Streaming / online lazy-spill mode: find exact first step t in [t_base, t_end - 1]
          // where cumulative QR operator norm crosses kappa_max!
          for (uint32_t t = t_base; t < t_end; t++) {
            int spill = 0;
            double kap = llb_gdn_subspace_qr_kappa(
                ws->k_log, k_step_stride, k_off,
                ws->alpha_log, ws->beta_log, ab_step_stride, ab_off,
                0u, t + 1u, hd, ws->cfg.alpha_thresh, ws->cfg.kappa_max, &spill);
            plan_kappa[ghead] = kap;
            if (spill) {
              plan_spill_step[ghead] = (int32_t)t;
              new_spills++;
              break;
            }
          }
        }
      }
    }

    uint32_t total_needed = ws->erasers_used + new_spills;
    ws->last_candidates_needed = total_needed;

    if (total_needed > ws->cfg.max_erasers) {
      if (!ws->cfg.allow_s0_fallback || !ws->s0_anchor ||
          (t_base > 0u && !ws->s0_anchor_valid)) {
        // STRICT TRANSACTIONAL REJECTION: 0 floats of S mutated, steps_logged unchanged!
        free(plan_spill_step);
        free(plan_kappa);
        return LLB_GDN_ERR_POOL_EXCEED;
      }
      if (t_base == 0u && !ws->s0_anchor_valid) {
        memcpy(ws->s0_anchor, S, tot_heads * head_elems * sizeof(float));
        ws->s0_anchor_valid = 1;
      }
      ws->s0_fallback_active = 1;
    }
  }

  // Capture pre-round S_0 anchor at t_base == 0 when fallback is enabled so even a subsequent
  // appended/streaming call that crosses max_erasers mid-round has exact S_0 ready!
  if (t_base == 0u && ws->cfg.allow_s0_fallback && ws->s0_anchor && !ws->s0_anchor_valid) {
    memcpy(ws->s0_anchor, S, tot_heads * head_elems * sizeof(float));
    ws->s0_anchor_valid = 1;
  }

  for (size_t gh = 0u; gh < tot_heads; gh++) {
    ws->head_kappa[gh] = plan_kappa[gh];
  }

  // If batch pre-classify spilled at t_base (and we are not in full S_0 fallback), copy right now
  if (!ws->s0_fallback_active && preclassify_batch) {
    for (size_t gh = 0u; gh < tot_heads; gh++) {
      if (plan_spill_step[gh] == (int32_t)t_base) {
        uint32_t l    = (uint32_t)(gh / nv);
        uint32_t hv   = (uint32_t)(gh % nv);
        uint32_t pidx = ws->erasers_used++;
        ws->head_to_pool_idx[gh] = (int32_t)pidx;
        ws->head_spill_step[gh]  = (int32_t)t_base;
        if (t_base == 0u) ws->layer_eraser_mask[l] |= (1u << hv);
        memcpy(ws->eraser_pool + (size_t)pidx * head_elems,
               S + gh * head_elems,
               head_elems * sizeof(float));
      }
    }
  }

  // Forward recurrence across M_steps (capturing lazy streaming spills at exact t == plan_spill_step)
  for (uint32_t s = 0u; s < M_steps; s++) {
    uint32_t t = t_base + s;
    for (uint32_t l = 0u; l < nl; l++) {
      for (uint32_t hv = 0u; hv < nv; hv++) {
        uint32_t hk  = hv % nk;
        size_t ghead = (size_t)l * (size_t)nv + (size_t)hv;
        float* S_mat = S + ghead * head_elems;

        if (!ws->s0_fallback_active && !preclassify_batch &&
            plan_spill_step[ghead] == (int32_t)t) {
          uint32_t pidx = ws->erasers_used++;
          ws->head_to_pool_idx[ghead] = (int32_t)pidx;
          ws->head_spill_step[ghead]  = (int32_t)t;
          if (t == 0u) ws->layer_eraser_mask[l] |= (1u << hv);
          memcpy(ws->eraser_pool + (size_t)pidx * head_elems,
                 S_mat,
                 head_elems * sizeof(float));
        }

        float dec = ws->alpha_log[((size_t)t * nl + l) * nv + hv];
        float bet = ws->beta_log[((size_t)t * nl + l) * nv + hv];
        const float* kc = ws->k_log + (((size_t)t * nl + l) * nk + hk) * hd;
        const float* vc = ws->v_log + (((size_t)t * nl + l) * nv + hv) * hd;
        const float* qc = q_seq ? (q_seq + (((size_t)s * nl + l) * nk + hk) * hd) : NULL;
        float* out_v    = out_seq ? (out_seq + (((size_t)s * nl + l) * nv + hv) * hd) : NULL;

        llb_gdn_head_step_f32(S_mat, kc, qc, vc, dec, bet, out_v, hd);
      }
    }
    ws->steps_logged++;
  }

  free(plan_spill_step);
  free(plan_kappa);
  return LLB_GDN_OK;
}

// Rewind `n_unroll` steps (`1 <= n_unroll <= ws->steps_logged`), landing at
// `t_after = ws->steps_logged - n_unroll`:
//   - If `ws->s0_fallback_active`: restores full `s0_anchor` and forward-replays `0 .. t_after - 1`
//     (100% bit-exact FP32, unconditionally stable even at 768/768 fast-decay / zero-decay heads!).
//   - Spilled eraser head (`head_to_pool_idx >= 0`, saved right BEFORE step `t_sp`):
//       * Restores exact FP32 matrix `S_{t_sp - 1}` (state after `t_sp` steps `0 .. t_sp - 1`).
//       * If `t_after > t_sp`: forward-replays `t = t_sp .. t_after - 1` from Landauer log.
//       * If `t_after < t_sp`: Sherman-Morrison unrolls well-conditioned prefix `t_sp - 1 .. t_after`.
//   - Reversible head (`head_to_pool_idx < 0`): Sherman-Morrison unrolls `t_cur - 1 .. t_after`.
static inline int llb_gdn_selective_unroll_f32(LlbGdnUnrollWorkspace* ws,
                                               float* S,
                                               uint32_t n_unroll) {
  if (!ws || !S) return LLB_GDN_ERR_ARG;
  if (n_unroll == 0u) return LLB_GDN_OK;
  if (n_unroll > ws->steps_logged) return LLB_GDN_ERR_RANGE;

  uint32_t nl = ws->cfg.n_layers;
  uint32_t nk = ws->cfg.n_k_heads;
  uint32_t nv = ws->cfg.n_v_heads;
  uint32_t hd = ws->cfg.head_dim;
  size_t head_elems = (size_t)hd * (size_t)hd;
  size_t tot_heads  = (size_t)nl * (size_t)nv;

  uint32_t t_cur   = ws->steps_logged;
  uint32_t t_after = t_cur - n_unroll;

  if (ws->s0_fallback_active) {
    if (!ws->s0_anchor || !ws->s0_anchor_valid) return LLB_GDN_ERR_POOL_EXCEED;
    memcpy(S, ws->s0_anchor, tot_heads * head_elems * sizeof(float));
    for (uint32_t t = 0u; t < t_after; t++) {
      for (uint32_t l = 0u; l < nl; l++) {
        for (uint32_t hv = 0u; hv < nv; hv++) {
          uint32_t hk  = hv % nk;
          size_t ghead = (size_t)l * (size_t)nv + (size_t)hv;
          float* S_mat = S + ghead * head_elems;
          float dec = ws->alpha_log[((size_t)t * nl + l) * nv + hv];
          float bet = ws->beta_log[((size_t)t * nl + l) * nv + hv];
          const float* kc = ws->k_log + (((size_t)t * nl + l) * nk + hk) * hd;
          const float* vc = ws->v_log + (((size_t)t * nl + l) * nv + hv) * hd;
          llb_gdn_head_step_f32(S_mat, kc, NULL, vc, dec, bet, NULL, hd);
        }
      }
    }
    ws->steps_logged = t_after;
    return LLB_GDN_OK;
  }

  for (uint32_t l = 0u; l < nl; l++) {
    for (uint32_t hv = 0u; hv < nv; hv++) {
      uint32_t hk  = hv % nk;
      size_t ghead = (size_t)l * (size_t)nv + (size_t)hv;
      float* S_mat = S + ghead * head_elems;
      int32_t pidx = ws->head_to_pool_idx[ghead];
      int32_t t_sp = ws->head_spill_step[ghead];

      if (pidx >= 0) {
        memcpy(S_mat, ws->eraser_pool + (size_t)pidx * head_elems, head_elems * sizeof(float));

        if (t_after > (uint32_t)t_sp) {
          for (uint32_t t = (uint32_t)t_sp; t < t_after; t++) {
            float dec = ws->alpha_log[((size_t)t * nl + l) * nv + hv];
            float bet = ws->beta_log[((size_t)t * nl + l) * nv + hv];
            const float* kc = ws->k_log + (((size_t)t * nl + l) * nk + hk) * hd;
            const float* vc = ws->v_log + (((size_t)t * nl + l) * nv + hv) * hd;
            llb_gdn_head_step_f32(S_mat, kc, NULL, vc, dec, bet, NULL, hd);
          }
        } else if (t_after < (uint32_t)t_sp) {
          for (int32_t t = t_sp - 1; t >= (int32_t)t_after; t--) {
            float dec = ws->alpha_log[((size_t)t * nl + l) * nv + hv];
            float bet = ws->beta_log[((size_t)t * nl + l) * nv + hv];
            const float* kc = ws->k_log + (((size_t)t * nl + l) * nk + hk) * hd;
            const float* vc = ws->v_log + (((size_t)t * nl + l) * nv + hv) * hd;
            llb_gdn_head_unroll_step_sm_f32(S_mat, kc, vc, dec, bet, hd);
          }
        }
      } else {
        for (int32_t t = (int32_t)t_cur - 1; t >= (int32_t)t_after; t--) {
          float dec = ws->alpha_log[((size_t)t * nl + l) * nv + hv];
          float bet = ws->beta_log[((size_t)t * nl + l) * nv + hv];
          const float* kc = ws->k_log + (((size_t)t * nl + l) * nk + hk) * hd;
          const float* vc = ws->v_log + (((size_t)t * nl + l) * nv + hv) * hd;
          llb_gdn_head_unroll_step_sm_f32(S_mat, kc, vc, dec, bet, hd);
        }
      }
    }
  }

  ws->steps_logged = t_after;
  return LLB_GDN_OK;
}

// Diagnostic baseline: Naive UNGUARDED Sherman-Morrison unroll across ALL heads
static inline void llb_gdn_naive_unguarded_unroll_f32(const LlbGdnUnrollWorkspace* ws,
                                                      float* S,
                                                      uint32_t n_unroll) {
  if (!ws || !S || n_unroll == 0u || n_unroll > ws->steps_logged) return;
  uint32_t nl = ws->cfg.n_layers;
  uint32_t nk = ws->cfg.n_k_heads;
  uint32_t nv = ws->cfg.n_v_heads;
  uint32_t hd = ws->cfg.head_dim;
  size_t head_elems = (size_t)hd * (size_t)hd;
  uint32_t t_cur   = ws->steps_logged;
  uint32_t t_after = t_cur - n_unroll;

  for (uint32_t l = 0u; l < nl; l++) {
    for (uint32_t hv = 0u; hv < nv; hv++) {
      uint32_t hk  = hv % nk;
      float* S_mat = S + ((size_t)l * nv + hv) * head_elems;
      for (int32_t t = (int32_t)t_cur - 1; t >= (int32_t)t_after; t--) {
        float dec = ws->alpha_log[((size_t)t * nl + l) * nv + hv];
        float bet = ws->beta_log[((size_t)t * nl + l) * nv + hv];
        const float* kc = ws->k_log + (((size_t)t * nl + l) * nk + hk) * hd;
        const float* vc = ws->v_log + (((size_t)t * nl + l) * nv + hv) * hd;
        llb_gdn_head_unroll_step_sm_f32(S_mat, kc, vc, dec, bet, hd);
      }
    }
  }
}

#ifdef __cplusplus
}
#endif

// ============================================================================
// Native Ampere (sm_86) CUDA Kernels (Compiled ONLY under NVCC / __CUDACC__)
// ============================================================================
#ifdef __CUDACC__
#include <cuda_runtime.h>

// Device helper: 128-thread parallel FP64 inner product across d = 0..127
__device__ __forceinline__ double llb_cu_block128_dot_f64(double val, double* s_wsum) {
  unsigned lane = threadIdx.x & 31u;
  unsigned wid  = threadIdx.x >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, off);
  }
  if (lane == 0u) s_wsum[wid] = val;
  __syncthreads();
  double tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
  __syncthreads();
  return tot;
}

// Phase 1A: Exact 128-thread Parallel Key-Subspace QR + Jacobi SVD Operator-Norm Classifier!
// Grid: (n_v_heads, n_layers, 1), Block: (128, 1, 1) — requires head_dim == 128, M <= 12.
// All basis/matrix storage lives in __shared__ memory -> ZERO stack frame, ZERO register spills!
extern "C" __global__ void __launch_bounds__(128) q4_gdn_classify_qr_cuda(
    const float* __restrict__ k_log,       // [M, n_layers, n_k_heads, 128]
    const float* __restrict__ alpha_log,   // [M, n_layers, n_v_heads]
    const float* __restrict__ beta_log,    // [M, n_layers, n_v_heads]
    uint8_t*     __restrict__ need_spill,  // [n_layers * n_v_heads]
    int M, int n_layers, int n_k_heads, int n_v_heads, int head_dim,
    float kappa_max, float alpha_thresh) {
  uint32_t hv  = blockIdx.x;
  uint32_t l   = blockIdx.y;
  uint32_t tid = threadIdx.x;
  if (hv >= (uint32_t)n_v_heads || l >= (uint32_t)n_layers) return;

  size_t ghead = (size_t)l * (size_t)n_v_heads + (size_t)hv;
  if (head_dim != 128 || n_v_heads > 32 || M <= 0 || M > (int)LLB_GDN_MAX_QR_STEPS) {
    if (tid == 0u) need_spill[ghead] = 1u;
    return;
  }

  __shared__ double   s_Q[LLB_GDN_MAX_QR_STEPS][128];
  __shared__ double   s_U[LLB_GDN_MAX_QR_STEPS][LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_P[LLB_GDN_MAX_QR_STEPS][LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_G[LLB_GDN_MAX_QR_STEPS][LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_alpha[LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_gamma[LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_inv_denom[LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_knorm[LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_bnorm[LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_delta_b[LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_w[LLB_GDN_MAX_QR_STEPS];
  __shared__ double   s_wsum[4];
  __shared__ float    s_kk_f32;
  __shared__ int      s_early_spill;
  __shared__ int      s_any_alpha_gt_1;
  __shared__ uint32_t s_rank;

  if (tid == 0u) {
    s_early_spill    = 0;
    s_any_alpha_gt_1 = 0;
    s_rank           = 0u;
  }
  __syncthreads();

  uint32_t hk = hv % (uint32_t)n_k_heads;

  for (int t = 0; t < M; t++) {
    const float* kc = k_log + (((size_t)t * (size_t)n_layers + (size_t)l) * (size_t)n_k_heads + (size_t)hk) * 128u;
    float dec = alpha_log[((size_t)t * (size_t)n_layers + (size_t)l) * (size_t)n_v_heads + (size_t)hv];
    float bet = beta_log[((size_t)t * (size_t)n_layers + (size_t)l) * (size_t)n_v_heads + (size_t)hv];

    // Lane 0..7 compute exact same 8-lane float4 reduction as q4_gdn_unroll_sm!
    if (tid < 8u) {
      const float4* kptr4 = (const float4*)kc;
      float kk8 = 0.0f;
      #pragma unroll
      for (uint32_t i = 0u; i < 4u; i++) {
        float4 kv = kptr4[tid + 8u * i];
        kk8 = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, kk8))));
      }
      unsigned mask8 = 0xffu;
      kk8 += __shfl_xor_sync(mask8, kk8, 4);
      kk8 += __shfl_xor_sync(mask8, kk8, 2);
      kk8 += __shfl_xor_sync(mask8, kk8, 1);
      if (tid == 0u) s_kk_f32 = kk8;
    }
    double kd = (double)kc[tid];
    double kk_f64 = llb_cu_block128_dot_f64(kd * kd, s_wsum);

    if (tid == 0u) {
      float denom_f32  = fmaf(-bet, s_kk_f32, 1.0f);
      double denom_f64 = 1.0 - (double)bet * kk_f64;
      if (!isfinite(dec) || !isfinite(bet) || dec <= 1e-6f || bet < 0.0f ||
          !isfinite(denom_f32) || !isfinite(denom_f64) ||
          denom_f32 <= LLB_GDN_DENOM_FLOOR_F32 || denom_f64 <= LLB_GDN_DENOM_FLOOR) {
        s_early_spill = 2; // Hard singular / invalid denominator
      } else {
        if (dec < alpha_thresh) s_early_spill = 1;
        if (dec > 1.0f) s_any_alpha_gt_1 = 1;
        s_alpha[t]     = (double)dec;
        s_inv_denom[t] = 1.0 / denom_f64;
        s_gamma[t]     = (double)bet * s_inv_denom[t];
        s_knorm[t]     = sqrt(kk_f64);
        s_bnorm[t]     = (1.0 + s_gamma[t] * kk_f64) / s_alpha[t];
      }
    }
    __syncthreads();
    if (s_early_spill == 2) {
      if (tid == 0u) need_spill[ghead] = 1u;
      return;
    }
  }

  // 2-pass Modified Gram-Schmidt across t = 0..M-1 using all 128 threads in parallel
  for (int t = 0; t < M; t++) {
    const float* kc = k_log + (((size_t)t * (size_t)n_layers + (size_t)l) * (size_t)n_k_heads + (size_t)hk) * 128u;
    double v = (double)kc[tid];
    uint32_t cur_r = s_rank;
    for (int pass = 0; pass < 2; pass++) {
      for (uint32_t m = 0u; m < cur_r; m++) {
        double dot = llb_cu_block128_dot_f64(s_Q[m][tid] * v, s_wsum);
        v -= dot * s_Q[m][tid];
      }
    }
    double nrm2 = llb_cu_block128_dot_f64(v * v, s_wsum);
    if (nrm2 > 1e-24) {
      double inv_nrm = rsqrt(nrm2);
      s_Q[cur_r][tid] = v * inv_nrm;
      if (tid == 0u) s_rank = cur_r + 1u;
    }
    __syncthreads();
  }

  uint32_t r = s_rank;
  for (int t = 0; t < M; t++) {
    const float* kc = k_log + (((size_t)t * (size_t)n_layers + (size_t)l) * (size_t)n_k_heads + (size_t)hk) * 128u;
    double kd = (double)kc[tid];
    for (uint32_t m = 0u; m < r; m++) {
      double dot = llb_cu_block128_dot_f64(s_Q[m][tid] * kd, s_wsum);
      if (tid == 0u) s_U[t][m] = dot;
    }
    __syncthreads();
    double proj = 0.0;
    for (uint32_t m = 0u; m < r; m++) proj += s_Q[m][tid] * s_U[t][m];
    double err_d = kd - proj;
    double res2  = llb_cu_block128_dot_f64(err_d * err_d, s_wsum);
    if (tid == 0u) {
      double u2 = 0.0;
      for (uint32_t m = 0u; m < r; m++) u2 += s_U[t][m] * s_U[t][m];
      s_delta_b[t] = (s_gamma[t] / s_alpha[t]) * sqrt(res2) * (s_knorm[t] + 1.0000001 * sqrt(u2));
    }
  }
  __syncthreads();

  if (tid == 0u) {
    int spill = (s_early_spill != 0) ? 1 : 0;
    uint32_t suffix_limit = s_any_alpha_gt_1 ? (uint32_t)M : 1u;
    double best_kap = 0.0;

    for (uint32_t s0 = 0u; s0 < suffix_limit; s0++) {
      double suf_perp = 1.0;
      for (uint32_t i = 0u; i < r; i++) {
        for (uint32_t j = 0u; j < r; j++) s_P[i][j] = (i == j) ? 1.0 : 0.0;
      }
      for (uint32_t t = s0; t < (uint32_t)M; t++) {
        double inv_a = 1.0 / s_alpha[t];
        double gam   = s_gamma[t];
        suf_perp *= inv_a;
        for (uint32_t j = 0u; j < r; j++) {
          double acc = 0.0;
          for (uint32_t m = 0u; m < r; m++) acc += s_U[t][m] * s_P[m][j];
          s_w[j] = acc;
        }
        for (uint32_t i = 0u; i < r; i++) {
          double ui_gam = gam * s_U[t][i];
          for (uint32_t j = 0u; j < r; j++) {
            s_P[i][j] = inv_a * (s_P[i][j] + ui_gam * s_w[j]);
          }
        }
      }

      double col_max_sq = 0.0;
      for (uint32_t i = 0u; i < r; i++) {
        for (uint32_t j = i; j < r; j++) {
          double acc = 0.0;
          for (uint32_t m = 0u; m < r; m++) acc += s_P[m][i] * s_P[m][j];
          s_G[i][j] = acc;
          s_G[j][i] = acc;
        }
        if (s_G[i][i] > col_max_sq) col_max_sq = s_G[i][i];
      }

      if (r > 1u) {
        for (uint32_t sweep = 0u; sweep < 24u; sweep++) {
          double max_off = 0.0;
          for (uint32_t p = 0u; p < r; p++) {
            for (uint32_t q = p + 1u; q < r; q++) {
              double gpq = fabs(s_G[p][q]);
              if (gpq > max_off) max_off = gpq;
              double scale = 1e-15 * sqrt(fabs(s_G[p][p]) * fabs(s_G[q][q]));
              if (gpq <= scale || gpq <= 1e-300) continue;

              double tau = (s_G[q][q] - s_G[p][p]) / (2.0 * s_G[p][q]);
              double t_rot = (tau >= 0.0)
                  ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                  : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
              double c = rsqrt(1.0 + t_rot * t_rot);
              double s = t_rot * c;

              double g_pp = s_G[p][p];
              double g_qq = s_G[q][q];
              double g_pq = s_G[p][q];
              s_G[p][p] = g_pp - t_rot * g_pq;
              s_G[q][q] = g_qq + t_rot * g_pq;
              s_G[p][q] = 0.0;
              s_G[q][p] = 0.0;

              for (uint32_t k = 0u; k < r; k++) {
                if (k == p || k == q) continue;
                double g_kp = s_G[k][p];
                double g_kq = s_G[k][q];
                s_G[k][p] = c * g_kp - s * g_kq;
                s_G[p][k] = s_G[k][p];
                s_G[k][q] = s * g_kp + c * g_kq;
                s_G[q][k] = s_G[k][q];
              }
            }
          }
          if (max_off <= 1e-14 * col_max_sq) break;
        }
      }

      double lam_max = 0.0;
      for (uint32_t i = 0u; i < r; i++) {
        double off_sum = 0.0;
        for (uint32_t j = 0u; j < r; j++) {
          if (j != i) off_sum += fabs(s_G[i][j]);
        }
        double disk_hi = s_G[i][i] + off_sum;
        if (disk_hi > lam_max) lam_max = disk_hi;
      }
      double qr_prod_err   = 0.0;
      double inv_denom_sum = 0.0;
      for (uint32_t s = s0; s < (uint32_t)M; s++) {
        inv_denom_sum += s_inv_denom[s];
        double prod_other = 1.0;
        for (uint32_t m = s0; m < (uint32_t)M; m++) {
          if (m != s) prod_other *= s_bnorm[m];
        }
        qr_prod_err += s_delta_b[s] * prod_other;
      }
      double sig = (r > 0u && lam_max > 0.0) ? sqrt(lam_max) : 0.0;
      double raw_kap = (r < 128u && suf_perp > sig) ? suf_perp : sig;
      double cert_rel_err = LLB_GDN_CERT_REL_MARGIN_PER_STEP * (double)((uint32_t)M - s0) +
                            512.0 * 2.2204460492503131e-16 * inv_denom_sum;
      double cert_kap = (raw_kap + qr_prod_err) * (1.0 + cert_rel_err);
      if (cert_kap > best_kap) best_kap = cert_kap;
    }

    if (!isfinite(best_kap) || best_kap >= (double)kappa_max) spill = 1;
    need_spill[ghead] = (uint8_t)spill;
  }
}

// Phase 1B: Deterministic Single-Block Prefix-Sum Slot Assignment & Overflow Flag!
// Eliminates non-deterministic atomic arrival order: assigns ascending slots 0..total_needed-1
// and sets `*overflow_flag = (total_needed > max_erasers)` BEFORE any state mutation!
extern "C" __global__ void __launch_bounds__(1) q4_gdn_assign_erasers_cuda(
    const uint8_t* __restrict__ need_spill,   // [n_layers * n_v_heads]
    uint32_t*      __restrict__ eraser_masks, // [n_layers]
    int32_t*       __restrict__ head_pool_id, // [n_layers * n_v_heads]
    uint32_t*      __restrict__ erasers_used,
    uint32_t*      __restrict__ overflow_flag,
    int n_layers, int n_v_heads, uint32_t max_erasers) {
  uint32_t count = 0u;
  for (int l = 0; l < n_layers; l++) {
    uint32_t mask = 0u;
    for (int hv = 0; hv < n_v_heads; hv++) {
      size_t ghead = (size_t)l * (size_t)n_v_heads + (size_t)hv;
      if (need_spill[ghead]) {
        if (count < max_erasers) {
          head_pool_id[ghead] = (int32_t)count;
          mask |= (1u << (uint32_t)hv);
        } else {
          head_pool_id[ghead] = -1;
        }
        count++;
      } else {
        head_pool_id[ghead] = -1;
      }
    }
    eraser_masks[l] = mask;
  }
  *erasers_used  = count;
  *overflow_flag = (count > max_erasers) ? 1u : 0u;
}

// Phase 1C: Vectorized Sparse FP32 Eraser Spill Copy (runs ONLY when *overflow_flag == 0)
// Grid: (n_v_heads, n_layers, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) q4_gdn_spill_erasers_cuda(
    const float*   __restrict__ S,
    float*         __restrict__ eraser_pool,
    const int32_t* __restrict__ head_pool_id,
    const uint32_t* __restrict__ overflow_flag,
    int n_layers, int n_v_heads, int head_dim, uint32_t max_erasers) {
  if (*overflow_flag != 0u) return;
  uint32_t hv  = blockIdx.x;
  uint32_t l   = blockIdx.y;
  uint32_t tid = threadIdx.x;
  if (hv >= (uint32_t)n_v_heads || l >= (uint32_t)n_layers) return;

  size_t ghead = (size_t)l * (size_t)n_v_heads + (size_t)hv;
  int32_t slot = head_pool_id[ghead];
  if (slot < 0 || (uint32_t)slot >= max_erasers) return;

  size_t head_elems  = (size_t)head_dim * (size_t)head_dim;
  const float4* src4 = (const float4*)(S + ghead * head_elems);
  float4*       dst4 = (float4*)(eraser_pool + (size_t)slot * head_elems);
  size_t n4 = head_elems >> 2;
  for (size_t i = tid; i < n4; i += blockDim.x) {
    dst4[i] = src4[i];
  }
}

// Multi-layer batched forward GDN recurrence over pre-logged (k_log, v_log, alpha_log, beta_log)
// Grid: (n_v_heads, head_dim / 16, n_layers), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) q4_gdn_forward_logged_cuda(
    float*       __restrict__ S,
    const float* __restrict__ k_log,
    const float* __restrict__ v_log,
    const float* __restrict__ alpha_log,
    const float* __restrict__ beta_log,
    int M, int n_layers, int n_k_heads, int n_v_heads, int head_dim) {
  if (head_dim != 128 || n_v_heads > 32) return;
  uint32_t hv = blockIdx.x;
  uint32_t s8 = threadIdx.x & 7u;
  uint32_t j  = blockIdx.y * 16u + (threadIdx.x >> 3);
  uint32_t l  = blockIdx.z;
  if (hv >= (uint32_t)n_v_heads || j >= (uint32_t)head_dim || l >= (uint32_t)n_layers) return;

  uint32_t hk = hv % (uint32_t)n_k_heads;
  float4* Srow = (float4*)(S + (((size_t)l * n_v_heads + hv) * head_dim + j) * head_dim);
  float4 s4[4];
  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) s4[i] = Srow[s8 + 8u * i];

  for (int t = 0; t < M; t++) {
    const float4* kptr = (const float4*)(k_log + (((size_t)t * n_layers + l) * n_k_heads + hk) * head_dim);
    float4 kc[4];
    float dec = alpha_log[((size_t)t * n_layers + l) * n_v_heads + hv];
    float bet = beta_log[((size_t)t * n_layers + l) * n_v_heads + hv];
    float sk = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      kc[i] = kptr[s8 + 8u * i];
      s4[i].x *= dec; s4[i].y *= dec; s4[i].z *= dec; s4[i].w *= dec;
      sk = fmaf(s4[i].x, kc[i].x, fmaf(s4[i].y, kc[i].y, fmaf(s4[i].z, kc[i].z, fmaf(s4[i].w, kc[i].w, sk))));
    }
    #pragma unroll
    for (uint32_t m = 4u; m > 0u; m >>= 1) {
      sk += __shfl_xor_sync(0xffffffffu, sk, (int)m);
    }
    float vc = v_log[(((size_t)t * n_layers + l) * n_v_heads + hv) * head_dim + j];
    float delta = (vc - sk) * bet;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      s4[i].x = fmaf(delta, kc[i].x, s4[i].x);
      s4[i].y = fmaf(delta, kc[i].y, s4[i].y);
      s4[i].z = fmaf(delta, kc[i].z, s4[i].z);
      s4[i].w = fmaf(delta, kc[i].w, s4[i].w);
    }
  }
  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) Srow[s8 + 8u * i] = s4[i];
}

// Exact Per-Head Selective Landauer–Sherman–Morrison GDN Micro-Unroller!
// Grid: (n_v_heads, head_dim / 16, n_layers), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) q4_gdn_unroll_sm(
    float*          __restrict__ S,
    const float*    __restrict__ k_log,
    const float*    __restrict__ v_log,
    const float*    __restrict__ decay_log,
    const float*    __restrict__ beta_log,
    const uint32_t* __restrict__ eraser_masks,
    int t_start, int n_unroll,
    int n_layers, int n_k_heads, int n_v_heads, int head_dim) {
  if (head_dim != 128 || n_v_heads > 32) return;
  uint32_t h_v = blockIdx.x;
  uint32_t s8  = threadIdx.x & 7u;
  uint32_t j   = blockIdx.y * 16u + (threadIdx.x >> 3);
  uint32_t l   = blockIdx.z;
  if (h_v >= (uint32_t)n_v_heads || j >= (uint32_t)head_dim || l >= (uint32_t)n_layers) return;
  if ((eraser_masks[l] >> h_v) & 1u) return;

  uint32_t h_k = h_v % (uint32_t)n_k_heads;
  float4* Srow = (float4*)(S + (((size_t)l * n_v_heads + h_v) * head_dim + j) * head_dim);
  float4 s4[4];
  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) s4[i] = Srow[s8 + 8u * i];

  for (int step = 0; step < n_unroll; step++) {
    int t = t_start - step;
    const float4* kptr = (const float4*)(k_log + (((size_t)t * n_layers + l) * n_k_heads + h_k) * head_dim);
    float4 kc[4];
    float sk_new = 0.0f, kk = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      kc[i]  = kptr[s8 + 8u * i];
      sk_new = fmaf(s4[i].x, kc[i].x, fmaf(s4[i].y, kc[i].y, fmaf(s4[i].z, kc[i].z, fmaf(s4[i].w, kc[i].w, sk_new))));
      kk     = fmaf(kc[i].x, kc[i].x, fmaf(kc[i].y, kc[i].y, fmaf(kc[i].z, kc[i].z, fmaf(kc[i].w, kc[i].w, kk))));
    }
    #pragma unroll
    for (uint32_t m = 4u; m > 0u; m >>= 1) {
      sk_new += __shfl_xor_sync(0xffffffffu, sk_new, (int)m);
      kk     += __shfl_xor_sync(0xffffffffu, kk,     (int)m);
    }
    float vc  = v_log[(((size_t)t * n_layers + l) * n_v_heads + h_v) * head_dim + j];
    float dec = decay_log[((size_t)t * n_layers + l) * n_v_heads + h_v];
    float bet = beta_log[((size_t)t * n_layers + l) * n_v_heads + h_v];
    float delta   = (vc - sk_new) * bet / fmaf(-bet, kk, 1.0f);
    float inv_dec = 1.0f / dec;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      s4[i].x = fmaf(-delta, kc[i].x, s4[i].x) * inv_dec;
      s4[i].y = fmaf(-delta, kc[i].y, s4[i].y) * inv_dec;
      s4[i].z = fmaf(-delta, kc[i].z, s4[i].z) * inv_dec;
      s4[i].w = fmaf(-delta, kc[i].w, s4[i].w) * inv_dec;
    }
  }
  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) Srow[s8 + 8u * i] = s4[i];
}

// Sparse Exact-FP32 Eraser Restore (+ optional partial-MTP forward replay to `t_after`)!
// Grid: (n_v_heads, head_dim / 16, n_layers), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) q4_gdn_restore_erasers_cuda(
    float*         __restrict__ S,
    const float*   __restrict__ eraser_pool,
    const int32_t* __restrict__ head_pool_id,
    const float*   __restrict__ k_log,
    const float*   __restrict__ v_log,
    const float*   __restrict__ alpha_log,
    const float*   __restrict__ beta_log,
    int t_after, int n_layers, int n_k_heads, int n_v_heads, int head_dim) {
  if (head_dim != 128 || n_v_heads > 32) return;
  uint32_t hv = blockIdx.x;
  uint32_t s8 = threadIdx.x & 7u;
  uint32_t j  = blockIdx.y * 16u + (threadIdx.x >> 3);
  uint32_t l  = blockIdx.z;
  if (hv >= (uint32_t)n_v_heads || j >= (uint32_t)head_dim || l >= (uint32_t)n_layers) return;

  size_t ghead = (size_t)l * (size_t)n_v_heads + hv;
  int32_t pidx = head_pool_id[ghead];
  if (pidx < 0) return;

  uint32_t hk = hv % (uint32_t)n_k_heads;
  size_t head_elems = (size_t)head_dim * (size_t)head_dim;
  const float4* Prow = (const float4*)(eraser_pool + (size_t)pidx * head_elems + (size_t)j * head_dim);
  float4*       Srow = (float4*)(S + ghead * head_elems + (size_t)j * head_dim);

  float4 s4[4];
  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) s4[i] = Prow[s8 + 8u * i];

  for (int t = 0; t < t_after; t++) {
    const float4* kptr = (const float4*)(k_log + (((size_t)t * n_layers + l) * n_k_heads + hk) * head_dim);
    float4 kc[4];
    float dec = alpha_log[((size_t)t * n_layers + l) * n_v_heads + hv];
    float bet = beta_log[((size_t)t * n_layers + l) * n_v_heads + hv];
    float sk = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      kc[i] = kptr[s8 + 8u * i];
      s4[i].x *= dec; s4[i].y *= dec; s4[i].z *= dec; s4[i].w *= dec;
      sk = fmaf(s4[i].x, kc[i].x, fmaf(s4[i].y, kc[i].y, fmaf(s4[i].z, kc[i].z, fmaf(s4[i].w, kc[i].w, sk))));
    }
    #pragma unroll
    for (uint32_t m = 4u; m > 0u; m >>= 1) {
      sk += __shfl_xor_sync(0xffffffffu, sk, (int)m);
    }
    float vc = v_log[(((size_t)t * n_layers + l) * n_v_heads + hv) * head_dim + j];
    float delta = (vc - sk) * bet;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      s4[i].x = fmaf(delta, kc[i].x, s4[i].x);
      s4[i].y = fmaf(delta, kc[i].y, s4[i].y);
      s4[i].z = fmaf(delta, kc[i].z, s4[i].z);
      s4[i].w = fmaf(delta, kc[i].w, s4[i].w);
    }
  }

  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) Srow[s8 + 8u * i] = s4[i];
}

// Full-State 48 MiB `d_S0_anchor` Restore + Forward Replay Kernel (for pool overflow fallback!)
// Grid: (n_v_heads, head_dim / 16, n_layers), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) q4_gdn_anchor_replay_cuda(
    float*       __restrict__ S,
    const float* __restrict__ S0_anchor,
    const float* __restrict__ k_log,
    const float* __restrict__ v_log,
    const float* __restrict__ alpha_log,
    const float* __restrict__ beta_log,
    int t_after, int n_layers, int n_k_heads, int n_v_heads, int head_dim) {
  if (head_dim != 128 || n_v_heads > 32) return;
  uint32_t hv = blockIdx.x;
  uint32_t s8 = threadIdx.x & 7u;
  uint32_t j  = blockIdx.y * 16u + (threadIdx.x >> 3);
  uint32_t l  = blockIdx.z;
  if (hv >= (uint32_t)n_v_heads || j >= (uint32_t)head_dim || l >= (uint32_t)n_layers) return;

  uint32_t hk = hv % (uint32_t)n_k_heads;
  size_t row_off = (((size_t)l * n_v_heads + hv) * head_dim + j) * head_dim;
  const float4* Arow = (const float4*)(S0_anchor + row_off);
  float4*       Srow = (float4*)(S + row_off);

  float4 s4[4];
  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) s4[i] = Arow[s8 + 8u * i];

  for (int t = 0; t < t_after; t++) {
    const float4* kptr = (const float4*)(k_log + (((size_t)t * n_layers + l) * n_k_heads + hk) * head_dim);
    float4 kc[4];
    float dec = alpha_log[((size_t)t * n_layers + l) * n_v_heads + hv];
    float bet = beta_log[((size_t)t * n_layers + l) * n_v_heads + hv];
    float sk = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      kc[i] = kptr[s8 + 8u * i];
      s4[i].x *= dec; s4[i].y *= dec; s4[i].z *= dec; s4[i].w *= dec;
      sk = fmaf(s4[i].x, kc[i].x, fmaf(s4[i].y, kc[i].y, fmaf(s4[i].z, kc[i].z, fmaf(s4[i].w, kc[i].w, sk))));
    }
    #pragma unroll
    for (uint32_t m = 4u; m > 0u; m >>= 1) {
      sk += __shfl_xor_sync(0xffffffffu, sk, (int)m);
    }
    float vc = v_log[(((size_t)t * n_layers + l) * n_v_heads + hv) * head_dim + j];
    float delta = (vc - sk) * bet;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) {
      s4[i].x = fmaf(delta, kc[i].x, s4[i].x);
      s4[i].y = fmaf(delta, kc[i].y, s4[i].y);
      s4[i].z = fmaf(delta, kc[i].z, s4[i].z);
      s4[i].w = fmaf(delta, kc[i].w, s4[i].w);
    }
  }

  #pragma unroll
  for (uint32_t i = 0u; i < 4u; i++) Srow[s8 + 8u * i] = s4[i];
}

// Multi-layer 16-Slot Zero-Copy Causal Conv1D + SiLU CUDA Kernel (`& 15`, 0-copy rollback for L<=12!)
// Grid: ((conv_dim + 255) / 256, n_layers, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) q4_gdn_conv_silu_ring16_cuda(
    const float* __restrict__ qkv_in,      // [M, n_layers, conv_dim]
    const float* __restrict__ conv_w,      // [n_layers, conv_dim, 4]
    float*       __restrict__ conv_hist16, // [n_layers, 16, conv_dim]
    float*       __restrict__ conv_out,    // [M, n_layers, conv_dim]
    int hist_pos, int M, int n_layers, int conv_dim) {
  uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t l = blockIdx.y;
  if (c >= (uint32_t)conv_dim || l >= (uint32_t)n_layers) return;

  const float* w = conv_w + ((size_t)l * (size_t)conv_dim + (size_t)c) * 4u;
  float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  float* lhist = conv_hist16 + (size_t)l * 16u * (size_t)conv_dim;

  float h0 = (hist_pos >= 3) ? lhist[(size_t)((hist_pos - 3) & 15) * (size_t)conv_dim + c] : 0.0f;
  float h1 = (hist_pos >= 2) ? lhist[(size_t)((hist_pos - 2) & 15) * (size_t)conv_dim + c] : 0.0f;
  float h2 = (hist_pos >= 1) ? lhist[(size_t)((hist_pos - 1) & 15) * (size_t)conv_dim + c] : 0.0f;

  for (int t = 0; t < M; t++) {
    size_t io_idx = ((size_t)t * (size_t)n_layers + (size_t)l) * (size_t)conv_dim + (size_t)c;
    float x = qkv_in[io_idx];
    float u = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
    conv_out[io_idx] = u / (1.0f + expf(-u));
    lhist[(size_t)((hist_pos + t) & 15) * (size_t)conv_dim + c] = x;
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
}

// Unified Host-Side CUDA Transactional Forward & Overflow/Fallback Dispatcher (Astra Round 3A §2):
//   - Classifies all heads via `q4_gdn_classify_qr_cuda` + `q4_gdn_assign_erasers_cuda`.
//   - When `*d_overflow_flag != 0` and `allow_s0_fallback == 0`: returns `LLB_GDN_ERR_POOL_EXCEED`
//     transactionally BEFORE mutating a single float of `d_S`!
//   - When `*d_overflow_flag != 0` and `allow_s0_fallback != 0`: snapshots `d_S -> d_S0_anchor`
//     and marks `*out_used_s0_fallback = 1` before advancing `q4_gdn_forward_logged_cuda`.
//   - Otherwise spills sparse erasers to `d_eraser_pool` and advances `q4_gdn_forward_logged_cuda`.
static inline int llb_gdn_cuda_round_forward(
    const LlbGdnUnrollConfig* cfg,
    float*       d_S,
    float*       d_S0_anchor,
    float*       d_eraser_pool,
    const float* d_k_log,
    const float* d_v_log,
    const float* d_al_log,
    const float* d_be_log,
    uint8_t*     d_need_spill,
    uint32_t*    d_eraser_masks,
    int32_t*     d_head_pool_id,
    uint32_t*    d_erasers_used,
    uint32_t*    d_overflow_flag,
    int          M,
    uint32_t*    out_erasers_used,
    int*         out_used_s0_fallback,
    cudaStream_t stream) {
  if (!cfg || !d_S || !d_k_log || !d_v_log || !d_al_log || !d_be_log ||
      !d_need_spill || !d_eraser_masks || !d_head_pool_id ||
      !d_erasers_used || !d_overflow_flag || M <= 0 || (uint32_t)M > cfg->max_steps) {
    return LLB_GDN_ERR_ARG;
  }

  dim3 grid_cls(cfg->n_v_heads, cfg->n_layers, 1u);
  dim3 grid_rec(cfg->n_v_heads, cfg->head_dim / 16u, cfg->n_layers);

  q4_gdn_classify_qr_cuda<<<grid_cls, 128, 0, stream>>>(
      d_k_log, d_al_log, d_be_log, d_need_spill,
      M, (int)cfg->n_layers, (int)cfg->n_k_heads, (int)cfg->n_v_heads, (int)cfg->head_dim,
      cfg->kappa_max, cfg->alpha_thresh);
  q4_gdn_assign_erasers_cuda<<<1, 1, 0, stream>>>(
      d_need_spill, d_eraser_masks, d_head_pool_id,
      d_erasers_used, d_overflow_flag,
      (int)cfg->n_layers, (int)cfg->n_v_heads, cfg->max_erasers);

  uint32_t h_used = 0u, h_ovf = 0u;
  if (cudaMemcpyAsync(&h_used, d_erasers_used,  sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaMemcpyAsync(&h_ovf,  d_overflow_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    return LLB_GDN_ERR_CUDA;
  }
  if (out_erasers_used) *out_erasers_used = h_used;

  if (h_ovf != 0u) {
    if (!cfg->allow_s0_fallback || !d_S0_anchor) {
      if (out_used_s0_fallback) *out_used_s0_fallback = 0;
      return LLB_GDN_ERR_POOL_EXCEED;
    }
    size_t s_bytes = (size_t)cfg->n_layers * cfg->n_v_heads *
                     cfg->head_dim * cfg->head_dim * sizeof(float);
    if (cudaMemcpyAsync(d_S0_anchor, d_S, s_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return LLB_GDN_ERR_CUDA;
    }
    if (out_used_s0_fallback) *out_used_s0_fallback = 1;
  } else {
    if (!d_eraser_pool) return LLB_GDN_ERR_ARG;
    q4_gdn_spill_erasers_cuda<<<grid_cls, 256, 0, stream>>>(
        d_S, d_eraser_pool, d_head_pool_id, d_overflow_flag,
        (int)cfg->n_layers, (int)cfg->n_v_heads, (int)cfg->head_dim, cfg->max_erasers);
    if (out_used_s0_fallback) *out_used_s0_fallback = 0;
  }

  q4_gdn_forward_logged_cuda<<<grid_rec, 128, 0, stream>>>(
      d_S, d_k_log, d_v_log, d_al_log, d_be_log,
      M, (int)cfg->n_layers, (int)cfg->n_k_heads, (int)cfg->n_v_heads, (int)cfg->head_dim);
  return (cudaGetLastError() == cudaSuccess) ? LLB_GDN_OK : LLB_GDN_ERR_CUDA;
}

static inline int llb_gdn_cuda_round_rollback(
    const LlbGdnUnrollConfig* cfg,
    float*          d_S,
    const float*    d_S0_anchor,
    const float*    d_eraser_pool,
    const uint32_t* d_eraser_masks,
    const int32_t*  d_head_pool_id,
    const float*    d_k_log,
    const float*    d_v_log,
    const float*    d_al_log,
    const float*    d_be_log,
    int             M_logged,
    int             t_after,
    int             used_s0_fallback,
    cudaStream_t    stream) {
  if (!cfg || !d_S || !d_k_log || !d_v_log || !d_al_log || !d_be_log ||
      M_logged < 0 || t_after < 0 || t_after > M_logged) {
    return LLB_GDN_ERR_ARG;
  }
  if (t_after == M_logged) return LLB_GDN_OK;

  dim3 grid_rec(cfg->n_v_heads, cfg->head_dim / 16u, cfg->n_layers);
  if (used_s0_fallback) {
    if (!d_S0_anchor) return LLB_GDN_ERR_ARG;
    q4_gdn_anchor_replay_cuda<<<grid_rec, 128, 0, stream>>>(
        d_S, d_S0_anchor, d_k_log, d_v_log, d_al_log, d_be_log,
        t_after, (int)cfg->n_layers, (int)cfg->n_k_heads, (int)cfg->n_v_heads, (int)cfg->head_dim);
  } else {
    if (!d_eraser_pool || !d_eraser_masks || !d_head_pool_id) return LLB_GDN_ERR_ARG;
    q4_gdn_unroll_sm<<<grid_rec, 128, 0, stream>>>(
        d_S, d_k_log, d_v_log, d_al_log, d_be_log, d_eraser_masks,
        M_logged - 1, M_logged - t_after,
        (int)cfg->n_layers, (int)cfg->n_k_heads, (int)cfg->n_v_heads, (int)cfg->head_dim);
    q4_gdn_restore_erasers_cuda<<<grid_rec, 128, 0, stream>>>(
        d_S, d_eraser_pool, d_head_pool_id, d_k_log, d_v_log, d_al_log, d_be_log,
        t_after, (int)cfg->n_layers, (int)cfg->n_k_heads, (int)cfg->n_v_heads, (int)cfg->head_dim);
  }
  return (cudaGetLastError() == cudaSuccess) ? LLB_GDN_OK : LLB_GDN_ERR_CUDA;
}

#endif // __CUDACC__

#endif // LLB_QWEN_GDN_UNROLL_H
