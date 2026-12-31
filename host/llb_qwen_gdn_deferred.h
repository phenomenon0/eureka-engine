// host/llb_qwen_gdn_deferred.h — Ceiling 5.0 Primitive I: Deferred GDN State Commitment
// ("Speculation cannot mutate authoritative state until its acceptance condition is established.")
//
// Pure C11 header (zero CUDA deps): records exact rounded (k_t, alpha_t, delta_t) innovations
// (592,896 B/tok = 3.958 MiB @ M=7, 4.523 MiB @ M=8; 0 B second S0 copy!) during register-resident
// verify, leaving authoritative S0 strictly read-only until accepted prefix r in {0..M} is committed
// via bit-identical same-order FP32 multiply + FMA!
#ifndef LLB_QWEN_GDN_DEFERRED_H
#define LLB_QWEN_GDN_DEFERRED_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLB_GDN_DEF_Q35_LAYERS    24u
#define LLB_GDN_DEF_Q35_K_HEADS   16u
#define LLB_GDN_DEF_Q35_V_HEADS   32u
#define LLB_GDN_DEF_Q35_HEAD_DIM  128u
#define LLB_GDN_DEF_MAX_M         8u
#define LLB_GDN_DEF_LOG_B_PER_TOK 592896u /* 24*(16*128 + 32*128 + 32)*4 exact! */

typedef struct {
  uint32_t n_layers;
  uint32_t n_k_heads;
  uint32_t n_v_heads;
  uint32_t head_dim;
  uint32_t max_m;
} LlbGdnDeferredConfig;

typedef struct {
  size_t live_state_bytes;          // 50,331,648 B (48.00 MiB)
  size_t s_ring_extra_bytes;        // (M-1)*48 MiB (288 MiB @ M=7; 336 MiB @ M=8)
  size_t log_bytes_per_tok;         // 592,896 B exact
  size_t log_total_bytes;           // 4,150,272 B (3.958 MiB @ M=7); 4,743,168 B (4.523 MiB @ M=8)
  size_t conv_backup_bytes;         // 3,145,728 B (3.00 MiB retained conv4 backup)
  size_t pre_conv_seq_bytes;        // M * 24 * 8192 * 4 (5.25 MiB @ M=7; 6.00 MiB @ M=8)
  size_t total_recovery_bytes;      // 12,801,280 B (12.208 MiB <= 13 MiB @ M=7)
  double ring_hbm_traffic_mib;      // 384.0 MiB @ M=7 full accept
  double deferred_hbm_traffic_mib;  // 171.747 MiB @ M=7 full accept (-55.27%)
} LlbGdnDeferredFootprint;

typedef struct {
  uint64_t epoch;
  uint32_t max_m;
  uint32_t recorded_m;
  float*   k_log;      // [max_m, n_layers, n_k_heads, head_dim]
  float*   delta_log;  // [max_m, n_layers, n_v_heads, head_dim]
  float*   alpha_log;  // [max_m, n_layers, n_v_heads]
} LlbGdnDeferredLog;

static inline void llb_gdn_def_default_cfg(LlbGdnDeferredConfig* cfg, uint32_t M) {
  cfg->n_layers  = LLB_GDN_DEF_Q35_LAYERS;
  cfg->n_k_heads = LLB_GDN_DEF_Q35_K_HEADS;
  cfg->n_v_heads = LLB_GDN_DEF_Q35_V_HEADS;
  cfg->head_dim  = LLB_GDN_DEF_Q35_HEAD_DIM;
  cfg->max_m     = M;
}

static inline void llb_gdn_def_footprint(const LlbGdnDeferredConfig* cfg, LlbGdnDeferredFootprint* out) {
  memset(out, 0, sizeof *out);
  size_t nl = cfg->n_layers, nk = cfg->n_k_heads, nv = cfg->n_v_heads, hd = cfg->head_dim, M = cfg->max_m;
  out->live_state_bytes   = nl * nv * hd * hd * sizeof(float);
  out->s_ring_extra_bytes = (M > 1u ? (M - 1u) : 0u) * out->live_state_bytes;
  out->log_bytes_per_tok  = nl * (nk * hd + nv * hd + nv) * sizeof(float);
  out->log_total_bytes    = M * out->log_bytes_per_tok;
  out->conv_backup_bytes  = nl * 4u * 8192u * sizeof(float);
  out->pre_conv_seq_bytes = M * nl * 8192u * sizeof(float);
  out->total_recovery_bytes = out->log_total_bytes + out->conv_backup_bytes + out->pre_conv_seq_bytes;
  double live_mib = (double)out->live_state_bytes / (1024.0 * 1024.0);
  out->ring_hbm_traffic_mib = (double)(M + 1u) * live_mib; // 1 read + M writes = 8*48 = 384 MiB @ M=7
  size_t n_blks = nl * nv * (hd / 16u);
  size_t commit_log_rd = M * n_blks * (hd + 16u + 1u) * sizeof(float); // 580 B/blk/tok
  out->deferred_hbm_traffic_mib = (3.0 * live_mib) +
      ((double)(out->log_total_bytes + commit_log_rd) / (1024.0 * 1024.0));
}

static inline int llb_gdn_def_log_alloc(const LlbGdnDeferredConfig* cfg, LlbGdnDeferredLog* log) {
  if (!cfg || !log || cfg->max_m == 0u || cfg->max_m > LLB_GDN_DEF_MAX_M) return -1;
  memset(log, 0, sizeof *log);
  size_t M = cfg->max_m, nl = cfg->n_layers, nk = cfg->n_k_heads, nv = cfg->n_v_heads, hd = cfg->head_dim;
  log->max_m = cfg->max_m;
  log->k_log     = (float*)calloc(M * nl * nk * hd, sizeof(float));
  log->delta_log = (float*)calloc(M * nl * nv * hd, sizeof(float));
  log->alpha_log = (float*)calloc(M * nl * nv,      sizeof(float));
  if (!log->k_log || !log->delta_log || !log->alpha_log) {
    free(log->k_log); free(log->delta_log); free(log->alpha_log);
    memset(log, 0, sizeof *log);
    return -1;
  }
  return 0;
}

static inline void llb_gdn_def_log_free(LlbGdnDeferredLog* log) {
  if (!log) return;
  free(log->k_log); free(log->delta_log); free(log->alpha_log);
  memset(log, 0, sizeof *log);
}

// Same-order FP32 multiply + FMA verify WITHOUT mutating authoritative S0!
static inline int llb_gdn_def_verify_cpu(
    const float* S0_readonly, const float* q_seq, const float* k_seq, const float* v_seq,
    const float* alpha_seq, const float* beta_seq, float* out_seq,
    uint32_t M, uint64_t epoch, const LlbGdnDeferredConfig* cfg, LlbGdnDeferredLog* log) {
  if (!S0_readonly || !k_seq || !v_seq || !alpha_seq || !beta_seq || !cfg || !log) return -1;
  if (M == 0u || M > log->max_m || cfg->head_dim > 256u) return -1;
  uint32_t nl = cfg->n_layers, nk = cfg->n_k_heads, nv = cfg->n_v_heads, hd = cfg->head_dim;
  float q_scale = 1.0f / sqrtf((float)hd);
  float s_row[256];

  for (uint32_t l = 0u; l < nl; l++) {
    for (uint32_t hv = 0u; hv < nv; hv++) {
      uint32_t hk = hv % nk;
      for (uint32_t j = 0u; j < hd; j++) {
        const float* s0_ptr = S0_readonly + (((size_t)l * nv + hv) * hd + j) * hd;
        memcpy(s_row, s0_ptr, (size_t)hd * sizeof(float));
        for (uint32_t t = 0u; t < M; t++) {
          float dec = alpha_seq[((size_t)t * nl + l) * nv + hv];
          float bet = beta_seq[((size_t)t * nl + l) * nv + hv];
          const float* kc = k_seq + (((size_t)t * nl + l) * nk + hk) * hd;
          const float* qc = q_seq ? (q_seq + (((size_t)t * nl + l) * nk + hk) * hd) : NULL;
          float vc = v_seq[(((size_t)t * nl + l) * nv + hv) * hd + j];
          float sk = 0.0f, sq = 0.0f, kq = 0.0f;
          for (uint32_t d = 0u; d < hd; d++) {
            float u = s_row[d] * dec;
            s_row[d] = u;
            sk = fmaf(u, kc[d], sk);
            if (qc && out_seq) {
              sq = fmaf(u, qc[d], sq);
              kq = fmaf(kc[d], qc[d], kq);
            }
          }
          float delta = (vc - sk) * bet;
          for (uint32_t d = 0u; d < hd; d++) s_row[d] = fmaf(delta, kc[d], s_row[d]);
          log->delta_log[(((size_t)t * nl + l) * nv + hv) * hd + j] = delta;
          if (j == 0u) {
            log->alpha_log[((size_t)t * nl + l) * nv + hv] = dec;
            if (hv < nk) memcpy(log->k_log + (((size_t)t * nl + l) * nk + hk) * hd, kc, (size_t)hd * sizeof(float));
          }
          if (qc && out_seq) out_seq[(((size_t)t * nl + l) * nv + hv) * hd + j] = fmaf(delta, kq, sq) * q_scale;
        }
      }
    }
  }
  log->epoch = epoch;
  log->recorded_m = M;
  return 0;
}

// Materialize ONLY accepted prefix 0..accepted_r-1 into authoritative S0 (0 B write at r=0!)
static inline int llb_gdn_def_commit_cpu(
    float* S0, const LlbGdnDeferredLog* log, uint64_t expected_epoch,
    uint32_t accepted_r, const LlbGdnDeferredConfig* cfg) {
  if (!S0 || !log || !cfg || log->epoch != expected_epoch || accepted_r > log->recorded_m) return -1;
  if (accepted_r == 0u) return 0; // Explicit abort: 0 B written to S0!
  uint32_t nl = cfg->n_layers, nk = cfg->n_k_heads, nv = cfg->n_v_heads, hd = cfg->head_dim;
  for (uint32_t l = 0u; l < nl; l++) {
    for (uint32_t hv = 0u; hv < nv; hv++) {
      uint32_t hk = hv % nk;
      for (uint32_t j = 0u; j < hd; j++) {
        float* s_row = S0 + (((size_t)l * nv + hv) * hd + j) * hd;
        for (uint32_t t = 0u; t < accepted_r; t++) {
          float dec   = log->alpha_log[((size_t)t * nl + l) * nv + hv];
          float delta = log->delta_log[(((size_t)t * nl + l) * nv + hv) * hd + j];
          const float* kc = log->k_log + (((size_t)t * nl + l) * nk + hk) * hd;
          for (uint32_t d = 0u; d < hd; d++) s_row[d] = fmaf(delta, kc[d], s_row[d] * dec);
        }
      }
    }
  }
  return 0;
}

// Same-order FP32 forward reference mutating S directly (for bit-exact memcmp Gate A!)
static inline void llb_gdn_def_forward_ref_fp32(
    float* S, const float* q_seq, const float* k_seq, const float* v_seq,
    const float* alpha_seq, const float* beta_seq, float* out_seq,
    uint32_t steps, const LlbGdnDeferredConfig* cfg) {
  uint32_t nl = cfg->n_layers, nk = cfg->n_k_heads, nv = cfg->n_v_heads, hd = cfg->head_dim;
  float q_scale = 1.0f / sqrtf((float)hd);
  for (uint32_t l = 0u; l < nl; l++) {
    for (uint32_t hv = 0u; hv < nv; hv++) {
      uint32_t hk = hv % nk;
      for (uint32_t j = 0u; j < hd; j++) {
        float* s_row = S + (((size_t)l * nv + hv) * hd + j) * hd;
        for (uint32_t t = 0u; t < steps; t++) {
          float dec = alpha_seq[((size_t)t * nl + l) * nv + hv];
          float bet = beta_seq[((size_t)t * nl + l) * nv + hv];
          const float* kc = k_seq + (((size_t)t * nl + l) * nk + hk) * hd;
          const float* qc = q_seq ? (q_seq + (((size_t)t * nl + l) * nk + hk) * hd) : NULL;
          float vc = v_seq[(((size_t)t * nl + l) * nv + hv) * hd + j];
          float sk = 0.0f, sq = 0.0f, kq = 0.0f;
          for (uint32_t d = 0u; d < hd; d++) {
            float u = s_row[d] * dec;
            s_row[d] = u;
            sk = fmaf(u, kc[d], sk);
            if (qc && out_seq) { sq = fmaf(u, qc[d], sq); kq = fmaf(kc[d], qc[d], kq); }
          }
          float delta = (vc - sk) * bet;
          for (uint32_t d = 0u; d < hd; d++) s_row[d] = fmaf(delta, kc[d], s_row[d]);
          if (qc && out_seq) out_seq[(((size_t)t * nl + l) * nv + hv) * hd + j] = fmaf(delta, kq, sq) * q_scale;
        }
      }
    }
  }
}

#ifdef __cplusplus
}
#endif
#endif // LLB_QWEN_GDN_DEFERRED_H
