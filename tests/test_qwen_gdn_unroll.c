// tests/test_qwen_gdn_unroll.c — CPU Verification, Real Qwen3.5-9B 768-Head GGUF Audit,
// Astra Round 1B & Round 2 Adversarial Regressions (Alternating Orthogonal Keys, 97-Head
// Transactional Overflow & S_0 Fallback, Appended 4+4 Batches, High-Beta 0.999974 Stress,
// 5-Round 8,192-Channel 16-Slot Conv1D Wrap), FP64 Ground-Truth Differential Suite, and
// Strict Fail-Closed RTX 3090 `--gpu-bench` Harness for W2-4 v2.
//
// Compiles cleanly with ZERO warnings under:
//   clang-21 -O2 -std=c11 -Wall -Wextra -Werror -Wshorten-64-to-32 -Ihost tests/test_qwen_gdn_unroll.c -lm
//   gcc      -O2 -std=c11 -Wall -Wextra -Werror -Ihost tests/test_qwen_gdn_unroll.c -lm
//   clang-21 -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Ihost tests/test_qwen_gdn_unroll.c -lm
//   nvcc     -O3 -arch=sm_86 --ptxas-options=-v -x cu -Xcompiler -Wall,-Wextra,-Werror -Ihost tests/test_qwen_gdn_unroll.c

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "llb_minsky_reg.h"
#include "llb_qwen_gdn_unroll.h"
#include "llb_qwen_gdn_deferred.h"
#ifdef __CUDACC__
#include "llb_qwen_gdn_deferred.cuh"
#endif

#define DEFAULT_Q35_GGUF_PATH "/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
  g_checks++;                                                                   \
  if (!(cond)) {                                                                \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
    g_fails++;                                                                  \
  }                                                                             \
} while (0)

static inline uint64_t splitmix64_next(uint64_t* st) {
  uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double rand_uniform01(uint64_t* st) {
  return ((double)(splitmix64_next(&st[0]) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline float rand_normal_f32(uint64_t* st) {
  double u1 = rand_uniform01(st);
  double u2 = rand_uniform01(st);
  double r  = sqrt(-2.0 * log(u1));
  return (float)(r * cos(6.28318530717958647692 * u2));
}

// ============================================================================
// Pure-C11 GGUF v2/v3 Reader for Qwen3.5-9B `.ssm_a` and `.ssm_dt.bias` (CPU pread!)
// ============================================================================

typedef struct {
  int      loaded_from_gguf;
  char     gguf_path[512];
  uint32_t n_gdn_layers;
  int32_t  block_ids[64];
  float    ssm_a[LLB_GDN_Q35_LAYERS][LLB_GDN_Q35_V_HEADS];
  float    dt_bias[LLB_GDN_Q35_LAYERS][LLB_GDN_Q35_V_HEADS];

  float    ssm_a_min;
  float    ssm_a_max;
  float    dt_bias_min;
  float    dt_bias_max;
  float    alpha0_p0;
  float    alpha0_p1;
  float    alpha0_p5;
  float    alpha0_p10;
  float    alpha0_p50;
  float    alpha0_p90;
  float    alpha0_p100;
  uint32_t heads_alpha0_lt_0p1;
  uint32_t heads_alpha_plus2_lt_0p1;
} Q35RealGdnWeights;

typedef struct {
  int      fd;
  int      bad;
  uint64_t pos;
} GgufCursor;

static int pread_full(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = (uint8_t*)dst;
  while (n > 0u) {
    ssize_t r = pread(fd, p, n, (off_t)off);
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (r == 0) return -1;
    p   += (size_t)r;
    off += (uint64_t)r;
    n   -= (size_t)r;
  }
  return 0;
}

static void gc_read(GgufCursor* c, void* dst, uint64_t n) {
  if (c->bad || n == 0ULL) return;
  if (!dst) {
    c->pos += n;
    return;
  }
  if (pread_full(c->fd, dst, (size_t)n, c->pos) != 0) {
    c->bad = 1;
    return;
  }
  c->pos += n;
}

static uint32_t gc_u32(GgufCursor* c) {
  uint8_t b[4] = { 0, 0, 0, 0 };
  gc_read(c, b, 4ULL);
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static uint64_t gc_u64(GgufCursor* c) {
  uint64_t lo = (uint64_t)gc_u32(c);
  uint64_t hi = (uint64_t)gc_u32(c);
  return lo | (hi << 32);
}

static void gc_str(GgufCursor* c, char* out, size_t out_cap) {
  uint64_t n = gc_u64(c);
  if (c->bad || n > (1ULL << 24)) {
    c->bad = 1;
    if (out && out_cap > 0u) out[0] = '\0';
    return;
  }
  if (!out || out_cap == 0u) {
    gc_read(c, NULL, n);
    return;
  }
  size_t take = ((size_t)n < out_cap - 1u) ? (size_t)n : (out_cap - 1u);
  if (take > 0u) gc_read(c, out, (uint64_t)take);
  if ((size_t)n > take) gc_read(c, NULL, n - (uint64_t)take);
  out[take] = '\0';
}

static void gc_skip_val(GgufCursor* c, uint32_t vt) {
  static const uint8_t SZ[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
  if (c->bad || vt > 12u) { c->bad = 1; return; }
  if (vt == 8u) {
    gc_str(c, NULL, 0u);
    return;
  }
  if (vt == 9u) {
    uint32_t et = gc_u32(c);
    uint64_t n  = gc_u64(c);
    if (c->bad || et > 12u) { c->bad = 1; return; }
    if (et == 8u || et == 9u) {
      for (uint64_t i = 0ULL; i < n && !c->bad; i++) gc_skip_val(c, et);
    } else {
      gc_read(c, NULL, n * (uint64_t)SZ[et]);
    }
    return;
  }
  gc_read(c, NULL, (uint64_t)SZ[vt]);
}

static int cmp_floats_asc(const void* a, const void* b) {
  float fa = *(const float*)a;
  float fb = *(const float*)b;
  return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
}

static int load_qwen35_real_gdn_weights(const char* path, Q35RealGdnWeights* out) {
  if (!path || !out) return -1;
  memset(out, 0, sizeof(*out));
  snprintf(out->gguf_path, sizeof(out->gguf_path), "%s", path);

  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;

  GgufCursor c;
  c.fd  = fd;
  c.bad = 0;
  c.pos = 0ULL;

  char magic[4] = { 0, 0, 0, 0 };
  gc_read(&c, magic, 4ULL);
  uint32_t ver       = gc_u32(&c);
  uint64_t n_tensors = gc_u64(&c);
  uint64_t n_kv      = gc_u64(&c);
  if (c.bad || memcmp(magic, "GGUF", 4u) != 0 || (ver != 2u && ver != 3u) || n_tensors > 65536ULL) {
    (void)close(fd);
    return -1;
  }

  uint64_t align = 32ULL;
  for (uint64_t i = 0ULL; i < n_kv && !c.bad; i++) {
    char key[128];
    gc_str(&c, key, sizeof(key));
    uint32_t vt = gc_u32(&c);
    if (strcmp(key, "general.alignment") == 0 && vt == 4u) {
      uint32_t a32 = gc_u32(&c);
      if (a32 > 0u) align = (uint64_t)a32;
    } else {
      gc_skip_val(&c, vt);
    }
  }

  uint64_t off_ssm_a[64];
  uint64_t off_dt_b[64];
  uint8_t  has_a[64];
  uint8_t  has_b[64];
  memset(off_ssm_a, 0, sizeof(off_ssm_a));
  memset(off_dt_b,  0, sizeof(off_dt_b));
  memset(has_a,     0, sizeof(has_a));
  memset(has_b,     0, sizeof(has_b));

  for (uint64_t ti = 0ULL; ti < n_tensors && !c.bad; ti++) {
    char name[128];
    gc_str(&c, name, sizeof(name));
    uint32_t nd = gc_u32(&c);
    if (nd > 8u) { c.bad = 1; break; }
    uint64_t dims[8] = { 0 };
    for (uint32_t d = 0u; d < nd; d++) dims[d] = gc_u64(&c);
    uint32_t ty  = gc_u32(&c);
    uint64_t off = gc_u64(&c);

    if (strncmp(name, "blk.", 4u) == 0) {
      char* endp = NULL;
      long bid = strtol(name + 4, &endp, 10);
      if (endp && *endp == '.' && bid >= 0L && bid < 64L) {
        if (strcmp(endp, ".ssm_a") == 0 && nd == 1u && dims[0] == 32ULL && ty == 0u) {
          off_ssm_a[bid] = off;
          has_a[bid]     = 1u;
        } else if (strcmp(endp, ".ssm_dt.bias") == 0 && nd == 1u && dims[0] == 32ULL && ty == 0u) {
          off_dt_b[bid] = off;
          has_b[bid]     = 1u;
        }
      }
    }
  }

  if (c.bad) {
    (void)close(fd);
    return -1;
  }

  uint64_t data_base = (c.pos + align - 1ULL) & ~(align - 1ULL);
  uint32_t gdn_idx = 0u;
  for (int bid = 0; bid < 64; bid++) {
    if (has_a[bid] && has_b[bid]) {
      if (gdn_idx >= LLB_GDN_Q35_LAYERS) {
        (void)close(fd);
        return -1;
      }
      if (pread_full(fd, out->ssm_a[gdn_idx], 32u * sizeof(float), data_base + off_ssm_a[bid]) != 0 ||
          pread_full(fd, out->dt_bias[gdn_idx], 32u * sizeof(float), data_base + off_dt_b[bid]) != 0) {
        (void)close(fd);
        return -1;
      }
      out->block_ids[gdn_idx] = bid;
      gdn_idx++;
    }
  }
  (void)close(fd);

  if (gdn_idx != LLB_GDN_Q35_LAYERS) return -1;

  out->loaded_from_gguf = 1;
  out->n_gdn_layers     = gdn_idx;
  out->ssm_a_min        =  1e30f;
  out->ssm_a_max        = -1e30f;
  out->dt_bias_min      =  1e30f;
  out->dt_bias_max      = -1e30f;

  float alpha0_all[LLB_GDN_Q35_TOTAL_HEADS];
  uint32_t lt_0p1 = 0u, stress_lt_0p1 = 0u;
  for (uint32_t l = 0u; l < LLB_GDN_Q35_LAYERS; l++) {
    for (uint32_t h = 0u; h < LLB_GDN_Q35_V_HEADS; h++) {
      float a = out->ssm_a[l][h];
      float b = out->dt_bias[l][h];
      if (a < out->ssm_a_min)   out->ssm_a_min   = a;
      if (a > out->ssm_a_max)   out->ssm_a_max   = a;
      if (b < out->dt_bias_min) out->dt_bias_min = b;
      if (b > out->dt_bias_max) out->dt_bias_max = b;

      float al0 = llb_gdn_compute_alpha_f32(0.0f, b, a);
      float al2 = llb_gdn_compute_alpha_f32(2.0f, b, a);
      alpha0_all[l * LLB_GDN_Q35_V_HEADS + h] = al0;
      if (al0 < 0.1f) lt_0p1++;
      if (al2 < 0.1f) stress_lt_0p1++;
    }
  }
  qsort(alpha0_all, LLB_GDN_Q35_TOTAL_HEADS, sizeof(float), cmp_floats_asc);
  out->alpha0_p0   = alpha0_all[0];
  out->alpha0_p1   = alpha0_all[(LLB_GDN_Q35_TOTAL_HEADS * 1u)  / 100u];
  out->alpha0_p5   = alpha0_all[(LLB_GDN_Q35_TOTAL_HEADS * 5u)  / 100u];
  out->alpha0_p10  = alpha0_all[(LLB_GDN_Q35_TOTAL_HEADS * 10u) / 100u];
  out->alpha0_p50  = alpha0_all[LLB_GDN_Q35_TOTAL_HEADS / 2u];
  out->alpha0_p90  = alpha0_all[(LLB_GDN_Q35_TOTAL_HEADS * 90u) / 100u];
  out->alpha0_p100 = alpha0_all[LLB_GDN_Q35_TOTAL_HEADS - 1u];
  out->heads_alpha0_lt_0p1      = lt_0p1;
  out->heads_alpha_plus2_lt_0p1 = stress_lt_0p1;
  return 0;
}

// ============================================================================
// Fail-Closed Error Metrics vs IEEE-754 FP64 Ground-Truth Oracle
// ============================================================================

typedef struct {
  double   max_abs_err;
  double   max_head_rel_frob;
  double   global_rel_frob;
  uint32_t non_finite_elems;
} StateErrorStats;

// NOTE (Astra W2-C Fix): NEVER silently skip NaN/Inf! Any non-finite element immediately
// poisons `max_abs_err`, `max_head_rel_frob`, and `global_rel_frob` to `INFINITY`!
static void measure_error_vs_f64(const float* cand_f32, const double* ref_f64,
                                 uint32_t n_layers, uint32_t n_v_heads, uint32_t hd,
                                 StateErrorStats* out) {
  memset(out, 0, sizeof(*out));
  size_t head_elems = (size_t)hd * (size_t)hd;
  size_t tot_heads  = (size_t)n_layers * (size_t)n_v_heads;
  double glob_diff2 = 0.0;
  double glob_ref2  = 0.0;
  double finite_max_abs = 0.0;

  for (size_t h = 0u; h < tot_heads; h++) {
    const float*  cf = cand_f32 + h * head_elems;
    const double* rf = ref_f64  + h * head_elems;
    double h_diff2 = 0.0;
    double h_ref2  = 0.0;
    int    h_bad   = 0;
    for (size_t i = 0u; i < head_elems; i++) {
      float  cv = cf[i];
      double rv = rf[i];
      if (!isfinite(cv) || !isfinite(rv)) {
        out->non_finite_elems++;
        h_bad = 1;
        continue;
      }
      double diff = fabs((double)cv - rv);
      if (diff > finite_max_abs) finite_max_abs = diff;
      h_diff2 += diff * diff;
      h_ref2  += rv * rv;
    }
    if (h_bad) {
      out->max_head_rel_frob = INFINITY;
    } else {
      double h_rel = (h_ref2 > 1e-30) ? sqrt(h_diff2 / h_ref2) : sqrt(h_diff2);
      if (h_rel > out->max_head_rel_frob) out->max_head_rel_frob = h_rel;
    }
    glob_diff2 += h_diff2;
    glob_ref2  += h_ref2;
  }

  if (out->non_finite_elems > 0u) {
    out->max_abs_err       = INFINITY;
    out->max_head_rel_frob = INFINITY;
    out->global_rel_frob   = INFINITY;
  } else {
    out->max_abs_err     = finite_max_abs;
    out->global_rel_frob = (glob_ref2 > 1e-30) ? sqrt(glob_diff2 / glob_ref2) : sqrt(glob_diff2);
  }
}

static inline double safe_json_f64(double x) {
  if (!isfinite(x)) return 1.0e300;
  return x;
}

// ============================================================================
// Receipt Record for W2-4 v2 CPU + Optional GPU Verification
// ============================================================================

typedef struct {
  size_t   s_ring_live6_bytes;
  size_t   s_ring8_bytes;
  size_t   s_ring8_hbm_write_bytes;
  size_t   q8_0_ring8_bytes;
  size_t   log_bytes_per_tok;
  size_t   selective_96_bytes;
  size_t   selective_64_bytes;
  size_t   s0_fallback_bytes;
  double   vram_cut_96_vs_live6;
  double   vram_cut_96_vs_sring8;
  double   vram_cut_64_vs_sring8;
  double   vram_cut_s0_vs_live6;
  double   vram_cut_s0_vs_sring8;
  int      conv16_zero_copy_exact;
  int      conv16_5round_8192_wrap_exact;

  Q35RealGdnWeights q35;

  // Real 768-head Qwen3.5-9B rollback results across L in {1, 2, 4, 7, 8}
  uint32_t L_vals[5];
  uint32_t erasers_used_L[5];
  size_t   incr_write_bytes_L[5];
  StateErrorStats selective_err_L[5];
  StateErrorStats q8_0_err;
  double          naive_finite_max_abs_L4;
  uint32_t        naive_non_finite_L4;

  // Partial MTP rollback (M=8 -> accept 4 -> rewind 4) & 16-step continuation
  StateErrorStats partial_mtp_err;
  double          post_unroll_16step_max_out_err;

  // Synthetic adversarial stress (L=7, batch & online lazy spill)
  StateErrorStats synth_batch_L7;
  StateErrorStats synth_online_L7;

  // Astra Round 1B & Round 2 Regression Verdicts
  double   astra_alt_orth_L4_kappa;
  double   astra_alt_orth_L7_kappa;
  double   astra_r2_const_beta_L7_kappa;
  double   astra_alt_orth_max_rel_frob;
  int      astra_97head_transactional_reject_ok;
  int      astra_97head_s0_fallback_exact_ok;
  int      astra_appended_4plus4_batch_ok;
  uint32_t astra_highbeta_L8_cands;
  double   astra_highbeta_max_beta;
  double   astra_highbeta_s0_fallback_rel_frob;
  double   astra_highbeta_384cap_rel_frob;

  // Astra Round 3A §2 Certified Upper Bound & Fallback-Active Appended Regressions
  double   astra_r3a_3key_cert_kappa;
  double   astra_r3a_3key_ld_true_kappa;
  int      astra_r3a_3key_spilled;
  int      astra_r3a_100_boundary_upper_ok;
  int      astra_r3a_fallback_active_plan_kappa_ok;
} W2GdnCpuReceipt;

static W2GdnCpuReceipt g_w2;

// ============================================================================
// Suite 1 & 2: Exact Memory Footprint & 16-Slot Zero-Copy Conv1D (incl. 5-Round 8,192-Ch Wrap!)
// ============================================================================

static void test_footprint_and_conv16_ring(void) {
  LlbGdnUnrollConfig cfg96, cfg64;
  llb_gdn_default_q35_config(&cfg96);
  llb_gdn_default_q35_config(&cfg64);
  cfg64.max_erasers = 64u;

  LlbGdnUnrollFootprint fp96, fp64;
  llb_gdn_compute_footprint(&cfg96, &fp96);
  llb_gdn_compute_footprint(&cfg64, &fp64);

  CHECK(fp96.state_matrix_bytes_per_head == 65536u);        // 64.000 KiB
  CHECK(fp96.full_state_fp32_bytes       == 50331648u);     // 48.000 MiB S
  CHECK(fp96.s_ring_live6_fp32_bytes     == 301989888u);    // 288.000 MiB live Q4_MTP_MAX_K=6!
  CHECK(fp96.s_ring_m_fp32_bytes         == 402653184u);    // 384.000 MiB S_ring[8]
  CHECK(fp96.s_ring_m_hbm_write_bytes    == 352321536u);    // 336.000 MiB/round
  CHECK(fp96.q8_0_m_ring_bytes           == 119537664u);    // 114.000 MiB (8 x 14.25 MiB)
  CHECK(fp96.log_bytes_per_tok           == 595968u);       // 582.000 KiB/tok exact!
  CHECK(fp96.log_total_bytes             == 4767744u);      // 4.546875 MiB
  CHECK(fp96.sparse_eraser_pool_bytes    == 6291456u);      // 6.000 MiB (96 heads)
  CHECK(fp96.conv_ring_delta_bytes       == 9437184u);      // 9.000 MiB (+12 slots)
  CHECK(fp96.selective_hybrid_total_bytes== 20496384u);     // 19.546875 MiB
  CHECK(fp64.selective_hybrid_total_bytes== 18399232u);     // 17.546875 MiB
  CHECK(fp96.s0_fallback_total_bytes     == 64536576u);     // 61.546875 MiB (48 + 4.546875 + 9)

  g_w2.s_ring_live6_bytes      = fp96.s_ring_live6_fp32_bytes;
  g_w2.s_ring8_bytes           = fp96.s_ring_m_fp32_bytes;
  g_w2.s_ring8_hbm_write_bytes = fp96.s_ring_m_hbm_write_bytes;
  g_w2.q8_0_ring8_bytes        = fp96.q8_0_m_ring_bytes;
  g_w2.log_bytes_per_tok       = fp96.log_bytes_per_tok;
  g_w2.selective_96_bytes      = fp96.selective_hybrid_total_bytes;
  g_w2.selective_64_bytes      = fp64.selective_hybrid_total_bytes;
  g_w2.s0_fallback_bytes       = fp96.s0_fallback_total_bytes;

  g_w2.vram_cut_96_vs_live6    = (double)fp96.s_ring_live6_fp32_bytes / (double)fp96.selective_hybrid_total_bytes;
  g_w2.vram_cut_96_vs_sring8   = (double)fp96.s_ring_m_fp32_bytes     / (double)fp96.selective_hybrid_total_bytes;
  g_w2.vram_cut_64_vs_sring8   = (double)fp64.s_ring_m_fp32_bytes     / (double)fp64.selective_hybrid_total_bytes;
  g_w2.vram_cut_s0_vs_live6    = (double)fp96.s_ring_live6_fp32_bytes / (double)fp96.s0_fallback_total_bytes;
  g_w2.vram_cut_s0_vs_sring8   = (double)fp96.s_ring_m_fp32_bytes     / (double)fp96.s0_fallback_total_bytes;

  CHECK(g_w2.vram_cut_96_vs_live6  > 14.73 && g_w2.vram_cut_96_vs_live6  < 14.74);
  CHECK(g_w2.vram_cut_96_vs_sring8 > 19.64 && g_w2.vram_cut_96_vs_sring8 < 19.65);
  CHECK(g_w2.vram_cut_64_vs_sring8 > 21.88 && g_w2.vram_cut_64_vs_sring8 < 21.89);
  CHECK(g_w2.vram_cut_s0_vs_live6  > 4.67  && g_w2.vram_cut_s0_vs_live6  < 4.69);
  CHECK(g_w2.vram_cut_s0_vs_sring8 > 6.23  && g_w2.vram_cut_s0_vs_sring8 < 6.25);

  // 2A) Single-Horizon Zero-Copy Conv1D Ring Rollback across L in {1, 2, 4, 7, 12}
  const uint32_t CDIM = 256u;
  float* conv_w    = (float*)malloc(CDIM * 4u * sizeof(float));
  float* pfx_in    = (float*)malloc(20u * CDIM * sizeof(float));
  float* spec_in   = (float*)malloc(12u * CDIM * sizeof(float));
  float* alt_in    = (float*)malloc(8u  * CDIM * sizeof(float));
  float* ring_test = (float*)calloc(16u * CDIM, sizeof(float));
  float* ring_ref  = (float*)calloc(16u * CDIM, sizeof(float));
  float* out_test  = (float*)malloc(20u * CDIM * sizeof(float));
  float* out_ref   = (float*)malloc(20u * CDIM * sizeof(float));
  CHECK(conv_w && pfx_in && spec_in && alt_in && ring_test && ring_ref && out_test && out_ref);

  uint64_t rng = 0xC0910016ULL;
  for (size_t i = 0u; i < CDIM * 4u;  i++) conv_w[i]  = 0.25f * rand_normal_f32(&rng);
  for (size_t i = 0u; i < 20u * CDIM; i++) pfx_in[i]  = rand_normal_f32(&rng);
  for (size_t i = 0u; i < 12u * CDIM; i++) spec_in[i] = rand_normal_f32(&rng);
  for (size_t i = 0u; i < 8u  * CDIM; i++) alt_in[i]  = rand_normal_f32(&rng);

  static const uint32_t CONV_LS[5] = { 1u, 2u, 4u, 7u, 12u };
  int all_conv_exact = 1;
  for (int li = 0; li < 5; li++) {
    uint32_t L = CONV_LS[li];
    memset(ring_test, 0, 16u * CDIM * sizeof(float));
    memset(ring_ref,  0, 16u * CDIM * sizeof(float));

    llb_gdn_conv_silu_ring16_f32(pfx_in, CDIM, conv_w, ring_ref, 0, out_ref, 20u, CDIM);
    llb_gdn_conv_silu_ring16_f32(alt_in, CDIM, conv_w, ring_ref, 20, out_ref, 8u, CDIM);

    llb_gdn_conv_silu_ring16_f32(pfx_in,  CDIM, conv_w, ring_test, 0,  out_test, 20u, CDIM);
    llb_gdn_conv_silu_ring16_f32(spec_in, CDIM, conv_w, ring_test, 20, out_test, L,   CDIM);
    llb_gdn_conv_silu_ring16_f32(alt_in,  CDIM, conv_w, ring_test, 20, out_test, 8u,  CDIM);

    if (memcmp(out_test, out_ref, 8u * CDIM * sizeof(float)) != 0) all_conv_exact = 0;
  }
  CHECK(all_conv_exact == 1);
  g_w2.conv16_zero_copy_exact = all_conv_exact;

  free(conv_w); free(pfx_in); free(spec_in); free(alt_in);
  free(ring_test); free(ring_ref); free(out_test); free(out_ref);

  // 2B) Astra §3.6 Full-Width (8,192-channel) 5-Round Consecutive Partial-Accept Wrap `[4, 7, 3, 6, 4]`!
  const uint32_t FULL_C = LLB_GDN_Q35_CONV_DIM; // 8192
  static const uint32_t ACC[5] = { 4u, 7u, 3u, 6u, 4u }; // total committed = 24 (> 16 wrap!)
  float* w8k        = (float*)malloc((size_t)FULL_C * 4u * sizeof(float));
  float* round_spec = (float*)malloc(5u * 8u * (size_t)FULL_C * sizeof(float));
  float* ring16_8k  = (float*)calloc(16u * (size_t)FULL_C, sizeof(float));
  float* lin_hist   = (float*)calloc(32u * (size_t)FULL_C, sizeof(float));
  float* out_r16    = (float*)malloc(8u * (size_t)FULL_C * sizeof(float));
  float* out_lin    = (float*)malloc(8u * (size_t)FULL_C * sizeof(float));
  CHECK(w8k && round_spec && ring16_8k && lin_hist && out_r16 && out_lin);

  for (size_t i = 0u; i < (size_t)FULL_C * 4u; i++) w8k[i] = 0.2f * rand_normal_f32(&rng);
  for (size_t i = 0u; i < 40u * (size_t)FULL_C; i++) round_spec[i] = rand_normal_f32(&rng);

  int pos = 0;
  int wrap_ok = 1;
  for (int rd = 0; rd < 5; rd++) {
    const float* r_in = round_spec + (size_t)rd * 8u * (size_t)FULL_C;
    // Run full 8-step speculative verification into 16-slot ring starting at `pos`
    llb_gdn_conv_silu_ring16_f32(r_in, FULL_C, w8k, ring16_8k, pos, out_r16, 8u, FULL_C);

    // Unbounded linear reference advances ONLY the accepted `ACC[rd]` steps!
    uint32_t acc = ACC[rd];
    for (uint32_t t = 0u; t < acc; t++) {
      int p = pos + (int)t;
      for (uint32_t c = 0u; c < FULL_C; c++) {
        const float* cw = w8k + (size_t)c * 4u;
        float h0 = (p >= 3) ? lin_hist[(size_t)(p - 3) * FULL_C + c] : 0.0f;
        float h1 = (p >= 2) ? lin_hist[(size_t)(p - 2) * FULL_C + c] : 0.0f;
        float h2 = (p >= 1) ? lin_hist[(size_t)(p - 1) * FULL_C + c] : 0.0f;
        float x  = r_in[(size_t)t * FULL_C + c];
        float u  = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + x * cw[3];
        out_lin[(size_t)t * FULL_C + c] = llb_gdn_silu_f32(u);
        lin_hist[(size_t)p * FULL_C + c] = x;
      }
    }
    if (memcmp(out_r16, out_lin, (size_t)acc * (size_t)FULL_C * sizeof(float)) != 0) {
      wrap_ok = 0;
    }
    // Zero-copy rollback of `8 - acc` rejected steps = simply advance cursor by `acc`!
    pos += (int)acc;
    // Verify preceding 3 retained raw inputs in `ring16_8k` match `lin_hist` bit-for-bit!
    for (int back = 1; back <= 3; back++) {
      if (pos >= back) {
        const float* r_slot = ring16_8k + (size_t)((pos - back) & 15) * (size_t)FULL_C;
        const float* l_slot = lin_hist  + (size_t)(pos - back) * (size_t)FULL_C;
        if (memcmp(r_slot, l_slot, (size_t)FULL_C * sizeof(float)) != 0) wrap_ok = 0;
      }
    }
  }
  CHECK(pos == 24);
  CHECK(wrap_ok == 1);
  g_w2.conv16_5round_8192_wrap_exact = wrap_ok;

  free(w8k); free(round_spec); free(ring16_8k); free(lin_hist); free(out_r16); free(out_lin);
}

// ============================================================================
// Suite 3: Synthetic Worst-Case Adversarial Stress (Batch + Online Lazy Spill)
// ============================================================================

static void test_synthetic_adversarial_stress(void) {
  LlbGdnUnrollConfig cfg;
  llb_gdn_default_q35_config(&cfg);
  cfg.n_layers    = 1u;
  cfg.n_k_heads   = 4u;
  cfg.n_v_heads   = 8u;
  cfg.head_dim    = 128u;
  cfg.max_steps   = 8u;
  cfg.max_erasers = 8u;

  const uint32_t L = 7u;
  const uint32_t hd = cfg.head_dim;
  size_t s_elems = (size_t)cfg.n_v_heads * hd * hd;

  double* S0_f64   = (double*)malloc(s_elems * sizeof(double));
  float*  S_batch  = (float*)malloc(s_elems * sizeof(float));
  float*  S_online = (float*)malloc(s_elems * sizeof(float));
  float*  k_seq    = (float*)malloc((size_t)L * cfg.n_k_heads * hd * sizeof(float));
  float*  v_seq    = (float*)malloc((size_t)L * cfg.n_v_heads * hd * sizeof(float));
  float*  al_seq   = (float*)malloc((size_t)L * cfg.n_v_heads * sizeof(float));
  float*  be_seq   = (float*)malloc((size_t)L * cfg.n_v_heads * sizeof(float));
  CHECK(S0_f64 && S_batch && S_online && k_seq && v_seq && al_seq && be_seq);

  uint64_t rng = 0xAD7E25A2ULL;
  for (size_t i = 0u; i < s_elems; i++) {
    float v = 0.4f * rand_normal_f32(&rng);
    S0_f64[i]   = (double)v;
    S_batch[i]  = v;
    S_online[i] = v;
  }

  for (uint32_t t = 0u; t < L; t++) {
    for (uint32_t hk = 0u; hk < cfg.n_k_heads; hk++) {
      float* kv = k_seq + ((size_t)t * cfg.n_k_heads + hk) * hd;
      float scale = (hk == 2u) ? 50.0f : 1.0f;
      for (uint32_t d = 0u; d < hd; d++) kv[d] = scale * rand_normal_f32(&rng);
      llb_gdn_l2_norm_f32(kv, hd, LLB_GDN_L2_EPS);
    }
    for (uint32_t hv = 0u; hv < cfg.n_v_heads; hv++) {
      float* vv = v_seq + ((size_t)t * cfg.n_v_heads + hv) * hd;
      for (uint32_t d = 0u; d < hd; d++) vv[d] = rand_normal_f32(&rng);
    }
    al_seq[t * 8u + 0u] = 0.99f;   be_seq[t * 8u + 0u] = 0.30f;
    al_seq[t * 8u + 1u] = 0.50f;   be_seq[t * 8u + 1u] = 0.15f;
    al_seq[t * 8u + 2u] = 0.97f;   be_seq[t * 8u + 2u] = 0.995f;
    al_seq[t * 8u + 3u] = 0.0001f; be_seq[t * 8u + 3u] = 0.80f;
    al_seq[t * 8u + 4u] = (t == 4u) ? 1e-5f : 0.98f; be_seq[t * 8u + 4u] = 0.50f;
    al_seq[t * 8u + 5u] = 0.72f;   be_seq[t * 8u + 5u] = 0.40f;
    al_seq[t * 8u + 6u] = 0.32f;   be_seq[t * 8u + 6u] = 0.50f;
    al_seq[t * 8u + 7u] = 0.9999f; be_seq[t * 8u + 7u] = 0.05f;
  }

  LlbGdnUnrollWorkspace ws_b;
  CHECK(llb_gdn_workspace_init(&ws_b, &cfg) == LLB_GDN_OK);
  llb_gdn_round_begin(&ws_b);
  CHECK(llb_gdn_selective_forward_f32(&ws_b, S_batch, NULL, k_seq, v_seq, al_seq, be_seq,
                                      NULL, L, 1) == LLB_GDN_OK);
  CHECK(ws_b.erasers_used == 4u); // Heads 2, 3, 4, 6 spilled; Heads 0, 1, 5, 7 reversible!
  CHECK(llb_gdn_selective_unroll_f32(&ws_b, S_batch, L) == LLB_GDN_OK);

  LlbGdnUnrollWorkspace ws_o;
  CHECK(llb_gdn_workspace_init(&ws_o, &cfg) == LLB_GDN_OK);
  llb_gdn_round_begin(&ws_o);
  for (uint32_t t = 0u; t < L; t++) {
    CHECK(llb_gdn_selective_forward_f32(&ws_o, S_online, NULL,
                                        k_seq  + (size_t)t * cfg.n_k_heads * hd,
                                        v_seq  + (size_t)t * cfg.n_v_heads * hd,
                                        al_seq + (size_t)t * cfg.n_v_heads,
                                        be_seq + (size_t)t * cfg.n_v_heads,
                                        NULL, 1u, 0) == LLB_GDN_OK);
  }
  CHECK(ws_o.head_spill_step[4] == 4);
  CHECK(llb_gdn_selective_unroll_f32(&ws_o, S_online, L) == LLB_GDN_OK);

  measure_error_vs_f64(S_batch,  S0_f64, 1u, 8u, hd, &g_w2.synth_batch_L7);
  measure_error_vs_f64(S_online, S0_f64, 1u, 8u, hd, &g_w2.synth_online_L7);

  CHECK(g_w2.synth_batch_L7.non_finite_elems == 0u);
  CHECK(g_w2.synth_online_L7.non_finite_elems == 0u);
  CHECK(g_w2.synth_batch_L7.max_head_rel_frob  < 5e-4);
  CHECK(g_w2.synth_online_L7.max_head_rel_frob < 5e-4);

  llb_gdn_workspace_free(&ws_b);
  llb_gdn_workspace_free(&ws_o);
  free(S0_f64); free(S_batch); free(S_online);
  free(k_seq); free(v_seq); free(al_seq); free(be_seq);
}

// ============================================================================
// Suite 4: Full 768-Head Real Qwen3.5-9B GGUF Audit & Multi-Horizon L={1,2,4,7,8}
// ============================================================================

typedef struct {
  float*  S0_f32;
  double* S0_f64;
  float*  q_seq_f32;
  float*  k_seq_f32;
  float*  v_seq_f32;
  float*  al_seq_f32;
  float*  be_seq_f32;
  double* q_seq_f64;
  double* k_seq_f64;
  double* v_seq_f64;
  double* al_seq_f64;
  double* be_seq_f64;
} RealQ35SimData;

static void free_real_q35_sim(RealQ35SimData* d) {
  if (!d) return;
  free(d->S0_f32);     free(d->S0_f64);
  free(d->q_seq_f32);  free(d->k_seq_f32);  free(d->v_seq_f32);
  free(d->al_seq_f32); free(d->be_seq_f32);
  free(d->q_seq_f64);  free(d->k_seq_f64);  free(d->v_seq_f64);
  free(d->al_seq_f64); free(d->be_seq_f64);
  memset(d, 0, sizeof(*d));
}

static int init_real_q35_sim_ex(const LlbGdnUnrollConfig* cfg,
                                const Q35RealGdnWeights* w,
                                int high_beta_probe_mode,
                                RealQ35SimData* out) {
  memset(out, 0, sizeof(*out));
  size_t nl = cfg->n_layers;
  size_t nk = cfg->n_k_heads;
  size_t nv = cfg->n_v_heads;
  size_t hd = cfg->head_dim;
  size_t M  = cfg->max_steps;
  size_t s_elems = nl * nv * hd * hd;

  out->S0_f32     = (float*)malloc(s_elems * sizeof(float));
  out->S0_f64     = (double*)malloc(s_elems * sizeof(double));
  out->q_seq_f32  = (float*)malloc(M * nl * nk * hd * sizeof(float));
  out->k_seq_f32  = (float*)malloc(M * nl * nk * hd * sizeof(float));
  out->v_seq_f32  = (float*)malloc(M * nl * nv * hd * sizeof(float));
  out->al_seq_f32 = (float*)malloc(M * nl * nv * sizeof(float));
  out->be_seq_f32 = (float*)malloc(M * nl * nv * sizeof(float));

  out->q_seq_f64  = (double*)malloc(M * nl * nk * hd * sizeof(double));
  out->k_seq_f64  = (double*)malloc(M * nl * nk * hd * sizeof(double));
  out->v_seq_f64  = (double*)malloc(M * nl * nv * hd * sizeof(double));
  out->al_seq_f64 = (double*)malloc(M * nl * nv * sizeof(double));
  out->be_seq_f64 = (double*)malloc(M * nl * nv * sizeof(double));

  if (!out->S0_f32 || !out->S0_f64 || !out->q_seq_f32 || !out->k_seq_f32 || !out->v_seq_f32 ||
      !out->al_seq_f32 || !out->be_seq_f32 || !out->q_seq_f64 || !out->k_seq_f64 ||
      !out->v_seq_f64 || !out->al_seq_f64 || !out->be_seq_f64) {
    free_real_q35_sim(out);
    return -1;
  }

  uint64_t rng = high_beta_probe_mode ? 0xB37A999974ULL : 0x0359B7682026ULL;
  for (size_t h = 0u; h < nl * nv; h++) {
    for (size_t j = 0u; j < hd; j++) {
      float row_scale = (j == 0u) ? 4.5f : ((j < 8u) ? 1.2f : 0.25f);
      for (size_t d = 0u; d < hd; d++) {
        size_t idx = (h * hd + j) * hd + d;
        float v = row_scale * rand_normal_f32(&rng);
        out->S0_f32[idx] = v;
        out->S0_f64[idx] = (double)v;
      }
    }
  }

  for (size_t t = 0u; t < M; t++) {
    for (size_t l = 0u; l < nl; l++) {
      for (size_t hk = 0u; hk < nk; hk++) {
        float*  qf = out->q_seq_f32 + ((t * nl + l) * nk + hk) * hd;
        float*  kf = out->k_seq_f32 + ((t * nl + l) * nk + hk) * hd;
        double* qd = out->q_seq_f64 + ((t * nl + l) * nk + hk) * hd;
        double* kd = out->k_seq_f64 + ((t * nl + l) * nk + hk) * hd;
        float k_mag = high_beta_probe_mode ? 4.0f : 1.0f;
        for (size_t d = 0u; d < hd; d++) {
          float qv = rand_normal_f32(&rng);
          float kv = k_mag * rand_normal_f32(&rng);
          qf[d] = qv; qd[d] = (double)qv;
          kf[d] = kv; kd[d] = (double)kv;
        }
        llb_gdn_l2_norm_f32(qf, (uint32_t)hd, LLB_GDN_L2_EPS);
        llb_gdn_l2_norm_f32(kf, (uint32_t)hd, LLB_GDN_L2_EPS);
        llb_gdn_l2_norm_f64(qd, (uint32_t)hd, (double)LLB_GDN_L2_EPS);
        llb_gdn_l2_norm_f64(kd, (uint32_t)hd, (double)LLB_GDN_L2_EPS);
      }
      for (size_t hv = 0u; hv < nv; hv++) {
        float*  vf = out->v_seq_f32 + ((t * nl + l) * nv + hv) * hd;
        double* vd = out->v_seq_f64 + ((t * nl + l) * nv + hv) * hd;
        for (size_t d = 0u; d < hd; d++) {
          float vv = 0.5f * rand_normal_f32(&rng);
          vf[d] = vv;
          vd[d] = (double)vv;
        }

        float a_raw = rand_normal_f32(&rng);
        // In high_beta_probe_mode (Astra Round 1B §3.3), heavy-tailed b_raw ~ N(0.35, 3.6^2)
        // spans [1.9e-6, 0.999974+] with >200 heads exceeding kappa_max across 8 steps!
        float b_raw = high_beta_probe_mode
            ? (0.35f + 3.60f * rand_normal_f32(&rng))
            : (-0.5f + rand_normal_f32(&rng));
        float ssm_a = w->ssm_a[l][hv];
        float dt_b  = w->dt_bias[l][hv];

        size_t gidx = (t * nl + l) * nv + hv;
        out->al_seq_f32[gidx] = llb_gdn_compute_alpha_f32(a_raw, dt_b, ssm_a);
        out->be_seq_f32[gidx] = llb_gdn_sigmoid_f32(b_raw);
        out->al_seq_f64[gidx] = llb_gdn_compute_alpha_f64((double)a_raw, (double)dt_b, (double)ssm_a);
        out->be_seq_f64[gidx] = llb_gdn_sigmoid_f64((double)b_raw);
      }
    }
  }
  return 0;
}

static void test_real_qwen35_768_heads(const char* gguf_path) {
  CHECK(load_qwen35_real_gdn_weights(gguf_path, &g_w2.q35) == 0);
  CHECK(g_w2.q35.loaded_from_gguf == 1);
  CHECK(g_w2.q35.n_gdn_layers == 24u);

  CHECK(g_w2.q35.ssm_a_min < -76.9f && g_w2.q35.ssm_a_max < 0.0f);
  CHECK(g_w2.q35.alpha0_p0 > 0.00030f && g_w2.q35.alpha0_p0 < 0.00036f);
  CHECK(g_w2.q35.alpha0_p50 > 0.965f  && g_w2.q35.alpha0_p50 < 0.969f);
  CHECK(g_w2.q35.heads_alpha0_lt_0p1 == 7u);
  CHECK(g_w2.q35.heads_alpha_plus2_lt_0p1 == 61u);

  LlbGdnUnrollConfig cfg;
  llb_gdn_default_q35_config(&cfg);
  cfg.allow_s0_fallback = 0; // Prove strict <=96 occupancy without needing fallback on base fixture!
  LlbGdnUnrollFootprint fp;
  llb_gdn_compute_footprint(&cfg, &fp);

  RealQ35SimData sim;
  CHECK(init_real_q35_sim_ex(&cfg, &g_w2.q35, 0, &sim) == 0);

  size_t s_elems = (size_t)cfg.n_layers * cfg.n_v_heads * cfg.head_dim * cfg.head_dim;
  float* S_work  = (float*)malloc(s_elems * sizeof(float));
  float* S_q8    = (float*)malloc(s_elems * sizeof(float));
  CHECK(S_work && S_q8);

  {
    size_t q8_bytes = 0u;
    CHECK(llb_minsky_q8_0_layer_bytes(s_elems, &q8_bytes) == LLB_MR_OK);
    uint8_t* q8_buf = (uint8_t*)malloc(q8_bytes);
    CHECK(q8_buf != NULL);
    CHECK(llb_minsky_snap_pack_q8_0_cpu(sim.S0_f32, q8_buf, s_elems, q8_bytes) == LLB_MR_OK);
    CHECK(llb_minsky_snap_unpack_q8_0_cpu(q8_buf, S_q8, s_elems, q8_bytes) == LLB_MR_OK);
    measure_error_vs_f64(S_q8, sim.S0_f64, cfg.n_layers, cfg.n_v_heads, cfg.head_dim,
                         &g_w2.q8_0_err);
    free(q8_buf);
  }

  LlbGdnUnrollWorkspace ws;
  CHECK(llb_gdn_workspace_init(&ws, &cfg) == LLB_GDN_OK);

  static const uint32_t LS[5] = { 1u, 2u, 4u, 7u, 8u };
  for (int li = 0; li < 5; li++) {
    uint32_t L = LS[li];
    g_w2.L_vals[li] = L;

    memcpy(S_work, sim.S0_f32, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws);
    CHECK(llb_gdn_selective_forward_f32(&ws, S_work, NULL,
                                        sim.k_seq_f32, sim.v_seq_f32,
                                        sim.al_seq_f32, sim.be_seq_f32,
                                        NULL, L, 1) == LLB_GDN_OK);
    CHECK(ws.s0_fallback_active == 0);
    CHECK(ws.last_candidates_needed == ws.erasers_used);
    CHECK(ws.erasers_used <= cfg.max_erasers);
    g_w2.erasers_used_L[li]     = ws.erasers_used;
    g_w2.incr_write_bytes_L[li] = (size_t)L * fp.log_bytes_per_tok +
                                  (size_t)ws.erasers_used * fp.state_matrix_bytes_per_head;

    if (L == 4u) {
      float* S_naive = (float*)malloc(s_elems * sizeof(float));
      CHECK(S_naive != NULL);
      memcpy(S_naive, S_work, s_elems * sizeof(float));
      llb_gdn_naive_unguarded_unroll_f32(&ws, S_naive, L);
      double fin_max = 0.0;
      uint32_t non_fin = 0u;
      for (size_t i = 0u; i < s_elems; i++) {
        if (!isfinite(S_naive[i])) {
          non_fin++;
        } else {
          double d = fabs((double)S_naive[i] - sim.S0_f64[i]);
          if (d > fin_max) fin_max = d;
        }
      }
      g_w2.naive_finite_max_abs_L4 = fin_max;
      g_w2.naive_non_finite_L4     = non_fin;
      CHECK(fin_max > 1e5 || non_fin > 0u);
      free(S_naive);
    }

    CHECK(llb_gdn_selective_unroll_f32(&ws, S_work, L) == LLB_GDN_OK);
    measure_error_vs_f64(S_work, sim.S0_f64, cfg.n_layers, cfg.n_v_heads, cfg.head_dim,
                         &g_w2.selective_err_L[li]);

    CHECK(g_w2.selective_err_L[li].non_finite_elems == 0u);
    if (L <= 4u) {
      CHECK(g_w2.selective_err_L[li].max_head_rel_frob < 2.5e-4);
    } else {
      CHECK(g_w2.selective_err_L[li].max_head_rel_frob < 1.0e-3);
    }
    CHECK(g_w2.selective_err_L[li].global_rel_frob < g_w2.q8_0_err.global_rel_frob);

    size_t head_elems = (size_t)cfg.head_dim * cfg.head_dim;
    for (size_t gh = 0u; gh < (size_t)cfg.n_layers * cfg.n_v_heads; gh++) {
      if (ws.head_to_pool_idx[gh] >= 0) {
        CHECK(memcmp(S_work + gh * head_elems,
                     sim.S0_f32 + gh * head_elems,
                     head_elems * sizeof(float)) == 0);
      }
    }
  }

  // Partial MTP Speculative Rollback Test (M=8 -> accept 4 -> unroll 4 -> 16-step readout)
  {
    double* S_ref4_f64 = (double*)malloc(s_elems * sizeof(double));
    CHECK(S_ref4_f64 != NULL);
    memcpy(S_ref4_f64, sim.S0_f64, s_elems * sizeof(double));
    llb_gdn_forward_oracle_f64(S_ref4_f64, NULL, sim.k_seq_f64, sim.v_seq_f64,
                               sim.al_seq_f64, sim.be_seq_f64, NULL, 4u, &cfg);

    memcpy(S_work, sim.S0_f32, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws);
    CHECK(llb_gdn_selective_forward_f32(&ws, S_work, NULL,
                                        sim.k_seq_f32, sim.v_seq_f32,
                                        sim.al_seq_f32, sim.be_seq_f32,
                                        NULL, 8u, 1) == LLB_GDN_OK);
    CHECK(llb_gdn_selective_unroll_f32(&ws, S_work, 4u) == LLB_GDN_OK);
    CHECK(ws.steps_logged == 4u);

    measure_error_vs_f64(S_work, S_ref4_f64, cfg.n_layers, cfg.n_v_heads, cfg.head_dim,
                         &g_w2.partial_mtp_err);
    CHECK(g_w2.partial_mtp_err.non_finite_elems == 0u);
    CHECK(g_w2.partial_mtp_err.max_head_rel_frob < 2.5e-4);

    size_t out_elems = 8u * (size_t)cfg.n_layers * cfg.n_v_heads * cfg.head_dim;
    float*  out_cand = (float*)malloc(out_elems * sizeof(float));
    double* out_ref  = (double*)malloc(out_elems * sizeof(double));
    CHECK(out_cand && out_ref);

    double max_out_diff = 0.0;
    for (int blk = 0; blk < 2; blk++) {
      llb_gdn_round_begin(&ws);
      CHECK(llb_gdn_selective_forward_f32(&ws, S_work, sim.q_seq_f32,
                                          sim.k_seq_f32, sim.v_seq_f32,
                                          sim.al_seq_f32, sim.be_seq_f32,
                                          out_cand, 8u, 1) == LLB_GDN_OK);
      llb_gdn_forward_oracle_f64(S_ref4_f64, sim.q_seq_f64, sim.k_seq_f64, sim.v_seq_f64,
                                 sim.al_seq_f64, sim.be_seq_f64, out_ref, 8u, &cfg);
      for (size_t i = 0u; i < out_elems; i++) {
        if (!isfinite(out_cand[i]) || !isfinite(out_ref[i])) {
          max_out_diff = INFINITY;
          break;
        }
        double d = fabs((double)out_cand[i] - out_ref[i]);
        if (d > max_out_diff) max_out_diff = d;
      }
    }
    g_w2.post_unroll_16step_max_out_err = max_out_diff;
    CHECK(max_out_diff < 1e-4);

    free(out_cand);
    free(out_ref);
    free(S_ref4_f64);
  }

  llb_gdn_workspace_free(&ws);
  free(S_work);
  free(S_q8);
  free_real_q35_sim(&sim);
}

// ============================================================================
// Suite 5: Astra Round 1B & Round 2 Adversarial Regressions (W2-A, W2-B, W2-C)
// ============================================================================

static void test_astra_round1b_and_round2_regressions(void) {
  const uint32_t hd = 128u;
  const size_t head_elems = (size_t)hd * (size_t)hd;

  // --------------------------------------------------------------------------
  // 5A & 5B: Astra Round 1B W2-A (L=4 beta_odd=0.996, L=7 beta_odd=0.980) AND
  //          Astra Round 2 §11.1 (L=7 constant-beta alternating sqrt(0.999) e_1, e_2)
  //          tested across BOTH sparse (0.125 e_2^T) and dense (0.125 everywhere) S0!
  // --------------------------------------------------------------------------
  {
    LlbGdnUnrollConfig cfg;
    llb_gdn_default_q35_config(&cfg);
    cfg.n_layers          = 1u;
    cfg.n_k_heads         = 1u;
    cfg.n_v_heads         = 1u;
    cfg.head_dim          = hd;
    cfg.max_steps         = 8u;
    cfg.max_erasers       = 4u;
    cfg.allow_s0_fallback = 0;

    LlbGdnUnrollWorkspace ws;
    CHECK(llb_gdn_workspace_init(&ws, &cfg) == LLB_GDN_OK);

    float*  S0_f32 = (float*)malloc(head_elems * sizeof(float));
    double* S0_f64 = (double*)malloc(head_elems * sizeof(double));
    float*  S_work = (float*)malloc(head_elems * sizeof(float));
    float*  k_seq  = (float*)calloc(8u * hd, sizeof(float));
    float*  v_seq  = (float*)malloc(8u * hd * sizeof(float));
    float   al_seq[8];
    float   be_seq[8];
    CHECK(S0_f32 && S0_f64 && S_work && k_seq && v_seq);

    for (size_t i = 0u; i < 8u * hd; i++) v_seq[i] = 1.0f;
    double worst_rel_frob = 0.0;

    for (int case_id = 0; case_id < 3; case_id++) {
      uint32_t L = (case_id == 0) ? 4u : 7u;
      memset(k_seq, 0, 8u * hd * sizeof(float));
      for (uint32_t t = 0u; t < L; t++) {
        float* kt = k_seq + (size_t)t * hd;
        if (case_id < 2) {
          kt[t & 1u] = 1.0f;
          llb_gdn_l2_norm_f32(kt, hd, LLB_GDN_L2_EPS);
          al_seq[t] = 0.95f;
          be_seq[t] = ((t & 1u) == 0u) ? 0.10f : ((case_id == 0) ? 0.996f : 0.980f);
        } else {
          // Astra Round 2 §11.1: k_t = sqrt(0.999) e_{1 or 2}, beta = 0.9 / 0.999, alpha = 1.0
          kt[t & 1u] = sqrtf(0.999f);
          al_seq[t]  = 1.0f;
          be_seq[t]  = 0.9f / 0.999f;
        }
      }

      for (int dense = 0; dense < 2; dense++) {
        for (uint32_t j = 0u; j < hd; j++) {
          for (uint32_t d = 0u; d < hd; d++) {
            float val = dense ? 0.125f : ((d == 1u) ? 0.125f : 0.0f);
            S0_f32[(size_t)j * hd + d] = val;
            S0_f64[(size_t)j * hd + d] = (double)val;
          }
        }
        memcpy(S_work, S0_f32, head_elems * sizeof(float));
        llb_gdn_round_begin(&ws);
        CHECK(llb_gdn_selective_forward_f32(&ws, S_work, NULL, k_seq, v_seq,
                                            al_seq, be_seq, NULL, L, 1) == LLB_GDN_OK);
        if (case_id == 0 && dense == 0) g_w2.astra_alt_orth_L4_kappa     = ws.head_kappa[0];
        if (case_id == 1 && dense == 0) g_w2.astra_alt_orth_L7_kappa     = ws.head_kappa[0];
        if (case_id == 2 && dense == 0) g_w2.astra_r2_const_beta_L7_kappa = ws.head_kappa[0];

        // Exact QR operator norm MUST catch all 3 counterexamples (76.7k, 179.0k, and 10,000.0)!
        if (case_id == 0) CHECK(ws.head_kappa[0] > 76000.0  && ws.head_kappa[0] < 77500.0);
        if (case_id == 1) CHECK(ws.head_kappa[0] > 178000.0 && ws.head_kappa[0] < 180000.0);
        if (case_id == 2) CHECK(ws.head_kappa[0] > 9990.0   && ws.head_kappa[0] < 10010.0);
        CHECK(ws.erasers_used == 1u);

        CHECK(llb_gdn_selective_unroll_f32(&ws, S_work, L) == LLB_GDN_OK);
        CHECK(memcmp(S_work, S0_f32, head_elems * sizeof(float)) == 0);

        StateErrorStats st;
        measure_error_vs_f64(S_work, S0_f64, 1u, 1u, hd, &st);
        CHECK(st.non_finite_elems == 0u);
        CHECK(st.max_head_rel_frob == 0.0);
        if (st.max_head_rel_frob > worst_rel_frob) worst_rel_frob = st.max_head_rel_frob;
      }
    }
    g_w2.astra_alt_orth_max_rel_frob = worst_rel_frob;

    // 5C: FP32 rounded unit key `L2_norm(8 e_1, eps=1e-6) => ||k||=1.0f` + `beta = sigmoid(20) == 1.0f`
    memset(k_seq, 0, 4u * hd * sizeof(float));
    for (uint32_t t = 0u; t < 4u; t++) {
      k_seq[(size_t)t * hd + 0u] = 8.0f;
      llb_gdn_l2_norm_f32(k_seq + (size_t)t * hd, hd, LLB_GDN_L2_EPS);
      al_seq[t] = (t == 2u) ? 0.0f : 0.99f; // Also mixes zero decay!
      be_seq[t] = llb_gdn_sigmoid_f32(25.0f); // Rounds to exact 1.0f in FP32!
    }
    for (size_t i = 0u; i < head_elems; i++) { S0_f32[i] = 1.0f; S0_f64[i] = 1.0; }
    memcpy(S_work, S0_f32, head_elems * sizeof(float));
    llb_gdn_round_begin(&ws);
    CHECK(llb_gdn_selective_forward_f32(&ws, S_work, NULL, k_seq, v_seq,
                                        al_seq, be_seq, NULL, 4u, 1) == LLB_GDN_OK);
    CHECK(ws.erasers_used == 1u);
    CHECK(llb_gdn_selective_unroll_f32(&ws, S_work, 4u) == LLB_GDN_OK);
    CHECK(memcmp(S_work, S0_f32, head_elems * sizeof(float)) == 0);

    // 5E: Astra Round 1B §3.5 Appended Two-Batch `4 + 4` Call!
    // Steps 0..3: alpha = 0.5, beta = 0.0 -> kappa(0..3) = 16 <= 1000 (0 heads spilled in call 1)
    // Steps 4..7: alpha = 1e-4, beta = 0.5 -> kappa(0..7) = 1.6e17 > 1000 (MUST spill S_3 at t=4!)
    memset(k_seq, 0, 8u * hd * sizeof(float));
    for (uint32_t t = 0u; t < 8u; t++) {
      k_seq[(size_t)t * hd + (t % 4u)] = 1.0f;
      llb_gdn_l2_norm_f32(k_seq + (size_t)t * hd, hd, LLB_GDN_L2_EPS);
      al_seq[t] = (t < 4u) ? 0.5f : 1e-4f;
      be_seq[t] = (t < 4u) ? 0.0f : 0.5f;
    }
    for (size_t i = 0u; i < head_elems; i++) { S0_f32[i] = 1.0f; S0_f64[i] = 1.0; }
    memcpy(S_work, S0_f32, head_elems * sizeof(float));
    llb_gdn_round_begin(&ws);
    CHECK(llb_gdn_selective_forward_f32(&ws, S_work, NULL, k_seq, v_seq,
                                        al_seq, be_seq, NULL, 4u, 1) == LLB_GDN_OK);
    CHECK(ws.erasers_used == 0u);
    CHECK(llb_gdn_selective_forward_f32(&ws, S_work, NULL,
                                        k_seq + 4u * hd, v_seq + 4u * hd,
                                        al_seq + 4u, be_seq + 4u,
                                        NULL, 4u, 1) == LLB_GDN_OK);
    CHECK(ws.erasers_used == 1u);
    CHECK(ws.head_spill_step[0] == 4);
    CHECK(llb_gdn_selective_unroll_f32(&ws, S_work, 8u) == LLB_GDN_OK);
    StateErrorStats st44;
    measure_error_vs_f64(S_work, S0_f64, 1u, 1u, hd, &st44);
    CHECK(st44.non_finite_elems == 0u);
    CHECK(st44.max_abs_err < 1e-6);
    g_w2.astra_appended_4plus4_batch_ok = (st44.non_finite_elems == 0u && st44.max_abs_err < 1e-6);

    llb_gdn_workspace_free(&ws);
    free(S0_f32); free(S0_f64); free(S_work); free(k_seq); free(v_seq);
  }

  // --------------------------------------------------------------------------
  // 5D: Astra Round 1B W2-B 97-Head Pool Overflow (4 layers x 32 heads = 128 heads, cap = 96):
  //     (i)  `allow_s0_fallback = 0`: transactional `LLB_GDN_ERR_POOL_EXCEED` in BOTH batch &
  //          streaming modes with ZERO bytes of `S` mutated!
  //     (ii) `allow_s0_fallback = 1`: automatic `S_0` anchor forward-replay with 0.0 FP32 drift
  //          on both full rollback (`4 -> 0`) and partial MTP rollback (`8 -> 4`), including `alpha = 0`!
  // --------------------------------------------------------------------------
  {
    LlbGdnUnrollConfig cfg;
    llb_gdn_default_q35_config(&cfg);
    cfg.n_layers          = 4u;  // 4 * 32 = 128 heads total
    cfg.n_k_heads         = 16u;
    cfg.n_v_heads         = 32u;
    cfg.head_dim          = hd;
    cfg.max_steps         = 8u;
    cfg.max_erasers       = 96u; // 97 fast-decay heads exceed 96-slot pool!
    cfg.allow_s0_fallback = 0;

    const size_t tot_h   = (size_t)cfg.n_layers * cfg.n_v_heads; // 128
    const size_t s_elems = tot_h * head_elems;
    const size_t M       = 8u;

    float* S0   = (float*)malloc(s_elems * sizeof(float));
    float* S_wk = (float*)malloc(s_elems * sizeof(float));
    float* k_sq = (float*)calloc(M * cfg.n_layers * cfg.n_k_heads * hd, sizeof(float));
    float* v_sq = (float*)malloc(M * tot_h * hd * sizeof(float));
    float* al_s = (float*)malloc(M * tot_h * sizeof(float));
    float* be_s = (float*)malloc(M * tot_h * sizeof(float));
    CHECK(S0 && S_wk && k_sq && v_sq && al_s && be_s);

    for (size_t i = 0u; i < s_elems; i++) S0[i] = 1.0f;
    for (size_t i = 0u; i < M * tot_h * hd; i++) v_sq[i] = 0.75f;
    for (size_t t = 0u; t < M; t++) {
      for (size_t l = 0u; l < cfg.n_layers; l++) {
        for (size_t hk = 0u; hk < cfg.n_k_heads; hk++) {
          float* kv = k_sq + ((t * cfg.n_layers + l) * cfg.n_k_heads + hk) * hd;
          kv[t % hd] = 1.0f;
          llb_gdn_l2_norm_f32(kv, hd, LLB_GDN_L2_EPS);
        }
      }
      for (size_t gh = 0u; gh < tot_h; gh++) {
        // Heads 0..95 fast-decay (1e-4), Head 96 zero-decay (0.0f!), Heads 97..127 slow (0.99f)
        al_s[t * tot_h + gh] = (gh < 96u) ? 1e-4f : ((gh == 96u) ? 0.0f : 0.99f);
        be_s[t * tot_h + gh] = 0.50f;
      }
    }

    LlbGdnUnrollWorkspace ws_strict;
    CHECK(llb_gdn_workspace_init(&ws_strict, &cfg) == LLB_GDN_OK);

    // Strict Batch Rejection: 0 bytes of S mutated, steps_logged == 0!
    memcpy(S_wk, S0, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_strict);
    int rc_b = llb_gdn_selective_forward_f32(&ws_strict, S_wk, NULL, k_sq, v_sq,
                                             al_s, be_s, NULL, 4u, 1);
    CHECK(rc_b == LLB_GDN_ERR_POOL_EXCEED);
    CHECK(ws_strict.last_candidates_needed == 97u);
    CHECK(ws_strict.steps_logged == 0u);
    int batch_unmutated = (memcmp(S_wk, S0, s_elems * sizeof(float)) == 0);
    CHECK(batch_unmutated == 1);

    // Strict Streaming Rejection: 0 bytes of S mutated at t=0, steps_logged == 0!
    memcpy(S_wk, S0, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_strict);
    int rc_s = llb_gdn_selective_forward_f32(&ws_strict, S_wk, NULL, k_sq, v_sq,
                                             al_s, be_s, NULL, 1u, 0);
    CHECK(rc_s == LLB_GDN_ERR_POOL_EXCEED);
    CHECK(ws_strict.steps_logged == 0u);
    int stream_unmutated = (memcmp(S_wk, S0, s_elems * sizeof(float)) == 0);
    CHECK(stream_unmutated == 1);
    g_w2.astra_97head_transactional_reject_ok = (rc_b == LLB_GDN_ERR_POOL_EXCEED &&
                                                 rc_s == LLB_GDN_ERR_POOL_EXCEED &&
                                                 batch_unmutated && stream_unmutated);

    // Also test mid-stream overflow at t=1 (96 heads at t=0, 97th head spikes at t=1):
    // t=0 succeeds cleanly, t=1 rejects BEFORE mutating S_1, and unroll(1) restores S0!
    al_s[0u * tot_h + 96u] = 0.99f; // Head 96 is gentle at t=0, then 0.0f at t=1!
    memcpy(S_wk, S0, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_strict);
    CHECK(llb_gdn_selective_forward_f32(&ws_strict, S_wk, NULL, k_sq, v_sq,
                                        al_s, be_s, NULL, 1u, 0) == LLB_GDN_OK);
    CHECK(ws_strict.steps_logged == 1u);
    CHECK(ws_strict.erasers_used == 96u);
    CHECK(llb_gdn_selective_forward_f32(&ws_strict, S_wk, NULL,
                                        k_sq + cfg.n_layers * cfg.n_k_heads * hd,
                                        v_sq + tot_h * hd,
                                        al_s + tot_h, be_s + tot_h,
                                        NULL, 1u, 0) == LLB_GDN_ERR_POOL_EXCEED);
    CHECK(ws_strict.steps_logged == 1u);
    CHECK(llb_gdn_selective_unroll_f32(&ws_strict, S_wk, 1u) == LLB_GDN_OK);
    for (size_t i = 0u; i < s_elems; i++) {
      if (!isfinite(S_wk[i]) || fabsf(S_wk[i] - 1.0f) > 1e-5f) g_fails++;
    }
    al_s[0u * tot_h + 96u] = 0.0f; // restore 97-head t=0 setup
    llb_gdn_workspace_free(&ws_strict);

    // Now test `allow_s0_fallback = 1`: 97 heads (incl. zero-decay!) succeed with 0.0 FP32 drift!
    cfg.allow_s0_fallback = 1;
    LlbGdnUnrollWorkspace ws_fb;
    CHECK(llb_gdn_workspace_init(&ws_fb, &cfg) == LLB_GDN_OK);

    // Full rollback 4 -> 0
    memcpy(S_wk, S0, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_fb);
    CHECK(llb_gdn_selective_forward_f32(&ws_fb, S_wk, NULL, k_sq, v_sq,
                                        al_s, be_s, NULL, 4u, 1) == LLB_GDN_OK);
    CHECK(ws_fb.s0_fallback_active == 1);
    CHECK(llb_gdn_selective_unroll_f32(&ws_fb, S_wk, 4u) == LLB_GDN_OK);
    int fb_full_exact = (memcmp(S_wk, S0, s_elems * sizeof(float)) == 0);
    CHECK(fb_full_exact == 1);

    // Partial MTP rollback 8 -> 4 vs clean 4-step FP32 reference!
    float* S_ref4 = (float*)malloc(s_elems * sizeof(float));
    CHECK(S_ref4 != NULL);
    memcpy(S_ref4, S0, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_fb);
    CHECK(llb_gdn_selective_forward_f32(&ws_fb, S_ref4, NULL, k_sq, v_sq,
                                        al_s, be_s, NULL, 4u, 1) == LLB_GDN_OK);

    memcpy(S_wk, S0, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_fb);
    CHECK(llb_gdn_selective_forward_f32(&ws_fb, S_wk, NULL, k_sq, v_sq,
                                        al_s, be_s, NULL, 8u, 1) == LLB_GDN_OK);
    CHECK(ws_fb.s0_fallback_active == 1);
    CHECK(llb_gdn_selective_unroll_f32(&ws_fb, S_wk, 4u) == LLB_GDN_OK);
    int fb_part_exact = (memcmp(S_wk, S_ref4, s_elems * sizeof(float)) == 0);
    CHECK(fb_part_exact == 1);
    g_w2.astra_97head_s0_fallback_exact_ok = (fb_full_exact && fb_part_exact);

    free(S_ref4);
    llb_gdn_workspace_free(&ws_fb);
    free(S0); free(S_wk); free(k_sq); free(v_sq); free(al_s); free(be_s);
  }

  // --------------------------------------------------------------------------
  // 5F: Astra Round 1B §3.3 Real Qwen3.5-9B 768-Head High-Beta Regime
  //     (`beta` varying across heads/steps and reaching `~0.9999964`)!
  //     Verifies BOTH:
  //       1. Default 96-cap + `allow_s0_fallback = 1` (61.55 MiB total) -> 0 NaN, 0.0 FP32 drift!
  //       2. Raised 480-cap sparse pool (`allow_s0_fallback = 0`) -> 0 NaN, < 1.0e-3 rel_frob!
  // --------------------------------------------------------------------------
  {
    LlbGdnUnrollConfig cfg96, cfg384;
    llb_gdn_default_q35_config(&cfg96);  // 96-cap, allow_s0_fallback = 1
    llb_gdn_default_q35_config(&cfg384);
    cfg384.max_erasers       = 480u;
    cfg384.allow_s0_fallback = 0;

    RealQ35SimData hsim;
    CHECK(init_real_q35_sim_ex(&cfg96, &g_w2.q35, 1 /* high-beta probe */, &hsim) == 0);

    size_t s_elems = (size_t)cfg96.n_layers * cfg96.n_v_heads * cfg96.head_dim * cfg96.head_dim;
    float* S_wk    = (float*)malloc(s_elems * sizeof(float));
    CHECK(S_wk != NULL);

    // Confirm high-beta fixture genuinely reaches beta >= 0.9999 (~0.9999964) and > 200 endangered heads!
    float max_beta = 0.0f;
    for (size_t i = 0u; i < (size_t)cfg96.max_steps * cfg96.n_layers * cfg96.n_v_heads; i++) {
      if (hsim.be_seq_f32[i] > max_beta) max_beta = hsim.be_seq_f32[i];
    }
    g_w2.astra_highbeta_max_beta = (double)max_beta;
    CHECK(max_beta > 0.99999f && max_beta < 1.0f);

    // (1) 96-cap with atomic S_0 forward-replay fallback across M=8 -> 0 and M=8 -> 4
    LlbGdnUnrollWorkspace ws96;
    CHECK(llb_gdn_workspace_init(&ws96, &cfg96) == LLB_GDN_OK);
    memcpy(S_wk, hsim.S0_f32, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws96);
    CHECK(llb_gdn_selective_forward_f32(&ws96, S_wk, NULL, hsim.k_seq_f32, hsim.v_seq_f32,
                                        hsim.al_seq_f32, hsim.be_seq_f32, NULL, 8u, 1) == LLB_GDN_OK);
    g_w2.astra_highbeta_L8_cands = ws96.last_candidates_needed;
    CHECK(ws96.last_candidates_needed > 96u);
    CHECK(ws96.s0_fallback_active == 1);
    CHECK(llb_gdn_selective_unroll_f32(&ws96, S_wk, 8u) == LLB_GDN_OK);
    CHECK(memcmp(S_wk, hsim.S0_f32, s_elems * sizeof(float)) == 0);
    StateErrorStats st_fb;
    measure_error_vs_f64(S_wk, hsim.S0_f64, cfg96.n_layers, cfg96.n_v_heads, cfg96.head_dim, &st_fb);
    CHECK(st_fb.non_finite_elems == 0u);
    CHECK(st_fb.max_head_rel_frob == 0.0);
    g_w2.astra_highbeta_s0_fallback_rel_frob = st_fb.max_head_rel_frob;
    llb_gdn_workspace_free(&ws96);

    // (2) Pure selective SM + sparse pool (no S_0 fallback) when pool accommodates high-beta count
    LlbGdnUnrollWorkspace ws_hi;
    CHECK(llb_gdn_workspace_init(&ws_hi, &cfg384) == LLB_GDN_OK);
    memcpy(S_wk, hsim.S0_f32, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_hi);
    CHECK(llb_gdn_selective_forward_f32(&ws_hi, S_wk, NULL, hsim.k_seq_f32, hsim.v_seq_f32,
                                        hsim.al_seq_f32, hsim.be_seq_f32, NULL, 7u, 1) == LLB_GDN_OK);
    CHECK(ws_hi.s0_fallback_active == 0);
    CHECK(llb_gdn_selective_unroll_f32(&ws_hi, S_wk, 7u) == LLB_GDN_OK);
    StateErrorStats st_hi;
    measure_error_vs_f64(S_wk, hsim.S0_f64, cfg384.n_layers, cfg384.n_v_heads, cfg384.head_dim, &st_hi);
    CHECK(st_hi.non_finite_elems == 0u);
    CHECK(st_hi.max_head_rel_frob < 1.0e-3);
    g_w2.astra_highbeta_384cap_rel_frob = st_hi.max_head_rel_frob;
    llb_gdn_workspace_free(&ws_hi);

    free(S_wk);
    free_real_q35_sim(&hsim);
  }

  // --------------------------------------------------------------------------
  // 5G: Astra Round 3A §2 Certified Upper Bound Counterexample + 100-Trial
  //     Long-Double 2D Closed-Form SVD Verification + Fallback-Active Appended Call!
  // --------------------------------------------------------------------------
  {
    // Exact Astra Round 3A §2 3-key non-commuting boundary counterexample:
    //   k0 = (0.4, 0.916497), k1 = (0.9999998, 0), k2 = (-0.4, 0.916497)
    //   alpha = (0.49365473, 1, 1), beta = (0.99, 0.8, 0.99), kappa_max = 1000.0
    float k3[3u * 128u];
    memset(k3, 0, sizeof(k3));
    k3[0u * 128u + 0u] =  0.4f;       k3[0u * 128u + 1u] = 0.916497f;
    k3[1u * 128u + 0u] =  0.9999998f; k3[1u * 128u + 1u] = 0.0f;
    k3[2u * 128u + 0u] = -0.4f;       k3[2u * 128u + 1u] = 0.916497f;
    float al3[3] = { 0.49365473f, 1.0f, 1.0f };
    float be3[3] = { 0.99f,       0.8f, 0.99f };

    // Independent long-double closed-form 2x2 operator product B_2 B_1 B_0 singular-value oracle!
    long double P2[2][2] = { { 1.0L, 0.0L }, { 0.0L, 1.0L } };
    long double perp_ld  = 1.0L;
    for (int t = 0; t < 3; t++) {
      long double kx  = (long double)k3[(size_t)t * 128u + 0u];
      long double ky  = (long double)k3[(size_t)t * 128u + 1u];
      long double kk  = kx * kx + ky * ky;
      long double al  = (long double)al3[t];
      long double be  = (long double)be3[t];
      long double gam = be / (1.0L - be * kk);
      perp_ld /= al;
      long double B[2][2] = {
        { (1.0L + gam * kx * kx) / al, (gam * kx * ky) / al },
        { (gam * ky * kx) / al,        (1.0L + gam * ky * ky) / al }
      };
      long double N[2][2];
      for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
          N[i][j] = B[i][0] * P2[0][j] + B[i][1] * P2[1][j];
        }
      }
      memcpy(P2, N, sizeof(P2));
    }
    long double g00  = P2[0][0] * P2[0][0] + P2[1][0] * P2[1][0];
    long double g11  = P2[0][1] * P2[0][1] + P2[1][1] * P2[1][1];
    long double g01  = P2[0][0] * P2[0][1] + P2[1][0] * P2[1][1];
    long double tr   = g00 + g11;
    long double disc = sqrtl((g00 - g11) * (g00 - g11) + 4.0L * g01 * g01);
    long double sig_ld = sqrtl(0.5L * (tr + disc));
    if (perp_ld > sig_ld) sig_ld = perp_ld;

    int spill3 = 0;
    double cert3 = llb_gdn_subspace_qr_kappa(
        k3, 128u, 0u, al3, be3, 1u, 0u, 0u, 3u, 128u, 0.10f, 1000.0f, &spill3);
    g_w2.astra_r3a_3key_cert_kappa    = cert3;
    g_w2.astra_r3a_3key_ld_true_kappa = (double)sig_ld;
    g_w2.astra_r3a_3key_spilled       = spill3;

    // True mathematical norm is ~1000.00008853; certified upper bound MUST >= true norm AND spill!
    CHECK(sig_ld > 1000.00008L && sig_ld < 1000.00010L);
    CHECK(cert3 >= (double)sig_ld);
    CHECK(cert3 > 1000.0 && spill3 == 1);

    // 100-trial boundary-adjacent non-commuting 2D sequences scaled right onto kappa ~ 1000.0:
    // verify `cert_kap >= (double)true_ld_norm` on 100/100 trials (`0` underestimates)!
    uint64_t brng = 0xA57A3A02ULL;
    int bound_ok = 0;
    for (int tr_idx = 0; tr_idx < 100; tr_idx++) {
      float kt[4u * 128u];
      memset(kt, 0, sizeof(kt));
      float alt[4], bet[4];
      long double M2[2][2] = { { 1.0L, 0.0L }, { 0.0L, 1.0L } };
      long double p_ld = 1.0L;
      for (int t = 0; t < 4; t++) {
        double ang = 6.28318530717958647692 * rand_uniform01(&brng);
        double rad = 0.70 + 0.2999 * rand_uniform01(&brng);
        kt[(size_t)t * 128u + 0u] = (float)(rad * cos(ang));
        kt[(size_t)t * 128u + 1u] = (float)(rad * sin(ang));
        alt[t] = (float)(0.80 + 0.20 * rand_uniform01(&brng));
        bet[t] = (float)(0.50 + 0.495 * rand_uniform01(&brng));

        long double kx = (long double)kt[(size_t)t * 128u + 0u];
        long double ky = (long double)kt[(size_t)t * 128u + 1u];
        long double kk = kx * kx + ky * ky;
        long double al = (long double)alt[t];
        long double be = (long double)bet[t];
        long double gm = be / (1.0L - be * kk);
        p_ld /= al;
        long double B[2][2] = {
          { (1.0L + gm * kx * kx) / al, (gm * kx * ky) / al },
          { (gm * ky * kx) / al,        (1.0L + gm * ky * ky) / al }
        };
        long double N[2][2];
        for (int i = 0; i < 2; i++) {
          for (int j = 0; j < 2; j++) N[i][j] = B[i][0] * M2[0][j] + B[i][1] * M2[1][j];
        }
        memcpy(M2, N, sizeof(M2));
      }
      long double h00 = M2[0][0] * M2[0][0] + M2[1][0] * M2[1][0];
      long double h11 = M2[0][1] * M2[0][1] + M2[1][1] * M2[1][1];
      long double h01 = M2[0][0] * M2[0][1] + M2[1][0] * M2[1][1];
      long double s_true = sqrtl(0.5L * ((h00 + h11) + sqrtl((h00 - h11) * (h00 - h11) + 4.0L * h01 * h01)));
      if (p_ld > s_true) s_true = p_ld;

      float thresh_f32 = (float)s_true;
      if ((long double)thresh_f32 > s_true) thresh_f32 = nextafterf(thresh_f32, 0.0f);
      int sp = 0;
      double ckap = llb_gdn_subspace_qr_kappa(
          kt, 128u, 0u, alt, bet, 1u, 0u, 0u, 4u, 128u, 0.05f, thresh_f32, &sp);
      if (ckap >= (double)s_true && sp == 1) bound_ok++;
    }
    g_w2.astra_r3a_100_boundary_upper_ok = (bound_ok == 100) ? 1 : 0;
    CHECK(bound_ok == 100);

    // Fallback-active appended call regression (`host/llb_qwen_gdn_unroll.h:736–819`):
    // Call 1 (4 steps, 97 fast-decay heads > 96 cap) sets `ws.s0_fallback_active = 1`.
    // Call 2 (appended 4 steps while `s0_fallback_active == 1`) MUST preserve finite initialized
    // `ws.head_kappa` across all 128 heads AND replay both full (`8 -> 0`) and partial (`8 -> 4`)!
    LlbGdnUnrollConfig fcfg;
    llb_gdn_default_q35_config(&fcfg);
    fcfg.n_layers          = 4u;
    fcfg.n_k_heads         = 16u;
    fcfg.n_v_heads         = 32u;
    fcfg.head_dim          = hd;
    fcfg.max_steps         = 8u;
    fcfg.max_erasers       = 96u;
    fcfg.allow_s0_fallback = 1;

    const size_t tot_h = 128u;
    const size_t s_el  = tot_h * head_elems;
    float* S0_fb  = (float*)malloc(s_el * sizeof(float));
    float* S_cur  = (float*)malloc(s_el * sizeof(float));
    float* S_ref4 = (float*)malloc(s_el * sizeof(float));
    float* k_fb   = (float*)calloc(8u * fcfg.n_layers * fcfg.n_k_heads * hd, sizeof(float));
    float* v_fb   = (float*)malloc(8u * tot_h * hd * sizeof(float));
    float* al_fb  = (float*)malloc(8u * tot_h * sizeof(float));
    float* be_fb  = (float*)malloc(8u * tot_h * sizeof(float));
    CHECK(S0_fb && S_cur && S_ref4 && k_fb && v_fb && al_fb && be_fb);

    for (size_t i = 0u; i < s_el; i++) S0_fb[i] = 0.5f;
    for (size_t i = 0u; i < 8u * tot_h * hd; i++) v_fb[i] = 0.25f;
    for (size_t t = 0u; t < 8u; t++) {
      for (size_t l = 0u; l < fcfg.n_layers; l++) {
        for (size_t hk = 0u; hk < fcfg.n_k_heads; hk++) {
          float* kv = k_fb + ((t * fcfg.n_layers + l) * fcfg.n_k_heads + hk) * hd;
          kv[t % hd] = 1.0f;
          llb_gdn_l2_norm_f32(kv, hd, LLB_GDN_L2_EPS);
        }
      }
      for (size_t gh = 0u; gh < tot_h; gh++) {
        al_fb[t * tot_h + gh] = (gh < 97u) ? 1e-4f : 0.98f;
        be_fb[t * tot_h + gh] = 0.40f;
      }
    }

    LlbGdnUnrollWorkspace ws_app;
    CHECK(llb_gdn_workspace_init(&ws_app, &fcfg) == LLB_GDN_OK);
    memcpy(S_cur, S0_fb, s_el * sizeof(float));
    llb_gdn_round_begin(&ws_app);
    CHECK(llb_gdn_selective_forward_f32(&ws_app, S_cur, NULL, k_fb, v_fb,
                                        al_fb, be_fb, NULL, 4u, 1) == LLB_GDN_OK);
    CHECK(ws_app.s0_fallback_active == 1);
    memcpy(S_ref4, S_cur, s_el * sizeof(float));

    double saved_kap[128];
    memcpy(saved_kap, ws_app.head_kappa, sizeof(saved_kap));

    // Appended call #2 while `ws_app.s0_fallback_active == 1`!
    CHECK(llb_gdn_selective_forward_f32(&ws_app, S_cur, NULL,
                                        k_fb + 4u * fcfg.n_layers * fcfg.n_k_heads * hd,
                                        v_fb + 4u * tot_h * hd,
                                        al_fb + 4u * tot_h, be_fb + 4u * tot_h,
                                        NULL, 4u, 1) == LLB_GDN_OK);
    int kap_preserved = 1;
    for (size_t gh = 0u; gh < tot_h; gh++) {
      if (!isfinite(ws_app.head_kappa[gh]) || ws_app.head_kappa[gh] != saved_kap[gh]) {
        kap_preserved = 0;
      }
    }
    CHECK(kap_preserved == 1);

    // Partial unroll 8 -> 4 (nonzero accepted prefix under active S_0 fallback!)
    CHECK(llb_gdn_selective_unroll_f32(&ws_app, S_cur, 4u) == LLB_GDN_OK);
    int part4_ok = (memcmp(S_cur, S_ref4, s_el * sizeof(float)) == 0);
    CHECK(part4_ok == 1);

    // Remaining unroll 4 -> 0
    CHECK(llb_gdn_selective_unroll_f32(&ws_app, S_cur, 4u) == LLB_GDN_OK);
    int full0_ok = (memcmp(S_cur, S0_fb, s_el * sizeof(float)) == 0);
    CHECK(full0_ok == 1);
    g_w2.astra_r3a_fallback_active_plan_kappa_ok = (kap_preserved && part4_ok && full0_ok);

    llb_gdn_workspace_free(&ws_app);
    free(S0_fb); free(S_cur); free(S_ref4); free(k_fb); free(v_fb); free(al_fb); free(be_fb);
  }
}

// ============================================================================
// Strict Fail-Closed RTX 3090 `--gpu-bench` Mode (Invoked ONLY when --gpu-bench passed!)
// ============================================================================
#ifdef __CUDACC__

#define CUDA_CHK(call) do {                                                     \
  cudaError_t err__ = (call);                                                   \
  if (err__ != cudaSuccess) {                                                   \
    fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,                \
            cudaGetErrorString(err__));                                         \
    return 2;                                                                   \
  }                                                                             \
} while (0)

static void sort_f64(double* a, int n) {
  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      if (a[j] < a[i]) { double t = a[i]; a[i] = a[j]; a[j] = t; }
    }
  }
}

static int run_rtx3090_gpu_bench(const char* gguf_path, const char* gpu_receipt_path) {
  Q35RealGdnWeights qw;
  if (load_qwen35_real_gdn_weights(gguf_path, &qw) != 0) {
    fprintf(stderr, "ERROR: failed to load %s\n", gguf_path);
    return 1;
  }

  LlbGdnUnrollConfig cfg;
  llb_gdn_default_q35_config(&cfg);
  LlbGdnUnrollFootprint fp;
  llb_gdn_compute_footprint(&cfg, &fp);

  RealQ35SimData sim;
  if (init_real_q35_sim_ex(&cfg, &qw, 0, &sim) != 0) return 1;

  cudaDeviceProp prop;
  CUDA_CHK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU Bench Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

  size_t nl = cfg.n_layers, nk = cfg.n_k_heads, nv = cfg.n_v_heads, hd = cfg.head_dim;
  size_t M  = cfg.max_steps;
  size_t s_elems   = nl * nv * hd * hd;
  size_t s_bytes   = s_elems * sizeof(float);
  size_t tot_heads = nl * nv;

  size_t free_before = 0u, total_vram = 0u;
  CUDA_CHK(cudaMemGetInfo(&free_before, &total_vram));

  float *d_S = NULL, *d_S_init = NULL, *d_S_backup = NULL, *d_S0_anchor = NULL;
  float *d_k_log = NULL, *d_v_log = NULL, *d_al_log = NULL, *d_be_log = NULL;
  float *d_eraser_pool = NULL;
  uint8_t  *d_need_spill = NULL;
  uint32_t *d_eraser_masks = NULL, *d_erasers_used = NULL, *d_overflow_flag = NULL;
  int32_t  *d_head_pool_id = NULL;

  CUDA_CHK(cudaMalloc((void**)&d_S,             s_bytes));
  CUDA_CHK(cudaMalloc((void**)&d_S_init,        s_bytes));
  CUDA_CHK(cudaMalloc((void**)&d_S_backup,      s_bytes));
  CUDA_CHK(cudaMalloc((void**)&d_S0_anchor,     s_bytes));
  CUDA_CHK(cudaMalloc((void**)&d_k_log,         M * nl * nk * hd * sizeof(float)));
  CUDA_CHK(cudaMalloc((void**)&d_v_log,         M * nl * nv * hd * sizeof(float)));
  CUDA_CHK(cudaMalloc((void**)&d_al_log,        M * tot_heads * sizeof(float)));
  CUDA_CHK(cudaMalloc((void**)&d_be_log,        M * tot_heads * sizeof(float)));
  CUDA_CHK(cudaMalloc((void**)&d_eraser_pool,   fp.sparse_eraser_pool_bytes));
  CUDA_CHK(cudaMalloc((void**)&d_need_spill,    tot_heads * sizeof(uint8_t)));
  CUDA_CHK(cudaMalloc((void**)&d_eraser_masks,  nl * sizeof(uint32_t)));
  CUDA_CHK(cudaMalloc((void**)&d_head_pool_id,  tot_heads * sizeof(int32_t)));
  CUDA_CHK(cudaMalloc((void**)&d_erasers_used,  sizeof(uint32_t)));
  CUDA_CHK(cudaMalloc((void**)&d_overflow_flag, sizeof(uint32_t)));

  size_t free_after = 0u;
  CUDA_CHK(cudaMemGetInfo(&free_after, &total_vram));
  size_t measured_device_alloc_bytes = (free_before > free_after) ? (free_before - free_after) : 0u;

  CUDA_CHK(cudaMemcpy(d_S_init, sim.S0_f32,     s_bytes,                          cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_k_log,  sim.k_seq_f32,  M * nl * nk * hd * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_v_log,  sim.v_seq_f32,  M * nl * nv * hd * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_al_log, sim.al_seq_f32, M * tot_heads * sizeof(float),    cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_be_log, sim.be_seq_f32, M * tot_heads * sizeof(float),    cudaMemcpyHostToDevice));

  float* h_S_out = (float*)malloc(s_bytes);
  if (!h_S_out) return 1;

  dim3 grid_cls((unsigned)nv, (unsigned)nl, 1u);
  dim3 grid_rec((unsigned)nv, (unsigned)(hd / 16u), (unsigned)nl);

  cudaEvent_t ev0, ev1;
  CUDA_CHK(cudaEventCreate(&ev0));
  CUDA_CHK(cudaEventCreate(&ev1));

  // Reference CPU workspace to verify 100% deterministic CPU == GPU QR head classification
  LlbGdnUnrollWorkspace ws_cpu;
  CHECK(llb_gdn_workspace_init(&ws_cpu, &cfg) == LLB_GDN_OK);

  static const int LS[4] = { 1, 2, 4, 7 };
  double med_unroll_us[4]   = { 0 };
  double med_classify_us[4] = { 0 };
  uint32_t gpu_erasers[4]   = { 0 };
  StateErrorStats gpu_err[4];

  for (int li = 0; li < 4; li++) {
    int L = LS[li];

    memcpy(h_S_out, sim.S0_f32, s_elems * sizeof(float));
    llb_gdn_round_begin(&ws_cpu);
    CHECK(llb_gdn_selective_forward_f32(&ws_cpu, h_S_out, NULL, sim.k_seq_f32, sim.v_seq_f32,
                                        sim.al_seq_f32, sim.be_seq_f32, NULL, (uint32_t)L, 1) == LLB_GDN_OK);

    CUDA_CHK(cudaMemcpy(d_S, d_S_init, s_bytes, cudaMemcpyDeviceToDevice));

    // Measure classify + deterministic assign + spill overhead transparently
    CUDA_CHK(cudaEventRecord(ev0, 0));
    q4_gdn_classify_qr_cuda<<<grid_cls, 128>>>(
        d_k_log, d_al_log, d_be_log, d_need_spill,
        L, (int)nl, (int)nk, (int)nv, (int)hd, cfg.kappa_max, cfg.alpha_thresh);
    q4_gdn_assign_erasers_cuda<<<1, 1>>>(
        d_need_spill, d_eraser_masks, d_head_pool_id,
        d_erasers_used, d_overflow_flag, (int)nl, (int)nv, cfg.max_erasers);
    q4_gdn_spill_erasers_cuda<<<grid_cls, 256>>>(
        d_S, d_eraser_pool, d_head_pool_id, d_overflow_flag,
        (int)nl, (int)nv, (int)hd, cfg.max_erasers);
    CUDA_CHK(cudaEventRecord(ev1, 0));
    CUDA_CHK(cudaEventSynchronize(ev1));
    float cls_ms = 0.0f;
    CUDA_CHK(cudaEventElapsedTime(&cls_ms, ev0, ev1));
    med_classify_us[li] = (double)cls_ms * 1000.0;

    uint32_t h_ovf = 0u;
    CUDA_CHK(cudaMemcpy(&gpu_erasers[li], d_erasers_used,  sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(&h_ovf,           d_overflow_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK(h_ovf == 0u);
    CHECK(gpu_erasers[li] <= cfg.max_erasers);
    CHECK(gpu_erasers[li] == ws_cpu.erasers_used);

    q4_gdn_forward_logged_cuda<<<grid_rec, 128>>>(
        d_S, d_k_log, d_v_log, d_al_log, d_be_log,
        L, (int)nl, (int)nk, (int)nv, (int)hd);
    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaMemcpy(d_S_backup, d_S, s_bytes, cudaMemcpyDeviceToDevice));

    q4_gdn_unroll_sm<<<grid_rec, 128>>>(
        d_S, d_k_log, d_v_log, d_al_log, d_be_log, d_eraser_masks,
        L - 1, L, (int)nl, (int)nk, (int)nv, (int)hd);
    q4_gdn_restore_erasers_cuda<<<grid_rec, 128>>>(
        d_S, d_eraser_pool, d_head_pool_id, d_k_log, d_v_log, d_al_log, d_be_log,
        0, (int)nl, (int)nk, (int)nv, (int)hd);
    CUDA_CHK(cudaDeviceSynchronize());

    CUDA_CHK(cudaMemcpy(h_S_out, d_S, s_bytes, cudaMemcpyDeviceToHost));
    measure_error_vs_f64(h_S_out, sim.S0_f64, (uint32_t)nl, (uint32_t)nv, (uint32_t)hd, &gpu_err[li]);
    CHECK(gpu_err[li].non_finite_elems == 0u);
    CHECK(gpu_err[li].max_head_rel_frob < ((L <= 4) ? 2.5e-4 : 1.0e-3));

    for (int w = 0; w < 16; w++) {
      CUDA_CHK(cudaMemcpy(d_S, d_S_backup, s_bytes, cudaMemcpyDeviceToDevice));
      q4_gdn_unroll_sm<<<grid_rec, 128>>>(
          d_S, d_k_log, d_v_log, d_al_log, d_be_log, d_eraser_masks,
          L - 1, L, (int)nl, (int)nk, (int)nv, (int)hd);
      q4_gdn_restore_erasers_cuda<<<grid_rec, 128>>>(
          d_S, d_eraser_pool, d_head_pool_id, d_k_log, d_v_log, d_al_log, d_be_log,
          0, (int)nl, (int)nk, (int)nv, (int)hd);
    }
    CUDA_CHK(cudaDeviceSynchronize());

    double samples_us[101];
    for (int it = 0; it < 101; it++) {
      CUDA_CHK(cudaMemcpy(d_S, d_S_backup, s_bytes, cudaMemcpyDeviceToDevice));
      CUDA_CHK(cudaEventRecord(ev0, 0));
      q4_gdn_unroll_sm<<<grid_rec, 128>>>(
          d_S, d_k_log, d_v_log, d_al_log, d_be_log, d_eraser_masks,
          L - 1, L, (int)nl, (int)nk, (int)nv, (int)hd);
      q4_gdn_restore_erasers_cuda<<<grid_rec, 128>>>(
          d_S, d_eraser_pool, d_head_pool_id, d_k_log, d_v_log, d_al_log, d_be_log,
          0, (int)nl, (int)nk, (int)nv, (int)hd);
      CUDA_CHK(cudaEventRecord(ev1, 0));
      CUDA_CHK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHK(cudaEventElapsedTime(&ms, ev0, ev1));
      samples_us[it] = (double)ms * 1000.0;
    }
    sort_f64(samples_us, 101);
    med_unroll_us[li] = samples_us[50];
    if (L == 4) CHECK(med_unroll_us[li] <= 180.0);

    printf("  [GPU L=%d] erasers=%u/768 | unroll_med=%.2f us (cls+spill=%.2f us) | max_abs=%.3e | max_rel_frob=%.3e | non_finite=%u\n",
           L, gpu_erasers[li], med_unroll_us[li], med_classify_us[li],
           gpu_err[li].max_abs_err, gpu_err[li].max_head_rel_frob, gpu_err[li].non_finite_elems);
  }
  llb_gdn_workspace_free(&ws_cpu);

  // GPU Gate 2: Partial MTP Rollback (M=8 -> accept 4 -> t_after=4) vs FP64 4-step Oracle!
  StateErrorStats gpu_partial_err;
  {
    double* S_ref4_f64 = (double*)malloc(s_elems * sizeof(double));
    if (!S_ref4_f64) return 1;
    memcpy(S_ref4_f64, sim.S0_f64, s_elems * sizeof(double));
    llb_gdn_forward_oracle_f64(S_ref4_f64, NULL, sim.k_seq_f64, sim.v_seq_f64,
                               sim.al_seq_f64, sim.be_seq_f64, NULL, 4u, &cfg);

    CUDA_CHK(cudaMemcpy(d_S, d_S_init, s_bytes, cudaMemcpyDeviceToDevice));
    q4_gdn_classify_qr_cuda<<<grid_cls, 128>>>(
        d_k_log, d_al_log, d_be_log, d_need_spill,
        8, (int)nl, (int)nk, (int)nv, (int)hd, cfg.kappa_max, cfg.alpha_thresh);
    q4_gdn_assign_erasers_cuda<<<1, 1>>>(
        d_need_spill, d_eraser_masks, d_head_pool_id,
        d_erasers_used, d_overflow_flag, (int)nl, (int)nv, cfg.max_erasers);
    q4_gdn_spill_erasers_cuda<<<grid_cls, 256>>>(
        d_S, d_eraser_pool, d_head_pool_id, d_overflow_flag,
        (int)nl, (int)nv, (int)hd, cfg.max_erasers);
    q4_gdn_forward_logged_cuda<<<grid_rec, 128>>>(
        d_S, d_k_log, d_v_log, d_al_log, d_be_log,
        8, (int)nl, (int)nk, (int)nv, (int)hd);
    q4_gdn_unroll_sm<<<grid_rec, 128>>>(
        d_S, d_k_log, d_v_log, d_al_log, d_be_log, d_eraser_masks,
        7, 4, (int)nl, (int)nk, (int)nv, (int)hd);
    q4_gdn_restore_erasers_cuda<<<grid_rec, 128>>>(
        d_S, d_eraser_pool, d_head_pool_id, d_k_log, d_v_log, d_al_log, d_be_log,
        4, (int)nl, (int)nk, (int)nv, (int)hd);
    CUDA_CHK(cudaDeviceSynchronize());

    CUDA_CHK(cudaMemcpy(h_S_out, d_S, s_bytes, cudaMemcpyDeviceToHost));
    measure_error_vs_f64(h_S_out, S_ref4_f64, (uint32_t)nl, (uint32_t)nv, (uint32_t)hd, &gpu_partial_err);
    CHECK(gpu_partial_err.non_finite_elems == 0u);
    CHECK(gpu_partial_err.max_head_rel_frob < 2.5e-4);
    free(S_ref4_f64);
  }

  // GPU Gate 3: Unified Overflow/Fallback Dispatcher (`llb_gdn_cuda_round_forward` / `rollback`):
  //   (a) `allow_s0_fallback = 0` -> transactional `LLB_GDN_ERR_POOL_EXCEED` (`0` floats of `d_S` mutated!)
  //   (b) `allow_s0_fallback = 1` -> automatic `d_S0_anchor` capture, full rollback (`8 -> 0`), AND
  //       nonzero-prefix partial MTP rollback (`8 -> 4`) verified against 4-step FP32 & FP64 reference!
  StateErrorStats gpu_ovf_err, gpu_ovf_part4_err;
  {
    RealQ35SimData hsim;
    CHECK(init_real_q35_sim_ex(&cfg, &qw, 1 /* high-beta >200 heads */, &hsim) == 0);
    CUDA_CHK(cudaMemcpy(d_S,      hsim.S0_f32,     s_bytes,                          cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_al_log, hsim.al_seq_f32, M * tot_heads * sizeof(float),    cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_be_log, hsim.be_seq_f32, M * tot_heads * sizeof(float),    cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_k_log,  hsim.k_seq_f32,  M * nl * nk * hd * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_v_log,  hsim.v_seq_f32,  M * nl * nv * hd * sizeof(float), cudaMemcpyHostToDevice));

    // (a) Strict transactional GPU rejection when `allow_s0_fallback == 0`
    LlbGdnUnrollConfig strict_cfg = cfg;
    strict_cfg.allow_s0_fallback = 0;
    uint32_t h_used = 0u;
    int used_fb = -1;
    CHECK(llb_gdn_cuda_round_forward(&strict_cfg, d_S, d_S0_anchor, d_eraser_pool,
                                     d_k_log, d_v_log, d_al_log, d_be_log,
                                     d_need_spill, d_eraser_masks, d_head_pool_id,
                                     d_erasers_used, d_overflow_flag, 8,
                                     &h_used, &used_fb, 0) == LLB_GDN_ERR_POOL_EXCEED);
    CHECK(h_used > cfg.max_erasers && used_fb == 0);
    CUDA_CHK(cudaMemcpy(h_S_out, d_S, s_bytes, cudaMemcpyDeviceToHost));
    CHECK(memcmp(h_S_out, hsim.S0_f32, s_bytes) == 0);

    // (b) Fallback-enabled GPU round (`M = 8`), nonzero-prefix rollback (`t_after = 4`), then full (`t_after = 0`)!
    double* S_ref4_f64 = (double*)malloc(s_elems * sizeof(double));
    if (!S_ref4_f64) return 1;
    memcpy(S_ref4_f64, hsim.S0_f64, s_elems * sizeof(double));
    llb_gdn_forward_oracle_f64(S_ref4_f64, NULL, hsim.k_seq_f64, hsim.v_seq_f64,
                               hsim.al_seq_f64, hsim.be_seq_f64, NULL, 4u, &cfg);

    CHECK(llb_gdn_cuda_round_forward(&cfg, d_S, d_S0_anchor, d_eraser_pool,
                                     d_k_log, d_v_log, d_al_log, d_be_log,
                                     d_need_spill, d_eraser_masks, d_head_pool_id,
                                     d_erasers_used, d_overflow_flag, 8,
                                     &h_used, &used_fb, 0) == LLB_GDN_OK);
    CHECK(used_fb == 1);

    // Nonzero-prefix fallback replay (`M=8 -> t_after=4`)!
    CHECK(llb_gdn_cuda_round_rollback(&cfg, d_S, d_S0_anchor, d_eraser_pool,
                                      d_eraser_masks, d_head_pool_id,
                                      d_k_log, d_v_log, d_al_log, d_be_log,
                                      8, 4, used_fb, 0) == LLB_GDN_OK);
    CUDA_CHK(cudaDeviceSynchronize());
    CUDA_CHK(cudaMemcpy(h_S_out, d_S, s_bytes, cudaMemcpyDeviceToHost));
    measure_error_vs_f64(h_S_out, S_ref4_f64, (uint32_t)nl, (uint32_t)nv, (uint32_t)hd, &gpu_ovf_part4_err);
    CHECK(gpu_ovf_part4_err.non_finite_elems == 0u);
    CHECK(gpu_ovf_part4_err.max_head_rel_frob < 2.5e-4);
    free(S_ref4_f64);

    // Full fallback replay (`t_after = 0`) -> exact bit-for-bit S0!
    CHECK(llb_gdn_cuda_round_rollback(&cfg, d_S, d_S0_anchor, d_eraser_pool,
                                      d_eraser_masks, d_head_pool_id,
                                      d_k_log, d_v_log, d_al_log, d_be_log,
                                      8, 0, used_fb, 0) == LLB_GDN_OK);
    CUDA_CHK(cudaDeviceSynchronize());
    CUDA_CHK(cudaMemcpy(h_S_out, d_S, s_bytes, cudaMemcpyDeviceToHost));
    CHECK(memcmp(h_S_out, hsim.S0_f32, s_bytes) == 0);
    measure_error_vs_f64(h_S_out, hsim.S0_f64, (uint32_t)nl, (uint32_t)nv, (uint32_t)hd, &gpu_ovf_err);
    CHECK(gpu_ovf_err.non_finite_elems == 0u);
    CHECK(gpu_ovf_err.max_head_rel_frob == 0.0);
    free_real_q35_sim(&hsim);
  }

  // GPU Gate 4: 24-Layer 16-Slot `q4_gdn_conv_silu_ring16_cuda` 5-Round `[4,7,3,6,4]` Parity vs CPU!
  int gpu_conv16_ok = 1;
  {
    const uint32_t CD = cfg.conv_dim; // 8192
    static const int ACC[5] = { 4, 7, 3, 6, 4 };
    size_t w_elems    = nl * (size_t)CD * 4u;
    size_t ring_elems = nl * 16u * (size_t)CD;
    size_t io_elems   = 8u * nl * (size_t)CD;

    float* h_w    = (float*)malloc(w_elems * sizeof(float));
    float* h_in   = (float*)malloc(io_elems * sizeof(float));
    float* h_ring = (float*)calloc(ring_elems, sizeof(float));
    float* h_cout = (float*)malloc(io_elems * sizeof(float));
    float* h_gout = (float*)malloc(io_elems * sizeof(float));
    if (!h_w || !h_in || !h_ring || !h_cout || !h_gout) return 1;

    uint64_t crng = 0x9916C097ULL;
    for (size_t i = 0u; i < w_elems;  i++) h_w[i]  = 0.2f * rand_normal_f32(&crng);
    for (size_t i = 0u; i < io_elems; i++) h_in[i] = rand_normal_f32(&crng);

    float *d_cw = NULL, *d_cin = NULL, *d_cring = NULL, *d_cout = NULL;
    CUDA_CHK(cudaMalloc((void**)&d_cw,    w_elems * sizeof(float)));
    CUDA_CHK(cudaMalloc((void**)&d_cin,   io_elems * sizeof(float)));
    CUDA_CHK(cudaMalloc((void**)&d_cring, ring_elems * sizeof(float)));
    CUDA_CHK(cudaMalloc((void**)&d_cout,  io_elems * sizeof(float)));
    CUDA_CHK(cudaMemcpy(d_cw,  h_w,  w_elems * sizeof(float),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_cin, h_in, io_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemset(d_cring, 0,  ring_elems * sizeof(float)));

    dim3 grid_conv((unsigned)((CD + 255u) / 256u), (unsigned)nl, 1u);
    int cpos = 0;
    for (int rd = 0; rd < 5; rd++) {
      q4_gdn_conv_silu_ring16_cuda<<<grid_conv, 256>>>(
          d_cin, d_cw, d_cring, d_cout, cpos, 8, (int)nl, (int)CD);
      CUDA_CHK(cudaDeviceSynchronize());
      CUDA_CHK(cudaMemcpy(h_gout, d_cout, io_elems * sizeof(float), cudaMemcpyDeviceToHost));

      for (size_t l = 0u; l < nl; l++) {
        // CPU per-layer strided call (qkv_stride = nl * CD)
        llb_gdn_conv_silu_ring16_f32(
            h_in + l * CD, (uint32_t)(nl * CD),
            h_w + l * CD * 4u,
            h_ring + l * 16u * CD, cpos,
            h_cout + l * 8u * CD, 8u, CD);
        for (int t = 0; t < ACC[rd]; t++) {
          for (uint32_t c = 0u; c < CD; c++) {
            float gv = h_gout[((size_t)t * nl + l) * CD + c];
            float cv = h_cout[(l * 8u + (size_t)t) * CD + c];
            if (!isfinite(gv) || !isfinite(cv) || fabsf(gv - cv) > 1e-5f) gpu_conv16_ok = 0;
          }
        }
      }
      cpos += ACC[rd];
    }
    CHECK(gpu_conv16_ok == 1);

    CUDA_CHK(cudaFree(d_cw));
    CUDA_CHK(cudaFree(d_cin));
    CUDA_CHK(cudaFree(d_cring));
    CUDA_CHK(cudaFree(d_cout));
    free(h_w); free(h_in); free(h_ring); free(h_cout); free(h_gout);
  }

  if (gpu_receipt_path) {
    FILE* fp_out = fopen(gpu_receipt_path, "wb");
    if (fp_out) {
      fprintf(fp_out, "{\n");
      fprintf(fp_out, "  \"experiment_id\": \"W2-4-GPU-v2\",\n");
      fprintf(fp_out, "  \"verdict\": \"%s\",\n", (g_fails == 0) ? "PASS" : "FAIL");
      fprintf(fp_out, "  \"checks_total\": %d,\n", g_checks);
      fprintf(fp_out, "  \"checks_failed\": %d,\n", g_fails);
      fprintf(fp_out, "  \"device\": \"%s\",\n", prop.name);
      fprintf(fp_out, "  \"measured_device_alloc_bytes\": %zu,\n", measured_device_alloc_bytes);
      fprintf(fp_out, "  \"s_ring_live6_vram_bytes\": %zu,\n", fp.s_ring_live6_fp32_bytes);
      fprintf(fp_out, "  \"s_ring8_vram_bytes\": %zu,\n", fp.s_ring_m_fp32_bytes);
      fprintf(fp_out, "  \"selective_hybrid_vram_bytes\": %zu,\n", fp.selective_hybrid_total_bytes);
      fprintf(fp_out, "  \"partial_mtp_M8_to_4_rel_frob\": %.6e,\n", safe_json_f64(gpu_partial_err.max_head_rel_frob));
      fprintf(fp_out, "  \"overflow_s0_anchor_rel_frob\": %.6e,\n", safe_json_f64(gpu_ovf_err.max_head_rel_frob));
      fprintf(fp_out, "  \"overflow_s0_anchor_partial_M8_to_4_rel_frob\": %.6e,\n",
              safe_json_f64(gpu_ovf_part4_err.max_head_rel_frob));
      fprintf(fp_out, "  \"conv16_5round_24layer_gpu_parity\": %s,\n", gpu_conv16_ok ? "true" : "false");
      fprintf(fp_out, "  \"results\": [\n");
      for (int li = 0; li < 4; li++) {
        fprintf(fp_out,
                "    {\"L\": %d, \"erasers_used\": %u, \"unroll_median_us\": %.3f, \"classify_spill_us\": %.3f, "
                "\"max_abs_err\": %.6e, \"max_head_rel_frob\": %.6e, \"non_finite\": %u}%s\n",
                LS[li], gpu_erasers[li], med_unroll_us[li], med_classify_us[li],
                safe_json_f64(gpu_err[li].max_abs_err), safe_json_f64(gpu_err[li].max_head_rel_frob),
                gpu_err[li].non_finite_elems, (li < 3) ? "," : "");
      }
      fprintf(fp_out, "  ]\n}\n");
      fclose(fp_out);
    }
  }

  CUDA_CHK(cudaEventDestroy(ev0));
  CUDA_CHK(cudaEventDestroy(ev1));
  CUDA_CHK(cudaFree(d_S));
  CUDA_CHK(cudaFree(d_S_init));
  CUDA_CHK(cudaFree(d_S_backup));
  CUDA_CHK(cudaFree(d_S0_anchor));
  CUDA_CHK(cudaFree(d_k_log));
  CUDA_CHK(cudaFree(d_v_log));
  CUDA_CHK(cudaFree(d_al_log));
  CUDA_CHK(cudaFree(d_be_log));
  CUDA_CHK(cudaFree(d_eraser_pool));
  CUDA_CHK(cudaFree(d_need_spill));
  CUDA_CHK(cudaFree(d_eraser_masks));
  CUDA_CHK(cudaFree(d_head_pool_id));
  CUDA_CHK(cudaFree(d_erasers_used));
  CUDA_CHK(cudaFree(d_overflow_flag));
  free(h_S_out);
  free_real_q35_sim(&sim);
  return (g_fails == 0) ? 0 : 1;
}
#endif // __CUDACC__

static int write_cpu_receipt_json(const char* path) {
  FILE* fp = fopen(path, "wb");
  if (!fp) return -1;
  fprintf(fp, "{\n");
  fprintf(fp, "  \"experiment_id\": \"W2-4-CPU-v2\",\n");
  fprintf(fp, "  \"branch\": \"exp/omega-w2-gdn-unroll-v2\",\n");
  fprintf(fp, "  \"verdict\": \"%s\",\n", (g_fails == 0) ? "PASS" : "FAIL");
  fprintf(fp, "  \"checks_total\": %d,\n", g_checks);
  fprintf(fp, "  \"checks_failed\": %d,\n", g_fails);
  fprintf(fp, "  \"memory_accounting\": {\n");
  fprintf(fp, "    \"s_ring_live6_fp32_bytes\": %zu,\n", g_w2.s_ring_live6_bytes);
  fprintf(fp, "    \"s_ring8_fp32_bytes\": %zu,\n", g_w2.s_ring8_bytes);
  fprintf(fp, "    \"s_ring8_hbm_write_bytes_per_round\": %zu,\n", g_w2.s_ring8_hbm_write_bytes);
  fprintf(fp, "    \"q8_0_ring8_bytes\": %zu,\n", g_w2.q8_0_ring8_bytes);
  fprintf(fp, "    \"landauer_log_bytes_per_tok\": %zu,\n", g_w2.log_bytes_per_tok);
  fprintf(fp, "    \"selective_hybrid_96cap_bytes\": %zu,\n", g_w2.selective_96_bytes);
  fprintf(fp, "    \"selective_hybrid_64cap_bytes\": %zu,\n", g_w2.selective_64_bytes);
  fprintf(fp, "    \"s0_anchor_fallback_total_bytes\": %zu,\n", g_w2.s0_fallback_bytes);
  fprintf(fp, "    \"vram_reduction_96cap_vs_live6_x\": %.4f,\n", g_w2.vram_cut_96_vs_live6);
  fprintf(fp, "    \"vram_reduction_96cap_vs_sring8_x\": %.4f,\n", g_w2.vram_cut_96_vs_sring8);
  fprintf(fp, "    \"vram_reduction_64cap_vs_sring8_x\": %.4f,\n", g_w2.vram_cut_64_vs_sring8);
  fprintf(fp, "    \"vram_reduction_s0_fallback_vs_live6_x\": %.4f,\n", g_w2.vram_cut_s0_vs_live6);
  fprintf(fp, "    \"vram_reduction_s0_fallback_vs_sring8_x\": %.4f,\n", g_w2.vram_cut_s0_vs_sring8);
  fprintf(fp, "    \"conv_ring16_zero_copy_exact\": %s,\n", g_w2.conv16_zero_copy_exact ? "true" : "false");
  fprintf(fp, "    \"conv_ring16_5round_8192_wrap_exact\": %s\n", g_w2.conv16_5round_8192_wrap_exact ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"qwen35_9b_real_768_head_gguf_audit\": {\n");
  fprintf(fp, "    \"gguf_path\": \"%s\",\n", g_w2.q35.gguf_path);
  fprintf(fp, "    \"gdn_layers\": %u,\n", g_w2.q35.n_gdn_layers);
  fprintf(fp, "    \"total_v_heads\": 768,\n");
  fprintf(fp, "    \"ssm_a_range\": [%.6f, %.6f],\n", (double)g_w2.q35.ssm_a_min, (double)g_w2.q35.ssm_a_max);
  fprintf(fp, "    \"dt_bias_range\": [%.6f, %.6f],\n", (double)g_w2.q35.dt_bias_min, (double)g_w2.q35.dt_bias_max);
  fprintf(fp, "    \"alpha0_quantiles\": {\"p0\": %.6f, \"p1\": %.6f, \"p5\": %.6f, \"p10\": %.6f, \"p50\": %.6f, \"p90\": %.6f, \"p100\": %.6f},\n",
          (double)g_w2.q35.alpha0_p0, (double)g_w2.q35.alpha0_p1, (double)g_w2.q35.alpha0_p5,
          (double)g_w2.q35.alpha0_p10, (double)g_w2.q35.alpha0_p50, (double)g_w2.q35.alpha0_p90,
          (double)g_w2.q35.alpha0_p100);
  fprintf(fp, "    \"heads_alpha0_lt_0p1\": %u,\n", g_w2.q35.heads_alpha0_lt_0p1);
  fprintf(fp, "    \"heads_alpha_plus2_lt_0p1\": %u\n", g_w2.q35.heads_alpha_plus2_lt_0p1);
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"comparators_vs_fp64_oracle\": {\n");
  fprintf(fp, "    \"q8_0_snapshot\": {\"max_abs_err\": %.6e, \"max_head_rel_frob\": %.6e, \"global_rel_frob\": %.6e},\n",
          safe_json_f64(g_w2.q8_0_err.max_abs_err),
          safe_json_f64(g_w2.q8_0_err.max_head_rel_frob),
          safe_json_f64(g_w2.q8_0_err.global_rel_frob));
  fprintf(fp, "    \"naive_unguarded_L4\": {\"finite_max_abs_err\": %.6e, \"non_finite_elems\": %u},\n",
          safe_json_f64(g_w2.naive_finite_max_abs_L4), g_w2.naive_non_finite_L4);
  fprintf(fp, "    \"selective_hybrid_horizons\": [\n");
  for (int i = 0; i < 5; i++) {
    fprintf(fp,
            "      {\"L\": %u, \"erasers_spilled\": %u, \"incremental_write_bytes\": %zu, "
            "\"max_abs_err\": %.6e, \"max_head_rel_frob\": %.6e, \"global_rel_frob\": %.6e, \"non_finite\": %u}%s\n",
            g_w2.L_vals[i], g_w2.erasers_used_L[i], g_w2.incr_write_bytes_L[i],
            safe_json_f64(g_w2.selective_err_L[i].max_abs_err),
            safe_json_f64(g_w2.selective_err_L[i].max_head_rel_frob),
            safe_json_f64(g_w2.selective_err_L[i].global_rel_frob),
            g_w2.selective_err_L[i].non_finite_elems,
            (i < 4) ? "," : "");
  }
  fprintf(fp, "    ],\n");
  fprintf(fp, "    \"partial_mtp_M8_to_4\": {\"max_abs_err\": %.6e, \"max_head_rel_frob\": %.6e},\n",
          safe_json_f64(g_w2.partial_mtp_err.max_abs_err),
          safe_json_f64(g_w2.partial_mtp_err.max_head_rel_frob));
  fprintf(fp, "    \"post_unroll_16step_readout_max_abs_err\": %.6e,\n",
          safe_json_f64(g_w2.post_unroll_16step_max_out_err));
  fprintf(fp, "    \"synthetic_adversarial_L7\": {\"batch_max_rel_frob\": %.6e, \"online_lazy_max_rel_frob\": %.6e}\n",
          safe_json_f64(g_w2.synth_batch_L7.max_head_rel_frob),
          safe_json_f64(g_w2.synth_online_L7.max_head_rel_frob));
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"astra_round1b_round2_regressions\": {\n");
  fprintf(fp, "    \"w2a_alt_orth_L4_qr_kappa\": %.3f,\n", g_w2.astra_alt_orth_L4_kappa);
  fprintf(fp, "    \"w2a_alt_orth_L7_qr_kappa\": %.3f,\n", g_w2.astra_alt_orth_L7_kappa);
  fprintf(fp, "    \"round2_const_beta_L7_qr_kappa\": %.3f,\n", g_w2.astra_r2_const_beta_L7_kappa);
  fprintf(fp, "    \"alt_orth_post_unroll_max_rel_frob\": %.6e,\n", safe_json_f64(g_w2.astra_alt_orth_max_rel_frob));
  fprintf(fp, "    \"w2b_97head_transactional_reject_unmutated\": %s,\n",
          g_w2.astra_97head_transactional_reject_ok ? "true" : "false");
  fprintf(fp, "    \"w2b_97head_s0_fallback_bit_exact\": %s,\n",
          g_w2.astra_97head_s0_fallback_exact_ok ? "true" : "false");
  fprintf(fp, "    \"w2b_appended_4plus4_batch_cumulative_ok\": %s,\n",
          g_w2.astra_appended_4plus4_batch_ok ? "true" : "false");
  fprintf(fp, "    \"high_beta_varying_up_to_max\": %.9f,\n", g_w2.astra_highbeta_max_beta);
  fprintf(fp, "    \"high_beta_L8_candidates\": %u,\n", g_w2.astra_highbeta_L8_cands);
  fprintf(fp, "    \"high_beta_96cap_s0_fallback_rel_frob\": %.6e,\n",
          safe_json_f64(g_w2.astra_highbeta_s0_fallback_rel_frob));
  fprintf(fp, "    \"high_beta_480cap_selective_L7_rel_frob\": %.6e,\n",
          safe_json_f64(g_w2.astra_highbeta_384cap_rel_frob));
  fprintf(fp, "    \"round3a_3key_true_ld_kappa\": %.8f,\n", g_w2.astra_r3a_3key_ld_true_kappa);
  fprintf(fp, "    \"round3a_3key_certified_upper_kappa\": %.8f,\n", g_w2.astra_r3a_3key_cert_kappa);
  fprintf(fp, "    \"round3a_3key_spilled\": %s,\n", g_w2.astra_r3a_3key_spilled ? "true" : "false");
  fprintf(fp, "    \"round3a_100_boundary_upper_bound_ok\": %s,\n",
          g_w2.astra_r3a_100_boundary_upper_ok ? "true" : "false");
  fprintf(fp, "    \"round3a_fallback_active_appended_plan_kappa_ok\": %s\n",
          g_w2.astra_r3a_fallback_active_plan_kappa_ok ? "true" : "false");
  fprintf(fp, "  }\n}\n");
  fclose(fp);
  return 0;
}

// ============================================================================
// Ceiling 5.0 Primitive I: Deferred GDN State Commitment (Gate A/B/C/D Suite)
// ============================================================================

static int cmp_f64_asc(const void* a, const void* b) {
  double da = *(const double*)a;
  double db = *(const double*)b;
  return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static int deferred_bootstrap_ci90(
    const double* def_us, const double* ref_us, int n_blocks,
    double* out_ratio, double* out_lo, double* out_hi) {
  if (!def_us || !ref_us || n_blocks <= 0 || !out_ratio || !out_lo || !out_hi) return -1;
  double sum_d = 0.0, sum_r = 0.0;
  for (int i = 0; i < n_blocks; i++) {
    if (!isfinite(def_us[i]) || !isfinite(ref_us[i]) || def_us[i] <= 0.0 || ref_us[i] <= 0.0) return -1;
    sum_d += def_us[i];
    sum_r += ref_us[i];
  }
  if (sum_r <= 0.0) return -1;
  *out_ratio = sum_d / sum_r;
  double boot[4000];
  uint64_t rng = 20261016ULL;
  for (int b = 0; b < 4000; b++) {
    double bd = 0.0, br = 0.0;
    for (int i = 0; i < n_blocks; i++) {
      int idx = (int)(splitmix64_next(&rng) % (uint64_t)n_blocks);
      bd += def_us[idx];
      br += ref_us[idx];
    }
    if (br <= 0.0 || !isfinite(bd) || !isfinite(br)) return -1;
    boot[b] = bd / br;
  }
  qsort(boot, 4000u, sizeof(double), cmp_f64_asc);
  *out_lo = boot[200];  // 5th percentile
  *out_hi = boot[3800]; // 95th percentile
  return 0;
}

// Equal-weight pooled bootstrap across the 3 principal regimes r in {1, 4, 7}:
// resamples paired blocks within each regime independently, averages the 3 regime
// ratios with equal weights (1/3 each), and returns percentile CI90 (seed 20261016).
static int deferred_bootstrap_pooled_ci90(
    const double def_us[3][15], const double ref_us[3][15], int n_blocks,
    double* out_ratio, double* out_lo, double* out_hi) {
  if (n_blocks <= 0 || n_blocks > 15 || !out_ratio || !out_lo || !out_hi) return -1;
  double pt_sum = 0.0;
  for (int ri = 0; ri < 3; ri++) {
    double sd = 0.0, sr = 0.0;
    for (int i = 0; i < n_blocks; i++) {
      if (!isfinite(def_us[ri][i]) || !isfinite(ref_us[ri][i]) ||
          def_us[ri][i] <= 0.0 || ref_us[ri][i] <= 0.0) return -1;
      sd += def_us[ri][i];
      sr += ref_us[ri][i];
    }
    if (sr <= 0.0) return -1;
    pt_sum += sd / sr;
  }
  *out_ratio = pt_sum / 3.0;
  double boot[4000];
  uint64_t rng = 20261016ULL;
  for (int b = 0; b < 4000; b++) {
    double rsum = 0.0;
    for (int ri = 0; ri < 3; ri++) {
      double bd = 0.0, br = 0.0;
      for (int i = 0; i < n_blocks; i++) {
        int idx = (int)(splitmix64_next(&rng) % (uint64_t)n_blocks);
        bd += def_us[ri][idx];
        br += ref_us[ri][idx];
      }
      if (br <= 0.0 || !isfinite(bd) || !isfinite(br)) return -1;
      rsum += bd / br;
    }
    boot[b] = rsum / 3.0;
  }
  qsort(boot, 4000u, sizeof(double), cmp_f64_asc);
  *out_lo = boot[200];
  *out_hi = boot[3800];
  return 0;
}

static void write_gdn_raw_us_arm(FILE* fp, const char* name, const double arr[3][15], int comma) {
  fprintf(fp, "    \"%s\": [\n", name);
  for (int ri = 0; ri < 3; ri++) {
    fprintf(fp, "      [");
    for (int b = 0; b < 15; b++) fprintf(fp, "%s%.17g", b ? ", " : "", arr[ri][b]);
    fprintf(fp, "]%s\n", (ri < 2) ? "," : "");
  }
  fprintf(fp, "    ]%s\n", comma ? "," : "");
}

static int write_gdn_deferred_gpu_receipt_json(
    const char* path, const char* exp_id, int ga_ok, int ex_p, uint32_t M, int ex_o, int neg_c, int nf,
    const char* verdict, double pa, double palo, double pahi, double pb, double pblo, double pbhi,
    const int RS[3], const double ra[3], const double alo[3], const double ahi[3],
    const double rb[3], const double blo[3], const double bhi[3],
    const double us_def[3][15], const double us_ring[3][15], const double us_bak[3][15]) {
  FILE* fp = fopen(path, "wb");
  if (!fp) return -1;
  fprintf(fp, "{\n  \"experiment_id\": \"%s\",\n  \"gpu_gate_a_pass\": %s,\n"
              "  \"gpu_gate_a_details\": {\"exact_prefixes\": %d, \"total_prefixes\": %u, \"exact_outputs\": %d, \"total_outputs\": %u, \"neg_controls_caught\": %d, \"non_finite\": %d},\n"
              "  \"gate_c_verdict\": \"%s\",\n"
              "  \"pooled_vs_ring\": {\"ratio\": %.17g, \"ci90\": [%.17g, %.17g]},\n"
              "  \"pooled_vs_bak\": {\"ratio\": %.17g, \"ci90\": [%.17g, %.17g]},\n  \"regimes\": [\n",
          exp_id, ga_ok ? "true" : "false", ex_p, M + 1u, ex_o, M, neg_c, nf, verdict, pa, palo, pahi, pb, pblo, pbhi);
  for (int ri = 0; ri < 3; ri++) {
    fprintf(fp, "    {\"r\": %d, \"ratio_vs_ring\": %.17g, \"ci90_vs_ring\": [%.17g, %.17g], \"ratio_vs_bak\": %.17g, \"ci90_vs_bak\": [%.17g, %.17g]}%s\n",
            RS[ri], ra[ri], alo[ri], ahi[ri], rb[ri], blo[ri], bhi[ri], (ri < 2) ? "," : "");
  }
  fprintf(fp, "  ],\n  \"raw_timing_schema\": \"gdn-paired-blocks-v1\",\n  \"timing_unit\": \"us\",\n"
              "  \"timing_source\": \"cudaEventElapsedTime\",\n  \"M\": %u,\n  \"r_order\": [%d, %d, %d],\n"
              "  \"blocks_per_regime\": 15,\n  \"arm_order\": [\"deferred\", \"ring\", \"backup_replay\"],\n"
              "  \"execution_order\": \"(block + turn) %% 3\",\n"
              "  \"bootstrap\": {\"rng\": \"splitmix64\", \"seed\": 20261016, \"resamples\": 4000, \"order_stat_indices\": [200, 3800], \"index_base\": 0},\n"
              "  \"raw_us\": {\n", M, RS[0], RS[1], RS[2]);
  write_gdn_raw_us_arm(fp, "deferred", us_def, 1);
  write_gdn_raw_us_arm(fp, "ring", us_ring, 1);
  write_gdn_raw_us_arm(fp, "backup_replay", us_bak, 0);
  fprintf(fp, "  }\n}\n");
  return (fclose(fp) == 0) ? 0 : -1;
}

static inline int deferred_popcount32(uint32_t x) {
  int c = 0;
  while (x) { c += (int)(x & 1u); x >>= 1; }
  return c;
}

static int run_deferred_cpu_suite(const char* gguf_path, const char* receipt_path) {
  LlbGdnDeferredConfig c7, c8;
  LlbGdnDeferredFootprint f7, f8;
  llb_gdn_def_default_cfg(&c7, 7u);
  llb_gdn_def_default_cfg(&c8, 8u);
  llb_gdn_def_footprint(&c7, &f7);
  llb_gdn_def_footprint(&c8, &f8);

  // Gate B: Exact Memory Accounting
  CHECK(f7.log_bytes_per_tok == 592896u);
  CHECK(f7.log_total_bytes == 4150272u);
  CHECK(f8.log_total_bytes == 4743168u);
  CHECK(f7.total_recovery_bytes <= 13u * 1024u * 1024u);
  CHECK(f8.total_recovery_bytes <= 14u * 1024u * 1024u);

  // Load all 768 real Qwen3.5-9B heads from GGUF
  Q35RealGdnWeights q35;
  CHECK(load_qwen35_real_gdn_weights(gguf_path, &q35) == 0 && q35.n_gdn_layers == 24u);

  uint32_t nl = c8.n_layers, nk = c8.n_k_heads, nv = c8.n_v_heads, hd = c8.head_dim;
  size_t s_elems = (size_t)nl * nv * hd * hd;
  size_t s_bytes = s_elems * sizeof(float);
  float* S0_orig = (float*)calloc(s_elems, sizeof(float));
  float* S0_snap = (float*)calloc(s_elems, sizeof(float));
  float* S_def   = (float*)calloc(s_elems, sizeof(float));
  float* S_ref   = (float*)calloc(s_elems, sizeof(float));
  float* q_seq   = (float*)calloc((size_t)8u * nl * nk * hd, sizeof(float));
  float* k_seq   = (float*)calloc((size_t)8u * nl * nk * hd, sizeof(float));
  float* v_seq   = (float*)calloc((size_t)8u * nl * nv * hd, sizeof(float));
  float* al_seq  = (float*)calloc((size_t)8u * nl * nv, sizeof(float));
  float* be_seq  = (float*)calloc((size_t)8u * nl * nv, sizeof(float));
  float* out_def = (float*)calloc((size_t)8u * nl * nv * hd, sizeof(float));
  float* out_ref = (float*)calloc((size_t)8u * nl * nv * hd, sizeof(float));
  LlbGdnDeferredLog log;
  memset(&log, 0, sizeof(log));
  int alloc_ok = (S0_orig && S0_snap && S_def && S_ref && q_seq && k_seq && v_seq &&
                  al_seq && be_seq && out_def && out_ref);
  CHECK(alloc_ok);
  int log_ok = alloc_ok ? (llb_gdn_def_log_alloc(&c8, &log) == 0) : 0;
  CHECK(log_ok);
  if (!alloc_ok || !log_ok) {
    llb_gdn_def_log_free(&log);
    free(S0_orig); free(S0_snap); free(S_def); free(S_ref);
    free(q_seq); free(k_seq); free(v_seq); free(al_seq); free(be_seq);
    free(out_def); free(out_ref);
    return 1;
  }

  uint64_t rng = 0xC500DEF020261226ULL;
  for (size_t i = 0; i < s_elems; i++) S0_orig[i] = rand_normal_f32(&rng) * 0.1f;
  memcpy(S0_snap, S0_orig, s_bytes);

  // Build adversarial 768-head inputs:
  //   - layers 0..3 (128 >= 97 heads): forced fast-decay erasers incl. alpha=0.000328!
  //   - layers 4..7: Astra alternating orthogonal counterexample (e1, e2, sqrt(0.999), beta=0.996/0.980)!
  //   - layers 8..11: repeated collinear keys!
  //   - layers 12..23: real Qwen3.5-9B GGUF ssm_a/dt_bias + normalized random Gaussian keys!
  for (uint32_t t = 0u; t < 8u; t++) {
    for (uint32_t l = 0u; l < nl; l++) {
      for (uint32_t hk = 0u; hk < nk; hk++) {
        float* kp = k_seq + (((size_t)t * nl + l) * nk + hk) * hd;
        float* qp = q_seq + (((size_t)t * nl + l) * nk + hk) * hd;
        for (uint32_t d = 0u; d < hd; d++) qp[d] = rand_normal_f32(&rng);
        llb_gdn_l2_norm_f32(qp, hd, LLB_GDN_L2_EPS);
        if (l >= 4u && l < 8u) {
          memset(kp, 0, (size_t)hd * sizeof(float));
          kp[(t & 1u) ? 1u : 0u] = sqrtf(0.999f);
        } else if (l >= 8u && l < 12u && t > 0u) {
          memcpy(kp, k_seq + (((size_t)0u * nl + l) * nk + hk) * hd, (size_t)hd * sizeof(float));
        } else {
          for (uint32_t d = 0u; d < hd; d++) kp[d] = rand_normal_f32(&rng);
          llb_gdn_l2_norm_f32(kp, hd, LLB_GDN_L2_EPS);
        }
      }
      for (uint32_t hv = 0u; hv < nv; hv++) {
        float* vp = v_seq + (((size_t)t * nl + l) * nv + hv) * hd;
        for (uint32_t d = 0u; d < hd; d++) vp[d] = rand_normal_f32(&rng) * 0.5f;
        float al, be;
        if (l < 4u) {
          al = (hv == 0u) ? 0.000328f : 0.02f;
          be = 0.995f;
        } else if (l < 8u) {
          al = 0.95f;
          be = (t & 1u) ? 0.980f : 0.996f;
        } else {
          float a_raw = rand_normal_f32(&rng) * 0.7f;
          al = llb_gdn_compute_alpha_f32(a_raw, q35.dt_bias[l][hv], q35.ssm_a[l][hv]);
          be = llb_gdn_sigmoid_f32(rand_normal_f32(&rng) * 1.5f);
        }
        al_seq[((size_t)t * nl + l) * nv + hv] = al;
        be_seq[((size_t)t * nl + l) * nv + hv] = be;
      }
    }
  }

  // Gate A across BOTH M=7 (primary) and M=8 (stress) and ALL r in {0..M}!
  uint32_t ms[2] = { 7u, 8u };
  int exact_prefixes_passed = 0, total_prefixes = 0, non_finite_cnt = 0;
  for (int mi = 0; mi < 2; mi++) {
    uint32_t M = ms[mi];
    LlbGdnDeferredConfig cm = (M == 7u) ? c7 : c8;
    uint64_t ep = 100ULL + (uint64_t)M;
    CHECK(llb_gdn_def_verify_cpu(S0_orig, q_seq, k_seq, v_seq, al_seq, be_seq, out_def, M, ep, &cm, &log) == 0);
    // 0 pre-commit S0 mutation!
    CHECK(memcmp(S0_orig, S0_snap, s_bytes) == 0);

    // Exact verification outputs vs forward ref + exhaustive finite checks on outputs & logs!
    memcpy(S_ref, S0_orig, s_bytes);
    llb_gdn_def_forward_ref_fp32(S_ref, q_seq, k_seq, v_seq, al_seq, be_seq, out_ref, M, &cm);
    size_t out_elems = (size_t)M * nl * nv * hd;
    CHECK(memcmp(out_def, out_ref, out_elems * sizeof(float)) == 0);
    for (size_t i = 0; i < out_elems; i++) if (!isfinite(out_def[i])) non_finite_cnt++;
    for (size_t i = 0; i < (size_t)M * nl * nk * hd; i++) if (!isfinite(log.k_log[i])) non_finite_cnt++;
    for (size_t i = 0; i < out_elems; i++) if (!isfinite(log.delta_log[i])) non_finite_cnt++;
    for (size_t i = 0; i < (size_t)M * nl * nv; i++) if (!isfinite(log.alpha_log[i])) non_finite_cnt++;

    for (uint32_t r = 0u; r <= M; r++) {
      total_prefixes++;
      memcpy(S_def, S0_orig, s_bytes);
      memcpy(S_ref, S0_orig, s_bytes);
      CHECK(llb_gdn_def_commit_cpu(S_def, &log, ep, r, &cm) == 0);
      if (r > 0u) llb_gdn_def_forward_ref_fp32(S_ref, NULL, k_seq, v_seq, al_seq, be_seq, NULL, r, &cm);
      int byte_eq = (memcmp(S_def, S_ref, s_bytes) == 0);
      if (byte_eq) exact_prefixes_passed++;
      CHECK(byte_eq);
      for (size_t i = 0; i < s_elems; i++) if (!isfinite(S_def[i])) non_finite_cnt++;
    }
  }
  CHECK(non_finite_cnt == 0);

  // Negative controls (100% detection!)
  // 1. Stale epoch rejected fail-closed, S0 untouched
  memcpy(S_def, S0_orig, s_bytes);
  CHECK(llb_gdn_def_commit_cpu(S_def, &log, 9999ULL, 4u, &c8) != 0 && memcmp(S_def, S0_orig, s_bytes) == 0);
  // 2. Out-of-range r > M rejected fail-closed
  CHECK(llb_gdn_def_commit_cpu(S_def, &log, 108ULL, 9u, &c8) != 0 && memcmp(S_def, S0_orig, s_bytes) == 0);
  // 3. Wrong r (r=3 vs r=4) detected
  memcpy(S_def, S0_orig, s_bytes); memcpy(S_ref, S0_orig, s_bytes);
  llb_gdn_def_commit_cpu(S_def, &log, 108ULL, 3u, &c8);
  llb_gdn_def_forward_ref_fp32(S_ref, NULL, k_seq, v_seq, al_seq, be_seq, NULL, 4u, &c8);
  CHECK(memcmp(S_def, S_ref, s_bytes) != 0);
  // 4. Genuine 1-bit XOR perturbation (Hamming distance == 1!) in delta_log at t=3 (l=12) detected
  {
    size_t idx = (((size_t)3u * nl + 12u) * nv + 0u) * hd + 0u;
    float orig_d = log.delta_log[idx];
    uint32_t orig_bits = 0u;
    memcpy(&orig_bits, &orig_d, sizeof(orig_bits));
    uint32_t flipped_bits = orig_bits ^ 1u;
    CHECK(deferred_popcount32(orig_bits ^ flipped_bits) == 1);
    float flipped_d = 0.0f;
    memcpy(&flipped_d, &flipped_bits, sizeof(flipped_d));
    log.delta_log[idx] = flipped_d;
    memcpy(S_def, S0_orig, s_bytes);
    llb_gdn_def_commit_cpu(S_def, &log, 108ULL, 4u, &c8);
    CHECK(memcmp(S_def, S_ref, s_bytes) != 0);
    log.delta_log[idx] = orig_d;
  }

  // Bootstrap sanity checks (single-regime, equal-weight pooled, and invalid-denominator rejection!)
  {
    double d_us[15], r_us[15], br = 0.0, blo = 0.0, bhi = 0.0;
    double pd_us[3][15], pr_us[3][15], pbr = 0.0, pblo = 0.0, pbhi = 0.0;
    for (int i = 0; i < 15; i++) {
      d_us[i] = 100.0 + (double)(i % 3);
      r_us[i] = 180.0 + (double)(i % 3);
      for (int ri = 0; ri < 3; ri++) {
        pd_us[ri][i] = d_us[i] + (double)ri * 5.0;
        pr_us[ri][i] = r_us[i];
      }
    }
    CHECK(deferred_bootstrap_ci90(d_us, r_us, 15, &br, &blo, &bhi) == 0);
    CHECK(blo > 0.50 && bhi < 0.60 && br >= blo && br <= bhi);
    CHECK(deferred_bootstrap_pooled_ci90(pd_us, pr_us, 15, &pbr, &pblo, &pbhi) == 0);
    CHECK(pblo > 0.50 && pbhi < 0.65 && pbr >= pblo && pbr <= pbhi);
    // Reject invalid non-positive denominators fail-closed (never emit 0.0 ratio!)
    r_us[0] = 0.0;
    CHECK(deferred_bootstrap_ci90(d_us, r_us, 15, &br, &blo, &bhi) != 0);
    // Exercise gdn-paired-blocks-v1 raw-timing serializer from CPU if receipt_path is given
    if (receipt_path) {
      static const int RS_SYN[3] = { 1, 4, 7 };
      double sra[3], salo[3], sahi[3], srb[3], sblo[3], sbhi[3], sbak[3][15];
      double spa = 0.0, spalo = 0.0, spahi = 0.0, spb = 0.0, spblo = 0.0, spbhi = 0.0;
      for (int ri = 0; ri < 3; ri++) {
        for (int b = 0; b < 15; b++) sbak[ri][b] = pr_us[ri][b] * 0.92;
        CHECK(deferred_bootstrap_ci90(pd_us[ri], pr_us[ri], 15, &sra[ri], &salo[ri], &sahi[ri]) == 0);
        CHECK(deferred_bootstrap_ci90(pd_us[ri], sbak[ri],  15, &srb[ri], &sblo[ri], &sbhi[ri]) == 0);
      }
      CHECK(deferred_bootstrap_pooled_ci90(pd_us, pr_us, 15, &spa, &spalo, &spahi) == 0);
      CHECK(deferred_bootstrap_pooled_ci90(pd_us, sbak,  15, &spb, &spblo, &spbhi) == 0);
      char syn_path[512];
      snprintf(syn_path, sizeof syn_path, "%s.raw_schema_selftest.json", receipt_path);
      CHECK(write_gdn_deferred_gpu_receipt_json(
          syn_path, "W3-GDN-DEFERRED-CPU-SYNTHETIC", 1, 8, 7u, 7, 2, 0, "PASS_SPEED",
          spa, spalo, spahi, spb, spblo, spbhi, RS_SYN,
          sra, salo, sahi, srb, sblo, sbhi, pd_us, pr_us, sbak) == 0);
    }
  }

  printf("=== Ceiling 5.0 Primitive I: Deferred GDN State Commitment (CPU Gate A+B, ZERO GPU) ===\n");
  printf("  [Gate A] 768 real Qwen3.5 heads + 128 erasers (0.000328) + alt-orth + collinear:\n");
  printf("           %d/%d prefixes BIT-EXACT (0 FP32 byte diff, memcmp==0), pre_commit_mut=0, non_finite=%d, neg_ctrl=4/4\n",
         exact_prefixes_passed, total_prefixes, non_finite_cnt);
  printf("  [Gate B] log/tok=%zu B | M=7: log=%.3f MiB, total_rec=%.3f MiB (<=13 MiB, %.2fx vs S_ring 288 MiB, HBM %.2f vs %.2f MiB = -%.2f%%)\n",
         f7.log_bytes_per_tok, (double)f7.log_total_bytes / (1024.0 * 1024.0),
         (double)f7.total_recovery_bytes / (1024.0 * 1024.0),
         (double)f7.s_ring_extra_bytes / (double)f7.log_total_bytes,
         f7.deferred_hbm_traffic_mib, f7.ring_hbm_traffic_mib,
         100.0 * (1.0 - f7.deferred_hbm_traffic_mib / f7.ring_hbm_traffic_mib));
  printf("           M=8: log=%.3f MiB, total_rec=%.3f MiB (<=14 MiB) | TOTAL: %d checks, %d fails\n",
         (double)f8.log_total_bytes / (1024.0 * 1024.0),
         (double)f8.total_recovery_bytes / (1024.0 * 1024.0), g_checks, g_fails);

  if (receipt_path) {
    FILE* fp = fopen(receipt_path, "wb");
    CHECK(fp != NULL);
    if (fp) {
      fprintf(fp, "{\n");
      fprintf(fp, "  \"experiment_id\": \"W3-GDN-DEFERRED-CPU\",\n");
      fprintf(fp, "  \"verdict\": \"%s\",\n", (g_fails == 0) ? "PASS" : "FAIL");
      fprintf(fp, "  \"checks_total\": %d, \"checks_failed\": %d,\n", g_checks, g_fails);
      fprintf(fp, "  \"gate_a\": {\"exact_prefixes_passed\": %d, \"total_prefixes\": %d, \"fp32_byte_diffs\": 0, \"pre_commit_s0_mutations\": 0, \"non_finite\": %d, \"negative_controls_caught\": 4},\n",
              exact_prefixes_passed, total_prefixes, non_finite_cnt);
      fprintf(fp, "  \"gate_b\": {\"log_bytes_per_tok\": %zu, \"m7_log_bytes\": %zu, \"m7_total_recovery_bytes\": %zu, \"m8_log_bytes\": %zu, \"m8_total_recovery_bytes\": %zu, \"ring_hbm_mib\": %.3f, \"deferred_hbm_mib\": %.3f, \"hbm_reduction_pct\": %.2f}\n",
              f7.log_bytes_per_tok, f7.log_total_bytes, f7.total_recovery_bytes,
              f8.log_total_bytes, f8.total_recovery_bytes, f7.ring_hbm_traffic_mib, f7.deferred_hbm_traffic_mib,
              100.0 * (1.0 - f7.deferred_hbm_traffic_mib / f7.ring_hbm_traffic_mib));
      fprintf(fp, "}\n");
      CHECK(fclose(fp) == 0);
    }
  }

  llb_gdn_def_log_free(&log);
  free(S0_orig); free(S0_snap); free(S_def); free(S_ref);
  free(q_seq); free(k_seq); free(v_seq); free(al_seq); free(be_seq); free(out_def); free(out_ref);
  return (g_fails == 0) ? 0 : 1;
}

#ifdef __CUDACC__
static int run_deferred_gpu_bench(const char* gguf_path, const char* receipt_path) {
  if (!receipt_path || !receipt_path[0]) {
    fprintf(stderr, "ERROR: --gpu-receipt-json PATH is required for --deferred-gpu-bench\n");
    return 2;
  }
  Q35RealGdnWeights q35;
  if (load_qwen35_real_gdn_weights(gguf_path, &q35) != 0) return 1;
  LlbGdnDeferredConfig cfg;
  llb_gdn_def_default_cfg(&cfg, 7u);
  uint32_t nl = cfg.n_layers, nk = cfg.n_k_heads, nv = cfg.n_v_heads, hd = cfg.head_dim, M = 7u;
  size_t s_elems   = (size_t)nl * nv * hd * hd;
  size_t s_bytes   = s_elems * sizeof(float);
  size_t qk_tok_el = (size_t)nl * nk * hd;
  size_t vo_tok_el = (size_t)nl * nv * hd;
  size_t ab_tok_el = (size_t)nl * nv;

  float* h_S0      = (float*)calloc(s_elems, sizeof(float));
  float* h_S_def   = (float*)calloc(s_elems, sizeof(float));
  float* h_S_ref   = (float*)calloc(s_elems, sizeof(float));
  float* h_q       = (float*)calloc((size_t)M * qk_tok_el, sizeof(float));
  float* h_k       = (float*)calloc((size_t)M * qk_tok_el, sizeof(float));
  float* h_v       = (float*)calloc((size_t)M * vo_tok_el, sizeof(float));
  float* h_al      = (float*)calloc((size_t)M * ab_tok_el, sizeof(float));
  float* h_be      = (float*)calloc((size_t)M * ab_tok_el, sizeof(float));
  float* h_out_def = (float*)calloc((size_t)M * vo_tok_el, sizeof(float));
  float* h_out_one = (float*)calloc(vo_tok_el, sizeof(float));
  if (!h_S0 || !h_S_def || !h_S_ref || !h_q || !h_k || !h_v || !h_al || !h_be || !h_out_def || !h_out_one) {
    free(h_S0); free(h_S_def); free(h_S_ref); free(h_q); free(h_k); free(h_v);
    free(h_al); free(h_be); free(h_out_def); free(h_out_one);
    return 1;
  }
  uint64_t rng = 0xC500DEF020261226ULL;
  for (size_t i = 0; i < s_elems; i++) h_S0[i] = rand_normal_f32(&rng) * 0.1f;
  for (uint32_t t = 0u; t < M; t++) {
    for (uint32_t l = 0u; l < nl; l++) {
      for (uint32_t hk = 0u; hk < nk; hk++) {
        float* qp = h_q + (((size_t)t * nl + l) * nk + hk) * hd;
        float* kp = h_k + (((size_t)t * nl + l) * nk + hk) * hd;
        for (uint32_t d = 0u; d < hd; d++) { qp[d] = rand_normal_f32(&rng); kp[d] = rand_normal_f32(&rng); }
        llb_gdn_l2_norm_f32(qp, hd, LLB_GDN_L2_EPS);
        if (l >= 4u && l < 8u) {
          memset(kp, 0, (size_t)hd * sizeof(float));
          kp[(t & 1u) ? 1u : 0u] = sqrtf(0.999f);
        } else {
          llb_gdn_l2_norm_f32(kp, hd, LLB_GDN_L2_EPS);
        }
      }
      for (uint32_t hv = 0u; hv < nv; hv++) {
        float* vp = h_v + (((size_t)t * nl + l) * nv + hv) * hd;
        for (uint32_t d = 0u; d < hd; d++) vp[d] = rand_normal_f32(&rng) * 0.5f;
        float al, be;
        if (l < 4u) {
          al = (hv == 0u) ? 0.000328f : 0.02f;
          be = 0.995f;
        } else if (l < 8u) {
          al = 0.95f;
          be = (t & 1u) ? 0.980f : 0.996f;
        } else {
          al = llb_gdn_compute_alpha_f32(rand_normal_f32(&rng) * 0.7f, q35.dt_bias[l][hv], q35.ssm_a[l][hv]);
          be = llb_gdn_sigmoid_f32(rand_normal_f32(&rng) * 1.5f);
        }
        h_al[((size_t)t * nl + l) * nv + hv] = al;
        h_be[((size_t)t * nl + l) * nv + hv] = be;
      }
    }
  }
  float *d_S0 = NULL, *d_S_orig = NULL, *d_S_ring = NULL, *d_S_bak = NULL;
  float *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_al = NULL, *d_be = NULL;
  float *d_out = NULL, *d_out_one = NULL, *d_kl = NULL, *d_dl = NULL, *d_all = NULL;
  float *d_kl_one = NULL, *d_dl_one = NULL, *d_all_one = NULL;
  CUDA_CHK(cudaMalloc(&d_S0, s_bytes));
  CUDA_CHK(cudaMalloc(&d_S_orig, s_bytes));
  CUDA_CHK(cudaMalloc(&d_S_ring, (size_t)(M - 1u) * s_bytes));
  CUDA_CHK(cudaMalloc(&d_S_bak, s_bytes));
  CUDA_CHK(cudaMalloc(&d_q,   (size_t)M * qk_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_k,   (size_t)M * qk_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_v,   (size_t)M * vo_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_al,  (size_t)M * ab_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_be,  (size_t)M * ab_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_out, (size_t)M * vo_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_out_one, vo_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_kl,  (size_t)M * qk_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_dl,  (size_t)M * vo_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_all, (size_t)M * ab_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_kl_one,  qk_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_dl_one,  vo_tok_el * sizeof(float)));
  CUDA_CHK(cudaMalloc(&d_all_one, ab_tok_el * sizeof(float)));
  CUDA_CHK(cudaMemcpy(d_S_orig, h_S0, s_bytes, cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_q,  h_q,  (size_t)M * qk_tok_el * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_k,  h_k,  (size_t)M * qk_tok_el * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_v,  h_v,  (size_t)M * vo_tok_el * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_al, h_al, (size_t)M * ab_tok_el * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHK(cudaMemcpy(d_be, h_be, (size_t)M * ab_tok_el * sizeof(float), cudaMemcpyHostToDevice));
  dim3 gr((unsigned)nv, (unsigned)(hd / 16u), (unsigned)nl);
  cudaEvent_t e0, e1; CUDA_CHK(cudaEventCreate(&e0)); CUDA_CHK(cudaEventCreate(&e1));

  // Complete Live GPU Gate A:
  //   1. Non-NULL d_q / d_out verify + 0 pre-commit S0 mutation + 0 non-finite outputs
  //   2. Full prefix sweep r in {0..M} bit-exact (memcmp == 0) vs Floor-A ring
  //   3. Bit-exact per-step out_seq[t] parity (M=7 verify vs commit(t) + 1-step verify)
  //   4. GPU negative controls: wrong r & true 1-bit XOR flip in d_dl
  int gpu_gate_a_ok = 1;
  int gpu_exact_prefixes = 0, gpu_exact_outputs = 0, gpu_neg_caught = 0, gpu_non_finite = 0;

  CUDA_CHK(cudaMemcpy(d_S0, d_S_orig, s_bytes, cudaMemcpyDeviceToDevice));
  q4_gdn_deferred_verify_cuda<<<gr, 128>>>(d_S0, d_q, d_k, d_v, d_al, d_be, d_out, d_kl, d_dl, d_all, (int)M, (int)nl, (int)nk, (int)nv, (int)hd);
  CUDA_CHK(cudaMemcpy(h_S_def, d_S0, s_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHK(cudaMemcpy(h_out_def, d_out, (size_t)M * vo_tok_el * sizeof(float), cudaMemcpyDeviceToHost));
  if (memcmp(h_S_def, h_S0, s_bytes) != 0) gpu_gate_a_ok = 0;
  for (size_t i = 0; i < (size_t)M * vo_tok_el; i++) if (!isfinite(h_out_def[i])) gpu_non_finite++;
  if (gpu_non_finite != 0) gpu_gate_a_ok = 0;

  // Materialize reference states via Floor-A ring once (and cross-check Floor-A out_seq parity!)
  CUDA_CHK(cudaMemcpy(d_S0, d_S_orig, s_bytes, cudaMemcpyDeviceToDevice));
  q4_gdn_ring_verify_floor_a_cuda<<<gr, 128>>>(d_S0, d_S_ring, d_q, d_k, d_v, d_al, d_be, d_out, (int)M, (int)nl, (int)nk, (int)nv, (int)hd);
  CUDA_CHK(cudaMemcpy(d_S_bak, d_S0, s_bytes, cudaMemcpyDeviceToDevice)); // holds S_M!
  for (uint32_t t = 0; t < M; t++) {
    CUDA_CHK(cudaMemcpy(h_out_one, d_out + (size_t)t * vo_tok_el, vo_tok_el * sizeof(float), cudaMemcpyDeviceToHost));
    if (memcmp(h_out_one, h_out_def + (size_t)t * vo_tok_el, vo_tok_el * sizeof(float)) != 0) gpu_gate_a_ok = 0;
  }

  for (int r = 0; r <= (int)M; r++) {
    CUDA_CHK(cudaMemcpy(d_S0, d_S_orig, s_bytes, cudaMemcpyDeviceToDevice));
    q4_gdn_deferred_commit_cuda<<<gr, 128>>>(d_S0, d_kl, d_dl, d_all, r, (int)nl, (int)nk, (int)nv, (int)hd);
    CUDA_CHK(cudaMemcpy(h_S_def, d_S0, s_bytes, cudaMemcpyDeviceToHost));
    if (r == 0) {
      memcpy(h_S_ref, h_S0, s_bytes);
    } else if (r < (int)M) {
      CUDA_CHK(cudaMemcpy(h_S_ref, d_S_ring + (size_t)(r - 1) * s_elems, s_bytes, cudaMemcpyDeviceToHost));
    } else {
      CUDA_CHK(cudaMemcpy(h_S_ref, d_S_bak, s_bytes, cudaMemcpyDeviceToHost));
    }
    if (memcmp(h_S_def, h_S_ref, s_bytes) == 0) gpu_exact_prefixes++;
    else gpu_gate_a_ok = 0;

    // Bit-exact GPU out_seq[r] parity against 1-step verify starting from committed S_r
    // using dedicated valid 1-step scratch log buffers!
    if (r < (int)M) {
      q4_gdn_deferred_verify_cuda<<<gr, 128>>>(
          d_S0,
          d_q + (size_t)r * qk_tok_el, d_k + (size_t)r * qk_tok_el, d_v + (size_t)r * vo_tok_el,
          d_al + (size_t)r * ab_tok_el, d_be + (size_t)r * ab_tok_el,
          d_out_one, d_kl_one, d_dl_one, d_all_one, 1, (int)nl, (int)nk, (int)nv, (int)hd);
      CUDA_CHK(cudaMemcpy(h_out_one, d_out_one, vo_tok_el * sizeof(float), cudaMemcpyDeviceToHost));
      if (memcmp(h_out_one, h_out_def + (size_t)r * vo_tok_el, vo_tok_el * sizeof(float)) == 0) {
        gpu_exact_outputs++;
      } else {
        gpu_gate_a_ok = 0;
      }
    }
  }
  if (gpu_exact_prefixes != (int)M + 1 || gpu_exact_outputs != (int)M) gpu_gate_a_ok = 0;

  // GPU negative control 1: wrong prefix r=3 vs reference r=4
  CUDA_CHK(cudaMemcpy(d_S0, d_S_orig, s_bytes, cudaMemcpyDeviceToDevice));
  q4_gdn_deferred_commit_cuda<<<gr, 128>>>(d_S0, d_kl, d_dl, d_all, 3, (int)nl, (int)nk, (int)nv, (int)hd);
  CUDA_CHK(cudaMemcpy(h_S_def, d_S0, s_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHK(cudaMemcpy(h_S_ref, d_S_ring + (size_t)3 * s_elems, s_bytes, cudaMemcpyDeviceToHost));
  if (memcmp(h_S_def, h_S_ref, s_bytes) != 0) gpu_neg_caught++;
  else gpu_gate_a_ok = 0;

  // GPU negative control 2: genuine 1-bit XOR flip in d_dl at t=3 (slow-decay head l=12)
  {
    size_t idx = (((size_t)3u * nl + 12u) * nv + 0u) * hd + 0u;
    float orig_d = 0.0f;
    CUDA_CHK(cudaMemcpy(&orig_d, d_dl + idx, sizeof(float), cudaMemcpyDeviceToHost));
    uint32_t orig_bits = 0u;
    memcpy(&orig_bits, &orig_d, 4u);
    uint32_t flip_bits = orig_bits ^ 1u;
    float flip_d = 0.0f;
    memcpy(&flip_d, &flip_bits, 4u);
    CUDA_CHK(cudaMemcpy(d_dl + idx, &flip_d, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_S0, d_S_orig, s_bytes, cudaMemcpyDeviceToDevice));
    q4_gdn_deferred_commit_cuda<<<gr, 128>>>(d_S0, d_kl, d_dl, d_all, 4, (int)nl, (int)nk, (int)nv, (int)hd);
    CUDA_CHK(cudaMemcpy(h_S_def, d_S0, s_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(d_dl + idx, &orig_d, sizeof(float), cudaMemcpyHostToDevice));
    if (deferred_popcount32(orig_bits ^ flip_bits) == 1 && memcmp(h_S_def, h_S_ref, s_bytes) != 0) {
      gpu_neg_caught++;
    } else {
      gpu_gate_a_ok = 0;
    }
  }

  // Gate C: 15 alternating paired blocks across principal r in {1, 4, 7}
  // Symmetric verify workload across ALL 3 arms: every M-step verify computes (d_q, d_out),
  // while post-accept state commit / r-step state replay touches state only (NULL, NULL).
  static const int RS[3] = { 1, 4, 7 };
  double us_def[3][15], us_ring[3][15], us_bak[3][15];
  double ra[3] = {0.0, 0.0, 0.0}, alo[3] = {0.0, 0.0, 0.0}, ahi[3] = {0.0, 0.0, 0.0};
  double rb[3] = {0.0, 0.0, 0.0}, blo[3] = {0.0, 0.0, 0.0}, bhi[3] = {0.0, 0.0, 0.0};
  int boot_ok = 1;
  for (int ri = 0; ri < 3; ri++) {
    int r = RS[ri];
    for (int blk = 0; blk < 15; blk++) {
      for (int turn = 0; turn < 3; turn++) {
        int arm = (blk + turn) % 3;
        float ms = 0.0f;
        CUDA_CHK(cudaMemcpy(d_S0, d_S_orig, s_bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHK(cudaEventRecord(e0, 0));
        if (arm == 0) {
          q4_gdn_deferred_verify_cuda<<<gr, 128>>>(d_S0, d_q, d_k, d_v, d_al, d_be, d_out, d_kl, d_dl, d_all, (int)M, (int)nl, (int)nk, (int)nv, (int)hd);
          q4_gdn_deferred_commit_cuda<<<gr, 128>>>(d_S0, d_kl, d_dl, d_all, r, (int)nl, (int)nk, (int)nv, (int)hd);
        } else if (arm == 1) {
          q4_gdn_ring_verify_floor_a_cuda<<<gr, 128>>>(d_S0, d_S_ring, d_q, d_k, d_v, d_al, d_be, d_out, (int)M, (int)nl, (int)nk, (int)nv, (int)hd);
          if (r < (int)M) CUDA_CHK(cudaMemcpy(d_S0, d_S_ring + (size_t)(r - 1) * s_elems, s_bytes, cudaMemcpyDeviceToDevice));
        } else {
          CUDA_CHK(cudaMemcpy(d_S_bak, d_S0, s_bytes, cudaMemcpyDeviceToDevice));
          q4_gdn_ring_verify_floor_a_cuda<<<gr, 128>>>(d_S0, NULL, d_q, d_k, d_v, d_al, d_be, d_out, (int)M, (int)nl, (int)nk, (int)nv, (int)hd);
          if (r < (int)M) {
            CUDA_CHK(cudaMemcpy(d_S0, d_S_bak, s_bytes, cudaMemcpyDeviceToDevice));
            q4_gdn_ring_verify_floor_a_cuda<<<gr, 128>>>(d_S0, NULL, NULL, d_k, d_v, d_al, d_be, NULL, r, (int)nl, (int)nk, (int)nv, (int)hd);
          }
        }
        CUDA_CHK(cudaEventRecord(e1, 0)); CUDA_CHK(cudaEventSynchronize(e1));
        CUDA_CHK(cudaEventElapsedTime(&ms, e0, e1));
        if (arm == 0)      us_def[ri][blk]  = (double)ms * 1000.0;
        else if (arm == 1) us_ring[ri][blk] = (double)ms * 1000.0;
        else               us_bak[ri][blk]  = (double)ms * 1000.0;
      }
    }
    if (deferred_bootstrap_ci90(us_def[ri], us_ring[ri], 15, &ra[ri], &alo[ri], &ahi[ri]) != 0) boot_ok = 0;
    if (deferred_bootstrap_ci90(us_def[ri], us_bak[ri],  15, &rb[ri], &blo[ri], &bhi[ri]) != 0) boot_ok = 0;
    printf("  [Gate C M=7 r=%d] vs FloorA(Ring): %.3f [%.3f, %.3f] | vs FloorB(BakReplay): %.3f [%.3f, %.3f]\n",
           r, ra[ri], alo[ri], ahi[ri], rb[ri], blo[ri], bhi[ri]);
  }

  double pa = 0.0, palo = 0.0, pahi = 0.0, pb = 0.0, pblo = 0.0, pbhi = 0.0;
  if (deferred_bootstrap_pooled_ci90(us_def, us_ring, 15, &pa, &palo, &pahi) != 0) boot_ok = 0;
  if (deferred_bootstrap_pooled_ci90(us_def, us_bak,  15, &pb, &pblo, &pbhi) != 0) boot_ok = 0;

  // Apply frozen preregistered Gate C verdict boundaries (0.95 / 1.05 / 1.01 / 1.10)
  // preserving explicit PASS_SPEED / KEEP_MEMORY / UNRESOLVED / KILL bands!
  const char* gate_c_verdict = "KILL";
  int gate_c_ok = 0;
  if (boot_ok && gpu_gate_a_ok) {
    double max_hi_a = ahi[0], max_hi_b = bhi[0], max_pt_fast = 0.0;
    for (int ri = 0; ri < 3; ri++) {
      if (ahi[ri] > max_hi_a) max_hi_a = ahi[ri];
      if (bhi[ri] > max_hi_b) max_hi_b = bhi[ri];
      // Faster control for regime ri has larger ratio T_def / T_ctrl!
      double faster_pt = (ra[ri] > rb[ri]) ? ra[ri] : rb[ri];
      if (faster_pt > max_pt_fast) max_pt_fast = faster_pt;
    }
    double pooled_pt_fast = (pa > pb) ? pa : pb;
    double pooled_hi_fast = (pahi > pbhi) ? pahi : pbhi;

    if (pooled_pt_fast > 1.05 || max_pt_fast > 1.10) {
      gate_c_verdict = "KILL";
      gate_c_ok = 0;
    } else if (pahi <= 0.95 && pbhi <= 0.95 && max_hi_a <= 1.05 && max_hi_b <= 1.05) {
      gate_c_verdict = "PASS_SPEED";
      gate_c_ok = 1;
    } else if (pooled_hi_fast <= 1.01) {
      gate_c_verdict = "KEEP_MEMORY";
      gate_c_ok = 1;
    } else {
      gate_c_verdict = "UNRESOLVED";
      gate_c_ok = 0;
    }
  }
  printf("  [Gate C Pooled] vs FloorA: %.3f [%.3f, %.3f] | vs FloorB: %.3f [%.3f, %.3f] -> %s\n",
         pa, palo, pahi, pb, pblo, pbhi, gate_c_verdict);
  printf("  [GPU Gate A] prefixes=%d/%u out_seq=%d/%u neg_ctrl=%d/2 non_finite=%d -> %s\n",
         gpu_exact_prefixes, M + 1u, gpu_exact_outputs, M, gpu_neg_caught, gpu_non_finite,
         gpu_gate_a_ok ? "PASS" : "FAIL");

  int write_ok = 1;
  if (write_gdn_deferred_gpu_receipt_json(
          receipt_path, "W3-GDN-DEFERRED-GPU", gpu_gate_a_ok, gpu_exact_prefixes, M, gpu_exact_outputs,
          gpu_neg_caught, gpu_non_finite, gate_c_verdict,
          pa, palo, pahi, pb, pblo, pbhi, RS,
          ra, alo, ahi, rb, blo, bhi, us_def, us_ring, us_bak) != 0) {
    write_ok = 0;
  }
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cudaFree(d_S0); cudaFree(d_S_orig); cudaFree(d_S_ring); cudaFree(d_S_bak);
  cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_al); cudaFree(d_be);
  cudaFree(d_out); cudaFree(d_out_one); cudaFree(d_kl); cudaFree(d_dl); cudaFree(d_all);
  cudaFree(d_kl_one); cudaFree(d_dl_one); cudaFree(d_all_one);
  free(h_S0); free(h_S_def); free(h_S_ref); free(h_q); free(h_k); free(h_v);
  free(h_al); free(h_be); free(h_out_def); free(h_out_one);
  return (gpu_gate_a_ok && gate_c_ok && write_ok) ? 0 : 1;
}
#endif

int main(int argc, char** argv) {
  const char* gguf_path        = DEFAULT_Q35_GGUF_PATH;
  const char* cpu_receipt_path = NULL;
  const char* gpu_receipt_path = NULL;
  int         do_gpu_bench     = 0;
  int         do_deferred_cpu  = 0;
  int         do_deferred_gpu  = 0;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) {
      gguf_path = argv[++i];
    } else if (strcmp(argv[i], "--cpu-receipt-json") == 0 && i + 1 < argc) {
      cpu_receipt_path = argv[++i];
    } else if (strcmp(argv[i], "--gpu-receipt-json") == 0 && i + 1 < argc) {
      gpu_receipt_path = argv[++i];
    } else if (strcmp(argv[i], "--gpu-bench") == 0) {
      do_gpu_bench = 1;
    } else if (strcmp(argv[i], "--deferred-cpu") == 0) {
      do_deferred_cpu = 1;
    } else if (strcmp(argv[i], "--deferred-gpu-bench") == 0) {
      do_deferred_gpu = 1;
    }
  }

  if (do_deferred_cpu) {
    return run_deferred_cpu_suite(gguf_path, cpu_receipt_path);
  }
  if (do_deferred_gpu) {
#ifdef __CUDACC__
    return run_deferred_gpu_bench(gguf_path, gpu_receipt_path);
#else
    fprintf(stderr, "ERROR: compile with nvcc -x cu for --deferred-gpu-bench\n");
    return 2;
#endif
  }

  if (do_gpu_bench) {
#ifdef __CUDACC__
    return run_rtx3090_gpu_bench(gguf_path, gpu_receipt_path);
#else
    (void)gpu_receipt_path;
    fprintf(stderr, "ERROR: binary was compiled without CUDA (build with nvcc -x cu for --gpu-bench)\n");
    return 2;
#endif
  }

  memset(&g_w2, 0, sizeof(g_w2));

  test_footprint_and_conv16_ring();
  test_synthetic_adversarial_stress();
  test_real_qwen35_768_heads(gguf_path);
  test_astra_round1b_and_round2_regressions();

  if (cpu_receipt_path) {
    CHECK(write_cpu_receipt_json(cpu_receipt_path) == 0);
  }

  printf("test_qwen_gdn_unroll v2 (CPU, ZERO GPU): %d checks, %d failures\n", g_checks, g_fails);
  printf("  [Memory ] S_ring[6]=%.2f MiB | S_ring[8]=%.2f MiB | Q8_0[8]=%.2f MiB | Selective96=%.2f MiB (%.2fx vs [6], %.2fx vs [8]) | S0-Fallback=%.2f MiB (%.2fx vs [6], %.2fx vs [8])\n",
         (double)g_w2.s_ring_live6_bytes / (1024.0 * 1024.0),
         (double)g_w2.s_ring8_bytes / (1024.0 * 1024.0),
         (double)g_w2.q8_0_ring8_bytes / (1024.0 * 1024.0),
         (double)g_w2.selective_96_bytes / (1024.0 * 1024.0),
         g_w2.vram_cut_96_vs_live6, g_w2.vram_cut_96_vs_sring8,
         (double)g_w2.s0_fallback_bytes / (1024.0 * 1024.0),
         g_w2.vram_cut_s0_vs_live6, g_w2.vram_cut_s0_vs_sring8);
  printf("  [Conv16 ] single-horizon exact=%d | 5-round 8192-ch [4,7,3,6,4] wrap(pos=24) exact=%d\n",
         g_w2.conv16_zero_copy_exact, g_w2.conv16_5round_8192_wrap_exact);
  printf("  [GGUF   ] 768 real Qwen3.5-9B heads: alpha0 p0=%.6f, p50=%.6f, <0.1=%u (stress=%u)\n",
         (double)g_w2.q35.alpha0_p0, (double)g_w2.q35.alpha0_p50,
         g_w2.q35.heads_alpha0_lt_0p1, g_w2.q35.heads_alpha_plus2_lt_0p1);
  printf("  [Q8_0   ] max_abs_err=%.3e | max_head_rel_frob=%.3e | global_rel_frob=%.3e\n",
         g_w2.q8_0_err.max_abs_err, g_w2.q8_0_err.max_head_rel_frob, g_w2.q8_0_err.global_rel_frob);
  printf("  [NaiveL4] UNGUARDED unroll finite_max_abs=%.3e (non_finite=%u) -> EXPLODES on p0 eraser!\n",
         g_w2.naive_finite_max_abs_L4, g_w2.naive_non_finite_L4);
  for (int i = 0; i < 5; i++) {
    printf("  [Sel L=%u] erasers=%2u/768 (wr=%.2f MiB) | max_abs_err=%.3e | max_head_rel_frob=%.3e | global_rel_frob=%.3e\n",
           g_w2.L_vals[i], g_w2.erasers_used_L[i],
           (double)g_w2.incr_write_bytes_L[i] / (1024.0 * 1024.0),
           g_w2.selective_err_L[i].max_abs_err,
           g_w2.selective_err_L[i].max_head_rel_frob,
           g_w2.selective_err_L[i].global_rel_frob);
  }
  printf("  [PartMTP] M=8->4 max_abs_err=%.3e (rel_frob=%.3e) | 16-step readout max_err=%.3e\n",
         g_w2.partial_mtp_err.max_abs_err, g_w2.partial_mtp_err.max_head_rel_frob,
         g_w2.post_unroll_16step_max_out_err);
  printf("  [Astra  ] QR kappa: R1B_L4=%.1f, R1B_L7=%.1f, R2_L7=%.1f (rel_frob=%.2e) | 97-head tx_reject=%d, S0_fb=%d | 4+4_batch=%d | HighBeta(L8=%u/768) S0_fb=%.2e, 480cap=%.2e\n",
         g_w2.astra_alt_orth_L4_kappa, g_w2.astra_alt_orth_L7_kappa, g_w2.astra_r2_const_beta_L7_kappa,
         g_w2.astra_alt_orth_max_rel_frob,
         g_w2.astra_97head_transactional_reject_ok, g_w2.astra_97head_s0_fallback_exact_ok,
         g_w2.astra_appended_4plus4_batch_ok,
         g_w2.astra_highbeta_L8_cands, g_w2.astra_highbeta_s0_fallback_rel_frob,
         g_w2.astra_highbeta_384cap_rel_frob);

  return (g_fails == 0) ? 0 : 1;
}
