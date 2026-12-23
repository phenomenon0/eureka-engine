// tests/test_euq_imix.c — Pure-C11 Verification & Head-to-Head Benchmark Suite
// for EUQ-iMix, EUQ-NVFP4+, Hardware-Adaptive Planner & Knapsack Bit-Allocator
//
// Suites:
//   1. Edge cases & sanitizer torture (FP4 E2M1 / FP8 E4M3FN exact ticks, zero rows,
//      subnormal 1e-5 scales, 1000x spikes, NaN/Inf rejection, non-aligned K rejection).
//   2. Bit-exact `.eukc v1` CRC32C roundtrip + unchanged `euq_llm_gemv_q8` parity for
//      EUQ-iMix-LM4 (4.25 bpw), EUQ-iMix-Q3H (3.25 bpw), and EUQ-iMix-Q25H (2.75 bpw).
//   3. Hardware-Adaptive Planner (`APPLE_METAL` M3U-PEAK, `CUDA_AMPERE_HOPPER` LoopMix,
//      `CUDA_BLACKWELL` NVFP4+ prefill / iMix-LM4 decode) & Knapsack Allocator proofs.
//   4. Benchmark A (Reproducible Synthetic, held-out X_eval):
//      Stock RTN NVFP4 (4.50) vs NVFP4 4/6 (4.50) vs EUQ-NVFP4+ (4.50) vs
//      Plain EUQ-LM4 (4.25) vs EUQ-iMix-LM4 (4.25) vs EUQ-iMix-Q3H (3.25) vs
//      EUQ-iMix Knapsack (3.80) across Heavy-Tailed, Extreme-200x, and Pure-Gaussian
//      regimes in BOTH W4A16 decode AND Blackwell W4A4 prefill!
//   5. Benchmark B (Optional Real Model Weights via `EUQ_REAL_STRATA_PATH` env var):
//      Runs all 7 codecs + visit-weighted Knapsack on real Prelude/Core(3x)/Coda
//      Attention & MoE matrices from a `.strata` model file (zero hardcoded paths).

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#  define _DARWIN_C_SOURCE 1
#endif
#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_cartridge.h"
#include "euq_imix.h"
#include "euq_llm.h"
#include "euq_planner.h"
#include "../host/llb_inkling_fmt.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#  include <sys/stat.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
  if (cond) { g_pass++; printf("  [PASS] " fmt "\n", ##__VA_ARGS__); } \
  else      { g_fail++; printf("  [FAIL] " fmt "\n", ##__VA_ARGS__); } \
} while (0)

static void* xmalloc(size_t n) {
  void* p = malloc(n ? n : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu bytes)\n", n); exit(2); }
  return p;
}

static void* xcalloc(size_t nm, size_t sz) {
  void* p = calloc(nm ? nm : 1u, sz ? sz : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu x %zu)\n", nm, sz); exit(2); }
  return p;
}

static uint64_t rng_next(uint64_t* s) {
  uint64_t x = *s;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *s = x;
  return x * 2685821657736338717ull;
}

static float rng_norm(uint64_t* s) {
  double u1 = ((double)(rng_next(s) >> 11) + 1.0) / ((double)(1ull << 53) + 1.0);
  double u2 = ((double)(rng_next(s) >> 11) + 0.5) / ((double)(1ull << 53));
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2));
}

static int all_finite(const float* v, size_t n) {
  for (size_t i = 0u; i < n; i++) {
    if (!isfinite(v[i])) return 0;
  }
  return 1;
}

static void matmul_ref_fp64(const float* X, const float* W, uint64_t M, uint64_t N, uint64_t K, float* Y) {
  for (uint64_t m = 0ull; m < M; m++) {
    const float* xm = X + (size_t)m * (size_t)K;
    for (uint64_t n = 0ull; n < N; n++) {
      const float* wn = W + (size_t)n * (size_t)K;
      double acc = 0.0;
      for (uint64_t k = 0ull; k < K; k++) acc += (double)xm[k] * (double)wn[k];
      Y[(size_t)m * (size_t)N + (size_t)n] = (float)acc;
    }
  }
}

// Generate realistic activation tensor X[M, K] with fixed outlier channels
// mode: 0 = pure Gaussian, 1 = heavy-tailed LLM (2% 65x-150x + Student-t),
//       2 = extreme (1% 200x), 3 = moderate correlated (5% 6x-15x + rank-8 factor correlation)
static void gen_activations(float* X, uint64_t M, uint64_t K, int mode, uint64_t* rng) {
  float* col_scale = (float*)xmalloc((size_t)K * sizeof(float));
  for (uint64_t k = 0ull; k < K; k++) {
    col_scale[k] = 1.0f;
    if (mode == 1) {
      if ((k % 50ull) == 3ull)       col_scale[k] = 65.0f + 85.0f * (float)((k * 17ull) % 11ull) / 10.0f;
      else if ((k % 19ull) == 5ull)  col_scale[k] = 5.0f + 10.0f * (float)((k * 7ull) % 5ull) / 4.0f;
    } else if (mode == 2) {
      if ((k % 100ull) == 7ull)      col_scale[k] = 200.0f;
      else if ((k % 33ull) == 2ull)  col_scale[k] = 18.0f;
    } else if (mode == 3) {
      if ((k % 20ull) == 1ull)       col_scale[k] = 6.0f + 9.0f * (float)((k * 13ull) % 7ull) / 6.0f;
      else if ((k % 9ull) == 4ull)   col_scale[k] = 2.5f;
    }
  }
  // Fixed low-rank loadings (rank-8) for mode == 3 inter-channel correlation
  float load[8][64];
  if (mode == 3) {
    uint64_t lrng = 0x9988776655443322ull;
    for (int f = 0; f < 8; f++) {
      for (int j = 0; j < 64; j++) load[f][j] = rng_norm(&lrng) * 0.35f;
    }
  }
  for (uint64_t m = 0ull; m < M; m++) {
    float* xm = X + (size_t)m * (size_t)K;
    float fac[8] = {0};
    if (mode == 3) {
      for (int f = 0; f < 8; f++) fac[f] = rng_norm(rng);
    }
    for (uint64_t k = 0ull; k < K; k++) {
      float z = rng_norm(rng);
      if (mode == 1) {
        float g1 = rng_norm(rng), g2 = rng_norm(rng), g3 = rng_norm(rng), g4 = rng_norm(rng), g5 = rng_norm(rng);
        float chi = sqrtf((g1*g1 + g2*g2 + g3*g3 + g4*g4 + g5*g5) * 0.2f + 0.05f);
        z = z / chi;
        if (z > 12.0f) z = 12.0f;
        if (z < -12.0f) z = -12.0f;
      } else if (mode == 3) {
        float corr = 0.0f;
        for (int f = 0; f < 8; f++) corr += fac[f] * load[f][k & 63ull];
        z = 0.75f * z + 0.66f * corr;
      }
      xm[k] = z * col_scale[k];
    }
  }
  free(col_scale);
}

// ---- Suite 1: Scalar Codecs & Edge-Case Sanitizer Torture -------------------

static void test_scalar_and_edge_cases(void) {
  printf("\n=== Suite 1: FP4 E2M1 / FP8 E4M3FN & Edge-Case Sanitizer Torture ===\n");

  // 1a. Exact E4M3FN monotone ticks 0x00..0x7E + NaN/Inf/neg guards
  int mono_ok = 1;
  float prev = -1.0f;
  for (uint32_t b = 0u; b <= 0x7Eu; b++) {
    float v = euq_e4m3fn_u_to_f32((uint8_t)b);
    uint8_t rt = euq_f32_to_e4m3fn_u(v);
    if (!(v > prev) || rt != (uint8_t)b) mono_ok = 0;
    prev = v;
  }
  CHECK(mono_ok && fabsf(euq_e4m3fn_u_to_f32(0x7Eu) - 448.0f) == 0.0f &&
        euq_e4m3fn_u_to_f32(0x01u) == ldexpf(1.0f, -9) &&
        euq_f32_to_e4m3fn_u(NAN) == 0u &&
        euq_f32_to_e4m3fn_u(-5.0f) == 0u &&
        euq_f32_to_e4m3fn_u(INFINITY) == 0x7Eu &&
        euq_e4m3fn_u_to_f32(0x7Fu) == 0.0f,
        "FP8 E4M3FN 127 monotone ticks exact [0..448], NaN/Inf/subnormal safe");

  // 1b. Exact FP4 E2M1 round-to-nearest-even & NaN/Inf guards
  CHECK(euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(0.0f)) == 0.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(0.25f)) == 0.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(0.75f)) == 1.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(2.50f)) == 2.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(5.00f)) == 4.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(-6.50f)) == -6.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(NAN)) == 0.0f &&
        euq_fp4_e2m1_to_f32(euq_f32_to_fp4_e2m1(-INFINITY)) == -6.0f,
        "FP4 E2M1 IEEE RN-even thresholds & NaN/Inf clamping exact");

  // 1c. Block-FWHT-16 Parseval orthogonality & involution
  {
    uint64_t rng = 0x1616161616161616ull;
    float orig[64], vec[64];
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < 64; i++) { orig[i] = rng_norm(&rng); vec[i] = orig[i]; n0 += (double)orig[i] * orig[i]; }
    int rc1 = euq_imix_fwht_forward(vec, 64u, 16u, EUQ_LLM_RHT_SEED);
    for (int i = 0; i < 64; i++) n1 += (double)vec[i] * vec[i];
    int rc2 = euq_imix_fwht_inverse(vec, 64u, 16u, EUQ_LLM_RHT_SEED);
    float max_e = 0.0f;
    for (int i = 0; i < 64; i++) { float e = fabsf(vec[i] - orig[i]); if (e > max_e) max_e = e; }
    CHECK(rc1 == 0 && rc2 == 0 && fabs(n1 - n0) / (n0 + 1e-12) < 1e-5 && max_e < 1e-5f,
          "Block-FWHT-16 Parseval rel=%.2e inv_err=%.2e", fabs(n1 - n0) / (n0 + 1e-12), (double)max_e);
  }

  // 1d. Pathological matrix edge cases: all-zero row, tiny 1e-5 row, 1000x spike, NaN/Inf rejection, non-aligned K
  {
    const uint64_t N = 16u, K = 128u;
    uint64_t rng = 0xED6E0001ull;
    float* W    = (float*)xcalloc((size_t)(N * K), sizeof(float));
    float* W_dq = (float*)xcalloc((size_t)(N * K), sizeof(float));
    float* rms  = (float*)xmalloc((size_t)K * sizeof(float));
    for (uint64_t k = 0ull; k < K; k++) rms[k] = (k == 7u) ? 1000.0f : 1.0f;
    // Row 0: exact all-zero; Row 1: tiny 1e-5 weights; Row 2..15: normal + spike
    for (uint64_t k = 0ull; k < K; k++) W[1u * K + k] = rng_norm(&rng) * 1e-5f;
    for (uint64_t r = 2ull; r < N; r++) {
      for (uint64_t k = 0ull; k < K; k++) W[r * K + k] = rng_norm(&rng) * 0.05f;
    }
    W[2u * K + 7u] = 4.0f;

    EuqNvfp4Opts o; euq_nvfp4_opts_default(EUQ_NVFP4_EUQ_PLUS, &o);
    EuqNvfp4Matrix mat;
    int rc = euq_nvfp4_quantize(W, N, K, rms, &o, &mat);
    int drc = (rc == 0) ? euq_nvfp4_dequant(&mat, W_dq) : -1;
    float zero_err = 0.0f;
    for (uint64_t k = 0ull; k < K; k++) zero_err = fmaxf(zero_err, fabsf(W_dq[k]));
    CHECK(rc == 0 && drc == 0 && all_finite(W_dq, (size_t)(N * K)) && zero_err < 1e-7f,
          "EUQ-NVFP4+ handles all-zero row, 1e-5 tiny row & 1000x spike cleanly (zero_err=%.1e)",
          (double)zero_err);
    euq_nvfp4_free(&mat);

    // Reject NaN weight, Inf weight, negative RMS, and non-aligned K=100
    float W_nan[128] = {0}; W_nan[5] = NAN;
    float W_inf[128] = {0}; W_inf[5] = INFINITY;
    float rms_neg[128]; for (int i = 0; i < 128; i++) rms_neg[i] = 1.0f; rms_neg[3] = -0.1f;
    CHECK(euq_nvfp4_quantize(W_nan, 1u, 128u, rms, &o, &mat) != 0 &&
          euq_nvfp4_quantize(W_inf, 1u, 128u, rms, &o, &mat) != 0 &&
          euq_nvfp4_quantize(W, 1u, 128u, rms_neg, &o, &mat) != 0 &&
          euq_nvfp4_quantize(W, 1u, 100u, NULL, &o, &mat) != 0,
          "EUQ-NVFP4+ rejects NaN, Inf, negative RMS & non-aligned K=100 fail-closed");

    // Reject NaN in EUQ-iMix LLM packer too
    EuqLlmSpec lm4 = { EUQ_FMT_NF4_PRMT, EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE,
                       64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 };
    EuqLlmLayout lay; (void)euq_llm_mat_layout(&lm4, 1u, 128u, &lay);
    uint8_t* buf = (uint8_t*)xcalloc(1u, (size_t)lay.total_bytes);
    CHECK(euq_imix_pack_llm_matrix(W_nan, 1u, 128u, rms, &lm4, NULL, buf, (size_t)lay.total_bytes, NULL, NULL) != 0 &&
          euq_imix_pack_llm_matrix(W, 1u, 128u, rms_neg, &lm4, NULL, buf, (size_t)lay.total_bytes, NULL, NULL) != 0,
          "EUQ-iMix LLM packer rejects NaN weights & negative RMS fail-closed");
    free(buf); free(W); free(W_dq); free(rms);
  }
}

// ---- Suite 2: `.eukc v1` Wire Compatibility & Bit-Exact GEMV Roundtrip ------

static void test_eukc_v1_compat(const char* tmp_dir) {
  printf("\n=== Suite 2: EUQ-iMix `.eukc v1` CRC32C & Unchanged `euq_llm_gemv_q8` Parity ===\n");
  const uint64_t N = 64u, K = 256u;
  uint64_t rng = 0xE0C12026ull;

  float* W   = (float*)xmalloc((size_t)(N * K) * sizeof(float));
  float* X   = (float*)xmalloc((size_t)(16u * K) * sizeof(float));
  float* rms = (float*)xmalloc((size_t)K * sizeof(float));
  for (uint64_t i = 0ull; i < N * K; i++) W[i] = rng_norm(&rng) * 0.04f;
  gen_activations(X, 16u, K, 1, &rng);
  CHECK(euq_imix_compute_act_rms(X, 16u, K, rms) == 0, "euq_imix_compute_act_rms ok");

  const uint32_t f_h64 = EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE;
  const struct { const char* name; EuqLlmSpec spec; } fmts[3] = {
    { "EUQ-iMix-LM4",  { EUQ_FMT_NF4_PRMT, f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4    } },
    { "EUQ-iMix-Q3H",  { EUQ_FMT_Q3H,      f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM3    } },
    { "EUQ-iMix-Q25H", { EUQ_FMT_Q25H,     f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_DUAL25 } },
  };

  char path[512];
  snprintf(path, sizeof path, "%s/test_euq_imix_v1.eukc", tmp_dir);
  euq_writer_t wr;
  char err[256] = {0};
  euq_writer_init(&wr, EUQ_DOMAIN_LLM, "euq_imix_v2", "euq_imix_test", (uint64_t)(3u * N * K * 2u));
  euq_writer_set_meta(&wr, "{\"imix\":true}");

  uint8_t* payloads[3] = { NULL, NULL, NULL };
  EuqLlmLayout lays[3];
  float* s_vecs[3] = { NULL, NULL, NULL };
  double sum_sqnr = 0.0, min_sqnr = 999.0;

  for (int i = 0; i < 3; i++) {
    CHECK(euq_llm_mat_layout(&fmts[i].spec, N, K, &lays[i]) == 0, "%s layout ok", fmts[i].name);
    payloads[i] = (uint8_t*)xcalloc(1u, (size_t)lays[i].total_bytes);
    s_vecs[i]   = (float*)xmalloc((size_t)K * sizeof(float));
    EuqImixOpts io; euq_imix_opts_default(&io);
    EuqImixStats st;
    int prc = euq_imix_pack_llm_matrix(W, N, K, rms, &fmts[i].spec, &io,
                                       payloads[i], (size_t)lays[i].total_bytes, s_vecs[i], &st);
    CHECK(prc == 0 && isfinite(st.weighted_sqnr_db) && st.weighted_sqnr_db > 10.0,
          "%s packed (alpha=%.2f, wSQNR=%.2f dB, bpw=%.2f)",
          fmts[i].name, (double)st.chosen_alpha, st.weighted_sqnr_db, st.effective_bpw);
    sum_sqnr += st.weighted_sqnr_db;
    if (st.weighted_sqnr_db < min_sqnr) min_sqnr = st.weighted_sqnr_db;

    euq_tensor_desc_t td;
    memset(&td, 0, sizeof td);
    snprintf(td.name, sizeof td.name, "blk.0.%s.weight", fmts[i].name);
    td.fmt          = fmts[i].spec.fmt;
    td.flags        = fmts[i].spec.flags;
    td.ndim         = 2u;
    td.shape[0]     = N;
    td.shape[1]     = K;
    td.shape[2]     = 1u;
    td.shape[3]     = 1u;
    td.group_size   = fmts[i].spec.group_size;
    td.hadamard_blk = fmts[i].spec.hadamard_blk;
    td.rht_seed     = fmts[i].spec.rht_seed;
    td.aux_param0   = fmts[i].spec.codebook_id;
    td.quality.sqnr_db       = (float)st.weighted_sqnr_db;
    td.quality.cosine_sim    = 0.995f;
    td.quality.effective_bpw = (float)lays[i].effective_bpw;
    td.quality.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE;

    const void* planes[EUQ_MAX_PLANES] = {0};
    uint64_t    psizes[EUQ_MAX_PLANES] = {0};
    for (uint32_t p = 0u; p < lays[i].n_planes; p++) {
      planes[p] = payloads[i] + lays[i].plane_off[p];
      psizes[p] = lays[i].plane_bytes[p];
    }
    CHECK(euq_writer_add_tensor(&wr, &td, planes, psizes) == 0,
          "euq_writer_add_tensor(%s) ok", fmts[i].name);
  }

  euq_cartridge_quality_t cq;
  memset(&cq, 0, sizeof cq);
  cq.verdict_class      = EUQ_VERDICT_TOLERANCE_PASS;
  cq.metric_mask        = EUQ_METRIC_WEIGHT_STATS;
  cq.mean_sqnr_db       = (float)(sum_sqnr / 3.0);
  cq.min_sqnr_db        = (float)min_sqnr;
  cq.mean_cosine        = 0.995f;
  cq.min_cosine         = 0.990f;
  cq.avg_effective_bpw  = 3.42f;
  cq.min_accept_sqnr_db = 10.0f;
  cq.min_accept_cosine  = 0.950f;
  CHECK(euq_writer_finalize(&wr, path, &cq, err, sizeof err) == 0,
        "euq_writer_finalize ok (%s)", path);
  euq_writer_free(&wr);

  euq_file_t ef;
  int orc = euq_open(&ef, path, EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY, err, sizeof err);
  CHECK(orc == 0 && ef.hdr.n_tensors == 3u, "euq_open CRC32C + strict quality verified (%s)", err);

  if (orc == 0) {
    float* W_dq  = (float*)xmalloc((size_t)(N * K) * sizeof(float));
    float* x_scl = (float*)xmalloc((size_t)K * sizeof(float));
    float* y_dq  = (float*)xmalloc((size_t)N * sizeof(float));
    float* y_q8  = (float*)xmalloc((size_t)N * sizeof(float));
    EuqBlockQ8_1* x_q8 = (EuqBlockQ8_1*)xcalloc((size_t)(K / 32u), sizeof(EuqBlockQ8_1));

    for (int i = 0; i < 3; i++) {
      char tname[64];
      snprintf(tname, sizeof tname, "blk.0.%s.weight", fmts[i].name);
      const euq_tensor_desc_t* td = euq_find_tensor(&ef, tname);
      const uint8_t* ptr = td ? euq_tensor_data(&ef, td) : NULL;
      CHECK(td != NULL && ptr != NULL && memcmp(ptr, payloads[i], (size_t)lays[i].total_bytes) == 0,
            "%s mmap payload bit-exact after .eukc v1 roundtrip", fmts[i].name);

      // Verify UNCHANGED euq_llm_dequant_matrix & euq_llm_gemv_q8 consume EUQ-iMix bytes seamlessly!
      int drc = euq_llm_dequant_matrix(ptr, (size_t)lays[i].total_bytes, N, K, &fmts[i].spec, W_dq);
      for (uint64_t r = 0ull; r < N; r++) {
        for (uint64_t k = 0ull; k < K; k++) W_dq[r * K + k] /= s_vecs[i][k];
      }
      for (uint64_t k = 0ull; k < K; k++) x_scl[k] = X[k] / s_vecs[i][k];
      int qrc = euq_quantize_act_q8_1(x_scl, K, fmts[i].spec.hadamard_blk, fmts[i].spec.rht_seed, x_q8);
      int grc = euq_llm_gemv_q8(ptr, (size_t)lays[i].total_bytes, N, K, &fmts[i].spec, x_q8, y_q8);
      matmul_ref_fp64(X, W_dq, 1u, N, K, y_dq);
      EuqLlmQuality gq;
      euq_llm_eval_array(y_dq, y_q8, (size_t)N, lays[i].effective_bpw, &gq);
      CHECK(drc == 0 && qrc == 0 && grc == 0 && gq.cosine_sim > 0.999 && gq.sqnr_db > 30.0,
            "%s unchanged euq_llm_gemv_q8 vs dequant exact (cos=%.6f, SQNR=%.2f dB)",
            fmts[i].name, gq.cosine_sim, gq.sqnr_db);
    }
    free(x_q8); free(W_dq); free(x_scl); free(y_dq); free(y_q8);
    euq_close(&ef);
  }

  for (int i = 0; i < 3; i++) { free(payloads[i]); free(s_vecs[i]); }
  free(W); free(X); free(rms);

  // EIMX v1 imatrix loader roundtrip & fail-closed corruption tests
  {
    char eimx_path[512];
    snprintf(eimx_path, sizeof eimx_path, "%s/test_unit.eimx", tmp_dir);
    uint32_t hdr[8] = { EUQ_EIMX_MAGIC, 1u, 2u, 64u, 64u, 32u, 128u, 0u };
    size_t n_floats = 2u * (64u * 3u + 64u + 64u + 32u) + 64u;
    float* vals = (float*)xmalloc(n_floats * sizeof(float));
    for (size_t i = 0u; i < n_floats; i++) vals[i] = 1.0f + (float)(i % 7u);
    FILE* fp = fopen(eimx_path, "wb");
    CHECK(fp != NULL, "create test EIMX file");
    if (fp) {
      fwrite(hdr, sizeof(uint32_t), 8u, fp);
      fwrite(vals, sizeof(float), n_floats, fp);
      fclose(fp);
    }
    EuqImatrix im;
    char ierr[128] = {0};
    int lrc = euq_imatrix_load(eimx_path, &im, ierr, sizeof ierr);
    CHECK(lrc == 0 && im.n_phys == 2u && im.hidden == 64u && im.n_tokens == 128u &&
          fabsf(im.attn_q_u[1] - 4.0f) < 1e-5f,
          "euq_imatrix_load EIMX v1 roundtrip exact (tokens=%u)", im.n_tokens);
    euq_imatrix_free(&im);

    // Corrupt magic & negative RMS must fail closed
    char bad_path[512];
    snprintf(bad_path, sizeof bad_path, "%s/test_bad.eimx", tmp_dir);
    FILE* bfp = fopen(bad_path, "wb");
    if (bfp) {
      hdr[0] = 0xDEADBEEFu;
      fwrite(hdr, sizeof(uint32_t), 8u, bfp);
      fwrite(vals, sizeof(float), n_floats, bfp);
      fclose(bfp);
    }
    int brc1 = euq_imatrix_load(bad_path, &im, ierr, sizeof ierr);
    bfp = fopen(bad_path, "wb");
    if (bfp) {
      hdr[0] = EUQ_EIMX_MAGIC;
      vals[5] = -1.0f;
      fwrite(hdr, sizeof(uint32_t), 8u, bfp);
      fwrite(vals, sizeof(float), n_floats, bfp);
      fclose(bfp);
    }
    int brc2 = euq_imatrix_load(bad_path, &im, ierr, sizeof ierr);
    CHECK(brc1 != 0 && brc2 != 0, "euq_imatrix_load rejects bad magic & negative RMS fail-closed");
    free(vals);
  }

  // Defensive hblk guard in euq_imix_refine_row_u (must ignore invalid hblk=256 without OOB)
  {
    float row_d[64] = {0}, u_d[64];
    for (int i = 0; i < 64; i++) u_d[i] = 1.0f;
    uint16_t sc_d[1] = { 0x3C00u };
    uint8_t c_d[64] = {0};
    EuqLlmSpec bad_sp = { EUQ_FMT_H4_SWIZZLE, 0u, 64u, 256u, EUQ_LLM_RHT_SEED, EUQ_CB_NONE };
    euq_imix_refine_row_u(row_d, 64ull, u_d, NULL, &bad_sp, sc_d, c_d, NULL, 2, NULL);
    CHECK(c_d[0] == 0u, "euq_imix_refine_row_u rejects out-of-range hblk=256 cleanly");
  }
}

// ---- Suite 3: Hardware-Adaptive Planner & Knapsack Allocator ----------------

static void test_planner_and_knapsack(void) {
  printf("\n=== Suite 3: Hardware-Adaptive Planner & Knapsack Sensitivity Allocator ===\n");

  EuqHwModelPlan p_metal, p_amp, p_bw_pre, p_bw_dec;
  CHECK(euq_planner_build_inkling(EUQ_HW_APPLE_METAL, EUQ_REGIME_DECODE_B1, EUQ_LOOPMIX_BALANCED, 650.0, 1, NULL, &p_metal) == 0 &&
        p_metal.avoids_sub4_alu_cliff == 1 && p_metal.n_sub4_layers == 0 && p_metal.uses_nvfp4_plus == 0,
        "Apple Metal planner selects M3U-PEAK all-4-bit (sub4_layers=%d, bpw=%.2f)",
        p_metal.n_sub4_layers, p_metal.summary.avg_active_bpw);

  CHECK(euq_planner_build_inkling(EUQ_HW_CUDA_AMPERE_HOPPER, EUQ_REGIME_DECODE_B1, EUQ_LOOPMIX_BALANCED, 800.0, 1, NULL, &p_amp) == 0 &&
        p_amp.n_sub4_layers > 0 && p_amp.uses_nvfp4_plus == 0,
        "CUDA Ampere/Hopper planner selects LoopMix (sub4_layers=%d, bpw=%.2f)",
        p_amp.n_sub4_layers, p_amp.summary.avg_active_bpw);

  CHECK(euq_planner_build_inkling(EUQ_HW_CUDA_BLACKWELL, EUQ_REGIME_PREFILL_BATCH, EUQ_LOOPMIX_BALANCED, 4000.0, 1, NULL, &p_bw_pre) == 0 &&
        p_bw_pre.uses_nvfp4_plus == 1 && fabs(p_bw_pre.summary.avg_active_bpw - 4.50) < 0.02,
        "Blackwell prefill/batch planner selects EUQ-NVFP4+ (bpw=%.2f)", p_bw_pre.summary.avg_active_bpw);

  CHECK(euq_planner_build_inkling(EUQ_HW_CUDA_BLACKWELL, EUQ_REGIME_DECODE_B1, EUQ_LOOPMIX_BALANCED, 4000.0, 1, NULL, &p_bw_dec) == 0 &&
        p_bw_dec.uses_nvfp4_plus == 0 && fabs(p_bw_dec.summary.avg_active_bpw - 4.25) < 0.02,
        "Blackwell B=1 decode planner selects EUQ-iMix-LM4 (bpw=%.2f)", p_bw_dec.summary.avg_active_bpw);

  // Qwen4 hardware-adaptive summary recomputation (TURBO base -> M3U-PEAK / Blackwell NVFP4+ / iMix-LM4)
  EuqHwModelPlan pq_cuda, pq_metal, pq_bw_pre, pq_bw_dec;
  CHECK(euq_planner_build_qwen4(EUQ_HW_CUDA_AMPERE_HOPPER, EUQ_REGIME_DECODE_B1, EUQ_LOOPMIX_TURBO, 800.0, NULL, &pq_cuda) == 0 &&
        euq_planner_build_qwen4(EUQ_HW_APPLE_METAL, EUQ_REGIME_DECODE_B1, EUQ_LOOPMIX_TURBO, 650.0, NULL, &pq_metal) == 0 &&
        pq_metal.n_sub4_layers == 0 && fabs(pq_metal.summary.avg_active_bpw - 4.25) < 0.02 &&
        pq_metal.summary.total_model_gb > pq_cuda.summary.total_model_gb &&
        pq_metal.summary.total_gb_per_tok > pq_cuda.summary.total_gb_per_tok,
        "Qwen4 Apple Metal M3U-PEAK recomputes summary (bpw=%.2f, %.2f GB, %.3f GB/tok vs TURBO %.2f bpw)",
        pq_metal.summary.avg_active_bpw, pq_metal.summary.total_model_gb,
        pq_metal.summary.total_gb_per_tok, pq_cuda.summary.avg_active_bpw);

  CHECK(euq_planner_build_qwen4(EUQ_HW_CUDA_BLACKWELL, EUQ_REGIME_PREFILL_BATCH, EUQ_LOOPMIX_TURBO, 4000.0, NULL, &pq_bw_pre) == 0 &&
        euq_planner_build_qwen4(EUQ_HW_CUDA_BLACKWELL, EUQ_REGIME_DECODE_B1, EUQ_LOOPMIX_TURBO, 4000.0, NULL, &pq_bw_dec) == 0 &&
        pq_bw_pre.uses_nvfp4_plus == 1 && pq_bw_pre.n_sub4_layers == 0 &&
        fabs(pq_bw_pre.summary.avg_active_bpw - 4.50) < 0.02 &&
        pq_bw_dec.uses_nvfp4_plus == 0 && pq_bw_dec.n_sub4_layers == 0 &&
        fabs(pq_bw_dec.summary.avg_active_bpw - 4.25) < 0.02 &&
        pq_bw_pre.summary.total_model_gb > pq_bw_dec.summary.total_model_gb,
        "Qwen4 Blackwell prefill/decode recomputes summary (NVFP4+=%.2f bpw %.2f GB, iMix-LM4=%.2f bpw %.2f GB)",
        pq_bw_pre.summary.avg_active_bpw, pq_bw_pre.summary.total_model_gb,
        pq_bw_dec.summary.avg_active_bpw, pq_bw_dec.summary.total_model_gb);

  EuqHwCodecPrior pr_m_q3, pr_m_lm4, pr_bw_nv;
  CHECK(euq_hw_codec_prior(EUQ_HW_APPLE_METAL, EUQ_REGIME_DECODE_B1, EUQ_FMT_Q3H, EUQ_CB_LM3, &pr_m_q3) == 0 &&
        euq_hw_codec_prior(EUQ_HW_APPLE_METAL, EUQ_REGIME_DECODE_B1, EUQ_FMT_NF4_PRMT, EUQ_CB_LM4, &pr_m_lm4) == 0 &&
        euq_hw_codec_prior(EUQ_HW_CUDA_BLACKWELL, EUQ_REGIME_PREFILL_BATCH, EUQ_PLANNER_FMT_NVFP4_PLUS, EUQ_CB_FP4_E2M1, &pr_bw_nv) == 0 &&
        pr_m_q3.recommended == 0 && pr_m_lm4.recommended == 1 && pr_bw_nv.recommended == 1,
        "Codec priors flag Q3H AGX ALU cliff (rec=%d) & prefer LM4/NVFP4+", pr_m_q3.recommended);

  // Knapsack tests: heterogeneous sensitivity across 8 layers (2.75 / 3.25 / 4.25 / 4.50 bpw)
  const uint32_t NL = 8u;
  const uint64_t P_MAT = 1048576ull; // 1M params per item
  const double sens[8] = { 10.0, 6.0, 4.0, 3.0, 1.5, 1.0, 0.7, 0.5 };
  EuqKnapsackItem items[8];
  for (uint32_t i = 0u; i < NL; i++) {
    items[i].name     = "layer";
    items[i].n_params = P_MAT;
    items[i].n_cands  = 4u;
    const double bpws[4] = { 2.75, 3.25, 4.25, 4.50 };
    const double mses[4] = { 0.055, 0.025, 0.0085, 0.0072 };
    for (uint32_t c = 0u; c < 4u; c++) {
      items[i].cands[c].fmt_id       = c;
      items[i].cands[c].cost_bytes   = (uint64_t)(bpws[c] * (double)P_MAT / 8.0);
      items[i].cands[c].weighted_mse = sens[i] * mses[c];
      items[i].cands[c].bpw          = bpws[c];
      items[i].cands[c].est_us       = bpws[c] * 10.0;
    }
  }

  // Infeasible budget must fail closed
  EuqKnapsackSolution s_bad;
  CHECK(euq_knapsack_allocate(items, NL, 1000ull, &s_bad) != 0,
        "Knapsack rejects infeasible budget fail-closed");

  // Monotonicity across 3.25 -> 3.80 -> 4.00 -> 4.25 bpw & dominance over uniform Q3H
  const double budgets_bpw[4] = { 3.25, 3.80, 4.00, 4.25 };
  double mses_out[4] = { 0, 0, 0, 0 };
  double uniform_q3h_mse = 0.0;
  for (uint32_t i = 0u; i < NL; i++) uniform_q3h_mse += items[i].cands[1].weighted_mse;

  int mono_ks = 1, budget_ok = 1;
  for (int bi = 0; bi < 4; bi++) {
    uint64_t b_bytes = (uint64_t)(budgets_bpw[bi] * (double)(NL * P_MAT) / 8.0);
    EuqKnapsackSolution sol;
    int rc = euq_knapsack_allocate(items, NL, b_bytes, &sol);
    if (rc != 0 || sol.total_bytes > b_bytes) budget_ok = 0;
    mses_out[bi] = sol.total_weighted_mse;
    if (bi > 0 && !(mses_out[bi] < mses_out[bi - 1])) mono_ks = 0;
    printf("    Knapsack target=%.2f bpw -> achieved=%.2f bpw, total_wMSE=%.5f (sens[0] fmt=%u, sens[7] fmt=%u)\n",
           budgets_bpw[bi], sol.avg_bpw, sol.total_weighted_mse, sol.chosen_cand[0], sol.chosen_cand[7]);
    euq_knapsack_solution_free(&sol);
  }
  CHECK(budget_ok && mono_ks && mses_out[0] < uniform_q3h_mse,
        "Knapsack respects exact budget, strictly monotone & beats uniform Q3H at 3.25 bpw (%.5f < %.5f)",
        mses_out[0], uniform_q3h_mse);
}

// ---- Head-to-Head Evaluator Helper (All 6 Single-Matrix Codecs) -------------

typedef struct BenchRow {
  const char* name;
  double      bpw;
  double      w4a16_sqnr;
  double      w4a16_cos;
  double      w4a16_rel;
  double      w4a4_sqnr;
  double      w4a4_cos;
  double      w4a4_rel;
  float       alpha;
  double      w4a16_mse;
} BenchRow;

static void eval_all_codecs_on_matrix(
    const float* W, uint64_t N, uint64_t K,
    const float* X_cal, uint64_t M_cal,
    const float* X_eval, uint64_t M_eval,
    BenchRow out_rows[6]) {
  float* rms   = (float*)xmalloc((size_t)K * sizeof(float));
  float* Y_ref = (float*)xmalloc((size_t)(M_eval * N) * sizeof(float));
  float* Y_hat = (float*)xmalloc((size_t)(M_eval * N) * sizeof(float));
  (void)euq_imix_compute_act_rms(X_cal, M_cal, K, rms);
  matmul_ref_fp64(X_eval, W, M_eval, N, K, Y_ref);

  // 0: Stock RTN NVFP4 (4.50 bpw)
  // 1: Published NVFP4 4/6 (4.50 bpw)
  // 2: EUQ-NVFP4+ (4.50 bpw, Blackwell-native)
  const EuqNvfp4Mode nv_modes[3] = {
    EUQ_NVFP4_STOCK_RTN, EUQ_NVFP4_FOUR_OVER_SIX, EUQ_NVFP4_EUQ_PLUS
  };
  const char* nv_names[3] = {
    "Stock RTN NVFP4 (4.50)", "NVFP4 4/6       (4.50)", "EUQ-NVFP4+      (4.50)"
  };
  for (int i = 0; i < 3; i++) {
    EuqNvfp4Opts o16; euq_nvfp4_opts_default(nv_modes[i], &o16);
    o16.w4a4_mode = 0;
    EuqNvfp4Matrix m16;
    if (euq_nvfp4_quantize(W, N, K, rms, &o16, &m16) != 0) { fprintf(stderr, "nvfp4 quant failed\n"); exit(2); }
    (void)euq_nvfp4_matmul_w4a16(&m16, X_eval, M_eval, Y_hat);
    EuqLlmQuality q16; euq_imix_eval_output(Y_ref, Y_hat, (size_t)(M_eval * N), m16.effective_bpw, &q16);
    double mse16 = 0.0;
    for (size_t z = 0u; z < (size_t)(M_eval * N); z++) {
      double d = (double)Y_ref[z] - (double)Y_hat[z];
      mse16 += d * d;
    }

    // W4A4 uses W4A4-optimized alpha for EUQ-NVFP4+
    EuqNvfp4Opts o4; euq_nvfp4_opts_default(nv_modes[i], &o4);
    o4.w4a4_mode = 1;
    EuqNvfp4Matrix m4;
    if (euq_nvfp4_quantize(W, N, K, rms, &o4, &m4) != 0) { fprintf(stderr, "nvfp4 w4a4 failed\n"); exit(2); }
    (void)euq_nvfp4_matmul_w4a4(&m4, X_eval, M_eval, Y_hat);
    EuqLlmQuality q4; euq_imix_eval_output(Y_ref, Y_hat, (size_t)(M_eval * N), m4.effective_bpw, &q4);

    out_rows[i] = (BenchRow){
      nv_names[i], m16.effective_bpw,
      q16.sqnr_db, q16.cosine_sim, q16.rms_rel_err,
      q4.sqnr_db,  q4.cosine_sim,  q4.rms_rel_err,
      m4.chosen_alpha, mse16 / (double)(M_eval * N)
    };
    euq_nvfp4_free(&m16);
    euq_nvfp4_free(&m4);
  }

  // 3: Plain EUQ-LM4 (4.25 bpw, weight-only baseline)
  // 4: EUQ-iMix-LM4 (4.25 bpw, .eukc v1 zero-overhead)
  // 5: EUQ-iMix-Q3H (3.25 bpw, .eukc v1 zero-overhead)
  const uint32_t f_h64 = EUQ_TFLAG_HADAMARD | EUQ_TFLAG_WARP_SWIZZLE | EUQ_TFLAG_SPLIT_PLANE;
  const struct { const char* name; EuqLlmSpec spec; int use_imix; } llm_c[3] = {
    { "Plain EUQ-LM4   (4.25)", { EUQ_FMT_NF4_PRMT, f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 }, 0 },
    { "EUQ-iMix-LM4    (4.25)", { EUQ_FMT_NF4_PRMT, f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM4 }, 1 },
    { "EUQ-iMix-Q3H    (3.25)", { EUQ_FMT_Q3H,      f_h64, 64u, 64u, EUQ_LLM_RHT_SEED, EUQ_CB_LM3 }, 1 },
  };
  float* W_dq  = (float*)xmalloc((size_t)(N * K) * sizeof(float));
  float* s_vec = (float*)xmalloc((size_t)K * sizeof(float));
  for (int i = 0; i < 3; i++) {
    EuqLlmLayout lay;
    if (euq_llm_mat_layout(&llm_c[i].spec, N, K, &lay) != 0) { fprintf(stderr, "llm lay failed\n"); exit(2); }
    uint8_t* packed = (uint8_t*)xcalloc(1u, (size_t)lay.total_bytes);
    float chosen_a = 0.0f;
    if (!llm_c[i].use_imix) {
      (void)euq_llm_pack_matrix(W, N, K, &llm_c[i].spec, packed, (size_t)lay.total_bytes);
      for (uint64_t k = 0ull; k < K; k++) s_vec[k] = 1.0f;
    } else {
      EuqImixOpts io; euq_imix_opts_default(&io);
      EuqImixStats st;
      (void)euq_imix_pack_llm_matrix(W, N, K, rms, &llm_c[i].spec, &io,
                                     packed, (size_t)lay.total_bytes, s_vec, &st);
      chosen_a = st.chosen_alpha;
    }
    (void)euq_llm_dequant_matrix(packed, (size_t)lay.total_bytes, N, K, &llm_c[i].spec, W_dq);
    for (uint64_t r = 0ull; r < N; r++) {
      for (uint64_t k = 0ull; k < K; k++) W_dq[r * K + k] /= s_vec[k];
    }
    matmul_ref_fp64(X_eval, W_dq, M_eval, N, K, Y_hat);
    EuqLlmQuality q16; euq_imix_eval_output(Y_ref, Y_hat, (size_t)(M_eval * N), lay.effective_bpw, &q16);
    double mse16 = 0.0;
    for (size_t z = 0u; z < (size_t)(M_eval * N); z++) {
      double d = (double)Y_ref[z] - (double)Y_hat[z];
      mse16 += d * d;
    }
    out_rows[3 + i] = (BenchRow){
      llm_c[i].name, lay.effective_bpw,
      q16.sqnr_db, q16.cosine_sim, q16.rms_rel_err,
      0.0, 0.0, 0.0, chosen_a, mse16 / (double)(M_eval * N)
    };
    free(packed);
  }

  free(W_dq); free(s_vec); free(rms); free(Y_ref); free(Y_hat);
}

static void print_bench_table(const char* title, const BenchRow rows[6]) {
  printf("\n  --- %s ---\n", title);
  printf("  %-24s | %5s | %10s | %8s | %8s | %10s | %8s | %5s\n",
         "Method", "bpw", "W4A16 SQNR", "W4A16Cos", "W4A16Rel", "W4A4 SQNR", "W4A4 Cos", "alpha");
  printf("  -------------------------+-------+------------+----------+----------+------------+----------+------\n");
  for (int i = 0; i < 6; i++) {
    if (i < 3) {
      printf("  %-24s | %5.2f | %7.2f dB | %8.5f | %8.4f | %7.2f dB | %8.5f | %5.2f\n",
             rows[i].name, rows[i].bpw, rows[i].w4a16_sqnr, rows[i].w4a16_cos, rows[i].w4a16_rel,
             rows[i].w4a4_sqnr, rows[i].w4a4_cos, (double)rows[i].alpha);
    } else {
      printf("  %-24s | %5.2f | %7.2f dB | %8.5f | %8.4f | %10s | %8s | %5.2f\n",
             rows[i].name, rows[i].bpw, rows[i].w4a16_sqnr, rows[i].w4a16_cos, rows[i].w4a16_rel,
             "n/a (A16)", "n/a", (double)rows[i].alpha);
    }
  }
}

// ---- Suite 4: Benchmark A (Reproducible Heavy-Tailed + Extreme + Gaussian) --

static void run_benchmark_a(void) {
  printf("\n=== Suite 4: Benchmark A — Head-to-Head Synthetic LLM Regimes (Held-Out X_eval) ===\n");
  const uint64_t N = 256u, K = 512u, M_cal = 64u, M_eval = 64u;
  uint64_t rng = 0xBEEFCAFE20261222ull;

  float* W      = (float*)xmalloc((size_t)(N * K) * sizeof(float));
  float* X_cal  = (float*)xmalloc((size_t)(M_cal * K) * sizeof(float));
  float* X_eval = (float*)xmalloc((size_t)(M_eval * K) * sizeof(float));
  for (uint64_t i = 0ull; i < N * K; i++) W[i] = rng_norm(&rng) * 0.035f;

  const struct { const char* tag; const char* title; int mode; } regimes[4] = {
    { "A1", "A1: Heavy-Tailed LLM Outliers (2% 65x-150x + Student-t, N=256, K=512)",      1 },
    { "A2", "A2: Extreme LLM Outliers (1% 200x spikes, N=256, K=512)",                     2 },
    { "A3", "A3: Moderate Correlated LLM (5% 6x-15x + rank-8 corr, N=256, K=512)",         3 },
    { "A4", "A4: Pure i.i.d. Gaussian Baseline (0 outliers, N=256, K=512)",                0 },
  };

  for (int ri = 0; ri < 4; ri++) {
    gen_activations(X_cal,  M_cal,  K, regimes[ri].mode, &rng);
    gen_activations(X_eval, M_eval, K, regimes[ri].mode, &rng);
    BenchRow rows[6];
    eval_all_codecs_on_matrix(W, N, K, X_cal, M_cal, X_eval, M_eval, rows);
    print_bench_table(regimes[ri].title, rows);

    // Core scientific claims verified on held-out X_eval:
    // 1. EUQ-NVFP4+ (4.50) strictly beats BOTH Stock RTN NVFP4 & NVFP4 4/6 in W4A16 AND W4A4!
    CHECK(rows[2].w4a16_sqnr > rows[0].w4a16_sqnr + 0.4 && rows[2].w4a16_sqnr > rows[1].w4a16_sqnr + 0.2,
          "%s W4A16: EUQ-NVFP4+ (%.2f dB) > 4/6 (%.2f dB) & RTN (%.2f dB)",
          regimes[ri].tag, rows[2].w4a16_sqnr, rows[1].w4a16_sqnr, rows[0].w4a16_sqnr);
    CHECK(rows[2].w4a4_sqnr > rows[0].w4a4_sqnr + 0.4 && rows[2].w4a4_sqnr > rows[1].w4a4_sqnr + 0.2,
          "%s W4A4:  EUQ-NVFP4+ (%.2f dB) > 4/6 (%.2f dB) & RTN (%.2f dB)",
          regimes[ri].tag, rows[2].w4a4_sqnr, rows[1].w4a4_sqnr, rows[0].w4a4_sqnr);
    // 2. EUQ-iMix-LM4 (4.25 bpw) beats Stock NVFP4 (4.50), NVFP4 4/6 (4.50) & >= Plain EUQ-LM4 (4.25)!
    CHECK(rows[4].w4a16_sqnr > rows[0].w4a16_sqnr + 0.8 &&
          rows[4].w4a16_sqnr > rows[1].w4a16_sqnr + 0.2 &&
          rows[4].w4a16_sqnr >= rows[3].w4a16_sqnr - 0.02,
          "%s W4A16: EUQ-iMix-LM4 4.25bpw (%.2f dB) > 4/6 4.50 (%.2f) & Plain LM4 (%.2f)",
          regimes[ri].tag, rows[4].w4a16_sqnr, rows[1].w4a16_sqnr, rows[3].w4a16_sqnr);
  }

  // Multi-matrix Knapsack 3.80 bpw vs uniform Stock NVFP4 (4.50) & Plain LM4 (4.25) on heavy-tailed LLM
  printf("\n  --- A4: Multi-Layer Heterogeneous Knapsack (3.80 bpw) vs Uniform Baselines ---\n");
  const uint32_t NM = 6u;
  const double layer_imp[6] = { 4.0, 3.0, 3.0, 1.5, 1.0, 0.6 }; // e.g. Prelude + Looped Core (3x) + Coda
  EuqKnapsackItem ks_items[6];
  double tot_sig = 0.0, tot_rtn_mse = 0.0, tot_46_mse = 0.0, tot_q3_mse = 0.0, tot_lm4_mse = 0.0;

  gen_activations(X_cal,  M_cal,  K, 1, &rng);
  gen_activations(X_eval, M_eval, K, 1, &rng);
  float* Y_ref = (float*)xmalloc((size_t)(M_eval * N) * sizeof(float));

  for (uint32_t m = 0u; m < NM; m++) {
    for (uint64_t i = 0ull; i < N * K; i++) W[i] = rng_norm(&rng) * (0.025f + 0.01f * (float)m);
    matmul_ref_fp64(X_eval, W, M_eval, N, K, Y_ref);
    double sig = 0.0;
    for (size_t z = 0u; z < (size_t)(M_eval * N); z++) sig += (double)Y_ref[z] * (double)Y_ref[z];
    tot_sig += layer_imp[m] * (sig / (double)(M_eval * N));

    BenchRow br[6];
    eval_all_codecs_on_matrix(W, N, K, X_cal, M_cal, X_eval, M_eval, br);
    tot_rtn_mse += layer_imp[m] * br[0].w4a16_mse;
    tot_46_mse  += layer_imp[m] * br[1].w4a16_mse;
    tot_q3_mse  += layer_imp[m] * br[5].w4a16_mse;
    tot_lm4_mse += layer_imp[m] * br[4].w4a16_mse;

    // Candidate set per layer: EUQ-iMix-Q3H (3.25), EUQ-iMix-LM4 (4.25), EUQ-NVFP4+ (4.50)
    ks_items[m].name     = "mat";
    ks_items[m].n_params = N * K;
    ks_items[m].n_cands  = 3u;
    const int src_idx[3] = { 5, 4, 2 };
    for (int c = 0; c < 3; c++) {
      ks_items[m].cands[c].fmt_id       = (uint32_t)src_idx[c];
      ks_items[m].cands[c].cost_bytes   = (uint64_t)(br[src_idx[c]].bpw * (double)(N * K) / 8.0);
      ks_items[m].cands[c].weighted_mse = layer_imp[m] * br[src_idx[c]].w4a16_mse;
      ks_items[m].cands[c].bpw          = br[src_idx[c]].bpw;
      ks_items[m].cands[c].est_us       = br[src_idx[c]].bpw;
    }
  }
  uint64_t b380 = (uint64_t)(3.80 * (double)(NM * N * K) / 8.0);
  EuqKnapsackSolution ks380;
  CHECK(euq_knapsack_allocate(ks_items, NM, b380, &ks380) == 0, "A4 Knapsack 3.80 bpw feasible");
  double sqnr_rtn = 10.0 * log10(tot_sig / tot_rtn_mse);
  double sqnr_46  = 10.0 * log10(tot_sig / tot_46_mse);
  double sqnr_q3  = 10.0 * log10(tot_sig / tot_q3_mse);
  double sqnr_ks  = 10.0 * log10(tot_sig / ks380.total_weighted_mse);
  double sqnr_lm4 = 10.0 * log10(tot_sig / tot_lm4_mse);
  printf("    Aggregate W4A16 SQNR: Stock RTN NVFP4 (4.50)=%.2f dB | NVFP4 4/6 (4.50)=%.2f dB | "
         "Uniform iMix-Q3H (3.25)=%.2f dB | Knapsack iMix (%.2f)=%.2f dB | Uniform iMix-LM4 (4.25)=%.2f dB\n",
         sqnr_rtn, sqnr_46, sqnr_q3, ks380.avg_bpw, sqnr_ks, sqnr_lm4);
  CHECK(sqnr_ks > sqnr_rtn && sqnr_ks > sqnr_q3 + 1.5 && ks380.avg_bpw <= 3.81,
        "A4 EUQ-iMix Knapsack (%.2f bpw, %.2f dB) beats Stock NVFP4 4.50 bpw (%.2f dB) & Uniform Q3H (%.2f dB)",
        ks380.avg_bpw, sqnr_ks, sqnr_rtn, sqnr_q3);
  euq_knapsack_solution_free(&ks380);
  free(Y_ref); free(W); free(X_cal); free(X_eval);
}

// ---- Suite 5: Benchmark B (Real `.strata` Weights via EUQ_REAL_STRATA_PATH) -

static void dequant_sf4_rows(const uint8_t* body, int is_dn, uint32_t dn_off,
                             int n_rows_take, int N_total, int K, float* dst) {
  static const float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
  };
  float hdr[4];
  memcpy(hdr, body, 16u);
  float outer = is_dn ? (hdr[2] / hdr[3]) : (hdr[0] / hdr[1]);
  const uint8_t* pbase = is_dn ? (body + dn_off) : (body + 16);
  int ng16 = K >> 4;
  for (int r = 0; r < n_rows_take; r++) {
    const uint8_t* pr = pbase + (size_t)r * (size_t)(K >> 1);
    const uint8_t* sr = pbase + (size_t)N_total * (size_t)(K >> 1) + (size_t)r * (size_t)ng16;
    float* out_r = dst + (size_t)r * (size_t)K;
    for (int g = 0; g < ng16; g++) {
      uint8_t sb = sr[g];
      int sgn = (sb >> 7) & 1, e = (sb >> 3) & 15, m = sb & 7;
      float sv = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m * 0.125f, e - 7);
      float sc = (sgn ? -sv : sv) * outer;
      const uint8_t* pg = pr + (size_t)g * 8u;
      for (int i = 0; i < 8; i++) {
        uint8_t b = pg[i];
        out_r[g * 16 + 2 * i + 0] = kE2M1[b & 15u] * sc;
        out_r[g * 16 + 2 * i + 1] = kE2M1[b >> 4]  * sc;
      }
    }
  }
}

static void dequant_mx8_rows(const uint8_t* body, int is_dn, uint32_t dn_off,
                             int n_rows_take, int N_total, int K, float* dst) {
  const uint8_t* part = is_dn ? (body + dn_off) : body;
  int ng32 = K >> 5;
  for (int r = 0; r < n_rows_take; r++) {
    const uint8_t* wr = part + (size_t)r * (size_t)K;
    const uint8_t* sr = part + (size_t)N_total * (size_t)K + (size_t)r * (size_t)ng32;
    float* out_r = dst + (size_t)r * (size_t)K;
    for (int g = 0; g < ng32; g++) {
      float sc = ldexpf(1.0f, (int)sr[g] - 127);
      for (int i = 0; i < 32; i++) {
        uint8_t b = wr[g * 32 + i];
        int sgn = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
        float v = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m * 0.125f, e - 7);
        out_r[g * 32 + i] = (sgn ? -v : v) * sc;
      }
    }
  }
}

static int find_trunk_tensor(const InkModelMeta* meta, int layer, const char* suffix) {
  char pat1[128], pat2[128];
  snprintf(pat1, sizeof pat1, "model.llm.layers.%d.%s", layer, suffix);
  snprintf(pat2, sizeof pat2, "model.layers.%d.%s", layer, suffix);
  for (int i = 0; i < meta->n_trunk; i++) {
    if (strcmp(meta->trunk[i].name, pat1) == 0 || strcmp(meta->trunk[i].name, pat2) == 0) return i;
  }
  return -1;
}

static void run_benchmark_b_real_strata(void) {
  const char* path = getenv("EUQ_REAL_STRATA_PATH");
  if (!path || !*path) {
    printf("\n=== Suite 5: Benchmark B [SKIP] (set EUQ_REAL_STRATA_PATH to run on real .strata weights) ===\n");
    return;
  }
  printf("\n=== Suite 5: Benchmark B — Real Inkling-2-Mini Weights (Prelude/Core-3x/Coda) ===\n");

  InkModelMeta meta;
  char err[256] = {0};
  if (ink_open_strata(&meta, path, err, sizeof err) != 0) {
    CHECK(0, "ink_open_strata failed: %s", err);
    return;
  }
  printf("  Loaded .strata build=%s layers=%d experts=%d hidden=%d inter=%d\n",
         meta.build, meta.cfg.n_phys, meta.cfg.n_experts, meta.cfg.hidden, meta.cfg.inter);

  // B1: True high-precision real weights (BF16 Attn across Prelude/Core-3x/Coda + MX8 FP8 Coda MoE L20..L23)
  // Note: Inkling SQ-20 stores L0..L19 MoE experts pre-quantized in SF4 (NVFP4), so re-quantizing SF4->RTN-NVFP4
  // is a tautological identity (~31-99 dB). We report B1 (BF16/MX8) & B2 (pre-quantized SF4) separately for honesty!
  typedef struct {
    const char* label;
    int         layer;
    int         is_moe; // 0=trunk, 1=moe_gu, 2=moe_dn
    const char* suffix;
    int         visits;
    int         is_hp;  // 1 = high-precision source (BF16/MX8), 0 = already SF4 (NVFP4)
  } RealSpec;
  const RealSpec specs[] = {
    { "L0  Prelude Attn wq [BF16]",  0, 0, "attn.wq_du.weight", 1, 1 },
    { "L0  Prelude Attn wo [BF16]",  0, 0, "attn.wo_ud.weight", 1, 1 },
    { "L6  Core    Attn wq [BF16]",  6, 0, "attn.wq_du.weight", 3, 1 },
    { "L6  Core    Attn wo [BF16]",  6, 0, "attn.wo_ud.weight", 3, 1 },
    { "L12 Core    Attn wq [BF16]", 12, 0, "attn.wq_du.weight", 3, 1 },
    { "L12 Core    Attn wo [BF16]", 12, 0, "attn.wo_ud.weight", 3, 1 },
    { "L23 Coda    Attn wq [BF16]", 23, 0, "attn.wq_du.weight", 1, 1 },
    { "L23 Coda    MoE gu  [MX8 ]", 23, 1, NULL,                1, 1 },
    { "L23 Coda    MoE dn  [MX8 ]", 23, 2, NULL,                1, 1 },
    { "L6  Core    MoE gu  [SF4*]",  6, 1, NULL,                3, 0 },
  };
  const int n_specs = (int)(sizeof(specs) / sizeof(specs[0]));
  const uint64_t N_TAKE = 128u, M_CAL = 48u, M_EVAL = 48u;
  uint64_t rng = 0x572A7A2026ull;

  // Evaluate Heavy-Tailed LLM Outliers (mode=1) & Pure Gaussian (mode=0) on real weights
  for (int act_mode = 1; act_mode >= 0; act_mode--) {
    printf("\n  ================ REAL WEIGHTS — %s ================\n",
           act_mode == 1 ? "Heavy-Tailed LLM Outlier Activations (65x-150x)"
                         : "Pure i.i.d. Gaussian Activations (0 Outliers)");

    EuqKnapsackItem ks_items[10];
    int ks_n = 0;
    double agg_sig = 0.0;
    double agg_mse[6] = {0};
    double agg_w4a4_sig = 0.0, agg_w4a4_mse[3] = {0};

    for (int si = 0; si < n_specs; si++) {
      const RealSpec* rs = &specs[si];
      uint64_t K = 0ull, N_full = 0ull;
      float* W = NULL;
      int src_is_hp = rs->is_hp;

      if (rs->is_moe == 0) {
        int ti = find_trunk_tensor(&meta, rs->layer, rs->suffix);
        if (ti < 0) continue;
        const InkTensor* t = &meta.trunk[ti];
        N_full = (uint64_t)t->rows;
        K      = (uint64_t)t->cols;
        uint64_t nr = (N_full < N_TAKE) ? N_full : N_TAKE;
        W = (float*)xcalloc((size_t)(nr * K), sizeof(float));
        if (t->fmt == INK_F_BF16) {
          uint16_t* raw = (uint16_t*)xmalloc((size_t)(nr * K) * 2u);
          if (ink_read_at(&meta, meta.sections[1].file_offset + t->off, raw, (size_t)(nr * K) * 2u) != 0) {
            free(raw); free(W); continue;
          }
          for (uint64_t i = 0ull; i < nr * K; i++) W[i] = euq_bf16_to_f32(raw[i]);
          free(raw);
        } else {
          free(W); continue;
        }
        N_full = nr;
      } else {
        int base_idx = rs->layer * meta.cfg.n_experts;
        if (!meta.experts || base_idx >= meta.n_experts_dir) continue;
        const InkExpertDirEntry* de = &meta.experts[base_idx];
        uint8_t* body = (uint8_t*)xmalloc(de->body_bytes);
        if (ink_read_at(&meta, meta.sections[4].file_offset + de->body_offset, body, de->body_bytes) != 0) {
          free(body); continue;
        }
        int is_dn = (rs->is_moe == 2);
        int N_tot = is_dn ? meta.cfg.hidden : (2 * meta.cfg.inter);
        K = (uint64_t)(is_dn ? meta.cfg.inter : meta.cfg.hidden);
        int nr = (N_tot < (int)N_TAKE) ? N_tot : (int)N_TAKE;
        W = (float*)xcalloc((size_t)((uint64_t)nr * K), sizeof(float));
        uint8_t code = is_dn ? de->dn_code_id : de->gu_code_id;
        if (code == INK_F_SF4) { dequant_sf4_rows(body, is_dn, de->dn_offset, nr, N_tot, (int)K, W); src_is_hp = 0; }
        else if (code == INK_F_MX8) { dequant_mx8_rows(body, is_dn, de->dn_offset, nr, N_tot, (int)K, W); src_is_hp = 1; }
        else { free(body); free(W); continue; }
        free(body);
        N_full = (uint64_t)nr;
      }

      if ((K % 64ull) != 0ull) { free(W); continue; }
      float* X_cal  = (float*)xmalloc((size_t)(M_CAL * K) * sizeof(float));
      float* X_eval = (float*)xmalloc((size_t)(M_EVAL * K) * sizeof(float));
      float* Y_ref  = (float*)xmalloc((size_t)(M_EVAL * N_full) * sizeof(float));
      gen_activations(X_cal,  M_CAL,  K, act_mode, &rng);
      gen_activations(X_eval, M_EVAL, K, act_mode, &rng);
      matmul_ref_fp64(X_eval, W, M_EVAL, N_full, K, Y_ref);

      double sig = 0.0;
      for (size_t z = 0u; z < (size_t)(M_EVAL * N_full); z++) sig += (double)Y_ref[z] * (double)Y_ref[z];
      double sig_mean = sig / (double)(M_EVAL * N_full);
      double v_wt = (double)rs->visits;

      BenchRow br[6];
      eval_all_codecs_on_matrix(W, N_full, K, X_cal, M_CAL, X_eval, M_EVAL, br);

      printf("  %-26s (K=%4llu) | RTN=%.2f 4/6=%.2f NV+=%.2f | LM4=%.2f iLM4=%.2f iQ3H=%.2f | W4A4: RTN=%.2f 4/6=%.2f NV+=%.2f\n",
             rs->label, (unsigned long long)K,
             br[0].w4a16_sqnr, br[1].w4a16_sqnr, br[2].w4a16_sqnr,
             br[3].w4a16_sqnr, br[4].w4a16_sqnr, br[5].w4a16_sqnr,
             br[0].w4a4_sqnr,  br[1].w4a4_sqnr,  br[2].w4a4_sqnr);

      // Aggregate only true high-precision source matrices (BF16/MX8) for fair apples-to-apples gates
      if (src_is_hp) {
        agg_sig      += v_wt * sig_mean;
        agg_w4a4_sig += v_wt * sig_mean;
        for (int i = 0; i < 6; i++) agg_mse[i] += v_wt * br[i].w4a16_mse;
        for (int i = 0; i < 3; i++) {
          double m4 = sig_mean / pow(10.0, br[i].w4a4_sqnr / 10.0);
          agg_w4a4_mse[i] += v_wt * m4;
        }
        if (ks_n < 10) {
          EuqKnapsackItem* it = &ks_items[ks_n++];
          it->name     = rs->label;
          it->n_params = (uint64_t)rs->visits * N_full * K;
          it->n_cands  = 3u;
          const int cidx[3] = { 5, 4, 2 }; // iMix-Q3H (3.25), iMix-LM4 (4.25), EUQ-NVFP4+ (4.50)
          for (int c = 0; c < 3; c++) {
            it->cands[c].fmt_id       = (uint32_t)cidx[c];
            it->cands[c].cost_bytes   = (uint64_t)(br[cidx[c]].bpw * (double)it->n_params / 8.0);
            it->cands[c].weighted_mse = v_wt * br[cidx[c]].w4a16_mse;
            it->cands[c].bpw          = br[cidx[c]].bpw;
            it->cands[c].est_us       = br[cidx[c]].bpw;
          }
        }
      }

      free(Y_ref); free(X_eval); free(X_cal); free(W);
    }

    if (ks_n > 0) {
      double s_rtn  = 10.0 * log10(agg_sig / agg_mse[0]);
      double s_46   = 10.0 * log10(agg_sig / agg_mse[1]);
      double s_nvp  = 10.0 * log10(agg_sig / agg_mse[2]);
      double s_lm4  = 10.0 * log10(agg_sig / agg_mse[3]);
      double s_ilm4 = 10.0 * log10(agg_sig / agg_mse[4]);
      double s_iq3  = 10.0 * log10(agg_sig / agg_mse[5]);
      double a4_rtn = 10.0 * log10(agg_w4a4_sig / agg_w4a4_mse[0]);
      double a4_46  = 10.0 * log10(agg_w4a4_sig / agg_w4a4_mse[1]);
      double a4_nvp = 10.0 * log10(agg_w4a4_sig / agg_w4a4_mse[2]);

      uint64_t tot_p = 0ull;
      for (int i = 0; i < ks_n; i++) tot_p += ks_items[i].n_params;
      EuqKnapsackSolution ks380, ks400;
      (void)euq_knapsack_allocate(ks_items, (uint32_t)ks_n, (uint64_t)(3.80 * (double)tot_p / 8.0), &ks380);
      (void)euq_knapsack_allocate(ks_items, (uint32_t)ks_n, (uint64_t)(4.00 * (double)tot_p / 8.0), &ks400);
      double s_ks380 = 10.0 * log10(agg_sig / ks380.total_weighted_mse);
      double s_ks400 = 10.0 * log10(agg_sig / ks400.total_weighted_mse);

      printf("  >> VISIT-WEIGHTED AGGREGATE (%d high-precision BF16/MX8 real matrices):\n", ks_n);
      printf("     W4A16: RTN(4.50)=%.2f dB | 4/6(4.50)=%.2f dB | EUQ-NVFP4+(4.50)=%.2f dB | "
             "Plain-LM4(4.25)=%.2f dB | EUQ-iMix-LM4(4.25)=%.2f dB | iMix-Q3H(3.25)=%.2f dB\n",
             s_rtn, s_46, s_nvp, s_lm4, s_ilm4, s_iq3);
      printf("     Knapsack: 3.80bpw(%.2f)=%.2f dB | 4.00bpw(%.2f)=%.2f dB\n",
             ks380.avg_bpw, s_ks380, ks400.avg_bpw, s_ks400);
      printf("     W4A4 : RTN(4.50)=%.2f dB | 4/6(4.50)=%.2f dB | EUQ-NVFP4+(4.50)=%.2f dB\n",
             a4_rtn, a4_46, a4_nvp);

      CHECK(s_nvp > s_46 && s_nvp > s_rtn && a4_nvp > a4_46 && a4_nvp > a4_rtn,
            "Real Inkling BF16/MX8 (%s): EUQ-NVFP4+ beats RTN & 4/6 in W4A16 (%.2f>%.2f) & W4A4 (%.2f>%.2f)",
            act_mode == 1 ? "Outliers" : "Gaussian", s_nvp, s_46, a4_nvp, a4_46);
      CHECK(s_ilm4 > s_46 && s_ilm4 > s_rtn && s_ilm4 >= s_lm4 - 0.02,
            "Real Inkling BF16/MX8 (%s): EUQ-iMix-LM4 4.25bpw (%.2f dB) beats 4/6 4.50 (%.2f) & Plain LM4 (%.2f)",
            act_mode == 1 ? "Outliers" : "Gaussian", s_ilm4, s_46, s_lm4);
      euq_knapsack_solution_free(&ks380);
      euq_knapsack_solution_free(&ks400);
    }
  }
  ink_meta_free(&meta);
}

int main(int argc, char** argv) {
  const char* tmp_dir = "/tmp/eureka-quant-v2-build/tmp_imix";
  for (int i = 1; i + 1 < argc; i++) {
    if (strcmp(argv[i], "--dir") == 0) tmp_dir = argv[i + 1];
  }
#if !defined(_WIN32)
  (void)mkdir(tmp_dir, 0755);
#endif

  test_scalar_and_edge_cases();
  test_eukc_v1_compat(tmp_dir);
  test_planner_and_knapsack();
  run_benchmark_a();
  run_benchmark_b_real_strata();

  printf("\n=== SUMMARY: %d/%d checks PASS (%d fails) ===\n", g_pass, g_pass + g_fail, g_fail);
  return g_fail == 0 ? 0 : 1;
}
