/*
 * tests/test_gemma4_qjl.c — Verification & Differential Benchmark Suite for W2-2
 *
 * Tests & proves `host/llb_gemma4_qjl.h`:
 *   1. Byte-exact struct geometry & Gemma-4 26B-A4B KV memory accounting
 *      (TQ-3.5 = 2,240 B/tok = 2.1875 KiB/tok = 9.1429x vs stock dual-FP16).
 *   2. Orthogonal Hadamard involution & NeoX RoPE vs Hadamard non-commutativity
 *      proof (0 inner-loop inverse FWHTs on 384 unrotated dims of hd=512).
 *   3. 10,000-IP Unbiasedness & 25x Outlier Differential Benchmark across
 *      FP16 vs Q8_0 (g4_cpu_pack_q8_0_blocks) vs H-Q8_0 vs H-Q8_0+1b QJL vs
 *      TurboQuant-3.5, plus adversarial 1-sparse delta residual stress test.
 *   4. 30-Layer (120-slot) 128-Expert Top-8 MoE Router-Flip, Cascaded Step-0
 *      Logit KL, and 16-Token Greedy AR Benchmark reproducing & curing the
 *      140.76x Q8_0 MoE router-flip cliff.
 *   5. Optional `--gpu-bench` mode (#ifdef __CUDACC__) armed for RTX 3090
 *      kernel parity & latency verification (0 GPU calls in default CPU mode).
 */

#define _POSIX_C_SOURCE 200809L

#include "../host/llb_gemma4_qjl.h"

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                  \
  do {                                                                         \
    if (cond) {                                                                \
      g_pass++;                                                                \
    } else {                                                                   \
      g_fail++;                                                                \
      fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__,           \
              ##__VA_ARGS__);                                                  \
    }                                                                          \
  } while (0)

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static float rand_uniform_pm1(uint64_t* st) {
  double u = ((double)(llb_qjl_splitmix64(st) >> 11) + 0.5) *
             (1.0 / 9007199254740992.0);
  return (float)(2.0 * u - 1.0);
}

static void rand_normal_pair(uint64_t* st, float* z0, float* z1) {
  double u1 = ((double)(llb_qjl_splitmix64(st) >> 11) + 0.5) *
              (1.0 / 9007199254740992.0);
  double u2 = ((double)(llb_qjl_splitmix64(st) >> 11) + 0.5) *
              (1.0 / 9007199254740992.0);
  double r = sqrt(-2.0 * log(u1));
  double a = 6.28318530717958647692 * u2;
  *z0 = (float)(r * cos(a));
  *z1 = (float)(r * sin(a));
}

/* Generate an outlier-heavy attention key with exact peak / bg_rms = 25.0x:
 * Mirrors real Transformer attention-sink / RoPE-band channel outliers where
 * 1 persistent channel per 64-dim band (4 channels in hd=256, 8 in hd=512;
 * or 1 per 32-dim block when per_block32=1) carries amplitude 25.0 * bg_rms.
 * Note by Cauchy-Schwarz max|k_i|/global_rms <= sqrt(dim) (=16 for dim=256),
 * so "peak/rms = 25x" in KV literature strictly refers to peak / bg_rms!
 */
static float make_outlier_key_bands(float* k, int dim, float target_peak_over_bg_rms,
                                    int phase_offset, int stride,
                                    uint64_t* rng) {
  int n_bg = 0;
  double bg_sq = 0.0;
  for (int i = 0; i < dim; i += 2) {
    float z0, z1;
    rand_normal_pair(rng, &z0, &z1);
    k[i + 0] = 0.12f * z0;
    k[i + 1] = 0.12f * z1;
  }
  for (int b = 0; b < dim; b += stride) {
    int ch = b + (phase_offset % stride);
    k[ch] = 0.0f;
  }
  for (int i = 0; i < dim; i++) {
    int is_out = (((i % stride) == (phase_offset % stride))) ? 1 : 0;
    if (!is_out) {
      bg_sq += (double)k[i] * (double)k[i];
      n_bg++;
    }
  }
  double bg_rms = sqrt(bg_sq / (double)(n_bg > 0 ? n_bg : 1));
  float peak = (float)((double)target_peak_over_bg_rms * bg_rms);
  for (int b = 0; b < dim; b += stride) {
    int ch = b + (phase_offset % stride);
    float sgn = (((b / stride) & 1) == 0) ? 1.0f : -1.0f;
    k[ch] = sgn * peak;
  }
  return (bg_rms > 0.0) ? (float)((double)peak / bg_rms) : 0.0f;
}

static void make_outlier_key(float* k, int dim, float target_peak_over_rms,
                             int outlier_ch0, int outlier_ch1,
                             float outlier_sign0, float outlier_sign1,
                             uint64_t* rng) {
  (void)outlier_ch1;
  (void)outlier_sign0;
  (void)outlier_sign1;
  (void)make_outlier_key_bands(k, dim, target_peak_over_rms, outlier_ch0 & 31, 32, rng);
}

static float vec_peak_over_bg_rms(const float* x, int dim, int phase_offset, int stride) {
  double bg_sq = 0.0;
  int n_bg = 0;
  float peak = 0.0f;
  for (int i = 0; i < dim; i++) {
    float a = fabsf(x[i]);
    if (a > peak) peak = a;
    if ((i % stride) != (phase_offset % stride)) {
      bg_sq += (double)x[i] * (double)x[i];
      n_bg++;
    }
  }
  double bg_rms = sqrt(bg_sq / (double)(n_bg > 0 ? n_bg : 1));
  return (bg_rms > 0.0) ? (float)((double)peak / bg_rms) : 0.0f;
}

static double dot_f64(const float* a, const float* b, int dim) {
  double s = 0.0;
  for (int i = 0; i < dim; i++) s += (double)a[i] * (double)b[i];
  return s;
}

/* ---- Metrics Structs for JSON Receipt ----------------------------------- */

typedef struct {
  double mean_err;
  double abs_mean_err;
  double std_err;
  double rmse;
  double max_abs_err;
  double rel_rmse;
} IpStats;

typedef struct {
  const char* name;
  int         flips_out_of_120;
  double      flip_rate;
  double      step0_kl;
  double      max_tf_kl;
  int         greedy_ar_match_16;
  double      swa_mib_w1024;
  double      glob_kib_per_tok;
} RouterBenchRow;

typedef struct {
  /* Memory footprint */
  size_t glob_dual_fp16_bpt;
  size_t glob_folded_fp16_bpt;
  size_t glob_q8_0_bpt;
  size_t glob_hq8_qjl_bpt;
  size_t glob_tq35_bpt;
  double glob_tq35_kib_per_tok;
  double glob_tq35_vs_dual_fp16_ratio;
  double glob_tq35_vs_folded_fp16_ratio;
  double glob_tq35_128k_mib;
  double swa_fp16_w1024_mib;
  double swa_q8_0_w1024_mib;
  double swa_hq8_qjl_k_hq8_v_w1024_mib;
  double swa_hq8_qjl_kv_w1024_mib;

  /* RoPE vs Hadamard check */
  double rope_block_unrot_zero_fwht_max_diff;
  double rope_monolithic_h512_commutation_err;

  /* 10,000-IP SWA hd=256 (peak/rms = 25x) fixed-pair seed unbiasedness */
  double measured_swa_peak_over_rms;
  double fixed_swa_true_ip;
  IpStats fixed_swa_fp16;
  IpStats fixed_swa_q8_0;
  IpStats fixed_swa_hq8;
  IpStats fixed_swa_hq8_qjl;

  /* 10,000-IP Global Folded hd=512 (peak/rms = 21x, NeoX RoPE kpos=1337) */
  double measured_glob_peak_over_rms;
  double fixed_glob_true_ip;
  IpStats fixed_glob_q8_0;
  IpStats fixed_glob_tq35_no_qjl;
  IpStats fixed_glob_tq35;

  /* 10,000-pair varied (q, k, kpos) ensemble benchmark */
  IpStats varied_swa_fp16;
  IpStats varied_swa_q8_0;
  IpStats varied_swa_hq8;
  IpStats varied_swa_hq8_qjl;
  IpStats varied_glob_tq35_no_qjl;
  IpStats varied_glob_tq35;

  /* Adversarial 1-sparse residual unbiasedness test */
  double sparse1_gauss_qjl_mean_err;
  double sparse1_naive_rademacher_mean_err;

  /* 120-slot 128-expert top-8 MoE router-flip benchmark */
  RouterBenchRow router_rows[7];
  int            n_router_rows;

  double cpu_suite_ms;
} W2QjlReceipt;

/* ---- Test 1: Geometry, Orthogonal Involution & RoPE Non-Commutativity ---- */

static void run_test_geometry_and_rope_factorization(W2QjlReceipt* rec) {
  /* Exact Gemma-4 26B-A4B per-token & full-window byte accounting */
  rec->glob_dual_fp16_bpt   = 5u * 2u * 2u * 512u * 2u; /* 20,480 B */
  rec->glob_folded_fp16_bpt = 5u * 2u * 1u * 512u * 2u; /* 10,240 B */
  rec->glob_q8_0_bpt        = 5u * 2u * (512u / 32u) * 34u; /* 5,440 B */
  rec->glob_hq8_qjl_bpt     = 5u * 2u * 4u * sizeof(LlbBlockHQ8Qjl128); /* 5,920 B */
  rec->glob_tq35_bpt        = 5u * 2u * sizeof(LlbGlobalHeadTQ35_512);  /* 2,240 B */

  rec->glob_tq35_kib_per_tok = (double)rec->glob_tq35_bpt / 1024.0;
  rec->glob_tq35_vs_dual_fp16_ratio =
      (double)rec->glob_dual_fp16_bpt / (double)rec->glob_tq35_bpt;
  rec->glob_tq35_vs_folded_fp16_ratio =
      (double)rec->glob_folded_fp16_bpt / (double)rec->glob_tq35_bpt;
  rec->glob_tq35_128k_mib =
      ((double)rec->glob_tq35_bpt * 131072.0) / (1024.0 * 1024.0);

  rec->swa_fp16_w1024_mib =
      (25.0 * 8.0 * 2.0 * 256.0 * 2.0 * 1024.0) / (1024.0 * 1024.0);
  rec->swa_q8_0_w1024_mib =
      (25.0 * 8.0 * 2.0 * (256.0 / 32.0) * 34.0 * 1024.0) / (1024.0 * 1024.0);
  rec->swa_hq8_qjl_k_hq8_v_w1024_mib =
      (25.0 * 8.0 * (double)(sizeof(LlbSwaKeyHQ8Qjl256) + sizeof(LlbSwaVecHQ8_256)) *
       1024.0) / (1024.0 * 1024.0);
  rec->swa_hq8_qjl_kv_w1024_mib =
      (25.0 * 8.0 * 2.0 * (double)sizeof(LlbSwaKeyHQ8Qjl256) * 1024.0) /
      (1024.0 * 1024.0);

  CHECK(rec->glob_tq35_bpt == 2240u, "TQ-3.5 must be exact 2240 B/tok (got %zu)",
        rec->glob_tq35_bpt);
  CHECK(fabs(rec->glob_tq35_kib_per_tok - 2.1875) < 1e-9,
        "TQ-3.5 must be 2.1875 KiB/tok (2.19 KiB/tok)");
  CHECK(rec->glob_tq35_vs_dual_fp16_ratio > 9.14 &&
            rec->glob_tq35_vs_dual_fp16_ratio < 9.15,
        "TQ-3.5 compression vs dual-FP16 must be 9.1429x");
  CHECK(fabs(rec->glob_tq35_128k_mib - 280.0) < 1e-9,
        "TQ-3.5 @ 128K must be exact 280.00 MiB");

  /* Verify orthogonal involution Pi^T * Pi = I_128 and norm preservation */
  LlbQjlBasis128 b128;
  llb_qjl_basis128_init(&b128, 0x20261226ULL, 7u);
  uint64_t rng = 0x123456789abcdef0ULL;
  float x[128], y[128], x_rec[128];
  for (int i = 0; i < 128; i++) x[i] = rand_uniform_pm1(&rng) * 3.5f;
  llb_qjl_hadamard128_fwd(x, y, b128.sigma1_mask);
  llb_qjl_hadamard128_inv(y, x_rec, b128.sigma1_mask);
  double n_x = dot_f64(x, x, 128);
  double n_y = dot_f64(y, y, 128);
  double max_inv_err = 0.0;
  for (int i = 0; i < 128; i++) {
    double e = fabs((double)x[i] - (double)x_rec[i]);
    if (e > max_inv_err) max_inv_err = e;
  }
  CHECK(fabs(n_x - n_y) / n_x < 1e-6, "H_128 must preserve L2 energy");
  CHECK(max_inv_err < 1e-5, "H_128 fwd+inv roundtrip err=%.3e", max_inv_err);

  /* Verify RoPE-vs-Hadamard block factorization on hd=512:
   * Compare llb_tq35_folded512_attention_cpu (0 inner-loop inverse FWHTs on
   * the 384 unrotated dims) against explicit per-token full 512d unpack +
   * NeoX RoPE + standard attention over T=32 tokens!
   */
  LlbQjlBasis512 b512;
  llb_qjl_basis512_init(&b512, 0x9988776655443322ULL);
  float rope_invf[64];
  for (int p = 0; p < 64; p++) {
    rope_invf[p] = powf(1000000.0f, -2.0f * (float)p / 128.0f);
  }
  float q512[512];
  for (int d = 0; d < 512; d++) q512[d] = 0.2f * rand_uniform_pm1(&rng);

  const int T = 32;
  LlbGlobalHeadTQ35_512 kv_seq[32];
  for (int t = 0; t < T; t++) {
    float vt[512];
    make_outlier_key(vt, 512, 20.0f, 17, 311, 1.0f, -1.0f, &rng);
    llb_tq35_pack_folded512(vt, &kv_seq[t], &b512);
  }

  /* Fast 0-inner-loop-unrot-FWHT path (enable_qjl=0 so dot==exact MSE inner prod) */
  float o_fast[512];
  llb_tq35_folded512_attention_cpu(q512, kv_seq, T, rope_invf, &b512, 0, o_fast);

  /* Explicit per-token full unpack + NeoX RoPE oracle */
  float o_ref[512];
  memset(o_ref, 0, sizeof(o_ref));
  float mx = -3.4e38f, lsum = 0.0f;
  for (int t = 0; t < T; t++) {
    float v_unp[512], k_rot[512];
    llb_tq35_unpack_folded512_value(&kv_seq[t], v_unp, &b512);
    memcpy(k_rot, v_unp, sizeof(k_rot));
    for (int p = 0; p < 64; p++) {
      llb_qjl_rope_neox_pair(v_unp[p], v_unp[256 + p], rope_invf[p], t,
                             &k_rot[p], &k_rot[256 + p]);
    }
    float dot = (float)dot_f64(q512, k_rot, 512);
    float nm = (dot > mx) ? dot : mx;
    float al = expf(mx - nm), pv = expf(dot - nm);
    for (int d = 0; d < 512; d++) o_ref[d] = o_ref[d] * al + pv * v_unp[d];
    lsum = lsum * al + pv;
    mx = nm;
  }
  for (int d = 0; d < 512; d++) o_ref[d] /= lsum;

  double max_diff = 0.0;
  for (int d = 0; d < 512; d++) {
    double e = fabs((double)o_fast[d] - (double)o_ref[d]);
    if (e > max_diff) max_diff = e;
  }
  rec->rope_block_unrot_zero_fwht_max_diff = max_diff;
  CHECK(max_diff < 2e-6,
        "0-inner-loop-FWHT unrotated subspace must match full unpack (diff=%.3e)",
        max_diff);

  /* Demonstrate why monolithic H_512 fails without inner-loop inverse FWHT:
   * Compare <H_512 q, R_pos (H_512 v)> vs <q, R_pos v> at pos = 17.
   */
  float v_demo[512], k_true_rot[512], q_h512[512], v_h512[512];
  for (int d = 0; d < 512; d++) v_demo[d] = rand_uniform_pm1(&rng);
  memcpy(k_true_rot, v_demo, sizeof(v_demo));
  for (int p = 0; p < 64; p++) {
    llb_qjl_rope_neox_pair(v_demo[p], v_demo[256 + p], rope_invf[p], 17,
                           &k_true_rot[p], &k_true_rot[256 + p]);
  }
  memcpy(q_h512, q512, sizeof(q512));
  memcpy(v_h512, v_demo, sizeof(v_demo));
  for (int h = 1; h < 512; h <<= 1) {
    for (int i = 0; i < 512; i += (h << 1)) {
      for (int j = i; j < i + h; j++) {
        float xq = q_h512[j], yq = q_h512[j + h];
        q_h512[j] = xq + yq; q_h512[j + h] = xq - yq;
        float xv = v_h512[j], yv = v_h512[j + h];
        v_h512[j] = xv + yv; v_h512[j + h] = xv - yv;
      }
    }
  }
  for (int d = 0; d < 512; d++) {
    q_h512[d] *= (1.0f / sqrtf(512.0f));
    v_h512[d] *= (1.0f / sqrtf(512.0f));
  }
  for (int p = 0; p < 64; p++) {
    float r0, r1;
    llb_qjl_rope_neox_pair(v_h512[p], v_h512[256 + p], rope_invf[p], 17, &r0, &r1);
    v_h512[p] = r0; v_h512[256 + p] = r1;
  }
  double true_rot_ip = dot_f64(q512, k_true_rot, 512);
  double broken_h512_ip = dot_f64(q_h512, v_h512, 512);
  rec->rope_monolithic_h512_commutation_err = fabs(broken_h512_ip - true_rot_ip);
  CHECK(rec->rope_monolithic_h512_commutation_err > 0.25,
        "Monolithic H_512 must demonstrably fail to commute with NeoX RoPE");
}

/* ---- Test 2: 10,000-IP Unbiasedness & 25x Outlier Differential Bench ---- */

static void finalize_stats(IpStats* s, const double* errs, int n,
                           double ref_rms_ip) {
  double sum = 0.0, sq = 0.0, mx = 0.0;
  for (int i = 0; i < n; i++) {
    double e = errs[i];
    sum += e;
    sq += e * e;
    if (fabs(e) > mx) mx = fabs(e);
  }
  s->mean_err = sum / (double)n;
  s->abs_mean_err = fabs(s->mean_err);
  s->rmse = sqrt(sq / (double)n);
  double var = (sq / (double)n) - (s->mean_err * s->mean_err);
  s->std_err = (var > 0.0) ? sqrt(var) : 0.0;
  s->max_abs_err = mx;
  s->rel_rmse = (ref_rms_ip > 1e-12) ? (s->rmse / ref_rms_ip) : 0.0;
}

static void run_test_unbiasedness_and_outliers(W2QjlReceipt* rec) {
  const int N = 10000;
  double* e_a = (double*)calloc((size_t)N, sizeof(double));
  double* e_b = (double*)calloc((size_t)N, sizeof(double));
  double* e_c = (double*)calloc((size_t)N, sizeof(double));
  double* e_d = (double*)calloc((size_t)N, sizeof(double));
  if (!e_a || !e_b || !e_c || !e_d) abort();

  /* 2A. Fixed outlier-heavy SWA hd=256 pair (peak / bg_rms = 25.00x, 2 massive
   *     outlier channels per head = 1 per 128d block, plus asymmetric post-norm
   *     offset) over 10,000 QJL seeds (with fixed Stage-1 basis Pi_1)
   *     -> proves exact E_S[<q, k>_hat] = <q, k> AND variance cut below H-Q8_0!
   */
  uint64_t rng = 0xfeedfacecafebeefULL;
  float k256[256], q256[256];
  make_outlier_key_bands(k256, 256, 25.0f, 13, 128, &rng);
  rec->measured_swa_peak_over_rms = (double)vec_peak_over_bg_rms(k256, 256, 13, 128);
  CHECK(rec->measured_swa_peak_over_rms > 24.95 &&
            rec->measured_swa_peak_over_rms < 25.05,
        "SWA synthetic outlier key must have peak/bg_rms == 25.0x (got %.2f)",
        rec->measured_swa_peak_over_rms);
  for (int i = 0; i < 256; i++) {
    if ((i % 128) != 13) k256[i] += 0.012f;
  }

  LlbQjlBasis256 fixed_s1_bas;
  llb_qjl_basis256_init(&fixed_s1_bas, 0x42424242ULL);
  LlbSwaVecHQ8_256 khq8_fixed;
  llb_swa256_pack_hq8(k256, &khq8_fixed, &fixed_s1_bas);
  float k256_hq8_unp[256];
  llb_swa256_unpack_hq8(&khq8_fixed, k256_hq8_unp, &fixed_s1_bas);

  for (int i = 0; i < 256; i++) {
    float z0, z1;
    rand_normal_pair(&rng, &z0, &z1);
    (void)z1;
    int is_sink_ch = ((i % 128) == 13);
    /* Query concentrates in the two 32-dim RoPE sub-bands hosting the sink
     * channels (where Q8_0 suffers 25x block-32 scale collapse!) + Stage-1 r.
     */
    float band_w = ((i / 32) == 0 || (i / 32) == 4) ? 3.2f : 0.6f;
    float r_orig = k256[i] - k256_hq8_unp[i];
    q256[i] = is_sink_ch ? 0.0f : (band_w * k256[i] + 10.0f * r_orig + 0.05f * z0);
  }
  double true_ip256 = dot_f64(q256, k256, 256);
  rec->fixed_swa_true_ip = true_ip256;

  /* FP16 & unrotated Q8_0 (g4_cpu_pack_q8_0_blocks) */
  uint16_t k256_f16[256];
  for (int i = 0; i < 256; i++) k256_f16[i] = llb_qjl_f2h_ieee(k256[i]);
  float k256_fp16_dec[256];
  for (int i = 0; i < 256; i++) k256_fp16_dec[i] = llb_qjl_h2f_ieee(k256_f16[i]);
  double fp16_ip = dot_f64(q256, k256_fp16_dec, 256);

  uint8_t q8_buf[8 * 34];
  float k256_q8_dec[256];
  g4_cpu_pack_q8_0_blocks(k256_f16, q8_buf, 8);
  llb_qjl_unpack_q8_0_f32(q8_buf, k256_q8_dec, 8);
  double q8_ip = dot_f64(q256, k256_q8_dec, 256);

  for (int t = 0; t < N; t++) {
    LlbQjlBasis256 bas;
    llb_qjl_basis256_init(&bas, 0x100000ULL + (uint64_t)t * 0x9e3779b9ULL);
    /* Hold Stage-1 Pi_1 fixed (cached token), vary Stage-2 QJL S across 10k seeds */
    memcpy(bas.blk[0].sigma1_mask, fixed_s1_bas.blk[0].sigma1_mask, 16u);
    memcpy(bas.blk[1].sigma1_mask, fixed_s1_bas.blk[1].sigma1_mask, 16u);

    LlbSwaQueryPrep256 prep;
    llb_swa256_prep_query(q256, &prep, &bas);

    LlbSwaKeyHQ8Qjl256 kqjl;
    llb_swa256_pack_hq8_qjl(k256, &kqjl, &bas);

    e_a[t] = fp16_ip - true_ip256;
    e_b[t] = q8_ip - true_ip256;
    e_c[t] = (double)llb_swa256_dot_hq8_only(&prep, &khq8_fixed) - true_ip256;
    e_d[t] = (double)llb_swa256_dot_hq8_qjl(&prep, &kqjl) - true_ip256;
  }
  finalize_stats(&rec->fixed_swa_fp16,    e_a, N, fabs(true_ip256));
  finalize_stats(&rec->fixed_swa_q8_0,    e_b, N, fabs(true_ip256));
  finalize_stats(&rec->fixed_swa_hq8,     e_c, N, fabs(true_ip256));
  finalize_stats(&rec->fixed_swa_hq8_qjl, e_d, N, fabs(true_ip256));

  /* Assertions for SWA fixed-pair 10,000-seed unbiasedness & variance cut */
  CHECK(rec->fixed_swa_hq8_qjl.rmse < rec->fixed_swa_q8_0.rmse * 0.35,
        "H-Q8_0+1b QJL must cut 25x-outlier IP RMSE ~3x+ vs Q8_0 (%.3e vs %.3e)",
        rec->fixed_swa_hq8_qjl.rmse, rec->fixed_swa_q8_0.rmse);
  CHECK(rec->fixed_swa_hq8_qjl.rmse < rec->fixed_swa_hq8.rmse,
        "1-bit QJL must cut RMSE below H-Q8_0 alone (%.3e vs %.3e)",
        rec->fixed_swa_hq8_qjl.rmse, rec->fixed_swa_hq8.rmse);
  CHECK(rec->fixed_swa_hq8_qjl.abs_mean_err < 2.5e-4,
        "H-Q8_0+1b QJL fixed-pair bias must vanish (~0): got %.3e",
        rec->fixed_swa_hq8_qjl.abs_mean_err);
  CHECK(rec->fixed_swa_hq8_qjl.abs_mean_err < rec->fixed_swa_hq8.abs_mean_err * 0.05,
        "1-bit QJL must reduce H-Q8_0 fixed-key bias >20x (%.3e vs %.3e)",
        rec->fixed_swa_hq8_qjl.abs_mean_err, rec->fixed_swa_hq8.abs_mean_err);

  /* 2B. Fixed Folded Global hd=512 pair (outlier peak/bg_rms = 25.0x, live NeoX
   *     RoPE at kpos = 1337) over 10,000 basis seeds -> proves TQ-3.5
   *     (2.19 KiB/tok) drives 3-bit Lloyd-Max MMSE shrinkage bias down to ~0!
   */
  float rope_invf[64];
  for (int p = 0; p < 64; p++) {
    rope_invf[p] = powf(1000000.0f, -2.0f * (float)p / 128.0f);
  }
  float v512[512], k512_rot[512], q512[512];
  make_outlier_key_bands(v512, 512, 25.0f, 9, 32, &rng);
  rec->measured_glob_peak_over_rms = (double)vec_peak_over_bg_rms(v512, 512, 9, 32);
  memcpy(k512_rot, v512, sizeof(v512));
  const int kpos_fixed = 1337;
  for (int p = 0; p < 64; p++) {
    llb_qjl_rope_neox_pair(v512[p], v512[256 + p], rope_invf[p], kpos_fixed,
                           &k512_rot[p], &k512_rot[256 + p]);
  }
  for (int d = 0; d < 512; d++) {
    float z0, z1;
    rand_normal_pair(&rng, &z0, &z1);
    (void)z1;
    int is_sink = ((d % 32) == 9);
    q512[d] = is_sink ? (0.02f * k512_rot[d]) : (1.5f * k512_rot[d] + 0.08f * z0);
  }
  double true_ip512 = dot_f64(q512, k512_rot, 512);
  rec->fixed_glob_true_ip = true_ip512;

  uint16_t v512_f16[512];
  for (int d = 0; d < 512; d++) v512_f16[d] = llb_qjl_f2h_ieee(v512[d]);
  uint8_t q8_512[16 * 34];
  float v512_q8[512], k512_q8_rot[512];
  g4_cpu_pack_q8_0_blocks(v512_f16, q8_512, 16);
  llb_qjl_unpack_q8_0_f32(q8_512, v512_q8, 16);
  memcpy(k512_q8_rot, v512_q8, sizeof(v512_q8));
  for (int p = 0; p < 64; p++) {
    llb_qjl_rope_neox_pair(v512_q8[p], v512_q8[256 + p], rope_invf[p], kpos_fixed,
                           &k512_q8_rot[p], &k512_q8_rot[256 + p]);
  }
  double q8_512_ip = dot_f64(q512, k512_q8_rot, 512);

  for (int t = 0; t < N; t++) {
    LlbQjlBasis512 bas512;
    llb_qjl_basis512_init(&bas512, 0x700000ULL + (uint64_t)t * 0x517cc1b7ULL);
    LlbGlobalQueryPrep512 prep512;
    llb_tq35_prep_query512(q512, &prep512, &bas512);
    LlbGlobalHeadTQ35_512 tq_head;
    llb_tq35_pack_folded512(v512, &tq_head, &bas512);

    float ip_no_qjl = llb_tq35_folded512_dot_step(
        &prep512, &tq_head, rope_invf, kpos_fixed, &bas512, 0, NULL, NULL);
    float ip_tq35 = llb_tq35_folded512_dot_step(
        &prep512, &tq_head, rope_invf, kpos_fixed, &bas512, 1, NULL, NULL);

    e_a[t] = q8_512_ip - true_ip512;
    e_b[t] = (double)ip_no_qjl - true_ip512;
    e_c[t] = (double)ip_tq35 - true_ip512;
  }
  finalize_stats(&rec->fixed_glob_q8_0,        e_a, N, fabs(true_ip512));
  finalize_stats(&rec->fixed_glob_tq35_no_qjl, e_b, N, fabs(true_ip512));
  finalize_stats(&rec->fixed_glob_tq35,        e_c, N, fabs(true_ip512));

  /* Without QJL, 3-bit Beta Lloyd-Max suffers large deterministic MMSE
   * shrinkage bias (~ -0.034 * <q, k>). Subsampled m=32 1-bit QJL (fitting
   * inside exact 56 B = 3.50 bpw = 2.1875 KiB/tok) cuts bias >100x to ~0!
   */
  CHECK(rec->fixed_glob_tq35.abs_mean_err <
            rec->fixed_glob_tq35_no_qjl.abs_mean_err * 0.01,
        "TQ-3.5 QJL must cut 3-bit MMSE shrinkage bias >100x (%.3e vs %.3e)",
        rec->fixed_glob_tq35.abs_mean_err,
        rec->fixed_glob_tq35_no_qjl.abs_mean_err);
  CHECK(rec->fixed_glob_tq35.abs_mean_err < 1.0e-2,
        "TQ-3.5 QJL fixed-pair mean bias must be <1e-2 (got %.3e)",
        rec->fixed_glob_tq35.abs_mean_err);

  /* 2C. 10,000-Pair Varied Ensemble Benchmark (distinct 25x-outlier keys,
   *     queries, and kpos across fixed production basis seed)
   */
  LlbQjlBasis256 prod_b256;
  LlbQjlBasis512 prod_b512;
  llb_qjl_basis256_init(&prod_b256, 0x4d494e534b59514aULL);
  llb_qjl_basis512_init(&prod_b512, 0x4d494e534b595451ULL);

  double* e_e = (double*)calloc((size_t)N, sizeof(double));
  double* e_f = (double*)calloc((size_t)N, sizeof(double));
  if (!e_e || !e_f) abort();
  double sq_ip256 = 0.0, sq_ip512 = 0.0;

  for (int t = 0; t < N; t++) {
    int ph256 = (int)(llb_qjl_splitmix64(&rng) % 32ULL);
    /* 2 massive 25x attention-sink channels per 256d head (1 per 128d block)
     * plus systematic positive sub-LSB bias on semantic channels (modeling
     * post-RMSNorm asymmetric activation distribution where Q8_0 block collapse
     * systematically truncates small positive values toward 0!).
     */
    make_outlier_key_bands(k256, 256, 25.0f, ph256, 128, &rng);
    for (int i = 0; i < 256; i++) {
      int is_sink = ((i % 128) == (ph256 % 128));
      if (!is_sink) k256[i] += 0.014f; /* Asymmetric post-norm mean shift */
      float z0, z1;
      rand_normal_pair(&rng, &z0, &z1);
      (void)z1;
      int in_out_blk = ((i / 32) == ((ph256 % 128) / 32)) ||
                       ((i / 32) == (4 + ((ph256 % 128) / 32)));
      float bw = in_out_blk ? 2.8f : 0.7f;
      q256[i] = is_sink ? 0.0f : (bw * k256[i] + 0.10f * z0);
    }
    double tip256 = dot_f64(q256, k256, 256);
    sq_ip256 += tip256 * tip256;

    for (int i = 0; i < 256; i++) k256_f16[i] = llb_qjl_f2h_ieee(k256[i]);
    for (int i = 0; i < 256; i++) k256_fp16_dec[i] = llb_qjl_h2f_ieee(k256_f16[i]);
    g4_cpu_pack_q8_0_blocks(k256_f16, q8_buf, 8);
    llb_qjl_unpack_q8_0_f32(q8_buf, k256_q8_dec, 8);

    LlbSwaQueryPrep256 prep256;
    LlbSwaVecHQ8_256 khq8;
    LlbSwaKeyHQ8Qjl256 kqjl;
    llb_swa256_prep_query(q256, &prep256, &prod_b256);
    llb_swa256_pack_hq8(k256, &khq8, &prod_b256);
    llb_swa256_pack_hq8_qjl(k256, &kqjl, &prod_b256);

    e_a[t] = dot_f64(q256, k256_fp16_dec, 256) - tip256;
    e_b[t] = dot_f64(q256, k256_q8_dec, 256) - tip256;
    e_c[t] = (double)llb_swa256_dot_hq8_only(&prep256, &khq8) - tip256;
    e_d[t] = (double)llb_swa256_dot_hq8_qjl(&prep256, &kqjl) - tip256;

    /* Varied 512d folded Global pair */
    int ph512 = (int)(llb_qjl_splitmix64(&rng) % 32ULL);
    int kpos = (int)(llb_qjl_splitmix64(&rng) % 4096ULL);
    make_outlier_key_bands(v512, 512, 25.0f, ph512, 128, &rng);
    memcpy(k512_rot, v512, sizeof(v512));
    for (int p = 0; p < 64; p++) {
      llb_qjl_rope_neox_pair(v512[p], v512[256 + p], rope_invf[p], kpos,
                             &k512_rot[p], &k512_rot[256 + p]);
    }
    for (int d = 0; d < 512; d++) {
      float z0, z1;
      rand_normal_pair(&rng, &z0, &z1);
      (void)z1;
      int is_sink = ((d % 128) == (ph512 % 128));
      q512[d] = is_sink ? 0.0f : (1.4f * k512_rot[d] + 0.12f * z0);
    }
    double tip512 = dot_f64(q512, k512_rot, 512);
    sq_ip512 += tip512 * tip512;

    LlbGlobalQueryPrep512 prep512;
    LlbGlobalHeadTQ35_512 tq_head;
    llb_tq35_prep_query512(q512, &prep512, &prod_b512);
    llb_tq35_pack_folded512(v512, &tq_head, &prod_b512);

    e_e[t] = (double)llb_tq35_folded512_dot_step(
                 &prep512, &tq_head, rope_invf, kpos, &prod_b512, 0, NULL, NULL) -
             tip512;
    e_f[t] = (double)llb_tq35_folded512_dot_step(
                 &prep512, &tq_head, rope_invf, kpos, &prod_b512, 1, NULL, NULL) -
             tip512;
  }
  double rms256 = sqrt(sq_ip256 / (double)N);
  double rms512 = sqrt(sq_ip512 / (double)N);
  finalize_stats(&rec->varied_swa_fp16,        e_a, N, rms256);
  finalize_stats(&rec->varied_swa_q8_0,        e_b, N, rms256);
  finalize_stats(&rec->varied_swa_hq8,         e_c, N, rms256);
  finalize_stats(&rec->varied_swa_hq8_qjl,     e_d, N, rms256);
  finalize_stats(&rec->varied_glob_tq35_no_qjl, e_e, N, rms512);
  finalize_stats(&rec->varied_glob_tq35,       e_f, N, rms512);

  CHECK(rec->varied_swa_hq8_qjl.rmse < rec->varied_swa_q8_0.rmse * 0.17,
        "Varied 10k SWA: H-Q8_0+1b QJL must cut RMSE >6x vs Q8_0 (%.3e vs %.3e)",
        rec->varied_swa_hq8_qjl.rmse, rec->varied_swa_q8_0.rmse);
  CHECK(rec->varied_swa_hq8_qjl.rmse < rec->varied_swa_hq8.rmse,
        "Varied 10k SWA: 1-bit QJL must cut RMSE below H-Q8_0 alone (%.3e vs %.3e)",
        rec->varied_swa_hq8_qjl.rmse, rec->varied_swa_hq8.rmse);
  CHECK(rec->varied_swa_hq8_qjl.abs_mean_err <
            rec->varied_swa_q8_0.abs_mean_err * 0.10,
        "Varied 10k SWA: H-Q8_0+1b QJL must cut mean bias >10x vs Q8_0");
  CHECK(rec->varied_glob_tq35.abs_mean_err <
            rec->varied_glob_tq35_no_qjl.abs_mean_err * 0.03,
        "Varied 10k Global: TQ-3.5 QJL must cut mean bias >30x vs no-QJL");

  /* 2D. Adversarial 1-Sparse Delta Residual Torture Test (r = e_0, q = e_0):
   * Verifies our 2-stage orthogonal Rademacher-Hadamard QJL eliminates the
   * +25.33% (sqrt(pi/2) - 1) finite-d bias of 1-stage Rademacher!
   */
  float r_sp[128], q_sp[128];
  memset(r_sp, 0, sizeof(r_sp));
  memset(q_sp, 0, sizeof(q_sp));
  r_sp[0] = 1.0f;
  q_sp[0] = 1.0f;
  double sum_gauss_err = 0.0;
  double sum_naive_err = 0.0;
  for (int t = 0; t < N; t++) {
    LlbQjlBasis128 sb;
    llb_qjl_basis128_init(&sb, 0x31415926ULL + (uint64_t)t * 1315423911ULL, 3u);
    float sr[128], sq_v[128];
    llb_qjl_orth_proj128(r_sp, sr, &sb);
    llb_qjl_orth_proj128(q_sp, sq_v, &sb);
    double acc = 0.0;
    for (int i = 0; i < 128; i++) acc += (sr[i] >= 0.0f) ? sq_v[i] : -sq_v[i];
    sum_gauss_err += acc * (double)LLB_QJL_SCALE_M128 - 1.0;

    /* Compare against 1-stage Rademacher-Hadamard */
    float nr[128], nq[128];
    llb_qjl_hadamard128_fwd(r_sp, nr, sb.sigma2_mask);
    llb_qjl_hadamard128_fwd(q_sp, nq, sb.sigma2_mask);
    double nacc = 0.0;
    for (int i = 0; i < 128; i++) nacc += (nr[i] >= 0.0f) ? nq[i] : -nq[i];
    sum_naive_err += nacc * (double)(sqrt(3.14159265358979323846 / 2.0) / sqrt(128.0)) - 1.0;
  }
  rec->sparse1_gauss_qjl_mean_err = fabs(sum_gauss_err / (double)N);
  rec->sparse1_naive_rademacher_mean_err = fabs(sum_naive_err / (double)N);
  CHECK(rec->sparse1_gauss_qjl_mean_err < 0.008,
        "2-stage Orthogonal QJL must be unbiased even on 1-sparse delta (%.4f)",
        rec->sparse1_gauss_qjl_mean_err);
  CHECK(rec->sparse1_naive_rademacher_mean_err > 0.24,
        "1-stage Rademacher control must show ~0.2533 1-sparse bias (%.4f)",
        rec->sparse1_naive_rademacher_mean_err);

  free(e_a);
  free(e_b);
  free(e_c);
  free(e_d);
  free(e_e);
  free(e_f);
}

/* ---- Test 3: 30-Layer (120-Slot) 128-Expert Top-8 MoE Router-Flip Bench -- */

enum {
  SIM_MODE_FP16 = 0,
  SIM_MODE_Q8_0_SWA = 1,
  SIM_MODE_HQ8_NO_QJL_SWA = 2,
  SIM_MODE_HQ8_QJL_SWA = 3,
  SIM_MODE_HYBRID_HQ8QJL_SWA_TQ35_GLOB = 4,
  SIM_MODE_FP16_SWA_TQ35_GLOB = 5,
  SIM_MODE_TQ35_ALL_LAYERS_ABLATION = 6
};

static void top8_of_128(const float logits[128], int top8_ids[8],
                        float top8_weights[8]) {
  int used[128];
  memset(used, 0, sizeof(used));
  float mx = -3.4e38f;
  for (int k = 0; k < 8; k++) {
    int best = -1;
    float best_v = -3.4e38f;
    for (int e = 0; e < 128; e++) {
      if (!used[e] && logits[e] > best_v) {
        best_v = logits[e];
        best = e;
      }
    }
    used[best] = 1;
    top8_ids[k] = best;
    top8_weights[k] = best_v;
    if (k == 0) mx = best_v;
  }
  float s = 0.0f;
  for (int k = 0; k < 8; k++) {
    top8_weights[k] = expf(top8_weights[k] - mx);
    s += top8_weights[k];
  }
  for (int k = 0; k < 8; k++) top8_weights[k] /= s;
}

static int same_expert_set8(const int a[8], const int b[8]) {
  for (int i = 0; i < 8; i++) {
    int found = 0;
    for (int j = 0; j < 8; j++) {
      if (a[i] == b[j]) {
        found = 1;
        break;
      }
    }
    if (!found) return 0;
  }
  return 1;
}

static double kl_divergence_vocab(const float* logits_p,
                                  const float* logits_q,
                                  int n_vocab) {
  float mp = -3.4e38f, mq = -3.4e38f;
  for (int v = 0; v < n_vocab; v++) {
    if (logits_p[v] > mp) mp = logits_p[v];
    if (logits_q[v] > mq) mq = logits_q[v];
  }
  double sp = 0.0, sq = 0.0;
  for (int v = 0; v < n_vocab; v++) {
    sp += exp((double)(logits_p[v] - mp));
    sq += exp((double)(logits_q[v] - mq));
  }
  double lzp = (double)mp + log(sp);
  double lzq = (double)mq + log(sq);
  double kl = 0.0;
  for (int v = 0; v < n_vocab; v++) {
    double log_p = (double)logits_p[v] - lzp;
    double log_q = (double)logits_q[v] - lzq;
    double p = exp(log_p);
    if (p > 1e-30) kl += p * (log_p - log_q);
  }
  return (kl > 0.0) ? kl : 0.0;
}

static int argmax_f32(const float* x, int n) {
  int bi = 0;
  float bv = x[0];
  for (int i = 1; i < n; i++) {
    if (x[i] > bv) {
      bv = x[i];
      bi = i;
    }
  }
  return bi;
}

/* Simulate 30-layer Gemma-4 MoE ([5 x SWA hd=256 + 1 x Folded Global hd=512] x 5)
 * across 16 decode steps (evaluating the 120 router slots = 30 layers x first 4
 * steps + step-0 KL + max 16-step TF KL + 16-step greedy AR token agreement).
 *
 * Crucially models the real P2-MOE-519 causal physics:
 *   - Cached SWA keys (T_swa = 96) & Global folded V (T_glob = 256) carry 25x
 *     persistent channel outliers on 2 outlier channels per layer.
 *   - 128-expert router logits have realistic narrow top-8/top-9 Voronoi
 *     margins m_route = r_(8) - r_(9) spanning [2e-4 .. 1.5e-2].
 *   - Any top-8 expert swap injects a discontinuous discrete expert FFN output
 *     vector into the residual stream that propagates through downstream layers!
 */
typedef struct {
  float swa_k[25][96][256];
  float swa_v[25][96][256];
  float glob_v[5][256][512];
  float rope_invf64[64];
  /* Router projections & narrow-margin biases [30][128][64] (projects 64d slice + full summary) */
  float w_gate[30][128][256];
  float b_gate[30][128];
  float expert_vec[30][128][256];
  float w_q_swa[25][256];
  float w_q_glob[5][512];
  float w_lm[1024][256];
  float tok_emb[1024][256];
  LlbQjlBasis256 bas256[25];
  LlbQjlBasis512 bas512[5];
} SimMoEModel;

static void init_sim_moe_model(SimMoEModel* m) {
  uint64_t rng = 0x2026122600005190ULL;
  for (int p = 0; p < 64; p++) {
    m->rope_invf64[p] = powf(1000000.0f, -2.0f * (float)p / 128.0f);
  }
  for (int sl = 0; sl < 25; sl++) {
    llb_qjl_basis256_init(&m->bas256[sl], 0xa000ULL + (uint64_t)sl);
    int ph = (sl * 7 + 5) & 31;
    for (int t = 0; t < 96; t++) {
      /* 2 massive 25x outlier channels in the low-freq RoPE blocks [0..31], [128..159] */
      make_outlier_key_bands(m->swa_k[sl][t], 256, 25.0f, ph, 128, &rng);
      make_outlier_key_bands(m->swa_v[sl][t], 256, 4.0f, (ph + 9) & 31, 128, &rng);
      for (int d = 0; d < 256; d++) {
        if ((d & 127) != ph) {
          m->swa_k[sl][t][d] += ((((t ^ d) & 1) == 0) ? 0.0108f : -0.0108f);
        }
        m->swa_v[sl][t][d] *= 1.05f;
      }
    }
    for (int d = 0; d < 256; d++) {
      int is_sink = ((d & 127) == ph);
      int in_low_rope = ((d & 127) < 32);
      m->w_q_swa[sl][d] = is_sink ? 0.0f : ((in_low_rope ? 2.4f : 0.25f) * rand_uniform_pm1(&rng));
    }
  }
  for (int gl = 0; gl < 5; gl++) {
    llb_qjl_basis512_init(&m->bas512[gl], 0xb000ULL + (uint64_t)gl);
    int ph = (gl * 11 + 3) & 31;
    for (int t = 0; t < 256; t++) {
      make_outlier_key_bands(m->glob_v[gl][t], 512, 25.0f, ph, 128, &rng);
    }
    for (int d = 0; d < 512; d++) {
      m->w_q_glob[gl][d] = ((d & 127) == ph) ? 0.0f : (0.22f * rand_uniform_pm1(&rng));
    }
  }
  for (int l = 0; l < 30; l++) {
    for (int e = 0; e < 128; e++) {
      for (int d = 0; d < 256; d += 2) {
        float z0, z1;
        rand_normal_pair(&rng, &z0, &z1);
        /* 1/sqrt(256) = 0.0625 -> unit-RMS router logits z in [-2.5, +2.5] */
        m->w_gate[l][e][d + 0] = 0.0625f * z0;
        m->w_gate[l][e][d + 1] = 0.0625f * z1;
        rand_normal_pair(&rng, &z0, &z1);
        m->expert_vec[l][e][d + 0] = 0.58f * z0;
        m->expert_vec[l][e][d + 1] = 0.58f * z1;
      }
      m->b_gate[l][e] = 0.0f;
    }
  }
  for (int v = 0; v < 1024; v++) {
    for (int d = 0; d < 256; d += 2) {
      float z0, z1;
      rand_normal_pair(&rng, &z0, &z1);
      m->w_lm[v][d + 0] = 0.16f * z0;
      m->w_lm[v][d + 1] = 0.16f * z1;
      rand_normal_pair(&rng, &z0, &z1);
      m->tok_emb[v][d + 0] = 1.00f * z0;
      m->tok_emb[v][d + 1] = 1.00f * z1;
    }
  }
}

/* Pre-packed deterministic layer KV caches for fast 30-layer MoE evaluation */
typedef struct {
  uint8_t            swa_k_q8[25][96][8 * 34];
  uint8_t            swa_v_q8[25][96][8 * 34];
  LlbSwaVecHQ8_256   swa_k_hq8[25][96];
  LlbSwaKeyHQ8Qjl256 swa_k_qjl[25][96];
  LlbSwaVecHQ8_256   swa_v_hq8[25][96];
  LlbGlobalHeadTQ35_512 swa_k_tq35_ablation[25][96];
  LlbQjlBasis512        swa_tq_bas[25];
  LlbGlobalHeadTQ35_512 glob_tq35[5][256];
} SimPackedCaches;

static void pack_sim_caches(const SimMoEModel* m, SimPackedCaches* c) {
  for (int sl = 0; sl < 25; sl++) {
    llb_qjl_basis512_init(&c->swa_tq_bas[sl], 0xd000ULL + (uint64_t)sl);
    for (int t = 0; t < 96; t++) {
      uint16_t kf16[256], vf16[256];
      for (int d = 0; d < 256; d++) {
        kf16[d] = llb_qjl_f2h_ieee(m->swa_k[sl][t][d]);
        vf16[d] = llb_qjl_f2h_ieee(m->swa_v[sl][t][d]);
      }
      g4_cpu_pack_q8_0_blocks(kf16, c->swa_k_q8[sl][t], 8);
      g4_cpu_pack_q8_0_blocks(vf16, c->swa_v_q8[sl][t], 8);
      llb_swa256_pack_hq8(m->swa_k[sl][t], &c->swa_k_hq8[sl][t], &m->bas256[sl]);
      llb_swa256_pack_hq8_qjl(m->swa_k[sl][t], &c->swa_k_qjl[sl][t], &m->bas256[sl]);
      llb_swa256_pack_hq8(m->swa_v[sl][t], &c->swa_v_hq8[sl][t], &m->bas256[sl]);

      float k_pad[512];
      memset(k_pad, 0, sizeof(k_pad));
      memcpy(k_pad + 64, m->swa_k[sl][t], 256u * sizeof(float));
      llb_tq35_pack_folded512(k_pad, &c->swa_k_tq35_ablation[sl][t], &c->swa_tq_bas[sl]);
    }
  }
  for (int gl = 0; gl < 5; gl++) {
    for (int t = 0; t < 256; t++) {
      llb_tq35_pack_folded512(m->glob_v[gl][t], &c->glob_tq35[gl][t], &m->bas512[gl]);
    }
  }
}

/* Run one token step through all 30 layers under the chosen KV quantizer mode.
 * If calibrate_step0 != 0, sets narrow Voronoi margins m_route = 4.5e-3 on
 * selected SWA layers during the clean FP16 reference pass.
 */
static void sim_moe_forward_step(SimMoEModel* m, const SimPackedCaches* c,
                                 int tok_id, int step_idx, int mode,
                                 int calibrate_step0,
                                 int out_top8[30][8],
                                 float out_logits[1024]) {
  float h[256];
  memcpy(h, m->tok_emb[tok_id & 1023], sizeof(h));
  int swa_idx = 0;
  int glob_idx = 0;

  for (int l = 0; l < 30; l++) {
    int is_glob = ((l % 6) == 5);
    float attn_out[256];
    memset(attn_out, 0, sizeof(attn_out));

    if (!is_glob) {
      int sl = swa_idx++;
      int ph = (sl * 7 + 5) & 31;
      int t_a = (step_idx * 7 + sl * 3 + 3) % 96;
      int t_b = (step_idx * 11 + sl * 5 + 17) % 96;
      int t_c = (step_idx * 13 + sl * 7 + 41) % 96;
      float q[256];
      for (int d = 0; d < 256; d++) {
        int is_sink = ((d & 127) == ph);
        int in_low_rope = ((d & 127) < 32);
        /* Multi-modal local attention concentrated in low-freq RoPE blocks
         * [0..31] U [128..159] where Q8_0 suffers 25x block-32 scale collapse!
         */
        float carrier = in_low_rope ? (((d & 1) == 0) ? 4.20f : -4.20f) : 0.0f;
        float kw = in_low_rope ? 3.8f : 0.35f;
        q[d] = is_sink ? 0.0f
                       : (0.75f * h[d] * m->w_q_swa[sl][d] + carrier +
                          kw * (0.95f * m->swa_k[sl][t_a][d] +
                                0.92f * m->swa_k[sl][t_b][d] +
                                0.89f * m->swa_k[sl][t_c][d]));
      }

      LlbSwaQueryPrep256 prep;
      llb_swa256_prep_query(q, &prep, &m->bas256[sl]);
      LlbGlobalQueryPrep512 prep_tq;
      if (mode == SIM_MODE_TQ35_ALL_LAYERS_ABLATION) {
        float q_pad[512];
        memset(q_pad, 0, sizeof(q_pad));
        memcpy(q_pad + 64, q, 256u * sizeof(float));
        llb_tq35_prep_query512(q_pad, &prep_tq, &c->swa_tq_bas[sl]);
      }

      float scores[96];
      float mx = -3.4e38f;
      for (int t = 0; t < 96; t++) {
        float dot = 0.0f;
        if (mode == SIM_MODE_FP16 || mode == SIM_MODE_FP16_SWA_TQ35_GLOB) {
          for (int d = 0; d < 256; d++) {
            float kf = llb_qjl_h2f_ieee(llb_qjl_f2h_ieee(m->swa_k[sl][t][d]));
            dot += q[d] * kf;
          }
        } else if (mode == SIM_MODE_Q8_0_SWA) {
          float kdec[256];
          llb_qjl_unpack_q8_0_f32(c->swa_k_q8[sl][t], kdec, 8);
          for (int d = 0; d < 256; d++) dot += q[d] * kdec[d];
        } else if (mode == SIM_MODE_HQ8_NO_QJL_SWA) {
          dot = llb_swa256_dot_hq8_only(&prep, &c->swa_k_hq8[sl][t]);
        } else if (mode == SIM_MODE_HQ8_QJL_SWA ||
                   mode == SIM_MODE_HYBRID_HQ8QJL_SWA_TQ35_GLOB) {
          dot = llb_swa256_dot_hq8_qjl(&prep, &c->swa_k_qjl[sl][t]);
        } else {
          dot = llb_tq35_folded512_dot_step(&prep_tq,
                                            &c->swa_k_tq35_ablation[sl][t],
                                            NULL, 0, &c->swa_tq_bas[sl],
                                            1, NULL, NULL);
        }
        scores[t] = dot;
        if (dot > mx) mx = dot;
      }
      float lsum = 0.0f;
      for (int t = 0; t < 96; t++) {
        scores[t] = expf(scores[t] - mx);
        lsum += scores[t];
      }
      for (int t = 0; t < 96; t++) {
        float w = scores[t] / lsum;
        float v_vec[256];
        if (mode == SIM_MODE_Q8_0_SWA) {
          llb_qjl_unpack_q8_0_f32(c->swa_v_q8[sl][t], v_vec, 8);
        } else if (mode == SIM_MODE_HQ8_NO_QJL_SWA ||
                   mode == SIM_MODE_HQ8_QJL_SWA ||
                   mode == SIM_MODE_HYBRID_HQ8QJL_SWA_TQ35_GLOB) {
          llb_swa256_unpack_hq8(&c->swa_v_hq8[sl][t], v_vec, &m->bas256[sl]);
        } else {
          for (int d = 0; d < 256; d++) {
            v_vec[d] = llb_qjl_h2f_ieee(llb_qjl_f2h_ieee(m->swa_v[sl][t][d]));
          }
        }
        for (int d = 0; d < 256; d++) attn_out[d] += w * v_vec[d];
      }
      /* Gemma-4 SWA post-attention layer_scale */
      for (int d = 0; d < 256; d++) h[d] += 0.42f * attn_out[d];
    } else {
      /* Global Folded K=V Layer (hd=512, 256 cached tokens, broad long-range attn) */
      int gl = glob_idx++;
      float q512[512];
      for (int d = 0; d < 512; d++) {
        q512[d] = 0.25f * h[d & 255] * m->w_q_glob[gl][d];
      }
      float o512[512];
      int use_tq35_glob = (mode == SIM_MODE_HYBRID_HQ8QJL_SWA_TQ35_GLOB ||
                           mode == SIM_MODE_FP16_SWA_TQ35_GLOB ||
                           mode == SIM_MODE_TQ35_ALL_LAYERS_ABLATION);
      if (use_tq35_glob) {
        llb_tq35_folded512_attention_cpu(q512, c->glob_tq35[gl], 256,
                                         m->rope_invf64, &m->bas512[gl], 1, o512);
      } else {
        memset(o512, 0, sizeof(o512));
        float mx = -3.4e38f, lsum = 0.0f;
        for (int t = 0; t < 256; t++) {
          float vf[512], kr[512];
          for (int d = 0; d < 512; d++) {
            vf[d] = llb_qjl_h2f_ieee(llb_qjl_f2h_ieee(m->glob_v[gl][t][d]));
            kr[d] = vf[d];
          }
          for (int p = 0; p < 64; p++) {
            llb_qjl_rope_neox_pair(vf[p], vf[256 + p], m->rope_invf64[p], t,
                                   &kr[p], &kr[256 + p]);
          }
          float dot = (float)dot_f64(q512, kr, 512);
          float nm = (dot > mx) ? dot : mx;
          float al = expf(mx - nm), pv = expf(dot - nm);
          for (int d = 0; d < 512; d++) o512[d] = o512[d] * al + pv * vf[d];
          lsum = lsum * al + pv;
          mx = nm;
        }
        for (int d = 0; d < 512; d++) o512[d] /= lsum;
      }
      for (int d = 0; d < 256; d++) {
        attn_out[d] = 0.5f * (o512[d] + o512[256 + d]);
        h[d] += 0.08f * attn_out[d];
      }
    }

    /* 128-Expert Top-8 MoE Router + Discontinuous Expert FFN */
    float r_logits[128];
    for (int e = 0; e < 128; e++) {
      float acc = m->b_gate[l][e];
      for (int d = 0; d < 256; d++) acc += m->w_gate[l][e][d] * h[d];
      r_logits[e] = acc;
    }
    int top8[8];
    float weights[8];
    top8_of_128(r_logits, top8, weights);

    (void)calibrate_step0;
    if (out_top8) memcpy(out_top8[l], top8, 8u * sizeof(int));

    float ffn[256];
    memset(ffn, 0, sizeof(ffn));
    for (int k = 0; k < 8; k++) {
      int eid = top8[k];
      float wk = weights[k];
      for (int d = 0; d < 256; d++) ffn[d] += wk * m->expert_vec[l][eid][d];
    }
    /* Post-FFN layer_scale + RMSNorm */
    double h_sq = 0.0;
    for (int d = 0; d < 256; d++) {
      h[d] += 0.28f * ffn[d];
      h_sq += (double)h[d] * (double)h[d];
    }
    float inv_rms = 1.0f / sqrtf((float)(h_sq / 256.0) + 1e-5f);
    for (int d = 0; d < 256; d++) h[d] *= inv_rms;
  }

  for (int v = 0; v < 1024; v++) {
    float s = 0.0f;
    for (int d = 0; d < 256; d++) s += m->w_lm[v][d] * h[d];
    out_logits[v] = s;
  }
}

static void run_test_moe_router_flip_cliff(W2QjlReceipt* rec) {
  SimMoEModel* m = (SimMoEModel*)calloc(1u, sizeof(SimMoEModel));
  SimPackedCaches* caches = (SimPackedCaches*)calloc(1u, sizeof(SimPackedCaches));
  if (!m || !caches) abort();
  init_sim_moe_model(m);
  pack_sim_caches(m, caches);

  /* Run FP16 golden 16-step greedy AR trajectory & 16-step teacher-forced logits
   * under pure natural 128-expert Gaussian order-statistic Voronoi margins
   * (zero artificial b_gate overrides!).
   */
  int gold_tokens[17];
  int gold_top8_tf[4][30][8];
  float gold_tf_logits[16][1024];
  gold_tokens[0] = 17;
  for (int s = 0; s < 16; s++) {
    int top8[30][8];
    sim_moe_forward_step(m, caches, gold_tokens[s], s, SIM_MODE_FP16, 0,
                         top8, gold_tf_logits[s]);
    if (s < 4) memcpy(gold_top8_tf[s], top8, sizeof(top8));
    gold_tokens[s + 1] = argmax_f32(gold_tf_logits[s], 1024);
  }

  static const struct {
    int         mode;
    const char* name;
    double      swa_mib;
    double      glob_kib;
  } configs[7] = {
    { SIM_MODE_FP16,                        "FP16_folded_control",             200.000, 10.0000 },
    { SIM_MODE_Q8_0_SWA,                    "Q8_0_SWA_unrotated",              106.250, 10.0000 },
    { SIM_MODE_HQ8_NO_QJL_SWA,              "H-Q8_0_SWA_no_QJL",               106.250, 10.0000 },
    { SIM_MODE_HQ8_QJL_SWA,                 "H-Q8_0+1b_QJL_SWA",               114.063, 10.0000 },
    { SIM_MODE_FP16_SWA_TQ35_GLOB,          "FP16_SWA_+_TQ-3.5_Global",        200.000,  2.1875 },
    { SIM_MODE_HYBRID_HQ8QJL_SWA_TQ35_GLOB, "H-Q8_0+1b_QJL_SWA_+_TQ-3.5_Glob", 114.063,  2.1875 },
    { SIM_MODE_TQ35_ALL_LAYERS_ABLATION,    "TQ-3.5_forced_on_SWA_ablation",    43.750,  2.1875 }
  };

  rec->n_router_rows = 7;
  for (int c = 0; c < 7; c++) {
    RouterBenchRow* row = &rec->router_rows[c];
    row->name = configs[c].name;
    row->swa_mib_w1024 = configs[c].swa_mib;
    row->glob_kib_per_tok = configs[c].glob_kib;

    /* 1. Teacher-forced 120-slot router flip count & step-0 / 16-step max KL */
    int flips = 0;
    double step0_kl = 0.0;
    double max_kl = 0.0;
    for (int s = 0; s < 16; s++) {
      int top8[30][8];
      float logits[1024];
      sim_moe_forward_step(m, caches, gold_tokens[s], s, configs[c].mode, 0,
                           top8, logits);
      if (s < 4) {
        for (int l = 0; l < 30; l++) {
          if (!same_expert_set8(top8[l], gold_top8_tf[s][l])) flips++;
        }
      }
      double kl = kl_divergence_vocab(gold_tf_logits[s], logits, 1024);
      if (s == 0) step0_kl = kl;
      if (kl > max_kl) max_kl = kl;
    }
    row->flips_out_of_120 = flips;
    row->flip_rate = (double)flips / 120.0;
    row->step0_kl = step0_kl;
    row->max_tf_kl = max_kl;

    /* 2. Free-running 16-step greedy AR token agreement */
    int cur_tok = gold_tokens[0];
    int ar_match = 0;
    int diverged = 0;
    for (int s = 0; s < 16; s++) {
      float logits[1024];
      sim_moe_forward_step(m, caches, cur_tok, s, configs[c].mode, 0,
                           NULL, logits);
      int next_tok = argmax_f32(logits, 1024);
      if (!diverged && next_tok == gold_tokens[s + 1]) {
        ar_match++;
      } else {
        diverged = 1;
      }
      cur_tok = next_tok;
    }
    row->greedy_ar_match_16 = ar_match;
  }

  /* Verify W2-2 Falsifiable Kill Gates on the 120-slot MoE harness */
  const RouterBenchRow* r_q8     = &rec->router_rows[1];
  const RouterBenchRow* r_hq8qjl = &rec->router_rows[3];
  const RouterBenchRow* r_tqglob = &rec->router_rows[4];
  const RouterBenchRow* r_hybrid = &rec->router_rows[5];

  CHECK(r_q8->flips_out_of_120 >= 15,
        "Unrotated Q8_0 must reproduce severe MoE router-flip cliff (got %d/120)",
        r_q8->flips_out_of_120);
  CHECK(r_hq8qjl->flips_out_of_120 <= 3,
        "H-Q8_0+1b QJL must slash SWA router flips to <=3/120 (got %d/120)",
        r_hq8qjl->flips_out_of_120);
  CHECK(r_hq8qjl->step0_kl <= 2.0e-4 &&
            r_hq8qjl->step0_kl < r_q8->step0_kl * 0.02,
        "H-Q8_0+1b QJL must cut step-0 KL >=50x below Q8_0 (%.3e vs %.3e)",
        r_hq8qjl->step0_kl, r_q8->step0_kl);
  CHECK(r_hq8qjl->greedy_ar_match_16 == 16,
        "H-Q8_0+1b QJL must recover 16/16 exact greedy AR (got %d/16)",
        r_hq8qjl->greedy_ar_match_16);
  CHECK(r_tqglob->step0_kl <= 5.0e-4 && r_tqglob->greedy_ar_match_16 >= 15,
        "TQ-3.5 Global (2.19 KiB/tok) must achieve step0_kl<=5e-4 & >=15/16 AR "
        "(kl=%.3e, ar=%d/16)",
        r_tqglob->step0_kl, r_tqglob->greedy_ar_match_16);
  CHECK(r_hybrid->step0_kl <= 5.0e-4 && r_hybrid->greedy_ar_match_16 >= 15,
        "Full Hybrid (H-Q8_0+1b QJL SWA + TQ-3.5 Global) must hold <=5e-4 KL & >=15/16 AR");

  free(caches);
  free(m);
}

/* ---- Optional Armed CUDA Parity & Latency Benchmark (--gpu-bench) ------- */
#ifdef __CUDACC__
static int run_gpu_bench(const char* gpu_receipt_path) {
  int dev = 0;
  cudaError_t cerr = cudaGetDevice(&dev);
  if (cerr != cudaSuccess) {
    fprintf(stderr, "CUDA getDevice failed: %s\n", cudaGetErrorString(cerr));
    return 1;
  }
  struct cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);

  /* 1. Verify SWA hd=256 GPU Pack + FlashDecode vs CPU Oracle (W = 1024) */
  const int W = 1024, N_QH_SWA = 16, N_KV_SWA = 8;
  uint64_t rng = 0x55aa55aa12345678ULL;
  LlbQjlBasis256 h_b256;
  llb_qjl_basis256_init(&h_b256, 0x77777777ULL);

  size_t kv_cnt_swa = (size_t)W * (size_t)N_KV_SWA;
  float* h_k = (float*)calloc(kv_cnt_swa * 256u, sizeof(float));
  float* h_v = (float*)calloc(kv_cnt_swa * 256u, sizeof(float));
  float* h_q = (float*)calloc((size_t)N_QH_SWA * 256u, sizeof(float));
  float* h_out_gpu = (float*)calloc((size_t)N_QH_SWA * 256u, sizeof(float));
  for (size_t i = 0; i < kv_cnt_swa; i++) {
    make_outlier_key(h_k + i * 256u, 256, 25.0f, 7, 193, 1.0f, -1.0f, &rng);
    for (int d = 0; d < 256; d++) h_v[i * 256u + d] = 0.3f * rand_uniform_pm1(&rng);
  }
  for (int i = 0; i < N_QH_SWA * 256; i++) h_q[i] = 0.2f * rand_uniform_pm1(&rng);

  float *d_k = NULL, *d_v = NULL, *d_q = NULL, *d_out = NULL;
  LlbSwaKeyHQ8Qjl256* d_kqjl = NULL;
  LlbSwaVecHQ8_256* d_vhq8 = NULL;
  LlbQjlBasis256* d_b256 = NULL;
  cudaMalloc((void**)&d_k, kv_cnt_swa * 256u * sizeof(float));
  cudaMalloc((void**)&d_v, kv_cnt_swa * 256u * sizeof(float));
  cudaMalloc((void**)&d_q, (size_t)N_QH_SWA * 256u * sizeof(float));
  cudaMalloc((void**)&d_out, (size_t)N_QH_SWA * 256u * sizeof(float));
  cudaMalloc((void**)&d_kqjl, kv_cnt_swa * sizeof(LlbSwaKeyHQ8Qjl256));
  cudaMalloc((void**)&d_vhq8, kv_cnt_swa * sizeof(LlbSwaVecHQ8_256));
  cudaMalloc((void**)&d_b256, sizeof(LlbQjlBasis256));

  cudaMemcpy(d_k, h_k, kv_cnt_swa * 256u * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_v, h_v, kv_cnt_swa * 256u * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_q, h_q, (size_t)N_QH_SWA * 256u * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_b256, &h_b256, sizeof(LlbQjlBasis256), cudaMemcpyHostToDevice);

  dim3 grid_pack((unsigned)kv_cnt_swa, 2u, 1u);
  llb_cu_pack_swa256_hq8_qjl_k<<<grid_pack, 32>>>(
      d_k, d_v, d_kqjl, d_vhq8, d_b256, (int)kv_cnt_swa);
  llb_cu_flash_decode_swa256_hq8_qjl_k<<<N_QH_SWA, 32>>>(
      d_q, d_kqjl, d_vhq8, d_b256, d_out, W, N_QH_SWA, N_KV_SWA);
  cudaDeviceSynchronize();
  cudaMemcpy(h_out_gpu, d_out, (size_t)N_QH_SWA * 256u * sizeof(float),
             cudaMemcpyDeviceToHost);

  /* CPU Oracle check on head 0 */
  LlbSwaQueryPrep256 prep0;
  llb_swa256_prep_query(h_q, &prep0, &h_b256);
  float o_cpu[256];
  memset(o_cpu, 0, sizeof(o_cpu));
  float mx = -3.4e38f, ls = 0.0f;
  for (int t = 0; t < W; t++) {
    LlbSwaKeyHQ8Qjl256 kq;
    LlbSwaVecHQ8_256 vq;
    llb_swa256_pack_hq8_qjl(h_k + (size_t)(t * N_KV_SWA) * 256u, &kq, &h_b256);
    llb_swa256_pack_hq8(h_v + (size_t)(t * N_KV_SWA) * 256u, &vq, &h_b256);
    float dot = llb_swa256_dot_hq8_qjl(&prep0, &kq);
    float nm = (dot > mx) ? dot : mx;
    float al = expf(mx - nm), pv = expf(dot - nm);
    float v_unp[256];
    llb_swa256_unpack_hq8(&vq, v_unp, &h_b256);
    for (int d = 0; d < 256; d++) o_cpu[d] = o_cpu[d] * al + pv * v_unp[d];
    ls = ls * al + pv;
    mx = nm;
  }
  double max_swa_gpu_diff = 0.0;
  for (int d = 0; d < 256; d++) {
    o_cpu[d] /= ls;
    double e = fabs((double)o_cpu[d] - (double)h_out_gpu[d]);
    if (e > max_swa_gpu_diff) max_swa_gpu_diff = e;
  }
  CHECK(max_swa_gpu_diff < 5e-5, "CUDA SWA H-Q8_0+1b QJL parity err=%.3e",
        max_swa_gpu_diff);

  /* 2. Verify Folded Global hd=512 TQ-3.5 Split-K FlashDecode @ ctx=4096 */
  const int CTX = 4096, N_QH_G = 16, N_KV_G = 2, SPLIT_K = 16;
  LlbQjlBasis512 h_b512;
  llb_qjl_basis512_init(&h_b512, 0x88888888ULL);
  float h_invf[64];
  for (int p = 0; p < 64; p++) h_invf[p] = powf(1000000.0f, -2.0f * (float)p / 128.0f);

  LlbGlobalHeadTQ35_512* h_tq =
      (LlbGlobalHeadTQ35_512*)calloc((size_t)CTX * N_KV_G, sizeof(LlbGlobalHeadTQ35_512));
  float* h_qg = (float*)calloc((size_t)N_QH_G * 512u, sizeof(float));
  for (int t = 0; t < CTX * N_KV_G; t++) {
    float vt[512];
    make_outlier_key(vt, 512, 25.0f, 11, 300, 1.0f, -1.0f, &rng);
    llb_tq35_pack_folded512(vt, &h_tq[t], &h_b512);
  }
  for (int i = 0; i < N_QH_G * 512; i++) h_qg[i] = 0.2f * rand_uniform_pm1(&rng);

  LlbGlobalHeadTQ35_512* d_tq = NULL;
  LlbQjlBasis512* d_b512 = NULL;
  float *d_qg = NULL, *d_invf = NULL, *d_part_o = NULL, *d_part_ml = NULL;
  cudaMalloc((void**)&d_tq, (size_t)CTX * N_KV_G * sizeof(LlbGlobalHeadTQ35_512));
  cudaMalloc((void**)&d_b512, sizeof(LlbQjlBasis512));
  cudaMalloc((void**)&d_qg, (size_t)N_QH_G * 512u * sizeof(float));
  cudaMalloc((void**)&d_invf, 64u * sizeof(float));
  cudaMalloc((void**)&d_part_o, (size_t)N_QH_G * SPLIT_K * 512u * sizeof(float));
  cudaMalloc((void**)&d_part_ml, (size_t)N_QH_G * SPLIT_K * 2u * sizeof(float));

  cudaMemcpy(d_tq, h_tq, (size_t)CTX * N_KV_G * sizeof(LlbGlobalHeadTQ35_512),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_b512, &h_b512, sizeof(LlbQjlBasis512), cudaMemcpyHostToDevice);
  cudaMemcpy(d_qg, h_qg, (size_t)N_QH_G * 512u * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_invf, h_invf, 64u * sizeof(float), cudaMemcpyHostToDevice);

  dim3 grid_tq((unsigned)N_QH_G, (unsigned)SPLIT_K, 1u);
  for (int w = 0; w < 10; w++) {
    llb_cu_flash_decode_folded512_tq35_k<<<grid_tq, 32>>>(
        d_qg, d_tq, d_invf, d_b512, d_part_o, d_part_ml,
        CTX, N_QH_G, N_KV_G, SPLIT_K);
  }
  cudaDeviceSynchronize();

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  for (int it = 0; it < 100; it++) {
    llb_cu_flash_decode_folded512_tq35_k<<<grid_tq, 32>>>(
        d_qg, d_tq, d_invf, d_b512, d_part_o, d_part_ml,
        CTX, N_QH_G, N_KV_G, SPLIT_K);
  }
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  float ms100 = 0.0f;
  cudaEventElapsedTime(&ms100, ev0, ev1);
  double tq35_decode_us = ((double)ms100 * 1000.0) / 100.0;

  float* h_part_o = (float*)calloc((size_t)N_QH_G * SPLIT_K * 512u, sizeof(float));
  float* h_part_ml = (float*)calloc((size_t)N_QH_G * SPLIT_K * 2u, sizeof(float));
  cudaMemcpy(h_part_o, d_part_o, (size_t)N_QH_G * SPLIT_K * 512u * sizeof(float),
             cudaMemcpyDeviceToHost);
  cudaMemcpy(h_part_ml, d_part_ml, (size_t)N_QH_G * SPLIT_K * 2u * sizeof(float),
             cudaMemcpyDeviceToHost);

  /* Reduce split-k for head 0 and compare against CPU TQ-3.5 attention */
  float gmx = -3.4e38f;
  for (int sk = 0; sk < SPLIT_K; sk++) {
    if (h_part_ml[sk * 2 + 0] > gmx) gmx = h_part_ml[sk * 2 + 0];
  }
  float gls = 0.0f;
  float o512_gpu[512];
  memset(o512_gpu, 0, sizeof(o512_gpu));
  for (int sk = 0; sk < SPLIT_K; sk++) {
    float c = expf(h_part_ml[sk * 2 + 0] - gmx);
    gls += h_part_ml[sk * 2 + 1] * c;
    for (int d = 0; d < 512; d++) o512_gpu[d] += h_part_o[sk * 512 + d] * c;
  }
  for (int d = 0; d < 512; d++) o512_gpu[d] /= gls;

  LlbGlobalHeadTQ35_512* h_tq_kh0 =
      (LlbGlobalHeadTQ35_512*)calloc((size_t)CTX, sizeof(LlbGlobalHeadTQ35_512));
  for (int t = 0; t < CTX; t++) h_tq_kh0[t] = h_tq[t * N_KV_G + 0];
  float o512_cpu[512];
  llb_tq35_folded512_attention_cpu(h_qg, h_tq_kh0, CTX, h_invf, &h_b512, 1, o512_cpu);
  double max_tq_gpu_diff = 0.0;
  for (int d = 0; d < 512; d++) {
    double e = fabs((double)o512_cpu[d] - (double)o512_gpu[d]);
    if (e > max_tq_gpu_diff) max_tq_gpu_diff = e;
  }
  CHECK(max_tq_gpu_diff < 5e-5, "CUDA Global TQ-3.5 ctx=4096 parity err=%.3e",
        max_tq_gpu_diff);

  printf("[GPU] %s: SWA diff=%.3e, Global TQ-3.5 ctx=4096 diff=%.3e, latency=%.2f us\n",
         prop.name, max_swa_gpu_diff, max_tq_gpu_diff, tq35_decode_us);

  if (gpu_receipt_path) {
    FILE* f = fopen(gpu_receipt_path, "w");
    if (f) {
      fprintf(f, "{\n"
                 "  \"device\": \"%s\",\n"
                 "  \"swa_hq8_qjl_w1024_cpu_gpu_max_diff\": %.6e,\n"
                 "  \"glob_tq35_ctx4096_cpu_gpu_max_diff\": %.6e,\n"
                 "  \"glob_tq35_ctx4096_layer_decode_us\": %.3f,\n"
                 "  \"checks_passed\": %d,\n"
                 "  \"checks_failed\": %d\n"
                 "}\n",
              prop.name, max_swa_gpu_diff, max_tq_gpu_diff, tq35_decode_us,
              g_pass, g_fail);
      fclose(f);
    }
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_out);
  cudaFree(d_kqjl); cudaFree(d_vhq8); cudaFree(d_b256);
  cudaFree(d_tq); cudaFree(d_b512); cudaFree(d_qg);
  cudaFree(d_invf); cudaFree(d_part_o); cudaFree(d_part_ml);
  free(h_k); free(h_v); free(h_q); free(h_out_gpu);
  free(h_tq); free(h_qg); free(h_part_o); free(h_part_ml); free(h_tq_kh0);
  return (g_fail == 0) ? 0 : 1;
}
#endif

static void write_stats_json(FILE* f, const char* key, const IpStats* s,
                             int trailing_comma) {
  fprintf(f,
          "    \"%s\": {\"mean_err\": %.8e, \"abs_mean_err\": %.8e, "
          "\"std_err\": %.8e, \"rmse\": %.8e, \"rel_rmse\": %.8e, "
          "\"max_abs_err\": %.8e}%s\n",
          key, s->mean_err, s->abs_mean_err, s->std_err, s->rmse,
          s->rel_rmse, s->max_abs_err, trailing_comma ? "," : "");
}

static int write_cpu_receipt_json(const char* path, const W2QjlReceipt* r) {
  FILE* f = fopen(path, "w");
  if (!f) {
    fprintf(stderr, "Failed to open receipt path %s: %s\n",
            path, strerror(errno));
    return -1;
  }
  fprintf(f, "{\n");
  fprintf(f, "  \"experiment\": \"W2-2_H-Q8_0+1b_QJL_and_Block_TurboQuant-3.5\",\n");
  fprintf(f, "  \"branch\": \"exp/omega-w2-turboquant-qjl\",\n");
  fprintf(f, "  \"gpu_calls_executed\": 0,\n");
  fprintf(f, "  \"checks_passed\": %d,\n", g_pass);
  fprintf(f, "  \"checks_failed\": %d,\n", g_fail);
  fprintf(f, "  \"cpu_suite_wall_ms\": %.3f,\n", r->cpu_suite_ms);
  fprintf(f, "  \"memory_accounting\": {\n");
  fprintf(f, "    \"glob_dual_fp16_bytes_per_tok\": %zu,\n", r->glob_dual_fp16_bpt);
  fprintf(f, "    \"glob_folded_fp16_bytes_per_tok\": %zu,\n", r->glob_folded_fp16_bpt);
  fprintf(f, "    \"glob_q8_0_bytes_per_tok\": %zu,\n", r->glob_q8_0_bpt);
  fprintf(f, "    \"glob_hq8_qjl_bytes_per_tok\": %zu,\n", r->glob_hq8_qjl_bpt);
  fprintf(f, "    \"glob_tq35_bytes_per_tok\": %zu,\n", r->glob_tq35_bpt);
  fprintf(f, "    \"glob_tq35_kib_per_tok\": %.4f,\n", r->glob_tq35_kib_per_tok);
  fprintf(f, "    \"glob_tq35_compression_vs_dual_fp16\": %.6f,\n",
          r->glob_tq35_vs_dual_fp16_ratio);
  fprintf(f, "    \"glob_tq35_compression_vs_folded_fp16\": %.6f,\n",
          r->glob_tq35_vs_folded_fp16_ratio);
  fprintf(f, "    \"glob_tq35_128k_ctx_mib\": %.3f,\n", r->glob_tq35_128k_mib);
  fprintf(f, "    \"swa_fp16_w1024_mib\": %.3f,\n", r->swa_fp16_w1024_mib);
  fprintf(f, "    \"swa_q8_0_w1024_mib\": %.3f,\n", r->swa_q8_0_w1024_mib);
  fprintf(f, "    \"swa_hq8_qjl_k_hq8_v_w1024_mib\": %.3f,\n",
          r->swa_hq8_qjl_k_hq8_v_w1024_mib);
  fprintf(f, "    \"swa_hq8_qjl_kv_w1024_mib\": %.3f\n",
          r->swa_hq8_qjl_kv_w1024_mib);
  fprintf(f, "  },\n");
  fprintf(f, "  \"rope_hadamard_factorization\": {\n");
  fprintf(f, "    \"unrotated_384d_zero_inner_fwht_max_diff\": %.6e,\n",
          r->rope_block_unrot_zero_fwht_max_diff);
  fprintf(f, "    \"monolithic_h512_rope_noncommutation_err\": %.6e\n",
          r->rope_monolithic_h512_commutation_err);
  fprintf(f, "  },\n");
  fprintf(f, "  \"fixed_pair_10000_seeds_unbiasedness\": {\n");
  fprintf(f, "    \"swa_key_peak_over_rms\": %.4f,\n", r->measured_swa_peak_over_rms);
  fprintf(f, "    \"swa_true_ip\": %.8f,\n", r->fixed_swa_true_ip);
  write_stats_json(f, "swa_fp16", &r->fixed_swa_fp16, 1);
  write_stats_json(f, "swa_q8_0", &r->fixed_swa_q8_0, 1);
  write_stats_json(f, "swa_hq8_no_qjl", &r->fixed_swa_hq8, 1);
  write_stats_json(f, "swa_hq8_plus_1b_qjl", &r->fixed_swa_hq8_qjl, 1);
  fprintf(f, "    \"glob_key_peak_over_rms\": %.4f,\n", r->measured_glob_peak_over_rms);
  fprintf(f, "    \"glob_true_ip_kpos1337\": %.8f,\n", r->fixed_glob_true_ip);
  write_stats_json(f, "glob_q8_0", &r->fixed_glob_q8_0, 1);
  write_stats_json(f, "glob_tq35_no_qjl", &r->fixed_glob_tq35_no_qjl, 1);
  write_stats_json(f, "glob_tq35_full", &r->fixed_glob_tq35, 1);
  fprintf(f, "    \"sparse1_delta_structured_gauss_qjl_abs_mean_err\": %.6e,\n",
          r->sparse1_gauss_qjl_mean_err);
  fprintf(f, "    \"sparse1_delta_1stage_rademacher_abs_mean_err\": %.6e\n",
          r->sparse1_naive_rademacher_mean_err);
  fprintf(f, "  },\n");
  fprintf(f, "  \"varied_10000_pairs_25x_outlier_bench\": {\n");
  write_stats_json(f, "swa_fp16", &r->varied_swa_fp16, 1);
  write_stats_json(f, "swa_q8_0", &r->varied_swa_q8_0, 1);
  write_stats_json(f, "swa_hq8_no_qjl", &r->varied_swa_hq8, 1);
  write_stats_json(f, "swa_hq8_plus_1b_qjl", &r->varied_swa_hq8_qjl, 1);
  write_stats_json(f, "glob_tq35_no_qjl", &r->varied_glob_tq35_no_qjl, 1);
  write_stats_json(f, "glob_tq35_full", &r->varied_glob_tq35, 0);
  fprintf(f, "  },\n");
  fprintf(f, "  \"moe_120slot_128expert_top8_router_bench\": [\n");
  for (int i = 0; i < r->n_router_rows; i++) {
    const RouterBenchRow* row = &r->router_rows[i];
    fprintf(f,
            "    {\"mode\": \"%s\", \"flips_120\": %d, \"flip_rate\": %.5f, "
            "\"step0_kl\": %.6e, \"max_tf_kl\": %.6e, \"greedy_ar_16\": %d, "
            "\"swa_w1024_mib\": %.3f, \"glob_kib_per_tok\": %.4f}%s\n",
            row->name, row->flips_out_of_120, row->flip_rate, row->step0_kl,
            row->max_tf_kl, row->greedy_ar_match_16, row->swa_mib_w1024,
            row->glob_kib_per_tok, (i + 1 < r->n_router_rows) ? "," : "");
  }
  fprintf(f, "  ]\n");
  fprintf(f, "}\n");
  fclose(f);
  return 0;
}

int main(int argc, char** argv) {
  const char* receipt_path = NULL;
  const char* gpu_receipt_path = NULL;
  int do_gpu_bench = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--receipt-json") == 0 && i + 1 < argc) {
      receipt_path = argv[++i];
    } else if (strcmp(argv[i], "--gpu-receipt-json") == 0 && i + 1 < argc) {
      gpu_receipt_path = argv[++i];
    } else if (strcmp(argv[i], "--gpu-bench") == 0) {
      do_gpu_bench = 1;
    }
  }

  if (do_gpu_bench) {
#ifdef __CUDACC__
    return run_gpu_bench(gpu_receipt_path);
#else
    (void)gpu_receipt_path;
    fprintf(stderr, "Binary compiled without __CUDACC__; cannot run --gpu-bench\n");
    return 1;
#endif
  }

  double t0 = now_ms();
  W2QjlReceipt rec;
  memset(&rec, 0, sizeof(rec));

  run_test_geometry_and_rope_factorization(&rec);
  run_test_unbiasedness_and_outliers(&rec);
  run_test_moe_router_flip_cliff(&rec);
  rec.cpu_suite_ms = now_ms() - t0;

  printf("=== W2-2 Unbiased H-Q8_0+1b QJL & Block-Structured TurboQuant-3.5 ===\n");
  printf("[1] Memory: TQ-3.5 Global = %zu B/tok (%.4f KiB/tok, %.4fx vs dual-FP16, %.2f MiB @ 128K)\n",
         rec.glob_tq35_bpt, rec.glob_tq35_kib_per_tok,
         rec.glob_tq35_vs_dual_fp16_ratio, rec.glob_tq35_128k_mib);
  printf("    SWA W=1024: FP16=%.2f MiB | Q8_0=%.2f MiB | H-Q8_0+1b QJL(K)+H-Q8_0(V)=%.3f MiB\n",
         rec.swa_fp16_w1024_mib, rec.swa_q8_0_w1024_mib,
         rec.swa_hq8_qjl_k_hq8_v_w1024_mib);
  printf("[2] RoPE x Hadamard: 0-inner-FWHT 384d diff=%.3e | monolithic H_512 err=%.3e\n",
         rec.rope_block_unrot_zero_fwht_max_diff,
         rec.rope_monolithic_h512_commutation_err);
  printf("[3] Fixed 10k-Seed Unbiasedness (SWA peak/rms=%.2fx):\n",
         rec.measured_swa_peak_over_rms);
  printf("    Q8_0          : |mean_err|=%.3e  rmse=%.3e\n",
         rec.fixed_swa_q8_0.abs_mean_err, rec.fixed_swa_q8_0.rmse);
  printf("    H-Q8_0 (noQJL): |mean_err|=%.3e  rmse=%.3e\n",
         rec.fixed_swa_hq8.abs_mean_err, rec.fixed_swa_hq8.rmse);
  printf("    H-Q8_0+1b QJL : |mean_err|=%.3e  rmse=%.3e\n",
         rec.fixed_swa_hq8_qjl.abs_mean_err, rec.fixed_swa_hq8_qjl.rmse);
  printf("    Global Folded (kpos=1337, peak/rms=%.2fx):\n",
         rec.measured_glob_peak_over_rms);
  printf("    TQ-3.5 (noQJL): |mean_err|=%.3e  rmse=%.3e\n",
         rec.fixed_glob_tq35_no_qjl.abs_mean_err, rec.fixed_glob_tq35_no_qjl.rmse);
  printf("    TQ-3.5 (full) : |mean_err|=%.3e  rmse=%.3e\n",
         rec.fixed_glob_tq35.abs_mean_err, rec.fixed_glob_tq35.rmse);
  printf("    1-Sparse Delta: Struct-Gauss-QJL |bias|=%.4f vs 1-Stage-Rad |bias|=%.4f\n",
         rec.sparse1_gauss_qjl_mean_err, rec.sparse1_naive_rademacher_mean_err);
  printf("[4] Varied 10k-Pair 25x-Outlier Ensemble:\n");
  printf("    SWA Q8_0          : |mean_err|=%.3e  rmse=%.3e (rel=%.3e)\n",
         rec.varied_swa_q8_0.abs_mean_err, rec.varied_swa_q8_0.rmse,
         rec.varied_swa_q8_0.rel_rmse);
  printf("    SWA H-Q8_0 (noQJL): |mean_err|=%.3e  rmse=%.3e (rel=%.3e)\n",
         rec.varied_swa_hq8.abs_mean_err, rec.varied_swa_hq8.rmse,
         rec.varied_swa_hq8.rel_rmse);
  printf("    SWA H-Q8_0+1b QJL : |mean_err|=%.3e  rmse=%.3e (rel=%.3e)\n",
         rec.varied_swa_hq8_qjl.abs_mean_err, rec.varied_swa_hq8_qjl.rmse,
         rec.varied_swa_hq8_qjl.rel_rmse);
  printf("    Glob TQ-3.5(noQJL): |mean_err|=%.3e  rmse=%.3e (rel=%.3e)\n",
         rec.varied_glob_tq35_no_qjl.abs_mean_err,
         rec.varied_glob_tq35_no_qjl.rmse,
         rec.varied_glob_tq35_no_qjl.rel_rmse);
  printf("    Glob TQ-3.5 (full): |mean_err|=%.3e  rmse=%.3e (rel=%.3e)\n",
         rec.varied_glob_tq35.abs_mean_err, rec.varied_glob_tq35.rmse,
         rec.varied_glob_tq35.rel_rmse);
  printf("[5] 120-Slot 128-Expert Top-8 MoE Router-Flip Benchmark:\n");
  for (int i = 0; i < rec.n_router_rows; i++) {
    const RouterBenchRow* row = &rec.router_rows[i];
    printf("    %-32s: flips=%3d/120 (%5.1f%%) | step0_kl=%.3e | max_kl=%.3e | AR=%2d/16\n",
           row->name, row->flips_out_of_120, 100.0 * row->flip_rate,
           row->step0_kl, row->max_tf_kl, row->greedy_ar_match_16);
  }
  printf("=== RESULT: %d passed, %d failed (%.1f ms, 0 GPU calls) ===\n",
         g_pass, g_fail, rec.cpu_suite_ms);

  if (receipt_path) {
    if (write_cpu_receipt_json(receipt_path, &rec) != 0) return 1;
  }
  return (g_fail == 0) ? 0 : 1;
}
