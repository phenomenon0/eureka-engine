// tests/test_gemma4_join_hogwild.c — W2-1 / W3-1 Verification Suite for:
//   - Via Negativa Universal LlbKvView (<= 320 B: Flat, Paged, SuffixBatch, JOIN, Hogwild!, Portal)
//   - Exact SO(2) SWA Key RoPE Rebase (<= 1.18e-3 FP16 rel err) + 0.0-error Global Folded K=V
//   - Closed-Form APE (T_a, log_alpha_sink) Identity & Parallel-Entropy Alignment
//   - Portal (arXiv:2612.19499) 1-Bit Non-LIFO Masking (0.0 leakage from poisoned masked tokens)
//   - Hogwild! (arXiv:2504.06261) 4-Worker Lockstep & Staggered 16-Tok Commit (0 partial reads, 0 double-rotates)
//
// Build ONLY in scratch (/tmp/minsky-omega-build/w3-join-hogwild/).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_gemma4_join_hogwild.h"

// ============================================================================
// 1. Pure-C11 Deterministic CPU Oracle Suite (Zero GPU Required!)
// ============================================================================

typedef struct {
  int    total_checks;
  int    passed_checks;
  int    failed_checks;
  size_t kv_view_sizeof;
  int    unification_checks_passed;
  int    join_random_trials;
  double swa_so2_max_rel_err;
  double swa_so2_mean_rel_err;
  double swa_attn_max_abs_err;
  double glob_folded_max_abs_err;
  double portal_tok_poison_max_err;
  double portal_page_poison_max_err;
  double portal_seg_poison_max_err;
  double ape_identity_max_err;
  double ape_serial_sink_mass;
  double ape_naive_join_k4_sink_mass;
  double ape_aligned_join_k4_sink_mass;
  double ape_serial_entropy;
  double ape_naive_join_k4_entropy;
  double ape_aligned_join_k4_entropy;
  int    hogwild_published_blocks;
  int    hogwild_partial_reads_seen;
  int    hogwild_double_rotations;
  double hogwild_global_attn_max_err;
  double hogwild_swa_attn_max_err;
  // Ceiling 5.0 Hardening (Astra §12.1-12.2) + Primitive II (Inverse Query Rotation)
  size_t frontier_sizeof;
  size_t exec_plan_sizeof;
  int    hardening_checks_passed;
  int    inv_qrot_swa_bytes_written;
  double inv_qrot_join_max_abs_err;
  double inv_qrot_phys_rebase_max_abs_err;
  double inv_qrot_multiview_a_max_abs_err;
  double inv_qrot_multiview_b_max_abs_err;
  double inv_qrot_hogwild_max_abs_err;
} JoinCpuReport;

static uint64_t jrng_next(uint64_t* s) {
  uint64_t x = *s;
  x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
  *s = x;
  return x * 2685821657736338717ULL;
}

static double jrng_uni(uint64_t* s) {
  return (double)(jrng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double jrng_gauss(uint64_t* s) {
  double u1 = jrng_uni(s); if (u1 < 1e-12) u1 = 1e-12;
  double u2 = jrng_uni(s);
  return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

static void* jxcalloc(size_t n, size_t sz) {
  void* p = calloc(n, sz);
  if (!p) { fprintf(stderr, "oom\n"); exit(1); }
  return p;
}

#define J_CHECK(rep, cond, msg) do { \
  (rep)->total_checks++; \
  if (cond) { (rep)->passed_checks++; } \
  else { (rep)->failed_checks++; fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); } \
} while (0)

// Suite 1: LlbKvView <= 320 B + 5-Mode Unification + Negative Validation
static void test_suite1_kvview_unification(JoinCpuReport* rep) {
  int before = rep->passed_checks;
  rep->kv_view_sizeof = sizeof(LlbKvView);
  J_CHECK(rep, sizeof(LlbKvView) <= 320u && sizeof(LlbKvView) == 320u, "sizeof(LlbKvView) == 320 B");
  J_CHECK(rep, sizeof(LlbKvSeg) == 16u, "sizeof(LlbKvSeg) == 16 B");

  // 1a. Flat ring & linear
  LlbKvView v;
  J_CHECK(rep, llb_kv_view_init_flat(&v, 2500, 2047) == 0, "flat SWA ring init");
  int par = 0, vis = 0;
  J_CHECK(rep, llb_kv_view_resolve(&v, 2049, NULL, &par, &vis) == 1 && par == 0 && vis == 1,
          "flat SWA ring wraps 2049 -> 1");
  J_CHECK(rep, llb_kv_view_init_flat(&v, 2500, 0) == 0 &&
               llb_kv_view_resolve(&v, 2049, NULL, &par, &vis) == 2049,
          "flat linear keeps 2049 -> 2049");

  // 1b. Paged FrameRoot view (16-tok page table)
  int32_t pt[16];
  for (int i = 0; i < 16; i++) pt[i] = 100 + (15 - i) * 3; // arbitrary non-linear physical pages!
  J_CHECK(rep, llb_kv_view_init_paged(&v, 256) == 0, "paged init");
  int pg_ok = 1;
  for (int pos = 0; pos < 256; pos++) {
    int32_t got = llb_kv_view_resolve(&v, pos, pt, &par, &vis);
    int32_t exp = (pt[pos >> 4] << 4) | (pos & 15);
    if (got != exp || par != 0 || vis != 1) { pg_ok = 0; break; }
  }
  J_CHECK(rep, pg_ok, "paged FrameRoot exact 16-tok page-table resolution");

  // 1c. G4SuffixBatch lane equivalence (all 8 lanes!)
  int suf_ok = 1;
  for (int lane = 0; lane < 8; lane++) {
    if (llb_kv_view_init_suffix_lane(&v, 1980, 128, lane, 95, 2047) != 0) { suf_ok = 0; break; }
    for (int j = 0; j < 1980 + 95; j++) {
      int32_t got = llb_kv_view_resolve(&v, j, NULL, &par, &vis);
      int32_t phys = (j < 1980) ? j : (j + lane * 128);
      int32_t exp = phys & 2047;
      if (got != exp || par != 0 || vis != 1) { suf_ok = 0; break; }
    }
  }
  J_CHECK(rep, suf_ok, "G4SuffixBatch 8-lane ring-wrap equivalence");

  // 1d. Adversarial negative validation tests
  {
    LlbKvView bad;
    llb_kv_view_init_flat(&bad, 100, 2047);
    bad.n_segs = LLB_KV_VIEW_MAX_SEGS + 1;
    J_CHECK(rep, llb_kv_view_validate(&bad) != 0, "reject n_segs > 16");

    llb_kv_view_init_flat(&bad, 100, 2047);
    bad.kv_cap_mask = 1000; // not pow2-1
    J_CHECK(rep, llb_kv_view_validate(&bad) != 0, "reject non-pow2 kv_cap_mask");

    llb_kv_view_init_flat(&bad, 100, 0);
    bad.n_segs = 2;
    bad.segs[0].log_start = 0; bad.segs[0].log_end = 40;
    bad.segs[1].log_start = 41; bad.segs[1].log_end = 100; // gap at 40!
    J_CHECK(rep, llb_kv_view_validate(&bad) != 0, "reject segment gap");

    llb_kv_view_init_flat(&bad, 100, 0);
    bad.ape_temp = 0.0f;
    J_CHECK(rep, llb_kv_view_validate(&bad) != 0, "reject non-positive ape_temp");

    llb_kv_view_init_flat(&bad, 100, 0);
    bad.ape_log_sink = NAN;
    J_CHECK(rep, llb_kv_view_validate(&bad) != 0, "reject NaN ape_log_sink");

    llb_kv_view_init_flat(&bad, 100, 0);
    bad.prefix_end = 101;
    J_CHECK(rep, llb_kv_view_validate(&bad) != 0, "reject prefix_end > total_len");
  }
  rep->unification_checks_passed = rep->passed_checks - before;
}

// Suite 2: 10,000-Trial Randomized 2..4-Branch JOIN + SWA Ring-Wrap Mapping Oracle
static void test_suite2_join_random_10k(JoinCpuReport* rep) {
  uint64_t rng = 0x901F7777CAFEBABEULL;
  const int N = 10000;
  static const int wrap_p[10] = { 0, 1, 64, 512, 1020, 1024, 1980, 2040, 2046, 2047 };
  int all_ok = 1;

  for (int t = 0; t < N; t++) {
    int k = 2 + (int)(jrng_next(&rng) % 3ULL); // 2, 3, or 4 branches
    int cap_mask = (t & 1) ? 2047 : 0;
    int32_t prefix = (cap_mask > 0) ? wrap_p[t % 10] : (int32_t)(jrng_next(&rng) % 512ULL);
    int32_t depth = 64 + (int32_t)(jrng_next(&rng) % 129ULL); // 64..192
    int32_t bases[4], lens[4];
    int32_t tot_branch = 0;
    for (int b = 0; b < k; b++) {
      bases[b] = prefix + b * depth;
      lens[b] = 1 + (int32_t)(jrng_next(&rng) % (uint64_t)depth);
      tot_branch += lens[b];
    }
    int32_t arb_len = (int32_t)(jrng_next(&rng) % 33ULL);
    int32_t arb_base = prefix + k * depth;
    LlbKvView view;
    LlbRebaseJob jobs[LLB_KV_VIEW_MAX_SEGS];
    int n_jobs = 0;

    if (llb_kv_view_init_join(&view, prefix, k, bases, lens, arb_base, arb_len,
                              cap_mask, 0.85f, 0.5f * logf((float)k), jobs, &n_jobs) != 0) {
      all_ok = 0; break;
    }
    if (view.total_len != prefix + tot_branch + arb_len || n_jobs != k - 1) {
      all_ok = 0; break;
    }

    // Verify rebase job deltas equal cumulative prior branch lengths!
    int32_t cum = lens[0];
    for (int j = 0; j < n_jobs; j++) {
      if (jobs[j].phys_start != bases[j + 1] || jobs[j].n_toks != lens[j + 1] || jobs[j].delta_pos != cum) {
        all_ok = 0; break;
      }
      cum += lens[j + 1];
    }
    if (!all_ok) break;

    // Spot-check boundary + interior virtual indices across every segment!
    int32_t cursor = prefix;
    for (int b = 0; b < k; b++) {
      int32_t probes[3] = { cursor, cursor + lens[b] / 2, cursor + lens[b] - 1 };
      for (int pi = 0; pi < 3; pi++) {
        int par = 0, vis = 0;
        int32_t got = llb_kv_view_resolve(&view, probes[pi], NULL, &par, &vis);
        int32_t phys = bases[b] + (probes[pi] - cursor);
        int32_t exp = (cap_mask > 0) ? (phys & cap_mask) : phys;
        if (got != exp || par != 1 || vis != 1) { all_ok = 0; break; }
      }
      cursor += lens[b];
    }
    if (arb_len > 0) {
      int par = 0, vis = 0;
      int32_t got = llb_kv_view_resolve(&view, cursor + arb_len - 1, NULL, &par, &vis);
      int32_t exp = (cap_mask > 0) ? ((arb_base + arb_len - 1) & cap_mask) : (arb_base + arb_len - 1);
      if (got != exp || par != 0 || vis != 1) { all_ok = 0; break; }
    }
    if (!all_ok) break;
  }
  rep->join_random_trials = all_ok ? N : 0;
  J_CHECK(rep, all_ok, "10,000-trial randomized 2..4-branch JOIN + SWA ring-wrap mapping");
}

// Suite 3: Exact SO(2) SWA R_Delta FP16 Relative Error (<= 1.18e-3) + Global Folded K=V 0.0 Error
static void test_suite3_so2_and_global_folded(JoinCpuReport* rep) {
  uint64_t rng = 0x502DEADBEEF00001ULL;

  // 3a. SWA hd=256 IEEE-754 FP16 SO(2) relative L2 error across 2,000 normalized heads
  const int SWA_HD = 256;
  float swa_inv[128];
  for (int p = 0; p < 128; p++) swa_inv[p] = powf(10000.0f, -2.0f * (float)p / (float)SWA_HD);

  static const int32_t deltas[7] = { 1, 16, 64, 128, 256, 512, 1023 };
  double max_rel = 0.0, sum_rel = 0.0;
  const int N_VEC = 2000;
  uint16_t k_buf[256];
  double k_raw[256];

  for (int v = 0; v < N_VEC; v++) {
    int32_t s_pos = (int32_t)(jrng_next(&rng) % 1024ULL);
    int32_t delta = deltas[v % 7];
    double norm2 = 0.0;
    for (int d = 0; d < SWA_HD; d++) { k_raw[d] = jrng_gauss(&rng); norm2 += k_raw[d] * k_raw[d]; }
    double inv_n = 1.0 / sqrt(norm2 / (double)SWA_HD);
    for (int d = 0; d < SWA_HD; d++) k_raw[d] *= inv_n; // unit RMS like Gemma-4 QK-norm!

    // Bake at s_pos -> FP16 -> in-place SO(2) rebase by delta -> FP16
    for (int p = 0; p < 128; p++) {
      float o0 = 0.0f, o1 = 0.0f;
      g4j_rope_neox_f32((float)k_raw[p], (float)k_raw[p + 128], swa_inv[p], s_pos, &o0, &o1);
      k_buf[p]       = g4j_f32_to_f16_ieee(o0);
      k_buf[p + 128] = g4j_f32_to_f16_ieee(o1);
    }
    g4j_swa_rope_rebase_f16_cpu(k_buf, swa_inv, 0, 1, delta, 1, SWA_HD, 0);

    // Compare vs FP64 exact rotation directly at (s_pos + delta)!
    double err2 = 0.0, ref2 = 0.0;
    for (int p = 0; p < 128; p++) {
      double g0 = 0.0, g1 = 0.0;
      g4j_rope_neox_f64(k_raw[p], k_raw[p + 128], (double)swa_inv[p], s_pos + delta, &g0, &g1);
      double e0 = (double)g4j_f16_to_f32_ieee(k_buf[p])       - g0;
      double e1 = (double)g4j_f16_to_f32_ieee(k_buf[p + 128]) - g1;
      err2 += e0 * e0 + e1 * e1;
      ref2 += g0 * g0 + g1 * g1;
    }
    double rel = sqrt(err2 / ref2);
    if (rel > max_rel) max_rel = rel;
    sum_rel += rel;
  }
  rep->swa_so2_max_rel_err  = max_rel;
  rep->swa_so2_mean_rel_err = sum_rel / (double)N_VEC;
  J_CHECK(rep, max_rel <= 1.18e-3, "SWA SO(2) FP16 relative L2 error <= 1.18e-3 across 2,000 heads");

  // 3b. End-to-End JOIN Attention Parity:
  //     Compare zero-prefill JOIN([0..16) || B0[len=24 @ phys 16] || B1[len=24 @ phys 64, rebased +24])
  //     against freshly prefilled contiguous sequence [0..64) on BOTH SWA (hd=256) and Global Folded (hd=512)!
  const int P = 16, L0 = 24, L1 = 24, TOT = P + L0 + L1;
  uint16_t* swa_k_join  = (uint16_t*)jxcalloc(128u * 256u, sizeof(uint16_t));
  uint16_t* swa_v_join  = (uint16_t*)jxcalloc(128u * 256u, sizeof(uint16_t));
  uint16_t* swa_k_ref   = (uint16_t*)jxcalloc(128u * 256u, sizeof(uint16_t));
  uint16_t* swa_v_ref   = (uint16_t*)jxcalloc(128u * 256u, sizeof(uint16_t));
  uint16_t* glob_v_join = (uint16_t*)jxcalloc(128u * 512u, sizeof(uint16_t));
  uint16_t* glob_v_ref  = (uint16_t*)jxcalloc(128u * 512u, sizeof(uint16_t));
  float glob_inv[256];
  for (int p = 0; p < 256; p++) {
    // Gemma-4 global partial RoPE: ONLY pairs 0..63 rotated (25% of hd=512), 64..255 == 0.0f!
    glob_inv[p] = (p < 64) ? powf(1000000.0f, -2.0f * (float)p / 128.0f) : 0.0f;
  }

  // Populate prefix [0..P), B0 [phys 16..40), B1 [phys 64..88, initially baked at P..P+L1!)
  for (int i = 0; i < TOT; i++) {
    int32_t join_phys = (i < P + L0) ? i : (64 + (i - (P + L0)));
    int32_t gen_pos   = (i < P + L0) ? i : (P + (i - (P + L0))); // B1 was generated at pos P!
    float raw_k[256], raw_v[256], raw_g[512];
    for (int d = 0; d < 256; d++) { raw_k[d] = (float)(jrng_gauss(&rng) * 0.25); raw_v[d] = (float)(jrng_gauss(&rng) * 0.25); }
    for (int d = 0; d < 512; d++) { raw_g[d] = (float)(jrng_gauss(&rng) * 0.25); }

    for (int p = 0; p < 128; p++) {
      float j0, j1, r0, r1;
      g4j_rope_neox_f32(raw_k[p], raw_k[p + 128], swa_inv[p], gen_pos, &j0, &j1);
      g4j_rope_neox_f32(raw_k[p], raw_k[p + 128], swa_inv[p], i,       &r0, &r1);
      swa_k_join[join_phys * 256 + p]       = g4j_f32_to_f16_ieee(j0);
      swa_k_join[join_phys * 256 + p + 128] = g4j_f32_to_f16_ieee(j1);
      swa_k_ref[i * 256 + p]                = g4j_f32_to_f16_ieee(r0);
      swa_k_ref[i * 256 + p + 128]          = g4j_f32_to_f16_ieee(r1);
    }
    for (int d = 0; d < 256; d++) {
      uint16_t vh = g4j_f32_to_f16_ieee(raw_v[d]);
      swa_v_join[join_phys * 256 + d] = vh;
      swa_v_ref[i * 256 + d] = vh;
    }
    for (int d = 0; d < 512; d++) {
      uint16_t gh = g4j_f32_to_f16_ieee(raw_g[d]);
      glob_v_join[join_phys * 512 + d] = gh; // ZERO rotation baked into Global folded V!
      glob_v_ref[i * 512 + d] = gh;
    }
  }

  int32_t bases[2] = { P, 64 }, lens[2] = { L0, L1 };
  LlbKvView v_join, v_ref;
  LlbRebaseJob jobs[4];
  int n_jobs = 0;
  llb_kv_view_init_join(&v_join, P, 2, bases, lens, 0, 0, 0, 1.0f, 0.0f, jobs, &n_jobs);
  llb_kv_view_init_flat(&v_ref, TOT, 0);

  // Rebase ONLY SWA B1 (0 FLOPs, 0 bytes touched on Global folded kv_v!)
  J_CHECK(rep, n_jobs == 1 && jobs[0].delta_pos == L0, "JOIN emits single rebase job for B1");
  g4j_swa_rope_rebase_f16_cpu(swa_k_join, swa_inv, jobs[0].phys_start, jobs[0].n_toks, jobs[0].delta_pos, 1, 256, 0);

  float q_swa[256], q_glob[512], out_sj[256], out_sr[256], out_gj[512], out_gr[512];
  for (int d = 0; d < 256; d++) q_swa[d]  = (float)(jrng_gauss(&rng) * 0.25);
  for (int d = 0; d < 512; d++) q_glob[d] = (float)(jrng_gauss(&rng) * 0.25);

  g4j_attention_kvview_cpu(q_swa,  swa_k_join, swa_v_join, NULL,     &v_join, NULL, 0, 1, 256, 1024, 0, out_sj, NULL);
  g4j_attention_kvview_cpu(q_swa,  swa_k_ref,  swa_v_ref,  NULL,     &v_ref,  NULL, 0, 1, 256, 1024, 0, out_sr, NULL);
  g4j_attention_kvview_cpu(q_glob, NULL,       glob_v_join, glob_inv, &v_join, NULL, 0, 1, 512, 0,    1, out_gj, NULL);
  g4j_attention_kvview_cpu(q_glob, NULL,       glob_v_ref,  glob_inv, &v_ref,  NULL, 0, 1, 512, 0,    1, out_gr, NULL);

  double max_swa = 0.0, max_glob = 0.0;
  for (int d = 0; d < 256; d++) { double e = fabs((double)out_sj[d] - (double)out_sr[d]); if (e > max_swa) max_swa = e; }
  for (int d = 0; d < 512; d++) { double e = fabs((double)out_gj[d] - (double)out_gr[d]); if (e > max_glob) max_glob = e; }
  rep->swa_attn_max_abs_err    = max_swa;
  rep->glob_folded_max_abs_err = max_glob;

  J_CHECK(rep, max_swa < 5e-4,   "JOIN SWA rebased attention matches fresh prefill (<5e-4)");
  J_CHECK(rep, max_glob == 0.0,  "JOIN Global folded K=V has EXACT 0.0 error (0 FLOPs, 0 B moved!)");

  free(swa_k_join); free(swa_v_join); free(swa_k_ref); free(swa_v_ref);
  free(glob_v_join); free(glob_v_ref);
}

// Suite 4: Portal (arXiv:2612.19499) 1-Bit Non-LIFO Masking Parity (0.0 Leakage Under 1e6 Poison!)
static void test_suite4_portal_masking(JoinCpuReport* rep) {
  uint64_t rng = 0x7057A11234567890ULL;
  const int HD = 64, N = 96;
  uint16_t* kv_k = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
  uint16_t* kv_v = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
  uint16_t* kv_kp = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
  uint16_t* kv_vp = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
  float q[64], out_clean[64], out_poison[64];

  for (int d = 0; d < HD; d++) q[d] = (float)(jrng_gauss(&rng) * 0.25);
  for (int i = 0; i < N * HD; i++) {
    kv_k[i] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
    kv_v[i] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
  }

  // 4a. Token-level non-LIFO interior mask [23 .. 57) (shift=0) + 1e6 poison!
  LlbKvView v_tok;
  llb_kv_view_init_flat(&v_tok, N, 0);
  llb_kv_view_enable_portal(&v_tok, 0u);
  J_CHECK(rep, llb_kv_view_portal_set_range(&v_tok, 23, 57, 0) == 0, "Portal token-level mask [23,57)");
  memcpy(kv_kp, kv_k, (size_t)N * (size_t)HD * sizeof(uint16_t));
  memcpy(kv_vp, kv_v, (size_t)N * (size_t)HD * sizeof(uint16_t));
  for (int t = 23; t < 57; t++) {
    for (int d = 0; d < HD; d++) {
      kv_kp[t * HD + d] = g4j_f32_to_f16_ieee(60000.0f);
      kv_vp[t * HD + d] = g4j_f32_to_f16_ieee(60000.0f);
    }
  }
  G4JAttnMetrics mt1, mt2;
  g4j_attention_kvview_cpu(q, kv_k,  kv_v,  NULL, &v_tok, NULL, 0, 1, HD, 0, 0, out_clean,  &mt1);
  g4j_attention_kvview_cpu(q, kv_kp, kv_vp, NULL, &v_tok, NULL, 0, 1, HD, 0, 0, out_poison, &mt2);
  double max_tok = 0.0;
  for (int d = 0; d < HD; d++) { double e = fabs((double)out_clean[d] - (double)out_poison[d]); if (e > max_tok) max_tok = e; }
  rep->portal_tok_poison_max_err = max_tok;
  J_CHECK(rep, max_tok == 0.0 && mt1.n_visible == N - 34, "Portal token-level non-LIFO mask exact 0.0 poison leakage");

  // 4b. Page-level (16-tok page, shift=4) non-LIFO mask pages 2 & 4 ([32..48) & [64..80))!
  LlbKvView v_pg;
  llb_kv_view_init_flat(&v_pg, N, 0);
  llb_kv_view_enable_portal(&v_pg, 4u);
  J_CHECK(rep, llb_kv_view_portal_set_range(&v_pg, 32, 48, 0) == 0 &&
               llb_kv_view_portal_set_range(&v_pg, 64, 80, 0) == 0, "Portal page-level mask");
  memcpy(kv_kp, kv_k, (size_t)N * (size_t)HD * sizeof(uint16_t));
  memcpy(kv_vp, kv_v, (size_t)N * (size_t)HD * sizeof(uint16_t));
  for (int t = 0; t < N; t++) {
    if ((t >= 32 && t < 48) || (t >= 64 && t < 80)) {
      for (int d = 0; d < HD; d++) {
        kv_kp[t * HD + d] = g4j_f32_to_f16_ieee(-60000.0f);
        kv_vp[t * HD + d] = g4j_f32_to_f16_ieee(60000.0f);
      }
    }
  }
  g4j_attention_kvview_cpu(q, kv_k,  kv_v,  NULL, &v_pg, NULL, 0, 1, HD, 0, 0, out_clean,  &mt1);
  g4j_attention_kvview_cpu(q, kv_kp, kv_vp, NULL, &v_pg, NULL, 0, 1, HD, 0, 0, out_poison, &mt2);
  double max_pg = 0.0;
  for (int d = 0; d < HD; d++) { double e = fabs((double)out_clean[d] - (double)out_poison[d]); if (e > max_pg) max_pg = e; }
  rep->portal_page_poison_max_err = max_pg;
  J_CHECK(rep, max_pg == 0.0 && mt1.n_visible == N - 32, "Portal 16-tok page-level mask exact 0.0 poison leakage");

  // 4c. Segment-level O(1) dead-branch mute (`LLB_KV_SEG_MASKED_OFF`) on a 3-branch JOIN!
  int32_t bases[3] = { 16, 40, 64 }, lens[3] = { 24, 24, 24 };
  LlbKvView v_seg;
  llb_kv_view_init_join(&v_seg, 16, 3, bases, lens, 0, 0, 0, 1.0f, 0.0f, NULL, NULL);
  v_seg.segs[2].flags |= LLB_KV_SEG_MASKED_OFF; // mute middle dead branch B1 (phys 40..64)!
  memcpy(kv_kp, kv_k, (size_t)N * (size_t)HD * sizeof(uint16_t));
  memcpy(kv_vp, kv_v, (size_t)N * (size_t)HD * sizeof(uint16_t));
  for (int t = 40; t < 64; t++) {
    for (int d = 0; d < HD; d++) {
      kv_kp[t * HD + d] = g4j_f32_to_f16_ieee(60000.0f);
      kv_vp[t * HD + d] = g4j_f32_to_f16_ieee(-60000.0f);
    }
  }
  g4j_attention_kvview_cpu(q, kv_k,  kv_v,  NULL, &v_seg, NULL, 0, 1, HD, 0, 0, out_clean,  &mt1);
  g4j_attention_kvview_cpu(q, kv_kp, kv_vp, NULL, &v_seg, NULL, 0, 1, HD, 0, 0, out_poison, &mt2);
  double max_seg = 0.0;
  for (int d = 0; d < HD; d++) { double e = fabs((double)out_clean[d] - (double)out_poison[d]); if (e > max_seg) max_seg = e; }
  rep->portal_seg_poison_max_err = max_seg;
  J_CHECK(rep, max_seg == 0.0 && mt1.n_visible == 16 + 48, "Portal O(1) dead-branch mute exact 0.0 poison leakage");

  free(kv_k); free(kv_v); free(kv_kp); free(kv_vp);
}

// Suite 5: Closed-Form APE (arXiv:2502.05431) Identity & Parallel-Entropy / Sink-Mass Alignment
static void test_suite5_ape_alignment(JoinCpuReport* rep) {
  uint64_t rng = 0xA9E0250205431ULL;
  const int HD = 64, P = 16, BLEN = 32, K = 4, TOT = P + K * BLEN;
  uint16_t* kv_k = (uint16_t*)jxcalloc((size_t)TOT * (size_t)HD, sizeof(uint16_t));
  uint16_t* kv_v = (uint16_t*)jxcalloc((size_t)TOT * (size_t)HD, sizeof(uint16_t));
  float q[64];
  for (int d = 0; d < HD; d++) q[d] = (float)(jrng_gauss(&rng) * 0.4);

  // Craft realistic sink tokens [0..4) strongly aligned with q, plus 4 parallel branches of length 32!
  for (int t = 0; t < TOT; t++) {
    for (int d = 0; d < HD; d++) {
      double k_val = (t < 4) ? ((double)q[d] * 0.85 + jrng_gauss(&rng) * 0.15)
                             : ((double)q[d] * 0.35 + jrng_gauss(&rng) * 0.40);
      kv_k[t * HD + d] = g4j_f32_to_f16_ieee((float)k_val);
      kv_v[t * HD + d] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
    }
  }

  int32_t bases[4] = { P, P + BLEN, P + 2 * BLEN, P + 3 * BLEN };
  int32_t lens[4]  = { BLEN, BLEN, BLEN, BLEN };

  // 5a. Bit-exact APE identity check: (T_a=1.0, log_sink=0.0) == flat view!
  LlbKvView v_flat, v_id;
  llb_kv_view_init_flat(&v_flat, TOT, 0);
  llb_kv_view_init_join(&v_id, P, K, bases, lens, 0, 0, 0, 1.0f, 0.0f, NULL, NULL);
  float o_flat[64], o_id[64];
  g4j_attention_kvview_cpu(q, kv_k, kv_v, NULL, &v_flat, NULL, 0, 1, HD, 0, 0, o_flat, NULL);
  g4j_attention_kvview_cpu(q, kv_k, kv_v, NULL, &v_id,   NULL, 0, 1, HD, 0, 0, o_id,   NULL);
  double max_id = 0.0;
  for (int d = 0; d < HD; d++) { double e = fabs((double)o_flat[d] - (double)o_id[d]); if (e > max_id) max_id = e; }
  rep->ape_identity_max_err = max_id;
  J_CHECK(rep, max_id == 0.0, "APE (T_a=1.0, log_sink=0.0) is bit-exact 0.0 identity");

  // 5b. Compare Single-Branch Serial (P + B0) vs Naive K=4 JOIN vs APE-Aligned K=4 JOIN!
  LlbKvView v_serial, v_naive, v_ape;
  llb_kv_view_init_flat(&v_serial, P + BLEN, 0);
  v_serial.prefix_end = P;
  llb_kv_view_init_join(&v_naive, P, K, bases, lens, 0, 0, 0, 1.0f, 0.0f, NULL, NULL);
  llb_kv_view_init_join(&v_ape,   P, K, bases, lens, 0, 0, 0, 0.85f, logf((float)K), NULL, NULL);

  G4JAttnMetrics m_ser, m_naive, m_ape;
  float o_tmp[64];
  g4j_attention_kvview_cpu(q, kv_k, kv_v, NULL, &v_serial, NULL, 0, 1, HD, 0, 0, o_tmp, &m_ser);
  g4j_attention_kvview_cpu(q, kv_k, kv_v, NULL, &v_naive,  NULL, 0, 1, HD, 0, 0, o_tmp, &m_naive);
  g4j_attention_kvview_cpu(q, kv_k, kv_v, NULL, &v_ape,    NULL, 0, 1, HD, 0, 0, o_tmp, &m_ape);

  rep->ape_serial_sink_mass          = m_ser.sink_mass;
  rep->ape_naive_join_k4_sink_mass   = m_naive.sink_mass;
  rep->ape_aligned_join_k4_sink_mass = m_ape.sink_mass;
  rep->ape_serial_entropy            = m_ser.entropy_nats;
  rep->ape_naive_join_k4_entropy     = m_naive.entropy_nats;
  rep->ape_aligned_join_k4_entropy   = m_ape.entropy_nats;

  double gap_sink_naive = fabs(m_naive.sink_mass - m_ser.sink_mass);
  double gap_sink_ape   = fabs(m_ape.sink_mass   - m_ser.sink_mass);
  double gap_ent_naive  = fabs(m_naive.entropy_nats - m_ser.entropy_nats);
  double gap_ent_ape    = fabs(m_ape.entropy_nats   - m_ser.entropy_nats);

  J_CHECK(rep, m_naive.sink_mass < m_ser.sink_mass, "Naive K=4 JOIN dilutes shared attention sink mass");
  J_CHECK(rep, gap_sink_ape < gap_sink_naive, "Closed-form APE reduces sink-mass dilution gap");
  J_CHECK(rep, gap_ent_ape  < gap_ent_naive,  "Closed-form APE aligns parallel softmax entropy toward serial");

  free(kv_k); free(kv_v);
}

// Suite 6: Hogwild! 4-Worker Lockstep 16-Token Commit & Visibility Invariant
//          (0 Partial-Block Reads, 0 Double-Rotations, Full SWA + Global Folded Attention Parity!)
static void test_suite6_hogwild_4workers(JoinCpuReport* rep) {
  uint64_t rng = 0x406311D444400001ULL;
  const int W = 4, PREFIX = 32, DEPTH = 96, ROUNDS = 3; // 3 rounds x 4 workers x 16 = 192 committed toks!
  const int CAP = 2048, MASK = 2047;
  const int SWA_HD = 256, GLOB_HD = 512;

  LlbHogwildBoard board;
  J_CHECK(rep, llb_hogwild_init(&board, PREFIX, W, DEPTH, MASK) == 0, "Hogwild! 4-worker init");

  uint16_t* swa_k  = (uint16_t*)jxcalloc((size_t)CAP * (size_t)SWA_HD, sizeof(uint16_t));
  uint16_t* swa_v  = (uint16_t*)jxcalloc((size_t)CAP * (size_t)SWA_HD, sizeof(uint16_t));
  uint16_t* glob_v = (uint16_t*)jxcalloc((size_t)CAP * (size_t)GLOB_HD, sizeof(uint16_t));
  uint16_t* ref_sk = (uint16_t*)jxcalloc((size_t)CAP * (size_t)SWA_HD, sizeof(uint16_t));
  uint16_t* ref_sv = (uint16_t*)jxcalloc((size_t)CAP * (size_t)SWA_HD, sizeof(uint16_t));
  uint16_t* ref_gv = (uint16_t*)jxcalloc((size_t)CAP * (size_t)GLOB_HD, sizeof(uint16_t));
  // Track raw unrotated SWA K by physical slot so we can construct ground-truth rebased keys at final virt_pos!
  float* raw_sk_by_phys = (float*)jxcalloc((size_t)CAP * (size_t)SWA_HD, sizeof(float));

  float swa_inv[128], glob_inv[256];
  for (int p = 0; p < 128; p++) swa_inv[p]  = powf(10000.0f, -2.0f * (float)p / 256.0f);
  for (int p = 0; p < 256; p++) glob_inv[p] = (p < 64) ? powf(1000000.0f, -2.0f * (float)p / 128.0f) : 0.0f;

  // Populate shared prefix [0 .. PREFIX)
  for (int t = 0; t < PREFIX; t++) {
    float rk[256];
    for (int d = 0; d < 256; d++) {
      rk[d] = (float)(jrng_gauss(&rng) * 0.25);
      raw_sk_by_phys[t * 256 + d] = rk[d];
      uint16_t vh = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
      swa_v[t * 256 + d] = vh; ref_sv[t * 256 + d] = vh;
    }
    for (int p = 0; p < 128; p++) {
      float o0, o1;
      g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], t, &o0, &o1);
      uint16_t h0 = g4j_f32_to_f16_ieee(o0), h1 = g4j_f32_to_f16_ieee(o1);
      swa_k[t * 256 + p] = h0; swa_k[t * 256 + p + 128] = h1;
      ref_sk[t * 256 + p] = h0; ref_sk[t * 256 + p + 128] = h1;
    }
    for (int d = 0; d < 512; d++) {
      uint16_t gh = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
      glob_v[t * 512 + d] = gh; ref_gv[t * 512 + d] = gh;
    }
  }

  int partial_reads = 0;
  int double_rots = 0;
  int vis_ok = 1;

  for (int rnd = 0; rnd < ROUNDS; rnd++) {
    // 16 lockstep steps across all 4 workers!
    for (int step = 0; step < LLB_KV_HOGWILD_BLOCK_TOK; step++) {
      int32_t step_phys[4];
      for (int w = 0; w < W; w++) {
        int32_t phys = -1, vpos = -1;
        if (llb_hogwild_worker_alloc_token(&board, w, &phys, &vpos) != 0) { vis_ok = 0; break; }
        step_phys[w] = phys;
        // Write token's KV into its private lane slot at RoPE pos = vpos!
        float rk[256];
        for (int d = 0; d < 256; d++) {
          rk[d] = (float)(jrng_gauss(&rng) * 0.25);
          raw_sk_by_phys[phys * 256 + d] = rk[d];
          swa_v[phys * 256 + d] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
        }
        for (int p = 0; p < 128; p++) {
          float o0, o1;
          g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], vpos, &o0, &o1);
          swa_k[phys * 256 + p] = g4j_f32_to_f16_ieee(o0);
          swa_k[phys * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
        }
        for (int d = 0; d < 512; d++) {
          glob_v[phys * 512 + d] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
        }
      }

      // INVARIANT CHECK: NO worker may see ANY peer's uncommitted private slot!
      for (int w = 0; w < W; w++) {
        LlbKvView vw;
        if (llb_hogwild_build_worker_view(&board, w, 1.0f, 0.0f, &vw) != 0) { vis_ok = 0; break; }
        int32_t expected_len = PREFIX + rnd * W * 16 + (step + 1);
        if (vw.total_len != expected_len) { vis_ok = 0; break; }
        for (int kpos = 0; kpos < vw.total_len; kpos++) {
          int par = 0, vis = 0;
          int32_t sl = llb_kv_view_resolve(&vw, kpos, NULL, &par, &vis);
          if (!vis) { vis_ok = 0; break; }
          for (int peer = 0; peer < W; peer++) {
            if (peer == w) continue;
            int32_t p_lo = board.worker_priv_phys[peer];
            int32_t p_hi = p_lo + board.worker_priv_len[peer];
            for (int32_t ps = p_lo; ps < p_hi; ps++) {
              if (sl == (ps & MASK)) partial_reads++;
            }
          }
        }
      }
      (void)step_phys;
    }

    // Attempt premature publish check already verified; now publish all 4 completed 16-tok blocks!
    for (int w = 0; w < W; w++) {
      LlbRebaseJob job;
      int needs_rb = 0;
      if (llb_hogwild_publish_block(&board, w, &job, &needs_rb) != 0) { vis_ok = 0; break; }
      if (needs_rb) {
        g4j_swa_rope_rebase_f16_cpu(swa_k, swa_inv, job.phys_start, job.n_toks, job.delta_pos, 1, SWA_HD, MASK);
      }
    }
    // Publication ordering fence: advance ready_epoch ONLY AFTER all rebases complete!
    if (llb_hogwild_mark_ready(&board, board.published_epoch) != 0) vis_ok = 0;
    // Verify EVERY published block has rotate_count <= 1 and monotonic contiguous virt_pos!
    for (int bi = 0; bi < board.n_blocks; bi++) {
      if (board.blocks[bi].rotate_count > 1u) double_rots++;
      if (board.blocks[bi].virt_pos != PREFIX + bi * 16) vis_ok = 0;
    }
  }

  // Verify negative guard: cannot publish when worker_priv_len != 16!
  LlbRebaseJob dummy_job; int dummy_rb = 0;
  J_CHECK(rep, llb_hogwild_publish_block(&board, 0, &dummy_job, &dummy_rb) != 0,
          "Hogwild! refuses publishing empty/partial block");

  // On the very next step after Round 3, build worker 3's view (sees ALL 12 committed blocks = 192 peer toks!)
  // and compare against freshly prefilled linear ground-truth reference!
  LlbKvView v_w3, v_lin;
  J_CHECK(rep, llb_hogwild_build_worker_view(&board, 3, 1.0f, 0.0f, &v_w3) == 0 &&
               v_w3.total_len == PREFIX + ROUNDS * W * 16,
          "Hogwild! worker 3 sees all 12 committed peer blocks immediately after publish");

  // Materialize exact linear ground-truth ref_sk/ref_sv/ref_gv at virtual positions [PREFIX .. total_len)!
  for (int bi = 0; bi < board.n_blocks; bi++) {
    const LlbHogwildBlock* blk = &board.blocks[bi];
    for (int t = 0; t < blk->len; t++) {
      int32_t vp = blk->virt_pos + t;
      int32_t ps = (blk->phys_base + t) & MASK;
      memcpy(&ref_sv[vp * 256], &swa_v[ps * 256], 256u * sizeof(uint16_t));
      memcpy(&ref_gv[vp * 512], &glob_v[ps * 512], 512u * sizeof(uint16_t));
      const float* rk = &raw_sk_by_phys[ps * 256];
      for (int p = 0; p < 128; p++) {
        float o0, o1;
        g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], vp, &o0, &o1);
        ref_sk[vp * 256 + p]       = g4j_f32_to_f16_ieee(o0);
        ref_sk[vp * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
      }
    }
  }
  llb_kv_view_init_flat(&v_lin, v_w3.total_len, 0);

  float q_s[256], q_g[512], os_hw[256], os_ref[256], og_hw[512], og_ref[512];
  for (int d = 0; d < 256; d++) q_s[d] = (float)(jrng_gauss(&rng) * 0.25);
  for (int d = 0; d < 512; d++) q_g[d] = (float)(jrng_gauss(&rng) * 0.25);

  g4j_attention_kvview_cpu(q_s, swa_k,  swa_v,  NULL,     &v_w3,  NULL, 0, 1, 256, 1024, 0, os_hw,  NULL);
  g4j_attention_kvview_cpu(q_s, ref_sk, ref_sv, NULL,     &v_lin, NULL, 0, 1, 256, 1024, 0, os_ref, NULL);
  g4j_attention_kvview_cpu(q_g, NULL,   glob_v, glob_inv, &v_w3,  NULL, 0, 1, 512, 0,    1, og_hw,  NULL);
  g4j_attention_kvview_cpu(q_g, NULL,   ref_gv, glob_inv, &v_lin, NULL, 0, 1, 512, 0,    1, og_ref, NULL);

  double max_hs = 0.0, max_hg = 0.0;
  for (int d = 0; d < 256; d++) { double e = fabs((double)os_hw[d] - (double)os_ref[d]); if (e > max_hs) max_hs = e; }
  for (int d = 0; d < 512; d++) { double e = fabs((double)og_hw[d] - (double)og_ref[d]); if (e > max_hg) max_hg = e; }

  rep->hogwild_published_blocks     = board.n_blocks;
  rep->hogwild_partial_reads_seen   = partial_reads;
  rep->hogwild_double_rotations     = double_rots;
  rep->hogwild_swa_attn_max_err     = max_hs;
  rep->hogwild_global_attn_max_err  = max_hg;

  J_CHECK(rep, vis_ok && partial_reads == 0 && double_rots == 0,
          "Hogwild! 4-worker lockstep: 0 partial-block reads, 0 double-rotations");
  J_CHECK(rep, max_hs < 5e-4,  "Hogwild! SWA blackboard attention matches linear ground truth (<5e-4)");
  J_CHECK(rep, max_hg == 0.0,  "Hogwild! Global folded K=V blackboard has EXACT 0.0 error");

  // Staggered (non-lockstep) Hogwild! snapshot isolation check:
  //   Worker 0 finishes & publishes 16 toks while Worker 1 is mid-block (7 toks);
  //   Worker 1's view remains contiguous without RoPE gaps until Worker 1 completes & publishes!
  {
    LlbHogwildBoard sb;
    llb_hogwild_init(&sb, 32, 2, 64, 2047);
    for (int i = 0; i < 16; i++) llb_hogwild_worker_alloc_token(&sb, 0, NULL, NULL);
    for (int i = 0; i < 7;  i++) llb_hogwild_worker_alloc_token(&sb, 1, NULL, NULL);
    LlbRebaseJob j0, j1; int rb0 = 0, rb1 = 0;
    int ok_st = (llb_hogwild_publish_block(&sb, 0, &j0, &rb0) == 0 && rb0 == 0);
    ok_st &= (llb_hogwild_mark_ready(&sb, sb.published_epoch) == 0);
    LlbKvView vw1_mid;
    ok_st &= (llb_hogwild_build_worker_view(&sb, 1, 1.0f, 0.0f, &vw1_mid) == 0 && vw1_mid.total_len == 32 + 7);
    for (int i = 7; i < 16; i++) llb_hogwild_worker_alloc_token(&sb, 1, NULL, NULL);
    ok_st &= (llb_hogwild_publish_block(&sb, 1, &j1, &rb1) == 0 && rb1 == 1 && j1.delta_pos == 16);
    ok_st &= (llb_hogwild_mark_ready(&sb, sb.published_epoch) == 0);
    LlbKvView vw1_post;
    ok_st &= (llb_hogwild_build_worker_view(&sb, 1, 1.0f, 0.0f, &vw1_post) == 0 && vw1_post.total_len == 32 + 32);
    J_CHECK(rep, ok_st, "Hogwild! staggered epoch-snapshot isolation & exact +16 one-time delta");
  }

  free(swa_k); free(swa_v); free(glob_v);
  free(ref_sk); free(ref_sv); free(ref_gv);
  free(raw_sk_by_phys);
}

// Suite 7: Astra §12.1-12.2 Hardening + 88 B LlbFrontier / 408 B LlbExecPlan
//   - Fail-closed Portal out-of-coverage (kpos >= 256 @ shift=0 -> invisible & 0.0 poison leakage)
//   - Fail-closed LLB_KV_SEG_PAGED when page_table == NULL (returns -1 & vis=0, ZERO flat fallthrough!)
//   - Explicit 14-segment peer cap in LlbHogwildBoard (rejects 15th non-coalesced peer cleanly)
//   - Publication ordering fence (published_epoch > ready_epoch strictly invisible until mark_ready!)
static void test_suite7_hardening_and_execplan(JoinCpuReport* rep) {
  int before = rep->passed_checks;
  rep->frontier_sizeof  = sizeof(LlbFrontier);
  rep->exec_plan_sizeof = sizeof(LlbExecPlan);
  J_CHECK(rep, sizeof(LlbFrontier) == 88u,  "sizeof(LlbFrontier) == 88 B");
  J_CHECK(rep, sizeof(LlbExecPlan) == 408u, "sizeof(LlbExecPlan) == 408 B (320 + 88)");

  // 7a. LlbFrontier / LlbExecPlan positive & negative validation
  LlbExecPlan plan;
  memset(&plan, 0, sizeof plan);
  llb_kv_view_init_flat(&plan.view, 64, 2047);
  plan.frontier.nrows = 4u;
  plan.frontier.flags = LLB_FRONTIER_FLAG_SPEC_VERIFY | LLB_FRONTIER_FLAG_INV_QROT;
  for (uint32_t r = 0u; r < 4u; r++) {
    plan.frontier.logical_pos[r]   = 64 + (int32_t)r;
    plan.frontier.physical_slot[r] = 64 + (int32_t)r;
    plan.frontier.visible_rows[r]  = (uint8_t)((1u << (r + 1u)) - 1u);
    plan.frontier.lane_id[r]       = (uint8_t)r;
  }
  J_CHECK(rep, llb_exec_plan_validate(&plan) == 0, "LlbExecPlan valid 4-row speculative frontier");
  plan.frontier.visible_rows[0] = 0x10u; // bit 4 outside nrows=4!
  J_CHECK(rep, llb_exec_plan_validate(&plan) != 0, "LlbExecPlan rejects out-of-range visible_rows bit");
  plan.frontier.visible_rows[0] = 0x01u;
  plan.frontier.nrows = 9u;
  J_CHECK(rep, llb_exec_plan_validate(&plan) != 0, "LlbExecPlan rejects nrows > 8");

  // 7b. Fail-closed Portal out-of-coverage (kpos >= 256 @ shift=0 -> invisible & 0.0 poison leakage!)
  {
    uint64_t rng = 0xFA11C105ED000001ULL;
    const int HD = 64, N = 300;
    uint16_t* kv_k  = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
    uint16_t* kv_v  = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
    uint16_t* kv_kp = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
    uint16_t* kv_vp = (uint16_t*)jxcalloc((size_t)N * (size_t)HD, sizeof(uint16_t));
    float q[64], o1[64], o2[64];
    for (int d = 0; d < HD; d++) q[d] = (float)(jrng_gauss(&rng) * 0.25);
    for (int i = 0; i < N * HD; i++) {
      kv_k[i] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
      kv_v[i] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
    }
    memcpy(kv_kp, kv_k, (size_t)N * (size_t)HD * sizeof(uint16_t));
    memcpy(kv_vp, kv_v, (size_t)N * (size_t)HD * sizeof(uint16_t));
    for (int t = 256; t < N; t++) {
      for (int d = 0; d < HD; d++) {
        kv_kp[t * HD + d] = g4j_f32_to_f16_ieee(60000.0f);
        kv_vp[t * HD + d] = g4j_f32_to_f16_ieee(60000.0f);
      }
    }
    LlbKvView vp;
    llb_kv_view_init_flat(&vp, N, 0);
    llb_kv_view_enable_portal(&vp, 0u); // inline 256-bit mask covers strictly [0..255]!
    int par = 0, vis_in = -1, vis_out = -1;
    (void)llb_kv_view_resolve(&vp, 255, NULL, &par, &vis_in);
    (void)llb_kv_view_resolve(&vp, 256, NULL, &par, &vis_out);
    G4JAttnMetrics m1, m2;
    g4j_attention_kvview_cpu(q, kv_k,  kv_v,  NULL, &vp, NULL, 0, 1, HD, 0, 0, o1, &m1);
    g4j_attention_kvview_cpu(q, kv_kp, kv_vp, NULL, &vp, NULL, 0, 1, HD, 0, 0, o2, &m2);
    double diff = 0.0;
    for (int d = 0; d < HD; d++) { double e = fabs((double)o1[d] - (double)o2[d]); if (e > diff) diff = e; }
    J_CHECK(rep, vis_in == 1 && vis_out == 0 && m1.n_visible == 256 && diff == 0.0,
            "Portal fail-closed outside 256-bit mask (kpos>=256 invisible, 0.0 poison leakage)");
    free(kv_k); free(kv_v); free(kv_kp); free(kv_vp);
  }

  // 7c. Fail-closed LLB_KV_SEG_PAGED with page_table == NULL
  {
    LlbKvView vpg;
    llb_kv_view_init_paged(&vpg, 128);
    int par = 1, vis = 1;
    int32_t slot = llb_kv_view_resolve(&vpg, 37, NULL, &par, &vis);
    J_CHECK(rep, slot == -1 && vis == 0,
            "LLB_KV_SEG_PAGED fails closed (slot=-1, vis=0) when page_table == NULL");
  }

  // 7d. Explicit 14-segment peer cap in LlbHogwildBoard (alternating vs coalescing)
  {
    LlbHogwildBoard hb;
    llb_hogwild_init(&hb, 32, 2, 256, 2047);
    int cap_ok = 1;
    // Publish 14 alternating worker blocks (non-coalesceable -> 14 peer segments!)
    for (int blk = 0; blk < LLB_KV_HOGWILD_MAX_PEER_SEGS; blk++) {
      int w = blk & 1;
      for (int i = 0; i < 16; i++) if (llb_hogwild_worker_alloc_token(&hb, w, NULL, NULL) != 0) cap_ok = 0;
      if (llb_hogwild_publish_block_immutable(&hb, w) != 0) cap_ok = 0;
      if (llb_hogwild_mark_ready(&hb, hb.published_epoch) != 0) cap_ok = 0;
    }
    cap_ok &= (hb.peer_seg_count == LLB_KV_HOGWILD_MAX_PEER_SEGS);
    // Worker 0 starts a 15th alternating block (would create segment #15 > 14!) -> MUST fail closed!
    for (int i = 0; i < 16; i++) if (llb_hogwild_worker_alloc_token(&hb, 0, NULL, NULL) != 0) cap_ok = 0;
    int rej_15 = (llb_hogwild_publish_block_immutable(&hb, 0) != 0);
    // Board state must remain completely intact (14 blocks) & still build valid 16-seg view with private tail!
    LlbKvView vw0;
    int view_still_ok = (hb.n_blocks == 14 && hb.peer_seg_count == 14 &&
                         llb_hogwild_build_worker_view_ex(&hb, 0, 1.0f, 0.0f, 1, &vw0) == 0 &&
                         vw0.n_segs == 16);
    J_CHECK(rep, cap_ok && rej_15 && view_still_ok,
            "LlbHogwildBoard enforces explicit 14-seg peer cap fail-closed (1 prefix + 14 peers + 1 tail = 16)");

    // Same-worker contiguous blocks coalesce -> can exceed 14 blocks within 1 peer segment!
    LlbHogwildBoard cb;
    llb_hogwild_init(&cb, 32, 2, 512, 2047);
    int coal_ok = 1;
    for (int blk = 0; blk < 20; blk++) {
      for (int i = 0; i < 16; i++) if (llb_hogwild_worker_alloc_token(&cb, 0, NULL, NULL) != 0) coal_ok = 0;
      if (llb_hogwild_publish_block_immutable(&cb, 0) != 0) coal_ok = 0;
      if (llb_hogwild_mark_ready(&cb, cb.published_epoch) != 0) coal_ok = 0;
    }
    J_CHECK(rep, coal_ok && cb.n_blocks == 20 && cb.peer_seg_count == 1,
            "LlbHogwildBoard coalesces contiguous same-worker blocks (20 blocks -> 1 peer seg)");
  }

  // 7e. Publication ordering fence (published_epoch vs ready_epoch!)
  {
    LlbHogwildBoard fb;
    llb_hogwild_init(&fb, 32, 2, 128, 2047);
    for (int i = 0; i < 16; i++) llb_hogwild_worker_alloc_token(&fb, 0, NULL, NULL);
    int f_ok = (llb_hogwild_publish_block_immutable(&fb, 0) == 0);
    f_ok &= (fb.published_epoch == 1u && fb.ready_epoch == 0u);
    // Before mark_ready: Worker 1 MUST NOT observe block 0!
    LlbKvView pre_v, post_v;
    f_ok &= (llb_hogwild_build_worker_view_ex(&fb, 1, 1.0f, 0.0f, 1, &pre_v) == 0 && pre_v.total_len == 32);
    // Reject bogus future ready_epoch
    f_ok &= (llb_hogwild_mark_ready(&fb, 2u) != 0 && fb.ready_epoch == 0u);
    // After mark_ready(1): Worker 1 immediately observes block 0!
    f_ok &= (llb_hogwild_mark_ready(&fb, 1u) == 0 && fb.ready_epoch == 1u);
    f_ok &= (llb_hogwild_build_worker_view_ex(&fb, 1, 1.0f, 0.0f, 1, &post_v) == 0 && post_v.total_len == 48);
    J_CHECK(rep, f_ok, "Hogwild! publication fence hides epoch > ready_epoch until GPU event marks ready");
  }

  // 7f. Astra Round 3A §4A: Physical-slot ring-wrap aliasing rejection & staged multi-worker batch rollback!
  {
    LlbHogwildBoard alias_b;
    // Exact Astra counterexample: 64 + 4*672 = 2752 > 2048 -> worker 3 would alias live prefix slot 32!
    J_CHECK(rep, llb_hogwild_init(&alias_b, 64, 4, 672, 2047) != 0,
            "llb_hogwild_init rejects ring-wrap prefix alias (64 + 4*672 = 2752 > 2048)");
    // Exact boundary fit: 64 + 4*496 = 2048 <= 2048 MUST succeed!
    J_CHECK(rep, llb_hogwild_init(&alias_b, 64, 4, 496, 2047) == 0,
            "llb_hogwild_init accepts exact disjoint ring fit (64 + 4*496 == 2048)");
    // Transactional batch rollback: worker 0 ready (16 toks), worker 1 partial (7 toks) -> batch fails & board UNTOUCHED!
    for (int i = 0; i < 16; i++) llb_hogwild_worker_alloc_token(&alias_b, 0, NULL, NULL);
    for (int i = 0; i < 7;  i++) llb_hogwild_worker_alloc_token(&alias_b, 1, NULL, NULL);
    LlbHogwildBoard snap = alias_b;
    uint32_t tep = 0u;
    int rc_fail = llb_hogwild_publish_batch(&alias_b, 0x3u, 1, NULL, NULL, &tep);
    J_CHECK(rep, rc_fail != 0 && memcmp(&alias_b, &snap, sizeof(snap)) == 0,
            "llb_hogwild_publish_batch rolls back atomically on partial-worker failure (0 bytes mutated)");
  }

  rep->hardening_checks_passed = rep->passed_checks - before;
}

// Suite 8: Ceiling 5.0 Primitive II — Inverse Query Rotation (`(R_{-Delta} Q)^T K_j = Q^T (R_{Delta} K_j)`)
//   - Bit-exact immutable SWA key buffer (memcmp == 0, 0 B SWA writes, 0 rebase launches!)
//   - Concurrent Multi-View Reading: 2 agencies read the SAME immutable SWA page at Delta_1=+24 vs Delta_2=+96!
//   - Immutable 4-Worker Hogwild! (0 rebases, 0 B SWA key writes, <= 1e-4 parity vs fresh linear oracle!)
static void test_suite8_inverse_query_rotation(JoinCpuReport* rep) {
  uint64_t rng = 0x1A70502C5000002ULL;
  const int SWA_HD = 256, CAP = 512;
  float swa_inv[128];
  for (int p = 0; p < 128; p++) swa_inv[p] = powf(10000.0f, -2.0f * (float)p / (float)SWA_HD);

  size_t kv_elems = (size_t)CAP * (size_t)SWA_HD;
  size_t kv_bytes = kv_elems * sizeof(uint16_t);
  uint16_t* swa_k_immut = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
  uint16_t* swa_k_snap  = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
  uint16_t* swa_k_phys  = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
  uint16_t* swa_v_immut = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
  uint16_t* swa_k_ref   = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
  uint16_t* swa_v_ref   = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
  float*    raw_k_phys  = (float*)jxcalloc(kv_elems, sizeof(float));

  // 8a. 3-Branch JOIN (P=16, B0=24 @ phys 16, B1=24 @ phys 64 [Delta=+24], B2=24 @ phys 128 [Delta=+48])
  const int P = 16, L0 = 24, L1 = 24, L2 = 24, TOT = P + L0 + L1 + L2;
  for (int i = 0; i < TOT; i++) {
    int32_t phys = (i < P + L0) ? i
                 : (i < P + L0 + L1) ? (64 + (i - (P + L0)))
                 : (128 + (i - (P + L0 + L1)));
    int32_t gen  = (i < P + L0) ? i
                 : (i < P + L0 + L1) ? (P + (i - (P + L0)))
                 : (P + (i - (P + L0 + L1)));
    float rk[256];
    for (int d = 0; d < 256; d++) {
      rk[d] = (float)(jrng_gauss(&rng) * 0.25);
      raw_k_phys[phys * 256 + d] = rk[d];
      uint16_t vh = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
      swa_v_immut[phys * 256 + d] = vh;
      swa_v_ref[i * 256 + d]      = vh;
    }
    for (int p = 0; p < 128; p++) {
      float j0, j1, r0, r1;
      g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], gen, &j0, &j1);
      g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], i,   &r0, &r1);
      swa_k_immut[phys * 256 + p]       = g4j_f32_to_f16_ieee(j0);
      swa_k_immut[phys * 256 + p + 128] = g4j_f32_to_f16_ieee(j1);
      swa_k_ref[i * 256 + p]            = g4j_f32_to_f16_ieee(r0);
      swa_k_ref[i * 256 + p + 128]      = g4j_f32_to_f16_ieee(r1);
    }
  }
  memcpy(swa_k_snap, swa_k_immut, kv_bytes);
  memcpy(swa_k_phys, swa_k_immut, kv_bytes);

  int32_t bases3[3] = { P, 64, 128 }, lens3[3] = { L0, L1, L2 };
  LlbKvView v_iq, v_phys, v_ref;
  LlbRebaseJob rjobs[4]; int n_rjobs = 0;
  J_CHECK(rep, llb_kv_view_init_join(&v_iq, P, 3, bases3, lens3, 0, 0, 0, 0.85f, logf(3.0f), NULL, NULL) == 0 &&
               (v_iq.view_flags & LLB_KV_VIEW_INV_QROT) != 0u &&
               v_iq.segs[1].rope_delta == 0 && v_iq.segs[2].rope_delta == 24 && v_iq.segs[3].rope_delta == 48,
          "Immutable 3-branch JOIN records exact per-segment rope_delta = {0, +24, +48}");
  llb_kv_view_init_join(&v_phys, P, 3, bases3, lens3, 0, 0, 0, 0.85f, logf(3.0f), rjobs, &n_rjobs);
  for (int j = 0; j < n_rjobs; j++) {
    g4j_swa_rope_rebase_f16_cpu(swa_k_phys, swa_inv, rjobs[j].phys_start, rjobs[j].n_toks, rjobs[j].delta_pos, 1, 256, 0);
  }
  llb_kv_view_init_flat(&v_ref, TOT, 0);
  v_ref.prefix_end = P;
  llb_kv_view_set_ape(&v_ref, 0.85f, logf(3.0f));
  // Mark [P..TOT) as parallel in reference flat view so APE matches identically!
  v_ref.n_segs = 2;
  v_ref.segs[0].log_start = 0; v_ref.segs[0].log_end = P;   v_ref.segs[0].phys_base = 0; v_ref.segs[0].flags = 0u;
  v_ref.segs[1].log_start = P; v_ref.segs[1].log_end = TOT; v_ref.segs[1].phys_base = P; v_ref.segs[1].flags = LLB_KV_SEG_PARALLEL;

  float q[256], o_iq[256], o_phys[256], o_ref[256];
  for (int d = 0; d < 256; d++) q[d] = (float)(jrng_gauss(&rng) * 0.25);

  g4j_attention_inv_qrot_cpu(q, swa_k_immut, swa_v_immut, swa_inv, &v_iq,   NULL, 0, 1, 256, 1024, o_iq,   NULL);
  g4j_attention_kvview_cpu(  q, swa_k_phys,  swa_v_immut, NULL,    &v_phys, NULL, 0, 1, 256, 1024, 0, o_phys, NULL);
  g4j_attention_kvview_cpu(  q, swa_k_ref,   swa_v_ref,   NULL,    &v_ref,  NULL, 0, 1, 256, 1024, 0, o_ref,  NULL);

  double err_iq = 0.0, err_phys = 0.0;
  for (int d = 0; d < 256; d++) {
    double ei = fabs((double)o_iq[d]   - (double)o_ref[d]);
    double ep = fabs((double)o_phys[d] - (double)o_ref[d]);
    if (ei > err_iq) err_iq = ei;
    if (ep > err_phys) err_phys = ep;
  }
  int immut_unchanged = (memcmp(swa_k_immut, swa_k_snap, kv_bytes) == 0);
  rep->inv_qrot_swa_bytes_written      = immut_unchanged ? 0 : (int)kv_bytes;
  rep->inv_qrot_join_max_abs_err       = err_iq;
  rep->inv_qrot_phys_rebase_max_abs_err = err_phys;
  J_CHECK(rep, immut_unchanged, "Inverse Query Rotation leaves SWA key buffer BIT-EXACT immutable (0 B written!)");
  J_CHECK(rep, err_iq <= 1e-4,  "Inverse Query Rotation 3-branch JOIN+APE parity <= 1e-4 vs fresh oracle");

  // 8b. CONCURRENT MULTI-VIEW READING:
  //     Shared immutable SWA branch page B_shared (len=32, generated at gen_pos=16, stored at phys=300..332):
  //       - Agency A reads B_shared at virtual offset Delta_1 = +24 (after A's 24-tok branch A0 @ phys 16)
  //       - Agency B SIMULTANEOUSLY reads THE EXACT SAME physical B_shared at virtual offset Delta_2 = +96
  //         (after B's 96-tok branch B0 @ phys 180)!
  //     Impossible with destructive in-place SO(2) key rebase; trivial & 0 B write with Inverse Query Rotation!
  {
    const int A0_LEN = 24, B0_LEN = 96, SH_LEN = 32;
    const int A0_PHYS = 16, B0_PHYS = 180, SH_PHYS = 300;
    // Populate B0 (phys 180..276, gen 16..112) and B_shared (phys 300..332, gen 16..48)
    for (int t = 0; t < B0_LEN; t++) {
      int32_t phys = B0_PHYS + t, gen = P + t;
      float rk[256];
      for (int d = 0; d < 256; d++) {
        rk[d] = (float)(jrng_gauss(&rng) * 0.25);
        raw_k_phys[phys * 256 + d] = rk[d];
        swa_v_immut[phys * 256 + d] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
      }
      for (int p = 0; p < 128; p++) {
        float o0, o1;
        g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], gen, &o0, &o1);
        swa_k_immut[phys * 256 + p]       = g4j_f32_to_f16_ieee(o0);
        swa_k_immut[phys * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
      }
    }
    for (int t = 0; t < SH_LEN; t++) {
      int32_t phys = SH_PHYS + t, gen = P + t;
      float rk[256];
      for (int d = 0; d < 256; d++) {
        rk[d] = (float)(jrng_gauss(&rng) * 0.25);
        raw_k_phys[phys * 256 + d] = rk[d];
        swa_v_immut[phys * 256 + d] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
      }
      for (int p = 0; p < 128; p++) {
        float o0, o1;
        g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], gen, &o0, &o1);
        swa_k_immut[phys * 256 + p]       = g4j_f32_to_f16_ieee(o0);
        swa_k_immut[phys * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
      }
    }
    memcpy(swa_k_snap, swa_k_immut, kv_bytes);

    int32_t abases[2] = { A0_PHYS, SH_PHYS }, alens[2] = { A0_LEN, SH_LEN }, agens[2] = { P, P };
    int32_t bbases[2] = { B0_PHYS, SH_PHYS }, blens[2] = { B0_LEN, SH_LEN }, bgens[2] = { P, P };
    LlbKvView va, vb;
    J_CHECK(rep, llb_kv_view_init_join_immutable(&va, P, 2, abases, alens, agens, 0, 0, 0, 1.0f, 0.0f) == 0 &&
                 va.segs[2].rope_delta == 24, "Multi-view Agency A sees shared page at Delta_1 = +24");
    J_CHECK(rep, llb_kv_view_init_join_immutable(&vb, P, 2, bbases, blens, bgens, 0, 0, 0, 1.0f, 0.0f) == 0 &&
                 vb.segs[2].rope_delta == 96, "Multi-view Agency B sees SAME page at Delta_2 = +96");

    // Materialize fresh ground-truth linear rebased caches for Agency A and Agency B separately
    uint16_t* ref_ka = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
    uint16_t* ref_va = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
    uint16_t* ref_kb = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
    uint16_t* ref_vb = (uint16_t*)jxcalloc(kv_elems, sizeof(uint16_t));
    for (int kpos = 0; kpos < va.total_len; kpos++) {
      int par = 0, vis = 0;
      int32_t sl = llb_kv_view_resolve(&va, kpos, NULL, &par, &vis);
      memcpy(&ref_va[kpos * 256], &swa_v_immut[sl * 256], 256u * sizeof(uint16_t));
      const float* rk = &raw_k_phys[sl * 256];
      for (int p = 0; p < 128; p++) {
        float o0, o1;
        g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], kpos, &o0, &o1);
        ref_ka[kpos * 256 + p] = g4j_f32_to_f16_ieee(o0);
        ref_ka[kpos * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
      }
    }
    for (int kpos = 0; kpos < vb.total_len; kpos++) {
      int par = 0, vis = 0;
      int32_t sl = llb_kv_view_resolve(&vb, kpos, NULL, &par, &vis);
      memcpy(&ref_vb[kpos * 256], &swa_v_immut[sl * 256], 256u * sizeof(uint16_t));
      const float* rk = &raw_k_phys[sl * 256];
      for (int p = 0; p < 128; p++) {
        float o0, o1;
        g4j_rope_neox_f32(rk[p], rk[p + 128], swa_inv[p], kpos, &o0, &o1);
        ref_kb[kpos * 256 + p] = g4j_f32_to_f16_ieee(o0);
        ref_kb[kpos * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
      }
    }
    LlbKvView va_lin, vb_lin;
    llb_kv_view_init_flat(&va_lin, va.total_len, 0);
    llb_kv_view_init_flat(&vb_lin, vb.total_len, 0);

    float qa[256], qb[256], oa_iq[256], oa_ref[256], ob_iq[256], ob_ref[256];
    for (int d = 0; d < 256; d++) {
      qa[d] = (float)(jrng_gauss(&rng) * 0.25);
      qb[d] = (float)(jrng_gauss(&rng) * 0.25);
    }
    g4j_attention_inv_qrot_cpu(qa, swa_k_immut, swa_v_immut, swa_inv, &va,     NULL, 0, 1, 256, 1024, oa_iq,  NULL);
    g4j_attention_inv_qrot_cpu(qb, swa_k_immut, swa_v_immut, swa_inv, &vb,     NULL, 0, 1, 256, 1024, ob_iq,  NULL);
    g4j_attention_kvview_cpu(  qa, ref_ka,      ref_va,      NULL,    &va_lin, NULL, 0, 1, 256, 1024, 0, oa_ref, NULL);
    g4j_attention_kvview_cpu(  qb, ref_kb,      ref_vb,      NULL,    &vb_lin, NULL, 0, 1, 256, 1024, 0, ob_ref, NULL);

    double err_a = 0.0, err_b = 0.0;
    for (int d = 0; d < 256; d++) {
      double ea = fabs((double)oa_iq[d] - (double)oa_ref[d]);
      double eb = fabs((double)ob_iq[d] - (double)ob_ref[d]);
      if (ea > err_a) err_a = ea;
      if (eb > err_b) err_b = eb;
    }
    int still_immut = (memcmp(swa_k_immut, swa_k_snap, kv_bytes) == 0);
    rep->inv_qrot_multiview_a_max_abs_err = err_a;
    rep->inv_qrot_multiview_b_max_abs_err = err_b;
    J_CHECK(rep, still_immut && err_a <= 1e-4 && err_b <= 1e-4,
            "Concurrent Multi-View: 2 agencies read SAME immutable SWA page at Delta=+24 & +96 (<= 1e-4, 0 B written!)");
    free(ref_ka); free(ref_va); free(ref_kb); free(ref_vb);
  }

  // 8c. Immutable 4-Worker Hogwild! (12 published blocks, 0 rebases, 0 B SWA key writes, <= 1e-4!)
  {
    const int W = 4, PR = 32, DEP = 96, RNDS = 3, HCAP = 2048, HMASK = 2047;
    LlbHogwildBoard hb;
    llb_hogwild_init(&hb, PR, W, DEP, HMASK);
    uint16_t* hk  = (uint16_t*)jxcalloc((size_t)HCAP * 256u, sizeof(uint16_t));
    uint16_t* hks = (uint16_t*)jxcalloc((size_t)HCAP * 256u, sizeof(uint16_t));
    uint16_t* hv  = (uint16_t*)jxcalloc((size_t)HCAP * 256u, sizeof(uint16_t));
    uint16_t* hrk = (uint16_t*)jxcalloc((size_t)HCAP * 256u, sizeof(uint16_t));
    uint16_t* hrv = (uint16_t*)jxcalloc((size_t)HCAP * 256u, sizeof(uint16_t));
    float*    raw = (float*)jxcalloc((size_t)HCAP * 256u, sizeof(float));

    for (int t = 0; t < PR; t++) {
      for (int d = 0; d < 256; d++) {
        raw[t * 256 + d] = (float)(jrng_gauss(&rng) * 0.25);
        uint16_t vh = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
        hv[t * 256 + d] = vh; hrv[t * 256 + d] = vh;
      }
      for (int p = 0; p < 128; p++) {
        float o0, o1;
        g4j_rope_neox_f32(raw[t * 256 + p], raw[t * 256 + p + 128], swa_inv[p], t, &o0, &o1);
        uint16_t h0 = g4j_f32_to_f16_ieee(o0), h1 = g4j_f32_to_f16_ieee(o1);
        hk[t * 256 + p] = h0; hk[t * 256 + p + 128] = h1;
        hrk[t * 256 + p] = h0; hrk[t * 256 + p + 128] = h1;
      }
    }
    int zero_rot = 1;
    for (int rnd = 0; rnd < RNDS; rnd++) {
      for (int step = 0; step < 16; step++) {
        for (int w = 0; w < W; w++) {
          int32_t phys = 0, vpos = 0;
          llb_hogwild_worker_alloc_token(&hb, w, &phys, &vpos);
          for (int d = 0; d < 256; d++) {
            raw[phys * 256 + d] = (float)(jrng_gauss(&rng) * 0.25);
            hv[phys * 256 + d] = g4j_f32_to_f16_ieee((float)(jrng_gauss(&rng) * 0.25));
          }
          for (int p = 0; p < 128; p++) {
            float o0, o1;
            g4j_rope_neox_f32(raw[phys * 256 + p], raw[phys * 256 + p + 128], swa_inv[p], vpos, &o0, &o1);
            hk[phys * 256 + p] = g4j_f32_to_f16_ieee(o0);
            hk[phys * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
          }
        }
      }
      for (int w = 0; w < W; w++) llb_hogwild_publish_block_immutable(&hb, w);
      llb_hogwild_mark_ready(&hb, hb.published_epoch);
    }
    for (int bi = 0; bi < hb.n_blocks; bi++) if (hb.blocks[bi].rotate_count != 0u) zero_rot = 0;
    memcpy(hks, hk, (size_t)HCAP * 256u * sizeof(uint16_t));

    for (int bi = 0; bi < hb.n_blocks; bi++) {
      const LlbHogwildBlock* blk = &hb.blocks[bi];
      for (int t = 0; t < blk->len; t++) {
        int32_t vp = blk->virt_pos + t;
        int32_t ps = (blk->phys_base + t) & HMASK;
        memcpy(&hrv[vp * 256], &hv[ps * 256], 256u * sizeof(uint16_t));
        for (int p = 0; p < 128; p++) {
          float o0, o1;
          g4j_rope_neox_f32(raw[ps * 256 + p], raw[ps * 256 + p + 128], swa_inv[p], vp, &o0, &o1);
          hrk[vp * 256 + p] = g4j_f32_to_f16_ieee(o0);
          hrk[vp * 256 + p + 128] = g4j_f32_to_f16_ieee(o1);
        }
      }
    }
    LlbKvView vw, vl;
    llb_hogwild_build_worker_view_ex(&hb, 3, 1.0f, 0.0f, 1, &vw);
    llb_kv_view_init_flat(&vl, vw.total_len, 0);
    float qh[256], oh_iq[256], oh_ref[256];
    for (int d = 0; d < 256; d++) qh[d] = (float)(jrng_gauss(&rng) * 0.25);
    g4j_attention_inv_qrot_cpu(qh, hk,  hv,  swa_inv, &vw, NULL, 0, 1, 256, 1024, oh_iq,  NULL);
    g4j_attention_kvview_cpu(  qh, hrk, hrv, NULL,    &vl, NULL, 0, 1, 256, 1024, 0, oh_ref, NULL);
    double err_h = 0.0;
    for (int d = 0; d < 256; d++) { double e = fabs((double)oh_iq[d] - (double)oh_ref[d]); if (e > err_h) err_h = e; }
    rep->inv_qrot_hogwild_max_abs_err = err_h;
    J_CHECK(rep, zero_rot && memcmp(hk, hks, (size_t)HCAP * 256u * sizeof(uint16_t)) == 0 && err_h <= 1e-4,
            "Immutable 4-Worker Hogwild! (0 rebases, 0 B SWA writes, <= 1e-4 parity vs linear oracle)");
    free(hk); free(hks); free(hv); free(hrk); free(hrv); free(raw);
  }

  free(swa_k_immut); free(swa_k_snap); free(swa_k_phys); free(swa_v_immut);
  free(swa_k_ref); free(swa_v_ref); free(raw_k_phys);
}

static int run_cpu_oracle(const char* out_json) {
  JoinCpuReport rep;
  memset(&rep, 0, sizeof rep);

  test_suite1_kvview_unification(&rep);
  test_suite2_join_random_10k(&rep);
  test_suite3_so2_and_global_folded(&rep);
  test_suite4_portal_masking(&rep);
  test_suite5_ape_alignment(&rep);
  test_suite6_hogwild_4workers(&rep);
  test_suite7_hardening_and_execplan(&rep);
  test_suite8_inverse_query_rotation(&rep);

  printf("=== W2-1 / W3-1 / W3-Ceiling5.0 LlbKvView + LlbExecPlan + Inverse Query Rotation CPU Oracle ===\n");
  printf("  [1] Universal LlbKvView         : sizeof=%zu B (<= 320 B), %d unification/neg checks PASS\n",
         rep.kv_view_sizeof, rep.unification_checks_passed);
  printf("  [2] JOIN + Ring-Wrap Mapping    : %d randomized 2..4-branch trials PASS\n",
         rep.join_random_trials);
  printf("  [3] SO(2) SWA & Folded Global   : SWA rel_err max=%.3e (<=1.18e-3), attn_err=%.3e | Global= %.3e\n",
         rep.swa_so2_max_rel_err, rep.swa_attn_max_abs_err, rep.glob_folded_max_abs_err);
  printf("  [4] Portal 1-Bit Non-LIFO Mask  : tok_poison=%.3e | page_poison=%.3e | seg_poison=%.3e\n",
         rep.portal_tok_poison_max_err, rep.portal_page_poison_max_err, rep.portal_seg_poison_max_err);
  printf("  [5] Closed-Form APE Alignment   : id_err=%.3e | sink: ser=%.3f naive=%.3f ape=%.3f | H: ser=%.3f naive=%.3f ape=%.3f\n",
         rep.ape_identity_max_err, rep.ape_serial_sink_mass, rep.ape_naive_join_k4_sink_mass,
         rep.ape_aligned_join_k4_sink_mass, rep.ape_serial_entropy, rep.ape_naive_join_k4_entropy,
         rep.ape_aligned_join_k4_entropy);
  printf("  [6] Hogwild! 4-Worker Lockstep  : %d blocks, partial_reads=%d, dbl_rot=%d | SWA=%.3e Global=%.3e\n",
         rep.hogwild_published_blocks, rep.hogwild_partial_reads_seen, rep.hogwild_double_rotations,
         rep.hogwild_swa_attn_max_err, rep.hogwild_global_attn_max_err);
  printf("  [7] Hardening & LlbExecPlan     : LlbFrontier=%zu B, LlbExecPlan=%zu B | %d checks PASS (Portal/Paged/14-cap/Fence)\n",
         rep.frontier_sizeof, rep.exec_plan_sizeof, rep.hardening_checks_passed);
  printf("  [8] Inverse Query Rotation      : swa_bytes_written=%d | JOIN=%.3e (vs phys=%.3e) | MultiView A(+24)=%.3e B(+96)=%.3e | Hogwild=%.3e\n",
         rep.inv_qrot_swa_bytes_written, rep.inv_qrot_join_max_abs_err, rep.inv_qrot_phys_rebase_max_abs_err,
         rep.inv_qrot_multiview_a_max_abs_err, rep.inv_qrot_multiview_b_max_abs_err, rep.inv_qrot_hogwild_max_abs_err);
  printf("  TOTAL: %d/%d checks PASSED (%s)\n",
         rep.passed_checks, rep.total_checks, (rep.failed_checks == 0) ? "PASS" : "FAIL");

  if (out_json && out_json[0]) {
    FILE* jf = fopen(out_json, "wb");
    if (!jf) { fprintf(stderr, "failed opening %s: %s\n", out_json, strerror(errno)); return 1; }
    fprintf(jf, "{\n");
    fprintf(jf, "  \"suite\": \"w3_ceiling5_inv_qrot_execplan_cpu_oracle\",\n");
    fprintf(jf, "  \"passed_checks\": %d,\n", rep.passed_checks);
    fprintf(jf, "  \"total_checks\": %d,\n", rep.total_checks);
    fprintf(jf, "  \"failed_checks\": %d,\n", rep.failed_checks);
    fprintf(jf, "  \"pass\": %s,\n", (rep.failed_checks == 0) ? "true" : "false");
    fprintf(jf, "  \"kv_view_sizeof_bytes\": %zu,\n", rep.kv_view_sizeof);
    fprintf(jf, "  \"frontier_sizeof_bytes\": %zu,\n", rep.frontier_sizeof);
    fprintf(jf, "  \"exec_plan_sizeof_bytes\": %zu,\n", rep.exec_plan_sizeof);
    fprintf(jf, "  \"join_random_trials\": %d,\n", rep.join_random_trials);
    fprintf(jf, "  \"swa_so2_max_rel_err\": %.9e,\n", rep.swa_so2_max_rel_err);
    fprintf(jf, "  \"swa_so2_mean_rel_err\": %.9e,\n", rep.swa_so2_mean_rel_err);
    fprintf(jf, "  \"swa_attn_max_abs_err\": %.9e,\n", rep.swa_attn_max_abs_err);
    fprintf(jf, "  \"glob_folded_max_abs_err\": %.9e,\n", rep.glob_folded_max_abs_err);
    fprintf(jf, "  \"portal_tok_poison_max_err\": %.9e,\n", rep.portal_tok_poison_max_err);
    fprintf(jf, "  \"portal_page_poison_max_err\": %.9e,\n", rep.portal_page_poison_max_err);
    fprintf(jf, "  \"portal_seg_poison_max_err\": %.9e,\n", rep.portal_seg_poison_max_err);
    fprintf(jf, "  \"ape_identity_max_err\": %.9e,\n", rep.ape_identity_max_err);
    fprintf(jf, "  \"ape_alignment\": {\n");
    fprintf(jf, "    \"serial_sink_mass\": %.6f,\n", rep.ape_serial_sink_mass);
    fprintf(jf, "    \"naive_join_k4_sink_mass\": %.6f,\n", rep.ape_naive_join_k4_sink_mass);
    fprintf(jf, "    \"ape_join_k4_sink_mass\": %.6f,\n", rep.ape_aligned_join_k4_sink_mass);
    fprintf(jf, "    \"serial_entropy_nats\": %.6f,\n", rep.ape_serial_entropy);
    fprintf(jf, "    \"naive_join_k4_entropy_nats\": %.6f,\n", rep.ape_naive_join_k4_entropy);
    fprintf(jf, "    \"ape_join_k4_entropy_nats\": %.6f\n", rep.ape_aligned_join_k4_entropy);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"hogwild_4worker\": {\n");
    fprintf(jf, "    \"published_blocks\": %d,\n", rep.hogwild_published_blocks);
    fprintf(jf, "    \"partial_reads_seen\": %d,\n", rep.hogwild_partial_reads_seen);
    fprintf(jf, "    \"double_rotations\": %d,\n", rep.hogwild_double_rotations);
    fprintf(jf, "    \"swa_attn_max_err\": %.9e,\n", rep.hogwild_swa_attn_max_err);
    fprintf(jf, "    \"global_attn_max_err\": %.9e\n", rep.hogwild_global_attn_max_err);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"inverse_query_rotation\": {\n");
    fprintf(jf, "    \"swa_key_bytes_written\": %d,\n", rep.inv_qrot_swa_bytes_written);
    fprintf(jf, "    \"join_3branch_ape_max_abs_err\": %.9e,\n", rep.inv_qrot_join_max_abs_err);
    fprintf(jf, "    \"physical_rebase_3branch_ape_max_abs_err\": %.9e,\n", rep.inv_qrot_phys_rebase_max_abs_err);
    fprintf(jf, "    \"multiview_agency_a_delta24_max_abs_err\": %.9e,\n", rep.inv_qrot_multiview_a_max_abs_err);
    fprintf(jf, "    \"multiview_agency_b_delta96_max_abs_err\": %.9e,\n", rep.inv_qrot_multiview_b_max_abs_err);
    fprintf(jf, "    \"immutable_hogwild_4worker_max_abs_err\": %.9e\n", rep.inv_qrot_hogwild_max_abs_err);
    fprintf(jf, "  }\n");
    fprintf(jf, "}\n");
    fclose(jf);
  }
  return (rep.failed_checks == 0) ? 0 : 1;
}

// ============================================================================
// 2. Armed Live RTX 3090 CUDA Smoke & Benchmark (--gpu-smoke / --gpu-bench)
// ============================================================================
#ifndef LLB_G4_JOIN_CPU_ONLY

static int cmp_dbl(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static double med_dbl(const double* v, int n) {
  double t[64];
  int m = (n < 64) ? n : 64;
  memcpy(t, v, (size_t)m * sizeof(double));
  qsort(t, (size_t)m, sizeof(double), cmp_dbl);
  return (m & 1) ? t[m / 2] : 0.5 * (t[m / 2 - 1] + t[m / 2]);
}

static int run_gpu_bench(G4Runtime* rt, const char* gguf_path, int n_iters, const char* out_json) {
  G4JoinHogwildRuntime* jrt = (G4JoinHogwildRuntime*)calloc(1, sizeof *jrt);
  char err[256] = {0};
  if (!jrt || g4j_init(jrt, rt, err, sizeof err) != 0) {
    fprintf(stderr, "g4j_init failed: %s\n", err);
    free(jrt);
    return 1;
  }

  // 1. Parity test: flat LlbKvView decode vs g4_forward_chunk in --exact mode!
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0 ||
      g4j_sync_exact_mode(jrt, rt, err, sizeof err) != 0) {
    g4j_free(jrt); free(jrt); return 1;
  }
  int32_t prompt[64];
  int np = 0;
  prompt[np++] = rt->meta.hp.bos_token_id;
  np += g4_tok_encode_ex(&rt->meta.tok, "Explain SO(2) RoPE rotation in one sentence.", 0, 0, prompt + np, 63);

  int cuda_calls_ok = 1;
  if (g4_rt_reset_checked(rt) != 0) cuda_calls_ok = 0;
  int32_t tok_ref = 0, next_ref = 0, next_view = 0;
  if (g4_prefill_ids(rt, prompt, np, &tok_ref, NULL) != 0) cuda_calls_ok = 0;
  if (g4_forward_chunk(rt, &tok_ref, 1, &next_ref, NULL) != 0) cuda_calls_ok = 0;

  if (g4_rt_reset_checked(rt) != 0) cuda_calls_ok = 0;
  int32_t tok_v = 0;
  if (g4_prefill_ids(rt, prompt, np, &tok_v, NULL) != 0) cuda_calls_ok = 0;
  LlbKvView v_flat;
  llb_kv_view_init_flat(&v_flat, rt->pos + 1, jrt->swa_cap_mask);
  if (g4j_forward_decode_view(jrt, rt, &v_flat, tok_v, rt->pos, &next_view) != 0) cuda_calls_ok = 0;
  int parity_ok = cuda_calls_ok && (next_ref == next_view);

  // 1b. Inverse Query Rotation GPU Parity + Bit-Exact Immutable SWA Key Verification (0 B written!)
  if (g4_rt_reset_checked(rt) != 0) cuda_calls_ok = 0;
  int32_t tok_iq = 0, next_iq = 0;
  if (g4_prefill_ids(rt, prompt, np, &tok_iq, NULL) != 0) cuda_calls_ok = 0;
  // Snapshot layer 0 SWA kv_k BEFORE running inverse-query-rotation decode!
  const G4LayerDev* L0 = &rt->layers[0];
  size_t swa_k_prefix_bytes = (size_t)rt->pos * (size_t)L0->n_kv * (size_t)L0->head_dim * sizeof(uint16_t);
  uint16_t* h_k_before = (uint16_t*)jxcalloc(swa_k_prefix_bytes / sizeof(uint16_t) + 1u, sizeof(uint16_t));
  uint16_t* h_k_after  = (uint16_t*)jxcalloc(swa_k_prefix_bytes / sizeof(uint16_t) + 1u, sizeof(uint16_t));
  if (cuMemcpyDtoH(h_k_before, L0->kv_k, swa_k_prefix_bytes) != CUDA_SUCCESS) cuda_calls_ok = 0;
  LlbKvView v_iq;
  llb_kv_view_init_flat(&v_iq, rt->pos + 1, jrt->swa_cap_mask);
  v_iq.view_flags |= LLB_KV_VIEW_INV_QROT;
  if (g4j_forward_decode_view(jrt, rt, &v_iq, tok_iq, rt->pos, &next_iq) != 0) cuda_calls_ok = 0;
  if (cuMemcpyDtoH(h_k_after, L0->kv_k, swa_k_prefix_bytes) != CUDA_SUCCESS) cuda_calls_ok = 0;
  int inv_qrot_parity_ok = cuda_calls_ok && (next_ref == next_iq) &&
                           (memcmp(h_k_before, h_k_after, swa_k_prefix_bytes) == 0);
  free(h_k_before); free(h_k_after);

  // 2. Live RTX 3090 micro-benchmarks + Verified Non-Zero B=2 Multi-View Inv-Q-Rot Differential:
  //    (a) Hogwild! 16-tok single-block SO(2) SWA rebase latency (us)
  //    (b) JOIN 3 x 64 = 192-tok batched SO(2) SWA rebase latency (us)
  //    (c) Full W = 1024-tok worst-case SO(2) SWA rebase latency (us)
  //    (d) Inverse Query Rotation B=2 Multi-View SWA FlashDecode + FlashReduce (Δ_1=+24, Δ_2=+96, 0 B SWA writes!)
  if (n_iters < 5) n_iters = 5;
  if (n_iters > 51) n_iters = 51;
  double hw_us[64], join_us[64], full_us[64], iq_us[64];
  LlbKvView dummy_v;
  llb_kv_view_init_flat(&dummy_v, 1024, jrt->swa_cap_mask);

  LlbKvView mv_views[2];
  int32_t ab[2] = { 16, 300 }, al[2] = { 24, 32 }, ag[2] = { 16, 16 };
  int32_t bb[2] = { 180, 300 }, bl[2] = { 96, 32 }, bg[2] = { 16, 16 };
  if (llb_kv_view_init_join_immutable(&mv_views[0], 16, 2, ab, al, ag, 0, 0, jrt->swa_cap_mask, 1.0f, 0.0f) != 0 ||
      llb_kv_view_init_join_immutable(&mv_views[1], 16, 2, bb, bl, bg, 0, 0, jrt->swa_cap_mask, 1.0f, 0.0f) != 0) {
    cuda_calls_ok = 0;
  }

  LlbRebaseJob hw_job[1] = { { 128, 16, 16 } };
  LlbRebaseJob join_jobs[3] = { { 128, 64, 64 }, { 256, 64, 128 }, { 384, 64, 192 } };
  LlbRebaseJob full_job[1] = { { 0, 1024, 128 } };

  int n_head = rt->meta.hp.n_head, n_kv = L0->n_kv, swa_win = rt->meta.hp.sliding_window;
  int hd_swa = 256, sk = G4_SPLIT_K_SWA, two = 2;
  CUdeviceptr d_mv_q = 0, d_mv_po = 0, d_mv_pml = 0, d_mv_out = 0;
  size_t mv_q_elems = (size_t)two * (size_t)n_head * (size_t)hd_swa;
  size_t mv_q_sz    = mv_q_elems * sizeof(float);
  size_t mv_po_sz   = (size_t)two * (size_t)n_head * (size_t)sk * (size_t)hd_swa * sizeof(float);
  size_t mv_ml_sz   = (size_t)two * (size_t)n_head * (size_t)sk * 2u * sizeof(float);
  if (g4_dalloc(&d_mv_q, mv_q_sz) != 0 || g4_dalloc(&d_mv_po, mv_po_sz) != 0 ||
      g4_dalloc(&d_mv_pml, mv_ml_sz) != 0 || g4_dalloc(&d_mv_out, mv_q_sz) != 0) {
    g4_dfree(&d_mv_q); g4_dfree(&d_mv_po); g4_dfree(&d_mv_pml); g4_dfree(&d_mv_out);
    g4j_free(jrt); free(jrt); return 1;
  }

  // First run the SO(2) in-place rebase benchmarks on L0..Ln BEFORE seeding immutable multi-view KV!
  if (g4j_rebase_and_upload_views(jrt, rt, &dummy_v, 1, hw_job, 1, NULL) != 0) cuda_calls_ok = 0;
  for (int i = 0; i < n_iters; i++) {
    if (g4j_rebase_and_upload_views(jrt, rt, &dummy_v, 1, hw_job, 1, &hw_us[i]) != 0) cuda_calls_ok = 0;
    if (g4j_rebase_and_upload_views(jrt, rt, &dummy_v, 1, join_jobs, 3, &join_us[i]) != 0) cuda_calls_ok = 0;
    if (g4j_rebase_and_upload_views(jrt, rt, &dummy_v, 1, full_job, 1, &full_us[i]) != 0) cuda_calls_ok = 0;
  }

  // Astra Round 3B §5: Seed deterministic NON-ZERO queries + 384-slot FP16 SWA KV on Layer 0,
  // verify BOTH reduced B=2 attention outputs (Δ=+24 vs Δ=+96) against g4j_attention_inv_qrot_cpu,
  // verify rotation direction against Δ=0 and wrong-sign (+Δ) controls, AND verify 0 B SWA key writes!
  const size_t mv_slots    = 384u;
  const size_t mv_kv_elems = mv_slots * (size_t)n_kv * (size_t)hd_swa;
  const size_t mv_kv_bytes = mv_kv_elems * sizeof(uint16_t);
  uint16_t* h_mv_k       = (uint16_t*)jxcalloc(mv_kv_elems, sizeof(uint16_t));
  uint16_t* h_mv_k_after = (uint16_t*)jxcalloc(mv_kv_elems, sizeof(uint16_t));
  uint16_t* h_mv_v       = (uint16_t*)jxcalloc(mv_kv_elems, sizeof(uint16_t));
  float*    h_mv_q       = (float*)jxcalloc(mv_q_elems, sizeof(float));
  float*    h_mv_out     = (float*)jxcalloc(mv_q_elems, sizeof(float));
  float     h_rope_swa[128];
  memset(h_rope_swa, 0, sizeof(h_rope_swa));

  for (size_t idx = 0u; idx < mv_kv_elems; idx++) {
    float fk = 0.35f * sinf((float)(idx * 17u + 3u) * 0.03125f) +
               0.20f * cosf((float)(idx * 7u + 11u) * 0.0625f);
    float fv = 0.40f * cosf((float)(idx * 13u + 5u) * 0.03125f) -
               0.25f * sinf((float)(idx * 19u + 1u) * 0.015625f);
    h_mv_k[idx] = g4j_f32_to_f16_ieee(fk);
    h_mv_v[idx] = g4j_f32_to_f16_ieee(fv);
  }
  for (size_t idx = 0u; idx < mv_q_elems; idx++) {
    h_mv_q[idx] = 0.30f * sinf((float)(idx * 23u + 9u) * 0.046875f) +
                  0.25f * cosf((float)(idx * 11u + 2u) * 0.09375f);
  }

  if (cuMemcpyHtoD(L0->kv_k, h_mv_k, mv_kv_bytes) != CUDA_SUCCESS ||
      cuMemcpyHtoD(L0->kv_v, h_mv_v, mv_kv_bytes) != CUDA_SUCCESS ||
      cuMemcpyHtoD(d_mv_q,   h_mv_q, mv_q_sz)     != CUDA_SUCCESS ||
      cuMemcpyHtoD(jrt->d_views, mv_views, sizeof(mv_views)) != CUDA_SUCCESS ||
      cuMemcpyDtoH(h_rope_swa, rt->d_rope_inv_swa, sizeof(h_rope_swa)) != CUDA_SUCCESS) {
    cuda_calls_ok = 0;
  }

  CUdeviceptr null_p = 0;
  void* iqa[] = { &d_mv_q, (void*)&L0->kv_k, (void*)&L0->kv_v, (void*)&rt->d_rope_inv_swa,
                  &jrt->d_views, &null_p, &d_mv_po, &d_mv_pml,
                  &n_head, &n_kv, &swa_win, &sk, &two };
  void* rda[] = { &d_mv_po, &d_mv_pml, &d_mv_out, &n_head, &hd_swa, &sk, &two };

  // Warmup + parity launch of concurrent B=2 Inv-Q-Rot FlashDecode + FlashReduce!
  if (g4_launch(jrt->jc.fn_flash_decode_256_inv_qrot_b, rt->gc.stream,
                (unsigned)n_kv, (unsigned)sk, 2u, 64u, 1u, 1u, iqa) != 0 ||
      g4_launch(jrt->jc.fn_flash_reduce_b, rt->gc.stream,
                (unsigned)n_head, 2u, 1u, 256u, 1u, 1u, rda) != 0 ||
      cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    cuda_calls_ok = 0;
  }

  for (int i = 0; i < n_iters; i++) {
    if (cuEventRecord(jrt->ev0, rt->gc.stream) != CUDA_SUCCESS ||
        g4_launch(jrt->jc.fn_flash_decode_256_inv_qrot_b, rt->gc.stream,
                  (unsigned)n_kv, (unsigned)sk, 2u, 64u, 1u, 1u, iqa) != 0 ||
        cuEventRecord(jrt->ev1, rt->gc.stream) != CUDA_SUCCESS ||
        cuEventSynchronize(jrt->ev1) != CUDA_SUCCESS) {
      cuda_calls_ok = 0;
      iq_us[i] = 0.0;
    } else {
      float ms_iq = 0.0f;
      if (cuEventElapsedTime(&ms_iq, jrt->ev0, jrt->ev1) != CUDA_SUCCESS) cuda_calls_ok = 0;
      iq_us[i] = (double)ms_iq * 1000.0;
    }
  }

  if (cuMemcpyDtoH(h_mv_out,     d_mv_out, mv_q_sz)     != CUDA_SUCCESS ||
      cuMemcpyDtoH(h_mv_k_after, L0->kv_k, mv_kv_bytes) != CUDA_SUCCESS) {
    cuda_calls_ok = 0;
  }

  int mv_keys_immutable = (memcmp(h_mv_k, h_mv_k_after, mv_kv_bytes) == 0);
  int mv_non_finite = 0;
  double mv_max_abs_err = 0.0;
  double mv_unrot_diff[2]     = { 0.0, 0.0 };
  double mv_wrongsign_diff[2] = { 0.0, 0.0 };
  int gqa = (n_kv > 0) ? (n_head / n_kv) : 1;

  for (int b = 0; b < 2; b++) {
    LlbKvView v_unrot     = mv_views[b];
    LlbKvView v_wrongsign = mv_views[b];
    for (int s = 0; s < v_unrot.n_segs; s++) {
      v_unrot.segs[s].rope_delta     = 0;
      v_wrongsign.segs[s].rope_delta = (int16_t)(-mv_views[b].segs[s].rope_delta);
    }
    for (int h = 0; h < n_head; h++) {
      int kh = h / gqa;
      const float* qh      = h_mv_q   + ((size_t)b * (size_t)n_head + (size_t)h) * 256u;
      const float* gpu_out = h_mv_out + ((size_t)b * (size_t)n_head + (size_t)h) * 256u;
      float cpu_ref[256], cpu_unrot[256], cpu_wsign[256];
      if (g4j_attention_inv_qrot_cpu(qh, h_mv_k, h_mv_v, h_rope_swa, &mv_views[b],
                                     NULL, kh, n_kv, 256, swa_win, cpu_ref, NULL) != 0 ||
          g4j_attention_inv_qrot_cpu(qh, h_mv_k, h_mv_v, h_rope_swa, &v_unrot,
                                     NULL, kh, n_kv, 256, swa_win, cpu_unrot, NULL) != 0 ||
          g4j_attention_inv_qrot_cpu(qh, h_mv_k, h_mv_v, h_rope_swa, &v_wrongsign,
                                     NULL, kh, n_kv, 256, swa_win, cpu_wsign, NULL) != 0) {
        cuda_calls_ok = 0;
        break;
      }
      for (int d = 0; d < 256; d++) {
        if (!isfinite(gpu_out[d]) || !isfinite(cpu_ref[d])) {
          mv_non_finite++;
          continue;
        }
        double err = fabs((double)gpu_out[d] - (double)cpu_ref[d]);
        if (err > mv_max_abs_err) mv_max_abs_err = err;
        double du = fabs((double)gpu_out[d] - (double)cpu_unrot[d]);
        if (du > mv_unrot_diff[b]) mv_unrot_diff[b] = du;
        double dw = fabs((double)gpu_out[d] - (double)cpu_wsign[d]);
        if (dw > mv_wrongsign_diff[b]) mv_wrongsign_diff[b] = dw;
      }
    }
  }

  int mv_b2_parity_ok = cuda_calls_ok && mv_keys_immutable && (mv_non_finite == 0) &&
                        (mv_max_abs_err < 1.5e-4) &&
                        (mv_unrot_diff[0] > 1.0e-3) && (mv_unrot_diff[1] > 1.0e-3) &&
                        (mv_wrongsign_diff[0] > 1.0e-3) && (mv_wrongsign_diff[1] > 1.0e-3);

  free(h_mv_k); free(h_mv_k_after); free(h_mv_v); free(h_mv_q); free(h_mv_out);
  g4_dfree(&d_mv_q); g4_dfree(&d_mv_po); g4_dfree(&d_mv_pml); g4_dfree(&d_mv_out);
  double med_hw   = med_dbl(hw_us, n_iters);
  double med_join = med_dbl(join_us, n_iters);
  double med_full = med_dbl(full_us, n_iters);
  double med_iq   = med_dbl(iq_us, n_iters);

  printf("=== W2-1 / W3-1 / W3-PII Live GPU Benchmark (extra_kv_bytes=0, n_swa=%d) ===\n", jrt->n_swa_layers);
  printf("  [1] Exact flat LlbKvView parity      : ref=%d view=%d (%s)\n",
         next_ref, next_view, parity_ok ? "PASS" : "FAIL");
  printf("  [1b] Inverse-Q-Rot parity + 0B write : ref=%d iq=%d (%s)\n",
         next_ref, next_iq, inv_qrot_parity_ok ? "PASS" : "FAIL");
  printf("  [1c] B=2 MultiView non-zero Q parity : max_err=%.3e keys_imm=%d unrot_diff=(%.3e,%.3e) (%s)\n",
         mv_max_abs_err, mv_keys_immutable, mv_unrot_diff[0], mv_unrot_diff[1],
         mv_b2_parity_ok ? "PASS" : "FAIL");
  printf("  [2] Hogwild! 16-tok SWA rebase       : median=%.2f us\n", med_hw);
  printf("  [3] JOIN 3x64 (192-tok) rebase       : median=%.2f us\n", med_join);
  printf("  [4] Worst-case 1024-tok rebase       : median=%.2f us\n", med_full);
  printf("  [5] Inv-Q-Rot B=2 MultiView (0B wr)  : median=%.2f us/layer\n", med_iq);

  if (out_json && out_json[0]) {
    FILE* jf = fopen(out_json, "wb");
    if (jf) {
      fprintf(jf, "{\n");
      fprintf(jf, "  \"upgrade\": \"w3_ceiling5_inv_qrot_gpu\",\n");
      fprintf(jf, "  \"target_model\": \"%s\",\n", gguf_path);
      fprintf(jf, "  \"extra_kv_bytes\": 0,\n");
      fprintf(jf, "  \"scratch_bytes\": %llu,\n", (unsigned long long)jrt->scratch_bytes);
      fprintf(jf, "  \"exact_flat_view_parity\": %s,\n", parity_ok ? "true" : "false");
      fprintf(jf, "  \"inv_qrot_parity_and_0b_write\": %s,\n", inv_qrot_parity_ok ? "true" : "false");
      fprintf(jf, "  \"inv_qrot_b2_multiview_nonzero_q_parity\": %s,\n", mv_b2_parity_ok ? "true" : "false");
      fprintf(jf, "  \"inv_qrot_b2_multiview_max_abs_err\": %.6e,\n", mv_max_abs_err);
      fprintf(jf, "  \"inv_qrot_b2_multiview_keys_immutable\": %s,\n", mv_keys_immutable ? "true" : "false");
      fprintf(jf, "  \"hogwild_16tok_rebase_us_median\": %.3f,\n", med_hw);
      fprintf(jf, "  \"join_192tok_rebase_us_median\": %.3f,\n", med_join);
      fprintf(jf, "  \"full_1024tok_rebase_us_median\": %.3f,\n", med_full);
      fprintf(jf, "  \"inv_qrot_b2_multiview_us_per_layer_median\": %.3f\n", med_iq);
      fprintf(jf, "}\n");
      fclose(jf);
    }
  }

  g4j_free(jrt);
  free(jrt);
  return (parity_ok && inv_qrot_parity_ok && mv_b2_parity_ok) ? 0 : 1;
}
#endif // !LLB_G4_JOIN_CPU_ONLY

int main(int argc, char** argv) {
  int cpu_test = 0;
  const char* out_json = NULL;
#ifndef LLB_G4_JOIN_CPU_ONLY
  const char* gguf_path = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
  int ctx_cap = 4096, fold_kv = 1, n_iters = 21;
#endif

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--cpu-test"))                      cpu_test = 1;
    else if (!strcmp(argv[i], "--out-json") && i + 1 < argc) out_json = argv[++i];
#ifndef LLB_G4_JOIN_CPU_ONLY
    else if (!strcmp(argv[i], "--gpu-bench") || !strcmp(argv[i], "--gpu-smoke")) cpu_test = 0;
    else if (!strcmp(argv[i], "--model") && i + 1 < argc)    gguf_path = argv[++i];
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)      ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--fold") && i + 1 < argc)     fold_kv = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc)    n_iters = atoi(argv[++i]);
#endif
    else {
      fprintf(stderr, "usage: %s [--cpu-test|--gpu-smoke|--gpu-bench] [--out-json PATH]\n", argv[0]);
      return 2;
    }
  }

  if (cpu_test) return run_cpu_oracle(out_json);

#ifdef LLB_G4_JOIN_CPU_ONLY
  return run_cpu_oracle(out_json);
#else
  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof *rt);
  if (!rt) { fprintf(stderr, "oom G4Runtime\n"); return 1; }
  char err[256] = {0};
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, 0, 0, 1, fold_kv, err, sizeof err) != 0) {
    fprintf(stderr, "g4_rt_init_ex failed: %s\n", err);
    free(rt);
    return 1;
  }
  int rc = run_gpu_bench(rt, gguf_path, n_iters, out_json);
  g4_rt_free(rt);
  free(rt);
  return rc;
#endif
}
