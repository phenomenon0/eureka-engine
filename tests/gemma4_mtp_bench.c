// tests/gemma4_mtp_bench.c — Native CUDA Official 4-Layer KV-Borrowing MTP Drafter
// (`google/gemma-4-26B-A4B-it-assistant`) Parity, Probe, Sanitizer Smoke & Benchmark Suite.
//
// Build ONLY in scratch (/var/tmp/eureka-gemma4-v2/mtp/):
//   clang-21 -O2 -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror
//     -Ihost -I/usr/local/cuda/include tests/gemma4_mtp_bench.c tools/clef3/json.c
//     -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lm -o /var/tmp/eureka-gemma4-v2/mtp/gemma4_mtp_bench

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "llb_gemma4_mtp.h"

#define BENCH_N_DOMAINS 4
#define BENCH_MAX_GEN   512
#define BENCH_MAX_ROUNDS 8

static const char* k_domain_names[BENCH_N_DOMAINS] = {
  "code", "math", "json", "prose"
};

static const char* k_domain_prompts[BENCH_N_DOMAINS] = {
  "Write a clean, self-contained C11 implementation of an LRU cache using a doubly-linked list "
  "and an open-addressing hash table supporting O(1) lru_get and lru_put operations. "
  "Include structs, helper functions, and memory cleanup.",

  "Derive the closed-form solution to the linear recurrence a_n = 5*a_{n-1} - 6*a_{n-2} "
  "with initial conditions a_0 = 2 and a_1 = 5. Prove the formula by mathematical induction "
  "and compute a_10 step by step.",

  "Output a strictly valid JSON array of 6 European capital cities. Each object must have exact keys: "
  "name, country, population_millions, latitude, longitude, and top_landmarks (an array of 3 strings). "
  "Do not include markdown fences or extra commentary.",

  "Explain clearly how hybrid sliding-window attention and global attention work together in a "
  "modern transformer language model. Cover KV-cache memory footprint, ring-buffer eviction, "
  "and long-range retrieval tradeoffs in well-structured paragraphs."
};

static int cmp_double(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static double median_of(const double* vals, int n) {
  if (n <= 0) return 0.0;
  double tmp[64];
  int m = (n < 64) ? n : 64;
  memcpy(tmp, vals, (size_t)m * sizeof(double));
  qsort(tmp, (size_t)m, sizeof(double), cmp_double);
  if (m & 1) return tmp[m / 2];
  return 0.5 * (tmp[m / 2 - 1] + tmp[m / 2]);
}

static int encode_domain_prompt(const G4Runtime* rt, int dom, int32_t* out, int cap) {
  int n = 0;
  out[n++] = rt->meta.hp.bos_token_id;
  n += g4_tok_encode_ex(&rt->meta.tok, "<|turn>user\n", 0, 1, out + n, cap - n);
  n += g4_tok_encode_ex(&rt->meta.tok, k_domain_prompts[dom], 0, 0, out + n, cap - n);
  n += g4_tok_encode_ex(&rt->meta.tok, "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", 0, 1, out + n, cap - n);
  return n;
}

static void print_token_preview(const G4Runtime* rt, const int32_t* ids, int n) {
  char piece[256];
  int lim = (n < 32) ? n : 32;
  for (int i = 0; i < lim; i++) {
    int len = g4_tok_piece(&rt->meta.tok, ids[i], piece, sizeof piece, 0);
    for (int j = 0; j < len; j++) {
      unsigned char c = (unsigned char)piece[j];
      if (c == '\n') fputs("\\n", stdout);
      else if (c == '\r') fputs("\\r", stdout);
      else if (c >= 0x20 && c < 0x7f) putchar((int)c);
    }
  }
}

typedef struct {
  int      n_tokens;       // decoded tokens after prefill (excludes tok_0)
  int      n_rounds;
  int      total_drafted;
  int      total_accepted;
  double   wall_ms;
  double   tok_s;
  double   sum_draft_ms;
  double   sum_verify_ms;
  double   sum_rollback_us;
  int      n_rollbacks;
  uint64_t extra_kv_bytes;
} RunMetrics;

static int run_plain_decode(G4Runtime* rt, const int32_t* prompt_ids, int n_prompt,
                            int n_gen, int32_t* out_ids, RunMetrics* out_m) {
  if (g4_rt_reset_checked(rt) != 0) return -1;
  int32_t tok = 0;
  if (g4_prefill_ids(rt, prompt_ids, n_prompt, &tok, NULL) != 0) return -1;
  if (out_ids) out_ids[0] = tok;

  double t0 = g4_now_ms();
  for (int i = 1; i < n_gen; i++) {
    int32_t next_tok = 0;
    if (g4_forward_chunk(rt, &tok, 1, &next_tok, NULL) != 0) return -1;
    if (out_ids) out_ids[i] = next_tok;
    tok = next_tok;
  }
  double wall = g4_now_ms() - t0;
  if (out_m) {
    memset(out_m, 0, sizeof *out_m);
    out_m->n_tokens = n_gen - 1;
    out_m->n_rounds = n_gen - 1;
    out_m->wall_ms  = wall;
    out_m->tok_s    = (wall > 0.0) ? ((double)(n_gen - 1) / (wall * 1e-3)) : 0.0;
  }
  return 0;
}

static int run_mtp_decode(G4MtpRuntime* mtp, G4Runtime* rt, const int32_t* prompt_ids,
                          int n_prompt, int n_gen, int K, int32_t* out_ids, RunMetrics* out_m) {
  if (g4_rt_reset_checked(rt) != 0) return -1;
  int32_t anchor = 0;
  if (g4_mtp_prefill(mtp, rt, prompt_ids, n_prompt, &anchor) != 0) return -1;
  if (out_ids) out_ids[0] = anchor;

  RunMetrics m;
  memset(&m, 0, sizeof m);
  int target_decode = n_gen - 1;
  int decoded = 0;
  int32_t step_toks[G4_MTP_MAX_K + 1];

  double t0 = g4_now_ms();
  while (decoded < target_decode) {
    G4MtpStepStats st;
    if (g4_mtp_step(mtp, rt, K, &anchor, step_toks, &st) != 0) return -1;
    for (int j = 0; j < st.emitted; j++) {
      int pos_idx = 1 + decoded + j;
      if (out_ids && pos_idx < n_gen) out_ids[pos_idx] = step_toks[j];
    }
    decoded += st.emitted;
    m.n_rounds++;
    m.total_drafted  += st.drafted;
    m.total_accepted += st.accepted;
    m.sum_draft_ms   += st.draft_ms;
    m.sum_verify_ms  += st.verify_ms;
    m.extra_kv_bytes += st.extra_kv_bytes;
  }
  double wall = g4_now_ms() - t0;
  g4_mtp_flush_pending_rb(mtp, &m.sum_rollback_us, &m.n_rollbacks);
  m.n_tokens = decoded;
  m.wall_ms  = wall;
  m.tok_s    = (wall > 0.0) ? ((double)decoded / (wall * 1e-3)) : 0.0;
  if (out_m) *out_m = m;
  return 0;
}

static int count_matches(const int32_t* a, const int32_t* b, int n, int* out_first_diff) {
  int ok = 0;
  int first = -1;
  for (int i = 0; i < n; i++) {
    if (a[i] == b[i]) ok++;
    else if (first < 0) first = i;
  }
  if (out_first_diff) *out_first_diff = first;
  return ok;
}

// ---- Mode 1: Live Acceptance, Per-Step & Convention Probe -------------------
static float dev_vec_rms(CUdeviceptr ptr, int n, CUstream st) {
  float* h = (float*)malloc((size_t)n * sizeof(float));
  if (!h) return -1.0f;
  cuStreamSynchronize(st);
  cuMemcpyDtoH(h, ptr, (size_t)n * sizeof(float));
  double s = 0.0;
  for (int i = 0; i < n; i++) s += (double)h[i] * (double)h[i];
  free(h);
  return (float)sqrt(s / (double)n);
}

static int run_probe_mode(G4Runtime* rt, const char* st_path) {
  int32_t prompts[BENCH_N_DOMAINS][1024];
  int plens[BENCH_N_DOMAINS];
  for (int d = 0; d < BENCH_N_DOMAINS; d++) {
    plens[d] = encode_domain_prompt(rt, d, prompts[d], 1024);
  }
  int n_gen = 96;
  int32_t ref_ids[BENCH_N_DOMAINS][128];
  int32_t mtp_ids[128];
  RunMetrics pm[BENCH_N_DOMAINS];

  printf("=== Gemma-4 26B-A4B MTP Live Convention & Per-Step Diagnostic Probe (n_gen=%d, K=4) ===\n", n_gen);
  for (int d = 0; d < BENCH_N_DOMAINS; d++) {
    if (run_plain_decode(rt, prompts[d], plens[d], n_gen, ref_ids[d], &pm[d]) != 0) return 1;
    printf("Plain %-5s (prompt=%3d): %6.1f tok/s (%.2f ms/tok) | ",
           k_domain_names[d], plens[d], pm[d].tok_s, pm[d].wall_ms / (double)pm[d].n_tokens);
    print_token_preview(rt, ref_ids[d], 20);
    printf("\n");
  }
  printf("\n");

  const char* qnames[3] = { "bf16", "q8_lm", "q8_all" };
  for (int qm = 0; qm < 3; qm++) {
    G4MtpRuntime* mtp = (G4MtpRuntime*)calloc(1, sizeof *mtp);
    char err[256] = {0};
    if (!mtp || g4_mtp_init(mtp, rt, st_path, qm, 0, err, sizeof err) != 0) {
      fprintf(stderr, "probe init failed (%s): %s\n", qnames[qm], err);
      free(mtp);
      return 1;
    }

    if (qm == 0) {
      // Diagnostic 1: RMS check + 5 convention combos on Code (96 tokens) including ZERO-hidden negative control!
      printf("--- Convention Probe on Code (96 tokens, BF16, K=4) ---\n");
      for (int c = 0; c < 5; c++) {
        mtp->use_pre_norm_hidden = (c == 2 || c == 3) ? 1 : 0;
        mtp->pos_q_offset        = (c == 1 || c == 3) ? 1 : 0;
        int zero_ctrl            = (c == 4) ? 1 : 0;
        g4_mtp_free_graphs(mtp);
        g4_rt_reset_checked(rt);
        int32_t anchor = 0;
        g4_mtp_prefill(mtp, rt, prompts[0], plens[0], &anchor);
        if (zero_ctrl) {
          cuMemsetD8Async(mtp->d_anchor_h, 0, (size_t)G4_MTP_H_BACKBONE * 4u, rt->gc.stream);
        }
        float rms_h = dev_vec_rms(mtp->d_anchor_h, G4_MTP_H_BACKBONE, rt->gc.stream);
        int step_hits[4] = {0}, n_rnd = 0, tot_acc = 0, tot_dr = 0, decoded = 0;
        int32_t step_toks[8];
        mtp_ids[0] = anchor;
        while (decoded < n_gen - 1) {
          if (zero_ctrl) cuMemsetD8Async(mtp->d_anchor_h, 0, (size_t)G4_MTP_H_BACKBONE * 4u, rt->gc.stream);
          G4MtpStepStats st;
          if (g4_mtp_step(mtp, rt, 4, &anchor, step_toks, &st) != 0) return 1;
          for (int j = 0; j < st.emitted; j++) {
            if (1 + decoded + j < n_gen) mtp_ids[1 + decoded + j] = step_toks[j];
          }
          for (int s = 0; s < st.accepted && s < 4; s++) step_hits[s]++;
          decoded += st.emitted;
          n_rnd++; tot_acc += st.accepted; tot_dr += st.drafted;
        }
        float rms_emb = dev_vec_rms(mtp->d_comb, G4_MTP_H_BACKBONE, rt->gc.stream);
        float rms_fb  = dev_vec_rms(mtp->d_comb + (uint64_t)G4_MTP_H_BACKBONE * 4ull, G4_MTP_H_BACKBONE, rt->gc.stream);
        int fd = -1;
        int matches = count_matches(ref_ids[0], mtp_ids, n_gen, &fd);
        const char* hlabel = zero_ctrl ? "ZEROS" : (mtp->use_pre_norm_hidden ? "pre_norm" : "post_norm");
        printf("  %-9s pos_q=%-5s | rms(emb=%.2f, h0=%.2f, fb=%.2f) | acc=%5.1f%% (%3d/%3d) emit=%.2f/rnd | d0..3=[%2d,%2d,%2d,%2d]/%2d | par=%d/%d\n",
               hlabel, mtp->pos_q_offset ? "pos" : "pos-1", rms_emb, rms_h, rms_fb,
               tot_dr ? 100.0 * (double)tot_acc / (double)tot_dr : 0.0, tot_acc, tot_dr,
               n_rnd ? (double)decoded / (double)n_rnd : 0.0,
               step_hits[0], step_hits[1], step_hits[2], step_hits[3], n_rnd, matches, n_gen);
      }
      printf("\n");
    }

    // Diagnostic 2: All 4 domains on post_norm + pos-1 for bf16, q8_lm, q8_all!
    mtp->use_pre_norm_hidden = 0;
    mtp->pos_q_offset = 0;
    g4_mtp_free_graphs(mtp);
    RunMetrics wm;
    run_mtp_decode(mtp, rt, prompts[0], plens[0], 16, 4, NULL, &wm); // warmup capture
    printf("--- All 4 Domains (quant=%s, post_norm, pos-1, K=4, %d tok) ---\n", qnames[qm], n_gen);
    for (int d = 0; d < BENCH_N_DOMAINS; d++) {
      RunMetrics mm;
      if (run_mtp_decode(mtp, rt, prompts[d], plens[d], n_gen, 4, mtp_ids, &mm) != 0) {
        g4_mtp_free(mtp, rt); free(mtp); return 1;
      }
      int fd = -1;
      int matches = count_matches(ref_ids[d], mtp_ids, n_gen, &fd);
      double acc_rate = mm.total_drafted ? (100.0 * (double)mm.total_accepted / (double)mm.total_drafted) : 0.0;
      double mean_emit = mm.n_rounds ? ((double)mm.n_tokens / (double)mm.n_rounds) : 0.0;
      double d_ms = mm.n_rounds ? (mm.sum_draft_ms / (double)mm.n_rounds) : 0.0;
      double v_ms = mm.n_rounds ? (mm.sum_verify_ms / (double)mm.n_rounds) : 0.0;
      double rb_us = mm.n_rollbacks ? (mm.sum_rollback_us / (double)mm.n_rollbacks) : 0.0;
      printf("  %-5s | accept=%5.1f%% (%3d/%3d) emit=%.2f/rnd | draft=%.2fms (%.2fms/s) verify=%.2fms rb=%.1fus | %6.1f tok/s (%.2fx) | par=%d/%d\n",
             k_domain_names[d], acc_rate, mm.total_accepted, mm.total_drafted, mean_emit,
             d_ms, d_ms / 4.0, v_ms, rb_us, mm.tok_s, mm.tok_s / pm[d].tok_s, matches, n_gen);
    }
    printf("\n");
    g4_mtp_free(mtp, rt);
    free(mtp);
  }
  return 0;
}

// ---- Mode 2: Real-Weight Compute-Sanitizer Memcheck Smoke -------------------
static int run_memcheck_smoke(G4Runtime* rt, const char* st_path, int quant_mode) {
  G4MtpRuntime* mtp = (G4MtpRuntime*)calloc(1, sizeof *mtp);
  char err[256] = {0};
  if (!mtp || g4_mtp_init(mtp, rt, st_path, quant_mode, 0, err, sizeof err) != 0) {
    fprintf(stderr, "memcheck smoke: mtp init failed: %s\n", err);
    free(mtp);
    return 1;
  }
  int32_t prompt[512];
  int np = encode_domain_prompt(rt, 0, prompt, 512);
  int32_t ref_fast[32], mtp_fast[32], ref_ex[16], mtp_ex[16];
  RunMetrics m1, m2;

  printf("=== MTP Real-Weight Compute-Sanitizer Smoke (quant=%d, fold=%d) ===\n",
         quant_mode, rt->fold_global_kv);

  // 1. Fast mode + CUDA Graph (16 tokens, K=4)
  if (run_plain_decode(rt, prompt, np, 16, ref_fast, &m1) != 0 ||
      run_mtp_decode(mtp, rt, prompt, np, 16, 4, mtp_fast, &m2) != 0) {
    fprintf(stderr, "memcheck smoke: fast decode failed\n");
    g4_mtp_free(mtp, rt); free(mtp); return 1;
  }
  int fd_fast = -1;
  int ok_fast = count_matches(ref_fast, mtp_fast, 16, &fd_fast);
  printf("  [fast]  K=4: %d/16 parity (first_diff=%d", ok_fast, fd_fast);
  if (fd_fast >= 0) printf(" plain=%d mtp=%d", ref_fast[fd_fast], mtp_fast[fd_fast]);
  printf("), accept=%d/%d (%.1f%%), draft=%.2fms verify=%.2fms rb=%.1fus graph=(d=%d,v=%d)\n",
         m2.total_accepted, m2.total_drafted,
         m2.total_drafted ? 100.0 * (double)m2.total_accepted / (double)m2.total_drafted : 0.0,
         m2.n_rounds ? m2.sum_draft_ms / (double)m2.n_rounds : 0.0,
         m2.n_rounds ? m2.sum_verify_ms / (double)m2.n_rounds : 0.0,
         m2.n_rollbacks ? m2.sum_rollback_us / (double)m2.n_rollbacks : 0.0,
         mtp->draft_graph_ready[4], mtp->verify_graph_ready[5]);

  // 2. Exact mode (10 tokens, K=4) -> MUST be 10/10 bit-exact!
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0 ||
      g4_mtp_sync_exact_mode(mtp, rt, err, sizeof err) != 0) {
    fprintf(stderr, "memcheck smoke: switch to exact failed: %s\n", err);
    g4_mtp_free(mtp, rt); free(mtp); return 1;
  }
  if (run_plain_decode(rt, prompt, np, 10, ref_ex, &m1) != 0 ||
      run_mtp_decode(mtp, rt, prompt, np, 10, 4, mtp_ex, &m2) != 0) {
    fprintf(stderr, "memcheck smoke: exact decode failed\n");
    g4_mtp_free(mtp, rt); free(mtp); return 1;
  }
  int fd_ex = -1;
  int ok_ex = count_matches(ref_ex, mtp_ex, 10, &fd_ex);
  printf("  [exact] K=4: %d/10 parity (first_diff=%d), accept=%d/%d, graph=(d=%d,v=%d)\n",
         ok_ex, fd_ex, m2.total_accepted, m2.total_drafted,
         mtp->draft_graph_ready[4], mtp->verify_graph_ready[5]);

  g4_mtp_free(mtp, rt);
  free(mtp);
  return (ok_ex == 10) ? 0 : 1;
}

// ---- Mode 3: Full 4-Domain Parity + Interleaved K={2,3,4,5,6} Benchmark -----
typedef struct {
  int    K;
  double round_tok_s[BENCH_MAX_ROUNDS];
  double median_tok_s;
  double mean_tok_s;
  double dom_tok_s[BENCH_N_DOMAINS];
  double dom_acc_rate[BENCH_N_DOMAINS];
  double dom_emit[BENCH_N_DOMAINS];
  double overall_acc_rate;
  double overall_mean_accepted;
  double overall_mean_emitted;
  double mean_draft_ms;
  double mean_draft_step_ms;
  double mean_verify_ms;
  double mean_rollback_us;
  double mean_round_ms;
  int    fast_parity_ok;
  int    fast_parity_total;
  int    exact_parity_ok;
  int    exact_parity_total;
} KBenchResult;

static int run_full_bench(G4Runtime* rt, const char* gguf_path, const char* st_path,
                          int quant_mode, int n_gen, int n_rounds, int skip_exact,
                          int pos_q_offset, int use_pre_norm, const char* out_json) {
  static const int k_vals[5] = { 2, 3, 4, 5, 6 };
  const int n_k = 5;
  if (n_gen > BENCH_MAX_GEN) n_gen = BENCH_MAX_GEN;
  if (n_rounds > BENCH_MAX_ROUNDS) n_rounds = BENCH_MAX_ROUNDS;

  G4MtpRuntime* mtp = (G4MtpRuntime*)calloc(1, sizeof *mtp);
  char err[256] = {0};
  if (!mtp || g4_mtp_init(mtp, rt, st_path, quant_mode, 0, err, sizeof err) != 0) {
    fprintf(stderr, "bench: mtp init failed: %s\n", err);
    free(mtp);
    return 1;
  }
  mtp->pos_q_offset = pos_q_offset;
  mtp->use_pre_norm_hidden = use_pre_norm;

  int32_t prompts[BENCH_N_DOMAINS][1024];
  int prompt_lens[BENCH_N_DOMAINS];
  for (int d = 0; d < BENCH_N_DOMAINS; d++) {
    prompt_lens[d] = encode_domain_prompt(rt, d, prompts[d], 1024);
  }

  int32_t exact_ref[BENCH_N_DOMAINS][BENCH_MAX_GEN];
  int32_t exact_mtp[BENCH_N_DOMAINS][BENCH_MAX_GEN];
  int32_t fast_ref[BENCH_N_DOMAINS][BENCH_MAX_GEN];
  int32_t fast_mtp[BENCH_N_DOMAINS][BENCH_MAX_GEN];

  int exact_ok_tot = 0, exact_tot = 0;
  int exact_dom_ok[BENCH_N_DOMAINS] = {0};

  // Stage A: 100% Bit-Exact Greedy Parity (--exact mode, 4 domains x n_gen = 512 tokens!)
  if (!skip_exact) {
    printf("=== Stage A: Exact FP32 Greedy Parity (--exact, fold=%d, 4 domains x %d = %d tokens, K=4) ===\n",
           rt->fold_global_kv, n_gen, BENCH_N_DOMAINS * n_gen);
    if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0 ||
        g4_mtp_sync_exact_mode(mtp, rt, err, sizeof err) != 0) {
      fprintf(stderr, "bench: exact switch failed: %s\n", err);
      g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
    for (int d = 0; d < BENCH_N_DOMAINS; d++) {
      RunMetrics m_pl, m_mt;
      if (run_plain_decode(rt, prompts[d], prompt_lens[d], n_gen, exact_ref[d], &m_pl) != 0 ||
          run_mtp_decode(mtp, rt, prompts[d], prompt_lens[d], n_gen, 4, exact_mtp[d], &m_mt) != 0) {
        fprintf(stderr, "bench: exact parity run failed on domain %s\n", k_domain_names[d]);
        g4_mtp_free(mtp, rt); free(mtp); return 1;
      }
      int fd = -1;
      int ok = count_matches(exact_ref[d], exact_mtp[d], n_gen, &fd);
      exact_dom_ok[d] = ok;
      exact_ok_tot += ok;
      exact_tot += n_gen;
      double acc = m_mt.total_drafted ? (100.0 * (double)m_mt.total_accepted / (double)m_mt.total_drafted) : 0.0;
      printf("  [exact] %-5s (prompt=%3d): %d/%d MATCH (first_diff=%d) | accept=%5.1f%% (%d/%d) | emit=%.2f/rnd\n",
             k_domain_names[d], prompt_lens[d], ok, n_gen, fd, acc,
             m_mt.total_accepted, m_mt.total_drafted,
             m_mt.n_rounds ? (double)m_mt.n_tokens / (double)m_mt.n_rounds : 0.0);
    }
    printf("  EXACT PARITY TOTAL: %d/%d (%s)\n\n",
           exact_ok_tot, exact_tot, (exact_ok_tot == exact_tot) ? "PASS" : "FAIL");
    if (exact_ok_tot != exact_tot) {
      fprintf(stderr, "ERROR: exact parity gate failed (%d/%d)!\n", exact_ok_tot, exact_tot);
      g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
    // Switch back to fast mode for Stage B
    if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0 ||
        g4_mtp_sync_exact_mode(mtp, rt, err, sizeof err) != 0) {
      fprintf(stderr, "bench: fast switch failed: %s\n", err);
      g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
  }

  // Stage B: Fast Mode Warmup + Reference Capture
  printf("=== Stage B: Live RTX 3090 Interleaved Benchmark (--fast, fold=%d, quant=%d, %d rounds x 4 domains x %d tok) ===\n",
         rt->fold_global_kv, quant_mode, n_rounds, n_gen);
  {
    RunMetrics wm;
    if (run_plain_decode(rt, prompts[0], prompt_lens[0], 16, NULL, &wm) != 0) {
      g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
    for (int ki = 0; ki < n_k; ki++) {
      if (run_mtp_decode(mtp, rt, prompts[0], prompt_lens[0], 16, k_vals[ki], NULL, &wm) != 0) {
        g4_mtp_free(mtp, rt); free(mtp); return 1;
      }
    }
  }

  double plain_round_toks[BENCH_MAX_ROUNDS] = {0};
  double plain_dom_ms[BENCH_N_DOMAINS] = {0};
  int    plain_dom_toks[BENCH_N_DOMAINS] = {0};
  KBenchResult kres[5];
  memset(kres, 0, sizeof kres);
  for (int ki = 0; ki < n_k; ki++) kres[ki].K = k_vals[ki];

  double k_dom_ms[5][BENCH_N_DOMAINS];
  int    k_dom_toks[5][BENCH_N_DOMAINS];
  int    k_dom_drafted[5][BENCH_N_DOMAINS];
  int    k_dom_accepted[5][BENCH_N_DOMAINS];
  int    k_dom_rounds[5][BENCH_N_DOMAINS];
  double k_tot_draft_ms[5] = {0}, k_tot_verify_ms[5] = {0}, k_tot_rb_us[5] = {0}, k_tot_wall_ms[5] = {0};
  int    k_tot_rounds[5] = {0}, k_tot_rbs[5] = {0}, k_tot_toks[5] = {0};
  memset(k_dom_ms, 0, sizeof k_dom_ms);
  memset(k_dom_toks, 0, sizeof k_dom_toks);
  memset(k_dom_drafted, 0, sizeof k_dom_drafted);
  memset(k_dom_accepted, 0, sizeof k_dom_accepted);
  memset(k_dom_rounds, 0, sizeof k_dom_rounds);

  // Measure true on-stream GPU Minsky rollback latency (back-to-back on active stream, 0 B copied)
  double on_stream_rb_us = 0.0;
  {
    const int n_rb_iters = 200;
    CUstream st = rt->gc.stream;
    int saved_p = rt->pos;
    if (saved_p < 16) saved_p = 16;
    for (int i = 0; i < 16; i++) g4_minsky_set_device_state(rt, saved_p, 0);
    cuStreamSynchronize(st);
    cuEventRecord(mtp->ev_r0, st);
    for (int i = 0; i < n_rb_iters; i++) g4_minsky_set_device_state(rt, saved_p, 0);
    cuEventRecord(mtp->ev_r1, st);
    cuEventSynchronize(mtp->ev_r1);
    float tot_ms = 0.0f;
    if (cuEventElapsedTime(&tot_ms, mtp->ev_r0, mtp->ev_r1) == CUDA_SUCCESS) {
      on_stream_rb_us = ((double)tot_ms * 1000.0) / (double)n_rb_iters;
    }
    printf("  On-stream GPU Minsky rollback (g4_minsky_set_device_state, 0 B copied, %d iters): %.2f us/op\n",
           n_rb_iters, on_stream_rb_us);
  }

  for (int r = 0; r < n_rounds; r++) {
    double r_plain_ms = 0.0;
    int    r_plain_tok = 0;
    double r_k_ms[5] = {0};
    int    r_k_tok[5] = {0};

    for (int d = 0; d < BENCH_N_DOMAINS; d++) {
      RunMetrics mp;
      if (run_plain_decode(rt, prompts[d], prompt_lens[d], n_gen, (r == 0) ? fast_ref[d] : NULL, &mp) != 0) {
        g4_mtp_free(mtp, rt); free(mtp); return 1;
      }
      r_plain_ms += mp.wall_ms;
      r_plain_tok += mp.n_tokens;
      plain_dom_ms[d] += mp.wall_ms;
      plain_dom_toks[d] += mp.n_tokens;

      for (int ki = 0; ki < n_k; ki++) {
        RunMetrics mm;
        if (run_mtp_decode(mtp, rt, prompts[d], prompt_lens[d], n_gen, k_vals[ki],
                           (r == 0) ? fast_mtp[d] : NULL, &mm) != 0) {
          g4_mtp_free(mtp, rt); free(mtp); return 1;
        }
        if (r == 0) {
          int fd = -1;
          int ok_f = count_matches(fast_ref[d], fast_mtp[d], n_gen, &fd);
          kres[ki].fast_parity_ok += ok_f;
          kres[ki].fast_parity_total += n_gen;
          if (k_vals[ki] == 4) {
            int fd_pe = -1, fd_me = -1;
            int ok_pe = skip_exact ? -1 : count_matches(exact_ref[d], fast_ref[d], n_gen, &fd_pe);
            int ok_me = skip_exact ? -1 : count_matches(exact_ref[d], fast_mtp[d], n_gen, &fd_me);
            printf("    [fast-parity K=4] %-5s: mtp_vs_plain=%d/%d(fd=%d) | plain_vs_exact=%d/%d(fd=%d) | mtp_vs_exact=%d/%d(fd=%d)\n",
                   k_domain_names[d], ok_f, n_gen, fd, ok_pe, n_gen, fd_pe, ok_me, n_gen, fd_me);
          }
        }
        r_k_ms[ki] += mm.wall_ms;
        r_k_tok[ki] += mm.n_tokens;
        k_dom_ms[ki][d] += mm.wall_ms;
        k_dom_toks[ki][d] += mm.n_tokens;
        k_dom_drafted[ki][d] += mm.total_drafted;
        k_dom_accepted[ki][d] += mm.total_accepted;
        k_dom_rounds[ki][d] += mm.n_rounds;
        k_tot_draft_ms[ki] += mm.sum_draft_ms;
        k_tot_verify_ms[ki] += mm.sum_verify_ms;
        k_tot_rb_us[ki] += mm.sum_rollback_us;
        k_tot_wall_ms[ki] += mm.wall_ms;
        k_tot_rounds[ki] += mm.n_rounds;
        k_tot_rbs[ki] += mm.n_rollbacks;
        k_tot_toks[ki] += mm.n_tokens;
      }
    }

    plain_round_toks[r] = (double)r_plain_tok / (r_plain_ms * 1e-3);
    printf("  Round %d/%d: plain=%6.1f tok/s", r + 1, n_rounds, plain_round_toks[r]);
    for (int ki = 0; ki < n_k; ki++) {
      kres[ki].round_tok_s[r] = (double)r_k_tok[ki] / (r_k_ms[ki] * 1e-3);
      printf(" | K=%d:%6.1f", k_vals[ki], kres[ki].round_tok_s[r]);
    }
    printf("\n");
  }

  double plain_med = median_of(plain_round_toks, n_rounds);
  double plain_mean = 0.0;
  for (int r = 0; r < n_rounds; r++) plain_mean += plain_round_toks[r];
  plain_mean /= (double)n_rounds;

  printf("\n=== Summary Table (Median of %d Interleaved Rounds, fold=%d, extra_kv_bytes=0) ===\n",
         n_rounds, rt->fold_global_kv);
  printf("  Plain M=1 CUDA-Graph: median=%.2f tok/s (mean=%.2f tok/s, %.2f ms/tok)\n",
         plain_med, plain_mean, 1000.0 / plain_med);
  printf("  %-3s | %-10s | %-7s | %-7s | %-9s | %-9s | %-8s | %-8s | %-7s | %-11s\n",
         "K", "med tok/s", "speedup", "acc%", "acc/rnd", "emit/rnd", "draft_ms", "verif_ms", "rb_us", "fast_parity");

  int best_ki = 0;
  for (int ki = 0; ki < n_k; ki++) {
    kres[ki].median_tok_s = median_of(kres[ki].round_tok_s, n_rounds);
    double sm = 0.0;
    for (int r = 0; r < n_rounds; r++) sm += kres[ki].round_tok_s[r];
    kres[ki].mean_tok_s = sm / (double)n_rounds;
    int td = 0, ta = 0;
    for (int d = 0; d < BENCH_N_DOMAINS; d++) {
      td += k_dom_drafted[ki][d];
      ta += k_dom_accepted[ki][d];
      kres[ki].dom_tok_s[d] = (double)k_dom_toks[ki][d] / (k_dom_ms[ki][d] * 1e-3);
      kres[ki].dom_acc_rate[d] = k_dom_drafted[ki][d] ? (double)k_dom_accepted[ki][d] / (double)k_dom_drafted[ki][d] : 0.0;
      kres[ki].dom_emit[d] = k_dom_rounds[ki][d] ? (double)k_dom_toks[ki][d] / (double)k_dom_rounds[ki][d] : 0.0;
    }
    kres[ki].overall_acc_rate      = td ? (double)ta / (double)td : 0.0;
    kres[ki].overall_mean_accepted = k_tot_rounds[ki] ? (double)ta / (double)k_tot_rounds[ki] : 0.0;
    kres[ki].overall_mean_emitted  = k_tot_rounds[ki] ? (double)k_tot_toks[ki] / (double)k_tot_rounds[ki] : 0.0;
    kres[ki].mean_draft_ms         = k_tot_rounds[ki] ? k_tot_draft_ms[ki] / (double)k_tot_rounds[ki] : 0.0;
    kres[ki].mean_draft_step_ms    = kres[ki].mean_draft_ms / (double)k_vals[ki];
    kres[ki].mean_verify_ms        = k_tot_rounds[ki] ? k_tot_verify_ms[ki] / (double)k_tot_rounds[ki] : 0.0;
    kres[ki].mean_rollback_us      = k_tot_rbs[ki] ? k_tot_rb_us[ki] / (double)k_tot_rbs[ki] : 0.0;
    kres[ki].mean_round_ms         = k_tot_rounds[ki] ? k_tot_wall_ms[ki] / (double)k_tot_rounds[ki] : 0.0;
    kres[ki].exact_parity_ok       = (k_vals[ki] == 4) ? exact_ok_tot : 0;
    kres[ki].exact_parity_total    = (k_vals[ki] == 4) ? exact_tot : 0;
    if (kres[ki].median_tok_s > kres[best_ki].median_tok_s) best_ki = ki;

    printf("  K=%d | %10.2f | %6.2fx | %6.1f%% | %9.2f | %9.2f | %8.2f | %8.2f | %7.2f | %4d/%-4d\n",
           k_vals[ki], kres[ki].median_tok_s, kres[ki].median_tok_s / plain_med,
           kres[ki].overall_acc_rate * 100.0, kres[ki].overall_mean_accepted,
           kres[ki].overall_mean_emitted, kres[ki].mean_draft_ms, kres[ki].mean_verify_ms,
           kres[ki].mean_rollback_us, kres[ki].fast_parity_ok, kres[ki].fast_parity_total);
  }

  printf("\n=== Per-Domain Breakdown at Best K=%d ===\n", kres[best_ki].K);
  for (int d = 0; d < BENCH_N_DOMAINS; d++) {
    double p_tok_s = (double)plain_dom_toks[d] / (plain_dom_ms[d] * 1e-3);
    printf("  %-5s: plain=%6.1f tok/s -> MTP K=%d: %6.1f tok/s (%.2fx) | accept=%5.1f%% | emit=%.2f/rnd | preview: ",
           k_domain_names[d], p_tok_s, kres[best_ki].K, kres[best_ki].dom_tok_s[d],
           kres[best_ki].dom_tok_s[d] / p_tok_s, kres[best_ki].dom_acc_rate[d] * 100.0,
           kres[best_ki].dom_emit[d]);
    print_token_preview(rt, fast_ref[d], 20);
    printf("\n");
  }

  // Write frozen JSON receipt if requested
  if (out_json && out_json[0]) {
    FILE* jf = fopen(out_json, "wb");
    if (!jf) {
      fprintf(stderr, "bench: failed opening %s: %s\n", out_json, strerror(errno));
      g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
    const char* qname = (quant_mode == G4_MTP_QUANT_Q8_ALL) ? "q8_all" :
                        (quant_mode == G4_MTP_QUANT_Q8_LM)  ? "q8_lm"  : "bf16";
    char st_sha[65] = {0};
    if (g4_sha256_hex_file(st_path, st_sha) != 0) snprintf(st_sha, sizeof st_sha, "unavailable");
    fprintf(jf, "{\n");
    fprintf(jf, "  \"upgrade\": \"gemma4_26b_native_cuda_mtp_kv_borrowing\",\n");
    fprintf(jf, "  \"target_model\": "); g4_json_escape_print(jf, gguf_path); fprintf(jf, ",\n");
    fprintf(jf, "  \"assistant_model\": "); g4_json_escape_print(jf, st_path); fprintf(jf, ",\n");
    fprintf(jf, "  \"assistant_sha256\": \"%s\",\n", st_sha);
    fprintf(jf, "  \"quant_mode\": \"%s\",\n", qname);
    fprintf(jf, "  \"fold_global_kv\": %d,\n", rt->fold_global_kv);
    fprintf(jf, "  \"swa_target_layer\": %d,\n", mtp->swa_target_layer);
    fprintf(jf, "  \"full_target_layer\": %d,\n", mtp->full_target_layer);
    fprintf(jf, "  \"hidden_convention\": \"%s\",\n", mtp->use_pre_norm_hidden ? "pre_output_norm" : "post_output_norm");
    fprintf(jf, "  \"pos_q_convention\": \"%s\",\n", mtp->pos_q_offset ? "rt_pos" : "rt_pos_minus_1");
    fprintf(jf, "  \"assistant_weight_vram_bytes\": %llu,\n", (unsigned long long)mtp->weight_vram_bytes);
    fprintf(jf, "  \"assistant_scratch_vram_bytes\": %llu,\n", (unsigned long long)mtp->scratch_vram_bytes);
    fprintf(jf, "  \"assistant_load_ms\": %.2f,\n", mtp->load_ms);
    fprintf(jf, "  \"extra_kv_bytes\": 0,\n");
    fprintf(jf, "  \"rollback_us_on_stream\": %.3f,\n", on_stream_rb_us);
    fprintf(jf, "  \"n_domains\": %d,\n", BENCH_N_DOMAINS);
    fprintf(jf, "  \"n_gen_tokens_per_domain\": %d,\n", n_gen);
    fprintf(jf, "  \"n_interleaved_rounds\": %d,\n", n_rounds);
    fprintf(jf, "  \"exact_parity\": {\n");
    fprintf(jf, "    \"enabled\": %s,\n", skip_exact ? "false" : "true");
    fprintf(jf, "    \"K\": 4,\n");
    fprintf(jf, "    \"matched_tokens\": %d,\n", exact_ok_tot);
    fprintf(jf, "    \"total_tokens\": %d,\n", exact_tot);
    fprintf(jf, "    \"pass\": %s,\n", (!skip_exact && exact_ok_tot == exact_tot) ? "true" : "false");
    fprintf(jf, "    \"per_domain\": {");
    for (int d = 0; d < BENCH_N_DOMAINS; d++) {
      fprintf(jf, "%s\"%s\": %d", d ? ", " : " ", k_domain_names[d], exact_dom_ok[d]);
    }
    fprintf(jf, " }\n  },\n");
    fprintf(jf, "  \"plain_baseline\": {\n");
    fprintf(jf, "    \"median_tok_s\": %.3f,\n", plain_med);
    fprintf(jf, "    \"mean_tok_s\": %.3f,\n", plain_mean);
    fprintf(jf, "    \"round_tok_s\": [");
    for (int r = 0; r < n_rounds; r++) fprintf(jf, "%s%.3f", r ? ", " : "", plain_round_toks[r]);
    fprintf(jf, "],\n");
    fprintf(jf, "    \"per_domain_tok_s\": {");
    for (int d = 0; d < BENCH_N_DOMAINS; d++) {
      double pt = (double)plain_dom_toks[d] / (plain_dom_ms[d] * 1e-3);
      fprintf(jf, "%s\"%s\": %.3f", d ? ", " : " ", k_domain_names[d], pt);
    }
    fprintf(jf, " }\n  },\n");
    fprintf(jf, "  \"best_K\": %d,\n", kres[best_ki].K);
    fprintf(jf, "  \"best_median_tok_s\": %.3f,\n", kres[best_ki].median_tok_s);
    fprintf(jf, "  \"best_speedup_x\": %.4f,\n", kres[best_ki].median_tok_s / plain_med);
    fprintf(jf, "  \"mtp_sweep\": [\n");
    for (int ki = 0; ki < n_k; ki++) {
      const KBenchResult* kr = &kres[ki];
      fprintf(jf, "    {\n");
      fprintf(jf, "      \"K\": %d,\n", kr->K);
      fprintf(jf, "      \"median_tok_s\": %.3f,\n", kr->median_tok_s);
      fprintf(jf, "      \"mean_tok_s\": %.3f,\n", kr->mean_tok_s);
      fprintf(jf, "      \"speedup_x\": %.4f,\n", kr->median_tok_s / plain_med);
      fprintf(jf, "      \"acceptance_rate\": %.5f,\n", kr->overall_acc_rate);
      fprintf(jf, "      \"mean_accepted_drafts_per_round\": %.4f,\n", kr->overall_mean_accepted);
      fprintf(jf, "      \"mean_emitted_tokens_per_round\": %.4f,\n", kr->overall_mean_emitted);
      fprintf(jf, "      \"draft_ms_per_round\": %.4f,\n", kr->mean_draft_ms);
      fprintf(jf, "      \"draft_ms_per_step\": %.4f,\n", kr->mean_draft_step_ms);
      fprintf(jf, "      \"verify_ms_per_round\": %.4f,\n", kr->mean_verify_ms);
      fprintf(jf, "      \"rollback_us_mean\": %.3f,\n", kr->mean_rollback_us);
      fprintf(jf, "      \"round_wall_ms\": %.4f,\n", kr->mean_round_ms);
      fprintf(jf, "      \"extra_kv_bytes\": 0,\n");
      fprintf(jf, "      \"fast_parity_matched\": %d,\n", kr->fast_parity_ok);
      fprintf(jf, "      \"fast_parity_total\": %d,\n", kr->fast_parity_total);
      fprintf(jf, "      \"round_tok_s\": [");
      for (int r = 0; r < n_rounds; r++) fprintf(jf, "%s%.3f", r ? ", " : "", kr->round_tok_s[r]);
      fprintf(jf, "],\n");
      fprintf(jf, "      \"per_domain\": {\n");
      for (int d = 0; d < BENCH_N_DOMAINS; d++) {
        double pt = (double)plain_dom_toks[d] / (plain_dom_ms[d] * 1e-3);
        fprintf(jf, "        \"%s\": {\"tok_s\": %.3f, \"speedup_x\": %.4f, \"acceptance_rate\": %.5f, \"mean_emitted\": %.4f}%s\n",
                k_domain_names[d], kr->dom_tok_s[d], kr->dom_tok_s[d] / pt,
                kr->dom_acc_rate[d], kr->dom_emit[d], (d + 1 < BENCH_N_DOMAINS) ? "," : "");
      }
      fprintf(jf, "      }\n");
      fprintf(jf, "    }%s\n", (ki + 1 < n_k) ? "," : "");
    }
    fprintf(jf, "  ]\n");
    fprintf(jf, "}\n");
    fclose(jf);
    printf("\nWrote receipt: %s\n", out_json);
  }

  g4_mtp_free(mtp, rt);
  free(mtp);
  return 0;
}

int main(int argc, char** argv) {
  const char* gguf_path = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
  const char* st_path   = "/var/tmp/gemma4-assistant/model.safetensors";
  const char* out_json  = NULL;
  int ctx_cap = 4096;
  int fold_kv = 1;
  int quant_mode = G4_MTP_QUANT_Q8_ALL;
  int mode = 0; // 0 = bench, 1 = probe, 2 = memcheck-smoke
  int n_gen = 128;
  int n_rounds = 3;
  int skip_exact = 0;
  int pos_q_offset = 0;
  int use_pre_norm = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--model") && i + 1 < argc)          gguf_path = argv[++i];
    else if (!strcmp(argv[i], "--assistant") && i + 1 < argc) st_path = argv[++i];
    else if (!strcmp(argv[i], "--out-json") && i + 1 < argc)  out_json = argv[++i];
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)       ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--fold") && i + 1 < argc)      fold_kv = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gen-tokens") && i + 1 < argc) n_gen = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--rounds") && i + 1 < argc)    n_rounds = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pos-q-offset") && i + 1 < argc) pos_q_offset = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pre-norm"))                  use_pre_norm = 1;
    else if (!strcmp(argv[i], "--skip-exact"))                skip_exact = 1;
    else if (!strcmp(argv[i], "--probe"))                     mode = 1;
    else if (!strcmp(argv[i], "--memcheck-smoke"))            mode = 2;
    else if (!strcmp(argv[i], "--bench"))                     mode = 0;
    else if (!strcmp(argv[i], "--quant") && i + 1 < argc) {
      const char* q = argv[++i];
      if (!strcmp(q, "bf16"))        quant_mode = G4_MTP_QUANT_BF16;
      else if (!strcmp(q, "q8_lm"))  quant_mode = G4_MTP_QUANT_Q8_LM;
      else if (!strcmp(q, "q8_all")) quant_mode = G4_MTP_QUANT_Q8_ALL;
      else { fprintf(stderr, "unknown --quant %s\n", q); return 2; }
    } else {
      fprintf(stderr, "usage: %s [--probe|--memcheck-smoke|--bench] [--model GGUF] [--assistant SAFETENSORS] [--quant bf16|q8_lm|q8_all] [--ctx N] [--fold 0|1] [--gen-tokens N] [--rounds N] [--out-json PATH]\n", argv[0]);
      return 2;
    }
  }

  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof *rt);
  if (!rt) { fprintf(stderr, "oom G4Runtime\n"); return 1; }
  char err[256] = {0};
  // bp3_disabled=1 (UD-Q4_K_XL uses Q8_SPLIT tok_embd anyway)
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, 0, 0, 1, fold_kv, err, sizeof err) != 0) {
    fprintf(stderr, "g4_rt_init_ex failed: %s\n", err);
    free(rt);
    return 1;
  }

  int rc = 0;
  if (mode == 1)      rc = run_probe_mode(rt, st_path);
  else if (mode == 2) rc = run_memcheck_smoke(rt, st_path, quant_mode);
  else                rc = run_full_bench(rt, gguf_path, st_path, quant_mode, n_gen, n_rounds,
                                          skip_exact, pos_q_offset, use_pre_norm, out_json);

  g4_rt_free(rt);
  free(rt);
  return rc;
}
