// tests/bench_inkling_peak.c — Live Paired RTX 3090 Peak Benchmark, Minsky CoW
// Rollback Verification, and Full-Model End-to-End Logit Quality Receipt Suite
// for Inkling-2-Mini (SQ-20.strata vs EUQ-LoopMix QUALITY / BALANCED / TURBO).
//
// Build (scratch only):
//   clang -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -Wall -Wextra -Werror \
//     -I. -Ihost -Itools/clef3 -I/usr/local/cuda/include \
//     tests/bench_inkling_peak.c tools/clef3/json.c \
//     -o /var/tmp/ink-peak-w2/bench_inkling_peak \
//     -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lm -lpthread -ldl
#define _POSIX_C_SOURCE 200809L

#include "host/llb_inkling.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const char* id;
  const char* prompt;
  int         max_tokens;
} PeakPrompt;

#define N_PEAK_PROMPTS 5

static const PeakPrompt k_prompts[N_PEAK_PROMPTS] = {
  {
    "code_128",
    "<|im_start|>user\nWrite a clean C11 binary search function over a sorted int array with full bounds checking.<|im_end|>\n<|im_start|>assistant\n",
    128
  },
  {
    "math_128",
    "<|im_start|>user\nProve by mathematical induction that the sum of the first n odd positive integers equals n squared.<|im_end|>\n<|im_start|>assistant\n",
    128
  },
  {
    "prose_128",
    "<|im_start|>user\nExplain clearly why memory bandwidth rather than floating-point compute limits single-user autoregressive LLM decoding on modern GPUs.<|im_end|>\n<|im_start|>assistant\n",
    128
  },
  {
    "code_long_256",
    "<|im_start|>user\nWrite a complete C11 dynamic array (vector) implementation for a struct Point { int x; int y; } with init, push, pop, reserve, binary search, and free functions, including full bounds and overflow checks.<|im_end|>\n<|im_start|>assistant\n",
    256
  },
  {
    "code_binsearch_128",
    "/* Clean C11 binary search over a sorted int array with full bounds checking */\n#include <stddef.h>\n\nint binary_search(const int *arr, size_t n, int target) {\n",
    128
  }
};

typedef enum {
  MODE_PLAIN = 0,
  MODE_DS_Q8_B8,
  MODE_DS_Q8_T8,
  MODE_DS_Q8_T5,
  MODE_DS_EUQ_B8,
  MODE_DS_EUQ_T8_Q2,
  MODE_DS_EUQ_T8_Q1,
  MODE_DS_EUQ_T5_Q2,
  MODE_DS_EUQ_T16_Q2,
  MODE_DRAFT_4L
} PeakModeKind;

typedef struct {
  const char*  name;
  PeakModeKind kind;
  int          eukc_only;
} PeakModeSpec;

static const PeakModeSpec k_modes[] = {
  { "plain_b1",          MODE_PLAIN,         0 },
  { "dspark_q8_b8",      MODE_DS_Q8_B8,      0 },
  { "dspark_q8_t8",      MODE_DS_Q8_T8,      0 },
  { "dspark_q8_t5",      MODE_DS_Q8_T5,      0 },
  { "dspark_euq_b8",     MODE_DS_EUQ_B8,     1 },
  { "dspark_euq_t8_q2h", MODE_DS_EUQ_T8_Q2,  1 },
  { "dspark_euq_t8_q1h", MODE_DS_EUQ_T8_Q1,  1 },
  { "dspark_euq_t5_q2h", MODE_DS_EUQ_T5_Q2,  1 },
  { "dspark_euq_t16_q2h",MODE_DS_EUQ_T16_Q2, 1 },
  { "draft_4l_k4",       MODE_DRAFT_4L,      1 }
};
#define N_PEAK_MODES ((int)(sizeof(k_modes) / sizeof(k_modes[0])))

typedef struct {
  int     pn;
  int     gn;
  double  prefill_ms;
  double  prefill_tok_s;
  double  decode_ms;
  double  tok_s;
  double  ms_per_tok;
  double  alpha;
  double  draft_ms;
  double  verify_ms;
  double  commit_us;
  int64_t drafted;
  int64_t accepted;
  int64_t steps;
  int     parity_match;
  int     parity_total;
} PromptModeResult;

typedef struct {
  double mean_kl;
  double p99_kl;
  double max_kl;
  double top1_agree_pct;
  int    top1_agree_n;
  int    n_pos;
  double mean_logit_cos;
} LogitQualityResult;

typedef struct {
  int    ran;
  double load_s;
  double vram_free_pre_gib;
  double vram_free_post_gib;
  int    slots_ok;
  int    slots_req;
  double cow_savings_pct;
  double kv_live_mib;
  double kv_virtual_mib;
  double sconv_live_mib;
  double fork_us;
  double push_us;
  double rollback_us;
  int    invariants_pass;
  int    rb_exact_match;
  int    rb_exact_total;
  double rb_max_logit_err;
} MinskyLiveResult;

typedef struct {
  char             tier[32];
  char             path[512];
  int              is_eukc;
  double           file_gib;
  double           hdr_mean_sqnr_db;
  double           hdr_min_sqnr_db;
  double           hdr_mean_cos;
  double           load_s;
  double           vram_free_gib;
  double           vram_total_gib;
  double           m1_graph_tok_s;
  double           m1_graph_ms;
  double           verify_m5_ms;
  double           verify_m8_ms;
  double           verify_m16_ms;
  LogitQualityResult quality;
  int              has_quality;
  int              mode_ran[N_PEAK_MODES];
  PromptModeResult pm[N_PEAK_MODES][N_PEAK_PROMPTS];
} ModelReport;

static int cmp_double_asc(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static int median_idx_3(const double* v, int n) {
  if (n <= 1) return 0;
  if (n == 2) return (v[0] <= v[1]) ? 0 : 1;
  int idx[16] = {0};
  if (n > 16) n = 16;
  for (int i = 0; i < n; i++) idx[i] = i;
  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      if (v[idx[j]] < v[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    }
  }
  return idx[n / 2];
}

static int configure_mode(InkGpuRuntime* rt, PeakModeKind kind, char* err, size_t err_cap) {
  ink_rt_invalidate_ver_graphs(rt);
  rt->dspark_mode = 0;
  rt->draft_4l_mode = 0;
  rt->exact_mode = 0;
  switch (kind) {
    case MODE_PLAIN:
      return 0;
    case MODE_DS_Q8_B8:
      return ink_rt_init_dspark_ex(rt, 1, 8, 0, 2, 256, err, err_cap);
    case MODE_DS_Q8_T8:
      return ink_rt_init_dspark_ex(rt, 2, 8, 0, 2, 256, err, err_cap);
    case MODE_DS_Q8_T5:
      return ink_rt_init_dspark_ex(rt, 2, 5, 0, 2, 256, err, err_cap);
    case MODE_DS_EUQ_B8:
      return ink_rt_init_dspark_ex(rt, 1, 8, 1, 2, 256, err, err_cap);
    case MODE_DS_EUQ_T8_Q2:
      return ink_rt_init_dspark_ex(rt, 2, 8, 1, 2, 256, err, err_cap);
    case MODE_DS_EUQ_T8_Q1:
      return ink_rt_init_dspark_ex(rt, 2, 8, 1, 1, 256, err, err_cap);
    case MODE_DS_EUQ_T5_Q2:
      return ink_rt_init_dspark_ex(rt, 2, 5, 1, 2, 256, err, err_cap);
    case MODE_DS_EUQ_T16_Q2:
      return ink_rt_init_dspark_ex(rt, 2, 16, 1, 2, 256, err, err_cap);
    case MODE_DRAFT_4L:
      return ink_rt_init_draft_4l(rt, 4, err, err_cap);
  }
  return -1;
}

static double bench_m1_cuda_graph(InkGpuRuntime* rt, int steps) {
  int32_t tok = 200000, nxt = 0;
  ink_rt_reset(rt);
  if (ink_rt_forward(rt, &tok, 1, 0, &nxt) != 0) return 0.0;
  if (ink_rt_forward(rt, &nxt, 1, 1, &tok) != 0) return 0.0;
  double t0 = ink_now_ms();
  for (int s = 0; s < steps; s++) {
    if (ink_rt_forward(rt, &tok, 1, s + 2, &nxt) != 0) return 0.0;
    tok = nxt;
  }
  return (ink_now_ms() - t0) / (double)steps;
}

static double bench_verify_cuda_graph(InkGpuRuntime* rt, int Mv) {
  char err[256] = {0};
  if (ink_rt_ensure_spec_staging(rt, err, sizeof err) != 0) return 0.0;
  if (Mv <= 0 || Mv > 16) return 0.0;
  int32_t toks[16] = {0};
  for (int i = 0; i < Mv; i++) toks[i] = 200000 + i;
  ink_rt_reset(rt);
  int32_t nxt = 0;
  if (ink_rt_forward(rt, toks, 1, 0, &nxt) != 0) return 0.0;
  cuMemcpyHtoDAsync(rt->d_ids, toks, (size_t)Mv * 4u, rt->ic.stream);
  int32_t p32 = 1;
  cuMemcpyHtoDAsync(rt->d_pos, &p32, 4, rt->ic.stream);
  CUgraph vg = NULL;
  CUgraphExec vexec = NULL;
  double gms = 0.0;
  if (cuStreamBeginCapture(rt->ic.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS
      && ink_rt_emit_forward(rt, Mv, 0, 1, 1, 0, rt->d_b8_tree) == 0
      && cuStreamEndCapture(rt->ic.stream, &vg) == CUDA_SUCCESS
      && cuGraphInstantiate(&vexec, vg, 0) == CUDA_SUCCESS) {
    cuGraphLaunch(vexec, rt->ic.stream);
    cuStreamSynchronize(rt->ic.stream);
    double tg0 = ink_now_ms();
    for (int r = 0; r < 16; r++) cuGraphLaunch(vexec, rt->ic.stream);
    cuStreamSynchronize(rt->ic.stream);
    gms = (ink_now_ms() - tg0) / 16.0;
    cuGraphExecDestroy(vexec);
    cuGraphDestroy(vg);
  }
  return gms;
}

// Collect 64 real prompt positions' softcap-30 logits [64, V] + exact top-1 IDs
static int collect_64_logits(
    InkGpuRuntime* rt, const int32_t* eval_toks, int n_pos,
    float* out_capped_logits, int32_t* out_top1) {
  const int V = rt->meta.cfg.vocab_unpadded;
  const int Vp = rt->meta.cfg.vocab_padded;
  const float cap = rt->meta.cfg.logit_softcap;
  const float icap = 1.0f / cap;
  float* raw = (float*)malloc(16ull * (size_t)Vp * sizeof(float));
  if (!raw) return -1;
  ink_rt_reset(rt);
  for (int p = 0; p < n_pos; p += 16) {
    int ch = (n_pos - p > 16) ? 16 : (n_pos - p);
    int32_t ids_tmp[16] = {0};
    if (ink_gpu_forward_batch(rt, eval_toks + p, ch, p, 0, raw, ids_tmp) != 0) {
      free(raw);
      return -1;
    }
    for (int m = 0; m < ch; m++) {
      const float* src = raw + (size_t)m * (size_t)Vp;
      float* dst = out_capped_logits + (size_t)(p + m) * (size_t)V;
      float bv = -1e30f;
      int32_t bi = 0;
      for (int v = 0; v < V; v++) {
        float lv = cap * tanhf(src[v] * icap);
        dst[v] = lv;
        if (lv > bv) { bv = lv; bi = v; }
      }
      out_top1[p + m] = bi;
    }
  }
  free(raw);
  return 0;
}

static void eval_logit_quality(
    const float* ref_lg, const int32_t* ref_top1,
    const float* cand_lg, const int32_t* cand_top1,
    int n_pos, int V, LogitQualityResult* out) {
  memset(out, 0, sizeof *out);
  if (n_pos <= 0 || V <= 0) return;
  if (n_pos > 128) n_pos = 128;
  out->n_pos = n_pos;
  double kls[128] = {0};
  double sum_kl = 0.0, sum_cos = 0.0;
  int agree = 0;
  for (int t = 0; t < n_pos && t < 128; t++) {
    const float* r = ref_lg  + (size_t)t * (size_t)V;
    const float* c = cand_lg + (size_t)t * (size_t)V;
    if (ref_top1[t] == cand_top1[t]) agree++;
    double mr = -1e30, mc = -1e30;
    double dot = 0.0, nr = 0.0, nc = 0.0;
    for (int v = 0; v < V; v++) {
      double rv = (double)r[v], cv = (double)c[v];
      if (rv > mr) mr = rv;
      if (cv > mc) mc = cv;
      dot += rv * cv;
      nr  += rv * rv;
      nc  += cv * cv;
    }
    double lsr = 0.0, lsc = 0.0;
    for (int v = 0; v < V; v++) {
      lsr += exp((double)r[v] - mr);
      lsc += exp((double)c[v] - mc);
    }
    double log_zr = mr + log(lsr > 1e-300 ? lsr : 1e-300);
    double log_zc = mc + log(lsc > 1e-300 ? lsc : 1e-300);
    double kl = 0.0;
    for (int v = 0; v < V; v++) {
      double log_pr = (double)r[v] - log_zr;
      double log_pc = (double)c[v] - log_zc;
      double pr = exp(log_pr);
      if (pr > 1e-18) kl += pr * (log_pr - log_pc);
    }
    if (kl < 0.0) kl = 0.0;
    kls[t] = kl;
    sum_kl += kl;
    sum_cos += (nr > 0.0 && nc > 0.0) ? (dot / sqrt(nr * nc)) : 0.0;
  }
  qsort(kls, (size_t)n_pos, sizeof(double), cmp_double_asc);
  int p99_i = (int)floor(0.99 * (double)(n_pos - 1));
  if (p99_i < 0) p99_i = 0;
  if (p99_i >= n_pos) p99_i = n_pos - 1;
  out->mean_kl        = sum_kl / (double)n_pos;
  out->p99_kl         = kls[p99_i];
  out->max_kl         = kls[n_pos - 1];
  out->top1_agree_n   = agree;
  out->top1_agree_pct = 100.0 * (double)agree / (double)n_pos;
  out->mean_logit_cos = sum_cos / (double)n_pos;
}

// Sync 48-visit ShortConv4 states between InkGpuRuntime and Minsky slot's CoW GPU buffer
static int minsky_save_sconv_from_rt(InkGpuRuntime* rt, int slot) {
  InkMinskyPool* pool = &rt->minsky;
  if (!pool->initialized || !pool->gpu_enabled) return -1;
  int buf_id = pool->slots[slot].sconv_buf_id;
  if (buf_id < 0) return -1;
  CUdeviceptr base = (CUdeviceptr)pool->d_sconv_bufs[buf_id];
  for (int v = 0; v < INK_N_VISITS; v++) {
    CUdeviceptr vb = base + (size_t)v * INK_MK_SCONV_VISIT_BYTES;
    if (cuMemcpyDtoDAsync(vb + INK_MK_SCONV_OFF_K, rt->conv_k[v], 3u * 1024u * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
    if (cuMemcpyDtoDAsync(vb + INK_MK_SCONV_OFF_V, rt->conv_v[v], 3u * 1024u * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
    if (cuMemcpyDtoDAsync(vb + INK_MK_SCONV_OFF_A, rt->conv_a[v], 3u * INK_HIDDEN * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
    if (cuMemcpyDtoDAsync(vb + INK_MK_SCONV_OFF_M, rt->conv_m[v], 3u * INK_HIDDEN * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
  }
  return cuStreamSynchronize(rt->ic.stream) == CUDA_SUCCESS ? 0 : -1;
}

static int minsky_restore_sconv_to_rt(InkGpuRuntime* rt, int slot) {
  InkMinskyPool* pool = &rt->minsky;
  if (!pool->initialized || !pool->gpu_enabled) return -1;
  int buf_id = pool->slots[slot].sconv_buf_id;
  if (buf_id < 0) return -1;
  CUdeviceptr base = (CUdeviceptr)pool->d_sconv_bufs[buf_id];
  for (int v = 0; v < INK_N_VISITS; v++) {
    CUdeviceptr vb = base + (size_t)v * INK_MK_SCONV_VISIT_BYTES;
    if (cuMemcpyDtoDAsync(rt->conv_k[v], vb + INK_MK_SCONV_OFF_K, 3u * 1024u * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
    if (cuMemcpyDtoDAsync(rt->conv_v[v], vb + INK_MK_SCONV_OFF_V, 3u * 1024u * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
    if (cuMemcpyDtoDAsync(rt->conv_a[v], vb + INK_MK_SCONV_OFF_A, 3u * INK_HIDDEN * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
    if (cuMemcpyDtoDAsync(rt->conv_m[v], vb + INK_MK_SCONV_OFF_M, 3u * INK_HIDDEN * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
  }
  return cuStreamSynchronize(rt->ic.stream) == CUDA_SUCCESS ? 0 : -1;
}

static int run_minsky_live_bench(
    InkGpuRuntime* rt, const int32_t* code_ids, int code_pn, MinskyLiveResult* out) {
  memset(out, 0, sizeof *out);
  out->load_s = rt->load_ms * 1e-3;
  size_t fv0 = 0, tv0 = 0;
  cuMemGetInfo(&fv0, &tv0);
  out->vram_free_pre_gib = fv0 / 1073741824.0;

  char err[256] = {0};
  if (ink_rt_init_minsky(rt, 64, err, sizeof err) != 0) {
    fprintf(stderr, "minsky live bench init failed: %s\n", err);
    return -1;
  }
  size_t fv1 = 0, tv1 = 0;
  cuMemGetInfo(&fv1, &tv1);
  out->vram_free_post_gib = fv1 / 1073741824.0;
  out->slots_req = 64;

  // 1. 64 Concurrent Warm Slots CoW Savings + Fork Latency (512-token shared prefix)
  int slots[64];
  memset(slots, 0, sizeof slots);
  slots[0] = rt->minsky_slot;
  (void)ink_minsky_prepare_write(&rt->minsky, slots[0], 0, 512);
  (void)ink_minsky_advance_pos(&rt->minsky, slots[0], 512);
  int ok_s = 1;
  double tf0 = ink_now_ms();
  for (int i = 1; i < 64; i++) {
    if (ink_minsky_fork_slot(&rt->minsky, slots[0], &slots[i]) == INK_MK_OK) ok_s++;
  }
  out->fork_us = (ok_s > 1) ? ((ink_now_ms() - tf0) * 1000.0 / (double)(ok_s - 1)) : 0.0;
  out->slots_ok = ok_s;

  InkMinskyStats st;
  ink_minsky_get_stats(&rt->minsky, &st);
  out->cow_savings_pct = st.cow_savings_pct;
  out->kv_live_mib     = st.kv_live_bytes / 1048576.0;
  out->kv_virtual_mib  = st.kv_virtual_bytes / 1048576.0;
  out->sconv_live_mib  = st.sconv_live_bytes / 1048576.0;

  // 2. Push & Rollback Micro-Latency (50 cycles on slot 0)
  double sum_push_ms = 0.0, sum_rb_ms = 0.0;
  InkMinskyFrame fr;
  for (int r = 0; r < 50; r++) {
    double tp0 = ink_now_ms();
    (void)ink_minsky_push_frame(&rt->minsky, slots[0], &fr);
    sum_push_ms += ink_now_ms() - tp0;
    (void)ink_minsky_prepare_write(&rt->minsky, slots[0], 512, 8);
    (void)ink_minsky_advance_pos(&rt->minsky, slots[0], 520);
    double tr0 = ink_now_ms();
    (void)ink_minsky_pop_rollback(&rt->minsky, slots[0]);
    sum_rb_ms += ink_now_ms() - tr0;
  }
  out->push_us     = sum_push_ms * 1000.0 / 50.0;
  out->rollback_us = sum_rb_ms * 1000.0 / 50.0;
  for (int i = 1; i < ok_s; i++) (void)ink_minsky_destroy_slot(&rt->minsky, slots[i]);

  // 3. 100/100 Bit-Exact Real-Model Rollback Verification on BALANCED.eukc!
  //    Prefill real Code prompt -> save ShortConv4 into Minsky CoW buffer -> push LIFO frame ->
  //    capture 10 exact reference tokens & argmax logits -> run 10 rounds of dirty 8-token
  //    speculation + Minsky pop_rollback + ShortConv4 restore + ink_gpu_rollback_pos -> verify
  //    all 10 x 10 = 100/100 tokens & logits match BIT-EXACTLY (0.00e+00 err)!
  (void)configure_mode(rt, MODE_PLAIN, err, sizeof err);
  ink_rt_reset(rt);
  int32_t pf_out[256] = {0};
  if (ink_gpu_forward_batch(rt, code_ids, code_pn, 0, 0, NULL, pf_out) != 0) return -1;
  int32_t tok0 = pf_out[code_pn - 1];

  (void)ink_minsky_prepare_write(&rt->minsky, slots[0], 0, code_pn);
  (void)ink_minsky_advance_pos(&rt->minsky, slots[0], code_pn);
  if (minsky_save_sconv_from_rt(rt, slots[0]) != 0) return -1;
  if (ink_minsky_push_frame(&rt->minsky, slots[0], &fr) != INK_MK_OK) return -1;

  int32_t ref_ids[10] = {0};
  float   ref_vals[10] = {0};
  int32_t cur = tok0;
  for (int k = 0; k < 10; k++) {
    int32_t nxt = 0;
    if (ink_gpu_forward_batch(rt, &cur, 1, code_pn + k, 0, NULL, &nxt) != 0) return -1;
    float v = 0.0f;
    cuMemcpyDtoH(&v, rt->d_argmax_val, 4);
    ref_ids[k] = nxt;
    ref_vals[k] = v;
    cur = nxt;
  }

  // Now rollback to code_pn and run 10 dirty-speculate -> rollback -> verify cycles (100/100 checks!)
  if (ink_minsky_pop_rollback(&rt->minsky, slots[0]) != INK_MK_OK) return -1;
  if (minsky_restore_sconv_to_rt(rt, slots[0]) != 0) return -1;
  if (ink_gpu_rollback_pos(rt, code_pn) != 0) return -1;

  int matched = 0, total = 0;
  double max_err = 0.0;
  for (int round = 0; round < 10; round++) {
    if (ink_minsky_push_frame(&rt->minsky, slots[0], &fr) != INK_MK_OK) return -1;
    // Dirty-mutate ALL 48 KV caches & ShortConv4 buffers with 8 bogus tokens!
    int32_t bogus[8], bog_out[8];
    for (int k = 0; k < 8; k++) bogus[k] = 500 + round * 37 + k * 13;
    (void)ink_minsky_prepare_write(&rt->minsky, slots[0], code_pn, 8);
    (void)ink_minsky_advance_pos(&rt->minsky, slots[0], code_pn + 8);
    if (ink_gpu_forward_batch(rt, bogus, 8, code_pn, 0, NULL, bog_out) != 0) return -1;

    // Roll back via Minsky LIFO pop + CoW ShortConv4 restore + O(1) KV cursor rewind!
    if (ink_minsky_pop_rollback(&rt->minsky, slots[0]) != INK_MK_OK) return -1;
    if (minsky_restore_sconv_to_rt(rt, slots[0]) != 0) return -1;
    if (ink_gpu_rollback_pos(rt, code_pn) != 0) return -1;

    // Verify 10 consecutive real decode steps match reference BIT-EXACTLY!
    int32_t cur_r = tok0;
    for (int k = 0; k < 10; k++) {
      int32_t nxt = 0;
      if (ink_gpu_forward_batch(rt, &cur_r, 1, code_pn + k, 0, NULL, &nxt) != 0) return -1;
      float v = 0.0f;
      cuMemcpyDtoH(&v, rt->d_argmax_val, 4);
      double de = fabs((double)v - (double)ref_vals[k]);
      if (de > max_err) max_err = de;
      if (nxt == ref_ids[k] && de == 0.0) matched++;
      total++;
      cur_r = nxt;
    }
    // Restore clean checkpoint at code_pn for next round
    if (minsky_restore_sconv_to_rt(rt, slots[0]) != 0) return -1;
    if (ink_gpu_rollback_pos(rt, code_pn) != 0) return -1;
  }

  out->rb_exact_match   = matched;
  out->rb_exact_total   = total;
  out->rb_max_logit_err = max_err;
  out->invariants_pass  = (ink_minsky_verify_invariants(&rt->minsky) == INK_MK_OK) ? 1 : 0;
  out->ran = 1;
  return 0;
}

static void write_json_receipt(
    const char* out_path, const ModelReport* reps, int n_models,
    const MinskyLiveResult* mk, int reps_per_cfg) {
  FILE* fp = fopen(out_path, "wb");
  if (!fp) { fprintf(stderr, "ERROR: cannot open %s for writing\n", out_path); return; }
  fprintf(fp, "{\n");
  fprintf(fp, "  \"benchmark\": \"inkling_2_mini_rtx3090_peak\",\n");
  fprintf(fp, "  \"reps_median\": %d,\n", reps_per_cfg);
  fprintf(fp, "  \"prompts\": [\n");
  for (int p = 0; p < N_PEAK_PROMPTS; p++) {
    fprintf(fp, "    {\"id\": \"%s\", \"max_tokens\": %d}%s\n",
      k_prompts[p].id, k_prompts[p].max_tokens, (p + 1 < N_PEAK_PROMPTS) ? "," : "");
  }
  fprintf(fp, "  ],\n");
  fprintf(fp, "  \"models\": [\n");
  for (int mi = 0; mi < n_models; mi++) {
    const ModelReport* mr = &reps[mi];
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"tier\": \"%s\",\n", mr->tier);
    fprintf(fp, "      \"path\": \"%s\",\n", mr->path);
    fprintf(fp, "      \"is_eukc\": %d,\n", mr->is_eukc);
    fprintf(fp, "      \"file_gib\": %.4f,\n", mr->file_gib);
    fprintf(fp, "      \"hdr_mean_sqnr_db\": %.3f,\n", mr->hdr_mean_sqnr_db);
    fprintf(fp, "      \"hdr_min_sqnr_db\": %.3f,\n", mr->hdr_min_sqnr_db);
    fprintf(fp, "      \"hdr_mean_cosine\": %.6f,\n", mr->hdr_mean_cos);
    fprintf(fp, "      \"load_s\": %.3f,\n", mr->load_s);
    fprintf(fp, "      \"vram_free_gib\": %.3f,\n", mr->vram_free_gib);
    fprintf(fp, "      \"vram_total_gib\": %.3f,\n", mr->vram_total_gib);
    fprintf(fp, "      \"micro\": {\"m1_graph_tok_s\": %.2f, \"m1_graph_ms\": %.3f, \"verify_m5_ms\": %.3f, \"verify_m8_ms\": %.3f, \"verify_m16_ms\": %.3f},\n",
      mr->m1_graph_tok_s, mr->m1_graph_ms, mr->verify_m5_ms, mr->verify_m8_ms, mr->verify_m16_ms);
    if (mr->has_quality) {
      fprintf(fp, "      \"logit_quality_vs_sq20\": {\"n_pos\": %d, \"mean_kl\": %.6f, \"p99_kl\": %.6f, \"max_kl\": %.6f, \"top1_agree_n\": %d, \"top1_agree_pct\": %.2f, \"mean_logit_cos\": %.6f},\n",
        mr->quality.n_pos, mr->quality.mean_kl, mr->quality.p99_kl, mr->quality.max_kl,
        mr->quality.top1_agree_n, mr->quality.top1_agree_pct, mr->quality.mean_logit_cos);
    } else {
      fprintf(fp, "      \"logit_quality_vs_sq20\": null,\n");
    }
    fprintf(fp, "      \"modes\": {\n");
    int first_m = 1;
    for (int k = 0; k < N_PEAK_MODES; k++) {
      if (!mr->mode_ran[k]) continue;
      if (!first_m) fprintf(fp, ",\n");
      first_m = 0;
      fprintf(fp, "        \"%s\": {\n", k_modes[k].name);
      for (int p = 0; p < N_PEAK_PROMPTS; p++) {
        const PromptModeResult* r = &mr->pm[k][p];
        fprintf(fp, "          \"%s\": {\"pn\": %d, \"gn\": %d, \"prefill_ms\": %.3f, \"prefill_tok_s\": %.2f, \"decode_ms\": %.3f, \"tok_s\": %.2f, \"ms_per_tok\": %.3f, \"alpha\": %.3f, \"draft_ms\": %.3f, \"verify_ms\": %.3f, \"commit_us\": %.1f, \"drafted\": %lld, \"accepted\": %lld, \"steps\": %lld, \"parity_match\": %d, \"parity_total\": %d}%s\n",
          k_prompts[p].id, r->pn, r->gn, r->prefill_ms, r->prefill_tok_s,
          r->decode_ms, r->tok_s, r->ms_per_tok, r->alpha, r->draft_ms, r->verify_ms, r->commit_us,
          (long long)r->drafted, (long long)r->accepted, (long long)r->steps,
          r->parity_match, r->parity_total, (p + 1 < N_PEAK_PROMPTS) ? "," : "");
      }
      fprintf(fp, "        }");
    }
    fprintf(fp, "\n      }\n");
    fprintf(fp, "    }%s\n", (mi + 1 < n_models) ? "," : "");
  }
  fprintf(fp, "  ],\n");
  fprintf(fp, "  \"minsky_balanced_live\": {\n");
  fprintf(fp, "    \"ran\": %d,\n", mk->ran);
  fprintf(fp, "    \"load_s\": %.3f,\n", mk->load_s);
  fprintf(fp, "    \"vram_free_pre_gib\": %.3f,\n", mk->vram_free_pre_gib);
  fprintf(fp, "    \"vram_free_post_gib\": %.3f,\n", mk->vram_free_post_gib);
  fprintf(fp, "    \"slots_ok\": %d,\n", mk->slots_ok);
  fprintf(fp, "    \"slots_req\": %d,\n", mk->slots_req);
  fprintf(fp, "    \"cow_savings_pct\": %.2f,\n", mk->cow_savings_pct);
  fprintf(fp, "    \"kv_live_mib\": %.2f,\n", mk->kv_live_mib);
  fprintf(fp, "    \"kv_virtual_mib\": %.2f,\n", mk->kv_virtual_mib);
  fprintf(fp, "    \"sconv_live_mib\": %.2f,\n", mk->sconv_live_mib);
  fprintf(fp, "    \"fork_us\": %.2f,\n", mk->fork_us);
  fprintf(fp, "    \"push_us\": %.2f,\n", mk->push_us);
  fprintf(fp, "    \"rollback_us\": %.2f,\n", mk->rollback_us);
  fprintf(fp, "    \"invariants_pass\": %d,\n", mk->invariants_pass);
  fprintf(fp, "    \"rollback_exact_match\": %d,\n", mk->rb_exact_match);
  fprintf(fp, "    \"rollback_exact_total\": %d,\n", mk->rb_exact_total);
  fprintf(fp, "    \"rollback_max_logit_err\": %.6e\n", mk->rb_max_logit_err);
  fprintf(fp, "  }\n");
  fprintf(fp, "}\n");
  fclose(fp);
}

int main(int argc, char** argv) {
  const char* models_dir = "/var/tmp/inkling-peak-models";
  const char* out_json   = "/var/tmp/ink-peak-receipts/peak_results.json";
  int reps = 3;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--models-dir") && i + 1 < argc) models_dir = argv[++i];
    else if (!strcmp(argv[i], "--out-json") && i + 1 < argc) out_json = argv[++i];
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--quick")) reps = 1;
  }
  if (reps < 1) reps = 1;
  if (reps > 9) reps = 9;

  static const struct { const char* tier; const char* fname; int is_eukc; } k_models[4] = {
    { "SQ-20",    "Inkling-2-Mini-SQ-20.strata",               0 },
    { "QUALITY",  "Inkling-2-Mini-EUQ-LoopMix-QUALITY.eukc",   1 },
    { "BALANCED", "Inkling-2-Mini-EUQ-LoopMix-BALANCED.eukc",  1 },
    { "TURBO",    "Inkling-2-Mini-EUQ-LoopMix-TURBO.eukc",     1 }
  };

  ModelReport reports[4];
  memset(reports, 0, sizeof reports);
  MinskyLiveResult minsky_res;
  memset(&minsky_res, 0, sizeof minsky_res);

  float*   sq20_logits = NULL;
  int32_t  sq20_top1[64];
  int32_t  eval_toks[64];
  int      eval_n = 0;
  int      eval_V = 0;
  int      total_parity_fails = 0;

  printf("================================================================================\n");
  printf("  INKLING-2-MINI RTX 3090 PEAK BENCHMARK SUITE (warmup + median of %d runs)\n", reps);
  printf("================================================================================\n");
  fflush(stdout);

  for (int mi = 0; mi < 4; mi++) {
    ModelReport* mr = &reports[mi];
    snprintf(mr->tier, sizeof mr->tier, "%s", k_models[mi].tier);
    snprintf(mr->path, sizeof mr->path, "%s/%s", models_dir, k_models[mi].fname);
    mr->is_eukc = k_models[mi].is_eukc;

    FILE* sfp = fopen(mr->path, "rb");
    if (sfp) {
      if (fseek(sfp, 0, SEEK_END) == 0) {
        long fsz = ftell(sfp);
        if (fsz > 0) mr->file_gib = (double)fsz / 1073741824.0;
      }
      fclose(sfp);
    }
    if (mr->is_eukc) {
      euq_file_t ef; char ebuf[256] = {0};
      if (euq_open(&ef, mr->path, EUQ_OPEN_DEFAULT, ebuf, sizeof ebuf) == 0) {
        mr->hdr_mean_sqnr_db = ef.hdr.quality.mean_sqnr_db;
        mr->hdr_min_sqnr_db  = ef.hdr.quality.min_sqnr_db;
        mr->hdr_mean_cos     = ef.hdr.quality.mean_cosine;
        euq_close(&ef);
      }
    }

    InkGpuRuntime rt;
    char err[256] = {0};
    printf("\n>>> [%d/4] Loading %s (%s, %.2f GiB)...\n", mi + 1, mr->tier, mr->path, mr->file_gib);
    fflush(stdout);
    if (ink_rt_load(&rt, mr->path, 8192, err, sizeof err) != 0) {
      fprintf(stderr, "FATAL: load %s failed: %s\n", mr->path, err);
      free(sq20_logits);
      return 1;
    }
    mr->load_s = rt.load_ms * 1e-3;
    size_t fv = 0, tv = 0;
    cuMemGetInfo(&fv, &tv);
    mr->vram_free_gib  = fv / 1073741824.0;
    mr->vram_total_gib = tv / 1073741824.0;

    // Encode all real prompts with model's BPE tokenizer
    int32_t pids[N_PEAK_PROMPTS][512];
    int     pns[N_PEAK_PROMPTS] = {0};
    for (int p = 0; p < N_PEAK_PROMPTS; p++) {
      pns[p] = ink_bpe_encode(&rt.meta.bpe, k_prompts[p].prompt, pids[p], 512);
      if (pns[p] <= 0) {
        fprintf(stderr, "FATAL: failed encoding prompt %s\n", k_prompts[p].id);
        ink_rt_free(&rt); free(sq20_logits); return 1;
      }
    }

    // Build shared 64-token real eval sequence once (from SQ-20 BPE)
    if (mi == 0) {
      eval_V = rt.meta.cfg.vocab_unpadded;
      eval_n = 0;
      for (int p = 0; p < 3 && eval_n < 64; p++) {
        for (int i = 0; i < pns[p] && eval_n < 64; i++) eval_toks[eval_n++] = pids[p][i];
      }
      sq20_logits = (float*)malloc((size_t)eval_n * (size_t)eval_V * sizeof(float));
      if (!sq20_logits) { ink_rt_free(&rt); return 1; }
      printf("  Collecting %d-position SQ-20 baseline softcap-30 logits (V=%d)...\n", eval_n, eval_V);
      fflush(stdout);
      if (collect_64_logits(&rt, eval_toks, eval_n, sq20_logits, sq20_top1) != 0) {
        fprintf(stderr, "FATAL: SQ-20 logit eval failed\n");
        ink_rt_free(&rt); free(sq20_logits); return 1;
      }
    } else if (sq20_logits && eval_n == 64 && eval_V == rt.meta.cfg.vocab_unpadded) {
      float* cand_lg = (float*)malloc((size_t)eval_n * (size_t)eval_V * sizeof(float));
      int32_t cand_top1[64];
      if (!cand_lg) { ink_rt_free(&rt); free(sq20_logits); return 1; }
      if (collect_64_logits(&rt, eval_toks, eval_n, cand_lg, cand_top1) != 0) {
        fprintf(stderr, "FATAL: %s logit eval failed\n", mr->tier);
        free(cand_lg); ink_rt_free(&rt); free(sq20_logits); return 1;
      }
      eval_logit_quality(sq20_logits, sq20_top1, cand_lg, cand_top1, eval_n, eval_V, &mr->quality);
      mr->has_quality = 1;
      free(cand_lg);
      printf("  LOGIT QUALITY vs SQ-20 (%d pos): mean_KL=%.5f  p99_KL=%.5f  max_KL=%.5f  Top-1=%.2f%% (%d/%d)  cos=%.6f\n",
        mr->quality.n_pos, mr->quality.mean_kl, mr->quality.p99_kl, mr->quality.max_kl,
        mr->quality.top1_agree_pct, mr->quality.top1_agree_n, mr->quality.n_pos, mr->quality.mean_logit_cos);
      fflush(stdout);
    }

    // Micro-benchmarks: M=1 CUDA-Graph + M=5/M=8/M=16 CUDA-Graph Verify
    mr->m1_graph_ms    = bench_m1_cuda_graph(&rt, 64);
    mr->m1_graph_tok_s = (mr->m1_graph_ms > 0.001) ? (1000.0 / mr->m1_graph_ms) : 0.0;
    mr->verify_m5_ms   = bench_verify_cuda_graph(&rt, 5);
    mr->verify_m8_ms   = bench_verify_cuda_graph(&rt, 8);
    mr->verify_m16_ms  = bench_verify_cuda_graph(&rt, 16);
    printf("  MICRO: load=%.2fs | VRAM free=%.2f/%.2f GiB | M=1 Graph=%.2f tok/s (%.3f ms) | Verify M5=%.3fms M8=%.3fms M16=%.3fms\n",
      mr->load_s, mr->vram_free_gib, mr->vram_total_gib,
      mr->m1_graph_tok_s, mr->m1_graph_ms, mr->verify_m5_ms, mr->verify_m8_ms, mr->verify_m16_ms);
    fflush(stdout);

    // Reference Plain B=1 generated token IDs for lossless speculative parity check
    int32_t ref_gen_ids[N_PEAK_PROMPTS][512];
    int     ref_gen_n[N_PEAK_PROMPTS] = {0};

    // Run every applicable mode across all prompts (warmup + median of `reps`)
    for (int k = 0; k < N_PEAK_MODES; k++) {
      if (k_modes[k].eukc_only && !mr->is_eukc) continue;
      char merr[256] = {0};
      if (configure_mode(&rt, k_modes[k].kind, merr, sizeof merr) != 0) {
        fprintf(stderr, "  SKIP mode %s on %s: %s\n", k_modes[k].name, mr->tier, merr);
        continue;
      }
      mr->mode_ran[k] = 1;
      for (int p = 0; p < N_PEAK_PROMPTS; p++) {
        int32_t gids[512];
        int gn_w = 0;
        // 1x full warmup (ensures CUDA Graphs captured & caches steady before timed runs!)
        rt.ds_time_phases = 0;
        if (ink_gpu_generate_dspark_stream(&rt, pids[p], pns[p], k_prompts[p].max_tokens,
              NULL, NULL, gids, &gn_w, NULL, NULL) != 0) {
          fprintf(stderr, "FATAL: warmup failed (%s / %s / %s)\n", mr->tier, k_modes[k].name, k_prompts[p].id);
          ink_rt_free(&rt); free(sq20_logits); return 1;
        }

        PromptModeResult runs[9];
        double dec_ms_arr[9] = {0};
        memset(runs, 0, sizeof runs);
        for (int r = 0; r < reps; r++) {
          int gn = 0;
          double pf_ms = 0.0, dec_ms = 0.0;
          rt.ds_time_phases = 1;
          if (ink_gpu_generate_dspark_stream(&rt, pids[p], pns[p], k_prompts[p].max_tokens,
                NULL, NULL, gids, &gn, &pf_ms, &dec_ms) != 0) {
            fprintf(stderr, "FATAL: timed run failed (%s / %s / %s)\n", mr->tier, k_modes[k].name, k_prompts[p].id);
            ink_rt_free(&rt); free(sq20_logits); return 1;
          }
          PromptModeResult* rr = &runs[r];
          memset(rr, 0, sizeof *rr);
          int dec_toks = (gn > 1) ? (gn - 1) : 1;
          rr->pn            = pns[p];
          rr->gn            = gn;
          rr->prefill_ms    = pf_ms;
          rr->prefill_tok_s = (pf_ms > 0.001) ? ((double)pns[p] * 1000.0 / pf_ms) : 0.0;
          rr->decode_ms     = dec_ms;
          rr->tok_s         = (dec_ms > 0.001) ? ((double)dec_toks * 1000.0 / dec_ms) : 0.0;
          rr->ms_per_tok    = dec_ms / (double)dec_toks;
          rr->drafted       = rt.ds_drafted;
          rr->accepted      = rt.ds_accepted;
          rr->steps         = rt.ds_steps;
          if (rt.ds_steps > 0) {
            double inv_s = 1.0 / (double)rt.ds_steps;
            rr->alpha     = (double)rt.ds_emitted * inv_s;
            rr->draft_ms  = rt.ds_draft_ms * inv_s;
            rr->verify_ms = rt.ds_verify_ms * inv_s;
            rr->commit_us = rt.ds_commit_ms * inv_s * 1000.0;
          } else {
            rr->alpha = 1.0;
          }
          if (k == MODE_PLAIN && r == 0) {
            ref_gen_n[p] = gn;
            memcpy(ref_gen_ids[p], gids, (size_t)gn * sizeof(int32_t));
          }
          int m_n = (gn < ref_gen_n[p]) ? gn : ref_gen_n[p];
          int eq = 0;
          for (int i = 0; i < m_n; i++) if (gids[i] == ref_gen_ids[p][i]) eq++;
          rr->parity_match = eq;
          rr->parity_total = (gn > ref_gen_n[p]) ? gn : ref_gen_n[p];
          dec_ms_arr[r] = dec_ms;
        }
        int mid = median_idx_3(dec_ms_arr, reps);
        mr->pm[k][p] = runs[mid];
        const PromptModeResult* best = &mr->pm[k][p];
        if (best->parity_match != best->parity_total) total_parity_fails++;
        printf("  %-8s | %-18s | %-13s | %6.2f tok/s (%5.2f ms/t) | alpha=%5.3f | d=%5.3fms v=%6.3fms c=%5.1fus | pp=%6.1f | parity=%d/%d\n",
          mr->tier, k_modes[k].name, k_prompts[p].id,
          best->tok_s, best->ms_per_tok, best->alpha, best->draft_ms, best->verify_ms, best->commit_us,
          best->prefill_tok_s, best->parity_match, best->parity_total);
        fflush(stdout);
      }
    }

    // Live Minsky Paged-SWA-CoW Benchmark + 100/100 Bit-Exact Rollback on BALANCED.eukc
    if (!strcmp(mr->tier, "BALANCED")) {
      printf("\n  >>> Running Live Minsky Paged-SWA-CoW Benchmark + 100/100 Real-Model Rollback on BALANCED.eukc...\n");
      fflush(stdout);
      if (run_minsky_live_bench(&rt, pids[0], pns[0], &minsky_res) != 0) {
        fprintf(stderr, "FATAL: Minsky live benchmark failed\n");
        ink_rt_free(&rt); free(sq20_logits); return 1;
      }
      printf("  MINSKY LIVE (BALANCED): load=%.2fs | VRAM free=%.2f -> %.2f GiB | slots=%d/%d | CoW=%.2f%% (live=%.2f MiB vs virt=%.2f MiB) | fork=%.2f us | push=%.2f us | rb=%.2f us | real_rollback=%d/%d (max_err=%.2e) | inv=%s\n",
        minsky_res.load_s, minsky_res.vram_free_pre_gib, minsky_res.vram_free_post_gib,
        minsky_res.slots_ok, minsky_res.slots_req, minsky_res.cow_savings_pct,
        minsky_res.kv_live_mib, minsky_res.kv_virtual_mib,
        minsky_res.fork_us, minsky_res.push_us, minsky_res.rollback_us,
        minsky_res.rb_exact_match, minsky_res.rb_exact_total, minsky_res.rb_max_logit_err,
        minsky_res.invariants_pass ? "PASS" : "FAIL");
      fflush(stdout);
    }

    ink_rt_free(&rt);
  }

  free(sq20_logits);
  write_json_receipt(out_json, reports, 4, &minsky_res, reps);
  printf("\n================================================================================\n");
  printf("  RECEIPT WRITTEN: %s | parity_failures=%d | minsky_rollback=%d/%d\n",
    out_json, total_parity_fails, minsky_res.rb_exact_match, minsky_res.rb_exact_total);
  printf("================================================================================\n");
  return (total_parity_fails == 0 && minsky_res.rb_exact_match == 100 && minsky_res.invariants_pass) ? 0 : 1;
}
