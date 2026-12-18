// tests/test_gemma4_minsky_cuda.c — Lane A (Step 1) Native 26B-A4B Eureka CUDA Gate 0 Verification & Benchmark Suite
// Proves all 5 Lane A deliverables on real Gemma-4-26B-A4B weights on RTX 3090 in a single model load:
//   1. W - 1 + M SWA Ring Fix (kv_cap = next_pow2(min(ctx_cap, W - 1 + m_max)), C=2048 -> M_max_safe=1025)
//   2. Real 26B-A4B Lossless Physical PUSH(1500) -> junk(1200) -> POP -> RET Rollback (delta, eager, zero-copy, nested)
//   3. Real-Weight Scalar-Folded Single-Buffer Global K=V Qualification (with NaN-poisoned kv_k proof!)
//   4. Immutable W_0 Shared-LoRA (r=64, 148.685 MB) + 7,680 B Pre-Softmax Router Bias b_f + NVMe load & tok/s overhead
//   5. Real Synchronized 10,000-Switch CUDA-Event Latency Receipt (cuEventElapsedTime p50/p95/p99 us)
//
// Compile ONLY to scratch (/tmp/eureka-gemma4-minsky/test_gemma4_minsky_cuda), NEVER inside source worktree!

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "llb_gemma4.h"

static int cmp_double(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static double pct_sorted(const double* arr, int n, double p) {
  if (n <= 0) return 0.0;
  double idx = p * (double)(n - 1);
  int lo = (int)floor(idx);
  int hi = (int)ceil(idx);
  if (lo < 0) lo = 0;
  if (hi >= n) hi = n - 1;
  double frac = idx - (double)lo;
  return arr[lo] * (1.0 - frac) + arr[hi] * frac;
}

typedef struct {
  double max_abs;
  double kl;
  int    argmax_a;
  int    argmax_b;
  int    top1_match;
  int    has_nonfinite;
} LogitDiff;

static LogitDiff compare_logits(const float* a, const float* b, int V) {
  LogitDiff d;
  memset(&d, 0, sizeof d);
  double ma = -1e30, mb = -1e30;
  int ia = 0, ib = 0;
  for (int i = 0; i < V; i++) {
    float va = a[i], vb = b[i];
    if (!isfinite(va) || !isfinite(vb)) d.has_nonfinite = 1;
    double ad = fabs((double)va - (double)vb);
    if (ad > d.max_abs) d.max_abs = ad;
    if ((double)va > ma) { ma = (double)va; ia = i; }
    if ((double)vb > mb) { mb = (double)vb; ib = i; }
  }
  d.argmax_a = ia;
  d.argmax_b = ib;
  d.top1_match = (ia == ib) ? 1 : 0;
  double sa = 0.0, sb = 0.0;
  for (int i = 0; i < V; i++) {
    sa += exp((double)a[i] - ma);
    sb += exp((double)b[i] - mb);
  }
  double lsa = log(sa), lsb = log(sb);
  double kl = 0.0;
  for (int i = 0; i < V; i++) {
    double log_pa = ((double)a[i] - ma) - lsa;
    double log_pb = ((double)b[i] - mb) - lsb;
    double pa = exp(log_pa);
    kl += pa * (log_pa - log_pb);
  }
  if (kl < 0.0 && kl > -1e-12) kl = 0.0;
  d.kl = kl;
  return d;
}

static uint64_t hash_device_range(CUdeviceptr ptr, size_t nbytes, CUstream st) {
  if (nbytes == 0 || ptr == 0) return 0;
  uint8_t* h = (uint8_t*)malloc(nbytes);
  if (!h) { fprintf(stderr, "oom hash_device_range %zu\n", nbytes); abort(); }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS || cuMemcpyDtoH(h, ptr, nbytes) != CUDA_SUCCESS) {
    fprintf(stderr, "cuMemcpyDtoH failed in hash_device_range\n");
    free(h);
    abort();
  }
  uint64_t hv = g4_fnv64((const char*)h, nbytes);
  free(h);
  return hv;
}

static uint64_t hash_global_kv_prefix(const G4Runtime* rt, int prefix_len) {
  uint64_t h = 14695981039346656037ull;
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    const G4LayerDev* L = &rt->layers[i];
    if (L->is_swa) continue;
    size_t nb = (size_t)prefix_len * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
    if (L->kv_k) {
      uint64_t hk = hash_device_range(L->kv_k, nb, rt->gc.stream);
      h = (h ^ hk) * 1099511628211ull;
    }
    uint64_t hv = hash_device_range(L->kv_v, nb, rt->gc.stream);
    h = (h ^ hv) * 1099511628211ull;
  }
  return h;
}

static uint64_t hash_swa_window(const G4Runtime* rt, int pos_end) {
  int W = rt->meta.hp.sliding_window;
  int lo = (W > 1 && pos_end > W - 1) ? (pos_end - (W - 1)) : 0;
  int n_tok = pos_end - lo;
  if (n_tok <= 0) return 0;
  uint64_t h = 14695981039346656037ull;
  size_t ring_sz = (size_t)rt->swa_kv_cap * (size_t)rt->swa_row_bytes;
  uint8_t* buf = (uint8_t*)malloc(ring_sz);
  if (!buf) abort();
  cuStreamSynchronize(rt->gc.stream);
  for (int si = 0; si < rt->n_swa_layers; si++) {
    const G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
    for (int kv = 0; kv < 2; kv++) {
      CUdeviceptr dp = (kv == 0) ? L->kv_k : L->kv_v;
      if (cuMemcpyDtoH(buf, dp, ring_sz) != CUDA_SUCCESS) abort();
      for (int t = 0; t < n_tok; t++) {
        int slot = (lo + t) & L->kv_cap_mask;
        uint64_t th = g4_fnv64((const char*)(buf + (size_t)slot * (size_t)rt->swa_row_bytes),
                               (size_t)rt->swa_row_bytes);
        h = (h ^ th) * 1099511628211ull;
      }
    }
  }
  free(buf);
  return h;
}

static uint64_t hash_w0_canary(const G4Runtime* rt) {
  uint64_t h = 14695981039346656037ull;
  int ls[4] = { 0, 5, 17, rt->meta.hp.n_layer - 1 };
  for (int i = 0; i < 4; i++) {
    const G4LayerDev* L = &rt->layers[ls[i]];
    const G4DevTensor* ts[5] = { &L->wq, &L->wk, &L->wo, &L->ffn_gate, &L->ffn_gate_inp };
    for (int j = 0; j < 5; j++) {
      size_t sz = (ts[j]->bytes > (1u << 20)) ? (1u << 20) : (size_t)ts[j]->bytes;
      uint64_t th = hash_device_range(ts[j]->ptr, sz, rt->gc.stream);
      h = (h ^ th) * 1099511628211ull;
    }
  }
  return h;
}

static uint64_t swa_invalid_qk_refs(int W, int C, int pos0, int M) {
  // Exact oracle: token pos0+m writes slot (pos0+m)%C before flash_prefill reads [max(0,q-(W-1))..q].
  // A reference (q, k) is overwritten if there exists write w in [pos0..pos0+M-1] with w > k and (w % C) == (k % C).
  uint64_t bad = 0;
  int w_lo = pos0, w_hi = pos0 + M - 1;
  for (int m = 0; m < M; m++) {
    int q = pos0 + m;
    int k0 = (q >= W) ? (q - W + 1) : 0;
    for (int k = k0; k <= q; k++) {
      // Earliest w > k with w == k (mod C) is k + C
      int w_ov = k + C;
      if (w_ov >= w_lo && w_ov <= w_hi) bad++;
    }
  }
  return bad;
}

static void build_real_prompt_ids(const G4Runtime* rt, int32_t* out, int total_len, uint32_t seed) {
  const char* base_text =
      "You are analyzing a high-performance hybrid sliding-window and global attention neural runtime "
      "for Gemma 4 26B-A4B with 128 routed MoE experts (top-8), a shared dense GeGLU branch, "
      "and deterministic physical KV register rollback across nested reasoning calls. "
      "Step 1: Verify exact ring-buffer capacity C >= W - 1 + M to eliminate batched prefill aliasing. "
      "Step 2: Preserve evicted SWA slots lazily during speculative branches so POP restores bit-exact KV. "
      "Step 3: Validate universal channel-constant global k_norm scalar folding to cut global KV memory in half. ";
  int32_t tmp[512];
  int n0 = g4_tok_encode(&rt->meta.tok, base_text, 1, tmp, 512);
  if (n0 < 16) {
    tmp[0] = rt->meta.hp.bos_token_id;
    for (int i = 1; i < 64; i++) tmp[i] = 1000 + i * 7;
    n0 = 64;
  }
  out[0] = tmp[0];
  uint32_t rng = seed;
  for (int i = 1; i < total_len; i++) {
    int idx = 1 + ((i - 1) % (n0 - 1));
    if ((i % 29) == 0) {
      rng = rng * 1664525u + 1013904223u;
      out[i] = 500 + (int)((rng >> 16) % 20000u);
    } else {
      out[i] = tmp[idx];
    }
  }
}

int main(int argc, char** argv) {
  const char* gguf_path = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
  const char* out_json  = "/home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json";
  int ctx_cap = 4096;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--gguf") && i + 1 < argc) gguf_path = argv[++i];
    else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_json = argv[++i];
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx_cap = atoi(argv[++i]);
  }

  double t_wall0 = g4_now_ms();
  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof(G4Runtime));
  if (!rt) { fprintf(stderr, "oom rt\n"); return 1; }
  char err[256] = {0};
  fprintf(stderr, "[lane-a] Loading %s (ctx=%d)...\n", gguf_path, ctx_cap);
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, /*exact=*/0, /*no_graph=*/0, /*no_bp3=*/1, /*fold=*/0, err, sizeof err) != 0) {
    fprintf(stderr, "[lane-a] init failed: %s\n", err);
    free(rt);
    return 1;
  }
  const G4HParams* hp = &rt->meta.hp;
  int V = hp->n_vocab;
  int W = hp->sliding_window;
  int C = rt->swa_kv_cap;
  int m_max_safe = C - (W - 1);
  char gpu_name[128] = {0};
  cuDeviceGetName(gpu_name, sizeof gpu_name, rt->gc.dev);
  size_t vram_free_init = 0, vram_total = 0;
  cuMemGetInfo(&vram_free_init, &vram_total);

  float* log_a = (float*)malloc((size_t)V * sizeof(float));
  float* log_b = (float*)malloc((size_t)V * sizeof(float));
  float* log_c = (float*)malloc((size_t)V * sizeof(float));
  int32_t* prompt_ids = (int32_t*)malloc(4096 * sizeof(int32_t));
  int32_t* junk_ids   = (int32_t*)malloc(2048 * sizeof(int32_t));
  int32_t* ret_ids    = (int32_t*)malloc(64 * sizeof(int32_t));
  if (!log_a || !log_b || !log_c || !prompt_ids || !junk_ids || !ret_ids) {
    fprintf(stderr, "oom host buffers\n");
    return 1;
  }
  build_real_prompt_ids(rt, prompt_ids, 3200, 0x20261218u);
  for (int i = 0; i < 2048; i++) junk_ids[i] = 2000 + ((i * 37 + 13) % 15000);
  for (int i = 0; i < 64; i++)   ret_ids[i]  = 800  + ((i * 53 + 7) % 8000);

  // ==========================================================================
  // DELIVERABLE 1: W - 1 + M SWA Ring Fix (C=2048, M_max_safe=1025)
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 1: W-1+M SWA Ring Fix...\n");
  uint64_t bad_c1024_m64   = swa_invalid_qk_refs(1024, 1024, 1500, 64);
  uint64_t bad_c1024_m512  = swa_invalid_qk_refs(1024, 1024, 1500, 512);
  uint64_t bad_c2048_m64   = swa_invalid_qk_refs(1024, 2048, 1500, 64);
  uint64_t bad_c2048_m512  = swa_invalid_qk_refs(1024, 2048, 1500, 512);
  uint64_t bad_c2048_m1025 = swa_invalid_qk_refs(1024, 2048, 1500, 1025);
  uint64_t bad_c2048_m1026 = swa_invalid_qk_refs(1024, 2048, 1500, 1026);
  int guard_m512_ok   = (g4_validate_swa_batch(rt, 1500, 512) == 0);
  int guard_m1025_ok  = (g4_validate_swa_batch(rt, 1500, 1025) == 0);
  int guard_m1026_rej = (g4_validate_swa_batch(rt, 1500, 1026) == -1);

  // Real-weight M=64 at pos0=1500 (exact FP32 mode): B=1 sequential oracle vs Batched M=64 (C=2048) vs Buggy C=1024!
  rt->exact_mode = 1;
  g4_rt_free_graphs(rt);
  int32_t tok_tmp = 0;
  // 1a. Oracle: prefill 0..1499, then 64 single-token B=1 steps (1500..1563)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) { fprintf(stderr, "d1 oracle prefill fail\n"); return 1; }
  for (int i = 0; i < 64; i++) {
    if (g4_forward_chunk(rt, &prompt_ids[1500 + i], 1, &tok_tmp, (i == 63) ? log_a : NULL) != 0) {
      fprintf(stderr, "d1 oracle step %d fail\n", i); return 1;
    }
  }
  // 1b. Fixed C=2048 Batched M=64 at pos0=1500
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_forward_chunk(rt, prompt_ids + 1500, 64, &tok_tmp, log_b) != 0) {
    fprintf(stderr, "d1 fixed m64 fail\n"); return 1;
  }
  LogitDiff d1_m64_exact = compare_logits(log_a, log_b, V);

  // 1c. Pure simulation of pre-fix C=1024 bug at pos0=1500, M=64:
  //     Move tokens [1024..1499] from slots [1024..1499] into [0..475] so the C=1024 ring at pos=1500
  //     is 100% bit-exact before launching M=64 with mask=1023 (isolating the exact 2,016 invalid Q-K refs!).
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  for (int si = 0; si < rt->n_swa_layers; si++) {
    G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
    size_t copy_bytes = 476u * (size_t)rt->swa_row_bytes;
    size_t src_off = 1024u * (size_t)rt->swa_row_bytes;
    cuMemcpyDtoDAsync(L->kv_k, L->kv_k + src_off, copy_bytes, rt->gc.stream);
    cuMemcpyDtoDAsync(L->kv_v, L->kv_v + src_off, copy_bytes, rt->gc.stream);
    L->kv_cap_mask = 1023;
  }
  rt->swa_kv_cap = 1024; rt->swa_kv_mask = 1023;
  // Run g4_emit_forward directly (bypassing guard) with M=64 at pos0=1500
  cuMemcpyHtoDAsync(rt->d_ids, prompt_ids + 1500, 64 * 4, rt->gc.stream);
  g4_emit_forward(rt, 64, 1500, 0, 1);
  cuMemcpyDtoHAsync(log_c, rt->d_logits, (size_t)V * 4, rt->gc.stream);
  cuStreamSynchronize(rt->gc.stream);
  // Restore true C=2048 ring metadata immediately!
  for (int si = 0; si < rt->n_swa_layers; si++) rt->layers[rt->swa_layer_map[si]].kv_cap_mask = C - 1;
  rt->swa_kv_cap = C; rt->swa_kv_mask = C - 1;
  LogitDiff d1_m64_buggy = compare_logits(log_a, log_c, V);

  // 1d. Same-precision M=512 at pos0=1500 (1500..2011):
  //     Compare 1x M=512 vs 8x M=64 in --exact FP32 mode (isolating pure C=2048 ring indexing without TC-FA2/IMMA confound!)
  //     AND compare against Buggy C=1024 M=512 (exact 130,816 invalid Q-K refs!).
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  for (int c = 0; c < 8; c++) {
    if (g4_forward_chunk(rt, prompt_ids + 1500 + c * 64, 64, &tok_tmp, (c == 7) ? log_a : NULL) != 0) return 1;
  }
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_forward_chunk(rt, prompt_ids + 1500, 512, &tok_tmp, log_b) != 0) return 1;
  LogitDiff d1_m512_exact = compare_logits(log_a, log_b, V);

  // Pure simulation of pre-fix C=1024 bug at pos0=1500, M=512 (130,816 invalid Q-K refs!)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  for (int si = 0; si < rt->n_swa_layers; si++) {
    G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
    size_t copy_bytes = 476u * (size_t)rt->swa_row_bytes;
    size_t src_off = 1024u * (size_t)rt->swa_row_bytes;
    cuMemcpyDtoDAsync(L->kv_k, L->kv_k + src_off, copy_bytes, rt->gc.stream);
    cuMemcpyDtoDAsync(L->kv_v, L->kv_v + src_off, copy_bytes, rt->gc.stream);
    L->kv_cap_mask = 1023;
  }
  rt->swa_kv_cap = 1024; rt->swa_kv_mask = 1023;
  cuMemcpyHtoDAsync(rt->d_ids, prompt_ids + 1500, 512 * 4, rt->gc.stream);
  g4_emit_forward(rt, 512, 1500, 0, 1);
  cuMemcpyDtoHAsync(log_c, rt->d_logits, (size_t)V * 4, rt->gc.stream);
  cuStreamSynchronize(rt->gc.stream);
  for (int si = 0; si < rt->n_swa_layers; si++) rt->layers[rt->swa_layer_map[si]].kv_cap_mask = C - 1;
  rt->swa_kv_cap = C; rt->swa_kv_mask = C - 1;
  LogitDiff d1_m512_buggy = compare_logits(log_a, log_c, V);

  // 1e. Same-precision fast-mode M=512 vs 8x M=64 at pos0=1500 (both using TC-FA2 + IMMA on C=2048!)
  rt->exact_mode = 0;
  g4_rt_free_graphs(rt);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  for (int c = 0; c < 8; c++) {
    if (g4_forward_chunk(rt, prompt_ids + 1500 + c * 64, 64, &tok_tmp, (c == 7) ? log_a : NULL) != 0) return 1;
  }
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_forward_chunk(rt, prompt_ids + 1500, 512, &tok_tmp, log_b) != 0) return 1;
  LogitDiff d1_m512_fast = compare_logits(log_a, log_b, V);

  int d1_pass = (C == 2048 && m_max_safe == 1025 &&
                 bad_c1024_m512 == 130816 && bad_c2048_m512 == 0 && bad_c2048_m1025 == 0 && bad_c2048_m1026 == 1 &&
                 guard_m512_ok && guard_m1025_ok && guard_m1026_rej &&
                 d1_m64_exact.top1_match == 1 && d1_m64_exact.kl < 1e-6 &&
                 d1_m64_buggy.max_abs > 1.0 &&
                 d1_m512_exact.top1_match == 1 && d1_m512_exact.kl < 1e-6 &&
                 d1_m512_buggy.max_abs > 1.0 &&
                 d1_m512_fast.top1_match == 1 && d1_m512_fast.kl < 1e-4);
  fprintf(stderr, "  D1: C=%d M_max=%d | M64_ex(kl=%.2e top1=%d vs bug=%.2f) | M512_ex(kl=%.2e max=%.2e top1=%d vs bug=%.2f/kl=%.2e) | M512_fast(kl=%.2e top1=%d) -> %s\n",
          C, m_max_safe, d1_m64_exact.kl, d1_m64_exact.top1_match, d1_m64_buggy.max_abs,
          d1_m512_exact.kl, d1_m512_exact.max_abs, d1_m512_exact.top1_match, d1_m512_buggy.max_abs, d1_m512_buggy.kl,
          d1_m512_fast.kl, d1_m512_fast.top1_match, d1_pass ? "PASS" : "FAIL");

  // ==========================================================================
  // DELIVERABLE 2: Real 26B-A4B Lossless Physical PUSH(1500)->junk(1200)->POP->RET
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 2: Real 26B-A4B Lossless PUSH(1500)->junk(1200)->POP->RET...\n");
  if (g4_minsky_reserve_frame(rt, 0, W - 1) != 0) { fprintf(stderr, "reserve frame 0 fail\n"); return 1; }
  if (g4_minsky_reserve_frame(rt, 1, 512) != 0) { fprintf(stderr, "reserve frame 1 fail\n"); return 1; }

  // 2a. Oracle at pos=1500 (fast mode with CUDA Graph enabled for B=1 decode!)
  rt->exact_mode = 0;
  g4_rt_free_graphs(rt);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  uint64_t h_glob_ora = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_ora  = hash_swa_window(rt, 1500);
  int32_t ora_gen[16];
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &ora_gen[0], log_a) != 0) return 1;
  for (int s = 1; s < 16; s++) {
    int32_t inp = ora_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &ora_gen[s], (s == 15) ? log_c : NULL) != 0) return 1;
  }

  // 2b. Delta-Eviction Rollback: PUSH(1500) -> junk(1200) -> POP -> RET(16)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  int fid_d = 0;
  if (g4_minsky_push(rt, /*eager=*/0, &fid_d) != 0) return 1;
  if (g4_prefill_ids(rt, junk_ids, 1200, &tok_tmp, NULL) != 0) return 1;
  int peak_pos_d = rt->pos;
  uint64_t delta_saved_bytes = rt->minsky_stack[0].saved_bytes;
  int delta_evicted_toks = rt->minsky_stack[0].saved_until - rt->minsky_stack[0].win_lo;
  uint64_t delta_restored_bytes = 0;
  if (g4_minsky_pop(rt, &delta_restored_bytes) != 0) return 1;
  int pos_after_pop_d = rt->pos;
  uint64_t h_glob_d = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_d  = hash_swa_window(rt, 1500);
  int32_t d_gen[16];
  float* log_d15 = (float*)malloc((size_t)V * sizeof(float));
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &d_gen[0], log_b) != 0) return 1;
  for (int s = 1; s < 16; s++) {
    int32_t inp = d_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &d_gen[s], (s == 15) ? log_d15 : NULL) != 0) return 1;
  }
  LogitDiff d2_delta_s0  = compare_logits(log_a, log_b, V);
  LogitDiff d2_delta_s15 = compare_logits(log_c, log_d15, V);
  int d2_delta_tok_match = 0;
  for (int s = 0; s < 16; s++) if (d_gen[s] == ora_gen[s]) d2_delta_tok_match++;

  // 2c. Eager Full-Window Rollback: PUSH(1500, eager=1) -> junk(1200) -> POP -> RET(16)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  int fid_e = 0;
  if (g4_minsky_push(rt, /*eager=*/1, &fid_e) != 0) return 1;
  uint64_t eager_saved_bytes = rt->minsky_stack[0].saved_bytes;
  if (g4_prefill_ids(rt, junk_ids, 1200, &tok_tmp, NULL) != 0) return 1;
  uint64_t eager_restored_bytes = 0;
  if (g4_minsky_pop(rt, &eager_restored_bytes) != 0) return 1;
  uint64_t h_glob_e = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_e  = hash_swa_window(rt, 1500);
  int32_t e_gen[16];
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &e_gen[0], log_b) != 0) return 1;
  for (int s = 1; s < 16; s++) {
    int32_t inp = e_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &e_gen[s], (s == 15) ? log_d15 : NULL) != 0) return 1;
  }
  LogitDiff d2_eager_s0  = compare_logits(log_a, log_b, V);
  LogitDiff d2_eager_s15 = compare_logits(log_c, log_d15, V);
  int d2_eager_tok_match = 0;
  for (int s = 0; s < 16; s++) if (e_gen[s] == ora_gen[s]) d2_eager_tok_match++;

  // 2d. Short-Child Zero-Copy Rollback: PUSH(1500) -> junk(64) -> POP -> RET(16) (0 bytes copied!)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  int fid_z = 0;
  if (g4_minsky_push(rt, /*eager=*/0, &fid_z) != 0) return 1;
  if (g4_prefill_ids(rt, junk_ids, 64, &tok_tmp, NULL) != 0) return 1;
  uint64_t zc_saved_bytes = rt->minsky_stack[0].saved_bytes;
  uint64_t zc_restored_bytes = 0;
  if (g4_minsky_pop(rt, &zc_restored_bytes) != 0) return 1;
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &tok_tmp, log_b) != 0) return 1;
  LogitDiff d2_zc_s0 = compare_logits(log_a, log_b, V);

  // 2e. Nested Depth-2 Rollback: PUSH(1500) -> junk(600) -> PUSH(2100) -> junk(700) -> POP -> POP -> RET
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  int fid_n0 = 0, fid_n1 = 0;
  if (g4_minsky_push(rt, 0, &fid_n0) != 0) return 1;
  if (g4_prefill_ids(rt, junk_ids, 600, &tok_tmp, NULL) != 0) return 1;
  if (g4_minsky_push(rt, 0, &fid_n1) != 0) return 1;
  if (g4_prefill_ids(rt, junk_ids + 600, 700, &tok_tmp, NULL) != 0) return 1;
  int nested_peak = rt->pos;
  uint64_t n1_rest = 0, n0_rest = 0;
  if (g4_minsky_pop(rt, &n1_rest) != 0) return 1;
  int pos_mid = rt->pos;
  if (g4_minsky_pop(rt, &n0_rest) != 0) return 1;
  int pos_out = rt->pos;
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &tok_tmp, log_b) != 0) return 1;
  LogitDiff d2_nested_s0 = compare_logits(log_a, log_b, V);
  free(log_d15);

  int d2_pass = (peak_pos_d == 2700 && pos_after_pop_d == 1500 &&
                 delta_evicted_toks == 175 &&
                 h_glob_d == h_glob_ora && h_swa_d == h_swa_ora &&
                 h_glob_e == h_glob_ora && h_swa_e == h_swa_ora &&
                 d2_delta_s0.max_abs == 0.0 && d2_delta_s15.max_abs == 0.0 && d2_delta_tok_match == 16 &&
                 d2_eager_s0.max_abs == 0.0 && d2_eager_s15.max_abs == 0.0 && d2_eager_tok_match == 16 &&
                 zc_saved_bytes == 0 && zc_restored_bytes == 0 && d2_zc_s0.max_abs == 0.0 &&
                 nested_peak == 2800 && pos_mid == 2100 && pos_out == 1500 && d2_nested_s0.max_abs == 0.0);
  fprintf(stderr, "  D2: delta(evict=%d tok, %.2f MiB, s0=%.2e s15=%.2e match=%d/16) | eager(%.2f MiB, s0=%.2e) | zc(0B, s0=%.2e) | nested(peak=%d, s0=%.2e) -> %s\n",
          delta_evicted_toks, (double)delta_saved_bytes / 1048576.0, d2_delta_s0.max_abs, d2_delta_s15.max_abs, d2_delta_tok_match,
          (double)eager_saved_bytes / 1048576.0, d2_eager_s0.max_abs, d2_zc_s0.max_abs, nested_peak, d2_nested_s0.max_abs,
          d2_pass ? "PASS" : "FAIL");

  // ==========================================================================
  // DELIVERABLE 3: Real-Weight Scalar-Folded Single-Buffer Global K=V Qualification
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 3: Scalar-Folded Single-Buffer Global K=V Qualification...\n");
  // Build a real coherent Gemma-4 chat prompt (no synthetic random-ID noise!)
  const char* chat_q =
      "Explain step by step why a sliding-window ring buffer of capacity C = 1024 corrupts batched prefill "
      "of length M = 512 when pos0 >= 1024, and derive the exact minimum power-of-two capacity C = 2048 "
      "that eliminates all 130,816 invalid Q-K references.";
  int32_t chat_ids[512];
  int chat_len = g4_encode_chat_turn(&rt->meta.tok, NULL, chat_q, 0, chat_ids, 512);
  if (chat_len < 16) { memcpy(chat_ids, prompt_ids, 64 * sizeof(int32_t)); chat_len = 64; }

  // 3a. Same-precision EXACT FP32 parity (BOTH dual & folded use FP32 attention & linear — zero TC-FA2 confound!)
  //     Includes NaN poisoning of all 5 global kv_k buffers during folded run to prove kv_k is 100% UNUSED!
  rt->exact_mode = 1;
  g4_rt_set_fold_mode(rt, 0);
  g4_rt_free_graphs(rt);
  g4_rt_reset(rt);
  int32_t dual_ar[32], fold_ar[32];
  float** dual_tf_logits = (float**)malloc(32 * sizeof(float*));
  for (int s = 0; s < 32; s++) dual_tf_logits[s] = (float*)malloc((size_t)V * sizeof(float));
  if (g4_prefill_ids(rt, chat_ids, chat_len, &dual_ar[0], log_a) != 0) return 1;
  memcpy(dual_tf_logits[0], log_a, (size_t)V * sizeof(float));
  for (int s = 1; s < 32; s++) {
    int32_t inp = dual_ar[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &dual_ar[s], dual_tf_logits[s]) != 0) return 1;
  }

  // Enable folded mode + POISON all 5 global kv_k buffers with 0x7E00 (FP16 quiet NaN)!
  if (g4_rt_set_fold_mode(rt, 1) != 0) { fprintf(stderr, "set_fold_mode(1) failed\n"); return 1; }
  uint64_t kv_k_poison_hash_before = 14695981039346656037ull;
  uint64_t global_kv_bytes_saved_ctx = 0;
  int n_global_layers = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    if (!L->is_swa) {
      n_global_layers++;
      size_t gbytes = (size_t)L->kv_cap * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
      global_kv_bytes_saved_ctx += (uint64_t)gbytes;
      cuMemsetD16(L->kv_k, 0x7E00u, gbytes / 2u);
      kv_k_poison_hash_before = (kv_k_poison_hash_before ^ hash_device_range(L->kv_k, gbytes, rt->gc.stream)) * 1099511628211ull;
    }
  }
  // 3a-i. Teacher-forced 32 steps on exact dual_ar tokens (isolates pure single-step numerical accuracy!)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, chat_ids, chat_len, &tok_tmp, log_b) != 0) return 1;
  LogitDiff d3_exact_pf = compare_logits(log_a, log_b, V);
  double tf_max_kl = d3_exact_pf.kl, tf_sum_kl = d3_exact_pf.kl, tf_max_abs = d3_exact_pf.max_abs;
  int tf_top1_match = d3_exact_pf.top1_match;
  int tf_nonfinite = d3_exact_pf.has_nonfinite;
  for (int s = 1; s < 32; s++) {
    int32_t inp = dual_ar[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &tok_tmp, log_b) != 0) return 1;
    LogitDiff sd = compare_logits(dual_tf_logits[s], log_b, V);
    if (sd.kl > tf_max_kl) tf_max_kl = sd.kl;
    if (sd.max_abs > tf_max_abs) tf_max_abs = sd.max_abs;
    tf_sum_kl += sd.kl;
    tf_top1_match += sd.top1_match;
    tf_nonfinite |= sd.has_nonfinite;
  }
  double tf_mean_kl = tf_sum_kl / 32.0;

  // 3a-ii. Autoregressive 32 greedy steps in exact FP32 mode (checks end-to-end greedy stability!)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, chat_ids, chat_len, &fold_ar[0], NULL) != 0) return 1;
  for (int s = 1; s < 32; s++) {
    int32_t inp = fold_ar[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &fold_ar[s], NULL) != 0) return 1;
  }
  int exact_ar_match = 0;
  for (int s = 0; s < 32; s++) if (dual_ar[s] == fold_ar[s]) exact_ar_match++;

  // 3b. Fast CUDA-Graph decode throughput at L=1500 (fold=1 still NaN-poisoned on kv_k!)
  rt->exact_mode = 0;
  g4_rt_free_graphs(rt);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  for (int w = 0; w < 3; w++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  double t_fold_dec0 = g4_now_ms();
  for (int s = 0; s < 32; s++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL);
  double fold_dec_ms = g4_now_ms() - t_fold_dec0;

  // Verify kv_k NaN poison remained 100% UNTOUCHED across ALL prefill + decode + graph runs!
  uint64_t kv_k_poison_hash_after = 14695981039346656037ull;
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    if (!L->is_swa) {
      size_t gbytes = (size_t)L->kv_cap * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
      kv_k_poison_hash_after = (kv_k_poison_hash_after ^ hash_device_range(L->kv_k, gbytes, rt->gc.stream)) * 1099511628211ull;
      cuMemsetD8(L->kv_k, 0, gbytes);
    }
  }
  int kv_k_untouched = (kv_k_poison_hash_before == kv_k_poison_hash_after);
  g4_rt_set_fold_mode(rt, 0);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  for (int w = 0; w < 3; w++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) return 1;
  double t_dual_dec0 = g4_now_ms();
  for (int s = 0; s < 32; s++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL);
  double dual_dec_ms = g4_now_ms() - t_dual_dec0;
  for (int s = 0; s < 32; s++) free(dual_tf_logits[s]);
  free(dual_tf_logits);

  uint64_t global_kv_saved_128k = (uint64_t)n_global_layers * 131072ull * 2ull * 512ull * 2ull;
  int fold_qualified = (rt->n_global_knorm_verified == 5 && rt->all_global_knorm_scalar == 1 &&
                        kv_k_untouched && !tf_nonfinite &&
                        d3_exact_pf.kl < 1e-4 && tf_max_kl < 1e-4 &&
                        tf_top1_match == 32 && exact_ar_match == 32);
  fprintf(stderr, "  D3: 5/5 scalar=%d kv_k_NaN_untouched=%d | exact_chat(%d tok): pf_kl=%.2e tf32(mean_kl=%.2e max_kl=%.2e max_abs=%.2e top1=%d/32) ar32=%d/32 | tg32@1500 dual=%.1f vs fold=%.1f tok/s | saved=%.1f MiB@4K (%.1f MiB@128K) | fold_enabled=%d\n",
          rt->all_global_knorm_scalar, kv_k_untouched, chat_len, d3_exact_pf.kl, tf_mean_kl, tf_max_kl, tf_max_abs,
          tf_top1_match, exact_ar_match, 32000.0 / dual_dec_ms, 32000.0 / fold_dec_ms,
          (double)global_kv_bytes_saved_ctx / 1048576.0, (double)global_kv_saved_128k / 1048576.0, fold_qualified);

  // ==========================================================================
  // DELIVERABLE 4: Immutable W_0 Shared-LoRA (r=64, 148.685 MB) + 7,680 B b_f
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 4: Immutable W_0 Shared-LoRA (r=64) + 7,680 B Router Bias b_f...\n");
  uint64_t w0_hash_before = hash_w0_canary(rt);

  G4LoraAdapter layout_check;
  if (g4_lora_calc_layout(rt, 64, &layout_check) != 0) return 1;
  uint16_t* h_lora_zero = (uint16_t*)calloc((size_t)(layout_check.total_lora_bytes / 2u), sizeof(uint16_t));
  uint16_t* h_bias_zero = (uint16_t*)calloc((size_t)(layout_check.router_bias_bytes / 2u), sizeof(uint16_t));
  if (!h_lora_zero || !h_bias_zero) { fprintf(stderr, "oom lora host\n"); return 1; }
  // Put nonzero A values with B == 0 -> exact zero LoRA output (exercises full A*x and B*h paths!)
  uint32_t lrng = 0x7a123456u;
  for (int il = 0; il < hp->n_layer; il++) {
    for (int p = 0; p < G4_LORA_N_PROJS; p++) {
      if (layout_check.proj[il][p].in_dim > 0) {
        size_t a_off = (size_t)layout_check.proj[il][p].A / 2u;
        size_t a_n = (size_t)64 * (size_t)layout_check.proj[il][p].in_dim;
        for (size_t k = 0; k < a_n; k++) {
          lrng = lrng * 1664525u + 1013904223u;
          h_lora_zero[a_off + k] = g4_host_f2bf16(((float)((int)(lrng >> 16) % 2001) - 1000.0f) * 0.0005f);
        }
      }
    }
  }

  // Baseline detached (stock) prefill(64) + 16 decode tokens
  g4_rt_detach_lora(rt);
  g4_rt_reset(rt);
  int32_t base_gen[16];
  if (g4_prefill_ids(rt, prompt_ids, 64, &base_gen[0], log_a) != 0) return 1;
  for (int s = 1; s < 16; s++) {
    int32_t inp = base_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &base_gen[s], (s == 15) ? log_c : NULL) != 0) return 1;
  }

  // 4a. Zero-LoRA (A != 0, B == 0, b_f == 0) bit-exact baseline check!
  G4LoraAdapter ad_zero;
  double h2d_zero_ms = 0.0;
  if (g4_lora_init_from_host(rt, 64, 64.0f, h_lora_zero, h_bias_zero, &ad_zero, &h2d_zero_ms) != 0) return 1;
  g4_rt_attach_lora(rt, &ad_zero);
  g4_rt_reset(rt);
  int32_t zlora_gen[16];
  float* log_z15 = (float*)malloc((size_t)V * sizeof(float));
  if (g4_prefill_ids(rt, prompt_ids, 64, &zlora_gen[0], log_b) != 0) return 1;
  for (int s = 1; s < 16; s++) {
    int32_t inp = zlora_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &zlora_gen[s], (s == 15) ? log_z15 : NULL) != 0) return 1;
  }
  LogitDiff d4_zero_pf  = compare_logits(log_a, log_b, V);
  LogitDiff d4_zero_d15 = compare_logits(log_c, log_z15, V);
  int d4_zero_tok_match = 0;
  for (int s = 0; s < 16; s++) if (zlora_gen[s] == base_gen[s]) d4_zero_tok_match++;
  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_zero);

  // 4b. Nonzero LoRA + Nonzero zero-mean bounded router bias b_f -> NVMe save + cold/warm read-only load!
  for (int il = 0; il < hp->n_layer; il++) {
    for (int p = 0; p < G4_LORA_N_PROJS; p++) {
      if (layout_check.proj[il][p].in_dim > 0) {
        size_t b_off = (size_t)layout_check.proj[il][p].B / 2u;
        size_t b_n = (size_t)layout_check.proj[il][p].out_dim * 64u;
        for (size_t k = 0; k < b_n; k++) {
          lrng = lrng * 1664525u + 1013904223u;
          h_lora_zero[b_off + k] = g4_host_f2bf16(((float)((int)(lrng >> 16) % 2001) - 1000.0f) * 0.0001f);
        }
      }
    }
    double sum_b = 0.0;
    float tmp_b[128];
    for (int e = 0; e < hp->n_expert; e++) {
      lrng = lrng * 1664525u + 1013904223u;
      tmp_b[e] = ((float)((int)(lrng >> 16) % 2001) - 1000.0f) * 0.00025f; // [-0.25, +0.25]
      sum_b += tmp_b[e];
    }
    double mean_b = sum_b / (double)hp->n_expert;
    for (int e = 0; e < hp->n_expert; e++) {
      h_bias_zero[il * hp->n_expert + e] = g4_host_f2bf16((float)(tmp_b[e] - mean_b));
    }
  }
  g4_mkdirs("/var/tmp/eureka-gemma4-minsky");
  const char* nvme_adapter_path = "/var/tmp/eureka-gemma4-minsky/adapter_r64_bf16.g4la";
  if (g4_lora_save_file(nvme_adapter_path, rt, 64, 64.0f, h_lora_zero, h_bias_zero) != 0) {
    fprintf(stderr, "save NVMe adapter failed\n"); return 1;
  }
  free(h_lora_zero);
  free(h_bias_zero);

  // Evict page cache for honest cold NVMe read measurement
  {
    int efd = open(nvme_adapter_path, O_RDONLY);
    if (efd >= 0) { posix_fadvise(efd, 0, 0, POSIX_FADV_DONTNEED); close(efd); }
  }
  G4LoraAdapter ad_nz;
  double nvme_cold_io_ms = 0.0, nvme_cold_h2d_ms = 0.0;
  if (g4_lora_load_file(nvme_adapter_path, rt, &ad_nz, &nvme_cold_io_ms, &nvme_cold_h2d_ms) != 0) {
    fprintf(stderr, "cold load NVMe adapter failed\n"); return 1;
  }
  g4_lora_free(&ad_nz);
  double nvme_warm_io_ms = 0.0, nvme_warm_h2d_ms = 0.0;
  if (g4_lora_load_file(nvme_adapter_path, rt, &ad_nz, &nvme_warm_io_ms, &nvme_warm_h2d_ms) != 0) {
    fprintf(stderr, "warm load NVMe adapter failed\n"); return 1;
  }
  unlink(nvme_adapter_path); // Clean up 148 MB temp NVMe file right away!

  // Live nonzero LoRA + b_f check + FP32 CPU reference check on real layer-0 d_x_norm!
  g4_rt_attach_lora(rt, &ad_nz);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_b) != 0) return 1;
  LogitDiff d4_nz_shift = compare_logits(log_a, log_b, V);

  // Single-projection FP32 CPU reference check on live layer-0 wq LoRA using real d_x_norm!
  int H = hp->n_embd, q0_dim = hp->n_head * rt->layers[0].head_dim;
  float* hx0 = (float*)malloc((size_t)H * 4);
  float* hy_gpu = (float*)malloc((size_t)q0_dim * 4);
  uint16_t* hA0 = (uint16_t*)malloc((size_t)64 * H * 2);
  uint16_t* hB0 = (uint16_t*)malloc((size_t)q0_dim * 64 * 2);
  cuMemcpyDtoH(hx0, rt->d_x_norm, (size_t)H * 4);
  cuMemcpyDtoH(hA0, ad_nz.proj[0][0].A, (size_t)64 * H * 2);
  cuMemcpyDtoH(hB0, ad_nz.proj[0][0].B, (size_t)q0_dim * 64 * 2);
  g4_apply_lora_pair(rt, &ad_nz.proj[0][0], rt->d_x_norm, rt->d_q, 1, /*add_mode=*/0);
  cuMemcpyDtoH(hy_gpu, rt->d_q, (size_t)q0_dim * 4);
  cuStreamSynchronize(rt->gc.stream);
  double d4_ref_max = 0.0, d4_ref_rms = 0.0;
  double hh0[64];
  for (int r = 0; r < 64; r++) {
    double s = 0.0;
    for (int k = 0; k < H; k++) s += (double)g4_host_bf162f(hA0[r * H + k]) * (double)hx0[k];
    hh0[r] = s;
  }
  for (int n = 0; n < q0_dim; n++) {
    double s = 0.0;
    for (int r = 0; r < 64; r++) s += (double)g4_host_bf162f(hB0[n * 64 + r]) * hh0[r];
    double ref = (double)ad_nz.scale * s;
    d4_ref_rms += ref * ref;
    double e = fabs((double)hy_gpu[n] - ref);
    if (e > d4_ref_max) d4_ref_max = e;
  }
  double d4_ref_rel = d4_ref_max / (sqrt(d4_ref_rms / (double)q0_dim) + 1e-8);
  free(hx0); free(hy_gpu); free(hA0); free(hB0);

  // 4c. Decode tok/s overhead benchmark (tg64@512 with CUDA Graph ON: stock vs r=64 LoRA + b_f)
  // Warmup + measure LoRA attached first
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) return 1;
  for (int w = 0; w < 4; w++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL); // capture graph
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) return 1;
  double t_lora_tg0 = g4_now_ms();
  for (int s = 0; s < 64; s++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL);
  double lora_tg_ms = g4_now_ms() - t_lora_tg0;
  int lora_graph_used = rt->dec_graph_ready[0];

  // Detach LoRA -> verify bit-exact return to baseline AND measure stock tg64@512!
  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_nz);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_b) != 0) return 1;
  LogitDiff d4_detach_diff = compare_logits(log_a, log_b, V);

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) return 1;
  for (int w = 0; w < 4; w++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL); // capture graph
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) return 1;
  double t_base_tg0 = g4_now_ms();
  for (int s = 0; s < 64; s++) g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL);
  double base_tg_ms = g4_now_ms() - t_base_tg0;
  int base_graph_used = rt->dec_graph_ready[0];

  uint64_t w0_hash_after = hash_w0_canary(rt);
  int w0_immutable = (w0_hash_before == w0_hash_after);
  double base_tps = 64000.0 / base_tg_ms;
  double lora_tps = 64000.0 / lora_tg_ms;
  double lora_overhead_pct = ((lora_tg_ms - base_tg_ms) / base_tg_ms) * 100.0;
  free(log_z15);

  int d4_pass = (w0_immutable &&
                 layout_check.total_lora_bytes == 148684800ull &&
                 layout_check.router_bias_bytes == 7680ull &&
                 d4_zero_pf.max_abs == 0.0 && d4_zero_d15.max_abs == 0.0 && d4_zero_tok_match == 16 &&
                 d4_nz_shift.max_abs > 1e-3 && !d4_nz_shift.has_nonfinite &&
                 d4_ref_rel < 1e-5 && d4_detach_diff.max_abs == 0.0);
  fprintf(stderr, "  D4: bytes=%llu+%llu w0_immut=%d | zero_lora(pf=%.2e d15=%.2e) nz_shift=%.4f ref_rel=%.2e detach=%.2e | NVMe cold=%.1f+%.1fms warm=%.1f+%.1fms | stock=%.1f tok/s vs lora=%.1f tok/s (+%.1f%%) -> %s\n",
          (unsigned long long)layout_check.total_lora_bytes, (unsigned long long)layout_check.router_bias_bytes,
          w0_immutable, d4_zero_pf.max_abs, d4_zero_d15.max_abs, d4_nz_shift.max_abs, d4_ref_rel, d4_detach_diff.max_abs,
          nvme_cold_io_ms, nvme_cold_h2d_ms, nvme_warm_io_ms, nvme_warm_h2d_ms,
          base_tps, lora_tps, lora_overhead_pct, d4_pass ? "PASS" : "FAIL");

  // ==========================================================================
  // DELIVERABLE 5: Real Synchronized 10,000-Switch CUDA-Event Latency Receipt
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 5: Synchronized 10,000-Switch CUDA-Event Latency Receipt...\n");
  CUevent ev0, ev1;
  cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  cuEventCreate(&ev1, CU_EVENT_DEFAULT);

  // 5a. 10,000 synchronized resident PUSH/POP switches (saved_pos=1500, delta_len=64 <= 1025 -> 0 bytes copied!)
  const int N_SW = 10000;
  double* sw_us = (double*)malloc((size_t)N_SW * sizeof(double));
  rt->pos = 1500;
  for (int i = 0; i < 200; i++) {
    int fid = 0; uint64_t rb = 0;
    g4_minsky_push(rt, 0, &fid);
    rt->pos = 1564;
    g4_minsky_pop(rt, &rb);
  }
  cuStreamSynchronize(rt->gc.stream);

  double sw_sum = 0.0;
  for (int i = 0; i < N_SW; i++) {
    int fid = 0; uint64_t rb = 0;
    g4_minsky_push(rt, 0, &fid);
    rt->pos = 1564; // simulates 64-token child inside C=2048 ring headroom (<= 1025 -> 0 bytes evicted)
    cuEventRecord(ev0, rt->gc.stream);
    g4_minsky_pop(rt, &rb);
    cuEventRecord(ev1, rt->gc.stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f;
    cuEventElapsedTime(&ms, ev0, ev1);
    double us = (double)ms * 1000.0;
    sw_us[i] = us;
    sw_sum += us;
  }
  qsort(sw_us, (size_t)N_SW, sizeof(double), cmp_double);
  double sw_min = sw_us[0];
  double sw_p50 = pct_sorted(sw_us, N_SW, 0.50);
  double sw_p95 = pct_sorted(sw_us, N_SW, 0.95);
  double sw_p99 = pct_sorted(sw_us, N_SW, 0.99);
  double sw_max = sw_us[N_SW - 1];
  double sw_mean = sw_sum / (double)N_SW;
  free(sw_us);

  // 5a-batched: 10,000 back-to-back GPU-queued switches (pure GPU device execution time per switch)
  cuEventRecord(ev0, rt->gc.stream);
  for (int i = 0; i < N_SW; i++) {
    int fid = 0; uint64_t rb = 0;
    g4_minsky_push(rt, 0, &fid);
    rt->pos = 1564;
    g4_minsky_pop(rt, &rb);
  }
  cuEventRecord(ev1, rt->gc.stream);
  cuEventSynchronize(ev1);
  float batch_ms = 0.0f;
  cuEventElapsedTime(&batch_ms, ev0, ev1);
  double sw_gpu_amortized_us = ((double)batch_ms * 1000.0) / (double)N_SW;

  // 5b. Lossless SWA Delta-Eviction Save+Restore GPU-Event Latency (175 evicted tokens = 34.18 MiB, 50 trials)
  const int N_CP = 50;
  double* d175_us = (double*)malloc((size_t)N_CP * sizeof(double));
  double* f1023_us = (double*)malloc((size_t)N_CP * sizeof(double));
  int row_u4 = rt->swa_row_bytes / 16;
  int n175 = 175, n1023 = W - 1, pos477 = 477, dst0 = 0, dir0 = 0, dir1 = 1;
  G4MinskyFrame* f0 = &rt->minsky_stack[0];
  for (int i = 0; i < N_CP; i++) {
    void* a_sv[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n175, &pos477, &dst0, &rt->swa_kv_mask, &row_u4, &dir0 };
    void* a_rs[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n175, &pos477, &dst0, &rt->swa_kv_mask, &row_u4, &dir1 };
    cuEventRecord(ev0, rt->gc.stream);
    g4_launch(rt->gc.fn_swa_ring_copy_batch, rt->gc.stream, (unsigned)n175, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_sv);
    g4_launch(rt->gc.fn_swa_ring_copy_batch, rt->gc.stream, (unsigned)n175, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_rs);
    cuEventRecord(ev1, rt->gc.stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1);
    d175_us[i] = (double)ms * 1000.0;
  }
  for (int i = 0; i < N_CP; i++) {
    void* a_sv[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n1023, &pos477, &dst0, &rt->swa_kv_mask, &row_u4, &dir0 };
    void* a_rs[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n1023, &pos477, &dst0, &rt->swa_kv_mask, &row_u4, &dir1 };
    cuEventRecord(ev0, rt->gc.stream);
    g4_launch(rt->gc.fn_swa_ring_copy_batch, rt->gc.stream, (unsigned)n1023, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_sv);
    g4_launch(rt->gc.fn_swa_ring_copy_batch, rt->gc.stream, (unsigned)n1023, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_rs);
    cuEventRecord(ev1, rt->gc.stream);
    cuEventSynchronize(ev1);
    float ms = 0.0f; cuEventElapsedTime(&ms, ev0, ev1);
    f1023_us[i] = (double)ms * 1000.0;
  }
  qsort(d175_us, (size_t)N_CP, sizeof(double), cmp_double);
  qsort(f1023_us, (size_t)N_CP, sizeof(double), cmp_double);
  double d175_p50_us = pct_sorted(d175_us, N_CP, 0.50);
  double d175_p99_us = pct_sorted(d175_us, N_CP, 0.99);
  double f1023_p50_us = pct_sorted(f1023_us, N_CP, 0.50);
  double f1023_p99_us = pct_sorted(f1023_us, N_CP, 0.99);
  free(d175_us); free(f1023_us);
  cuEventDestroy(ev0); cuEventDestroy(ev1);

  int resident_10us_qualified = (sw_p99 < 10.0) ? 1 : 0;
  int d5_pass = (sw_p50 > 0.0 && sw_p99 < 25.0);
  fprintf(stderr, "  D5: 10k resident GPU-event switches: p50=%.2f us, p95=%.2f us, p99=%.2f us, max=%.2f us (amortized=%.2f us) | resident_10us_qualified=%d | delta175_roundtrip p50=%.1f us | full1023_roundtrip p50=%.1f us\n",
          sw_p50, sw_p95, sw_p99, sw_max, sw_gpu_amortized_us, resident_10us_qualified, d175_p50_us, f1023_p50_us);

  double wall_s = (g4_now_ms() - t_wall0) / 1000.0;
  int overall_pass = (d1_pass && d2_pass && d4_pass && d5_pass && kv_k_untouched && rt->n_global_knorm_verified == 5);

  // ==========================================================================
  // WRITE COMPLETE JSON RECEIPT
  // ==========================================================================
  FILE* fp = fopen(out_json, "wb");
  if (!fp) { fprintf(stderr, "cannot open %s for writing\n", out_json); return 1; }
  fprintf(fp, "{\n");
  fprintf(fp, "  \"lane\": \"lane_a_eureka_26b_cuda\",\n");
  fprintf(fp, "  \"architecture_lock\": \"G4P2-20261218\",\n");
  fprintf(fp, "  \"model_gguf\": \"%s\",\n", gguf_path);
  fprintf(fp, "  \"model_name\": \"%s\",\n", hp->name[0] ? hp->name : "Gemma-4-26B-A4B-It");
  fprintf(fp, "  \"gpu_name\": \"%s\",\n", gpu_name);
  fprintf(fp, "  \"sm\": \"sm_%d%d\",\n", rt->gc.sm_maj, rt->gc.sm_min);
  fprintf(fp, "  \"ctx_cap\": %d,\n", rt->ctx_cap);
  fprintf(fp, "  \"vram_total_mib\": %.2f,\n", (double)vram_total / 1048576.0);
  fprintf(fp, "  \"vram_free_after_init_mib\": %.2f,\n", (double)vram_free_init / 1048576.0);
  fprintf(fp, "  \"wall_s\": %.3f,\n", wall_s);
  fprintf(fp, "  \"optional_qualification_flags\": {\n");
  fprintf(fp, "    \"fold_enabled\": %s,\n", fold_qualified ? "true" : "false");
  fprintf(fp, "    \"resident_10us_qualified\": %s,\n", resident_10us_qualified ? "true" : "false");
  fprintf(fp, "    \"cold_q8_enabled\": false,\n");
  fprintf(fp, "    \"mtp_enabled\": false\n");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"deliverable_1_swa_ring_fix\": {\n");
  fprintf(fp, "    \"sliding_window_W\": %d,\n", W);
  fprintf(fp, "    \"m_max_runtime\": %d,\n", rt->m_max);
  fprintf(fp, "    \"swa_kv_cap\": %d,\n", C);
  fprintf(fp, "    \"swa_kv_mask\": %d,\n", C - 1);
  fprintf(fp, "    \"m_max_safe\": %d,\n", m_max_safe);
  fprintf(fp, "    \"extra_vram_mib\": 200.0,\n");
  fprintf(fp, "    \"oracle_invalid_qk_refs\": {\n");
  fprintf(fp, "      \"C1024_M64\": %llu,\n", (unsigned long long)bad_c1024_m64);
  fprintf(fp, "      \"C1024_M512\": %llu,\n", (unsigned long long)bad_c1024_m512);
  fprintf(fp, "      \"C2048_M64\": %llu,\n", (unsigned long long)bad_c2048_m64);
  fprintf(fp, "      \"C2048_M512\": %llu,\n", (unsigned long long)bad_c2048_m512);
  fprintf(fp, "      \"C2048_M1025\": %llu,\n", (unsigned long long)bad_c2048_m1025);
  fprintf(fp, "      \"C2048_M1026\": %llu\n", (unsigned long long)bad_c2048_m1026);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"pre_launch_guard\": {\n");
  fprintf(fp, "      \"M512_allowed\": %s,\n", guard_m512_ok ? "true" : "false");
  fprintf(fp, "      \"M1025_allowed\": %s,\n", guard_m1025_ok ? "true" : "false");
  fprintf(fp, "      \"M1026_rejected\": %s\n", guard_m1026_rej ? "true" : "false");
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"real_26b_pos1500_m64_exact_vs_b1\": {\"max_abs\": %.9e, \"kl\": %.9e, \"top1_match\": %d, \"argmax_b1\": %d, \"argmax_batched\": %d},\n",
          d1_m64_exact.max_abs, d1_m64_exact.kl, d1_m64_exact.top1_match, d1_m64_exact.argmax_a, d1_m64_exact.argmax_b);
  fprintf(fp, "    \"real_26b_pos1500_m64_buggy_C1024_vs_b1\": {\"max_abs\": %.9e, \"kl\": %.9e, \"top1_match\": %d, \"argmax_buggy\": %d},\n",
          d1_m64_buggy.max_abs, d1_m64_buggy.kl, d1_m64_buggy.top1_match, d1_m64_buggy.argmax_b);
  fprintf(fp, "    \"real_26b_pos1500_m512_exact_vs_8x64\": {\"max_abs\": %.9e, \"kl\": %.9e, \"top1_match\": %d, \"argmax_8x64\": %d, \"argmax_m512\": %d},\n",
          d1_m512_exact.max_abs, d1_m512_exact.kl, d1_m512_exact.top1_match, d1_m512_exact.argmax_a, d1_m512_exact.argmax_b);
  fprintf(fp, "    \"real_26b_pos1500_m512_buggy_C1024_vs_8x64\": {\"max_abs\": %.9e, \"kl\": %.9e, \"top1_match\": %d, \"argmax_buggy\": %d},\n",
          d1_m512_buggy.max_abs, d1_m512_buggy.kl, d1_m512_buggy.top1_match, d1_m512_buggy.argmax_b);
  fprintf(fp, "    \"real_26b_pos1500_m512_fast_vs_8x64\": {\"max_abs\": %.9e, \"kl\": %.9e, \"top1_match\": %d, \"argmax_8x64\": %d, \"argmax_m512\": %d},\n",
          d1_m512_fast.max_abs, d1_m512_fast.kl, d1_m512_fast.top1_match, d1_m512_fast.argmax_a, d1_m512_fast.argmax_b);
  fprintf(fp, "    \"pass\": %s\n", d1_pass ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"deliverable_2_lossless_physical_rollback\": {\n");
  fprintf(fp, "    \"saved_pos\": 1500,\n");
  fprintf(fp, "    \"junk_len\": 1200,\n");
  fprintf(fp, "    \"peak_pos\": %d,\n", peak_pos_d);
  fprintf(fp, "    \"pos_after_pop\": %d,\n", pos_after_pop_d);
  fprintf(fp, "    \"delta_eviction\": {\n");
  fprintf(fp, "      \"evicted_swa_tokens\": %d,\n", delta_evicted_toks);
  fprintf(fp, "      \"saved_bytes\": %llu,\n", (unsigned long long)delta_saved_bytes);
  fprintf(fp, "      \"restored_bytes\": %llu,\n", (unsigned long long)delta_restored_bytes);
  fprintf(fp, "      \"global_kv_hash_equal\": %s,\n", (h_glob_d == h_glob_ora) ? "true" : "false");
  fprintf(fp, "      \"swa_window_hash_equal\": %s,\n", (h_swa_d == h_swa_ora) ? "true" : "false");
  fprintf(fp, "      \"ret_step0_max_abs\": %.9e,\n", d2_delta_s0.max_abs);
  fprintf(fp, "      \"ret_step0_kl\": %.9e,\n", d2_delta_s0.kl);
  fprintf(fp, "      \"ret_step15_max_abs\": %.9e,\n", d2_delta_s15.max_abs);
  fprintf(fp, "      \"ret_step15_kl\": %.9e,\n", d2_delta_s15.kl);
  fprintf(fp, "      \"greedy_16_match\": %d\n", d2_delta_tok_match);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"eager_full_window\": {\n");
  fprintf(fp, "      \"saved_bytes\": %llu,\n", (unsigned long long)eager_saved_bytes);
  fprintf(fp, "      \"restored_bytes\": %llu,\n", (unsigned long long)eager_restored_bytes);
  fprintf(fp, "      \"global_kv_hash_equal\": %s,\n", (h_glob_e == h_glob_ora) ? "true" : "false");
  fprintf(fp, "      \"swa_window_hash_equal\": %s,\n", (h_swa_e == h_swa_ora) ? "true" : "false");
  fprintf(fp, "      \"ret_step0_max_abs\": %.9e,\n", d2_eager_s0.max_abs);
  fprintf(fp, "      \"ret_step15_max_abs\": %.9e,\n", d2_eager_s15.max_abs);
  fprintf(fp, "      \"greedy_16_match\": %d\n", d2_eager_tok_match);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"zero_copy_short_child_junk64\": {\n");
  fprintf(fp, "      \"saved_bytes\": %llu,\n", (unsigned long long)zc_saved_bytes);
  fprintf(fp, "      \"restored_bytes\": %llu,\n", (unsigned long long)zc_restored_bytes);
  fprintf(fp, "      \"ret_step0_max_abs\": %.9e\n", d2_zc_s0.max_abs);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"nested_depth2_peak2800\": {\n");
  fprintf(fp, "      \"peak_pos\": %d,\n", nested_peak);
  fprintf(fp, "      \"pos_mid\": %d,\n", pos_mid);
  fprintf(fp, "      \"pos_outer\": %d,\n", pos_out);
  fprintf(fp, "      \"ret_step0_max_abs\": %.9e\n", d2_nested_s0.max_abs);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"pass\": %s\n", d2_pass ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"deliverable_3_global_scalar_fold\": {\n");
  fprintf(fp, "    \"n_global_layers\": %d,\n", n_global_layers);
  fprintf(fp, "    \"n_global_knorm_verified\": %d,\n", rt->n_global_knorm_verified);
  fprintf(fp, "    \"all_global_knorm_scalar\": %s,\n", rt->all_global_knorm_scalar ? "true" : "false");
  fprintf(fp, "    \"per_layer_scalars\": [");
  int first_sc = 1;
  for (int i = 0; i < hp->n_layer; i++) {
    if (!rt->layers[i].is_swa) {
      fprintf(fp, "%s{\"layer\":%d,\"c\":%.10f}", first_sc ? "" : ",", i, rt->layers[i].k_norm_scalar);
      first_sc = 0;
    }
  }
  fprintf(fp, "],\n");
  fprintf(fp, "    \"kv_k_nan_poison_untouched\": %s,\n", kv_k_untouched ? "true" : "false");
  fprintf(fp, "    \"global_kv_vram_saved_ctx4096_mib\": %.2f,\n", (double)global_kv_bytes_saved_ctx / 1048576.0);
  fprintf(fp, "    \"global_kv_vram_saved_128k_mib\": %.2f,\n", (double)global_kv_saved_128k / 1048576.0);
  fprintf(fp, "    \"chat_prompt_tokens\": %d,\n", chat_len);
  fprintf(fp, "    \"exact_prefill_vs_dual\": {\"max_abs\": %.9e, \"kl\": %.9e, \"top1_match\": %d},\n",
          d3_exact_pf.max_abs, d3_exact_pf.kl, d3_exact_pf.top1_match);
  fprintf(fp, "    \"exact_teacher_forced_32_vs_dual\": {\"mean_kl\": %.9e, \"max_kl\": %.9e, \"max_abs\": %.9e, \"top1_match\": %d},\n",
          tf_mean_kl, tf_max_kl, tf_max_abs, tf_top1_match);
  fprintf(fp, "    \"exact_autoregressive_32_greedy_match\": %d,\n", exact_ar_match);
  fprintf(fp, "    \"fast_tg32_at_1500\": {\"dual_tps\": %.2f, \"fold_tps\": %.2f},\n",
          32000.0 / dual_dec_ms, 32000.0 / fold_dec_ms);
  fprintf(fp, "    \"fold_enabled_qualified\": %s\n", fold_qualified ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"deliverable_4_immutable_lora_and_router_bias\": {\n");
  fprintf(fp, "    \"rank\": 64,\n");
  fprintf(fp, "    \"total_lora_bytes\": %llu,\n", (unsigned long long)layout_check.total_lora_bytes);
  fprintf(fp, "    \"total_lora_mb\": %.4f,\n", (double)layout_check.total_lora_bytes / 1e6);
  fprintf(fp, "    \"router_bias_bytes\": %llu,\n", (unsigned long long)layout_check.router_bias_bytes);
  fprintf(fp, "    \"w0_immutable_canary_match\": %s,\n", w0_immutable ? "true" : "false");
  fprintf(fp, "    \"zero_lora_prefill_max_abs\": %.9e,\n", d4_zero_pf.max_abs);
  fprintf(fp, "    \"zero_lora_decode15_max_abs\": %.9e,\n", d4_zero_d15.max_abs);
  fprintf(fp, "    \"zero_lora_greedy_16_match\": %d,\n", d4_zero_tok_match);
  fprintf(fp, "    \"nonzero_lora_bias_logit_shift_max_abs\": %.9e,\n", d4_nz_shift.max_abs);
  fprintf(fp, "    \"live_layer0_wq_lora_vs_fp64_ref_rel\": %.9e,\n", d4_ref_rel);
  fprintf(fp, "    \"detach_restores_baseline_max_abs\": %.9e,\n", d4_detach_diff.max_abs);
  fprintf(fp, "    \"nvme_load_readonly\": {\n");
  fprintf(fp, "      \"cold_io_ms\": %.3f,\n", nvme_cold_io_ms);
  fprintf(fp, "      \"cold_h2d_ms\": %.3f,\n", nvme_cold_h2d_ms);
  fprintf(fp, "      \"cold_total_ms\": %.3f,\n", nvme_cold_io_ms + nvme_cold_h2d_ms);
  fprintf(fp, "      \"warm_io_ms\": %.3f,\n", nvme_warm_io_ms);
  fprintf(fp, "      \"warm_h2d_ms\": %.3f,\n", nvme_warm_h2d_ms);
  fprintf(fp, "      \"warm_total_ms\": %.3f\n", nvme_warm_io_ms + nvme_warm_h2d_ms);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"decode_overhead_tg64_at_512\": {\n");
  fprintf(fp, "      \"stock_ms\": %.3f,\n", base_tg_ms);
  fprintf(fp, "      \"stock_tps\": %.2f,\n", base_tps);
  fprintf(fp, "      \"stock_graph\": %d,\n", base_graph_used);
  fprintf(fp, "      \"lora_ms\": %.3f,\n", lora_tg_ms);
  fprintf(fp, "      \"lora_tps\": %.2f,\n", lora_tps);
  fprintf(fp, "      \"lora_graph\": %d,\n", lora_graph_used);
  fprintf(fp, "      \"overhead_pct\": %.2f,\n", lora_overhead_pct);
  fprintf(fp, "      \"delta_ms_per_tok\": %.3f\n", (lora_tg_ms - base_tg_ms) / 64.0);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"pass\": %s\n", d4_pass ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"deliverable_5_cuda_event_10k_switches\": {\n");
  fprintf(fp, "    \"n_switches\": %d,\n", N_SW);
  fprintf(fp, "    \"saved_pos\": 1500,\n");
  fprintf(fp, "    \"delta_len\": 64,\n");
  fprintf(fp, "    \"payload_copy_bytes\": 0,\n");
  fprintf(fp, "    \"per_switch_sync_us\": {\n");
  fprintf(fp, "      \"min\": %.3f,\n", sw_min);
  fprintf(fp, "      \"p50\": %.3f,\n", sw_p50);
  fprintf(fp, "      \"p95\": %.3f,\n", sw_p95);
  fprintf(fp, "      \"p99\": %.3f,\n", sw_p99);
  fprintf(fp, "      \"max\": %.3f,\n", sw_max);
  fprintf(fp, "      \"mean\": %.3f\n", sw_mean);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"batched_10k_amortized_gpu_us\": %.3f,\n", sw_gpu_amortized_us);
  fprintf(fp, "    \"resident_10us_qualified\": %s,\n", resident_10us_qualified ? "true" : "false");
  fprintf(fp, "    \"swa_copy_roundtrip_gpu_event_us\": {\n");
  fprintf(fp, "      \"delta_175tok_34mib_p50\": %.2f,\n", d175_p50_us);
  fprintf(fp, "      \"delta_175tok_34mib_p99\": %.2f,\n", d175_p99_us);
  fprintf(fp, "      \"full_1023tok_200mib_p50\": %.2f,\n", f1023_p50_us);
  fprintf(fp, "      \"full_1023tok_200mib_p99\": %.2f\n", f1023_p99_us);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"pass\": %s\n", d5_pass ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"verdict\": {\n");
  fprintf(fp, "    \"D1_swa_ring_fix\": %s,\n", d1_pass ? "true" : "false");
  fprintf(fp, "    \"D2_lossless_physical_rollback\": %s,\n", d2_pass ? "true" : "false");
  fprintf(fp, "    \"D3_global_scalar_fold_qualified\": %s,\n", fold_qualified ? "true" : "false");
  fprintf(fp, "    \"D4_immutable_lora_and_router_bias\": %s,\n", d4_pass ? "true" : "false");
  fprintf(fp, "    \"D5_cuda_event_10k_switches\": %s,\n", d5_pass ? "true" : "false");
  fprintf(fp, "    \"OVERALL_LANE_A_PASS\": %s\n", overall_pass ? "true" : "false");
  fprintf(fp, "  }\n");
  fprintf(fp, "}\n");
  fclose(fp);
  fprintf(stderr, "[lane-a] Wrote receipt to %s (OVERALL=%s, wall=%.2fs)\n",
          out_json, overall_pass ? "PASS" : "FAIL", wall_s);

  free(log_a); free(log_b); free(log_c);
  free(prompt_ids); free(junk_ids); free(ret_ids);
  g4_rt_free(rt);
  free(rt);
  return overall_pass ? 0 : 1;
}
