// tests/test_gemma4_minsky_cuda.c — Lane A (Step 1) Native 26B-A4B Eureka CUDA Gate 0 Verification & Benchmark Suite
// Proves all 5 Lane A deliverables on real Gemma-4-26B-A4B weights on RTX 3090 in a single model load:
//   1. W - 1 + M SWA Ring Fix (kv_cap = next_pow2(min(ctx_cap, W - 1 + m_max)), C=2048 -> M_max_safe=1025, checked overflow guards)
//   2. Real 26B-A4B Lossless Physical PUSH(1500) -> junk(1200) -> POP -> RET Rollback
//      (full native W=1024 window [476,1500), 176 delta rows = 36,044,800 B, 1024 eager rows = 209,715,200 B,
//       exact J=1024/1025 boundary, nested inner eviction > 1024 + intermediate KV hash, 16-step TF + AR RET)
//   3. Real-Weight Scalar-Folded Single-Buffer Global K=V Qualification (with host-verified NaN-poisoned kv_k proof!)
//   4. Immutable W_0 Shared-LoRA (r=64, 148,684,800 B) + 7,680 B Pre-Softmax Router Bias b_f
//      (actual Layer-0 input additive FP64 ref, Lane B pre-scaled export dir + G4LA converter, NaN fail-closed, NVMe & tok/s)
//   5. Synchronized Dual-Domain (CUDA-Event + Host-Wall) 10,000-Switch Separate PUSH & POP Benchmark + Live Graph Continuation
//
// Also supports `--memcheck-smoke` for attributable real-weight `compute-sanitizer --tool memcheck --error-exitcode 97`
// and `--sanitizer-meta <json>` to embed retained sanitizer evidence & executable provenance into the JSON receipt.
//
// Compile ONLY to scratch (/tmp/eureka-gemma4-minsky/test_gemma4_minsky_cuda), NEVER inside source worktree!

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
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
  double min_us, p50_us, p95_us, p99_us, max_us, mean_us;
} LatencyStats;

static LatencyStats summarize_latency(double* samples, int n, double sum) {
  LatencyStats s;
  memset(&s, 0, sizeof s);
  if (n <= 0) return s;
  qsort(samples, (size_t)n, sizeof(double), cmp_double);
  s.min_us  = samples[0];
  s.p50_us  = pct_sorted(samples, n, 0.50);
  s.p95_us  = pct_sorted(samples, n, 0.95);
  s.p99_us  = pct_sorted(samples, n, 0.99);
  s.max_us  = samples[n - 1];
  s.mean_us = sum / (double)n;
  return s;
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

// B2: Hashes the FULL native completed SWA window [max(0, pos_end - W), pos_end) = W rows!
static uint64_t hash_swa_window(const G4Runtime* rt, int pos_end) {
  int W = rt->meta.hp.sliding_window;
  int lo = (W > 0 && pos_end > W) ? (pos_end - W) : 0;
  int n_tok = pos_end - lo;
  if (n_tok <= 0) return 0;
  uint64_t h = 14695981039346656037ull;
  size_t ring_sz = (size_t)rt->swa_kv_cap * (size_t)rt->swa_row_bytes;
  uint8_t* buf = (uint8_t*)malloc(ring_sz);
  if (!buf) abort();
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { free(buf); abort(); }
  for (int si = 0; si < rt->n_swa_layers; si++) {
    const G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
    for (int kv = 0; kv < 2; kv++) {
      CUdeviceptr dp = (kv == 0) ? L->kv_k : L->kv_v;
      if (cuMemcpyDtoH(buf, dp, ring_sz) != CUDA_SUCCESS) { free(buf); abort(); }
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
  uint64_t bad = 0;
  int w_lo = pos0, w_hi = pos0 + M - 1;
  for (int m = 0; m < M; m++) {
    int q = pos0 + m;
    int k0 = (q >= W) ? (q - W + 1) : 0;
    for (int k = k0; k <= q; k++) {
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

static int write_exact_file(const char* path, const void* buf, size_t nbytes) {
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) return -1;
  const uint8_t* p = (const uint8_t*)buf;
  size_t rem = nbytes;
  while (rem > 0) {
    ssize_t w = write(fd, p, rem > (16u << 20) ? (16u << 20) : rem);
    if (w <= 0) { close(fd); return -1; }
    p += w;
    rem -= (size_t)w;
  }
  close(fd);
  return 0;
}

// Writes an exact Lane B `export_eureka_flat_binaries()` directory with pre-scaled B_scaled = B * (alpha/r)
// and full per-tensor offset manifest for end-to-end B6 verification!
static int write_lane_b_export_dir(
    const char* dir_path, const G4Runtime* rt, const G4LoraAdapter* layout,
    int rank, float alpha, const uint16_t* h_lora_prescaled, const uint16_t* h_bias_bf16) {
  static const char* k_proj_names[G4_LORA_N_PROJS] = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
  };
  g4_mkdirs(dir_path);
  char mpath[4096], lpath[4096], bpath[4096];
  if (snprintf(mpath, sizeof mpath, "%s/manifest.json", dir_path) >= (int)sizeof mpath ||
      snprintf(lpath, sizeof lpath, "%s/lora_bf16.bin", dir_path) >= (int)sizeof lpath ||
      snprintf(bpath, sizeof bpath, "%s/router_bias_bf16.bin", dir_path) >= (int)sizeof bpath) {
    return -1;
  }
  if (write_exact_file(lpath, h_lora_prescaled, (size_t)layout->total_lora_bytes) != 0) return -1;
  if (h_bias_bf16 && write_exact_file(bpath, h_bias_bf16, (size_t)layout->router_bias_bytes) != 0) return -1;

  FILE* mf = fopen(mpath, "wb");
  if (!mf) return -1;
  double scaling = (double)alpha / (double)rank;
  fprintf(mf, "{\n");
  fprintf(mf, "  \"format\": \"eureka_gemma4_26b_shared_lora_bf_v1\",\n");
  fprintf(mf, "  \"base_model\": \"google/gemma-4-26B-A4B-it\",\n");
  fprintf(mf, "  \"lora_r\": %d,\n", rank);
  fprintf(mf, "  \"lora_alpha\": %.6f,\n", (double)alpha);
  fprintf(mf, "  \"pre_applied_scaling_in_B\": %.6f,\n", scaling);
  fprintf(mf, "  \"lora_param_count\": %llu,\n", (unsigned long long)(layout->total_lora_bytes / 2ull));
  fprintf(mf, "  \"lora_bf16_bytes\": %llu,\n", (unsigned long long)layout->total_lora_bytes);
  fprintf(mf, "  \"tensors\": [\n");
  int first = 1;
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    for (int p = 0; p < G4_LORA_N_PROJS; p++) {
      if (layout->proj[il][p].in_dim <= 0) continue;
      const char* blk = (p < 4) ? "self_attn" : "mlp";
      uint64_t a_off = (uint64_t)layout->proj[il][p].A;
      uint64_t a_nb  = (uint64_t)rank * (uint64_t)layout->proj[il][p].in_dim * 2ull;
      uint64_t b_off = (uint64_t)layout->proj[il][p].B;
      uint64_t b_nb  = (uint64_t)layout->proj[il][p].out_dim * (uint64_t)rank * 2ull;
      fprintf(mf, "%s    {\"layer\":%d,\"block\":\"%s\",\"proj\":\"%s\",\"matrix\":\"A\",\"shape\":[%d,%d],\"bf16_offset\":%llu,\"bf16_nbytes\":%llu}",
              first ? "" : ",\n", il, blk, k_proj_names[p], rank, layout->proj[il][p].in_dim,
              (unsigned long long)a_off, (unsigned long long)a_nb);
      first = 0;
      fprintf(mf, ",\n    {\"layer\":%d,\"block\":\"%s\",\"proj\":\"%s\",\"matrix\":\"B_scaled\",\"shape\":[%d,%d],\"bf16_offset\":%llu,\"bf16_nbytes\":%llu}",
              il, blk, k_proj_names[p], layout->proj[il][p].out_dim, rank,
              (unsigned long long)b_off, (unsigned long long)b_nb);
    }
  }
  fprintf(mf, "\n  ]\n}\n");
  fclose(mf);
  return 0;
}

static void cleanup_lane_b_export_dir(const char* dir_path) {
  char p[4096];
  snprintf(p, sizeof p, "%s/manifest.json", dir_path);        unlink(p);
  snprintf(p, sizeof p, "%s/lora_bf16.bin", dir_path);        unlink(p);
  snprintf(p, sizeof p, "%s/router_bias_bf16.bin", dir_path); unlink(p);
  rmdir(dir_path);
}

// B8: Real-weight 26B-A4B memcheck workload exercising every modified CUDA kernel path cleanly
// under `compute-sanitizer --tool memcheck --error-exitcode 97`!
static int run_memcheck_smoke(const char* gguf_path, int ctx_cap) {
  int rc = 1;
  G4Runtime* rt = NULL;
  float* logits_h = NULL;
  int32_t* pids = NULL;
  uint16_t* h_lora = NULL;
  uint16_t* h_bias = NULL;
  G4LoraAdapter ad;
  memset(&ad, 0, sizeof ad);
  const char* lb_dir = "/var/tmp/eureka-gemma4-minsky/memcheck_lane_b";

  fprintf(stderr, "[memcheck-smoke] Loading real 26B-A4B %s (ctx=%d)...\n", gguf_path, ctx_cap);
  rt = (G4Runtime*)calloc(1, sizeof(G4Runtime));
  if (!rt) { fprintf(stderr, "[memcheck-smoke] oom rt\n"); goto cleanup; }
  char err[256] = {0};
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, /*exact=*/0, /*no_graph=*/0, /*no_bp3=*/1, /*fold=*/0, err, sizeof err) != 0) {
    fprintf(stderr, "[memcheck-smoke] init failed: %s\n", err);
    goto cleanup;
  }
  int V = rt->meta.hp.n_vocab;
  logits_h = (float*)malloc((size_t)V * sizeof(float));
  pids = (int32_t*)malloc(256 * sizeof(int32_t));
  if (!logits_h || !pids) { fprintf(stderr, "[memcheck-smoke] oom host\n"); goto cleanup; }
  build_real_prompt_ids(rt, pids, 256, 0x20261218u);

  // 1. Batched fast prefill (M=32 -> IMMA, TC-FA2, g4_geglu_mul_inplace, g4_router_topk8_w32) + graph decode (M=1)
  int32_t tok = 0;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, pids, 32, &tok, logits_h) != 0) { fprintf(stderr, "[memcheck-smoke] fast prefill fail\n"); goto cleanup; }
  if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) { fprintf(stderr, "[memcheck-smoke] fast graph dec fail\n"); goto cleanup; }

  // 2. Physical PUSH (eager=1 exercises g4_swa_ring_copy_batch save & restore + g4_set_pos_and_frame!) -> junk -> POP -> RET
  int fid = 0;
  uint64_t rb = 0;
  if (g4_minsky_push(rt, /*eager=*/1, &fid) != 0) { fprintf(stderr, "[memcheck-smoke] eager push fail\n"); goto cleanup; }
  if (g4_prefill_ids(rt, pids + 64, 16, &tok, NULL) != 0) { fprintf(stderr, "[memcheck-smoke] junk prefill fail\n"); goto cleanup; }
  if (g4_minsky_pop(rt, &rb) != 0) { fprintf(stderr, "[memcheck-smoke] pop fail\n"); goto cleanup; }
  if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) { fprintf(stderr, "[memcheck-smoke] post-pop graph dec fail\n"); goto cleanup; }

  // 3. Exact FP32 prefill (M=8) + Scalar-Folded single-buffer global K=V (with NaN-poisoned kv_k!)
  if (g4_rt_set_exact_mode(rt, 1, NULL, 0) != 0) { fprintf(stderr, "[memcheck-smoke] set_exact_mode(1) fail\n"); goto cleanup; }
  if (g4_rt_set_fold_mode(rt, 1) != 0) { fprintf(stderr, "[memcheck-smoke] fold mode fail\n"); goto cleanup; }
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    if (!rt->layers[i].is_swa) {
      size_t gb = (size_t)rt->layers[i].kv_cap * (size_t)rt->layers[i].n_kv * (size_t)rt->layers[i].head_dim * 2u;
      if (cuMemsetD16Async(rt->layers[i].kv_k, 0x7E00u, gb / 2u, rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
    }
  }
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, pids, 8, &tok, logits_h) != 0) { fprintf(stderr, "[memcheck-smoke] folded exact pf fail\n"); goto cleanup; }
  if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) { fprintf(stderr, "[memcheck-smoke] folded exact dec fail\n"); goto cleanup; }
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    if (!rt->layers[i].is_swa) {
      size_t gb = (size_t)rt->layers[i].kv_cap * (size_t)rt->layers[i].n_kv * (size_t)rt->layers[i].head_dim * 2u;
      if (cuMemsetD8Async(rt->layers[i].kv_k, 0, gb, rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
    }
  }
  if (g4_rt_set_fold_mode(rt, 0) != 0) goto cleanup;

  // 4. Immutable W_0 Shared-LoRA (r=64, 148.685 MB) + 7,680 B b_f loaded via Lane B flat export dir:
  //    Exercises g4_lora_a_bf16, g4_lora_b_bf16, g4_geglu_mul_inplace, g4_shexp_gu_geglu_f32_m1_lora, g4_router_topk8_bias_w32!
  if (g4_rt_set_exact_mode(rt, 0, NULL, 0) != 0) goto cleanup;
  G4LoraAdapter lay;
  if (g4_lora_calc_layout(rt, 64, &lay) != 0) goto cleanup;
  h_lora = (uint16_t*)calloc((size_t)(lay.total_lora_bytes / 2ull), sizeof(uint16_t));
  h_bias = (uint16_t*)calloc((size_t)(lay.router_bias_bytes / 2ull), sizeof(uint16_t));
  if (!h_lora || !h_bias) goto cleanup;
  uint32_t rng = 0x51a7beefu;
  for (size_t i = 0; i < (size_t)(lay.total_lora_bytes / 2ull); i += 17) {
    rng = rng * 1664525u + 1013904223u;
    h_lora[i] = g4_host_f2bf16(((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.0001f);
  }
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    h_bias[il * rt->meta.hp.n_expert + 0] = g4_host_f2bf16(+0.15f);
    h_bias[il * rt->meta.hp.n_expert + 1] = g4_host_f2bf16(-0.15f);
  }
  if (write_lane_b_export_dir(lb_dir, rt, &lay, 64, 128.0f, h_lora, h_bias) != 0) {
    fprintf(stderr, "[memcheck-smoke] write_lane_b_export_dir fail\n");
    goto cleanup;
  }
  if (g4_lora_load_lane_b_dir(lb_dir, rt, &ad, NULL, NULL) != 0) {
    fprintf(stderr, "[memcheck-smoke] g4_lora_load_lane_b_dir fail\n");
    goto cleanup;
  }
  cleanup_lane_b_export_dir(lb_dir);
  g4_rt_attach_lora(rt, &ad);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, pids, 16, &tok, logits_h) != 0) { fprintf(stderr, "[memcheck-smoke] lora pf fail\n"); goto cleanup; }
  if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) { fprintf(stderr, "[memcheck-smoke] lora dec0 fail\n"); goto cleanup; }
  if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) { fprintf(stderr, "[memcheck-smoke] lora dec1 fail\n"); goto cleanup; }

  // 5. Resident device-visible state switch + graph decode check
  if (g4_minsky_push(rt, 0, &fid) != 0 ||
      g4_minsky_set_device_state(rt, rt->pos + 8, fid) != 0 ||
      g4_minsky_pop(rt, &rb) != 0 ||
      g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) {
    fprintf(stderr, "[memcheck-smoke] resident switch fail\n");
    goto cleanup;
  }
  g4_rt_detach_lora(rt);

  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  fprintf(stderr, "[memcheck-smoke] PASS: all real-26B-A4B paths (fast+exact+SWA+PUSH/POP+folded_K=V+LoRA_r64+b_f+LaneB+graph) completed cleanly!\n");
  rc = 0;

cleanup:
  cleanup_lane_b_export_dir(lb_dir);
  g4_lora_free(&ad);
  free(h_lora);
  free(h_bias);
  free(pids);
  free(logits_h);
  if (rt) { g4_rt_free(rt); free(rt); }
  return rc;
}

static void write_latency_json(FILE* fp, const char* indent, const LatencyStats* s) {
  fprintf(fp, "%s\"min\": %.3f,\n",  indent, s->min_us);
  fprintf(fp, "%s\"p50\": %.3f,\n",  indent, s->p50_us);
  fprintf(fp, "%s\"p95\": %.3f,\n",  indent, s->p95_us);
  fprintf(fp, "%s\"p99\": %.3f,\n",  indent, s->p99_us);
  fprintf(fp, "%s\"max\": %.3f,\n",  indent, s->max_us);
  fprintf(fp, "%s\"mean\": %.3f\n",  indent, s->mean_us);
}

int main(int argc, char** argv) {
  const char* gguf_path = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
  const char* out_json  = "/home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json";
  const char* sanitizer_meta_path = NULL;
  int ctx_cap = 4096;
  int memcheck_smoke = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--gguf") && i + 1 < argc) gguf_path = argv[++i];
    else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_json = argv[++i];
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--sanitizer-meta") && i + 1 < argc) sanitizer_meta_path = argv[++i];
    else if (!strcmp(argv[i], "--memcheck-smoke")) memcheck_smoke = 1;
  }

  if (memcheck_smoke) {
    return run_memcheck_smoke(gguf_path, ctx_cap);
  }

  // B8: All resources declared upfront and freed via single `goto cleanup;` -> 0 early-exit leaks!
  int exit_rc = 1;
  G4Runtime* rt = NULL;
  float *log_a = NULL, *log_b = NULL, *log_c = NULL, *log_d15 = NULL, *log_z15 = NULL;
  float *log_p1500_ora = NULL, *log_unscaled = NULL;
  float **ora_tf_ret = NULL;
  float **dual_tf_logits = NULL;
  int32_t *prompt_ids = NULL, *junk_ids = NULL, *ret_ids = NULL;
  uint16_t *h_lora_unscaled = NULL, *h_lora_prescaled = NULL, *h_bias_zero = NULL;
  float *hx_l0 = NULL, *hy_base = NULL, *hy_adapted = NULL;
  uint16_t *hA0 = NULL, *hB0 = NULL;
  double *push_ev_us = NULL, *pop_ev_us = NULL, *push_wall_us = NULL, *pop_wall_us = NULL;
  double *d176_us = NULL, *f1024_us = NULL;
  char* sanitizer_meta_txt = NULL;
  CUevent ev0 = NULL, ev1 = NULL;
  G4LoraAdapter ad_zero, ad_nz, ad_unsc, ad_laneb, ad_conv, ad_dbl;
  memset(&ad_zero, 0, sizeof ad_zero);
  memset(&ad_nz,   0, sizeof ad_nz);
  memset(&ad_unsc, 0, sizeof ad_unsc);
  memset(&ad_laneb, 0, sizeof ad_laneb);
  memset(&ad_conv, 0, sizeof ad_conv);
  memset(&ad_dbl,  0, sizeof ad_dbl);
  const char* nvme_adapter_path = "/var/tmp/eureka-gemma4-minsky/adapter_r64_bf16.g4la";
  const char* lane_b_dir        = "/var/tmp/eureka-gemma4-minsky/lane_b_export";
  const char* lane_b_g4la_path  = "/var/tmp/eureka-gemma4-minsky/lane_b_converted.g4la";

  double t_wall0 = g4_now_ms();
  rt = (G4Runtime*)calloc(1, sizeof(G4Runtime));
  if (!rt) { fprintf(stderr, "oom rt\n"); goto cleanup; }
  char err[256] = {0};
  fprintf(stderr, "[lane-a] Loading %s (ctx=%d)...\n", gguf_path, ctx_cap);
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, /*exact=*/0, /*no_graph=*/0, /*no_bp3=*/1, /*fold=*/0, err, sizeof err) != 0) {
    fprintf(stderr, "[lane-a] init failed: %s\n", err);
    goto cleanup;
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

  log_a = (float*)malloc((size_t)V * sizeof(float));
  log_b = (float*)malloc((size_t)V * sizeof(float));
  log_c = (float*)malloc((size_t)V * sizeof(float));
  log_d15 = (float*)malloc((size_t)V * sizeof(float));
  log_z15 = (float*)malloc((size_t)V * sizeof(float));
  log_p1500_ora = (float*)malloc((size_t)V * sizeof(float));
  log_unscaled = (float*)malloc((size_t)V * sizeof(float));
  prompt_ids = (int32_t*)malloc(4096 * sizeof(int32_t));
  junk_ids   = (int32_t*)malloc(2048 * sizeof(int32_t));
  ret_ids    = (int32_t*)malloc(64 * sizeof(int32_t));
  ora_tf_ret = (float**)calloc(16, sizeof(float*));
  dual_tf_logits = (float**)calloc(32, sizeof(float*));
  if (!log_a || !log_b || !log_c || !log_d15 || !log_z15 || !log_p1500_ora || !log_unscaled ||
      !prompt_ids || !junk_ids || !ret_ids || !ora_tf_ret || !dual_tf_logits) {
    fprintf(stderr, "oom host buffers\n");
    goto cleanup;
  }
  for (int s = 0; s < 16; s++) {
    ora_tf_ret[s] = (float*)malloc((size_t)V * sizeof(float));
    if (!ora_tf_ret[s]) { fprintf(stderr, "oom ora_tf_ret\n"); goto cleanup; }
  }
  for (int s = 0; s < 32; s++) {
    dual_tf_logits[s] = (float*)malloc((size_t)V * sizeof(float));
    if (!dual_tf_logits[s]) { fprintf(stderr, "oom dual_tf_logits\n"); goto cleanup; }
  }

  build_real_prompt_ids(rt, prompt_ids, 3200, 0x20261218u);
  for (int i = 0; i < 2048; i++) junk_ids[i] = 2000 + ((i * 37 + 13) % 15000);
  for (int i = 0; i < 64; i++)   ret_ids[i]  = 800  + ((i * 53 + 7) % 8000);

  // ==========================================================================
  // DELIVERABLE 1: W - 1 + M SWA Ring Fix (C=2048, M_max_safe=1025) + B1 Overflow Guards
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 1: W-1+M SWA Ring Fix + Overflow Guards...\n");
  uint64_t bad_c1024_m64   = swa_invalid_qk_refs(1024, 1024, 1500, 64);
  uint64_t bad_c1024_m512  = swa_invalid_qk_refs(1024, 1024, 1500, 512);
  uint64_t bad_c2048_m64   = swa_invalid_qk_refs(1024, 2048, 1500, 64);
  uint64_t bad_c2048_m512  = swa_invalid_qk_refs(1024, 2048, 1500, 512);
  uint64_t bad_c2048_m1025 = swa_invalid_qk_refs(1024, 2048, 1500, 1025);
  uint64_t bad_c2048_m1026 = swa_invalid_qk_refs(1024, 2048, 1500, 1026);
  int guard_m512_ok   = (g4_validate_swa_batch(rt, 1500, 512) == 0);
  int guard_m1025_ok  = (g4_validate_swa_batch(rt, 1500, 1025) == 0);
  int guard_m1026_rej = (g4_validate_swa_batch(rt, 1500, 1026) == -1);
  // B1: Checked integer overflow & power-of-two bounds guards
  int p2_test = 0;
  int guard_overflow_ok = (g4_next_pow2_checked(1535, &p2_test) == 0 && p2_test == 2048 &&
                           g4_next_pow2_checked(0, &p2_test) == -1 &&
                           g4_next_pow2_checked((1LL << 31), &p2_test) == -1 &&
                           g4_validate_swa_batch(rt, INT32_MAX, 1) == -1 &&
                           g4_validate_swa_batch(rt, 1500, INT32_MAX) == -1 &&
                           g4_validate_swa_batch(rt, -1, 1) == -1 &&
                           g4_validate_swa_batch(rt, 1500, 0) == -1);

  if (g4_rt_set_exact_mode(rt, 1, NULL, 0) != 0) goto cleanup;
  int32_t tok_tmp = 0;
  // 1a. Oracle: prefill 0..1499, then 64 single-token B=1 steps (1500..1563)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) { fprintf(stderr, "d1 oracle prefill fail\n"); goto cleanup; }
  for (int i = 0; i < 64; i++) {
    if (g4_forward_chunk(rt, &prompt_ids[1500 + i], 1, &tok_tmp, (i == 63) ? log_a : NULL) != 0) {
      fprintf(stderr, "d1 oracle step %d fail\n", i); goto cleanup;
    }
  }
  // 1b. Fixed C=2048 Batched M=64 at pos0=1500
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_forward_chunk(rt, prompt_ids + 1500, 64, &tok_tmp, log_b) != 0) {
    fprintf(stderr, "d1 fixed m64 fail\n"); goto cleanup;
  }
  LogitDiff d1_m64_exact = compare_logits(log_a, log_b, V);

  // 1c. Pure simulation of pre-fix C=1024 bug at pos0=1500, M=64 (2,016 invalid Q-K refs!)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  for (int si = 0; si < rt->n_swa_layers; si++) {
    G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
    size_t copy_bytes = 476u * (size_t)rt->swa_row_bytes;
    size_t src_off = 1024u * (size_t)rt->swa_row_bytes;
    if (cuMemcpyDtoDAsync(L->kv_k, L->kv_k + src_off, copy_bytes, rt->gc.stream) != CUDA_SUCCESS ||
        cuMemcpyDtoDAsync(L->kv_v, L->kv_v + src_off, copy_bytes, rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
    L->kv_cap_mask = 1023;
  }
  rt->swa_kv_cap = 1024; rt->swa_kv_mask = 1023;
  if (cuMemcpyHtoDAsync(rt->d_ids, prompt_ids + 1500, 64 * 4, rt->gc.stream) != CUDA_SUCCESS ||
      g4_emit_forward(rt, 64, 1500, 0, 1) != 0 ||
      cuMemcpyDtoHAsync(log_c, rt->d_logits, (size_t)V * 4, rt->gc.stream) != CUDA_SUCCESS ||
      cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  for (int si = 0; si < rt->n_swa_layers; si++) rt->layers[rt->swa_layer_map[si]].kv_cap_mask = C - 1;
  rt->swa_kv_cap = C; rt->swa_kv_mask = C - 1;
  LogitDiff d1_m64_buggy = compare_logits(log_a, log_c, V);

  // 1d. Same-precision M=512 at pos0=1500 (exact FP32: 1x512 vs 8x64 vs Buggy C=1024!)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  for (int c = 0; c < 8; c++) {
    if (g4_forward_chunk(rt, prompt_ids + 1500 + c * 64, 64, &tok_tmp, (c == 7) ? log_a : NULL) != 0) goto cleanup;
  }
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_forward_chunk(rt, prompt_ids + 1500, 512, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d1_m512_exact = compare_logits(log_a, log_b, V);

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  for (int si = 0; si < rt->n_swa_layers; si++) {
    G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
    size_t copy_bytes = 476u * (size_t)rt->swa_row_bytes;
    size_t src_off = 1024u * (size_t)rt->swa_row_bytes;
    if (cuMemcpyDtoDAsync(L->kv_k, L->kv_k + src_off, copy_bytes, rt->gc.stream) != CUDA_SUCCESS ||
        cuMemcpyDtoDAsync(L->kv_v, L->kv_v + src_off, copy_bytes, rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
    L->kv_cap_mask = 1023;
  }
  rt->swa_kv_cap = 1024; rt->swa_kv_mask = 1023;
  if (cuMemcpyHtoDAsync(rt->d_ids, prompt_ids + 1500, 512 * 4, rt->gc.stream) != CUDA_SUCCESS ||
      g4_emit_forward(rt, 512, 1500, 0, 1) != 0 ||
      cuMemcpyDtoHAsync(log_c, rt->d_logits, (size_t)V * 4, rt->gc.stream) != CUDA_SUCCESS ||
      cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  for (int si = 0; si < rt->n_swa_layers; si++) rt->layers[rt->swa_layer_map[si]].kv_cap_mask = C - 1;
  rt->swa_kv_cap = C; rt->swa_kv_mask = C - 1;
  LogitDiff d1_m512_buggy = compare_logits(log_a, log_c, V);

  // 1e. Same-precision fast-mode M=512 vs 8x M=64 at pos0=1500 (both using TC-FA2 + IMMA on C=2048!)
  if (g4_rt_set_exact_mode(rt, 0, NULL, 0) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  for (int c = 0; c < 8; c++) {
    if (g4_forward_chunk(rt, prompt_ids + 1500 + c * 64, 64, &tok_tmp, (c == 7) ? log_a : NULL) != 0) goto cleanup;
  }
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_forward_chunk(rt, prompt_ids + 1500, 512, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d1_m512_fast = compare_logits(log_a, log_b, V);

  int d1_pass = (C == 2048 && m_max_safe == 1025 &&
                 bad_c1024_m512 == 130816 && bad_c2048_m512 == 0 && bad_c2048_m1025 == 0 && bad_c2048_m1026 == 1 &&
                 guard_m512_ok && guard_m1025_ok && guard_m1026_rej && guard_overflow_ok &&
                 d1_m64_exact.top1_match == 1 && d1_m64_exact.kl < 1e-6 &&
                 d1_m64_buggy.max_abs > 1.0 &&
                 d1_m512_exact.top1_match == 1 && d1_m512_exact.kl < 1e-6 &&
                 d1_m512_buggy.max_abs > 1.0 &&
                 d1_m512_fast.top1_match == 1 && d1_m512_fast.kl < 1e-4);
  fprintf(stderr, "  D1: C=%d M_max=%d ovf_guard=%d | M64_ex(kl=%.2e vs bug=%.2f) | M512_ex(kl=%.2e vs bug=%.2f) | M512_fast(kl=%.2e) -> %s\n",
          C, m_max_safe, guard_overflow_ok, d1_m64_exact.kl, d1_m64_buggy.max_abs,
          d1_m512_exact.kl, d1_m512_buggy.max_abs, d1_m512_fast.kl, d1_pass ? "PASS" : "FAIL");

  // ==========================================================================
  // DELIVERABLE 2: Real 26B-A4B Lossless Physical PUSH(1500)->junk(1200)->POP->RET (B2: FULL W=1024!)
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 2: Real 26B-A4B Lossless PUSH(1500)->junk(1200)->POP->RET (full W=%d)...\n", W);
  if (g4_minsky_reserve_frame(rt, 0, W) != 0) { fprintf(stderr, "reserve frame 0 (W=%d) fail\n", W); goto cleanup; }
  if (g4_minsky_reserve_frame(rt, 1, W) != 0) { fprintf(stderr, "reserve frame 1 (W=%d) fail\n", W); goto cleanup; }

  // 2a. Oracle at pos=1500: FULL native W=1024 KV hash + 16-step teacher-forced RET + 16-step greedy AR RET!
  if (g4_rt_set_exact_mode(rt, 0, NULL, 0) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  uint64_t h_glob_ora = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_ora  = hash_swa_window(rt, 1500);
  for (int s = 0; s < 16; s++) {
    if (g4_forward_chunk(rt, &ret_ids[s], 1, &tok_tmp, ora_tf_ret[s]) != 0) goto cleanup;
  }
  memcpy(log_a, ora_tf_ret[0], (size_t)V * sizeof(float));

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  int32_t ora_gen[16];
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &ora_gen[0], log_p1500_ora) != 0) goto cleanup;
  for (int s = 1; s < 16; s++) {
    int32_t inp = ora_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &ora_gen[s], (s == 15) ? log_c : NULL) != 0) goto cleanup;
  }

  // 2b. Delta-Eviction Rollback: PUSH(1500) -> junk(1200) -> POP -> 16-step TF RET + 16-step AR RET
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  int fid_d = 0;
  if (g4_minsky_push(rt, /*eager=*/0, &fid_d) != 0) goto cleanup;
  if (g4_prefill_ids(rt, junk_ids, 1200, &tok_tmp, NULL) != 0) goto cleanup;
  int peak_pos_d = rt->pos;
  uint64_t delta_saved_bytes = rt->minsky_stack[0].saved_bytes;
  int delta_evicted_toks = rt->minsky_stack[0].saved_until - rt->minsky_stack[0].win_lo;
  uint64_t delta_restored_bytes = 0;
  if (g4_minsky_pop(rt, &delta_restored_bytes) != 0) goto cleanup;
  int pos_after_pop_d = rt->pos;
  uint64_t h_glob_d = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_d  = hash_swa_window(rt, 1500);
  // 16-step teacher-forced RET after delta POP
  double d2_delta_tf16_max_abs = 0.0, d2_delta_tf16_max_kl = 0.0;
  int d2_delta_tf16_top1 = 0;
  for (int s = 0; s < 16; s++) {
    if (g4_forward_chunk(rt, &ret_ids[s], 1, &tok_tmp, log_b) != 0) goto cleanup;
    LogitDiff td = compare_logits(ora_tf_ret[s], log_b, V);
    if (td.max_abs > d2_delta_tf16_max_abs) d2_delta_tf16_max_abs = td.max_abs;
    if (td.kl > d2_delta_tf16_max_kl) d2_delta_tf16_max_kl = td.kl;
    d2_delta_tf16_top1 += td.top1_match;
  }
  // 16-step greedy autoregressive RET after delta POP
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_minsky_push(rt, 0, &fid_d) != 0 ||
      g4_prefill_ids(rt, junk_ids, 1200, &tok_tmp, NULL) != 0 ||
      g4_minsky_pop(rt, &delta_restored_bytes) != 0) goto cleanup;
  int32_t d_gen[16];
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &d_gen[0], log_b) != 0) goto cleanup;
  for (int s = 1; s < 16; s++) {
    int32_t inp = d_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &d_gen[s], (s == 15) ? log_d15 : NULL) != 0) goto cleanup;
  }
  LogitDiff d2_delta_s0  = compare_logits(log_a, log_b, V);
  LogitDiff d2_delta_s15 = compare_logits(log_c, log_d15, V);
  int d2_delta_tok_match = 0;
  for (int s = 0; s < 16; s++) if (d_gen[s] == ora_gen[s]) d2_delta_tok_match++;

  // 2c. Eager Full-Window Rollback (1024 rows = 209,715,200 B): PUSH(1500, eager=1) -> junk(1200) -> POP -> TF16 + AR16
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  int fid_e = 0;
  if (g4_minsky_push(rt, /*eager=*/1, &fid_e) != 0) goto cleanup;
  uint64_t eager_saved_bytes = rt->minsky_stack[0].saved_bytes;
  if (g4_prefill_ids(rt, junk_ids, 1200, &tok_tmp, NULL) != 0) goto cleanup;
  uint64_t eager_restored_bytes = 0;
  if (g4_minsky_pop(rt, &eager_restored_bytes) != 0) goto cleanup;
  uint64_t h_glob_e = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_e  = hash_swa_window(rt, 1500);
  double d2_eager_tf16_max_abs = 0.0;
  int d2_eager_tf16_top1 = 0;
  for (int s = 0; s < 16; s++) {
    if (g4_forward_chunk(rt, &ret_ids[s], 1, &tok_tmp, log_b) != 0) goto cleanup;
    LogitDiff td = compare_logits(ora_tf_ret[s], log_b, V);
    if (td.max_abs > d2_eager_tf16_max_abs) d2_eager_tf16_max_abs = td.max_abs;
    d2_eager_tf16_top1 += td.top1_match;
  }
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_minsky_push(rt, 1, &fid_e) != 0 ||
      g4_prefill_ids(rt, junk_ids, 1200, &tok_tmp, NULL) != 0 ||
      g4_minsky_pop(rt, &eager_restored_bytes) != 0) goto cleanup;
  int32_t e_gen[16];
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &e_gen[0], log_b) != 0) goto cleanup;
  for (int s = 1; s < 16; s++) {
    int32_t inp = e_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &e_gen[s], (s == 15) ? log_d15 : NULL) != 0) goto cleanup;
  }
  LogitDiff d2_eager_s0  = compare_logits(log_a, log_b, V);
  LogitDiff d2_eager_s15 = compare_logits(log_c, log_d15, V);
  int d2_eager_tok_match = 0;
  for (int s = 0; s < 16; s++) if (e_gen[s] == ora_gen[s]) d2_eager_tok_match++;

  // 2d. Zero-Copy Physical Boundary: junk=64 (0 B), junk=1024 (C-W -> 0 B!), junk=1025 (C-W+1 -> 1 row = 204,800 B!)
  uint64_t zc64_saved = 0, zc64_rest = 0, zc1024_saved = 0, zc1024_rest = 0, b1025_saved = 0, b1025_rest = 0;
  uint64_t h_swa_zc1024 = 0, h_swa_b1025 = 0;
  int fid_z = 0;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_minsky_push(rt, 0, &fid_z) != 0 ||
      g4_prefill_ids(rt, junk_ids, 64, &tok_tmp, NULL) != 0) goto cleanup;
  zc64_saved = rt->minsky_stack[0].saved_bytes;
  if (g4_minsky_pop(rt, &zc64_rest) != 0 ||
      g4_forward_chunk(rt, &ret_ids[0], 1, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d2_zc64_s0 = compare_logits(log_a, log_b, V);

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_minsky_push(rt, 0, &fid_z) != 0 ||
      g4_prefill_ids(rt, junk_ids, 1024, &tok_tmp, NULL) != 0) goto cleanup;
  zc1024_saved = rt->minsky_stack[0].saved_bytes;
  if (g4_minsky_pop(rt, &zc1024_rest) != 0) goto cleanup;
  h_swa_zc1024 = hash_swa_window(rt, 1500);
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d2_zc1024_s0 = compare_logits(log_a, log_b, V);

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_minsky_push(rt, 0, &fid_z) != 0 ||
      g4_prefill_ids(rt, junk_ids, 1025, &tok_tmp, NULL) != 0) goto cleanup;
  b1025_saved = rt->minsky_stack[0].saved_bytes;
  if (g4_minsky_pop(rt, &b1025_rest) != 0) goto cleanup;
  h_swa_b1025 = hash_swa_window(rt, 1500);
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d2_b1025_s0 = compare_logits(log_a, log_b, V);

  // 2e. Nested Depth-2 WITH Inner Eviction > 1024 + Intermediate KV Hash Check:
  //     PUSH(1500) -> junk(600) [pos=2100, hash mid] -> PUSH(2100) -> junk(1100) [peak=3200, inner evicts 76 rows!]
  //     -> POP(inner) [verify pos==2100 & mid KV hashes exact!] -> POP(outer) [verify pos==1500 & outer KV hashes exact & RET==0.0]
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  int fid_n0 = 0, fid_n1 = 0;
  if (g4_minsky_push(rt, 0, &fid_n0) != 0) goto cleanup;
  if (g4_prefill_ids(rt, junk_ids, 600, &tok_tmp, NULL) != 0) goto cleanup;
  uint64_t h_glob_mid_ora = hash_global_kv_prefix(rt, 2100);
  uint64_t h_swa_mid_ora  = hash_swa_window(rt, 2100);
  if (g4_minsky_push(rt, 0, &fid_n1) != 0) goto cleanup;
  if (g4_prefill_ids(rt, junk_ids + 600, 1100, &tok_tmp, NULL) != 0) goto cleanup;
  int nested_peak = rt->pos;
  int nested_inner_evicted = rt->minsky_stack[1].saved_until - rt->minsky_stack[1].win_lo;
  int nested_outer_evicted = rt->minsky_stack[0].saved_until - rt->minsky_stack[0].win_lo;
  uint64_t n1_rest = 0, n0_rest = 0;
  if (g4_minsky_pop(rt, &n1_rest) != 0) goto cleanup;
  int pos_mid = rt->pos;
  uint64_t h_glob_mid_pop = hash_global_kv_prefix(rt, 2100);
  uint64_t h_swa_mid_pop  = hash_swa_window(rt, 2100);
  if (g4_minsky_pop(rt, &n0_rest) != 0) goto cleanup;
  int pos_out = rt->pos;
  uint64_t h_glob_out_pop = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_out_pop  = hash_swa_window(rt, 1500);
  if (g4_forward_chunk(rt, &ret_ids[0], 1, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d2_nested_s0 = compare_logits(log_a, log_b, V);

  int d2_pass = (peak_pos_d == 2700 && pos_after_pop_d == 1500 &&
                 delta_evicted_toks == 176 &&
                 delta_saved_bytes == 36044800ull && delta_restored_bytes == 36044800ull &&
                 eager_saved_bytes == 209715200ull && eager_restored_bytes == 209715200ull &&
                 h_glob_d == h_glob_ora && h_swa_d == h_swa_ora &&
                 h_glob_e == h_glob_ora && h_swa_e == h_swa_ora &&
                 d2_delta_tf16_max_abs == 0.0 && d2_delta_tf16_top1 == 16 &&
                 d2_delta_s0.max_abs == 0.0 && d2_delta_s15.max_abs == 0.0 && d2_delta_tok_match == 16 &&
                 d2_eager_tf16_max_abs == 0.0 && d2_eager_tf16_top1 == 16 &&
                 d2_eager_s0.max_abs == 0.0 && d2_eager_s15.max_abs == 0.0 && d2_eager_tok_match == 16 &&
                 zc64_saved == 0 && zc64_rest == 0 && d2_zc64_s0.max_abs == 0.0 &&
                 zc1024_saved == 0 && zc1024_rest == 0 && h_swa_zc1024 == h_swa_ora && d2_zc1024_s0.max_abs == 0.0 &&
                 b1025_saved == 204800ull && b1025_rest == 204800ull && h_swa_b1025 == h_swa_ora && d2_b1025_s0.max_abs == 0.0 &&
                 nested_peak == 3200 && nested_inner_evicted == 76 && nested_outer_evicted == 676 &&
                 pos_mid == 2100 && h_glob_mid_pop == h_glob_mid_ora && h_swa_mid_pop == h_swa_mid_ora &&
                 pos_out == 1500 && h_glob_out_pop == h_glob_ora && h_swa_out_pop == h_swa_ora &&
                 d2_nested_s0.max_abs == 0.0);
  fprintf(stderr, "  D2: delta(evict=%d tok, %llu B, tf16=%.1e ar16=%d/16) | eager(%llu B, tf16=%.1e) | zc1024=%llu B b1025=%llu B | nested(peak=%d, in=%d, out=%d, mid_eq=%d, out_eq=%d) -> %s\n",
          delta_evicted_toks, (unsigned long long)delta_saved_bytes, d2_delta_tf16_max_abs, d2_delta_tok_match,
          (unsigned long long)eager_saved_bytes, d2_eager_tf16_max_abs,
          (unsigned long long)zc1024_saved, (unsigned long long)b1025_saved,
          nested_peak, nested_inner_evicted, nested_outer_evicted,
          (h_swa_mid_pop == h_swa_mid_ora && h_glob_mid_pop == h_glob_mid_ora),
          (h_swa_out_pop == h_swa_ora && h_glob_out_pop == h_glob_ora),
          d2_pass ? "PASS" : "FAIL");

  // ==========================================================================
  // DELIVERABLE 3: Real-Weight Scalar-Folded Single-Buffer Global K=V Qualification
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 3: Scalar-Folded Single-Buffer Global K=V Qualification...\n");
  const char* chat_q =
      "Explain step by step why a sliding-window ring buffer of capacity C = 1024 corrupts batched prefill "
      "of length M = 512 when pos0 >= 1024, and derive the exact minimum power-of-two capacity C = 2048 "
      "that eliminates all 130,816 invalid Q-K references.";
  int32_t chat_ids[512];
  int chat_len = g4_encode_chat_turn(&rt->meta.tok, NULL, chat_q, 0, chat_ids, 512);
  if (chat_len < 16) { memcpy(chat_ids, prompt_ids, 64 * sizeof(int32_t)); chat_len = 64; }

  if (g4_rt_set_exact_mode(rt, 1, NULL, 0) != 0) goto cleanup;
  if (g4_rt_set_fold_mode(rt, 0) != 0) goto cleanup;
  g4_rt_reset(rt);
  int32_t dual_ar[32], fold_ar[32];
  if (g4_prefill_ids(rt, chat_ids, chat_len, &dual_ar[0], log_a) != 0) goto cleanup;
  memcpy(dual_tf_logits[0], log_a, (size_t)V * sizeof(float));
  for (int s = 1; s < 32; s++) {
    int32_t inp = dual_ar[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &dual_ar[s], dual_tf_logits[s]) != 0) goto cleanup;
  }

  // Enable folded mode + POISON all 5 global kv_k buffers with 0x7E00 + check RC & host expected hash!
  if (g4_rt_set_fold_mode(rt, 1) != 0) { fprintf(stderr, "set_fold_mode(1) failed\n"); goto cleanup; }
  uint64_t kv_k_poison_expected = 14695981039346656037ull;
  uint64_t kv_k_poison_before   = 14695981039346656037ull;
  uint64_t global_kv_bytes_saved_ctx = 0;
  int n_global_layers = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    if (!L->is_swa) {
      n_global_layers++;
      size_t gbytes = (size_t)L->kv_cap * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
      global_kv_bytes_saved_ctx += (uint64_t)gbytes;
      // Independent host-constructed expected FNV64 of 0x7E00-filled FP16 buffer
      uint16_t* h_exp = (uint16_t*)malloc(gbytes);
      if (!h_exp) goto cleanup;
      for (size_t j = 0; j < gbytes / 2u; j++) h_exp[j] = 0x7E00u;
      uint64_t exp_layer_h = g4_fnv64((const char*)h_exp, gbytes);
      free(h_exp);
      kv_k_poison_expected = (kv_k_poison_expected ^ exp_layer_h) * 1099511628211ull;

      if (cuMemsetD16Async(L->kv_k, 0x7E00u, gbytes / 2u, rt->gc.stream) != CUDA_SUCCESS) {
        fprintf(stderr, "cuMemsetD16 poison failed layer %d\n", i);
        goto cleanup;
      }
      kv_k_poison_before = (kv_k_poison_before ^ hash_device_range(L->kv_k, gbytes, rt->gc.stream)) * 1099511628211ull;
    }
  }

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, chat_ids, chat_len, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d3_exact_pf = compare_logits(log_a, log_b, V);
  double tf_max_kl = d3_exact_pf.kl, tf_sum_kl = d3_exact_pf.kl, tf_max_abs = d3_exact_pf.max_abs;
  int tf_top1_match = d3_exact_pf.top1_match;
  int tf_nonfinite = d3_exact_pf.has_nonfinite;
  for (int s = 1; s < 32; s++) {
    int32_t inp = dual_ar[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &tok_tmp, log_b) != 0) goto cleanup;
    LogitDiff sd = compare_logits(dual_tf_logits[s], log_b, V);
    if (sd.kl > tf_max_kl) tf_max_kl = sd.kl;
    if (sd.max_abs > tf_max_abs) tf_max_abs = sd.max_abs;
    tf_sum_kl += sd.kl;
    tf_top1_match += sd.top1_match;
    tf_nonfinite |= sd.has_nonfinite;
  }
  double tf_mean_kl = tf_sum_kl / 32.0;

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, chat_ids, chat_len, &fold_ar[0], NULL) != 0) goto cleanup;
  for (int s = 1; s < 32; s++) {
    int32_t inp = fold_ar[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &fold_ar[s], NULL) != 0) goto cleanup;
  }
  int exact_ar_match = 0;
  for (int s = 0; s < 32; s++) if (dual_ar[s] == fold_ar[s]) exact_ar_match++;

  if (g4_rt_set_exact_mode(rt, 0, NULL, 0) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  for (int w = 0; w < 3; w++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  double t_fold_dec0 = g4_now_ms();
  for (int s = 0; s < 32; s++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  double fold_dec_ms = g4_now_ms() - t_fold_dec0;

  uint64_t kv_k_poison_after = 14695981039346656037ull;
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    if (!L->is_swa) {
      size_t gbytes = (size_t)L->kv_cap * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
      kv_k_poison_after = (kv_k_poison_after ^ hash_device_range(L->kv_k, gbytes, rt->gc.stream)) * 1099511628211ull;
      if (cuMemsetD8Async(L->kv_k, 0, gbytes, rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
    }
  }
  int kv_k_untouched = (kv_k_poison_before == kv_k_poison_expected &&
                        kv_k_poison_after  == kv_k_poison_expected);
  if (g4_rt_set_fold_mode(rt, 0) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  for (int w = 0; w < 3; w++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  double t_dual_dec0 = g4_now_ms();
  for (int s = 0; s < 32; s++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  double dual_dec_ms = g4_now_ms() - t_dual_dec0;

  uint64_t global_kv_saved_128k = (uint64_t)n_global_layers * 131072ull * 2ull * 512ull * 2ull;
  // Pass 2 (P:1114-1143) / Verdict Gates v2: production folding requires >=2300 matched positions + paired CI!
  // Local 32-token smoke check never authorizes production fold_enabled; keep fold_enabled strictly FALSE!
  int fold_smoke_ok = (rt->n_global_knorm_verified == 5 && rt->all_global_knorm_scalar == 1 &&
                       kv_k_untouched && !tf_nonfinite &&
                       d3_exact_pf.kl < 1e-4 && tf_max_kl < 1e-4 &&
                       tf_top1_match == 32 && exact_ar_match == 32);
  int fold_enabled = 0;
  fprintf(stderr, "  D3: 5/5 scalar=%d kv_k_NaN_expected_match=%d | exact_chat(%d tok): pf_kl=%.2e tf32(mean=%.2e max=%.2e top1=%d/32) ar32=%d/32 | dual=%.1f fold=%.1f tok/s | fold_enabled=%d (smoke=%d)\n",
          rt->all_global_knorm_scalar, kv_k_untouched, chat_len, d3_exact_pf.kl, tf_mean_kl, tf_max_kl,
          tf_top1_match, exact_ar_match, 32000.0 / dual_dec_ms, 32000.0 / fold_dec_ms, fold_enabled, fold_smoke_ok);

  // ==========================================================================
  // DELIVERABLE 4: Immutable W_0 Shared-LoRA (r=64, 148.685 MB) + 7,680 B b_f + B3/B5/B6
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 4: Immutable W_0 Shared-LoRA (r=64) + 7,680 B b_f + Lane B Compat...\n");
  uint64_t w0_hash_before = hash_w0_canary(rt);

  G4LoraAdapter layout_check;
  if (g4_lora_calc_layout(rt, 64, &layout_check) != 0) goto cleanup;
  size_t lora_elems = (size_t)(layout_check.total_lora_bytes / 2ull);
  size_t bias_elems = (size_t)(layout_check.router_bias_bytes / 2ull);
  h_lora_unscaled  = (uint16_t*)calloc(lora_elems, sizeof(uint16_t));
  h_lora_prescaled = (uint16_t*)calloc(lora_elems, sizeof(uint16_t));
  h_bias_zero      = (uint16_t*)calloc(bias_elems, sizeof(uint16_t));
  if (!h_lora_unscaled || !h_lora_prescaled || !h_bias_zero) { fprintf(stderr, "oom lora host\n"); goto cleanup; }

  uint32_t lrng = 0x7a123456u;
  for (int il = 0; il < hp->n_layer; il++) {
    for (int p = 0; p < G4_LORA_N_PROJS; p++) {
      if (layout_check.proj[il][p].in_dim > 0) {
        size_t a_off = (size_t)layout_check.proj[il][p].A / 2u;
        size_t a_n = (size_t)64 * (size_t)layout_check.proj[il][p].in_dim;
        for (size_t k = 0; k < a_n; k++) {
          lrng = lrng * 1664525u + 1013904223u;
          uint16_t v = g4_host_f2bf16(((float)((int)(lrng >> 16) % 2001) - 1000.0f) * 0.0005f);
          h_lora_unscaled[a_off + k]  = v;
          h_lora_prescaled[a_off + k] = v;
        }
      }
    }
  }

  // Baseline detached (stock) prefill(64) + 16 decode tokens
  g4_rt_detach_lora(rt);
  g4_rt_reset(rt);
  int32_t base_gen[16];
  if (g4_prefill_ids(rt, prompt_ids, 64, &base_gen[0], log_a) != 0) goto cleanup;
  for (int s = 1; s < 16; s++) {
    int32_t inp = base_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &base_gen[s], (s == 15) ? log_c : NULL) != 0) goto cleanup;
  }

  // 4a. Zero-LoRA (A != 0, B == 0, b_f == 0) bit-exact baseline check!
  double h2d_zero_ms = 0.0;
  if (g4_lora_init_from_host(rt, 64, 64.0f, h_lora_unscaled, h_bias_zero, &ad_zero, &h2d_zero_ms) != 0) goto cleanup;
  g4_rt_attach_lora(rt, &ad_zero);
  g4_rt_reset(rt);
  int32_t zlora_gen[16];
  if (g4_prefill_ids(rt, prompt_ids, 64, &zlora_gen[0], log_b) != 0) goto cleanup;
  for (int s = 1; s < 16; s++) {
    int32_t inp = zlora_gen[s - 1];
    if (g4_forward_chunk(rt, &inp, 1, &zlora_gen[s], (s == 15) ? log_z15 : NULL) != 0) goto cleanup;
  }
  LogitDiff d4_zero_pf  = compare_logits(log_a, log_b, V);
  LogitDiff d4_zero_d15 = compare_logits(log_c, log_z15, V);
  int d4_zero_tok_match = 0;
  for (int s = 0; s < 16; s++) if (zlora_gen[s] == base_gen[s]) d4_zero_tok_match++;
  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_zero);

  // 4b. Nonzero LoRA + Nonzero zero-mean bounded router bias b_f -> NVMe save + cold/warm read-only load!
  //     Also build pre-scaled B_scaled = 2.0 * B_unscaled (exact power-of-two scale for Lane B alpha=128, r=64!)
  for (int il = 0; il < hp->n_layer; il++) {
    for (int p = 0; p < G4_LORA_N_PROJS; p++) {
      if (layout_check.proj[il][p].in_dim > 0) {
        size_t b_off = (size_t)layout_check.proj[il][p].B / 2u;
        size_t b_n = (size_t)layout_check.proj[il][p].out_dim * 64u;
        for (size_t k = 0; k < b_n; k++) {
          lrng = lrng * 1664525u + 1013904223u;
          float b_raw = ((float)((int)(lrng >> 16) % 2001) - 1000.0f) * 0.0001f;
          uint16_t b_bf = g4_host_f2bf16(b_raw);
          float b_exact = g4_host_bf162f(b_bf);
          h_lora_unscaled[b_off + k]  = b_bf;
          h_lora_prescaled[b_off + k] = g4_host_f2bf16(b_exact * 2.0f);
        }
      }
    }
    double sum_b = 0.0;
    float tmp_b[128];
    for (int e = 0; e < hp->n_expert; e++) {
      lrng = lrng * 1664525u + 1013904223u;
      tmp_b[e] = ((float)((int)(lrng >> 16) % 2001) - 1000.0f) * 0.00025f;
      sum_b += tmp_b[e];
    }
    double mean_b = sum_b / (double)hp->n_expert;
    for (int e = 0; e < hp->n_expert; e++) {
      h_bias_zero[il * hp->n_expert + e] = g4_host_f2bf16((float)(tmp_b[e] - mean_b));
    }
  }

  // B3: Fail-closed NaN rejection checks on host adapter loader
  int b3_nan_lora_rejected = 0, b3_nan_bias_rejected = 0, b3_nan_alpha_rejected = 0;
  {
    G4LoraAdapter bad_ad;
    memset(&bad_ad, 0, sizeof bad_ad);
    uint16_t saved_l = h_lora_unscaled[1234];
    h_lora_unscaled[1234] = 0x7FC0u; // BF16 quiet NaN
    b3_nan_lora_rejected = (g4_lora_init_from_host_ex(rt, 64, 64.0f, 0u, h_lora_unscaled, h_bias_zero, &bad_ad, NULL) == -1);
    h_lora_unscaled[1234] = saved_l;

    uint16_t saved_b = h_bias_zero[17];
    h_bias_zero[17] = 0x7FC0u;
    b3_nan_bias_rejected = (g4_lora_init_from_host_ex(rt, 64, 64.0f, 0u, h_lora_unscaled, h_bias_zero, &bad_ad, NULL) == -1);
    h_bias_zero[17] = saved_b;

    b3_nan_alpha_rejected = (g4_lora_init_from_host_ex(rt, 64, NAN, 0u, h_lora_unscaled, h_bias_zero, &bad_ad, NULL) == -1);
  }

  g4_mkdirs("/var/tmp/eureka-gemma4-minsky");
  if (g4_lora_save_file(nvme_adapter_path, rt, 64, 64.0f, h_lora_unscaled, h_bias_zero) != 0) {
    fprintf(stderr, "save NVMe adapter failed\n"); goto cleanup;
  }
  {
    int efd = open(nvme_adapter_path, O_RDONLY);
    if (efd >= 0) { posix_fadvise(efd, 0, 0, POSIX_FADV_DONTNEED); close(efd); }
  }
  double nvme_cold_io_ms = 0.0, nvme_cold_h2d_ms = 0.0;
  if (g4_lora_load_file(nvme_adapter_path, rt, &ad_nz, &nvme_cold_io_ms, &nvme_cold_h2d_ms) != 0) {
    fprintf(stderr, "cold load NVMe adapter failed\n"); goto cleanup;
  }
  g4_lora_free(&ad_nz);
  double nvme_warm_io_ms = 0.0, nvme_warm_h2d_ms = 0.0;
  if (g4_lora_load_file(nvme_adapter_path, rt, &ad_nz, &nvme_warm_io_ms, &nvme_warm_h2d_ms) != 0) {
    fprintf(stderr, "warm load NVMe adapter failed\n"); goto cleanup;
  }
  unlink(nvme_adapter_path);

  // Live nonzero LoRA + b_f shift check
  g4_rt_attach_lora(rt, &ad_nz);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d4_nz_shift = compare_logits(log_a, log_b, V);

  // B5: Capture ACTUAL Layer-0 pre-attention RMSNorm input activation + verify ADDITIVE wq LoRA epilogue vs FP64 ref!
  int H = hp->n_embd, q0_dim = hp->n_head * rt->layers[0].head_dim;
  hx_l0      = (float*)malloc((size_t)H * 4);
  hy_base    = (float*)malloc((size_t)q0_dim * 4);
  hy_adapted = (float*)malloc((size_t)q0_dim * 4);
  hA0        = (uint16_t*)malloc((size_t)64 * H * 2);
  hB0        = (uint16_t*)malloc((size_t)q0_dim * 64 * 2);
  if (!hx_l0 || !hy_base || !hy_adapted || !hA0 || !hB0) goto cleanup;
  {
    int one = 1, ty_e = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H), eps = hp->rms_eps;
    CUstream st = rt->gc.stream;
    if (cuMemcpyHtoDAsync(rt->d_ids, &prompt_ids[0], 4, st) != CUDA_SUCCESS) goto cleanup;
    void* eargs[] = { &rt->tok_embd.ptr, &ty_e, &rt->d_ids, &rt->d_x, &one, &H, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, 1, 1, 1, 256, 1, 1, eargs) != 0) goto cleanup;
    void* nargs[] = { &rt->d_x, (void*)&rt->layers[0].attn_norm.ptr, &rt->d_x_norm, &rt->d_x_q8, &one, &H, &eps };
    if (g4_launch(rt->gc.fn_rmsnorm_q8, st, 1, 1, 1, 256, 1, 1, nargs) != 0) goto cleanup;
    if (cuMemcpyDtoHAsync(hx_l0, rt->d_x_norm, (size_t)H * 4, st) != CUDA_SUCCESS) goto cleanup;
    // Run base Layer-0 wq -> rt->d_q
    if (g4_dispatch_linear(rt, &rt->layers[0].wq, rt->d_x_norm, rt->d_x_q8, rt->d_q, 1, q0_dim, H) != 0) goto cleanup;
    if (cuMemcpyDtoHAsync(hy_base, rt->d_q, (size_t)q0_dim * 4, st) != CUDA_SUCCESS) goto cleanup;
    // Run ADDITIVE (add_mode=1) LoRA epilogue directly onto rt->d_q using actual Layer-0 d_x_norm!
    if (g4_apply_lora_pair(rt, &ad_nz.proj[0][0], rt->d_x_norm, rt->d_q, 1, /*add_mode=*/1) != 0) goto cleanup;
    if (cuMemcpyDtoHAsync(hy_adapted, rt->d_q, (size_t)q0_dim * 4, st) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(hA0, ad_nz.proj[0][0].A, (size_t)64 * H * 2, st) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(hB0, ad_nz.proj[0][0].B, (size_t)q0_dim * 64 * 2, st) != CUDA_SUCCESS ||
        cuStreamSynchronize(st) != CUDA_SUCCESS) goto cleanup;
  }
  double d4_ref_max = 0.0, d4_ref_rms = 0.0, d4_delta_max = 0.0, d4_delta_rms = 0.0;
  double hh0[64];
  for (int r = 0; r < 64; r++) {
    double s = 0.0;
    for (int k = 0; k < H; k++) s += (double)g4_host_bf162f(hA0[r * H + k]) * (double)hx_l0[k];
    hh0[r] = s;
  }
  for (int n = 0; n < q0_dim; n++) {
    double s = 0.0;
    for (int r = 0; r < 64; r++) s += (double)g4_host_bf162f(hB0[n * 64 + r]) * hh0[r];
    double delta_ref = (double)ad_nz.scale * s;
    double full_ref  = (double)hy_base[n] + delta_ref;
    d4_ref_rms   += full_ref * full_ref;
    d4_delta_rms += delta_ref * delta_ref;
    double e_full = fabs((double)hy_adapted[n] - full_ref);
    double e_del  = fabs(((double)hy_adapted[n] - (double)hy_base[n]) - delta_ref);
    if (e_full > d4_ref_max)  d4_ref_max = e_full;
    if (e_del  > d4_delta_max) d4_delta_max = e_del;
  }
  d4_ref_rms = sqrt(d4_ref_rms / (double)q0_dim);
  d4_delta_rms = sqrt(d4_delta_rms / (double)q0_dim);
  double d4_ref_rel = d4_ref_max / (d4_ref_rms + 1e-8);
  double d4_delta_rel = d4_delta_max / (d4_delta_rms + 1e-8);

  // 4c. Decode tok/s overhead benchmark (tg64@512 with CUDA Graph ON: stock vs r=64 LoRA + b_f)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) goto cleanup;
  for (int w = 0; w < 4; w++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) goto cleanup;
  double t_lora_tg0 = g4_now_ms();
  for (int s = 0; s < 64; s++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  double lora_tg_ms = g4_now_ms() - t_lora_tg0;
  int lora_graph_used = rt->dec_graph_ready[0];

  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_nz);

  // B6: End-to-End Lane B Pre-Scaled Flat Binary Export (`alpha=128, r=64 -> B_scaled = 2*B`) + G4LA Converter!
  if (g4_lora_init_from_host_ex(rt, 64, 128.0f, 0u, h_lora_unscaled, h_bias_zero, &ad_unsc, NULL) != 0) goto cleanup;
  g4_rt_attach_lora(rt, &ad_unsc);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_unscaled) != 0) goto cleanup;
  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_unsc);

  if (write_lane_b_export_dir(lane_b_dir, rt, &layout_check, 64, 128.0f, h_lora_prescaled, h_bias_zero) != 0) goto cleanup;
  if (g4_lora_load_lane_b_dir(lane_b_dir, rt, &ad_laneb, NULL, NULL) != 0) goto cleanup;
  int lane_b_flag_ok = ((ad_laneb.flags & G4_LORA_FLAG_B_PRESCALED) != 0 && fabsf(ad_laneb.scale - 1.0f) < 1e-7f);
  g4_rt_attach_lora(rt, &ad_laneb);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d4_laneb_vs_unsc = compare_logits(log_unscaled, log_b, V);
  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_laneb);

  if (g4_lora_convert_lane_b_to_g4la(lane_b_dir, lane_b_g4la_path, rt) != 0) goto cleanup;
  if (g4_lora_load_file(lane_b_g4la_path, rt, &ad_conv, NULL, NULL) != 0) goto cleanup;
  int lane_b_conv_flag_ok = ((ad_conv.flags & G4_LORA_FLAG_B_PRESCALED) != 0 && fabsf(ad_conv.scale - 1.0f) < 1e-7f);
  g4_rt_attach_lora(rt, &ad_conv);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d4_conv_vs_unsc = compare_logits(log_unscaled, log_b, V);
  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_conv);
  unlink(lane_b_g4la_path);
  cleanup_lane_b_export_dir(lane_b_dir);

  // Negative control: loading pre-scaled B with flags=0 & alpha=128 double-scales -> MUST shift logits (>1e-3)!
  if (g4_lora_init_from_host_ex(rt, 64, 128.0f, 0u, h_lora_prescaled, h_bias_zero, &ad_dbl, NULL) != 0) goto cleanup;
  g4_rt_attach_lora(rt, &ad_dbl);
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d4_dbl_neg_ctrl = compare_logits(log_unscaled, log_b, V);
  g4_rt_detach_lora(rt);
  g4_lora_free(&ad_dbl);

  // Detach -> verify bit-exact return to baseline AND measure stock tg64@512!
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 64, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d4_detach_diff = compare_logits(log_a, log_b, V);

  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) goto cleanup;
  for (int w = 0; w < 4; w++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 512, &tok_tmp, NULL) != 0) goto cleanup;
  double t_base_tg0 = g4_now_ms();
  for (int s = 0; s < 64; s++) if (g4_forward_chunk(rt, &tok_tmp, 1, &tok_tmp, NULL) != 0) goto cleanup;
  double base_tg_ms = g4_now_ms() - t_base_tg0;
  int base_graph_used = rt->dec_graph_ready[0];

  uint64_t w0_hash_after = hash_w0_canary(rt);
  int w0_immutable = (w0_hash_before == w0_hash_after);
  double base_tps = 64000.0 / base_tg_ms;
  double lora_tps = 64000.0 / lora_tg_ms;
  double lora_overhead_pct = ((lora_tg_ms - base_tg_ms) / base_tg_ms) * 100.0;

  int d4_pass = (w0_immutable &&
                 layout_check.total_lora_bytes == 148684800ull &&
                 layout_check.router_bias_bytes == 7680ull &&
                 b3_nan_lora_rejected && b3_nan_bias_rejected && b3_nan_alpha_rejected &&
                 d4_zero_pf.max_abs == 0.0 && d4_zero_d15.max_abs == 0.0 && d4_zero_tok_match == 16 &&
                 d4_nz_shift.max_abs > 1e-3 && !d4_nz_shift.has_nonfinite &&
                 d4_delta_rms > 1e-4 && d4_ref_rel < 1e-5 && d4_delta_rel < 1e-5 &&
                 lane_b_flag_ok && d4_laneb_vs_unsc.max_abs == 0.0 &&
                 lane_b_conv_flag_ok && d4_conv_vs_unsc.max_abs == 0.0 &&
                 d4_dbl_neg_ctrl.max_abs > 1e-3 &&
                 d4_detach_diff.max_abs == 0.0);
  fprintf(stderr, "  D4: bytes=%llu+%llu w0_immut=%d nan_rej=%d/%d/%d | L0_add(rel=%.2e del_rel=%.2e del_rms=%.2e) | LaneB(dir=%.1e g4la=%.1e dbl_ctrl=%.3f) | NVMe cold=%.1f+%.1fms warm=%.1f+%.1fms | stock=%.1f lora=%.1f (+%.1f%%) -> %s\n",
          (unsigned long long)layout_check.total_lora_bytes, (unsigned long long)layout_check.router_bias_bytes,
          w0_immutable, b3_nan_lora_rejected, b3_nan_bias_rejected, b3_nan_alpha_rejected,
          d4_ref_rel, d4_delta_rel, d4_delta_rms,
          d4_laneb_vs_unsc.max_abs, d4_conv_vs_unsc.max_abs, d4_dbl_neg_ctrl.max_abs,
          nvme_cold_io_ms, nvme_cold_h2d_ms, nvme_warm_io_ms, nvme_warm_h2d_ms,
          base_tps, lora_tps, lora_overhead_pct, d4_pass ? "PASS" : "FAIL");

  // ==========================================================================
  // DELIVERABLE 5: Synchronized Dual-Domain (CUDA-Event + Host-Wall) 10,000-Switch Separate PUSH & POP (B7!)
  // ==========================================================================
  fprintf(stderr, "[lane-a] Deliverable 5: Synchronized Dual-Domain 10,000-Switch Separate PUSH & POP...\n");
  if (cuEventCreate(&ev0, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
      cuEventCreate(&ev1, CU_EVENT_DEFAULT) != CUDA_SUCCESS) goto cleanup;

  // Capture clean pre-loop 8-step CUDA-Graph B=1 decode oracle at pos=1500!
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0) goto cleanup;
  int32_t ora_graph8[8];
  int32_t g_in = ret_ids[0];
  for (int s = 0; s < 8; s++) {
    if (g4_forward_chunk(rt, &g_in, 1, &ora_graph8[s], NULL) != 0) goto cleanup;
    g_in = ora_graph8[s];
  }

  // Populate BOTH valid co-resident states in the C=2048 ring:
  //   - Parent prefix [0..1499] -> SWA slots [476..1499], global [0..1499]
  //   - Real 64-token child [1500..1563] -> SWA slots [1500..1563], global [1500..1563] (0 overlap with parent!)
  g4_rt_reset(rt);
  if (g4_prefill_ids(rt, prompt_ids, 1500, &tok_tmp, NULL) != 0 ||
      g4_prefill_ids(rt, junk_ids, 64, &tok_tmp, NULL) != 0) goto cleanup;
  if (g4_minsky_set_device_state(rt, 1500, 0) != 0) goto cleanup;

  const int N_SW = 10000;
  push_ev_us   = (double*)malloc((size_t)N_SW * sizeof(double));
  pop_ev_us    = (double*)malloc((size_t)N_SW * sizeof(double));
  push_wall_us = (double*)malloc((size_t)N_SW * sizeof(double));
  pop_wall_us  = (double*)malloc((size_t)N_SW * sizeof(double));
  if (!push_ev_us || !pop_ev_us || !push_wall_us || !pop_wall_us) goto cleanup;

  CUstream st = rt->gc.stream;
  for (int i = 0; i < 200; i++) {
    int fid = 0; uint64_t rb = 0;
    if (g4_minsky_push(rt, 0, &fid) != 0 ||
        g4_minsky_set_device_state(rt, 1564, fid) != 0 ||
        g4_minsky_pop(rt, &rb) != 0) goto cleanup;
  }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) goto cleanup;

  double push_ev_sum = 0.0, pop_ev_sum = 0.0, push_wall_sum = 0.0, pop_wall_sum = 0.0;
  uint64_t total_push_bytes = 0, total_pop_bytes = 0;
  int d5_child_dpos_checks = 0;
  for (int i = 0; i < N_SW; i++) {
    int fid = 0;
    uint64_t rb = 0;
    float ms_push = 0.0f, ms_pop = 0.0f;

    // 1. Timed PUSH (device-visible frame push @ pos=1500)
    double tw0 = g4_now_ms();
    if (cuEventRecord(ev0, st) != CUDA_SUCCESS ||
        g4_minsky_push(rt, 0, &fid) != 0 ||
        cuEventRecord(ev1, st) != CUDA_SUCCESS ||
        cuEventSynchronize(ev1) != CUDA_SUCCESS ||
        cuEventElapsedTime(&ms_push, ev0, ev1) != CUDA_SUCCESS) {
      fprintf(stderr, "D5 timed PUSH failed at iter %d\n", i);
      goto cleanup;
    }
    double push_w = (g4_now_ms() - tw0) * 1000.0;
    total_push_bytes += rt->minsky_stack[rt->minsky_depth - 1].saved_bytes;
    push_ev_us[i]   = (double)ms_push * 1000.0;
    push_wall_us[i] = push_w;
    push_ev_sum    += push_ev_us[i];
    push_wall_sum  += push_wall_us[i];

    // 2. Device-visible transition to populated co-resident child state pos=1564
    if (g4_minsky_set_device_state(rt, 1564, fid) != 0) goto cleanup;
    if (i == 0 || i == N_SW - 1) {
      int32_t gpu_p = -1;
      if (cuStreamSynchronize(st) != CUDA_SUCCESS ||
          cuMemcpyDtoH(&gpu_p, rt->d_pos, 4) != CUDA_SUCCESS ||
          gpu_p != 1564) {
        fprintf(stderr, "D5 GPU child d_pos mismatch: got %d expected 1564\n", gpu_p);
        goto cleanup;
      }
      d5_child_dpos_checks++;
    }

    // 3. Timed POP (device-visible rewind 1564 -> 1500)
    double tw1 = g4_now_ms();
    if (cuEventRecord(ev0, st) != CUDA_SUCCESS ||
        g4_minsky_pop(rt, &rb) != 0 ||
        cuEventRecord(ev1, st) != CUDA_SUCCESS ||
        cuEventSynchronize(ev1) != CUDA_SUCCESS ||
        cuEventElapsedTime(&ms_pop, ev0, ev1) != CUDA_SUCCESS) {
      fprintf(stderr, "D5 timed POP failed at iter %d\n", i);
      goto cleanup;
    }
    double pop_w = (g4_now_ms() - tw1) * 1000.0;
    total_pop_bytes += rb;
    pop_ev_us[i]    = (double)ms_pop * 1000.0;
    pop_wall_us[i]  = pop_w;
    pop_ev_sum     += pop_ev_us[i];
    pop_wall_sum   += pop_wall_us[i];
  }

  // Verify post-10k GPU *d_pos == 1500, exact KV hashes, live CUDA-Graph B=1 decode (consuming GPU *d_pos!), AND exact full-logit RET!
  int32_t post_gpu_dpos = -1, post_frame_meta[4] = {0};
  if (cuStreamSynchronize(st) != CUDA_SUCCESS ||
      cuMemcpyDtoH(&post_gpu_dpos, rt->d_pos, 4) != CUDA_SUCCESS ||
      cuMemcpyDtoH(post_frame_meta, rt->d_frame_meta, 16) != CUDA_SUCCESS) goto cleanup;
  uint64_t h_glob_d5 = hash_global_kv_prefix(rt, 1500);
  uint64_t h_swa_d5  = hash_swa_window(rt, 1500);

  int32_t post_graph8[8];
  g_in = ret_ids[0];
  for (int s = 0; s < 8; s++) {
    if (g4_forward_chunk(rt, &g_in, 1, &post_graph8[s], NULL) != 0) goto cleanup;
    g_in = post_graph8[s];
  }
  int d5_post_graph_match = 0;
  for (int s = 0; s < 8; s++) if (post_graph8[s] == ora_graph8[s]) d5_post_graph_match++;
  int d5_graph_used = rt->dec_graph_ready[0];

  if (g4_minsky_set_device_state(rt, 1500, 0) != 0 ||
      g4_forward_chunk(rt, &ret_ids[0], 1, &tok_tmp, log_b) != 0) goto cleanup;
  LogitDiff d5_post_ret_diff = compare_logits(log_p1500_ora, log_b, V);

  LatencyStats st_push_ev   = summarize_latency(push_ev_us,   N_SW, push_ev_sum);
  LatencyStats st_pop_ev    = summarize_latency(pop_ev_us,    N_SW, pop_ev_sum);
  LatencyStats st_push_wall = summarize_latency(push_wall_us, N_SW, push_wall_sum);
  LatencyStats st_pop_wall  = summarize_latency(pop_wall_us,  N_SW, pop_wall_sum);

  // 5b. Lossless SWA Copy Roundtrip GPU-Event Latency (native 176 rows = 36,044,800 B & full 1024 rows = 209,715,200 B)
  const int N_CP = 50;
  d176_us  = (double*)malloc((size_t)N_CP * sizeof(double));
  f1024_us = (double*)malloc((size_t)N_CP * sizeof(double));
  if (!d176_us || !f1024_us) goto cleanup;
  int row_u4 = rt->swa_row_bytes / 16;
  int n176 = 176, n1024 = W, pos476 = 476, dst0 = 0, dir0 = 0, dir1 = 1;
  G4MinskyFrame* f0 = &rt->minsky_stack[0];
  for (int i = 0; i < N_CP; i++) {
    void* a_sv[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n176, &pos476, &dst0, &rt->swa_kv_mask, &row_u4, &dir0 };
    void* a_rs[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n176, &pos476, &dst0, &rt->swa_kv_mask, &row_u4, &dir1 };
    float ms = 0.0f;
    if (cuEventRecord(ev0, st) != CUDA_SUCCESS ||
        g4_launch(rt->gc.fn_swa_ring_copy_batch, st, (unsigned)n176, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_sv) != 0 ||
        g4_launch(rt->gc.fn_swa_ring_copy_batch, st, (unsigned)n176, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_rs) != 0 ||
        cuEventRecord(ev1, st) != CUDA_SUCCESS ||
        cuEventSynchronize(ev1) != CUDA_SUCCESS ||
        cuEventElapsedTime(&ms, ev0, ev1) != CUDA_SUCCESS) goto cleanup;
    d176_us[i] = (double)ms * 1000.0;
  }
  for (int i = 0; i < N_CP; i++) {
    void* a_sv[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n1024, &pos476, &dst0, &rt->swa_kv_mask, &row_u4, &dir0 };
    void* a_rs[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs, &f0->d_snap_k_ptrs, &f0->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n1024, &pos476, &dst0, &rt->swa_kv_mask, &row_u4, &dir1 };
    float ms = 0.0f;
    if (cuEventRecord(ev0, st) != CUDA_SUCCESS ||
        g4_launch(rt->gc.fn_swa_ring_copy_batch, st, (unsigned)n1024, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_sv) != 0 ||
        g4_launch(rt->gc.fn_swa_ring_copy_batch, st, (unsigned)n1024, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, a_rs) != 0 ||
        cuEventRecord(ev1, st) != CUDA_SUCCESS ||
        cuEventSynchronize(ev1) != CUDA_SUCCESS ||
        cuEventElapsedTime(&ms, ev0, ev1) != CUDA_SUCCESS) goto cleanup;
    f1024_us[i] = (double)ms * 1000.0;
  }
  qsort(d176_us,  (size_t)N_CP, sizeof(double), cmp_double);
  qsort(f1024_us, (size_t)N_CP, sizeof(double), cmp_double);
  double d176_p50_us  = pct_sorted(d176_us,  N_CP, 0.50);
  double d176_p99_us  = pct_sorted(d176_us,  N_CP, 0.99);
  double f1024_p50_us = pct_sorted(f1024_us, N_CP, 0.50);
  double f1024_p99_us = pct_sorted(f1024_us, N_CP, 0.99);

  // B7 / Pass 2 (P:1112): Honest qualification requires BOTH CUDA-event AND synchronized host-wall p95 < 10.0 us
  // separately for PUSH and POP, plus exact device-visible transitions and live restored continuation!
  int res_ev_p95_ok   = (st_push_ev.p95_us   < 10.0 && st_pop_ev.p95_us   < 10.0);
  int res_wall_p95_ok = (st_push_wall.p95_us < 10.0 && st_pop_wall.p95_us < 10.0);
  int d5_structural_ok = (d5_child_dpos_checks == 2 && post_gpu_dpos == 1500 && post_frame_meta[2] == 1500 &&
                          total_push_bytes == 0 && total_pop_bytes == 0 &&
                          h_glob_d5 == h_glob_ora && h_swa_d5 == h_swa_ora &&
                          d5_graph_used == 1 && d5_post_graph_match == 8 && d5_post_ret_diff.max_abs == 0.0 &&
                          st_push_ev.p50_us > 0.0 && st_pop_ev.p50_us > 0.0 &&
                          st_push_wall.p50_us > 0.0 && st_pop_wall.p50_us > 0.0);
  int resident_10us_qualified = (d5_structural_ok && res_ev_p95_ok && res_wall_p95_ok);
  int d5_pass = d5_structural_ok;
  fprintf(stderr, "  D5: 10k dual-domain | PUSH ev(p50=%.2f p95=%.2f) wall(p50=%.2f p95=%.2f) | POP ev(p50=%.2f p95=%.2f) wall(p50=%.2f p95=%.2f) us | bytes=%llu/%llu dpos=%d graph8=%d/8 ret=%.1e | res_10us_qual=%d (ev=%d wall=%d) -> %s\n",
          st_push_ev.p50_us, st_push_ev.p95_us, st_push_wall.p50_us, st_push_wall.p95_us,
          st_pop_ev.p50_us,  st_pop_ev.p95_us,  st_pop_wall.p50_us,  st_pop_wall.p95_us,
          (unsigned long long)total_push_bytes, (unsigned long long)total_pop_bytes,
          post_gpu_dpos, d5_post_graph_match, d5_post_ret_diff.max_abs,
          resident_10us_qualified, res_ev_p95_ok, res_wall_p95_ok, d5_pass ? "PASS" : "FAIL");

  if (sanitizer_meta_path && *sanitizer_meta_path) {
    sanitizer_meta_txt = json_read_file(sanitizer_meta_path);
    if (!sanitizer_meta_txt) {
      fprintf(stderr, "[lane-a] warning: could not read --sanitizer-meta %s\n", sanitizer_meta_path);
    }
  }

  double wall_s = (g4_now_ms() - t_wall0) / 1000.0;
  int overall_pass = (d1_pass && d2_pass && d4_pass && d5_pass && kv_k_untouched && rt->n_global_knorm_verified == 5);

  // ==========================================================================
  // WRITE COMPLETE JSON RECEIPT
  // ==========================================================================
  FILE* fp = fopen(out_json, "wb");
  if (!fp) { fprintf(stderr, "cannot open %s for writing\n", out_json); goto cleanup; }
  fprintf(fp, "{\n");
  fprintf(fp, "  \"lane\": \"lane_a_eureka_26b_cuda\",\n");
  fprintf(fp, "  \"revision\": \"v2_post_step4_audit_b1_b8\",\n");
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
  fprintf(fp, "    \"fold_enabled\": %s,\n", fold_enabled ? "true" : "false");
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
  fprintf(fp, "      \"M1026_rejected\": %s,\n", guard_m1026_rej ? "true" : "false");
  fprintf(fp, "      \"checked_overflow_guards_pass\": %s\n", guard_overflow_ok ? "true" : "false");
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
  fprintf(fp, "    \"native_protected_window_rows\": %d,\n", W);
  fprintf(fp, "    \"saved_pos\": 1500,\n");
  fprintf(fp, "    \"protected_interval\": \"[476, 1500)\",\n");
  fprintf(fp, "    \"zero_copy_physical_boundary_C_minus_W\": %d,\n", C - W);
  fprintf(fp, "    \"junk_len\": 1200,\n");
  fprintf(fp, "    \"peak_pos\": %d,\n", peak_pos_d);
  fprintf(fp, "    \"pos_after_pop\": %d,\n", pos_after_pop_d);
  fprintf(fp, "    \"delta_eviction\": {\n");
  fprintf(fp, "      \"evicted_swa_tokens\": %d,\n", delta_evicted_toks);
  fprintf(fp, "      \"saved_bytes\": %llu,\n", (unsigned long long)delta_saved_bytes);
  fprintf(fp, "      \"restored_bytes\": %llu,\n", (unsigned long long)delta_restored_bytes);
  fprintf(fp, "      \"global_kv_hash_equal\": %s,\n", (h_glob_d == h_glob_ora) ? "true" : "false");
  fprintf(fp, "      \"swa_full_W1024_window_hash_equal\": %s,\n", (h_swa_d == h_swa_ora) ? "true" : "false");
  fprintf(fp, "      \"ret_tf16_max_abs\": %.9e,\n", d2_delta_tf16_max_abs);
  fprintf(fp, "      \"ret_tf16_max_kl\": %.9e,\n", d2_delta_tf16_max_kl);
  fprintf(fp, "      \"ret_tf16_top1_match\": %d,\n", d2_delta_tf16_top1);
  fprintf(fp, "      \"ret_ar_step0_max_abs\": %.9e,\n", d2_delta_s0.max_abs);
  fprintf(fp, "      \"ret_ar_step15_max_abs\": %.9e,\n", d2_delta_s15.max_abs);
  fprintf(fp, "      \"greedy_16_match\": %d\n", d2_delta_tok_match);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"eager_full_window_1024\": {\n");
  fprintf(fp, "      \"saved_bytes\": %llu,\n", (unsigned long long)eager_saved_bytes);
  fprintf(fp, "      \"restored_bytes\": %llu,\n", (unsigned long long)eager_restored_bytes);
  fprintf(fp, "      \"global_kv_hash_equal\": %s,\n", (h_glob_e == h_glob_ora) ? "true" : "false");
  fprintf(fp, "      \"swa_full_W1024_window_hash_equal\": %s,\n", (h_swa_e == h_swa_ora) ? "true" : "false");
  fprintf(fp, "      \"ret_tf16_max_abs\": %.9e,\n", d2_eager_tf16_max_abs);
  fprintf(fp, "      \"ret_tf16_top1_match\": %d,\n", d2_eager_tf16_top1);
  fprintf(fp, "      \"ret_ar_step0_max_abs\": %.9e,\n", d2_eager_s0.max_abs);
  fprintf(fp, "      \"ret_ar_step15_max_abs\": %.9e,\n", d2_eager_s15.max_abs);
  fprintf(fp, "      \"greedy_16_match\": %d\n", d2_eager_tok_match);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"zero_copy_boundary_sweep\": {\n");
  fprintf(fp, "      \"junk64_saved_bytes\": %llu,\n", (unsigned long long)zc64_saved);
  fprintf(fp, "      \"junk64_ret_step0_max_abs\": %.9e,\n", d2_zc64_s0.max_abs);
  fprintf(fp, "      \"junk1024_saved_bytes\": %llu,\n", (unsigned long long)zc1024_saved);
  fprintf(fp, "      \"junk1024_swa_hash_equal\": %s,\n", (h_swa_zc1024 == h_swa_ora) ? "true" : "false");
  fprintf(fp, "      \"junk1024_ret_step0_max_abs\": %.9e,\n", d2_zc1024_s0.max_abs);
  fprintf(fp, "      \"junk1025_saved_bytes\": %llu,\n", (unsigned long long)b1025_saved);
  fprintf(fp, "      \"junk1025_restored_bytes\": %llu,\n", (unsigned long long)b1025_rest);
  fprintf(fp, "      \"junk1025_swa_hash_equal\": %s,\n", (h_swa_b1025 == h_swa_ora) ? "true" : "false");
  fprintf(fp, "      \"junk1025_ret_step0_max_abs\": %.9e\n", d2_b1025_s0.max_abs);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"nested_depth2_inner_evicting_peak3200\": {\n");
  fprintf(fp, "      \"peak_pos\": %d,\n", nested_peak);
  fprintf(fp, "      \"inner_evicted_rows\": %d,\n", nested_inner_evicted);
  fprintf(fp, "      \"inner_restored_bytes\": %llu,\n", (unsigned long long)n1_rest);
  fprintf(fp, "      \"outer_evicted_rows\": %d,\n", nested_outer_evicted);
  fprintf(fp, "      \"outer_restored_bytes\": %llu,\n", (unsigned long long)n0_rest);
  fprintf(fp, "      \"pos_mid\": %d,\n", pos_mid);
  fprintf(fp, "      \"mid_global_kv_hash_equal\": %s,\n", (h_glob_mid_pop == h_glob_mid_ora) ? "true" : "false");
  fprintf(fp, "      \"mid_swa_W1024_hash_equal\": %s,\n", (h_swa_mid_pop == h_swa_mid_ora) ? "true" : "false");
  fprintf(fp, "      \"pos_outer\": %d,\n", pos_out);
  fprintf(fp, "      \"outer_global_kv_hash_equal\": %s,\n", (h_glob_out_pop == h_glob_ora) ? "true" : "false");
  fprintf(fp, "      \"outer_swa_W1024_hash_equal\": %s,\n", (h_swa_out_pop == h_swa_ora) ? "true" : "false");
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
  fprintf(fp, "    \"kv_k_nan_poison_verified_vs_host_expected\": %s,\n", kv_k_untouched ? "true" : "false");
  fprintf(fp, "    \"analytic_global_kv_vram_saved_ctx4096_mib\": %.2f,\n", (double)global_kv_bytes_saved_ctx / 1048576.0);
  fprintf(fp, "    \"analytic_global_kv_vram_saved_128k_mib\": %.2f,\n", (double)global_kv_saved_128k / 1048576.0);
  fprintf(fp, "    \"canary_alloc_note\": \"canary_run_retains_kv_k_for_nan_poison_proof; analytic_savings_apply_when_fold_init=1\",\n");
  fprintf(fp, "    \"chat_prompt_tokens\": %d,\n", chat_len);
  fprintf(fp, "    \"exact_prefill_vs_dual\": {\"max_abs\": %.9e, \"kl\": %.9e, \"top1_match\": %d},\n",
          d3_exact_pf.max_abs, d3_exact_pf.kl, d3_exact_pf.top1_match);
  fprintf(fp, "    \"exact_teacher_forced_32_vs_dual\": {\"mean_kl\": %.9e, \"max_kl\": %.9e, \"max_abs\": %.9e, \"top1_match\": %d},\n",
          tf_mean_kl, tf_max_kl, tf_max_abs, tf_top1_match);
  fprintf(fp, "    \"exact_autoregressive_32_greedy_match\": %d,\n", exact_ar_match);
  fprintf(fp, "    \"fast_tg32_at_1500\": {\"dual_tps\": %.2f, \"fold_tps\": %.2f},\n",
          32000.0 / dual_dec_ms, 32000.0 / fold_dec_ms);
  fprintf(fp, "    \"local_smoke_kl_lt_1e4\": %s,\n", fold_smoke_ok ? "true" : "false");
  fprintf(fp, "    \"fold_enabled_qualified\": false,\n");
  fprintf(fp, "    \"production_qualification_status\": \"UNQUALIFIED_PENDING_VERDICT_GATES_V2_2300POS_PAIRED_CI\"\n");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"deliverable_4_immutable_lora_and_router_bias\": {\n");
  fprintf(fp, "    \"rank\": 64,\n");
  fprintf(fp, "    \"total_lora_bytes\": %llu,\n", (unsigned long long)layout_check.total_lora_bytes);
  fprintf(fp, "    \"total_lora_mb\": %.4f,\n", (double)layout_check.total_lora_bytes / 1e6);
  fprintf(fp, "    \"router_bias_bytes\": %llu,\n", (unsigned long long)layout_check.router_bias_bytes);
  fprintf(fp, "    \"w0_immutable_canary_match\": %s,\n", w0_immutable ? "true" : "false");
  fprintf(fp, "    \"fail_closed_nan_rejection\": {\"lora_bf16\": %s, \"router_bias_bf16\": %s, \"alpha\": %s},\n",
          b3_nan_lora_rejected ? "true" : "false",
          b3_nan_bias_rejected ? "true" : "false",
          b3_nan_alpha_rejected ? "true" : "false");
  fprintf(fp, "    \"zero_lora_prefill_max_abs\": %.9e,\n", d4_zero_pf.max_abs);
  fprintf(fp, "    \"zero_lora_decode15_max_abs\": %.9e,\n", d4_zero_d15.max_abs);
  fprintf(fp, "    \"zero_lora_greedy_16_match\": %d,\n", d4_zero_tok_match);
  fprintf(fp, "    \"nonzero_lora_bias_logit_shift_max_abs\": %.9e,\n", d4_nz_shift.max_abs);
  fprintf(fp, "    \"live_layer0_actual_input_additive_wq_lora_vs_fp64\": {\"full_rel\": %.9e, \"delta_rel\": %.9e, \"delta_rms\": %.9e},\n",
          d4_ref_rel, d4_delta_rel, d4_delta_rms);
  fprintf(fp, "    \"lane_b_export_compat_alpha128_r64\": {\n");
  fprintf(fp, "      \"prescaled_flag_set_dir\": %s,\n", lane_b_flag_ok ? "true" : "false");
  fprintf(fp, "      \"lane_b_dir_vs_unscaled_max_abs\": %.9e,\n", d4_laneb_vs_unsc.max_abs);
  fprintf(fp, "      \"prescaled_flag_set_g4la\": %s,\n", lane_b_conv_flag_ok ? "true" : "false");
  fprintf(fp, "      \"converted_g4la_vs_unscaled_max_abs\": %.9e,\n", d4_conv_vs_unsc.max_abs);
  fprintf(fp, "      \"naive_double_scale_negative_control_max_abs\": %.9e\n", d4_dbl_neg_ctrl.max_abs);
  fprintf(fp, "    },\n");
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
  fprintf(fp, "    \"architecture\": \"single_ring_co_resident_dpos_switched\",\n");
  fprintf(fp, "    \"n_switches\": %d,\n", N_SW);
  fprintf(fp, "    \"parent_pos\": 1500,\n");
  fprintf(fp, "    \"child_pos\": 1564,\n");
  fprintf(fp, "    \"delta_len\": 64,\n");
  fprintf(fp, "    \"measured_total_push_copy_bytes\": %llu,\n", (unsigned long long)total_push_bytes);
  fprintf(fp, "    \"measured_total_pop_copy_bytes\": %llu,\n", (unsigned long long)total_pop_bytes);
  fprintf(fp, "    \"device_state_verification\": {\n");
  fprintf(fp, "      \"child_gpu_dpos_1564_verified_count\": %d,\n", d5_child_dpos_checks);
  fprintf(fp, "      \"post_10k_gpu_dpos\": %d,\n", post_gpu_dpos);
  fprintf(fp, "      \"post_10k_frame_meta_pos\": %d,\n", post_frame_meta[2]);
  fprintf(fp, "      \"post_10k_global_kv_hash_equal\": %s,\n", (h_glob_d5 == h_glob_ora) ? "true" : "false");
  fprintf(fp, "      \"post_10k_swa_W1024_hash_equal\": %s,\n", (h_swa_d5 == h_swa_ora) ? "true" : "false");
  fprintf(fp, "      \"post_10k_graph_decode_used\": %d,\n", d5_graph_used);
  fprintf(fp, "      \"post_10k_graph_decode_8tok_match\": %d,\n", d5_post_graph_match);
  fprintf(fp, "      \"post_10k_ret_step0_max_abs\": %.9e\n", d5_post_ret_diff.max_abs);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"push_cuda_event_us\": {\n");   write_latency_json(fp, "      ", &st_push_ev);   fprintf(fp, "    },\n");
  fprintf(fp, "    \"pop_cuda_event_us\": {\n");    write_latency_json(fp, "      ", &st_pop_ev);    fprintf(fp, "    },\n");
  fprintf(fp, "    \"push_host_wall_sync_us\": {\n"); write_latency_json(fp, "      ", &st_push_wall); fprintf(fp, "    },\n");
  fprintf(fp, "    \"pop_host_wall_sync_us\": {\n");  write_latency_json(fp, "      ", &st_pop_wall);  fprintf(fp, "    },\n");
  fprintf(fp, "    \"resident_10us_cuda_event_p95_pass\": %s,\n", res_ev_p95_ok ? "true" : "false");
  fprintf(fp, "    \"resident_10us_host_wall_p95_pass\": %s,\n", res_wall_p95_ok ? "true" : "false");
  fprintf(fp, "    \"resident_10us_qualified\": %s,\n", resident_10us_qualified ? "true" : "false");
  fprintf(fp, "    \"swa_copy_roundtrip_gpu_event_us\": {\n");
  fprintf(fp, "      \"delta_176tok_34_375mib_p50\": %.2f,\n", d176_p50_us);
  fprintf(fp, "      \"delta_176tok_34_375mib_p99\": %.2f,\n", d176_p99_us);
  fprintf(fp, "      \"full_1024tok_200mib_p50\": %.2f,\n", f1024_p50_us);
  fprintf(fp, "      \"full_1024tok_200mib_p99\": %.2f\n", f1024_p99_us);
  fprintf(fp, "    },\n");
  fprintf(fp, "    \"pass\": %s\n", d5_pass ? "true" : "false");
  fprintf(fp, "  },\n");
  if (sanitizer_meta_txt) {
    fprintf(fp, "  \"compute_sanitizer_memcheck\": %s,\n", sanitizer_meta_txt);
  }
  fprintf(fp, "  \"verdict\": {\n");
  fprintf(fp, "    \"D1_swa_ring_fix\": %s,\n", d1_pass ? "true" : "false");
  fprintf(fp, "    \"D2_lossless_physical_rollback\": %s,\n", d2_pass ? "true" : "false");
  fprintf(fp, "    \"D3_global_scalar_fold_qualified\": false,\n");
  fprintf(fp, "    \"D4_immutable_lora_and_router_bias\": %s,\n", d4_pass ? "true" : "false");
  fprintf(fp, "    \"D5_cuda_event_10k_switches\": %s,\n", d5_pass ? "true" : "false");
  fprintf(fp, "    \"OVERALL_LANE_A_PASS\": %s\n", overall_pass ? "true" : "false");
  fprintf(fp, "  }\n");
  fprintf(fp, "}\n");
  fclose(fp);
  fprintf(stderr, "[lane-a] Wrote receipt to %s (OVERALL=%s, wall=%.2fs)\n",
          out_json, overall_pass ? "PASS" : "FAIL", wall_s);

  exit_rc = overall_pass ? 0 : 1;

cleanup:
  unlink(nvme_adapter_path);
  unlink(lane_b_g4la_path);
  cleanup_lane_b_export_dir(lane_b_dir);
  g4_lora_free(&ad_zero);
  g4_lora_free(&ad_nz);
  g4_lora_free(&ad_unsc);
  g4_lora_free(&ad_laneb);
  g4_lora_free(&ad_conv);
  g4_lora_free(&ad_dbl);
  if (ev0) cuEventDestroy(ev0);
  if (ev1) cuEventDestroy(ev1);
  free(sanitizer_meta_txt);
  free(d176_us); free(f1024_us);
  free(push_ev_us); free(pop_ev_us); free(push_wall_us); free(pop_wall_us);
  free(hx_l0); free(hy_base); free(hy_adapted); free(hA0); free(hB0);
  free(h_lora_unscaled); free(h_lora_prescaled); free(h_bias_zero);
  if (ora_tf_ret) { for (int s = 0; s < 16; s++) free(ora_tf_ret[s]); free(ora_tf_ret); }
  if (dual_tf_logits) { for (int s = 0; s < 32; s++) free(dual_tf_logits[s]); free(dual_tf_logits); }
  free(log_a); free(log_b); free(log_c); free(log_d15); free(log_z15);
  free(log_p1500_ora); free(log_unscaled);
  free(prompt_ids); free(junk_ids); free(ret_ids);
  if (rt) { g4_rt_free(rt); free(rt); }
  return exit_rc;
}
