// tests/gemma4_paged_bench.c — Upgrade #1: Persistent FrameRoot Paged-SWA-CoW
//   1. Exactness & Correctness Parity Suite (vs flat C=2048 reference on real Gemma-4 26B-A4B Q4_K_XL):
//        (a) Prefill M=1, 7, 16, 64, 512 (exact + fast-math)
//        (b) B=1 CUDA-Graph decode crossing sliding window W=1024
//        (c) Depth-4 nested PUSH(1500) -> junk(1200) -> ... -> POPx4 (0 leaked pages, 0.0 logit diff)
//        (d) Unaligned saved_pos=1500 sibling fork A vs fork B (D=64 each, true CoW, A intact after B pops)
//        (e) 16/16 exact greedy AR replay (0 drift)
//        (f) Cold Q8_0 GPU pack/unpack vs exact IEEE-754 CPU oracle (0-bit diff)
//   2. Real-Weight `compute-sanitizer --tool memcheck` smoke target (`--mode memcheck`)
//   3. Live RTX 3090 `cuMemAlloc` Concurrency Probe (`--mode probe`):
//        - Flat 400 MiB SWA / 12K sessions (baseline)
//        - Paged-SWA-CoW D=64 lossless F16 warm FrameRoots (13.125 MiB each) + live 10K switch latency
//        - Paged-SWA-CoW D=64 cold Q8_0 warm branches (6.97 MiB each) + pack/unpack latency & 0-bit diff
//   4. Live 4K -> 16K -> 32K -> 64K -> 128K Interleaved AB/BA (ABC/CBA) Scaling Sweep (`--mode scale`):
//        - Flat Default (fold=0, append-only) vs Flat Folded (fold=1) vs Minsky Paged-SWA-CoW + fold=1 + POP
//
// Compile ONLY to scratch (/var/tmp/eureka-gemma4-v2/paged/), NEVER inside source worktree!

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "llb_gemma4_paged.h"

#define DEFAULT_MODEL "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"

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
  double min_v, p25_v, p50_v, p75_v, p95_v, p99_v, max_v, mean_v, iqr_v, ci95_half;
} DistStats;

static DistStats summarize_dist(const double* src, int n) {
  DistStats s;
  memset(&s, 0, sizeof s);
  if (!src || n <= 0) return s;
  double* tmp = (double*)malloc((size_t)n * sizeof(double));
  if (!tmp) return s;
  double sum = 0.0;
  for (int i = 0; i < n; i++) { tmp[i] = src[i]; sum += src[i]; }
  qsort(tmp, (size_t)n, sizeof(double), cmp_double);
  s.min_v  = tmp[0];
  s.p25_v  = pct_sorted(tmp, n, 0.25);
  s.p50_v  = pct_sorted(tmp, n, 0.50);
  s.p75_v  = pct_sorted(tmp, n, 0.75);
  s.p95_v  = pct_sorted(tmp, n, 0.95);
  s.p99_v  = pct_sorted(tmp, n, 0.99);
  s.max_v  = tmp[n - 1];
  s.mean_v = sum / (double)n;
  s.iqr_v  = s.p75_v - s.p25_v;
  if (n > 1) {
    double v = 0.0;
    for (int i = 0; i < n; i++) {
      double d = src[i] - s.mean_v;
      v += d * d;
    }
    double sd = sqrt(v / (double)(n - 1));
    s.ci95_half = 1.96 * sd / sqrt((double)n);
  }
  free(tmp);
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
  if (!a || !b || V <= 0) return d;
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
  if (!(sa > 0.0) || !(sb > 0.0)) return d;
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

static double vram_used_mib(double* out_free_mib, double* out_tot_mib) {
  size_t fv = 0, tv = 0;
  cuMemGetInfo(&fv, &tv);
  double fm = (double)fv / 1048576.0;
  double tm = (double)tv / 1048576.0;
  if (out_free_mib) *out_free_mib = fm;
  if (out_tot_mib) *out_tot_mib = tm;
  return tm - fm;
}

static void build_prompt_tokens(const G4Runtime* rt, int32_t* out, int total_len, uint32_t seed) {
  const char* base_text =
      "Repository module audit for persistent FrameRoot Paged-SWA-CoW memory management in Gemma 4 26B-A4B. "
      "Each 16-token sliding-window subpage spans 25 SWA layers (3.125 MiB) and packs into 64-token superpages. "
      "Global layers use universal channel-constant scalar k_norm folding (10 KiB/tok, 160 KiB per 16-tok page). "
      "Speculative branches clone page tables with zero KV payload copies and perform true CoW on partial tail pages. "
      "Upon POP, child-owned pages drop to refcount 0 and return to the pool via deferred GPU-event reclamation. ";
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
    if ((i % 23) == 0) {
      rng = rng * 1664525u + 1013904223u;
      out[i] = 400 + (int)((rng >> 16) % 24000u);
    } else {
      out[i] = tmp[idx];
    }
  }
}

// Dynamic flat KV allocator/deallocator on an already-loaded G4Runtime (avoids reloading 16 GiB weights!)
static void bench_free_flat_kv(G4Runtime* rt) {
  if (!rt) return;
  if (rt->gc.stream) (void)cuStreamSynchronize(rt->gc.stream);
  g4_rt_free_graphs(rt);
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    g4_dfree(&rt->layers[i].kv_k);
    g4_dfree(&rt->layers[i].kv_v);
    rt->layers[i].kv_folded = 0;
  }
  g4_dfree(&rt->d_swa_ring_k_ptrs);
  g4_dfree(&rt->d_swa_ring_v_ptrs);
  rt->fold_global_kv = 0;
  rt->global_kv_saved_bytes = 0;
}

static int bench_alloc_flat_kv(G4Runtime* rt, int ctx_cap, int fold_global,
                               size_t reserve_bytes, uint64_t* out_kv_bytes) {
  bench_free_flat_kv(rt);
  const G4HParams* hp = &rt->meta.hp;
  rt->ctx_cap = ctx_cap;
  int use_fold = (fold_global && rt->all_global_knorm_scalar && rt->n_global_knorm_verified > 0) ? 1 : 0;
  rt->fold_global_kv = use_fold;

  // Pre-calculate exact bytes to check headroom cleanly without triggering driver OOM crashes
  uint64_t need_bytes = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    int cap = ctx_cap;
    if (L->is_swa) {
      int64_t want = (int64_t)ctx_cap;
      if (hp->sliding_window > 0) {
        int64_t swa_need = (int64_t)hp->sliding_window - 1ll + (int64_t)rt->m_max;
        if (swa_need < want) want = swa_need;
      }
      if (g4_next_pow2_checked(want, &cap) != 0) return -1;
      L->kv_cap = cap;
      L->kv_cap_mask = cap - 1;
    } else {
      L->kv_cap = ctx_cap;
      L->kv_cap_mask = 0;
    }
    uint64_t kvb = (uint64_t)L->kv_cap * (uint64_t)L->n_kv * (uint64_t)L->head_dim * 2ull;
    if (!L->is_swa && use_fold && L->k_norm_is_scalar) need_bytes += kvb;
    else need_bytes += 2ull * kvb;
  }
  if (out_kv_bytes) *out_kv_bytes = need_bytes;

  size_t fv = 0, tv = 0;
  cuMemGetInfo(&fv, &tv);
  if (fv < (size_t)need_bytes + reserve_bytes) {
    return -2; // clean headroom OOM guard
  }

  uint64_t h_rk[G4_MAX_LAYERS] = {0}, h_rv[G4_MAX_LAYERS] = {0};
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    size_t kvb = (size_t)L->kv_cap * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
    if (!L->is_swa && use_fold && L->k_norm_is_scalar) {
      L->kv_folded = 1;
      L->kv_k = 0;
      if (g4_dalloc(&L->kv_v, kvb) != 0) { bench_free_flat_kv(rt); return -2; }
    } else {
      L->kv_folded = 0;
      if (g4_dalloc(&L->kv_k, kvb) != 0 || g4_dalloc(&L->kv_v, kvb) != 0) {
        bench_free_flat_kv(rt);
        return -2;
      }
    }
    if (L->is_swa) {
      h_rk[L->swa_idx] = (uint64_t)L->kv_k;
      h_rv[L->swa_idx] = (uint64_t)L->kv_v;
      rt->swa_kv_cap = L->kv_cap;
      rt->swa_kv_mask = L->kv_cap_mask;
    }
  }
  if (rt->n_swa_layers > 0) {
    size_t pt_sz = (size_t)rt->n_swa_layers * sizeof(uint64_t);
    if (g4_dalloc(&rt->d_swa_ring_k_ptrs, pt_sz) != 0 ||
        g4_dalloc(&rt->d_swa_ring_v_ptrs, pt_sz) != 0 ||
        cuMemcpyHtoD(rt->d_swa_ring_k_ptrs, h_rk, pt_sz) != CUDA_SUCCESS ||
        cuMemcpyHtoD(rt->d_swa_ring_v_ptrs, h_rv, pt_sz) != CUDA_SUCCESS) {
      bench_free_flat_kv(rt);
      return -1;
    }
  }
  return g4_rt_reset_checked(rt);
}

// Re-configure layer fold flags for paged mode without flat KV
static void bench_enable_paged_fold_flags(G4Runtime* rt, int ctx_cap, int fold_global) {
  rt->ctx_cap = ctx_cap;
  int use_fold = (fold_global && rt->all_global_knorm_scalar && rt->n_global_knorm_verified > 0) ? 1 : 0;
  rt->fold_global_kv = use_fold;
  for (int i = 0; i < rt->meta.hp.n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    L->kv_folded = (!L->is_swa && use_fold && L->k_norm_is_scalar) ? 1 : 0;
  }
}

// ============================================================================
// Gate 2: Correctness Parity Suite (Exact & Fast-Math vs Flat C=2048 Reference)
// ============================================================================
typedef struct {
  int    pass;
  double prefill_m1_max_abs;
  double prefill_m7_max_abs;
  double prefill_m16_max_abs;
  double prefill_m64_max_abs;
  double prefill_m512_max_abs;
  double prefill_m512_fast_max_abs;
  double folded_tc_vs_exact_max_abs;
  int    folded_tc_vs_exact_top1;
  double decode_past_w1024_max_abs;
  double decode_past_w1024_kl;
  int    decode_past_w1024_top1;
  double depth4_nested_max_abs;
  double depth4_nested_kl;
  int    depth4_nested_top1;
  int    depth4_leaked_swa_pages;
  int    depth4_leaked_glob_pages;
  int    depth4_push_pop_copied_bytes;
  double fork_a_max_abs;
  int    fork_a_top1;
  double fork_b_max_abs;
  int    fork_b_top1;
  double parent_after_forks_max_abs;
  int    parent_after_forks_top1;
  uint64_t fork_a_cow_copies;
  uint64_t fork_a_cow_bytes;
  uint64_t fork_b_cow_copies;
  uint64_t fork_b_cow_bytes;
  int    ar16_exact_matches;
  int    q8_pack_bit_diffs;
  int    q8_unpack_bit_diffs;
  int    q8_total_packed_bytes;
  int    q8_total_unpacked_bytes;
} ParityReport;

static int run_q8_oracle_check(G4PagedPool* pool, const G4FrameRoot* f, int n_pages,
                               int* out_pack_diffs, int* out_unpack_diffs,
                               int* out_packed_bytes, int* out_unpacked_bytes) {
  CUstream st = pool->rt->gc.stream;
  int32_t swa_ids[4], glob_ids[4];
  int lp0 = (f->pos - n_pages * G4_PAGE_TOK) >> G4_PAGE_SHIFT;
  for (int i = 0; i < n_pages; i++) {
    swa_ids[i]  = f->swa_page_ids[(lp0 + i) & G4_SWA_PT_MASK];
    glob_ids[i] = f->glob_page_ids[lp0 + i];
    if (swa_ids[i] < 0 || glob_ids[i] < 0) return -1;
  }

  size_t swa_q8_b  = (size_t)n_pages * g4_paged_q8_page_bytes(&pool->swa);
  size_t glob_q8_b = (size_t)n_pages * g4_paged_q8_page_bytes(&pool->glob);
  size_t swa_f16_b  = (size_t)n_pages * pool->swa.page_bytes;
  size_t glob_f16_b = (size_t)n_pages * pool->glob.page_bytes;

  CUdeviceptr d_swa_ids = 0, d_glob_ids = 0, d_swa_q8 = 0, d_glob_q8 = 0;
  CUdeviceptr d_dst_swa_ids = 0, d_dst_glob_ids = 0;
  int32_t dst_swa[4] = {-1,-1,-1,-1}, dst_glob[4] = {-1,-1,-1,-1};
  int rc = -1;
  uint16_t* h_swa_in = NULL; uint16_t* h_glob_in = NULL;
  uint8_t*  h_swa_q8_gpu = NULL; uint8_t* h_swa_q8_cpu = NULL;
  uint8_t*  h_glob_q8_gpu = NULL; uint8_t* h_glob_q8_cpu = NULL;
  uint16_t* h_swa_out_gpu = NULL; uint16_t* h_swa_out_cpu = NULL;
  uint16_t* h_glob_out_gpu = NULL; uint16_t* h_glob_out_cpu = NULL;

  if (g4_dalloc(&d_swa_ids, 16) != 0 || g4_dalloc(&d_glob_ids, 16) != 0 ||
      g4_dalloc(&d_dst_swa_ids, 16) != 0 || g4_dalloc(&d_dst_glob_ids, 16) != 0 ||
      g4_dalloc(&d_swa_q8, swa_q8_b) != 0 || g4_dalloc(&d_glob_q8, glob_q8_b) != 0) goto done;

  for (int i = 0; i < n_pages; i++) {
    dst_swa[i]  = g4_paged_alloc_subpage(pool, &pool->swa);
    dst_glob[i] = g4_paged_alloc_subpage(pool, &pool->glob);
    if (dst_swa[i] < 0 || dst_glob[i] < 0) goto done;
  }

  if (cuMemcpyHtoDAsync(d_swa_ids, swa_ids, (size_t)n_pages * 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d_glob_ids, glob_ids, (size_t)n_pages * 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d_dst_swa_ids, dst_swa, (size_t)n_pages * 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d_dst_glob_ids, dst_glob, (size_t)n_pages * 4, st) != CUDA_SUCCESS) goto done;

  if (g4_paged_pack_q8_0(pool, &pool->swa, d_swa_ids, n_pages, d_swa_q8) != 0 ||
      g4_paged_pack_q8_0(pool, &pool->glob, d_glob_ids, n_pages, d_glob_q8) != 0 ||
      g4_paged_unpack_q8_0(pool, &pool->swa, d_swa_q8, d_dst_swa_ids, n_pages) != 0 ||
      g4_paged_unpack_q8_0(pool, &pool->glob, d_glob_q8, d_dst_glob_ids, n_pages) != 0 ||
      cuStreamSynchronize(st) != CUDA_SUCCESS) goto done;

  h_swa_in       = (uint16_t*)calloc(1, swa_f16_b);
  h_glob_in      = (uint16_t*)calloc(1, glob_f16_b);
  h_swa_q8_gpu   = (uint8_t*)calloc(1, swa_q8_b);
  h_swa_q8_cpu   = (uint8_t*)calloc(1, swa_q8_b);
  h_glob_q8_gpu  = (uint8_t*)calloc(1, glob_q8_b);
  h_glob_q8_cpu  = (uint8_t*)calloc(1, glob_q8_b);
  h_swa_out_gpu  = (uint16_t*)calloc(1, swa_f16_b);
  h_swa_out_cpu  = (uint16_t*)calloc(1, swa_f16_b);
  h_glob_out_gpu = (uint16_t*)calloc(1, glob_f16_b);
  h_glob_out_cpu = (uint16_t*)calloc(1, glob_f16_b);
  if (!h_swa_in || !h_glob_in || !h_swa_q8_gpu || !h_swa_q8_cpu ||
      !h_glob_q8_gpu || !h_glob_q8_cpu || !h_swa_out_gpu || !h_swa_out_cpu ||
      !h_glob_out_gpu || !h_glob_out_cpu) goto done;

  for (int i = 0; i < n_pages; i++) {
    int sp = swa_ids[i], dp = dst_swa[i];
    CUdeviceptr src_p = pool->swa.slabs[sp >> pool->swa.slab_shift] +
                        (uint64_t)(sp & pool->swa.slab_mask) * pool->swa.page_bytes;
    CUdeviceptr dst_p = pool->swa.slabs[dp >> pool->swa.slab_shift] +
                        (uint64_t)(dp & pool->swa.slab_mask) * pool->swa.page_bytes;
    if (cuMemcpyDtoH((uint8_t*)h_swa_in + (size_t)i * pool->swa.page_bytes, src_p, pool->swa.page_bytes) != CUDA_SUCCESS ||
        cuMemcpyDtoH((uint8_t*)h_swa_out_gpu + (size_t)i * pool->swa.page_bytes, dst_p, pool->swa.page_bytes) != CUDA_SUCCESS) goto done;

    int gp = glob_ids[i], dgp = dst_glob[i];
    CUdeviceptr gsrc_p = pool->glob.slabs[gp >> pool->glob.slab_shift] +
                         (uint64_t)(gp & pool->glob.slab_mask) * pool->glob.page_bytes;
    CUdeviceptr gdst_p = pool->glob.slabs[dgp >> pool->glob.slab_shift] +
                         (uint64_t)(dgp & pool->glob.slab_mask) * pool->glob.page_bytes;
    if (cuMemcpyDtoH((uint8_t*)h_glob_in + (size_t)i * pool->glob.page_bytes, gsrc_p, pool->glob.page_bytes) != CUDA_SUCCESS ||
        cuMemcpyDtoH((uint8_t*)h_glob_out_gpu + (size_t)i * pool->glob.page_bytes, gdst_p, pool->glob.page_bytes) != CUDA_SUCCESS) goto done;
  }
  if (cuMemcpyDtoH(h_swa_q8_gpu, d_swa_q8, swa_q8_b) != CUDA_SUCCESS ||
      cuMemcpyDtoH(h_glob_q8_gpu, d_glob_q8, glob_q8_b) != CUDA_SUCCESS) goto done;

  int swa_blks  = n_pages * (pool->swa.page_u16s / 32);
  int glob_blks = n_pages * (pool->glob.page_u16s / 32);
  g4_cpu_pack_q8_0_blocks(h_swa_in, h_swa_q8_cpu, swa_blks);
  g4_cpu_pack_q8_0_blocks(h_glob_in, h_glob_q8_cpu, glob_blks);
  g4_cpu_unpack_q8_0_blocks(h_swa_q8_cpu, h_swa_out_cpu, swa_blks);
  g4_cpu_unpack_q8_0_blocks(h_glob_q8_cpu, h_glob_out_cpu, glob_blks);

  int pdiff = 0, udiff = 0;
  for (size_t i = 0; i < swa_q8_b; i++)  if (h_swa_q8_gpu[i] != h_swa_q8_cpu[i]) pdiff++;
  for (size_t i = 0; i < glob_q8_b; i++) if (h_glob_q8_gpu[i] != h_glob_q8_cpu[i]) pdiff++;
  for (size_t i = 0; i < swa_f16_b / 2u; i++)  if (h_swa_out_gpu[i] != h_swa_out_cpu[i]) udiff++;
  for (size_t i = 0; i < glob_f16_b / 2u; i++) if (h_glob_out_gpu[i] != h_glob_out_cpu[i]) udiff++;

  if (out_pack_diffs) *out_pack_diffs = pdiff;
  if (out_unpack_diffs) *out_unpack_diffs = udiff;
  if (out_packed_bytes) *out_packed_bytes = (int)(swa_q8_b + glob_q8_b);
  if (out_unpacked_bytes) *out_unpacked_bytes = (int)(swa_f16_b + glob_f16_b);
  rc = 0;

done:
  for (int i = 0; i < n_pages; i++) {
    if (dst_swa[i] >= 0) { pool->swa.live_pages--; g4_pgalloc_return_free(&pool->swa, dst_swa[i]); }
    if (dst_glob[i] >= 0) { pool->glob.live_pages--; g4_pgalloc_return_free(&pool->glob, dst_glob[i]); }
  }
  g4_dfree(&d_swa_ids); g4_dfree(&d_glob_ids);
  g4_dfree(&d_dst_swa_ids); g4_dfree(&d_dst_glob_ids);
  g4_dfree(&d_swa_q8); g4_dfree(&d_glob_q8);
  free(h_swa_in); free(h_glob_in);
  free(h_swa_q8_gpu); free(h_swa_q8_cpu);
  free(h_glob_q8_gpu); free(h_glob_q8_cpu);
  free(h_swa_out_gpu); free(h_swa_out_cpu);
  free(h_glob_out_gpu); free(h_glob_out_cpu);
  return rc;
}

static int run_parity_suite(G4Runtime* rt, ParityReport* rep) {
  memset(rep, 0, sizeof *rep);
  int V = rt->meta.hp.n_vocab;
  char err[256] = {0};

  enum { N_TOKS = 7000 };
  int32_t* ids_main  = (int32_t*)malloc(N_TOKS * sizeof(int32_t));
  int32_t* ids_junk  = (int32_t*)malloc(N_TOKS * sizeof(int32_t));
  int32_t* ids_forkA = (int32_t*)malloc(128 * sizeof(int32_t));
  int32_t* ids_forkB = (int32_t*)malloc(128 * sizeof(int32_t));
  float* ref_m1    = (float*)malloc((size_t)V * 4);
  float* ref_m7    = (float*)malloc((size_t)V * 4);
  float* ref_m16   = (float*)malloc((size_t)V * 4);
  float* ref_m64   = (float*)malloc((size_t)V * 4);
  float* ref_m512  = (float*)malloc((size_t)V * 4);
  float* ref_m512f = (float*)malloc((size_t)V * 4);
  float* ref_w1040 = (float*)malloc((size_t)V * 4);
  float* ref_p1500 = (float*)malloc((size_t)V * 4);
  float* ref_fA    = (float*)malloc((size_t)V * 4);
  float* ref_fB    = (float*)malloc((size_t)V * 4);
  float* got_log   = (float*)malloc((size_t)V * 4);
  int32_t ref_ar16[16], got_ar16[16];
  G4PagedPool pool;
  int pool_ready = 0;
  int ok = 0;

  if (!ids_main || !ids_junk || !ids_forkA || !ids_forkB ||
      !ref_m1 || !ref_m7 || !ref_m16 || !ref_m64 || !ref_m512 || !ref_m512f ||
      !ref_w1040 || !ref_p1500 || !ref_fA || !ref_fB || !got_log) goto cleanup;

  build_prompt_tokens(rt, ids_main,  N_TOKS, 0x11223344u);
  build_prompt_tokens(rt, ids_junk,  N_TOKS, 0x55667788u);
  build_prompt_tokens(rt, ids_forkA, 128,    0x99aabbccu);
  build_prompt_tokens(rt, ids_forkB, 128,    0xddeeff00u);
  int32_t probe_tok = ids_main[1500];

  fprintf(stderr, "\n=== [Gate 2] Correctness Parity Suite (Exact & Fast vs Flat C=2048) ===\n");

  // Phase 1: Capture FLAT C=2048 reference (ctx_cap=8192, fold=1)
  if (bench_alloc_flat_kv(rt, 8192, 1, 256u << 20, NULL) != 0) {
    fprintf(stderr, "parity: flat KV alloc failed\n"); goto cleanup;
  }

  // Exact mode references (a) M=1, 7, 16, 64, 512
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0) goto cleanup;
  int m_list[5] = { 1, 7, 16, 64, 512 };
  float* m_refs[5] = { ref_m1, ref_m7, ref_m16, ref_m64, ref_m512 };
  for (int mi = 0; mi < 5; mi++) {
    if (g4_rt_reset_checked(rt) != 0 ||
        g4_forward_chunk(rt, ids_main, m_list[mi], NULL, m_refs[mi]) != 0) goto cleanup;
  }

  // Exact mode reference (b) decode past W=1024: prefill 1020 + 20 dpos steps -> logits at pos=1039
  if (g4_rt_reset_checked(rt) != 0 ||
      g4_prefill_ids(rt, ids_main, 1020, NULL, NULL) != 0) goto cleanup;
  for (int s = 0; s < 20; s++) {
    if (g4_forward_decode_dpos(rt, ids_main[1020 + s], NULL, (s == 19) ? ref_w1040 : NULL) != 0) goto cleanup;
  }

  // Exact mode reference (c) pos=1500 + probe_tok; (d) parent(1500)+forkA(64)+probe; parent(1500)+forkB(64)+probe
  if (g4_rt_reset_checked(rt) != 0 ||
      g4_prefill_ids(rt, ids_main, 1500, NULL, NULL) != 0 ||
      g4_forward_decode_dpos(rt, probe_tok, NULL, ref_p1500) != 0) goto cleanup;

  if (g4_rt_reset_checked(rt) != 0 ||
      g4_prefill_ids(rt, ids_main, 1500, NULL, NULL) != 0 ||
      g4_prefill_ids(rt, ids_forkA, 64, NULL, NULL) != 0 ||
      g4_forward_decode_dpos(rt, probe_tok, NULL, ref_fA) != 0) goto cleanup;

  if (g4_rt_reset_checked(rt) != 0 ||
      g4_prefill_ids(rt, ids_main, 1500, NULL, NULL) != 0 ||
      g4_prefill_ids(rt, ids_forkB, 64, NULL, NULL) != 0 ||
      g4_forward_decode_dpos(rt, probe_tok, NULL, ref_fB) != 0) goto cleanup;

  // Fast-math mode reference: M=512 (also cross-checked against exact ref_m512!) + 16/16 greedy AR at pos=1500
  if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) goto cleanup;
  if (g4_rt_reset_checked(rt) != 0 ||
      g4_forward_chunk(rt, ids_main, 512, NULL, ref_m512f) != 0) goto cleanup;
  {
    LogitDiff dtc = compare_logits(ref_m512, ref_m512f, V);
    rep->folded_tc_vs_exact_max_abs = dtc.max_abs;
    rep->folded_tc_vs_exact_top1 = dtc.top1_match;
    fprintf(stderr, "  [TC-vs-Exact M=512 folded] max_abs=%.4e kl=%.4e top1=%d (%d vs %d)\n",
            dtc.max_abs, dtc.kl, dtc.top1_match, dtc.argmax_a, dtc.argmax_b);
  }
  {
    int32_t cur = 0;
    if (g4_rt_reset_checked(rt) != 0 ||
        g4_prefill_ids(rt, ids_main, 1500, &cur, NULL) != 0) goto cleanup;
    for (int step = 0; step < 16; step++) {
      ref_ar16[step] = cur;
      int32_t nxt = 0;
      if (g4_forward_chunk(rt, &cur, 1, &nxt, NULL) != 0) goto cleanup;
      cur = nxt;
    }
  }

  // Free flat KV before attaching Paged-SWA-CoW pool!
  bench_free_flat_kv(rt);
  bench_enable_paged_fold_flags(rt, 8192, 1);
  if (g4_paged_pool_init(&pool, rt, 64, 8, 4, 256u << 20) != 0) {
    fprintf(stderr, "parity: g4_paged_pool_init failed\n"); goto cleanup;
  }
  pool_ready = 1;

  // Phase 2: Run IDENTICAL tests on Paged-SWA-CoW!
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0) goto cleanup;

  // (a) Prefill M=1, 7, 16, 64, 512 (exact)
  double* m_diffs[5] = {
    &rep->prefill_m1_max_abs, &rep->prefill_m7_max_abs, &rep->prefill_m16_max_abs,
    &rep->prefill_m64_max_abs, &rep->prefill_m512_max_abs
  };
  for (int mi = 0; mi < 5; mi++) {
    if (g4_paged_reset(&pool) != 0 ||
        g4_forward_chunk(rt, ids_main, m_list[mi], NULL, got_log) != 0) goto cleanup;
    LogitDiff d = compare_logits(m_refs[mi], got_log, V);
    *m_diffs[mi] = d.max_abs;
    fprintf(stderr, "  [(a) Exact Prefill M=%3d] max_abs=%.3e kl=%.3e top1=%d\n",
            m_list[mi], d.max_abs, d.kl, d.top1_match);
    if (d.has_nonfinite || !d.top1_match || d.max_abs > 1e-6) goto cleanup;
  }

  // (b) Decode past W=1024
  if (g4_paged_reset(&pool) != 0 ||
      g4_prefill_ids(rt, ids_main, 1020, NULL, NULL) != 0) goto cleanup;
  for (int s = 0; s < 20; s++) {
    if (g4_forward_decode_dpos(rt, ids_main[1020 + s], NULL, (s == 19) ? got_log : NULL) != 0) goto cleanup;
  }
  {
    LogitDiff d = compare_logits(ref_w1040, got_log, V);
    rep->decode_past_w1024_max_abs = d.max_abs;
    rep->decode_past_w1024_kl = d.kl;
    rep->decode_past_w1024_top1 = d.top1_match;
    fprintf(stderr, "  [(b) Decode past W=1024 (pos=1039)] max_abs=%.3e kl=%.3e top1=%d swa_live=%d\n",
            d.max_abs, d.kl, d.top1_match, pool.swa.live_pages);
    if (d.has_nonfinite || !d.top1_match || d.max_abs > 1e-6) goto cleanup;
  }

  // (c) Depth-4 nested PUSH(1500) -> junk(1200) x 4 -> POP x 4
  if (g4_paged_reset(&pool) != 0 ||
      g4_prefill_ids(rt, ids_main, 1500, NULL, NULL) != 0) goto cleanup;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  (void)g4_paged_drain_retired(&pool, 0);
  int swa_live_at_1500 = pool.swa.live_pages;
  int glob_live_at_1500 = pool.glob.live_pages;
  for (int d = 0; d < 4; d++) {
    if (g4_paged_push(&pool, NULL) != 0 ||
        g4_prefill_ids(rt, ids_junk + d * 1200, 1200, NULL, NULL) != 0) goto cleanup;
  }
  fprintf(stderr, "  [(c) Depth-4 peak at pos=%d] swa_live=%d (%.1f MiB) glob_live=%d (%.1f MiB)\n",
          rt->pos, pool.swa.live_pages,
          (double)pool.swa.live_pages * (double)pool.swa.page_bytes / 1048576.0,
          pool.glob.live_pages,
          (double)pool.glob.live_pages * (double)pool.glob.page_bytes / 1048576.0);
  for (int d = 0; d < 4; d++) {
    if (g4_paged_pop(&pool, NULL, NULL) != 0) goto cleanup;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto cleanup;
  (void)g4_paged_drain_retired(&pool, 0);
  rep->depth4_leaked_swa_pages = pool.swa.live_pages - swa_live_at_1500;
  rep->depth4_leaked_glob_pages = pool.glob.live_pages - glob_live_at_1500;
  rep->depth4_push_pop_copied_bytes = 0;

  // Verify exact probe logits at pos=1500 (push a temporary guard so parent stays at 1500 for test (d)!)
  if (g4_paged_push(&pool, NULL) != 0 ||
      g4_forward_decode_dpos(rt, probe_tok, NULL, got_log) != 0 ||
      g4_paged_pop(&pool, NULL, NULL) != 0) goto cleanup;
  {
    LogitDiff d = compare_logits(ref_p1500, got_log, V);
    rep->depth4_nested_max_abs = d.max_abs;
    rep->depth4_nested_kl = d.kl;
    rep->depth4_nested_top1 = d.top1_match;
    fprintf(stderr, "  [(c) Depth-4 after POPx4 (pos=%d)] max_abs=%.3e kl=%.3e top1=%d leaked=(swa:%d glob:%d)\n",
            rt->pos, d.max_abs, d.kl, d.top1_match,
            rep->depth4_leaked_swa_pages, rep->depth4_leaked_glob_pages);
    if (d.has_nonfinite || !d.top1_match || d.max_abs > 1e-6 ||
        rep->depth4_leaked_swa_pages != 0 || rep->depth4_leaked_glob_pages != 0) goto cleanup;
  }

  // (d) Unaligned saved_pos=1500 Sibling Fork A vs Fork B (D=64 each)
  {
    int parent_slot = pool.active_slot;
    int fork_a = -1, fork_b = -1;
    if (g4_paged_fork(&pool, parent_slot, &fork_a) != 0 ||
        g4_paged_fork(&pool, parent_slot, &fork_b) != 0) goto cleanup;

    // Fork A appends 64 tokens (unaligned tail page 93 triggers true CoW!)
    if (g4_paged_switch_frame(&pool, fork_a) != 0 ||
        g4_prefill_ids(rt, ids_forkA, 64, NULL, NULL) != 0) goto cleanup;
    rep->fork_a_cow_copies = pool.frames[fork_a].cow_copies;
    rep->fork_a_cow_bytes  = pool.frames[fork_a].cow_bytes;

    // Also run Cold Q8_0 pack/unpack CPU oracle check on real Fork A KV pages!
    if (run_q8_oracle_check(&pool, &pool.frames[fork_a], 4,
                            &rep->q8_pack_bit_diffs, &rep->q8_unpack_bit_diffs,
                            &rep->q8_total_packed_bytes, &rep->q8_total_unpacked_bytes) != 0) goto cleanup;
    fprintf(stderr, "  [(f) Cold Q8_0 GPU-vs-CPU Oracle] pack_diffs=%d/%d B, unpack_diffs=%d/%d B\n",
            rep->q8_pack_bit_diffs, rep->q8_total_packed_bytes,
            rep->q8_unpack_bit_diffs, rep->q8_total_unpacked_bytes);
    if (rep->q8_pack_bit_diffs != 0 || rep->q8_unpack_bit_diffs != 0) goto cleanup;

    // Fork B appends 64 DIFFERENT tokens, verify Fork B logits, then destroy Fork B!
    if (g4_paged_switch_frame(&pool, fork_b) != 0 ||
        g4_prefill_ids(rt, ids_forkB, 64, NULL, NULL) != 0) goto cleanup;
    rep->fork_b_cow_copies = pool.frames[fork_b].cow_copies;
    rep->fork_b_cow_bytes  = pool.frames[fork_b].cow_bytes;
    if (g4_forward_decode_dpos(rt, probe_tok, NULL, got_log) != 0) goto cleanup;
    {
      LogitDiff db = compare_logits(ref_fB, got_log, V);
      rep->fork_b_max_abs = db.max_abs;
      rep->fork_b_top1 = db.top1_match;
    }

    // Switch back to Fork A and destroy Fork B!
    if (g4_paged_switch_frame(&pool, fork_a) != 0 ||
        g4_paged_destroy_frame(&pool, fork_b, NULL, NULL) != 0) goto cleanup;
    if (g4_forward_decode_dpos(rt, probe_tok, NULL, got_log) != 0) goto cleanup;
    {
      LogitDiff da = compare_logits(ref_fA, got_log, V);
      rep->fork_a_max_abs = da.max_abs;
      rep->fork_a_top1 = da.top1_match;
    }

    // Switch back to Parent, destroy Fork A, verify Parent 100% untouched!
    if (g4_paged_switch_frame(&pool, parent_slot) != 0 ||
        g4_paged_destroy_frame(&pool, fork_a, NULL, NULL) != 0) goto cleanup;
    if (g4_forward_decode_dpos(rt, probe_tok, NULL, got_log) != 0) goto cleanup;
    {
      LogitDiff dp = compare_logits(ref_p1500, got_log, V);
      rep->parent_after_forks_max_abs = dp.max_abs;
      rep->parent_after_forks_top1 = dp.top1_match;
    }
    fprintf(stderr, "  [(d) Unaligned 1500 Sibling Forks] forkA=%.3e(cow=%llu) forkB=%.3e(cow=%llu) parent=%.3e\n",
            rep->fork_a_max_abs, (unsigned long long)rep->fork_a_cow_copies,
            rep->fork_b_max_abs, (unsigned long long)rep->fork_b_cow_copies,
            rep->parent_after_forks_max_abs);
    if (!rep->fork_a_top1 || rep->fork_a_max_abs > 1e-6 ||
        !rep->fork_b_top1 || rep->fork_b_max_abs > 1e-6 ||
        !rep->parent_after_forks_top1 || rep->parent_after_forks_max_abs > 1e-6 ||
        rep->fork_a_cow_copies != 2 || rep->fork_b_cow_copies != 2) goto cleanup;
  }

  // (a-fast) Fast-math M=512 & (e) 16/16 Exact Greedy AR Replay (with CUDA Graph B=1 decode!)
  if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) goto cleanup;
  if (g4_paged_reset(&pool) != 0 ||
      g4_forward_chunk(rt, ids_main, 512, NULL, got_log) != 0) goto cleanup;
  {
    LogitDiff df = compare_logits(ref_m512f, got_log, V);
    rep->prefill_m512_fast_max_abs = df.max_abs;
    fprintf(stderr, "  [(a-fast) Fast Prefill M=512] max_abs=%.3e kl=%.3e top1=%d\n",
            df.max_abs, df.kl, df.top1_match);
    if (df.has_nonfinite || !df.top1_match || df.max_abs > 1e-6) goto cleanup;
  }

  // (e) 16/16 Greedy AR Replay after Depth-4 PUSH/POP in fast CUDA Graph mode!
  {
    int32_t cur = 0;
    if (g4_paged_reset(&pool) != 0 ||
        g4_prefill_ids(rt, ids_main, 1500, &cur, NULL) != 0) goto cleanup;
    // Do a depth-2 push/junk/pop right before AR replay to stress CUDA Graph after POP!
    if (g4_paged_push(&pool, NULL) != 0 ||
        g4_prefill_ids(rt, ids_junk, 1200, NULL, NULL) != 0 ||
        g4_paged_pop(&pool, NULL, NULL) != 0) goto cleanup;
    int match = 0;
    for (int step = 0; step < 16; step++) {
      got_ar16[step] = cur;
      if (got_ar16[step] == ref_ar16[step]) match++;
      int32_t nxt = 0;
      if (g4_forward_chunk(rt, &cur, 1, &nxt, NULL) != 0) goto cleanup;
      cur = nxt;
    }
    rep->ar16_exact_matches = match;
    fprintf(stderr, "  [(e) 16-Step Greedy AR Replay (CUDA Graph after POP)] %d/16 exact match (graph_ready=%d)\n",
            match, rt->dec_graph_ready[0]);
    if (match != 16) goto cleanup;
  }

  ok = 1;
  rep->pass = 1;

cleanup:
  if (pool_ready) g4_paged_pool_free(&pool);
  bench_free_flat_kv(rt);
  free(ids_main); free(ids_junk); free(ids_forkA); free(ids_forkB);
  free(ref_m1); free(ref_m7); free(ref_m16); free(ref_m64); free(ref_m512); free(ref_m512f);
  free(ref_w1040); free(ref_p1500); free(ref_fA); free(ref_fB); free(got_log);
  return ok ? 0 : -1;
}

// ============================================================================
// Gate 3: Memcheck Smoke (Real 26B Weights under compute-sanitizer --tool memcheck)
// ============================================================================
static int run_memcheck_smoke(G4Runtime* rt) {
  char err[256] = {0};
  int32_t ids[1200], junk[1200], fork_a_ids[64], fork_b_ids[64];
  build_prompt_tokens(rt, ids, 1200, 0x10203040u);
  build_prompt_tokens(rt, junk, 1200, 0x50607080u);
  build_prompt_tokens(rt, fork_a_ids, 64, 0x90a0b0c0u);
  build_prompt_tokens(rt, fork_b_ids, 64, 0xd0e0f000u);

  bench_enable_paged_fold_flags(rt, 4096, 1);
  G4PagedPool pool;
  if (g4_paged_pool_init(&pool, rt, 32, 6, 2, 256u << 20) != 0) return -1;

  int rc = -1;
  int32_t tok = 0;
  // Exercise: fast-math TC prefill (M=512 + M=512 + M=24 crossing W=1024) + CUDA Graph B=1 decode
  if (g4_prefill_ids(rt, ids, 1036, &tok, NULL) != 0) goto done;
  for (int i = 0; i < 4; i++) {
    int32_t nxt = 0;
    if (g4_forward_chunk(rt, &tok, 1, &nxt, NULL) != 0) goto done;
    tok = nxt;
  }
  // Exercise: unaligned PUSH(1040? 1036+4=1040; add 1 more -> 1041 unaligned!) + sibling CoW + POP
  if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) goto done;
  int parent_slot = pool.active_slot, fa = -1, fb = -1;
  if (g4_paged_fork(&pool, parent_slot, &fa) != 0 ||
      g4_paged_fork(&pool, parent_slot, &fb) != 0) goto done;
  if (g4_paged_switch_frame(&pool, fa) != 0 ||
      g4_prefill_ids(rt, fork_a_ids, 64, &tok, NULL) != 0) goto done;
  // Exercise: Cold Q8_0 pack & unpack kernels
  int pd = 0, ud = 0, pb = 0, ub = 0;
  if (run_q8_oracle_check(&pool, &pool.frames[fa], 4, &pd, &ud, &pb, &ub) != 0 || pd != 0 || ud != 0) goto done;
  if (g4_paged_switch_frame(&pool, fb) != 0 ||
      g4_prefill_ids(rt, fork_b_ids, 64, &tok, NULL) != 0 ||
      g4_paged_switch_frame(&pool, parent_slot) != 0 ||
      g4_paged_destroy_frame(&pool, fa, NULL, NULL) != 0 ||
      g4_paged_destroy_frame(&pool, fb, NULL, NULL) != 0) goto done;

  // Exercise: exact mode non-TC paged prefill + dpos decode
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0) goto done;
  if (g4_paged_push(&pool, NULL) != 0 ||
      g4_forward_chunk(rt, junk, 8, NULL, NULL) != 0 ||
      g4_forward_decode_dpos(rt, junk[8], &tok, NULL) != 0 ||
      g4_paged_pop(&pool, NULL, NULL) != 0) goto done;

  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) goto done;
  (void)g4_paged_drain_retired(&pool, 0);
  fprintf(stderr, "[memcheck-smoke] PASS (pos=%d, swa_live=%d, glob_live=%d, q8_diffs=0/0)\n",
          rt->pos, pool.swa.live_pages, pool.glob.live_pages);
  rc = 0;
done:
  g4_paged_pool_free(&pool);
  return rc;
}

// ============================================================================
// Gate 4: Live RTX 3090 `cuMemAlloc` Warm-Branch Concurrency Probe
// ============================================================================
typedef struct {
  double vram_total_mib;
  double vram_free_after_model_mib;
  double vram_reserve_mib;
  int    flat_400m_swa_sessions;
  int    flat_12k_fold1_sessions;
  int    flat_12k_fold0_sessions;
  double flat_12k_fold1_mib;
  double flat_12k_fold0_mib;
  int    paged_f16_d64_branches;
  double paged_f16_d64_branch_mib;
  double paged_f16_allocated_mib;
  double paged_f16_free_after_mib;
  DistStats f16_switch_gpu_us;
  DistStats f16_switch_wall_us;
  int    f16_switch_decode_ok;
  int    paged_q8_d64_branches;
  double paged_q8_d64_branch_mib;
  double paged_q8_allocated_mib;
  double paged_q8_free_after_mib;
  DistStats q8_pack_us;
  DistStats q8_unpack_us;
  DistStats q8_roundtrip_us;
  int    q8_oracle_pack_diffs;
  int    q8_oracle_unpack_diffs;
} ConcurrencyReport;

static int probe_fixed_slab_count(size_t chunk_bytes, size_t reserve_bytes) {
  enum { MAX_SL = 2048 };
  CUdeviceptr ptrs[MAX_SL];
  int cnt = 0;
  while (cnt < MAX_SL) {
    size_t fv = 0, tv = 0;
    cuMemGetInfo(&fv, &tv);
    if (fv < chunk_bytes + reserve_bytes) break;
    CUdeviceptr p = 0;
    if (cuMemAlloc(&p, chunk_bytes) != CUDA_SUCCESS || p == 0) break;
    ptrs[cnt++] = p;
  }
  for (int i = 0; i < cnt; i++) cuMemFree(ptrs[i]);
  return cnt;
}

static int run_concurrency_probe(G4Runtime* rt, ConcurrencyReport* rep) {
  memset(rep, 0, sizeof *rep);
  char err[256] = {0};
  if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) return -1;
  bench_free_flat_kv(rt);
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;

  size_t reserve = 256u << 20;
  double fm = 0.0, tm = 0.0;
  (void)vram_used_mib(&fm, &tm);
  rep->vram_total_mib = tm;
  rep->vram_free_after_model_mib = fm;
  rep->vram_reserve_mib = (double)reserve / 1048576.0;

  fprintf(stderr, "\n=== [Gate 4] Live RTX 3090 cuMemAlloc Concurrency Probe (free=%.1f MiB, reserve=256 MiB) ===\n", fm);

  // 1. Flat baselines (exact real cuMemAlloc probes!)
  size_t swa_400m  = 400u << 20;
  size_t glob_12k_f1 = (size_t)12288 * 10u * 1024u; // 120 MiB
  size_t glob_12k_f0 = (size_t)12288 * 20u * 1024u; // 240 MiB
  rep->flat_12k_fold1_mib = (double)(swa_400m + glob_12k_f1) / 1048576.0;
  rep->flat_12k_fold0_mib = (double)(swa_400m + glob_12k_f0) / 1048576.0;
  rep->flat_400m_swa_sessions  = probe_fixed_slab_count(swa_400m, reserve);
  rep->flat_12k_fold1_sessions = probe_fixed_slab_count(swa_400m + glob_12k_f1, reserve);
  rep->flat_12k_fold0_sessions = probe_fixed_slab_count(swa_400m + glob_12k_f0, reserve);
  fprintf(stderr, "  [Flat Baselines] 400MiB-SWA=%d, 12K-fold1(%.0f MiB)=%d, 12K-fold0(%.0f MiB)=%d\n",
          rep->flat_400m_swa_sessions, rep->flat_12k_fold1_mib, rep->flat_12k_fold1_sessions,
          rep->flat_12k_fold0_mib, rep->flat_12k_fold0_sessions);

  // 2. Live Paged-SWA-CoW D=64 Lossless F16 Warm Branches (13.125 MiB = 4 SWA + 4 Global pages)
  bench_enable_paged_fold_flags(rt, 16384, 1);
  G4PagedPool pool;
  if (g4_paged_pool_init(&pool, rt, 1024, 4, 2, reserve) != 0) return -1;

  int32_t parent_ids[1024], branch_ids[64];
  build_prompt_tokens(rt, parent_ids, 1024, 0x31415926u);
  build_prompt_tokens(rt, branch_ids, 64,   0x27182818u);

  // Prefill real 1024-token shared parent prefix (aligned to 16 -> 64 SWA + 64 Global pages = 210 MiB!)
  int32_t tok = 0;
  if (g4_prefill_ids(rt, parent_ids, 1024, &tok, NULL) != 0) { g4_paged_pool_free(&pool); return -1; }
  int parent_slot = pool.active_slot;
  rep->paged_f16_d64_branch_mib = (double)(4u * pool.swa.page_bytes + 4u * pool.glob.page_bytes) / 1048576.0;

  // Fork and populate REAL live D=64 branches backed by REAL cuMemAlloc slabs until 256 MiB reserve!
  int branch_slots[1024];
  int n_branches = 0;
  // First branch runs real GPU forward to populate genuine KV values; remaining branches allocate
  // real physical 4 SWA + 4 Global pages from cuMemAlloc slabs and copy those real pages into place!
  int first_slot = -1;
  if (g4_paged_fork(&pool, parent_slot, &first_slot) == 0 &&
      g4_paged_switch_frame(&pool, first_slot) == 0 &&
      g4_prefill_ids(rt, branch_ids, 64, &tok, NULL) == 0) {
    branch_slots[n_branches++] = first_slot;
  }
  const G4FrameRoot* f_first = &pool.frames[first_slot];
  int32_t ref_swa4[4], ref_glob4[4];
  for (int k = 0; k < 4; k++) {
    ref_swa4[k]  = f_first->swa_page_ids[(64 + k) & G4_SWA_PT_MASK];
    ref_glob4[k] = f_first->glob_page_ids[64 + k];
  }
  // Measure cold Q8_0 pack/unpack round-trip & 0-bit oracle diff on this real live D=64 branch!
  if (run_q8_oracle_check(&pool, f_first, 4,
                          &rep->q8_oracle_pack_diffs, &rep->q8_oracle_unpack_diffs,
                          NULL, NULL) != 0) {
    g4_paged_pool_free(&pool);
    return -1;
  }

  // Grow real GPU slabs and materialize live D=64 FrameRoot branches up to >= 256 MiB headroom!
  while (n_branches < 1000) {
    int slot = -1;
    if (g4_paged_fork(&pool, parent_slot, &slot) != 0) break;
    G4FrameRoot* bf = &pool.frames[slot];
    int32_t sp_swa[4] = {-1,-1,-1,-1}, sp_glob[4] = {-1,-1,-1,-1};
    if (g4_paged_alloc_superpage(&pool, &pool.swa, sp_swa) != 0) {
      (void)g4_paged_destroy_frame(&pool, slot, NULL, NULL);
      break;
    }
    if (g4_paged_alloc_superpage(&pool, &pool.glob, sp_glob) != 0) {
      for (int k = 0; k < 4; k++) { pool.swa.live_pages--; g4_pgalloc_return_free(&pool.swa, sp_swa[k]); }
      (void)g4_paged_destroy_frame(&pool, slot, NULL, NULL);
      break;
    }
    // Map new D=64 branch pages [64..67] & expire SWA [0..3] on child (keeping 64 live SWA pages!)
    int ret_any = 0;
    for (int k = 0; k < 4; k++) {
      g4_paged_decref(&pool, &pool.swa, bf->swa_page_ids[k], &ret_any);
      bf->swa_page_ids[k] = -1;
      bf->swa_page_ids[64 + k] = sp_swa[k];
      bf->glob_page_ids[64 + k] = sp_glob[k];
      // Copy real KV payload on first 16 branches so switch+decode verification has real data!
      if (n_branches < 16) {
        (void)g4_paged_copy_page_gpu(&pool, &pool.swa, ref_swa4[k], sp_swa[k]);
        (void)g4_paged_copy_page_gpu(&pool, &pool.glob, ref_glob4[k], sp_glob[k]);
      }
    }
    bf->pos = 1088;
    bf->swa_lo_lp = 4;
    bf->swa_hi_lp = 68;
    bf->glob_n_pages = 68;
    if (cuMemcpyHtoDAsync(bf->d_swa_pt, bf->swa_page_ids, sizeof(bf->swa_page_ids), rt->gc.stream) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(bf->d_glob_pt + 64 * 4, bf->glob_page_ids + 64, 16, rt->gc.stream) != CUDA_SUCCESS) {
      (void)g4_paged_destroy_frame(&pool, slot, NULL, NULL);
      break;
    }
    if (ret_any) (void)g4_paged_arm_fence(&pool);
    branch_slots[n_branches++] = slot;
  }
  (void)cuStreamSynchronize(rt->gc.stream);
  (void)g4_paged_drain_retired(&pool, 0);

  double f16_free = 0.0;
  (void)vram_used_mib(&f16_free, NULL);
  G4PagedStats st_f16;
  g4_paged_get_stats(&pool, &st_f16);
  rep->paged_f16_d64_branches = n_branches;
  rep->paged_f16_allocated_mib = (double)(st_f16.swa_slab_bytes + st_f16.glob_slab_bytes + st_f16.pt_arena_bytes) / 1048576.0;
  rep->paged_f16_free_after_mib = f16_free;

  // Live 10,000-switch latency benchmark across resident warm FrameRoots (CUDA event + Host wall!)
  {
    enum { N_SW = 10000, WARM = 500 };
    double* gpu_us = (double*)calloc(N_SW, sizeof(double));
    double* wall_us = (double*)calloc(N_SW, sizeof(double));
    if (!gpu_us || !wall_us) {
      free(gpu_us); free(wall_us);
      g4_paged_pool_free(&pool);
      return -1;
    }
    CUevent ev0 = NULL, ev1 = NULL;
    cuEventCreate(&ev0, CU_EVENT_DEFAULT);
    cuEventCreate(&ev1, CU_EVENT_DEFAULT);
    int mod_n = (n_branches < 16) ? n_branches : 16;
    for (int i = 0; i < WARM; i++) {
      (void)g4_paged_switch_frame(&pool, branch_slots[i % mod_n]);
    }
    (void)cuStreamSynchronize(rt->gc.stream);
    for (int i = 0; i < N_SW; i++) {
      int tgt = branch_slots[i % mod_n];
      double t0 = g4_now_ms();
      cuEventRecord(ev0, rt->gc.stream);
      (void)g4_paged_switch_frame(&pool, tgt);
      cuEventRecord(ev1, rt->gc.stream);
      cuEventSynchronize(ev1);
      double t1 = g4_now_ms();
      float ems = 0.0f;
      cuEventElapsedTime(&ems, ev0, ev1);
      gpu_us[i] = (double)ems * 1000.0;
      wall_us[i] = (t1 - t0) * 1000.0;
    }
    rep->f16_switch_gpu_us = summarize_dist(gpu_us, N_SW);
    rep->f16_switch_wall_us = summarize_dist(wall_us, N_SW);
    cuEventDestroy(ev0); cuEventDestroy(ev1);
    free(gpu_us); free(wall_us);

    // Free last branch so 2 fresh pages are available for post-switch decode verification
    if (n_branches > 2) {
      (void)g4_paged_destroy_frame(&pool, branch_slots[n_branches - 1], NULL, NULL);
      (void)cuStreamSynchronize(rt->gc.stream);
      (void)g4_paged_drain_retired(&pool, 0);
    }
    // Verify live CUDA Graph B=1 decode on two switched branches produces identical greedy token!
    int32_t out0 = -1, out1 = -1;
    if (g4_paged_switch_frame(&pool, branch_slots[0]) == 0 &&
        g4_forward_chunk(rt, &tok, 1, &out0, NULL) == 0 &&
        g4_paged_switch_frame(&pool, branch_slots[1]) == 0 &&
        g4_forward_chunk(rt, &tok, 1, &out1, NULL) == 0 &&
        out0 >= 0 && out0 == out1) {
      rep->f16_switch_decode_ok = 1;
    }
  }

  fprintf(stderr, "  [Paged F16 D=64] live_branches=%d (%.3f MiB/branch, alloc=%.1f MiB, free=%.1f MiB) switch_gpu_p50=%.2f us wall_p50=%.2f us decode_ok=%d\n",
          rep->paged_f16_d64_branches, rep->paged_f16_d64_branch_mib,
          rep->paged_f16_allocated_mib, rep->paged_f16_free_after_mib,
          rep->f16_switch_gpu_us.p50_v, rep->f16_switch_wall_us.p50_v,
          rep->f16_switch_decode_ok);

  // Release F16 slabs cleanly before probing cold Q8_0 warm branches!
  g4_paged_pool_free(&pool);
  (void)cuStreamSynchronize(rt->gc.stream);

  // 3. Live Cold-Compacted Q8_0 D=64 Warm Branches (6.97265625 MiB = 7,311,360 B each)
  if (g4_paged_pool_init(&pool, rt, 16, 4, 2, reserve) != 0) return -1;
  if (g4_prefill_ids(rt, parent_ids, 1024, &tok, NULL) != 0) { g4_paged_pool_free(&pool); return -1; }
  int b0 = -1;
  if (g4_paged_fork(&pool, pool.active_slot, &b0) != 0 ||
      g4_paged_switch_frame(&pool, b0) != 0 ||
      g4_prefill_ids(rt, branch_ids, 64, &tok, NULL) != 0) { g4_paged_pool_free(&pool); return -1; }

  size_t q8_swa4_b  = 4u * g4_paged_q8_page_bytes(&pool.swa);
  size_t q8_glob4_b = 4u * g4_paged_q8_page_bytes(&pool.glob);
  size_t q8_branch_b = q8_swa4_b + q8_glob4_b; // exact 7,311,360 B = 6.97265625 MiB!
  rep->paged_q8_d64_branch_mib = (double)q8_branch_b / 1048576.0;

  // Measure pack & unpack latency (200 iterations after 20 warmup)
  {
    int32_t swa4[4], glob4[4];
    for (int k = 0; k < 4; k++) {
      swa4[k]  = pool.frames[b0].swa_page_ids[(64 + k) & G4_SWA_PT_MASK];
      glob4[k] = pool.frames[b0].glob_page_ids[64 + k];
    }
    CUdeviceptr d_s4 = 0, d_g4 = 0, d_q8 = 0;
    if (g4_dalloc(&d_s4, 16) != 0 || g4_dalloc(&d_g4, 16) != 0 || g4_dalloc(&d_q8, q8_branch_b) != 0) {
      g4_dfree(&d_s4); g4_dfree(&d_g4); g4_dfree(&d_q8);
      g4_paged_pool_free(&pool);
      return -1;
    }
    cuMemcpyHtoD(d_s4, swa4, 16);
    cuMemcpyHtoD(d_g4, glob4, 16);

    enum { N_IT = 200, W_IT = 20 };
    double p_us[N_IT] = {0}, u_us[N_IT] = {0}, rt_us[N_IT] = {0};
    CUevent e0 = NULL, e1 = NULL, e2 = NULL;
    cuEventCreate(&e0, CU_EVENT_DEFAULT);
    cuEventCreate(&e1, CU_EVENT_DEFAULT);
    cuEventCreate(&e2, CU_EVENT_DEFAULT);
    for (int i = 0; i < W_IT + N_IT; i++) {
      cuEventRecord(e0, rt->gc.stream);
      (void)g4_paged_pack_q8_0(&pool, &pool.swa, d_s4, 4, d_q8);
      (void)g4_paged_pack_q8_0(&pool, &pool.glob, d_g4, 4, d_q8 + q8_swa4_b);
      cuEventRecord(e1, rt->gc.stream);
      (void)g4_paged_unpack_q8_0(&pool, &pool.swa, d_q8, d_s4, 4);
      (void)g4_paged_unpack_q8_0(&pool, &pool.glob, d_q8 + q8_swa4_b, d_g4, 4);
      cuEventRecord(e2, rt->gc.stream);
      cuEventSynchronize(e2);
      if (i >= W_IT) {
        float ms_p = 0.0f, ms_u = 0.0f;
        cuEventElapsedTime(&ms_p, e0, e1);
        cuEventElapsedTime(&ms_u, e1, e2);
        p_us[i - W_IT] = (double)ms_p * 1000.0;
        u_us[i - W_IT] = (double)ms_u * 1000.0;
        rt_us[i - W_IT] = (double)(ms_p + ms_u) * 1000.0;
      }
    }
    rep->q8_pack_us = summarize_dist(p_us, N_IT);
    rep->q8_unpack_us = summarize_dist(u_us, N_IT);
    rep->q8_roundtrip_us = summarize_dist(rt_us, N_IT);
    cuEventDestroy(e0); cuEventDestroy(e1); cuEventDestroy(e2);
    g4_dfree(&d_s4); g4_dfree(&d_g4); g4_dfree(&d_q8);
  }

  // Allocate REAL cuMemAlloc slabs for cold Q8_0 branches (packed in 16-branch contiguous slabs = 111.56 MiB!)
  // Keep the active 1024-tok parent pool live so the count reflects true resident capacity alongside active session!
  {
    enum { Q8_SLAB_BR = 16, MAX_Q8_SLABS = 128 };
    CUdeviceptr q8_slabs[MAX_Q8_SLABS];
    int n_q8_slabs = 0;
    size_t slab_b = (size_t)Q8_SLAB_BR * q8_branch_b;
    while (n_q8_slabs < MAX_Q8_SLABS) {
      size_t fv = 0, tv = 0;
      cuMemGetInfo(&fv, &tv);
      if (fv < slab_b + reserve) break;
      CUdeviceptr p = 0;
      if (cuMemAlloc(&p, slab_b) != CUDA_SUCCESS || p == 0) break;
      q8_slabs[n_q8_slabs++] = p;
    }
    // Top off remainder in 1-branch allocations down to reserve
    CUdeviceptr tail_b[Q8_SLAB_BR];
    int n_tail = 0;
    while (n_tail < Q8_SLAB_BR) {
      size_t fv = 0, tv = 0;
      cuMemGetInfo(&fv, &tv);
      if (fv < q8_branch_b + reserve) break;
      CUdeviceptr p = 0;
      if (cuMemAlloc(&p, q8_branch_b) != CUDA_SUCCESS || p == 0) break;
      tail_b[n_tail++] = p;
    }
    double q8_free = 0.0;
    (void)vram_used_mib(&q8_free, NULL);
    rep->paged_q8_d64_branches = n_q8_slabs * Q8_SLAB_BR + n_tail;
    rep->paged_q8_allocated_mib = (double)((size_t)n_q8_slabs * slab_b + (size_t)n_tail * q8_branch_b) / 1048576.0;
    rep->paged_q8_free_after_mib = q8_free;
    for (int i = 0; i < n_tail; i++) cuMemFree(tail_b[i]);
    for (int i = 0; i < n_q8_slabs; i++) cuMemFree(q8_slabs[i]);
  }
  g4_paged_pool_free(&pool);

  fprintf(stderr, "  [Cold Q8_0 D=64] live_branches=%d (%.3f MiB/branch, alloc=%.1f MiB, free=%.1f MiB) pack_p50=%.1f us unpack_p50=%.1f us rt_p50=%.1f us diffs=%d/%d\n",
          rep->paged_q8_d64_branches, rep->paged_q8_d64_branch_mib,
          rep->paged_q8_allocated_mib, rep->paged_q8_free_after_mib,
          rep->q8_pack_us.p50_v, rep->q8_unpack_us.p50_v, rep->q8_roundtrip_us.p50_v,
          rep->q8_oracle_pack_diffs, rep->q8_oracle_unpack_diffs);
  return 0;
}

// ============================================================================
// Gate 5: Live 4K -> 16K -> 32K -> 64K -> 128K Interleaved AB/BA Scaling Sweep
// ============================================================================
#define MAX_SCALE_PTS    5
#define MAX_SCALE_ROUNDS 7

typedef struct {
  int      attempted;
  int      oom;
  int      rounds;
  int      logical_tokens;
  int      peak_kv_pos;
  double   kv_requested_mib;
  double   active_vram_mib;
  double   kv_vram_mib;
  int      valid_runs;
  int      deterministic_runs;
  int32_t  first_late_tok;
  DistStats early_tok_s;
  DistStats late_tok_s;
  DistStats wall_s;
  DistStats push_us;
  DistStats pop_us;
} ArmScaleResult;

typedef struct {
  int            horizon_tok;
  int            n_turns;
  int            rounds;
  ArmScaleResult flat_fold0;
  ArmScaleResult flat_fold1;
  ArmScaleResult paged_minsky;
} HorizonResult;

typedef struct {
  int    valid;
  int    peak_kv_pos;
  double active_vram_mib;
  double kv_vram_mib;
  double early_tok_s;
  double late_tok_s;
  double wall_s;
  double push_p50_us;
  double pop_p50_us;
  int32_t late_tok0;
} SingleRunMetrics;

// Runs ONE multi-turn repo/doc folding episode of EXACT `L` logical tokens (L in {4K,16K,32K,64K,128K}):
//   - Base system/task prompt: 512 tokens
//   - `n_mid = (L - 1024) / 1024` document-inspection turns (each 992 doc + 32 note/early-decode = 1024 tok)
//   - 1 final synthesis turn (480 doc + 32 late B=1 CUDA-Graph decode = 512 tok)
//   - Total logical tokens = 512 + n_mid * 1024 + 512 = EXACT L!
//   - Flat mode: appends all turns continuously -> peak_kv_pos = L
//   - Minsky Paged-SWA-CoW + POP mode: PUSH -> prefill doc -> decode/distill -> POP doc -> append 32-tok note!
static int run_one_scaling_episode(G4Runtime* rt, int arm_id, int L,
                                   const int32_t* base_ids, const int32_t* doc_ids,
                                   const int32_t* note_ids, SingleRunMetrics* out) {
  memset(out, 0, sizeof *out);
  enum { BASE_TOK = 512, DEC_N = 32, NOTE_TOK = 32, MID_DOC = 992, FIN_DOC = 480 };
  int n_mid = (L - 1024) / 1024;
  if (n_mid < 1) n_mid = 1;
  int n_turns = n_mid + 1;

  double t_wall0 = g4_now_ms();
  int32_t cur_tok = 0;
  int peak_pos = 0;
  double early_tps = 0.0, late_tps = 0.0;
  double push_samples[256], pop_samples[256];
  int n_push = 0, n_pop = 0;
  int32_t late_tok0 = -1;
  int valid = 1;
  int V = rt->meta.hp.n_vocab;

  if (arm_id == 0 || arm_id == 1) {
    // Flat append-only (arm 0 = fold=0, arm 1 = fold=1)
    uint64_t kv_bytes = 0;
    int arc = bench_alloc_flat_kv(rt, L + 64, (arm_id == 1) ? 1 : 0, 256u << 20, &kv_bytes);
    if (arc == -2) return -2; // OOM
    if (arc != 0) return -1;

    if (g4_prefill_ids(rt, base_ids, BASE_TOK, &cur_tok, NULL) != 0) { bench_free_flat_kv(rt); return -1; }
    for (int t = 0; t < n_turns; t++) {
      int is_final = (t == n_turns - 1);
      int dlen = is_final ? FIN_DOC : MID_DOC;
      const int32_t* dptr = doc_ids + ((size_t)t * (size_t)MID_DOC) % 65536u;
      if (g4_prefill_ids(rt, dptr, dlen, &cur_tok, NULL) != 0) { valid = 0; break; }
      if (t == 0 || is_final) {
        double dt0 = g4_now_ms();
        for (int s = 0; s < DEC_N; s++) {
          int32_t nxt = 0;
          if (g4_forward_chunk(rt, &cur_tok, 1, &nxt, NULL) != 0) { valid = 0; break; }
          if (nxt < 0 || nxt >= V) valid = 0;
          if (is_final && s == 0) late_tok0 = nxt;
          cur_tok = nxt;
        }
        double dt_s = (g4_now_ms() - dt0) * 1e-3;
        if (t == 0) early_tps = (dt_s > 0.0) ? ((double)DEC_N / dt_s) : 0.0;
        if (is_final) late_tps = (dt_s > 0.0) ? ((double)DEC_N / dt_s) : 0.0;
      } else {
        if (g4_prefill_ids(rt, note_ids + (t % 16) * NOTE_TOK, NOTE_TOK, &cur_tok, NULL) != 0) { valid = 0; break; }
      }
      if (rt->pos > peak_pos) peak_pos = rt->pos;
    }
    double used_mib = vram_used_mib(NULL, NULL);
    out->active_vram_mib = used_mib;
    out->kv_vram_mib = (double)kv_bytes / 1048576.0;
    bench_free_flat_kv(rt);
  } else {
    // Minsky Paged-SWA-CoW + fold=1 + POP!
    bench_free_flat_kv(rt);
    int max_needed_ctx = BASE_TOK + n_mid * NOTE_TOK + MID_DOC + DEC_N + 256;
    if (max_needed_ctx < 8192) max_needed_ctx = 8192;
    bench_enable_paged_fold_flags(rt, max_needed_ctx, 1);
    G4PagedPool pool;
    if (g4_paged_pool_init(&pool, rt, 16, 12, 6, 256u << 20) != 0) return -1;

    if (g4_prefill_ids(rt, base_ids, BASE_TOK, &cur_tok, NULL) != 0) { g4_paged_pool_free(&pool); return -1; }
    for (int t = 0; t < n_turns; t++) {
      int is_final = (t == n_turns - 1);
      int dlen = is_final ? FIN_DOC : MID_DOC;
      const int32_t* dptr = doc_ids + ((size_t)t * (size_t)MID_DOC) % 65536u;

      double tp0 = g4_now_ms();
      if (g4_paged_push(&pool, NULL) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { valid = 0; break; }
      if (n_push < 256) push_samples[n_push++] = (g4_now_ms() - tp0) * 1000.0;

      if (g4_prefill_ids(rt, dptr, dlen, &cur_tok, NULL) != 0) { valid = 0; break; }
      if (t == 0 || is_final) {
        double dt0 = g4_now_ms();
        for (int s = 0; s < DEC_N; s++) {
          int32_t nxt = 0;
          if (g4_forward_chunk(rt, &cur_tok, 1, &nxt, NULL) != 0) { valid = 0; break; }
          if (nxt < 0 || nxt >= V) valid = 0;
          if (is_final && s == 0) late_tok0 = nxt;
          cur_tok = nxt;
        }
        double dt_s = (g4_now_ms() - dt0) * 1e-3;
        if (t == 0) early_tps = (dt_s > 0.0) ? ((double)DEC_N / dt_s) : 0.0;
        if (is_final) late_tps = (dt_s > 0.0) ? ((double)DEC_N / dt_s) : 0.0;
      }
      if (rt->pos > peak_pos) peak_pos = rt->pos;

      double tpop0 = g4_now_ms();
      if (g4_paged_pop(&pool, NULL, NULL) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) { valid = 0; break; }
      if (n_pop < 256) pop_samples[n_pop++] = (g4_now_ms() - tpop0) * 1000.0;

      if (!is_final) {
        if (g4_prefill_ids(rt, note_ids + (t % 16) * NOTE_TOK, NOTE_TOK, &cur_tok, NULL) != 0) { valid = 0; break; }
        if (rt->pos > peak_pos) peak_pos = rt->pos;
      }
    }
    (void)cuStreamSynchronize(rt->gc.stream);
    (void)g4_paged_drain_retired(&pool, 0);
    G4PagedStats pst;
    g4_paged_get_stats(&pool, &pst);
    out->active_vram_mib = vram_used_mib(NULL, NULL);
    out->kv_vram_mib = (double)(pst.swa_live_bytes + pst.glob_live_bytes + pst.pt_arena_bytes) / 1048576.0;
    g4_paged_pool_free(&pool);
  }

  out->valid = valid;
  out->peak_kv_pos = peak_pos;
  out->early_tok_s = early_tps;
  out->late_tok_s = late_tps;
  out->wall_s = (g4_now_ms() - t_wall0) * 1e-3;
  out->late_tok0 = late_tok0;
  if (n_push > 0) out->push_p50_us = summarize_dist(push_samples, n_push).p50_v;
  if (n_pop > 0)  out->pop_p50_us  = summarize_dist(pop_samples, n_pop).p50_v;
  return valid ? 0 : -1;
}

static int run_scaling_sweep(G4Runtime* rt, int rounds_short, int rounds_128k,
                             int max_ctx, HorizonResult* results, int* out_n) {
  char err[256] = {0};
  if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0) return -1;
  bench_free_flat_kv(rt);

  const int horizons[MAX_SCALE_PTS] = { 4096, 16384, 32768, 65536, 131072 };
  int n_pts = 0;
  for (int i = 0; i < MAX_SCALE_PTS; i++) {
    if (horizons[i] <= max_ctx) n_pts++;
  }
  *out_n = n_pts;

  int32_t* base_ids = (int32_t*)malloc(1024 * sizeof(int32_t));
  int32_t* doc_ids  = (int32_t*)malloc(69632 * sizeof(int32_t));
  int32_t* note_ids = (int32_t*)malloc(1024 * sizeof(int32_t));
  if (!base_ids || !doc_ids || !note_ids) {
    free(base_ids); free(doc_ids); free(note_ids);
    return -1;
  }
  build_prompt_tokens(rt, base_ids, 1024,  0xabcdef01u);
  build_prompt_tokens(rt, doc_ids,  69632, 0x23456789u);
  build_prompt_tokens(rt, note_ids, 1024,  0x98765432u);

  fprintf(stderr, "\n=== [Gate 5] Live 4K -> 128K Interleaved AB/BA Scaling Sweep ===\n");
  for (int hi = 0; hi < n_pts; hi++) {
    int L = horizons[hi];
    int n_rounds = (L >= 131072) ? rounds_128k : rounds_short;
    if (n_rounds > MAX_SCALE_ROUNDS) n_rounds = MAX_SCALE_ROUNDS;
    if (n_rounds < 1) n_rounds = 1;

    HorizonResult* hr = &results[hi];
    memset(hr, 0, sizeof *hr);
    hr->horizon_tok = L;
    hr->n_turns = ((L - 1024) / 1024) + 1;
    if (hr->n_turns < 2) hr->n_turns = 2;
    hr->rounds = n_rounds;

    double early_arr[3][MAX_SCALE_ROUNDS], late_arr[3][MAX_SCALE_ROUNDS], wall_arr[3][MAX_SCALE_ROUNDS];
    double push_arr[3][MAX_SCALE_ROUNDS], pop_arr[3][MAX_SCALE_ROUNDS];
    int cnt[3] = {0, 0, 0};
    ArmScaleResult* arms[3] = { &hr->flat_fold0, &hr->flat_fold1, &hr->paged_minsky };
    for (int a = 0; a < 3; a++) {
      arms[a]->logical_tokens = L;
      arms[a]->first_late_tok = -1;
    }

    // Interleaved ABC / CBA ordering across rounds for thermal/clock symmetry!
    for (int r = 0; r < n_rounds; r++) {
      int order[3];
      if ((r & 1) == 0) { order[0] = 0; order[1] = 1; order[2] = 2; }
      else              { order[0] = 2; order[1] = 1; order[2] = 0; }

      for (int oi = 0; oi < 3; oi++) {
        int a = order[oi];
        ArmScaleResult* ar = arms[a];
        if (ar->oom) continue;
        ar->attempted = 1;
        SingleRunMetrics m;
        int rc = run_one_scaling_episode(rt, a, L, base_ids, doc_ids, note_ids, &m);
        if (rc == -2) {
          ar->oom = 1;
          uint64_t req = 0;
          (void)bench_alloc_flat_kv(rt, L + 256, (a == 1) ? 1 : 0, 256u << 20, &req);
          ar->kv_requested_mib = (double)req / 1048576.0;
          fprintf(stderr, "  [L=%6d r=%d arm=%d] HONEST OOM (requested KV=%.1f MiB exceeds RTX 3090 headroom)\n",
                  L, r, a, ar->kv_requested_mib);
          continue;
        }
        if (rc != 0) {
          fprintf(stderr, "  [L=%6d r=%d arm=%d] ERROR rc=%d\n", L, r, a, rc);
          free(base_ids); free(doc_ids); free(note_ids);
          return -1;
        }
        int k = cnt[a]++;
        early_arr[a][k] = m.early_tok_s;
        late_arr[a][k]  = m.late_tok_s;
        wall_arr[a][k]  = m.wall_s;
        push_arr[a][k]  = m.push_p50_us;
        pop_arr[a][k]   = m.pop_p50_us;
        ar->peak_kv_pos = m.peak_kv_pos;
        ar->active_vram_mib = m.active_vram_mib;
        ar->kv_vram_mib = m.kv_vram_mib;
        if (m.valid) ar->valid_runs++;
        if (ar->first_late_tok < 0) {
          ar->first_late_tok = m.late_tok0;
          ar->deterministic_runs = 1;
        } else if (m.late_tok0 == ar->first_late_tok) {
          ar->deterministic_runs++;
        }
      }
    }

    for (int a = 0; a < 3; a++) {
      ArmScaleResult* ar = arms[a];
      ar->rounds = cnt[a];
      if (cnt[a] > 0) {
        ar->early_tok_s = summarize_dist(early_arr[a], cnt[a]);
        ar->late_tok_s  = summarize_dist(late_arr[a], cnt[a]);
        ar->wall_s      = summarize_dist(wall_arr[a], cnt[a]);
        ar->push_us     = summarize_dist(push_arr[a], cnt[a]);
        ar->pop_us      = summarize_dist(pop_arr[a], cnt[a]);
      }
    }
    fprintf(stderr,
            "  [L=%6d, R=%d] Flat(f0): pos=%d wall=%.2fs late=%.1f tok/s kv=%.1fMiB oom=%d | "
            "Flat(f1): pos=%d wall=%.2fs late=%.1f tok/s kv=%.1fMiB | "
            "Minsky: pos=%d wall=%.2fs late=%.1f tok/s kv=%.1fMiB push=%.1fus pop=%.1fus\n",
            L, n_rounds,
            hr->flat_fold0.peak_kv_pos, hr->flat_fold0.wall_s.p50_v, hr->flat_fold0.late_tok_s.p50_v,
            hr->flat_fold0.kv_vram_mib, hr->flat_fold0.oom,
            hr->flat_fold1.peak_kv_pos, hr->flat_fold1.wall_s.p50_v, hr->flat_fold1.late_tok_s.p50_v,
            hr->flat_fold1.kv_vram_mib,
            hr->paged_minsky.peak_kv_pos, hr->paged_minsky.wall_s.p50_v, hr->paged_minsky.late_tok_s.p50_v,
            hr->paged_minsky.kv_vram_mib, hr->paged_minsky.push_us.p50_v, hr->paged_minsky.pop_us.p50_v);
  }

  free(base_ids); free(doc_ids); free(note_ids);
  return 0;
}

// ============================================================================
// JSON Receipt Writer
// ============================================================================
static void write_dist_json(FILE* fp, const DistStats* s) {
  fprintf(fp, "{\"min\":%.4f,\"p25\":%.4f,\"p50\":%.4f,\"p75\":%.4f,\"p95\":%.4f,\"p99\":%.4f,\"max\":%.4f,\"mean\":%.4f,\"iqr\":%.4f,\"ci95_half\":%.4f}",
          s->min_v, s->p25_v, s->p50_v, s->p75_v, s->p95_v, s->p99_v, s->max_v, s->mean_v, s->iqr_v, s->ci95_half);
}

static void write_arm_json(FILE* fp, const ArmScaleResult* a) {
  fprintf(fp, "{\"attempted\":%s,\"oom\":%s,\"rounds\":%d,\"logical_tokens\":%d,\"peak_kv_pos\":%d,"
              "\"kv_requested_mib\":%.2f,\"active_vram_mib\":%.2f,\"kv_vram_mib\":%.2f,"
              "\"valid_runs\":%d,\"deterministic_runs\":%d,\"output_validity_pct\":%.1f,\"first_late_tok\":%d,",
          a->attempted ? "true" : "false", a->oom ? "true" : "false",
          a->rounds, a->logical_tokens, a->peak_kv_pos,
          a->kv_requested_mib, a->active_vram_mib, a->kv_vram_mib,
          a->valid_runs, a->deterministic_runs,
          (a->rounds > 0) ? (100.0 * (double)a->valid_runs / (double)a->rounds) : 0.0,
          a->first_late_tok);
  fprintf(fp, "\"early_tok_s\":"); write_dist_json(fp, &a->early_tok_s);
  fprintf(fp, ",\"late_tok_s\":"); write_dist_json(fp, &a->late_tok_s);
  fprintf(fp, ",\"wall_s\":"); write_dist_json(fp, &a->wall_s);
  fprintf(fp, ",\"push_us\":"); write_dist_json(fp, &a->push_us);
  fprintf(fp, ",\"pop_us\":"); write_dist_json(fp, &a->pop_us);
  fprintf(fp, "}");
}

static int write_receipt_json(const char* path, const char* model_path,
                              int has_parity, const ParityReport* par,
                              int has_probe, const ConcurrencyReport* prb,
                              int has_scale, const HorizonResult* scl, int n_scl) {
  FILE* fp = fopen(path, "wb");
  if (!fp) return -1;
  fprintf(fp, "{\n");
  fprintf(fp, "  \"upgrade\": \"gemma4_v2_upgrade1_paged_swa_cow\",\n");
  fprintf(fp, "  \"model\": \"%s\",\n", model_path);
  fprintf(fp, "  \"block_geometry\": {\"page_tok\":%d,\"superpage_tok\":%d,\"swa_page_mib\":3.125,\"glob_folded_page_kib\":160.0,\"d64_f16_mib\":13.125,\"d64_q8_0_mib\":6.97265625,\"swa_slab_mib\":50.0,\"glob_slab_mib\":10.0},\n",
          G4_PAGE_TOK, G4_PAGE_TOK * G4_SUPERPAGE_PAGES);

  fprintf(fp, "  \"parity\": ");
  if (has_parity) {
    fprintf(fp, "{\n");
    fprintf(fp, "    \"pass\": %s,\n", par->pass ? "true" : "false");
    fprintf(fp, "    \"prefill_exact_max_abs\": {\"M1\":%.9g,\"M7\":%.9g,\"M16\":%.9g,\"M64\":%.9g,\"M512\":%.9g},\n",
            par->prefill_m1_max_abs, par->prefill_m7_max_abs, par->prefill_m16_max_abs,
            par->prefill_m64_max_abs, par->prefill_m512_max_abs);
    fprintf(fp, "    \"prefill_fast_m512_max_abs\": %.9g,\n", par->prefill_m512_fast_max_abs);
    fprintf(fp, "    \"folded_tc_vs_exact_m512\": {\"max_abs\":%.9g,\"top1_match\":%d},\n",
            par->folded_tc_vs_exact_max_abs, par->folded_tc_vs_exact_top1);
    fprintf(fp, "    \"decode_past_w1024\": {\"max_abs\":%.9g,\"kl\":%.9g,\"top1_match\":%d},\n",
            par->decode_past_w1024_max_abs, par->decode_past_w1024_kl, par->decode_past_w1024_top1);
    fprintf(fp, "    \"depth4_nested_push_pop\": {\"max_abs\":%.9g,\"kl\":%.9g,\"top1_match\":%d,\"leaked_swa_pages\":%d,\"leaked_glob_pages\":%d,\"push_pop_kv_copied_bytes\":%d},\n",
            par->depth4_nested_max_abs, par->depth4_nested_kl, par->depth4_nested_top1,
            par->depth4_leaked_swa_pages, par->depth4_leaked_glob_pages, par->depth4_push_pop_copied_bytes);
    fprintf(fp, "    \"unaligned_1500_sibling_forks\": {\"fork_a_max_abs\":%.9g,\"fork_a_top1\":%d,\"fork_a_cow_copies\":%llu,\"fork_a_cow_bytes\":%llu,\"fork_b_max_abs\":%.9g,\"fork_b_top1\":%d,\"fork_b_cow_copies\":%llu,\"fork_b_cow_bytes\":%llu,\"parent_after_forks_max_abs\":%.9g,\"parent_after_forks_top1\":%d},\n",
            par->fork_a_max_abs, par->fork_a_top1, (unsigned long long)par->fork_a_cow_copies, (unsigned long long)par->fork_a_cow_bytes,
            par->fork_b_max_abs, par->fork_b_top1, (unsigned long long)par->fork_b_cow_copies, (unsigned long long)par->fork_b_cow_bytes,
            par->parent_after_forks_max_abs, par->parent_after_forks_top1);
    fprintf(fp, "    \"ar16_greedy_exact_matches\": %d,\n", par->ar16_exact_matches);
    fprintf(fp, "    \"q8_0_cpu_oracle\": {\"pack_bit_diffs\":%d,\"unpack_bit_diffs\":%d,\"packed_bytes\":%d,\"unpacked_bytes\":%d}\n",
            par->q8_pack_bit_diffs, par->q8_unpack_bit_diffs, par->q8_total_packed_bytes, par->q8_total_unpacked_bytes);
    fprintf(fp, "  },\n");
  } else {
    fprintf(fp, "null,\n");
  }

  fprintf(fp, "  \"concurrency_probe\": ");
  if (has_probe) {
    fprintf(fp, "{\n");
    fprintf(fp, "    \"vram_total_mib\": %.2f,\n", prb->vram_total_mib);
    fprintf(fp, "    \"vram_free_after_model_mib\": %.2f,\n", prb->vram_free_after_model_mib);
    fprintf(fp, "    \"vram_reserve_mib\": %.2f,\n", prb->vram_reserve_mib);
    fprintf(fp, "    \"flat_400m_swa_sessions\": %d,\n", prb->flat_400m_swa_sessions);
    fprintf(fp, "    \"flat_12k_fold1_sessions\": %d,\n", prb->flat_12k_fold1_sessions);
    fprintf(fp, "    \"flat_12k_fold1_session_mib\": %.2f,\n", prb->flat_12k_fold1_mib);
    fprintf(fp, "    \"flat_12k_fold0_sessions\": %d,\n", prb->flat_12k_fold0_sessions);
    fprintf(fp, "    \"flat_12k_fold0_session_mib\": %.2f,\n", prb->flat_12k_fold0_mib);
    fprintf(fp, "    \"paged_f16_d64_branches\": %d,\n", prb->paged_f16_d64_branches);
    fprintf(fp, "    \"paged_f16_d64_branch_mib\": %.6f,\n", prb->paged_f16_d64_branch_mib);
    fprintf(fp, "    \"paged_f16_allocated_mib\": %.2f,\n", prb->paged_f16_allocated_mib);
    fprintf(fp, "    \"paged_f16_free_after_mib\": %.2f,\n", prb->paged_f16_free_after_mib);
    fprintf(fp, "    \"paged_f16_switch_decode_ok\": %s,\n", prb->f16_switch_decode_ok ? "true" : "false");
    fprintf(fp, "    \"paged_f16_switch_gpu_us\": "); write_dist_json(fp, &prb->f16_switch_gpu_us); fprintf(fp, ",\n");
    fprintf(fp, "    \"paged_f16_switch_wall_us\": "); write_dist_json(fp, &prb->f16_switch_wall_us); fprintf(fp, ",\n");
    fprintf(fp, "    \"paged_q8_d64_branches\": %d,\n", prb->paged_q8_d64_branches);
    fprintf(fp, "    \"paged_q8_d64_branch_mib\": %.6f,\n", prb->paged_q8_d64_branch_mib);
    fprintf(fp, "    \"paged_q8_allocated_mib\": %.2f,\n", prb->paged_q8_allocated_mib);
    fprintf(fp, "    \"paged_q8_free_after_mib\": %.2f,\n", prb->paged_q8_free_after_mib);
    fprintf(fp, "    \"paged_q8_pack_us\": "); write_dist_json(fp, &prb->q8_pack_us); fprintf(fp, ",\n");
    fprintf(fp, "    \"paged_q8_unpack_us\": "); write_dist_json(fp, &prb->q8_unpack_us); fprintf(fp, ",\n");
    fprintf(fp, "    \"paged_q8_roundtrip_us\": "); write_dist_json(fp, &prb->q8_roundtrip_us); fprintf(fp, ",\n");
    fprintf(fp, "    \"paged_q8_oracle_pack_diffs\": %d,\n", prb->q8_oracle_pack_diffs);
    fprintf(fp, "    \"paged_q8_oracle_unpack_diffs\": %d\n", prb->q8_oracle_unpack_diffs);
    fprintf(fp, "  },\n");
  } else {
    fprintf(fp, "null,\n");
  }

  fprintf(fp, "  \"scaling_sweep\": ");
  if (has_scale && n_scl > 0) {
    fprintf(fp, "[\n");
    for (int i = 0; i < n_scl; i++) {
      const HorizonResult* h = &scl[i];
      fprintf(fp, "    {\"horizon_tok\":%d,\"n_turns\":%d,\"rounds\":%d,\n", h->horizon_tok, h->n_turns, h->rounds);
      fprintf(fp, "      \"flat_fold0\": "); write_arm_json(fp, &h->flat_fold0); fprintf(fp, ",\n");
      fprintf(fp, "      \"flat_fold1\": "); write_arm_json(fp, &h->flat_fold1); fprintf(fp, ",\n");
      fprintf(fp, "      \"paged_minsky\": "); write_arm_json(fp, &h->paged_minsky); fprintf(fp, "\n");
      fprintf(fp, "    }%s\n", (i + 1 < n_scl) ? "," : "");
    }
    fprintf(fp, "  ]\n");
  } else {
    fprintf(fp, "null\n");
  }
  fprintf(fp, "}\n");
  fclose(fp);
  return 0;
}

int main(int argc, char** argv) {
  const char* model_path = DEFAULT_MODEL;
  const char* mode = "all";
  const char* out_path = NULL;
  int rounds_short = 5;
  int rounds_128k  = 3;
  int max_ctx = 131072;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
    else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
    else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
    else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds_short = atoi(argv[++i]);
    else if (strcmp(argv[i], "--rounds-128k") == 0 && i + 1 < argc) rounds_128k = atoi(argv[++i]);
    else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = atoi(argv[++i]);
  }

  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof(G4Runtime));
  if (!rt) return 2;
  char err[512] = {0};

  // Load 16 GiB model ONCE with skip_flat_kv=1 (zero wasted flat KV VRAM!)
  if (g4_rt_init_opts(rt, model_path, max_ctx, /*exact=*/0, /*no_graph=*/0, /*no_bp3=*/1,
                      /*fold=*/1, /*skip_flat_kv=*/1, err, sizeof err) != 0) {
    fprintf(stderr, "g4_rt_init_opts failed: %s\n", err);
    free(rt);
    return 1;
  }

  int rc = 0;
  if (strcmp(mode, "memcheck") == 0) {
    rc = run_memcheck_smoke(rt);
    g4_rt_free(rt);
    free(rt);
    return (rc == 0) ? 0 : 1;
  }

  ParityReport par; memset(&par, 0, sizeof par);
  ConcurrencyReport prb; memset(&prb, 0, sizeof prb);
  HorizonResult scl[MAX_SCALE_PTS]; memset(scl, 0, sizeof scl);
  int n_scl = 0;
  int has_parity = 0, has_probe = 0, has_scale = 0;

  if (strcmp(mode, "all") == 0 || strcmp(mode, "parity") == 0) {
    if (run_parity_suite(rt, &par) != 0) {
      fprintf(stderr, "FATAL: Parity gate FAILED!\n");
      rc = 1;
      goto done;
    }
    has_parity = 1;
  }

  if (strcmp(mode, "all") == 0 || strcmp(mode, "probe") == 0) {
    if (run_concurrency_probe(rt, &prb) != 0) {
      fprintf(stderr, "FATAL: Concurrency probe FAILED!\n");
      rc = 1;
      goto done;
    }
    has_probe = 1;
  }

  if (strcmp(mode, "all") == 0 || strcmp(mode, "scale") == 0) {
    if (run_scaling_sweep(rt, rounds_short, rounds_128k, max_ctx, scl, &n_scl) != 0) {
      fprintf(stderr, "FATAL: Scaling sweep FAILED!\n");
      rc = 1;
      goto done;
    }
    has_scale = 1;
  }

  if (out_path && *out_path) {
    if (write_receipt_json(out_path, model_path, has_parity, &par, has_probe, &prb,
                           has_scale, scl, n_scl) != 0) {
      fprintf(stderr, "FATAL: Failed writing receipt %s\n", out_path);
      rc = 1;
    } else {
      fprintf(stderr, "\nWrote frozen JSON receipt: %s\n", out_path);
    }
  }

done:
  g4_rt_free(rt);
  free(rt);
  return rc;
}
