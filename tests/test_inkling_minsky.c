// tests/test_inkling_minsky.c — Comprehensive CPU Sanitizer, Valgrind, Fuzz & Live RTX 3090
// CUDA Verification Suite for host/llb_inkling_minsky.h (48-Visit Minsky Paged-SWA-CoW).
//
// Build targets (all strictly in /var/tmp/ink-peak-minsky/, zero stray files in repo):
//   1. Clang-21 ASan+UBSan+LSan (CPU):
//      clang-21 -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined
//        -fno-sanitize-recover=all -Ihost tests/test_inkling_minsky.c -o /var/tmp/ink-peak-minsky/test_cpu_asan
//   2. GCC + Valgrind (CPU):
//      gcc -std=c11 -O2 -g -Wall -Wextra -Werror -Ihost tests/test_inkling_minsky.c -o /var/tmp/ink-peak-minsky/test_cpu_gcc
//   3. Live RTX 3090 CUDA + compute-sanitizer:
//      clang-21 -std=c11 -O2 -g -Wall -Wextra -Werror -DINK_MINSKY_USE_CUDA=1
//        -Ihost -I/usr/local/cuda/include tests/test_inkling_minsky.c
//        -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcuda -lnvrtc
//        -o /var/tmp/ink-peak-minsky/test_gpu_cuda

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_inkling_minsky.h"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
  g_checks++;                                                                   \
  if (!(cond)) {                                                                \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
    g_fails++;                                                                  \
  }                                                                             \
} while (0)

static void* xmalloc(size_t n) {
  void* p = malloc(n ? n : 1u);
  if (!p) {
    fprintf(stderr, "OOM xmalloc(%zu)\n", n);
    abort();
  }
  return p;
}

static void* xcalloc(size_t n, size_t sz) {
  void* p = calloc(n ? n : 1u, sz ? sz : 1u);
  if (!p) {
    fprintf(stderr, "OOM xcalloc(%zu, %zu)\n", n, sz);
    abort();
  }
  return p;
}

static uint16_t det_kv_u16(int visit, int32_t pos, int dim, int is_v, uint32_t salt) {
  uint32_t x = (uint32_t)visit * 0x9e3779b1u ^ (uint32_t)pos * 0x85ebca77u ^
               (uint32_t)dim * 0xc2b2ae3du ^ (uint32_t)(is_v ? 0x517cc1b7u : 0x27d4eb2fu) ^ salt;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  return (uint16_t)(x & 0xffffu);
}

static float det_sconv_f32(int visit, int idx, uint32_t salt) {
  uint32_t x = (uint32_t)visit * 2654435761u ^ (uint32_t)idx * 2246822519u ^ salt;
  x ^= x >> 13;
  x *= 3266489917u;
  x ^= x >> 16;
  return (float)((int32_t)(x & 0xffffu) - 32768) * 0.001f;
}

static void fill_kv_batch_u16(uint16_t* k, uint16_t* v, int32_t pos0, int32_t n_tok, uint32_t salt) {
  for (int vis = 0; vis < INK_MK_N_VISITS; vis++) {
    for (int32_t m = 0; m < n_tok; m++) {
      size_t base = ((size_t)vis * (size_t)n_tok + (size_t)m) * (size_t)INK_MK_KV_DIM;
      for (int d = 0; d < INK_MK_KV_DIM; d++) {
        k[base + (size_t)d] = det_kv_u16(vis, pos0 + m, d, 0, salt);
        v[base + (size_t)d] = det_kv_u16(vis, pos0 + m, d, 1, salt);
      }
    }
  }
}

static int verify_kv_batch_u16(const uint16_t* k, const uint16_t* v,
                               int32_t pos0, int32_t n_tok, uint32_t salt) {
  for (int vis = 0; vis < INK_MK_N_VISITS; vis++) {
    for (int32_t m = 0; m < n_tok; m++) {
      size_t base = ((size_t)vis * (size_t)n_tok + (size_t)m) * (size_t)INK_MK_KV_DIM;
      for (int d = 0; d < INK_MK_KV_DIM; d++) {
        if (k[base + (size_t)d] != det_kv_u16(vis, pos0 + m, d, 0, salt)) return 0;
        if (v[base + (size_t)d] != det_kv_u16(vis, pos0 + m, d, 1, salt)) return 0;
      }
    }
  }
  return 1;
}

static void fill_sconv_host(float* dst, uint32_t salt) {
  for (int v = 0; v < INK_MK_N_VISITS; v++) {
    float* vp = dst + (size_t)v * (size_t)INK_MK_SCONV_VISIT_ELEMS;
    for (int i = 0; i < (int)INK_MK_SCONV_VISIT_ELEMS; i++) {
      vp[i] = det_sconv_f32(v, i, salt);
    }
  }
}

// ---- Test 1: Geometry, Config Validation & Fail-Closed Error Guards ---------
static void test_cpu_geometry_and_guards(void) {
  uint8_t swa_def[INK_MK_N_VISITS];
  ink_minsky_default_visit_is_swa(swa_def);
  int n_swa = 0, n_glob = 0;
  for (int v = 0; v < INK_MK_N_VISITS; v++) {
    if (swa_def[v]) n_swa++;
    else n_glob++;
  }
  CHECK(n_swa == 40 && n_glob == 8);
  CHECK(swa_def[0] == 1 && swa_def[5] == 0 && swa_def[11] == 0 && swa_def[47] == 0);
  CHECK(INK_MK_SCONV_VISIT_BYTES == 79872u);
  CHECK(INK_MK_SCONV_TOTAL_BYTES == 3833856u);

  /* Invalid configs must fail closed */
  InkMinskyPool pool;
  InkMinskyConfig cfg;
  ink_minsky_config_defaults(&cfg);
  CHECK(ink_minsky_pool_init(NULL, &cfg) == INK_MK_ERR_ARG);
  cfg.max_slots = 0;
  CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_ERR_ARG);
  cfg.max_slots = INK_MK_MAX_SLOTS + 1;
  CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_ERR_ARG);
  ink_minsky_config_defaults(&cfg);
  cfg.slab_pages = 100u; /* not pow2 */
  CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_ERR_ARG);

  /* Custom 32 SWA + 16 Global map support */
  ink_minsky_config_defaults(&cfg);
  cfg.max_slots = 4;
  cfg.max_ctx = 256;
  cfg.swa_win = 64;
  cfg.slab_pages = 32u;
  cfg.initial_pages = 64u;
  cfg.max_pool_pages = 256u;
  cfg.initial_sconv_bufs = 2u;
  cfg.max_sconv_bufs = 8u;
  cfg.use_custom_swa_map = 1;
  for (int v = 0; v < INK_MK_N_VISITS; v++) cfg.visit_is_swa[v] = (uint8_t)((v % 3) != 2);
  CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);
  CHECK(pool.n_swa_visits == 32 && pool.n_global_visits == 16);
  CHECK(pool.page_bytes == 65536u);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Slot allocation, slot-full, bad-slot, double-free, pop-on-empty, overflow */
  int s0 = -1, s1 = -1, s2 = -1, s3 = -1, s4 = -1;
  CHECK(ink_minsky_alloc_slot(&pool, &s0) == INK_MK_OK && s0 == 0);
  CHECK(ink_minsky_alloc_slot(&pool, &s1) == INK_MK_OK && s1 == 1);
  CHECK(ink_minsky_alloc_slot(&pool, &s2) == INK_MK_OK && s2 == 2);
  CHECK(ink_minsky_alloc_slot(&pool, &s3) == INK_MK_OK && s3 == 3);
  CHECK(ink_minsky_alloc_slot(&pool, &s4) == INK_MK_ERR_SLOT_FULL);

  CHECK(ink_minsky_destroy_slot(&pool, -1) == INK_MK_ERR_BAD_SLOT);
  CHECK(ink_minsky_destroy_slot(&pool, 4) == INK_MK_ERR_BAD_SLOT);
  CHECK(ink_minsky_destroy_slot(&pool, s3) == INK_MK_OK);
  CHECK(ink_minsky_destroy_slot(&pool, s3) == INK_MK_ERR_DOUBLE_FREE);

  CHECK(ink_minsky_pop_rollback(&pool, s0) == INK_MK_ERR_STACK_EMPTY);
  CHECK(ink_minsky_pop_rollback(&pool, -5) == INK_MK_ERR_BAD_SLOT);
  CHECK(ink_minsky_pop_rollback(&pool, s3) == INK_MK_ERR_BAD_SLOT);
  CHECK(ink_minsky_prepare_write(&pool, s0, 0, 257) == INK_MK_ERR_OVERFLOW);
  CHECK(ink_minsky_prepare_write(&pool, s0, INT32_MAX, 1) == INK_MK_ERR_OVERFLOW);
  CHECK(ink_minsky_prepare_write(&pool, s0, 16, 1) == INK_MK_ERR_BOUNDS); /* hole > pos */
  CHECK(ink_minsky_rewind_to_pos(&pool, s0, -1) == INK_MK_ERR_OVERFLOW);
  CHECK(ink_minsky_rewind_to_pos(&pool, s0, 10) == INK_MK_ERR_BOUNDS);
  CHECK(ink_minsky_rewind_to_pos(&pool, s0, 0) == INK_MK_OK);

  /* Stack overflow at depth 64 */
  for (int i = 0; i < INK_MK_MAX_FRAMES; i++) {
    CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
  }
  CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_ERR_STACK_FULL);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Destroy slot with active stack frames -> zero leaked pages/sconv/memory! */
  CHECK(ink_minsky_destroy_slot(&pool, s0) == INK_MK_OK);
  CHECK(ink_minsky_destroy_slot(&pool, s1) == INK_MK_OK);
  CHECK(ink_minsky_destroy_slot(&pool, s2) == INK_MK_OK);
  CHECK(pool.live_pages == 0u && pool.live_sconv_bufs == 0u && pool.active_slots == 0u);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Double pool_free must be safe no-op */
  ink_minsky_pool_free(&pool);
  ink_minsky_pool_free(&pool);
}

// ---- Test 2: SWA Automatic Eviction & SWA-Overwritten Fail-Closed Rewind ----
static void test_cpu_swa_eviction_and_rewind(void) {
  InkMinskyPool pool;
  InkMinskyConfig cfg;
  ink_minsky_config_defaults(&cfg);
  cfg.max_slots = 4;
  cfg.max_ctx = 2048;
  cfg.swa_win = 1024;
  cfg.slab_pages = 256u;
  cfg.initial_pages = 512u;
  cfg.max_pool_pages = 8192u;
  cfg.initial_sconv_bufs = 2u;
  CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);

  int s0 = -1;
  CHECK(ink_minsky_alloc_slot(&pool, &s0) == INK_MK_OK);

  /* Write 1500 tokens in chunks of 60 */
  const int32_t CH = 60;
  size_t ch_elems = (size_t)INK_MK_N_VISITS * (size_t)CH * (size_t)INK_MK_KV_DIM;
  uint16_t* wk = (uint16_t*)xmalloc(ch_elems * sizeof(uint16_t));
  uint16_t* wv = (uint16_t*)xmalloc(ch_elems * sizeof(uint16_t));
  uint16_t* rk = (uint16_t*)xcalloc(ch_elems, sizeof(uint16_t));
  uint16_t* rv = (uint16_t*)xcalloc(ch_elems, sizeof(uint16_t));

  for (int32_t pos = 0; pos < 1500; pos += CH) {
    fill_kv_batch_u16(wk, wv, pos, CH, 0x1111u);
    CHECK(ink_minsky_write_kv(&pool, s0, pos, CH, wk, wv, 0) == INK_MK_OK);
  }
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* At pos=1500, swa_win=1024 -> swa_lo_lp = (1500 - 1024) >> 4 = 29, swa_hi_lp = 94 (65 live SWA pages/visit).
   * Global visits keep all 94 pages. Total live pages = 40*65 + 8*94 = 3352! */
  InkMinskySlotInfo info;
  memset(&info, 0, sizeof(info));
  CHECK(ink_minsky_get_slot_info(&pool, s0, &info) == INK_MK_OK);
  CHECK(info.pos == 1500 && info.swa_lo_lp == 29 && info.swa_hi_lp == 94 && info.glob_n_pages == 94);
  CHECK(pool.live_pages == (uint32_t)(40 * 65 + 8 * 94));
  CHECK(pool.total_swa_evictions == (uint64_t)(40 * 29));

  /* Verify SWA-overwritten rewind FAILS CLOSED */
  CHECK(ink_minsky_rewind_to_pos(&pool, s0, 100) == INK_MK_ERR_SWA_OVERWRITTEN);
  CHECK(ink_minsky_rewind_to_pos(&pool, s0, 1480) == INK_MK_ERR_SWA_OVERWRITTEN); /* need_lo_lp=28 < 29 */

  /* Rewind to 1490 (need_lo_lp=29 == swa_lo_lp) SUCCEEDS and stays bit-exact! */
  CHECK(ink_minsky_rewind_to_pos(&pool, s0, 1490) == INK_MK_OK);
  CHECK(ink_minsky_read_kv(&pool, s0, 1430, CH, rk, rv, 0) == INK_MK_OK);
  CHECK(verify_kv_batch_u16(rk, rv, 1430, CH, 0x1111u));
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Reading evicted SWA range fails closed with INK_MK_ERR_SWA_OVERWRITTEN */
  CHECK(ink_minsky_read_kv(&pool, s0, 0, CH, rk, rv, 0) == INK_MK_ERR_SWA_OVERWRITTEN);

  free(wk); free(wv); free(rk); free(rv);
  ink_minsky_pool_free(&pool);
}

// ---- Test 3: CoW Prefix Sharing, Partial-Tail Split & Zero Contamination ----
static void test_cpu_cow_fork_and_isolation(void) {
  InkMinskyPool pool;
  InkMinskyConfig cfg;
  ink_minsky_config_defaults(&cfg);
  cfg.max_slots = 32;
  cfg.max_ctx = 512;
  cfg.swa_win = 256;
  cfg.slab_pages = 128u;
  cfg.initial_pages = 512u;
  cfg.max_pool_pages = 4096u;
  cfg.initial_sconv_bufs = 2u;
  CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);

  int parent = -1;
  CHECK(ink_minsky_alloc_slot(&pool, &parent) == INK_MK_OK);

  /* Prefill 105 tokens (non-aligned partial tail: lp=6 has 9 valid tokens!) */
  const int32_t P = 105;
  size_t p_elems = (size_t)INK_MK_N_VISITS * (size_t)P * (size_t)INK_MK_KV_DIM;
  uint16_t* pk = (uint16_t*)xmalloc(p_elems * sizeof(uint16_t));
  uint16_t* pv = (uint16_t*)xmalloc(p_elems * sizeof(uint16_t));
  fill_kv_batch_u16(pk, pv, 0, P, 0x2222u);
  CHECK(ink_minsky_write_kv(&pool, parent, 0, P, pk, pv, 0) == INK_MK_OK);
  float* sc0 = (float*)ink_minsky_get_slot_sconv_host(&pool, parent);
  if (!sc0) abort();
  fill_sconv_host(sc0, 0xAAAAu);
  CHECK(ink_minsky_set_dspark_cursor(&pool, parent, P, 4) == INK_MK_OK);

  uint32_t pages_before = pool.live_pages;
  CHECK(pages_before == (uint32_t)(48 * 7));

  /* Fork 15 warm children (16 concurrent sessions total) -> 0 B copied! */
  int kids[15];
  for (int i = 0; i < 15; i++) {
    kids[i] = -1;
    CHECK(ink_minsky_fork_slot(&pool, parent, &kids[i]) == INK_MK_OK);
  }
  CHECK(pool.live_pages == pages_before);
  CHECK(pool.live_sconv_bufs == 1u);
  InkMinskyStats st;
  ink_minsky_get_stats(&pool, &st);
  CHECK(st.active_slots == 16u);
  CHECK(st.cow_shared_pages == pages_before);
  CHECK(st.cow_savings_pct > 93.0);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Mutate Slot A (kids[0]): write 12 new tokens at 105..116 (splits tail lp=6 + allocs lp=7) & mutate ShortConv4 */
  const int32_t M = 12;
  size_t m_elems = (size_t)INK_MK_N_VISITS * (size_t)M * (size_t)INK_MK_KV_DIM;
  uint16_t* mk = (uint16_t*)xmalloc(m_elems * sizeof(uint16_t));
  uint16_t* mv = (uint16_t*)xmalloc(m_elems * sizeof(uint16_t));
  fill_kv_batch_u16(mk, mv, P, M, 0x9999u);
  CHECK(ink_minsky_write_kv(&pool, kids[0], P, M, mk, mv, 0) == INK_MK_OK);
  float* sc_a = (float*)ink_minsky_get_slot_sconv_host(&pool, kids[0]);
  if (!sc_a) abort();
  CHECK(sc_a != sc0);
  fill_sconv_host(sc_a, 0xBBBBu);

  /* Verify Slot A has exact prefix 0..104 + new tail 105..116 */
  uint16_t* rk = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * (size_t)(P + M) * (size_t)INK_MK_KV_DIM, 2u);
  uint16_t* rv = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * (size_t)(P + M) * (size_t)INK_MK_KV_DIM, 2u);
  CHECK(ink_minsky_read_kv(&pool, kids[0], 0, P, rk, rv, 0) == INK_MK_OK);
  CHECK(verify_kv_batch_u16(rk, rv, 0, P, 0x2222u));
  CHECK(ink_minsky_read_kv(&pool, kids[0], P, M, rk, rv, 0) == INK_MK_OK);
  CHECK(verify_kv_batch_u16(rk, rv, P, M, 0x9999u));

  /* Verify Slot B (kids[1]) & parent have ZERO contamination! */
  CHECK(ink_minsky_read_kv(&pool, kids[1], 0, P, rk, rv, 0) == INK_MK_OK);
  CHECK(verify_kv_batch_u16(rk, rv, 0, P, 0x2222u));
  float* sc_b = (float*)ink_minsky_get_slot_sconv_host(&pool, kids[1]);
  if (!sc_b) abort();
  CHECK(sc_b == sc0);
  int sc_ok = 1;
  for (int v = 0; v < INK_MK_N_VISITS && sc_ok; v++) {
    const float* vp = sc_b + (size_t)v * (size_t)INK_MK_SCONV_VISIT_ELEMS;
    if (vp[0] != det_sconv_f32(v, 0, 0xAAAAu) || vp[19967] != det_sconv_f32(v, 19967, 0xAAAAu)) sc_ok = 0;
  }
  CHECK(sc_ok);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Destroy all 16 slots -> 0 leaked pages! */
  for (int i = 0; i < 15; i++) CHECK(ink_minsky_destroy_slot(&pool, kids[i]) == INK_MK_OK);
  CHECK(ink_minsky_destroy_slot(&pool, parent) == INK_MK_OK);
  CHECK(pool.live_pages == 0u && pool.live_sconv_bufs == 0u && pool.cow_shared_pages == 0u);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  free(pk); free(pv); free(mk); free(mv); free(rk); free(rv);
  ink_minsky_pool_free(&pool);
}

// ---- Test 4: Nested Rollback & 39064cd SWA Ring Wrap-Around Bit-Exactness ---
static void test_cpu_swa_wrap_rollback_and_spec_commit(void) {
  InkMinskyPool pool;
  InkMinskyConfig cfg;
  ink_minsky_config_defaults(&cfg);
  cfg.max_slots = 4;
  cfg.max_ctx = 1024;
  cfg.swa_win = 128; /* smaller SWA window so wrap test is ultra-fast under Valgrind/ASan! */
  cfg.slab_pages = 128u;
  cfg.initial_pages = 512u;
  cfg.max_pool_pages = 8192u;
  cfg.initial_sconv_bufs = 4u;
  CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);

  int s0 = -1;
  CHECK(ink_minsky_alloc_slot(&pool, &s0) == INK_MK_OK);

  /* Write 165 tokens (swa_win=128 -> swa_lo_lp = (165-128)>>4 = 2; partial tail at lp=10, off=5) */
  const int32_t BASE = 165;
  size_t b_elems = (size_t)INK_MK_N_VISITS * (size_t)BASE * (size_t)INK_MK_KV_DIM;
  uint16_t* bk = (uint16_t*)xmalloc(b_elems * sizeof(uint16_t));
  uint16_t* bv = (uint16_t*)xmalloc(b_elems * sizeof(uint16_t));
  fill_kv_batch_u16(bk, bv, 0, BASE, 0x3333u);
  CHECK(ink_minsky_write_kv(&pool, s0, 0, BASE, bk, bv, 0) == INK_MK_OK);
  float* sc_base = (float*)ink_minsky_get_slot_sconv_host(&pool, s0);
  if (!sc_base) abort();
  fill_sconv_host(sc_base, 0x5555u);
  CHECK(ink_minsky_set_dspark_cursor(&pool, s0, BASE, 2) == INK_MK_OK);

  uint32_t pages_at_push = pool.live_pages;
  InkMinskyFrame f0;
  memset(&f0, 0, sizeof(f0));
  CHECK(ink_minsky_push_frame_ex(&pool, s0, INK_MK_PUSH_EAGER_SCONV, &f0) == INK_MK_OK);
  CHECK(f0.saved_pos == BASE && f0.has_saved_tail == 1u && f0.saved_tail_lp == 10);

  /* Advance by 300 tokens (>> swa_win=128!), forcing massive SWA eviction + ring wrap! */
  const int32_t ADV = 300;
  uint16_t* ak = (uint16_t*)xmalloc((size_t)INK_MK_N_VISITS * (size_t)ADV * (size_t)INK_MK_KV_DIM * 2u);
  uint16_t* av = (uint16_t*)xmalloc((size_t)INK_MK_N_VISITS * (size_t)ADV * (size_t)INK_MK_KV_DIM * 2u);
  fill_kv_batch_u16(ak, av, BASE, ADV, 0x7777u);
  CHECK(ink_minsky_write_kv(&pool, s0, BASE, ADV, ak, av, 0) == INK_MK_OK);
  float* sc_adv = (float*)ink_minsky_get_slot_sconv_host(&pool, s0);
  if (!sc_adv) abort();
  fill_sconv_host(sc_adv, 0x8888u);
  CHECK(ink_minsky_set_dspark_cursor(&pool, s0, BASE + ADV, 7) == INK_MK_OK);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Rollback MUST restore ALL wrapped SWA pages [32..164], Global pages, ShortConv4, and DSpark cursor! */
  CHECK(ink_minsky_pop_rollback(&pool, s0) == INK_MK_OK);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);
  CHECK(pool.live_pages == pages_at_push);
  CHECK(pool.live_sconv_bufs == 1u);

  InkMinskySlotInfo info;
  memset(&info, 0, sizeof(info));
  CHECK(ink_minsky_get_slot_info(&pool, s0, &info) == INK_MK_OK);
  CHECK(info.pos == BASE && info.dspark_pos == BASE && info.dspark_markov_step == 2 && info.frame_depth == 0);

  uint16_t* rk = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * 133u * (size_t)INK_MK_KV_DIM, 2u);
  uint16_t* rv = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * 133u * (size_t)INK_MK_KV_DIM, 2u);
  CHECK(ink_minsky_read_kv(&pool, s0, 32, BASE - 32, rk, rv, 0) == INK_MK_OK);
  CHECK(verify_kv_batch_u16(rk, rv, 32, BASE - 32, 0x3333u));
  const float* sc_rest = (const float*)ink_minsky_get_slot_sconv_host(&pool, s0);
  if (!sc_rest) abort();
  int sc_exact = 1;
  for (int v = 0; v < INK_MK_N_VISITS && sc_exact; v++) {
    const float* vp = sc_rest + (size_t)v * (size_t)INK_MK_SCONV_VISIT_ELEMS;
    for (int i = 0; i < (int)INK_MK_SCONV_VISIT_ELEMS; i += 67) {
      if (vp[i] != det_sconv_f32(v, i, 0x5555u)) { sc_exact = 0; break; }
    }
  }
  CHECK(sc_exact);

  /* Test Mode A direct-paged speculative partial commit (speculate 24 tokens, accept 5) */
  CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
  fill_kv_batch_u16(ak, av, BASE, 24, 0xCCCCu);
  CHECK(ink_minsky_write_kv(&pool, s0, BASE, 24, ak, av, 0) == INK_MK_OK);
  CHECK(ink_minsky_commit_spec(&pool, s0, 5, NULL, NULL) == INK_MK_OK);
  CHECK(ink_minsky_get_slot_info(&pool, s0, &info) == INK_MK_OK);
  CHECK(info.pos == BASE + 5 && info.frame_depth == 0);
  CHECK(ink_minsky_read_kv(&pool, s0, BASE, 5, rk, rv, 0) == INK_MK_OK);
  CHECK(verify_kv_batch_u16(rk, rv, BASE, 5, 0xCCCCu));
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  /* Test Mode B staged Tree-16 commit (n_accepted = 1, 2, 5 with non-linear acc_path & F32->F16) */
  const int32_t TCAP = 16;
  size_t stk_n = (size_t)INK_MK_N_VISITS * (size_t)TCAP * (size_t)INK_MK_KV_DIM;
  size_t stsc_n = (size_t)INK_MK_N_VISITS * (size_t)TCAP * (size_t)INK_MK_SCONV_CHANNELS;
  float* st_k = (float*)xcalloc(stk_n, sizeof(float));
  float* st_v = (float*)xcalloc(stk_n, sizeof(float));
  float* st_sc = (float*)xcalloc(stsc_n, sizeof(float));
  for (int v = 0; v < INK_MK_N_VISITS; v++) {
    for (int n = 0; n < TCAP; n++) {
      for (int d = 0; d < INK_MK_KV_DIM; d++) {
        st_k[((size_t)v * TCAP + (size_t)n) * INK_MK_KV_DIM + (size_t)d] = (float)(v + n * 0.25f + d * 0.001f);
        st_v[((size_t)v * TCAP + (size_t)n) * INK_MK_KV_DIM + (size_t)d] = (float)(-v - n * 0.5f + d * 0.002f);
      }
      for (int c = 0; c < (int)INK_MK_SCONV_CHANNELS; c++) {
        st_sc[((size_t)v * TCAP + (size_t)n) * INK_MK_SCONV_CHANNELS + (size_t)c] = (float)(v * 100 + n * 10) + (float)c * 0.0001f;
      }
    }
  }
  static const int32_t path1[1] = { 4 };
  static const int32_t path2[2] = { 1, 9 };
  static const int32_t path5[5] = { 0, 3, 7, 12, 15 };
  InkMinskySpecCommit sc_desc;
  memset(&sc_desc, 0, sizeof(sc_desc));
  sc_desc.d_stage_k       = st_k;
  sc_desc.d_stage_v       = st_v;
  sc_desc.d_stage_sconv   = st_sc;
  sc_desc.tree_cap        = TCAP;
  sc_desc.stage_kv_is_f32 = 1;
  sc_desc.src_is_device   = 0;
  sc_desc.pop_frame       = 1;

  int32_t p_cur = BASE + 5;
  CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
  CHECK(ink_minsky_commit_spec(&pool, s0, 1, path1, &sc_desc) == INK_MK_OK);
  CHECK(ink_minsky_commit_spec(&pool, s0, 2, path2, &sc_desc) == INK_MK_OK);
  CHECK(ink_minsky_commit_spec(&pool, s0, 5, path5, &sc_desc) == INK_MK_OK);
  CHECK(ink_minsky_get_slot_info(&pool, s0, &info) == INK_MK_OK);
  CHECK(info.pos == p_cur + 8);
  CHECK(ink_minsky_read_kv(&pool, s0, p_cur + 3, 5, rk, rv, 0) == INK_MK_OK);
  int kv_tree_ok = 1;
  for (int v = 0; v < INK_MK_N_VISITS && kv_tree_ok; v++) {
    for (int k = 0; k < 5 && kv_tree_ok; k++) {
      int32_t nd = path5[k];
      for (int d = 0; d < INK_MK_KV_DIM; d += 127) {
        uint16_t ek = ink_mk_f32_to_f16_cpu((float)(v + nd * 0.25f + d * 0.001f));
        uint16_t ev = ink_mk_f32_to_f16_cpu((float)(-v - nd * 0.5f + d * 0.002f));
        size_t idx = ((size_t)v * 5u + (size_t)k) * (size_t)INK_MK_KV_DIM + (size_t)d;
        if (rk[idx] != ek || rv[idx] != ev) kv_tree_ok = 0;
      }
    }
  }
  CHECK(kv_tree_ok);
  /* Check ShortConv4 lags (0,1,2) match nodes (7, 12, 15) across all 4 streams! */
  const float* sc_fin = (const float*)ink_minsky_get_slot_sconv_host(&pool, s0);
  if (!sc_fin) abort();
  int sc_tree_ok = 1;
  static const int cho[4] = { 0, 1024, 2048, 4352 };
  static const int cln[4] = { 1024, 1024, 2304, 2304 };
  static const int32_t exp_nd[3] = { 7, 12, 15 };
  for (int v = 0; v < INK_MK_N_VISITS && sc_tree_ok; v++) {
    for (int strm = 0; strm < 4 && sc_tree_ok; strm++) {
      const float* hist = sc_fin + (size_t)v * INK_MK_SCONV_VISIT_ELEMS + (size_t)cho[strm] * 3u;
      for (int lg = 0; lg < 3; lg++) {
        float want = (float)(v * 100 + exp_nd[lg] * 10) + (float)(cho[strm] + 17) * 0.0001f;
        if (hist[lg * cln[strm] + 17] != want) sc_tree_ok = 0;
      }
    }
  }
  CHECK(sc_tree_ok);
  CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

  free(bk); free(bv); free(ak); free(av); free(rk); free(rv);
  free(st_k); free(st_v); free(st_sc);
  ink_minsky_pool_free(&pool);
}

// ---- Test 5: F32 KV Mode & Randomized Refcount/CoW/Fuzz Stress (500 Ops) ----
static void test_cpu_f32_and_fuzz(void) {
  /* F32-compatible KV mode check (128 KiB/page) */
  {
    InkMinskyPool pool;
    InkMinskyConfig cfg;
    ink_minsky_config_defaults(&cfg);
    cfg.max_slots = 4;
    cfg.max_ctx = 128;
    cfg.swa_win = 64;
    cfg.kv_dtype = INK_MK_KV_F32;
    cfg.slab_pages = 64u;
    cfg.initial_pages = 128u;
    cfg.max_pool_pages = 512u;
    cfg.initial_sconv_bufs = 2u;
    CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);
    CHECK(pool.page_bytes == 131072u);
    int s0 = -1, s1 = -1;
    CHECK(ink_minsky_alloc_slot(&pool, &s0) == INK_MK_OK);
    size_t n = (size_t)INK_MK_N_VISITS * 5u * (size_t)INK_MK_KV_DIM;
    float* wk = (float*)xmalloc(n * sizeof(float));
    float* wv = (float*)xmalloc(n * sizeof(float));
    float* rk = (float*)xcalloc(n, sizeof(float));
    float* rv = (float*)xcalloc(n, sizeof(float));
    for (size_t i = 0; i < n; i++) { wk[i] = (float)i * 0.125f; wv[i] = -(float)i * 0.25f; }
    CHECK(ink_minsky_write_kv(&pool, s0, 0, 5, wk, wv, 0) == INK_MK_OK);
    CHECK(ink_minsky_fork_slot(&pool, s0, &s1) == INK_MK_OK);
    CHECK(ink_minsky_read_kv(&pool, s1, 0, 5, rk, rv, 0) == INK_MK_OK);
    CHECK(memcmp(wk, rk, n * sizeof(float)) == 0 && memcmp(wv, rv, n * sizeof(float)) == 0);
    CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);
    free(wk); free(wv); free(rk); free(rv);
    ink_minsky_pool_free(&pool);
  }

  /* Deterministic 500-op randomized fuzz across forks, writes, pushes, rollbacks, commits, rewinds, destroys */
  {
    InkMinskyPool pool;
    InkMinskyConfig cfg;
    ink_minsky_config_defaults(&cfg);
    cfg.max_slots = 12;
    cfg.max_ctx = 256;
    cfg.swa_win = 64;
    cfg.slab_pages = 128u;
    cfg.initial_pages = 512u;
    cfg.max_pool_pages = 8192u;
    cfg.initial_sconv_bufs = 4u;
    cfg.max_sconv_bufs = 64u;
    CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);

    int active[12];
    int n_act = 0;
    uint32_t rng = 0xDEADBEEFu;
    for (int step = 0; step < 500; step++) {
      rng = rng * 1664525u + 1013904223u;
      uint32_t op = (rng >> 16) % 8u;
      if (n_act == 0 || (op == 0u && n_act < 10)) {
        int s = -1;
        if (ink_minsky_alloc_slot(&pool, &s) == INK_MK_OK) active[n_act++] = s;
      } else if (op == 1u && n_act < 10) {
        int src = active[(rng >> 8) % (uint32_t)n_act];
        int dst = -1;
        if (ink_minsky_fork_slot(&pool, src, &dst) == INK_MK_OK) active[n_act++] = dst;
      } else if (op == 2u) {
        int s = active[(rng >> 8) % (uint32_t)n_act];
        InkMinskySlotInfo inf;
        if (ink_minsky_get_slot_info(&pool, s, &inf) == INK_MK_OK && inf.pos < 220) {
          int32_t adv = (int32_t)((rng % 20u) + 1u);
          if (inf.pos + adv <= 256) {
            CHECK(ink_minsky_prepare_write(&pool, s, inf.pos, adv) == INK_MK_OK);
            CHECK(ink_minsky_advance_pos(&pool, s, inf.pos + adv) == INK_MK_OK);
          }
        }
      } else if (op == 3u) {
        int s = active[(rng >> 8) % (uint32_t)n_act];
        (void)ink_minsky_push_frame(&pool, s, NULL);
      } else if (op == 4u) {
        int s = active[(rng >> 8) % (uint32_t)n_act];
        (void)ink_minsky_pop_rollback(&pool, s);
      } else if (op == 5u) {
        int s = active[(rng >> 8) % (uint32_t)n_act];
        InkMinskySlotInfo inf;
        if (ink_minsky_get_slot_info(&pool, s, &inf) == INK_MK_OK && inf.frame_depth > 0) {
          int32_t acc = (int32_t)(rng % 6u);
          (void)ink_minsky_commit_spec(&pool, s, acc, NULL, NULL);
        }
      } else if (op == 6u) {
        int s = active[(rng >> 8) % (uint32_t)n_act];
        InkMinskySlotInfo inf;
        if (ink_minsky_get_slot_info(&pool, s, &inf) == INK_MK_OK && inf.pos > 0) {
          int32_t tgt = (int32_t)(rng % (uint32_t)inf.pos);
          int rc = ink_minsky_rewind_to_pos(&pool, s, tgt);
          CHECK(rc == INK_MK_OK || rc == INK_MK_ERR_SWA_OVERWRITTEN);
        }
      } else if (n_act > 1) {
        int idx = (int)((rng >> 8) % (uint32_t)n_act);
        int s = active[idx];
        CHECK(ink_minsky_destroy_slot(&pool, s) == INK_MK_OK);
        active[idx] = active[--n_act];
      }
      CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);
    }

    for (int i = 0; i < n_act; i++) CHECK(ink_minsky_destroy_slot(&pool, active[i]) == INK_MK_OK);
    CHECK(pool.live_pages == 0u && pool.live_sconv_bufs == 0u && pool.cow_shared_pages == 0u);
    CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);
    ink_minsky_pool_free(&pool);
  }
}

// ---- LIVE RTX 3090 CUDA VERIFICATION & BENCHMARK SUITE ----------------------
#if INK_MINSKY_HAVE_CUDA
static int cmp_double_asc(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static void test_gpu_rtx3090_suite(int memcheck_mode) {
  printf("\n=== LIVE RTX 3090 CUDA SUITE (%s) ===\n",
         memcheck_mode ? "compute-sanitizer memcheck" : "full benchmark + bit-exactness");

  /* ---- GPU Test A: 100 Consecutive Speculative Push + Write + Rollback ---- */
  {
    InkMinskyPool pool;
    InkMinskyConfig cfg;
    ink_minsky_config_defaults(&cfg);
    cfg.max_slots          = 16;
    cfg.max_ctx            = 2048;
    cfg.swa_win            = INK_MK_SWA_WIN;
    cfg.kv_dtype           = INK_MK_KV_F16;
    cfg.slab_pages         = 512u;
    cfg.initial_pages      = 4096u; /* 256 MiB pre-allocated -> zero cuMemAlloc in hot loop! */
    cfg.max_pool_pages     = 8192u;
    cfg.initial_sconv_bufs = 4u;
    cfg.max_sconv_bufs     = 16u;
    cfg.use_cuda           = 1;
    CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);

    int s0 = -1;
    CHECK(ink_minsky_alloc_slot(&pool, &s0) == INK_MK_OK);

    /* Warm Slot 0 to pos = 519 (partial tail off=7!) + deterministic GPU ShortConv4 */
    const int32_t BASE_POS = memcheck_mode ? 71 : 519;
    const int32_t SPEC_M   = 8;
    size_t base_elems = (size_t)INK_MK_N_VISITS * (size_t)BASE_POS * (size_t)INK_MK_KV_DIM;
    size_t spec_elems = (size_t)INK_MK_N_VISITS * (size_t)SPEC_M * (size_t)INK_MK_KV_DIM;
    uint16_t* h_base_k = (uint16_t*)xmalloc(base_elems * 2u);
    uint16_t* h_base_v = (uint16_t*)xmalloc(base_elems * 2u);
    uint16_t* h_chk_k  = (uint16_t*)xcalloc(base_elems, 2u);
    uint16_t* h_chk_v  = (uint16_t*)xcalloc(base_elems, 2u);
    uint16_t* h_spec_k = (uint16_t*)xmalloc(spec_elems * 2u);
    uint16_t* h_spec_v = (uint16_t*)xmalloc(spec_elems * 2u);
    float* h_sconv_gold = (float*)xmalloc(INK_MK_SCONV_TOTAL_BYTES);
    float* h_sconv_chk  = (float*)xcalloc(1u, INK_MK_SCONV_TOTAL_BYTES);

    fill_kv_batch_u16(h_base_k, h_base_v, 0, BASE_POS, 0xCAFEu);
    fill_kv_batch_u16(h_spec_k, h_spec_v, BASE_POS, SPEC_M, 0xBAD0u);
    fill_sconv_host(h_sconv_gold, 0x1234u);

    CHECK(ink_minsky_write_kv(&pool, s0, 0, BASE_POS, h_base_k, h_base_v, 0) == INK_MK_OK);
    uint64_t sc_ptr0 = 0u;
    CHECK(ink_minsky_get_slot_sconv_ptr(&pool, s0, &sc_ptr0) == INK_MK_OK && sc_ptr0 != 0u);
    CHECK(cuMemcpyHtoDAsync((CUdeviceptr)sc_ptr0, h_sconv_gold, INK_MK_SCONV_TOTAL_BYTES, pool.cu_stream) == CUDA_SUCCESS);
    CHECK(ink_minsky_set_dspark_cursor(&pool, s0, BASE_POS, 3) == INK_MK_OK);
    CHECK(ink_minsky_sync(&pool) == INK_MK_OK);

    /* Keep speculative K/V device buffers resident so hot loop has ZERO HtoD overhead! */
    CUdeviceptr d_spec_k = 0, d_spec_v = 0;
    CHECK(cuMemAlloc(&d_spec_k, spec_elems * 2u) == CUDA_SUCCESS);
    CHECK(cuMemAlloc(&d_spec_v, spec_elems * 2u) == CUDA_SUCCESS);
    CHECK(cuMemcpyHtoD(d_spec_k, h_spec_k, spec_elems * 2u) == CUDA_SUCCESS);
    CHECK(cuMemcpyHtoD(d_spec_v, h_spec_v, spec_elems * 2u) == CUDA_SUCCESS);

    /* Measure 1: Zero-Copy CoW Push + Rollback (tree-verify non-mutating path) */
    const int ITERS = memcheck_mode ? 10 : 100;
    double zc_push_us[100], zc_pop_us[100];
    double ip_push_us[100], ip_pop_us[100], ip_pop_gpu_us[100];
    CUevent ev0 = NULL, ev1 = NULL;
    CHECK(cuEventCreate(&ev0, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
    CHECK(cuEventCreate(&ev1, CU_EVENT_DEFAULT) == CUDA_SUCCESS);

    /* Warmup 5 iterations */
    for (int w = 0; w < 5; w++) {
      CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
      CHECK(ink_minsky_write_kv(&pool, s0, BASE_POS, SPEC_M, (const void*)(uintptr_t)d_spec_k,
                                (const void*)(uintptr_t)d_spec_v, 1) == INK_MK_OK);
      CHECK(ink_minsky_pop_rollback(&pool, s0) == INK_MK_OK);
    }
    CHECK(ink_minsky_sync(&pool) == INK_MK_OK);

    /* 100 consecutive speculative rollbacks (CoW non-mutating tree-verify path) */
    for (int it = 0; it < ITERS; it++) {
      uint64_t t0 = ink_mk_now_ns();
      CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
      uint64_t t1 = ink_mk_now_ns();
      CHECK(ink_minsky_pop_rollback(&pool, s0) == INK_MK_OK);
      uint64_t t2 = ink_mk_now_ns();
      zc_push_us[it] = (double)(t1 - t0) * 1e-3;
      zc_pop_us[it]  = (double)(t2 - t1) * 1e-3;
    }
    CHECK(ink_minsky_sync(&pool) == INK_MK_OK);

    /* 100 consecutive IN-PLACE speculative write (KV + ShortConv4 poisoned on GPU!) + pop_rollback! */
    uint32_t live_before = pool.live_pages;
    int mismatch_rounds = 0;
    for (int it = 0; it < ITERS; it++) {
      uint64_t t0 = ink_mk_now_ns();
      CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
      uint64_t t1 = ink_mk_now_ns();

      /* Mutate KV tail on GPU (triggers CoW split across all 48 visits!) + poison ShortConv4 on GPU! */
      CHECK(ink_minsky_write_kv(&pool, s0, BASE_POS, SPEC_M, (const void*)(uintptr_t)d_spec_k,
                                (const void*)(uintptr_t)d_spec_v, 1) == INK_MK_OK);
      uint64_t sc_spec = 0u;
      CHECK(ink_minsky_get_slot_sconv_ptr(&pool, s0, &sc_spec) == INK_MK_OK && sc_spec != sc_ptr0);
      CHECK(cuMemsetD8Async((CUdeviceptr)sc_spec, (unsigned char)(0xA0 + (it & 0x1f)),
                            INK_MK_SCONV_TOTAL_BYTES, pool.cu_stream) == CUDA_SUCCESS);
      CHECK(ink_minsky_set_dspark_cursor(&pool, s0, BASE_POS + SPEC_M, 7) == INK_MK_OK);

      /* Time pop_rollback (both host async enqueue AND GPU CUevent!) */
      CHECK(cuEventRecord(ev0, pool.cu_stream) == CUDA_SUCCESS);
      uint64_t t2 = ink_mk_now_ns();
      CHECK(ink_minsky_pop_rollback(&pool, s0) == INK_MK_OK);
      uint64_t t3 = ink_mk_now_ns();
      CHECK(cuEventRecord(ev1, pool.cu_stream) == CUDA_SUCCESS);
      CHECK(cuEventSynchronize(ev1) == CUDA_SUCCESS);
      float gpu_ms = 0.0f;
      CHECK(cuEventElapsedTime(&gpu_ms, ev0, ev1) == CUDA_SUCCESS);

      ip_push_us[it]    = (double)(t1 - t0) * 1e-3;
      ip_pop_us[it]     = (double)(t3 - t2) * 1e-3;
      ip_pop_gpu_us[it] = (double)gpu_ms * 1000.0;

      /* Verify zero page leaks every round, and bit-exact KV + ShortConv4 every 10th & final round */
      if (pool.live_pages != live_before || pool.live_sconv_bufs != 1u) mismatch_rounds++;
      if ((it % 10 == 0) || (it == ITERS - 1)) {
        uint64_t sc_now = 0u;
        CHECK(ink_minsky_get_slot_sconv_ptr(&pool, s0, &sc_now) == INK_MK_OK && sc_now == sc_ptr0);
        CHECK(ink_minsky_read_kv(&pool, s0, 0, BASE_POS, h_chk_k, h_chk_v, 0) == INK_MK_OK);
        CHECK(cuMemcpyDtoH(h_sconv_chk, (CUdeviceptr)sc_now, INK_MK_SCONV_TOTAL_BYTES) == CUDA_SUCCESS);
        if (memcmp(h_chk_k, h_base_k, base_elems * 2u) != 0 ||
            memcmp(h_chk_v, h_base_v, base_elems * 2u) != 0 ||
            memcmp(h_sconv_chk, h_sconv_gold, INK_MK_SCONV_TOTAL_BYTES) != 0) {
          mismatch_rounds++;
        }
      }
    }
    CHECK(mismatch_rounds == 0);
    CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

    qsort(zc_push_us, (size_t)ITERS, sizeof(double), cmp_double_asc);
    qsort(zc_pop_us, (size_t)ITERS, sizeof(double), cmp_double_asc);
    qsort(ip_push_us, (size_t)ITERS, sizeof(double), cmp_double_asc);
    qsort(ip_pop_us, (size_t)ITERS, sizeof(double), cmp_double_asc);
    qsort(ip_pop_gpu_us, (size_t)ITERS, sizeof(double), cmp_double_asc);
    int mid = ITERS / 2;
    printf("  [GPU-1] %dx Speculative Push+Write+Rollback (pos=%d, 48 visits, 3.83MB ShortConv4):\n"
           "          zero-copy push median=%.2f us | pop median=%.2f us\n"
           "          in-place  push median=%.2f us | pop host=%.2f us | pop GPU-event=%.2f us\n"
           "          bit-exact KV+ShortConv4 mismatches=%d | leaked_pages=%u\n",
           ITERS, BASE_POS, zc_push_us[mid], zc_pop_us[mid],
           ip_push_us[mid], ip_pop_us[mid], ip_pop_gpu_us[mid],
           mismatch_rounds, pool.live_pages - live_before);
    if (!memcheck_mode) {
      CHECK(ip_pop_us[mid] < 10.0);
      CHECK(ip_pop_gpu_us[mid] < 10.0);
      CHECK(ip_push_us[mid] < 10.0);
    }

    /* Also verify INK_MK_PUSH_EAGER_SCONV (explicit cuMemcpyDtoDAsync on push) bit-exactness on GPU! */
    {
      InkMinskyFrame fe;
      memset(&fe, 0, sizeof(fe));
      CHECK(ink_minsky_push_frame_ex(&pool, s0, INK_MK_PUSH_EAGER_SCONV, &fe) == INK_MK_OK);
      CHECK(fe.saved_pos == BASE_POS);
      uint64_t sc_eager = 0u;
      CHECK(ink_minsky_get_slot_sconv_ptr(&pool, s0, &sc_eager) == INK_MK_OK && sc_eager != sc_ptr0);
      CHECK(cuMemsetD8Async((CUdeviceptr)sc_eager, 0x5A, INK_MK_SCONV_TOTAL_BYTES, pool.cu_stream) == CUDA_SUCCESS);
      CHECK(ink_minsky_write_kv(&pool, s0, BASE_POS, SPEC_M, (const void*)(uintptr_t)d_spec_k,
                                (const void*)(uintptr_t)d_spec_v, 1) == INK_MK_OK);
      CHECK(ink_minsky_pop_rollback(&pool, s0) == INK_MK_OK);
      CHECK(ink_minsky_sync(&pool) == INK_MK_OK);
      uint64_t sc_back = 0u;
      CHECK(ink_minsky_get_slot_sconv_ptr(&pool, s0, &sc_back) == INK_MK_OK && sc_back == sc_ptr0);
      CHECK(cuMemcpyDtoH(h_sconv_chk, (CUdeviceptr)sc_back, INK_MK_SCONV_TOTAL_BYTES) == CUDA_SUCCESS);
      CHECK(memcmp(h_sconv_chk, h_sconv_gold, INK_MK_SCONV_TOTAL_BYTES) == 0);
      CHECK(pool.live_pages == live_before && pool.live_sconv_bufs == 1u);
    }

    /* ---- GPU Test B: 1-Kernel Fused Tree-16 Speculative Commit Latency & Bit-Exactness ---- */
    {
      const int32_t TCAP = 16;
      size_t stk_b = (size_t)INK_MK_N_VISITS * (size_t)TCAP * (size_t)INK_MK_KV_DIM * sizeof(float);
      size_t stsc_b = (size_t)INK_MK_N_VISITS * (size_t)TCAP * (size_t)INK_MK_SCONV_CHANNELS * sizeof(float);
      float* h_stk = (float*)xmalloc(stk_b);
      float* h_stv = (float*)xmalloc(stk_b);
      float* h_stsc = (float*)xmalloc(stsc_b);
      for (int v = 0; v < INK_MK_N_VISITS; v++) {
        for (int n = 0; n < TCAP; n++) {
          for (int d = 0; d < INK_MK_KV_DIM; d++) {
            size_t idx = ((size_t)v * TCAP + (size_t)n) * INK_MK_KV_DIM + (size_t)d;
            h_stk[idx] = (float)(v * 0.5f + n * 0.125f - d * 0.001f);
            h_stv[idx] = (float)(-v * 0.25f + n * 0.5f + d * 0.002f);
          }
          for (int c = 0; c < (int)INK_MK_SCONV_CHANNELS; c++) {
            h_stsc[((size_t)v * TCAP + (size_t)n) * INK_MK_SCONV_CHANNELS + (size_t)c] =
                (float)(v * 10 + n) + (float)c * 0.0001f;
          }
        }
      }
      CUdeviceptr d_stk = 0, d_stv = 0, d_stsc = 0, d_path = 0;
      CHECK(cuMemAlloc(&d_stk, stk_b) == CUDA_SUCCESS);
      CHECK(cuMemAlloc(&d_stv, stk_b) == CUDA_SUCCESS);
      CHECK(cuMemAlloc(&d_stsc, stsc_b) == CUDA_SUCCESS);
      CHECK(cuMemAlloc(&d_path, 16u * sizeof(int32_t)) == CUDA_SUCCESS);
      int32_t h_path[5] = { 0, 2, 5, 9, 14 };
      CHECK(cuMemcpyHtoD(d_stk, h_stk, stk_b) == CUDA_SUCCESS);
      CHECK(cuMemcpyHtoD(d_stv, h_stv, stk_b) == CUDA_SUCCESS);
      CHECK(cuMemcpyHtoD(d_stsc, h_stsc, stsc_b) == CUDA_SUCCESS);
      CHECK(cuMemcpyHtoD(d_path, h_path, sizeof(h_path)) == CUDA_SUCCESS);

      InkMinskySpecCommit desc;
      memset(&desc, 0, sizeof(desc));
      desc.d_stage_k       = (const void*)(uintptr_t)d_stk;
      desc.d_stage_v       = (const void*)(uintptr_t)d_stv;
      desc.d_stage_sconv   = (const void*)(uintptr_t)d_stsc;
      desc.tree_cap        = TCAP;
      desc.stage_kv_is_f32 = 1;
      desc.src_is_device   = 1;
      desc.pop_frame       = 1;

      const int CITERS = memcheck_mode ? 5 : 50;
      double commit_gpu_us[50];
      for (int ci = 0; ci < CITERS; ci++) {
        CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
        CHECK(cuEventRecord(ev0, pool.cu_stream) == CUDA_SUCCESS);
        CHECK(ink_minsky_commit_spec(&pool, s0, 5, (const void*)(uintptr_t)d_path, &desc) == INK_MK_OK);
        CHECK(cuEventRecord(ev1, pool.cu_stream) == CUDA_SUCCESS);
        CHECK(cuEventSynchronize(ev1) == CUDA_SUCCESS);
        float ms = 0.0f;
        CHECK(cuEventElapsedTime(&ms, ev0, ev1) == CUDA_SUCCESS);
        commit_gpu_us[ci] = (double)ms * 1000.0;

        if (ci == CITERS - 1) {
          /* Verify committed 5 tokens bit-exact against CPU F32->F16 + ShortConv4 ref! */
          uint16_t* ck = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * 5u * INK_MK_KV_DIM, 2u);
          uint16_t* cv = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * 5u * INK_MK_KV_DIM, 2u);
          CHECK(ink_minsky_read_kv(&pool, s0, BASE_POS, 5, ck, cv, 0) == INK_MK_OK);
          int ok_kv = 1;
          for (int v = 0; v < INK_MK_N_VISITS && ok_kv; v++) {
            for (int k = 0; k < 5 && ok_kv; k++) {
              int32_t nd = h_path[k];
              for (int d = 0; d < INK_MK_KV_DIM; d++) {
                size_t si = ((size_t)v * TCAP + (size_t)nd) * INK_MK_KV_DIM + (size_t)d;
                size_t di = ((size_t)v * 5u + (size_t)k) * INK_MK_KV_DIM + (size_t)d;
                if (ck[di] != ink_mk_f32_to_f16_cpu(h_stk[si]) ||
                    cv[di] != ink_mk_f32_to_f16_cpu(h_stv[si])) {
                  ok_kv = 0;
                  break;
                }
              }
            }
          }
          CHECK(ok_kv);
          uint64_t sc_cur = 0u;
          CHECK(ink_minsky_get_slot_sconv_ptr(&pool, s0, &sc_cur) == INK_MK_OK);
          CHECK(cuMemcpyDtoH(h_sconv_chk, (CUdeviceptr)sc_cur, INK_MK_SCONV_TOTAL_BYTES) == CUDA_SUCCESS);
          int ok_sc = 1;
          static const int cho[4] = { 0, 1024, 2048, 4352 };
          static const int cln[4] = { 1024, 1024, 2304, 2304 };
          static const int32_t last3[3] = { 5, 9, 14 };
          for (int v = 0; v < INK_MK_N_VISITS && ok_sc; v++) {
            for (int strm = 0; strm < 4 && ok_sc; strm++) {
              const float* hist = h_sconv_chk + (size_t)v * INK_MK_SCONV_VISIT_ELEMS + (size_t)cho[strm] * 3u;
              for (int lg = 0; lg < 3 && ok_sc; lg++) {
                const float* want = h_stsc + ((size_t)v * TCAP + (size_t)last3[lg]) * INK_MK_SCONV_CHANNELS + cho[strm];
                if (memcmp(hist + lg * cln[strm], want, (size_t)cln[strm] * sizeof(float)) != 0) ok_sc = 0;
              }
            }
          }
          CHECK(ok_sc);
          free(ck); free(cv);
        }
        /* Rewind back to BASE_POS for next timed iteration */
        CHECK(ink_minsky_rewind_to_pos(&pool, s0, BASE_POS) == INK_MK_OK);
      }
      qsort(commit_gpu_us, (size_t)CITERS, sizeof(double), cmp_double_asc);

      /* Also measure Mode A Zero-Copy Direct-Paged Commit (spec tokens already in CoW pages!) */
      double zc_commit_gpu_us[50];
      for (int ci = 0; ci < CITERS; ci++) {
        CHECK(ink_minsky_push_frame(&pool, s0, NULL) == INK_MK_OK);
        CHECK(ink_minsky_write_kv(&pool, s0, BASE_POS, SPEC_M, (const void*)(uintptr_t)d_spec_k,
                                  (const void*)(uintptr_t)d_spec_v, 1) == INK_MK_OK);
        CHECK(cuEventRecord(ev0, pool.cu_stream) == CUDA_SUCCESS);
        CHECK(ink_minsky_commit_spec(&pool, s0, 5, NULL, NULL) == INK_MK_OK);
        CHECK(cuEventRecord(ev1, pool.cu_stream) == CUDA_SUCCESS);
        CHECK(cuEventSynchronize(ev1) == CUDA_SUCCESS);
        float ms = 0.0f;
        CHECK(cuEventElapsedTime(&ms, ev0, ev1) == CUDA_SUCCESS);
        zc_commit_gpu_us[ci] = (double)ms * 1000.0;
        CHECK(ink_minsky_rewind_to_pos(&pool, s0, BASE_POS) == INK_MK_OK);
      }
      qsort(zc_commit_gpu_us, (size_t)CITERS, sizeof(double), cmp_double_asc);
      printf("  [GPU-2] Speculative Commit (n_acc=5, 48 visits, bit-exact=PASS):\n"
             "          Direct-Paged Zero-Copy Commit GPU-event median=%.2f us (min=%.2f us)\n"
             "          1-Kernel Fused Tree-16 KV+ShortConv4 GPU-event median=%.2f us (min=%.2f us, p95=%.2f us)\n",
             zc_commit_gpu_us[CITERS / 2], zc_commit_gpu_us[0],
             commit_gpu_us[CITERS / 2], commit_gpu_us[0], commit_gpu_us[(CITERS * 95) / 100]);

      (void)cuMemFree(d_stk); (void)cuMemFree(d_stv); (void)cuMemFree(d_stsc); (void)cuMemFree(d_path);
      free(h_stk); free(h_stv); free(h_stsc);
    }

    (void)cuEventDestroy(ev0);
    (void)cuEventDestroy(ev1);
    (void)cuMemFree(d_spec_k);
    (void)cuMemFree(d_spec_v);
    free(h_base_k); free(h_base_v); free(h_chk_k); free(h_chk_v);
    free(h_spec_k); free(h_spec_v); free(h_sconv_gold); free(h_sconv_chk);
    ink_minsky_pool_free(&pool);
  }

  /* ---- GPU Test C: 64 Concurrent Warm Inkling Slots Sharing 2,048-Token Prompt ---- */
  {
    const int N_SLOTS = memcheck_mode ? 8 : 64;
    const int32_t PROMPT_LEN = memcheck_mode ? 256 : 2048;
    const int32_t PARTIAL_TAIL = 7; /* 2048 + 7 = 2055 -> exercises true CoW tail split! */
    const int32_t TOTAL_SHARED = PROMPT_LEN + PARTIAL_TAIL;

    InkMinskyPool pool;
    InkMinskyConfig cfg;
    ink_minsky_config_defaults(&cfg);
    cfg.max_slots          = N_SLOTS;
    cfg.max_ctx            = 4096;
    cfg.swa_win            = INK_MK_SWA_WIN;
    cfg.kv_dtype           = INK_MK_KV_F16;
    cfg.slab_pages         = 512u;
    cfg.initial_pages      = 4608u; /* 288 MiB -> fits 2055-tok prompt + tail splits with zero growth */
    cfg.max_pool_pages     = 16384u;
    cfg.initial_sconv_bufs = 4u;
    cfg.max_sconv_bufs     = 64u;
    cfg.use_cuda           = 1;
    CHECK(ink_minsky_pool_init(&pool, &cfg) == INK_MK_OK);

    int slots[64];
    slots[0] = -1;
    CHECK(ink_minsky_alloc_slot(&pool, &slots[0]) == INK_MK_OK);

    /* Prefill Slot 0 with TOTAL_SHARED tokens in 128-token chunks */
    const int32_t CH = 128;
    size_t ch_elems = (size_t)INK_MK_N_VISITS * (size_t)CH * (size_t)INK_MK_KV_DIM;
    uint16_t* h_wk = (uint16_t*)xmalloc(ch_elems * 2u);
    uint16_t* h_wv = (uint16_t*)xmalloc(ch_elems * 2u);
    for (int32_t p = 0; p < TOTAL_SHARED; ) {
      int32_t n = (TOTAL_SHARED - p < CH) ? (TOTAL_SHARED - p) : CH;
      fill_kv_batch_u16(h_wk, h_wv, p, n, 0x5A5Au);
      CHECK(ink_minsky_write_kv(&pool, slots[0], p, n, h_wk, h_wv, 0) == INK_MK_OK);
      p += n;
    }
    float* h_sc0 = (float*)xmalloc(INK_MK_SCONV_TOTAL_BYTES);
    float* h_sc_chk = (float*)xcalloc(1u, INK_MK_SCONV_TOTAL_BYTES);
    fill_sconv_host(h_sc0, 0x7777u);
    uint64_t sc0_ptr = 0u;
    CHECK(ink_minsky_get_slot_sconv_ptr(&pool, slots[0], &sc0_ptr) == INK_MK_OK);
    CHECK(cuMemcpyHtoDAsync((CUdeviceptr)sc0_ptr, h_sc0, INK_MK_SCONV_TOTAL_BYTES, pool.cu_stream) == CUDA_SUCCESS);
    CHECK(ink_minsky_sync(&pool) == INK_MK_OK);

    uint32_t pages_single = pool.live_pages;

    /* Fork N_SLOTS - 1 warm children from Slot 0 -> 0 B KV copied! */
    uint64_t tf0 = ink_mk_now_ns();
    for (int i = 1; i < N_SLOTS; i++) {
      slots[i] = -1;
      CHECK(ink_minsky_fork_slot(&pool, slots[0], &slots[i]) == INK_MK_OK);
    }
    CHECK(ink_minsky_sync(&pool) == INK_MK_OK);
    uint64_t tf1 = ink_mk_now_ns();
    double synced_fork_us = (double)(tf1 - tf0) * 1e-3 / (double)(N_SLOTS - 1);

    InkMinskyStats st_fork;
    ink_minsky_get_stats(&pool, &st_fork);
    CHECK(pool.live_pages == pages_single);
    CHECK(st_fork.active_slots == (uint32_t)N_SLOTS);
    CHECK(st_fork.cow_shared_pages == pages_single);
    CHECK(st_fork.live_sconv_bufs == 1u);
    if (!memcheck_mode) {
      CHECK(st_fork.cow_savings_pct > 90.0);
    }

    /* Mutate Slot A (slots[1]): write 16 new tokens at TOTAL_SHARED (CoW-splits tail page!) + poison ShortConv4 */
    const int32_t MUT_N = 16;
    fill_kv_batch_u16(h_wk, h_wv, TOTAL_SHARED, MUT_N, 0xD00Du);
    CHECK(ink_minsky_write_kv(&pool, slots[1], TOTAL_SHARED, MUT_N, h_wk, h_wv, 0) == INK_MK_OK);
    uint64_t sc_a_ptr = 0u;
    CHECK(ink_minsky_get_slot_sconv_ptr(&pool, slots[1], &sc_a_ptr) == INK_MK_OK && sc_a_ptr != sc0_ptr);
    CHECK(cuMemsetD8Async((CUdeviceptr)sc_a_ptr, 0xEE, INK_MK_SCONV_TOTAL_BYTES, pool.cu_stream) == CUDA_SUCCESS);
    CHECK(ink_minsky_sync(&pool) == INK_MK_OK);

    /* Read back Slot A's tail window (last 32 tokens: 16 shared-prefix + 16 mutated!) */
    uint16_t* h_rk = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * 32u * INK_MK_KV_DIM, 2u);
    uint16_t* h_rv = (uint16_t*)xcalloc((size_t)INK_MK_N_VISITS * 32u * INK_MK_KV_DIM, 2u);
    CHECK(ink_minsky_read_kv(&pool, slots[1], TOTAL_SHARED - 16, 16, h_rk, h_rv, 0) == INK_MK_OK);
    CHECK(verify_kv_batch_u16(h_rk, h_rv, TOTAL_SHARED - 16, 16, 0x5A5Au));
    CHECK(ink_minsky_read_kv(&pool, slots[1], TOTAL_SHARED, MUT_N, h_rk, h_rv, 0) == INK_MK_OK);
    CHECK(verify_kv_batch_u16(h_rk, h_rv, TOTAL_SHARED, MUT_N, 0xD00Du));

    /* Verify Slot B (slots[2]) & last sibling (slots[N_SLOTS - 1]) have ZERO contamination! */
    int sib_clean = 1;
    int check_sibs[2] = { slots[2], slots[N_SLOTS - 1] };
    for (int k = 0; k < 2; k++) {
      CHECK(ink_minsky_read_kv(&pool, check_sibs[k], TOTAL_SHARED - 32, 32, h_rk, h_rv, 0) == INK_MK_OK);
      if (!verify_kv_batch_u16(h_rk, h_rv, TOTAL_SHARED - 32, 32, 0x5A5Au)) sib_clean = 0;
      uint64_t sc_b_ptr = 0u;
      CHECK(ink_minsky_get_slot_sconv_ptr(&pool, check_sibs[k], &sc_b_ptr) == INK_MK_OK && sc_b_ptr == sc0_ptr);
      CHECK(cuMemcpyDtoH(h_sc_chk, (CUdeviceptr)sc_b_ptr, INK_MK_SCONV_TOTAL_BYTES) == CUDA_SUCCESS);
      if (memcmp(h_sc_chk, h_sc0, INK_MK_SCONV_TOTAL_BYTES) != 0) sib_clean = 0;
    }
    CHECK(sib_clean);

    InkMinskyStats st_after;
    ink_minsky_get_stats(&pool, &st_after);
    printf("  [GPU-3] %d Concurrent Warm Slots (%d-tok prompt + %d tail, CoW Prefix Sharing):\n"
           "          fork avg=%.2f us (async=%.2f us) | phys_kv=%.2f MiB vs virt_kv=%.2f MiB\n"
           "          VRAM used=%.2f MiB | CoW savings=%.2f%% | shared_pages=%u | sib_clean=%d\n",
           N_SLOTS, PROMPT_LEN, PARTIAL_TAIL, synced_fork_us, st_after.avg_fork_us,
           (double)st_after.kv_live_bytes / (1024.0 * 1024.0),
           (double)st_after.kv_virtual_bytes / (1024.0 * 1024.0),
           (double)st_after.vram_used_bytes / (1024.0 * 1024.0),
           st_after.cow_savings_pct, st_after.cow_shared_pages, sib_clean);
    if (!memcheck_mode) {
      CHECK(st_after.cow_savings_pct > 90.0);
    }

    CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);
    for (int i = 0; i < N_SLOTS; i++) CHECK(ink_minsky_destroy_slot(&pool, slots[i]) == INK_MK_OK);
    CHECK(pool.live_pages == 0u && pool.live_sconv_bufs == 0u && pool.cow_shared_pages == 0u);
    CHECK(ink_minsky_verify_invariants(&pool) == INK_MK_OK);

    free(h_wk); free(h_wv); free(h_rk); free(h_rv); free(h_sc0); free(h_sc_chk);
    ink_minsky_pool_free(&pool);
  }
}
#endif

int main(int argc, char** argv) {
  int memcheck_mode = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--memcheck") == 0 || strcmp(argv[i], "--memcheck-smoke") == 0) {
      memcheck_mode = 1;
    }
  }

  if (!memcheck_mode) {
    test_cpu_geometry_and_guards();
    test_cpu_swa_eviction_and_rewind();
    test_cpu_cow_fork_and_isolation();
    test_cpu_swa_wrap_rollback_and_spec_commit();
    test_cpu_f32_and_fuzz();
  }

#if INK_MINSKY_HAVE_CUDA
  test_gpu_rtx3090_suite(memcheck_mode);
#endif

  printf("test_inkling_minsky: %d/%d checks PASS (%d fails)\n",
         g_checks - g_fails, g_checks, g_fails);
  return (g_fails == 0) ? 0 : 1;
}
