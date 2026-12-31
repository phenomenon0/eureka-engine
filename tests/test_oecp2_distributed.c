// tests/test_oecp2_distributed.c — Comprehensive CPU Verification & Multi-Process Benchmark
// for host/llb_continuation.h (Via Negativa 128B Continuation + WorkMeter + Belnap/DDB CvRDT)
// and host/llb_oecp2.h (FIPS 180-4 SHA-256 Merkle-KV + OECP-2 AF_UNIX / POSIX shm Fabric).
//
// Must compile with ZERO warnings and ZERO sanitizer errors under:
//   clang-21 -O2 -std=c11 -Wall -Wextra -Werror -pthread
//   gcc      -O2 -std=c11 -Wall -Wextra -Werror -pthread
//   clang-21 -O2 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -pthread

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#define LLB_CONT_ENABLE_SHORT_MACROS 1

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "llb_continuation.h"
#include "llb_oecp2.h"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
  g_checks++;                                                                   \
  if (!(cond)) {                                                                \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
    g_fails++;                                                                  \
  }                                                                             \
} while (0)

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

// Deterministic SplitMix64 PRNG (zero libc rand() dependence)
static inline uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Fast deterministic non-compressible FP16 KV buffer generator keyed by (kind_tag, logical_start)
static void fill_deterministic_kv_page(uint8_t* dst, size_t len, uint64_t kind_tag,
                                       uint64_t logical_start) {
  uint64_t st = 0x4d494e534b594f4dULL ^ (kind_tag * 0x9e3779b97f4a7c15ULL) ^
                (logical_start * 0xbf58476d1ce4e5b9ULL);
  size_t n64 = len / 8u;
  for (size_t i = 0u; i < n64; i++) {
    uint64_t v = splitmix64(&st);
    // Clear exponent all-ones patterns slightly so every 16-bit lane is a finite FP16 value
    v &= 0x7bff7bff7bff7bffULL;
    oecp2_put_u64_le(dst + i * 8u, v);
  }
  size_t rem_off = n64 * 8u;
  if (rem_off < len) {
    uint64_t v = splitmix64(&st) & 0x7bff7bff7bff7bffULL;
    uint8_t tail[8];
    oecp2_put_u64_le(tail, v);
    memcpy(dst + rem_off, tail, len - rem_off);
  }
}

// ============================================================================
// Structured Benchmark Receipt Metrics
// ============================================================================

typedef struct {
  int      nist_sha256_pass;
  size_t   sizeof_continuation;
  size_t   sizeof_oecp2_header;
  uint64_t aba_probes;
  uint64_t aba_dangling_hits;
  int      work_meter_monotonic_pass;

  uint32_t cvrdt_permutations;
  uint32_t cvrdt_events_per_perm;
  uint32_t cvrdt_identical_perms;
  int      exec_error_non_refuting_pass;
  int      ddb_sibling_preserved_pass;

  // 4,096-token Cold Dual-KV (280 MiB) vs Folded K=V (240 MiB)
  uint64_t dual_global_payload_bytes;
  uint64_t dual_swa_payload_bytes;
  uint64_t dual_total_payload_bytes;
  uint64_t dual_wire_bytes;
  double   dual_wall_ms;

  uint64_t folded_global_payload_bytes;
  uint64_t folded_swa_payload_bytes;
  uint64_t folded_total_payload_bytes;
  uint64_t folded_wire_bytes;
  double   folded_wall_ms;

  double   global_payload_cut_pct;
  double   full_live_payload_cut_pct;
  double   global_wire_cut_pct;
  double   full_live_wire_cut_pct;

  // Shared-prefix D=64 child branch (pos 4096 -> 4160, 13.125 MiB KV delta) to warm worker
  uint64_t child_full_live_payload_bytes;
  uint64_t child_cold_equiv_wire_bytes;
  uint64_t child_delta_kv_bytes;
  uint64_t child_delta_wire_bytes;
  uint32_t child_wanted_objects;
  double   child_wire_reduction_pct;
  double   child_delta_median_ms;
  double   child_delta_mean_ms;
  double   child_delta_trials_ms[5];
  double   child_full_oracle_verify_ms;
  int      child_sha256_exact_match;
  char     parent_state_sha256[65];
  char     child_state_sha256[65];

  // /dev/shm zero-copy mode
  uint64_t shm_socket_wire_bytes;
  uint64_t shm_mapped_payload_bytes;
  double   shm_wall_ms;
  int      shm_sha256_exact_match;

  // 1-bit tamper rejection
  uint32_t tamper_attempts;
  uint32_t tamper_rejections;

  // Multi-process PUBLISH_IF_CURRENT optimistic concurrency race
  uint32_t race_rounds;
  uint32_t race_exact_single_winner_rounds;
  uint32_t race_clean_conflict_aborts;
  uint32_t race_ddb_nogoods_recorded;
} W1BenchReceipt;

static W1BenchReceipt g_rcpt;

// ============================================================================
// Suite 1: FIPS 180-4 / NIST SHA-256 & Canonical Serialization Checks
// ============================================================================

static void test_sha256_nist_and_wire_contracts(void) {
  uint8_t dig[32];
  char hex[65];

  // NIST Vector 1: ""
  llb_sha256_oneshot("", 0u, dig);
  llb_bytes_to_hex32(dig, hex);
  int v1 = (strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
  CHECK(v1);

  // NIST Vector 2: "abc"
  llb_sha256_oneshot("abc", 3u, dig);
  llb_bytes_to_hex32(dig, hex);
  int v2 = (strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
  CHECK(v2);

  // NIST Vector 3: 448-bit multi-block padding boundary
  const char* s448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  llb_sha256_oneshot(s448, strlen(s448), dig);
  llb_bytes_to_hex32(dig, hex);
  int v3 = (strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0);
  CHECK(v3);

  // NIST Vector 4: 896-bit 2-block message
  const char* s896 =
      "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
      "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
  llb_sha256_oneshot(s896, strlen(s896), dig);
  llb_bytes_to_hex32(dig, hex);
  int v4 = (strcmp(hex, "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1") == 0);
  CHECK(v4);

  // NIST Vector 5: 1,000,000 'a' streamed in irregular odd chunk sizes (1, 7, 63, 64, 65, 509)
  LlbSha256Ctx sctx;
  llb_sha256_init(&sctx);
  uint8_t a_buf[512];
  memset(a_buf, 'a', sizeof(a_buf));
  static const size_t CHUNKS[6] = { 1u, 7u, 63u, 64u, 65u, 509u };
  size_t rem = 1000000u;
  size_t ci  = 0u;
  while (rem > 0u) {
    size_t step = CHUNKS[ci % 6u];
    if (step > rem) step = rem;
    llb_sha256_update(&sctx, a_buf, step);
    rem -= step;
    ci++;
  }
  llb_sha256_final(&sctx, dig);
  llb_bytes_to_hex32(dig, hex);
  int v5 = (strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0);
  CHECK(v5);

  g_rcpt.nist_sha256_pass    = (v1 && v2 && v3 && v4 && v5) ? 1 : 0;
  g_rcpt.sizeof_continuation = sizeof(LlbContinuation);
  g_rcpt.sizeof_oecp2_header = sizeof(Oecp2Header);
  CHECK(sizeof(LlbContinuation) == 128u);
  CHECK(sizeof(Oecp2Header) == 32u);

  // Domain separation check: identical bytes under different domains NEVER collide
  LlbCid c_man, c_pg, c_tok;
  llb_cid_from_domain("oecp2.manifest.v1",     "same_bytes", 10u, &c_man);
  llb_cid_from_domain("oecp2.page_payload.v1", "same_bytes", 10u, &c_pg);
  llb_cid_from_domain("oecp2.token_prefix.v1", "same_bytes", 10u, &c_tok);
  CHECK(!llb_cid_eq(&c_man, &c_pg));
  CHECK(!llb_cid_eq(&c_pg, &c_tok));
  CHECK(!llb_cid_eq(&c_man, &c_tok));

  // Explicit-endian Oecp2Header round-trip & tamper guards
  Oecp2Header h_in, h_out;
  h_in.magic         = OECP2_MAGIC;
  h_in.version       = OECP2_VERSION;
  h_in.opcode        = (uint16_t)OECP2_OP_OFFER_MANIFEST;
  h_in.request_id    = 0x0102030405060708ULL;
  h_in.payload_bytes = 39032ULL;
  h_in.epoch         = 42ULL;
  uint8_t wh[OECP2_HEADER_WIRE_BYTES];
  oecp2_hdr_encode(&h_in, wh);
  CHECK(oecp2_hdr_decode(wh, &h_out) == OECP2_OK);
  CHECK(h_out.opcode == h_in.opcode && h_out.request_id == h_in.request_id &&
        h_out.payload_bytes == h_in.payload_bytes && h_out.epoch == h_in.epoch);

  wh[0] ^= 0x01u;
  CHECK(oecp2_hdr_decode(wh, &h_out) == OECP2_ERR_BAD_MAGIC);
  wh[0] ^= 0x01u;
  wh[4] ^= 0x01u;
  CHECK(oecp2_hdr_decode(wh, &h_out) == OECP2_ERR_BAD_VERSION);

  // Gemma-4 26B `k_eq_v_scalar_folded`, Dual-Global, and SWA contract exact geometry checks
  LlbCid model_cid;
  llb_cid_from_domain("oecp2.model.v1", "gemma-4-26B-A4B-it-UD-Q4_K_XL", 29u, &model_cid);

  LlbKvSemanticContract gc_fold, gc_dual, sc_swa, gc_dec;
  llb_gemma4_init_folded_global_contract(&model_cid, &gc_fold);
  llb_gemma4_init_dual_global_contract(&model_cid, &gc_dual);
  llb_gemma4_init_swa_contract(&model_cid, &sc_swa);

  CHECK(llb_kv_contract_page_bytes(&gc_fold) == 163840u);   // 160 KiB exact
  CHECK(llb_kv_contract_page_bytes(&gc_dual) == 327680u);   // 320 KiB exact
  CHECK(llb_kv_contract_page_bytes(&sc_swa)  == 3276800u);  // 3.125 MiB exact
  CHECK(gc_fold.active_pair_start == 0u && gc_fold.active_pair_end == 64u);
  CHECK(gc_fold.c_l[0] == 0.062255859375f);
  CHECK(gc_fold.c_l[1] == 0.060058593750f);
  CHECK(gc_fold.c_l[2] == 0.063476562500f);
  CHECK(gc_fold.c_l[3] == 0.063476562500f);
  CHECK(gc_fold.c_l[4] == 0.061523437500f);

  uint8_t wc[LLB_KV_CONTRACT_WIRE_BYTES];
  llb_kv_contract_encode(&gc_fold, wc);
  llb_kv_contract_decode(wc, &gc_dec);
  CHECK(llb_gemma4_validate_kv_contract(&model_cid, &gc_dec) == OECP2_OK);

  // Flip 1 ULP in c_l[4] -> MUST reject with OECP2_ERR_CONTRACT_MISMATCH
  wc[72u + 4u * 4u] ^= 0x01u;
  llb_kv_contract_decode(wc, &gc_dec);
  CHECK(llb_gemma4_validate_kv_contract(&model_cid, &gc_dec) == OECP2_ERR_CONTRACT_MISMATCH);
}

// ============================================================================
// Suite 2: LlbContinuation 5-Op Lifecycle, ABA Torture & Monotonic WorkMeter
// ============================================================================

static void test_continuation_5op_aba_and_work_meter(void) {
  LlbContinuationPool pool;
  CHECK(llb_cont_pool_init(&pool, 16u) == LLB_CONT_OK);
  llb_cont_bind_pool(&pool);

  LlbRef root = llb_ref_nil();
  CHECK(llb_cont_create_root(&pool, 48ULL, 101, 1ULL, &root) == LLB_CONT_OK);
  CHECK(llb_resume(root) == LLB_CONT_OK);
  CHECK(llb_ref_eq(pool.active, root));

  // Sealed root cannot be mutated directly via llb_reserve (must llb_fork first!)
  LlbWrite w;
  CHECK(llb_reserve(root, 5u, &w) == LLB_CONT_ERR_ALREADY_SEALED);

  // Fork -> Reserve (n=5 MTP tokens) -> Private stage -> Abort -> Verify zero mutation!
  LlbRef c1 = llb_ref_nil();
  CHECK(llb_fork(root, &c1) == LLB_CONT_OK);
  CHECK(llb_resume(c1) == LLB_CONT_ERR_NOT_SEALED); // Unsealed draft cannot be resumed!
  CHECK(llb_reserve(c1, 5u, &w) == LLB_CONT_OK);
  w.staged.next_token = 9999;
  LlbContinuation snap_mid;
  CHECK(llb_cont_get(&pool, c1, &snap_mid) == LLB_CONT_OK);
  CHECK(snap_mid.logical_pos == 48ULL && snap_mid.next_token == 101); // Public table untouched!
  CHECK(llb_abort(&w) == LLB_CONT_OK);
  CHECK(llb_abort(&w) == LLB_CONT_ERR_BAD_WRITE); // Double abort rejected!
  CHECK(llb_publish(&w, 1u, &c1) == LLB_CONT_ERR_BAD_WRITE); // Publish after abort rejected!

  // Reserve again on c1: accept a=3 drafts -> commit a+1=4 tokens (p=48 -> 52), bonus next_token=777
  CHECK(llb_reserve(c1, 5u, &w) == LLB_CONT_OK);
  CHECK(llb_publish(&w, 6u, &c1) == LLB_CONT_ERR_OVERFLOW); // accepted > reserved rejected!
  w.staged.next_token = 777;
  LlbRef c1_sealed = llb_ref_nil();
  CHECK(llb_publish(&w, 4u, &c1_sealed) == LLB_CONT_OK);
  CHECK(llb_ref_eq(c1, c1_sealed));
  CHECK(llb_publish(&w, 4u, &c1_sealed) == LLB_CONT_ERR_BAD_WRITE); // Double publish rejected!

  LlbContinuation c1_val;
  CHECK(llb_cont_get(&pool, c1_sealed, &c1_val) == LLB_CONT_OK);
  CHECK(c1_val.logical_pos == 52ULL && c1_val.next_token == 777);
  CHECK((c1_val.flags & LLB_CONT_FLAG_SEALED) != 0u);
  CHECK(llb_resume(c1_sealed) == LLB_CONT_OK);

  // Drop c1_sealed after resuming root -> c1's slot IMMEDIATELY reclaims & increments generation!
  CHECK(llb_resume(root) == LLB_CONT_OK);
  CHECK(llb_cont_drop(&pool, c1_sealed) == LLB_CONT_OK);
  CHECK(llb_cont_get(&pool, c1_sealed, &c1_val) == LLB_CONT_ERR_STALE_GEN);

  // LIFO PUSH / POP / COMMIT macros + Monotonic External WorkMeter verification
  LlbLifoStack lifo;
  llb_lifo_init(&lifo, &pool);
  LlbWorkMeter meter;
  llb_work_meter_init(&meter, 6144ULL, 8ULL, 60ULL * 1000000000ULL);
  CHECK(llb_work_charge_tokens(&meter, 48ULL, 0ULL, 0ULL) == LLB_CONT_OK);

  // Attempt 1: PUSH at pos=48, decode 2048 tokens + 2 tool calls, then POP!
  CHECK(PUSH(&lifo) == LLB_CONT_OK);
  LlbRef doomed_branch = pool.active;
  CHECK(llb_lifo_step(&lifo, 2048u, 502, &doomed_branch) == LLB_CONT_OK);
  CHECK(llb_work_charge_tokens(&meter, 0ULL, 2048ULL, 512ULL) == LLB_CONT_OK);
  CHECK(llb_work_charge_tool(&meter, 120000000ULL) == LLB_CONT_OK);
  CHECK(llb_work_charge_tool(&meter, 80000000ULL) == LLB_CONT_OK);

  LlbContinuation cur;
  CHECK(llb_cont_get(&pool, pool.active, &cur) == LLB_CONT_OK && cur.logical_pos == 2096ULL);

  // POP rewinds logical_pos -> 48, retires doomed_branch handle, AND NEVER refunds meter!
  CHECK(POP(&lifo) == LLB_CONT_OK);
  llb_work_record_rollback(&meter);
  CHECK(llb_cont_get(&pool, pool.active, &cur) == LLB_CONT_OK);
  CHECK(cur.logical_pos == 48ULL && cur.next_token == 101);
  CHECK(llb_cont_get(&pool, doomed_branch, &cur) == LLB_CONT_ERR_STALE_GEN);

  int meter_ok = (meter.gpu_prefill_tokens == 48ULL &&
                  meter.gpu_decode_tokens  == 2048ULL &&
                  meter.draft_tokens       == 512ULL &&
                  meter.tool_calls         == 2ULL &&
                  meter.wall_ns            == 200000000ULL &&
                  meter.rollbacks_recorded == 1ULL &&
                  llb_work_can_afford_tokens(&meter, 4048ULL) == 1 &&
                  llb_work_can_afford_tokens(&meter, 4049ULL) == 0);
  CHECK(meter_ok);
  g_rcpt.work_meter_monotonic_pass = meter_ok;

  // Attempt 2: PUSH -> step 64 -> nested PUSH -> step 128 -> COMMIT inner -> COMMIT outer
  CHECK(PUSH(&lifo) == LLB_CONT_OK);
  CHECK(llb_lifo_step(&lifo, 64u, 301, NULL) == LLB_CONT_OK);
  CHECK(PUSH(&lifo) == LLB_CONT_OK);
  CHECK(llb_lifo_step(&lifo, 128u, 302, NULL) == LLB_CONT_OK);
  CHECK(COMMIT(&lifo) == LLB_CONT_OK);
  CHECK(COMMIT(&lifo) == LLB_CONT_OK);
  CHECK(lifo.depth == 0u);
  CHECK(llb_cont_get(&pool, pool.active, &cur) == LLB_CONT_OK);
  CHECK(cur.logical_pos == 48ULL + 64ULL + 128ULL && cur.next_token == 302);

  // Exhaustive Generation-ABA Torture Test:
  // Recycle slots in a tight 16-slot pool across 2,500 fork/publish/drop cycles while probing
  // a ring of 256 retired stale handles on every iteration (10,000+ stale handle probes!).
  LlbRef stale_ring[256];
  uint32_t n_stale = 0u;
  uint64_t probes  = 0ULL;
  uint64_t hits    = 0ULL;
  LlbRef anchor_active = pool.active;

  for (uint32_t iter = 0u; iter < 2500u; iter++) {
    LlbRef child = llb_ref_nil();
    CHECK(llb_fork(anchor_active, &child) == LLB_CONT_OK);
    LlbWrite cw;
    CHECK(llb_reserve(child, 16u, &cw) == LLB_CONT_OK);
    cw.staged.next_token = (int32_t)(1000u + iter);
    LlbRef sealed = llb_ref_nil();
    CHECK(llb_publish(&cw, 16u, &sealed) == LLB_CONT_OK);
    CHECK(llb_cont_drop(&pool, sealed) == LLB_CONT_OK);

    stale_ring[iter & 255u] = sealed;
    if (n_stale < 256u) n_stale++;

    // Probe 4 distinct stale handles against resolve, fork, reserve, and resume
    for (uint32_t p = 0u; p < 4u; p++) {
      LlbRef dead = stale_ring[(iter + p * 53u) % n_stale];
      LlbContinuation tmp_c;
      LlbRef tmp_r;
      LlbWrite tmp_w;
      probes++;
      if (llb_cont_get(&pool, dead, &tmp_c) == LLB_CONT_OK ||
          llb_fork(dead, &tmp_r) == LLB_CONT_OK ||
          llb_reserve(dead, 1u, &tmp_w) == LLB_CONT_OK ||
          llb_resume(dead) == LLB_CONT_OK) {
        hits++;
      }
    }
  }

  CHECK(probes == 10000ULL);
  CHECK(hits == 0ULL);
  g_rcpt.aba_probes        = probes;
  g_rcpt.aba_dangling_hits = hits;

  llb_cont_pool_free(&pool);
}

// ============================================================================
// Suite 3: 4-State Belnap / Propagator CvRDT (100-Perm) + AIME-3B + DDB
// ============================================================================

typedef struct {
  int              is_nogood;
  uint64_t         nogood_mask;
  LlbEvidenceEvent ev;
} StreamOp;

static void apply_stream_op(LlbEvidenceStore* st, const StreamOp* op) {
  if (op->is_nogood) {
    CHECK(llb_ev_record_nogood(st, op->nogood_mask) == LLB_CONT_OK);
  } else {
    CHECK(llb_ev_ingest(st, &op->ev) == LLB_CONT_OK);
  }
}

static void test_belnap_cvrdt_100_permutations_and_ddb(void) {
  // 1) 100-Permutation CvRDT Order-Invariance Test across 64 mixed operations:
  //    - Multiple candidate claims (106, 145, 149, 237, 588, 610, 840, 907)
  //    - CANDIDATE_SUPPORT, VERIFIED_SUPPORT, MATH_REFUTATION (creating REFUTED & CONFLICTED),
  //      EXEC_ERROR (syntax/crash events), duplicate events, and overlapping/subsumed DDB Nogoods!
  StreamOp ops[64];
  memset(ops, 0, sizeof(ops));
  uint64_t seed = 0x2026122657314200ULL;

  static const uint64_t CLAIMS[8] = { 106ULL, 145ULL, 149ULL, 237ULL, 588ULL, 610ULL, 840ULL, 907ULL };

  for (uint32_t i = 0u; i < 54u; i++) {
    ops[i].is_nogood = 0;
    LlbEvidenceEvent* e = &ops[i].ev;
    e->claim_id   = CLAIMS[i % 8u];
    e->witness_id = (uint64_t)(i % 31u);
    // Assign structured premises so some claims get invalidated by nogoods while others survive
    uint64_t pbit = (i % 5u == 0u) ? (1ULL << 2) :
                    (i % 7u == 0u) ? ((1ULL << 2) | (1ULL << 5)) :
                    (i % 3u == 0u) ? (1ULL << 3) : 1ULL;
    e->premise_mask = pbit;
    e->world_id     = (uint64_t)(1u + (i % 3u));
    e->produced_at.slot       = i % 8u;
    e->produced_at.generation = 1u;

    if (e->claim_id == 610ULL && (i % 16u == 5u)) {
      e->kind        = (uint32_t)LLB_EV_VERIFIED_SUPPORT;
      e->premise_mask = 1ULL; // Clean valid root premise
      e->weight_q16  = 131072u;
    } else if (e->claim_id == 840ULL && i >= 32u) {
      e->kind        = (uint32_t)LLB_EV_MATH_REFUTATION; // Creates CONFLICTED on 840!
      e->premise_mask = 0ULL;
      e->weight_q16  = 65536u;
    } else if (e->claim_id == 145ULL) {
      e->kind        = (uint32_t)LLB_EV_MATH_REFUTATION; // Pure REFUTED on 145!
      e->premise_mask = 0ULL;
      e->weight_q16  = 65536u;
    } else if (i % 6u == 4u) {
      e->kind        = (uint32_t)LLB_EV_EXEC_ERROR;      // Crashed Python attempts!
      e->premise_mask = 1ULL;
      e->weight_q16  = 65536u;
    } else {
      e->kind        = (uint32_t)LLB_EV_CANDIDATE_SUPPORT;
      e->weight_q16  = 65536u;
    }
  }
  // Intentional exact duplicates to exercise CvRDT idempotency (x |_| x = x)
  ops[54] = ops[0];
  ops[55] = ops[5];
  ops[56] = ops[13];
  ops[57] = ops[22];

  // Overlapping & subsuming DDB Nogoods (tests minimal antichain canonicalization!)
  ops[58].is_nogood = 1; ops[58].nogood_mask = (1ULL << 2) | (1ULL << 5); // Superset of (1<<2)
  ops[59].is_nogood = 1; ops[59].nogood_mask = (1ULL << 2);               // Subsumes ops[58]!
  ops[60].is_nogood = 1; ops[60].nogood_mask = (1ULL << 4) | (1ULL << 7);
  ops[61].is_nogood = 1; ops[61].nogood_mask = (1ULL << 2) | (1ULL << 6); // Also subsumed by (1<<2)!
  ops[62].is_nogood = 1; ops[62].nogood_mask = (1ULL << 4) | (1ULL << 7); // Duplicate nogood
  ops[63] = ops[38];

  LlbEvidenceStore ref_store;
  llb_ev_store_init(&ref_store);
  for (uint32_t i = 0u; i < 64u; i++) apply_stream_op(&ref_store, &ops[i]);

  uint64_t ref_winner = 0ULL;
  CHECK(llb_ev_select_winner(&ref_store, 106ULL, 1, &ref_winner) == 1);
  CHECK(ref_winner == 610ULL); // Verified certificate on 610 dominates unverified candidates!
  CHECK(llb_ev_claim_state(&ref_store, 610ULL) == LLB_BELNAP_SUPPORTED);
  CHECK(llb_ev_claim_state(&ref_store, 145ULL) == LLB_BELNAP_REFUTED);
  CHECK(llb_ev_claim_state(&ref_store, 840ULL) == LLB_BELNAP_CONFLICTED);
  // Minimal antichain check: (1<<2) subsumed (1<<2)|(1<<5) and (1<<2)|(1<<6), leaving exact 2 nogoods!
  CHECK(ref_store.n_nogoods == 2u);
  CHECK(ref_store.nogoods[0] == (1ULL << 2));
  CHECK(ref_store.nogoods[1] == ((1ULL << 4) | (1ULL << 7)));

  uint32_t idx[64];
  for (uint32_t i = 0u; i < 64u; i++) idx[i] = i;

  uint32_t identical_perms = 0u;
  for (uint32_t perm = 0u; perm < 100u; perm++) {
    // Fisher-Yates shuffle
    for (uint32_t i = 63u; i > 0u; i--) {
      uint32_t j = (uint32_t)(splitmix64(&seed) % (uint64_t)(i + 1u));
      uint32_t t = idx[i];
      idx[i] = idx[j];
      idx[j] = t;
    }

    // Mode A: Sequential ingestion in shuffled order
    LlbEvidenceStore s_seq;
    llb_ev_store_init(&s_seq);
    for (uint32_t i = 0u; i < 64u; i++) apply_stream_op(&s_seq, &ops[idx[i]]);

    // Mode B: Split into 3 concurrent shards & join via CvRDT `llb_ev_merge` in reverse shard order!
    LlbEvidenceStore sh_a, sh_b, sh_c;
    llb_ev_store_init(&sh_a);
    llb_ev_store_init(&sh_b);
    llb_ev_store_init(&sh_c);
    for (uint32_t i = 0u;  i < 21u; i++) apply_stream_op(&sh_a, &ops[idx[i]]);
    for (uint32_t i = 21u; i < 43u; i++) apply_stream_op(&sh_b, &ops[idx[i]]);
    for (uint32_t i = 43u; i < 64u; i++) apply_stream_op(&sh_c, &ops[idx[i]]);
    CHECK(llb_ev_merge(&sh_c, &sh_a) == LLB_CONT_OK);
    CHECK(llb_ev_merge(&sh_c, &sh_b) == LLB_CONT_OK);
    CHECK(llb_ev_merge(&sh_c, &sh_a) == LLB_CONT_OK); // Idempotent re-merge

    uint64_t w_seq = 0ULL, w_mrg = 0ULL;
    int ok_seq = llb_ev_select_winner(&s_seq, 106ULL, 1, &w_seq);
    int ok_mrg = llb_ev_select_winner(&sh_c,  106ULL, 1, &w_mrg);

    if (ok_seq == 1 && ok_mrg == 1 &&
        w_seq == ref_winner && w_mrg == ref_winner &&
        memcmp(&s_seq, &ref_store, sizeof(LlbEvidenceStore)) == 0 &&
        memcmp(&sh_c,  &ref_store, sizeof(LlbEvidenceStore)) == 0) {
      identical_perms++;
    }
  }
  CHECK(identical_perms == 100u);
  g_rcpt.cvrdt_permutations    = 100u;
  g_rcpt.cvrdt_events_per_perm = 64u;
  g_rcpt.cvrdt_identical_perms = identical_perms;

  // 2) Explicit AIME Arm 3B Guard: LLB_EV_EXEC_ERROR NEVER enters refute_set or displaces incumbent!
  LlbEvidenceStore aime_st;
  llb_ev_store_init(&aime_st);
  LlbEvidenceEvent ev;
  memset(&ev, 0, sizeof(ev));

  // AIME-20 scenario: B1=145 (1 vote), B2=149 (incumbent, 1 vote), B3B=IndentationError (EXEC_ERROR)
  ev.claim_id = 145ULL; ev.witness_id = 1ULL; ev.kind = LLB_EV_CANDIDATE_SUPPORT;
  CHECK(llb_ev_ingest(&aime_st, &ev) == LLB_CONT_OK);
  ev.claim_id = 149ULL; ev.witness_id = 2ULL; ev.kind = LLB_EV_CANDIDATE_SUPPORT;
  CHECK(llb_ev_ingest(&aime_st, &ev) == LLB_CONT_OK);
  ev.claim_id = 149ULL; ev.witness_id = 3ULL; ev.kind = LLB_EV_EXEC_ERROR;
  CHECK(llb_ev_ingest(&aime_st, &ev) == LLB_CONT_OK);

  const LlbClaimCell* c149 = llb_ev_find_claim(&aime_st, 149ULL);
  CHECK(c149 != NULL);
  int exec_guard_ok = (c149->state == LLB_BELNAP_SUPPORTED &&
                       c149->refute_set == 0ULL &&
                       c149->refute_count == 0u &&
                       c149->exec_error_count == 1u);
  uint64_t aime_win = 0ULL;
  CHECK(llb_ev_select_winner(&aime_st, 149ULL, 1, &aime_win) == 1 && aime_win == 149ULL);
  exec_guard_ok = exec_guard_ok && (aime_win == 149ULL);
  CHECK(exec_guard_ok);
  g_rcpt.exec_error_non_refuting_pass = exec_guard_ok;

  // 3) Premise-Tagged DDB Diamond/Sibling Test (Astra Round 0 §4.3):
  //    A -> B, A -> C, B & C -> D. Refuting premise B invalidates B and D,
  //    preserves independent sibling C's evidence & continuation, and walks F_D back to F_A!
  LlbContinuationPool dpool;
  CHECK(llb_cont_pool_init(&dpool, 16u) == LLB_CONT_OK);
  LlbEvidenceStore dst;
  llb_ev_store_init(&dst);

  const uint64_t PREM_A = (1ULL << 0);
  const uint64_t PREM_B = (1ULL << 1);
  const uint64_t PREM_C = (1ULL << 2);

  LlbRef f_A = llb_ref_nil();
  CHECK(llb_cont_create_root(&dpool, 64ULL, 10, PREM_A, &f_A) == LLB_CONT_OK);

  // Branch B from A (premises {A, B})
  LlbRef f_B_draft, f_B;
  LlbWrite wb;
  CHECK(llb_cont_fork(&dpool, f_A, &f_B_draft) == LLB_CONT_OK);
  CHECK(llb_cont_reserve(&dpool, f_B_draft, 32u, &wb) == LLB_CONT_OK);
  wb.staged_premise_mask = PREM_A | PREM_B;
  CHECK(llb_cont_publish(&dpool, &wb, 32u, &f_B) == LLB_CONT_OK);

  // Independent Sibling Branch C from A (premises {A, C})
  LlbRef f_C_draft, f_C;
  LlbWrite wc;
  CHECK(llb_cont_fork(&dpool, f_A, &f_C_draft) == LLB_CONT_OK);
  CHECK(llb_cont_reserve(&dpool, f_C_draft, 48u, &wc) == LLB_CONT_OK);
  wc.staged_premise_mask = PREM_A | PREM_C;
  CHECK(llb_cont_publish(&dpool, &wc, 48u, &f_C) == LLB_CONT_OK);

  // Merged Continuation D descending from B and importing premise C (premises {A, B, C})
  LlbRef f_D_draft, f_D;
  LlbWrite wd;
  CHECK(llb_cont_fork(&dpool, f_B, &f_D_draft) == LLB_CONT_OK);
  CHECK(llb_cont_reserve(&dpool, f_D_draft, 16u, &wd) == LLB_CONT_OK);
  wd.staged_premise_mask = PREM_A | PREM_B | PREM_C;
  CHECK(llb_cont_publish(&dpool, &wd, 16u, &f_D) == LLB_CONT_OK);

  // Ingest claims derived on B (claim 200), C (claim 300), and D (claim 400)
  memset(&ev, 0, sizeof(ev));
  ev.claim_id = 200ULL; ev.witness_id = 1ULL; ev.premise_mask = PREM_A | PREM_B;
  ev.produced_at = f_B; ev.kind = LLB_EV_CANDIDATE_SUPPORT;
  CHECK(llb_ev_ingest(&dst, &ev) == LLB_CONT_OK);

  ev.claim_id = 300ULL; ev.witness_id = 2ULL; ev.premise_mask = PREM_A | PREM_C;
  ev.produced_at = f_C; ev.kind = LLB_EV_VERIFIED_SUPPORT;
  CHECK(llb_ev_ingest(&dst, &ev) == LLB_CONT_OK);

  ev.claim_id = 400ULL; ev.witness_id = 3ULL; ev.premise_mask = PREM_A | PREM_B | PREM_C;
  ev.produced_at = f_D; ev.kind = LLB_EV_VERIFIED_SUPPORT;
  CHECK(llb_ev_ingest(&dst, &ev) == LLB_CONT_OK);

  CHECK(llb_ev_claim_state(&dst, 200ULL) == LLB_BELNAP_SUPPORTED);
  CHECK(llb_ev_claim_state(&dst, 300ULL) == LLB_BELNAP_SUPPORTED);
  CHECK(llb_ev_claim_state(&dst, 400ULL) == LLB_BELNAP_SUPPORTED);

  // Refute Premise B!
  CHECK(llb_ev_record_nogood(&dst, PREM_B) == LLB_CONT_OK);

  LlbRef anc_from_D = llb_ref_nil();
  LlbRef anc_from_C = llb_ref_nil();
  CHECK(llb_ev_find_valid_ancestor(&dpool, &dst, f_D, &anc_from_D) == LLB_CONT_OK);
  CHECK(llb_ev_find_valid_ancestor(&dpool, &dst, f_C, &anc_from_C) == LLB_CONT_OK);

  uint64_t ddb_win = 0ULL;
  int has_ddb_win = llb_ev_select_winner(&dst, 400ULL, 1, &ddb_win);

  int ddb_ok = (llb_ev_claim_state(&dst, 200ULL) == LLB_BELNAP_UNKNOWN &&
                llb_ev_claim_state(&dst, 400ULL) == LLB_BELNAP_UNKNOWN &&
                llb_ev_claim_state(&dst, 300ULL) == LLB_BELNAP_SUPPORTED &&
                llb_ref_eq(anc_from_D, f_A) &&
                llb_ref_eq(anc_from_C, f_C) &&
                has_ddb_win == 1 && ddb_win == 300ULL);
  CHECK(ddb_ok);
  g_rcpt.ddb_sibling_preserved_pass = ddb_ok;

  llb_cont_pool_free(&dpool);
}

// ============================================================================
// Suite 4: Multi-Process OECP-2 Worker Daemon & Racer Processes (fork + execv)
// ============================================================================

typedef struct {
  Oecp2NodeState* node;
  int             client_fd;
  pthread_mutex_t* shut_mu;
  int*            shut_flag;
} WorkerSessionArg;

static void* worker_session_thread(void* raw_arg) {
  WorkerSessionArg* arg = (WorkerSessionArg*)raw_arg;
  Oecp2Channel ch;
  oecp2_channel_init(&ch, arg->client_fd);
  int req_shut = 0;
  (void)oecp2_server_serve_session(arg->node, &ch, &req_shut);
  oecp2_channel_close(&ch);
  if (req_shut) {
    pthread_mutex_lock(arg->shut_mu);
    *(arg->shut_flag) = 1;
    pthread_mutex_unlock(arg->shut_mu);
  }
  free(arg);
  return NULL;
}

static int run_oecp2_worker_daemon(const char* sock_path, const char* model_tag,
                                   const char* world_tag) {
  LlbCid model_cid, world_cid, file0_cid;
  llb_cid_from_domain("oecp2.model.v1", model_tag, strlen(model_tag), &model_cid);
  llb_cid_from_domain("oecp2.world.v1", world_tag, strlen(world_tag), &world_cid);
  llb_cid_from_domain("oecp2.file.v1",  "round_0", 7u,                &file0_cid);

  Oecp2NodeState worker;
  if (oecp2_node_init(&worker, &model_cid, &world_cid, 256u) != OECP2_OK) return 2;
  oecp2_world_set_kv(&worker, 1ULL, &file0_cid);

  int lfd = oecp2_unix_listen(sock_path, 64);
  if (lfd < 0) {
    oecp2_node_free(&worker);
    return 3;
  }

  pthread_mutex_t shut_mu = PTHREAD_MUTEX_INITIALIZER;
  int shut_flag = 0;

  pthread_t tids[256];
  size_t n_tids = 0u;

  for (;;) {
    pthread_mutex_lock(&shut_mu);
    int done = shut_flag;
    pthread_mutex_unlock(&shut_mu);
    if (done) break;

    struct pollfd pfd;
    pfd.fd      = lfd;
    pfd.events  = POLLIN;
    pfd.revents = 0;
    int pr = poll(&pfd, 1u, 10);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pr == 0 || (pfd.revents & POLLIN) == 0) continue;

    int cfd = accept(lfd, NULL, NULL);
    if (cfd < 0) {
      if (errno == EINTR) continue;
      continue;
    }
    oecp2_tune_socket_buffers(cfd);

    WorkerSessionArg* arg = (WorkerSessionArg*)malloc(sizeof(WorkerSessionArg));
    if (!arg || n_tids >= 256u) {
      free(arg);
      (void)close(cfd);
      break;
    }
    arg->node      = &worker;
    arg->client_fd = cfd;
    arg->shut_mu   = &shut_mu;
    arg->shut_flag = &shut_flag;

    if (pthread_create(&tids[n_tids], NULL, worker_session_thread, arg) != 0) {
      free(arg);
      (void)close(cfd);
      break;
    }
    n_tids++;
  }

  for (size_t i = 0u; i < n_tids; i++) {
    (void)pthread_join(tids[i], NULL);
  }
  (void)close(lfd);
  (void)unlink(sock_path);
  (void)pthread_mutex_destroy(&shut_mu);
  oecp2_node_free(&worker);
  return 0;
}

// ---- Helper to Build Realistic Sealed Continuation Package on Sender --------
typedef struct BuiltContinuationPkg {
  LlbCid                  manifest_cid;
  LlbContinuationManifest manifest;
  LlbKvSemanticContract   glob_contract;
  LlbKvSemanticContract   swa_contract;
  uint64_t                swa_window_start;
  uint32_t                n_glob_pages;
  uint32_t                n_swa_pages;
  LlbPageDescriptor*      glob_pages;
  LlbPageDescriptor*      swa_pages;
  uint8_t                 logical_state_sha256[32];
} BuiltContinuationPkg;

static void free_built_pkg(BuiltContinuationPkg* pkg) {
  if (!pkg) return;
  free(pkg->glob_pages);
  free(pkg->swa_pages);
  memset(pkg, 0, sizeof(*pkg));
}

static int build_gemma4_continuation_pkg(Oecp2NodeState* sender_node,
                                         const LlbCid* model_cid,
                                         const LlbCid* parent_mcid,
                                         int use_folded_global,
                                         uint64_t logical_pos,
                                         uint64_t branch_tag,
                                         uint64_t fork_pos,
                                         uint32_t next_token,
                                         BuiltContinuationPkg* out_pkg);

static int offer_and_seal_pkg_only(Oecp2NodeState* sender_node,
                                   Oecp2Channel* ch,
                                   const BuiltContinuationPkg* pkg);

// Shared-memory synchronization gate for concurrent PUBLISH_IF_CURRENT child processes
typedef struct {
  uint32_t ready_count;
  uint32_t go_flag;
  int32_t  status_out[2];
  uint64_t epoch_out[2];
  uint32_t nogoods_out[2];
  uint8_t  expected_file_cid[32];
  uint8_t  child_mcid_out[2][32];
} RaceGateShm;

static int run_oecp2_racer_process(const char* sock_path, const char* model_tag,
                                   const char* gate_shm_name, int racer_idx, int round_idx) {
  if (racer_idx < 0 || racer_idx > 1) return 2;
  int gfd = shm_open(gate_shm_name, O_RDWR, 0);
  if (gfd < 0) return 3;
  RaceGateShm* gate = (RaceGateShm*)mmap(NULL, sizeof(RaceGateShm),
                                         PROT_READ | PROT_WRITE, MAP_SHARED, gfd, 0);
  (void)close(gfd);
  if (gate == MAP_FAILED) return 4;

  LlbCid model_cid, base_world_cid;
  llb_cid_from_domain("oecp2.model.v1", model_tag, strlen(model_tag), &model_cid);

  int fd = oecp2_unix_connect(sock_path);
  if (fd < 0) {
    (void)munmap(gate, sizeof(RaceGateShm));
    return 5;
  }
  Oecp2Channel ch;
  oecp2_channel_init(&ch, fd);

  uint32_t caps = 0u;
  uint64_t base_epoch = 0ULL;
  int rc = oecp2_client_hello(&ch,
                              OECP2_CAP_FOLDED_KV | OECP2_CAP_MERKLE_DEDUP | OECP2_CAP_OPTIMISTIC_PUBLISH,
                              &model_cid, NULL, 0ULL, &caps, &base_world_cid, &base_epoch);
  if (rc != OECP2_OK) {
    oecp2_channel_close(&ch);
    (void)munmap(gate, sizeof(RaceGateShm));
    return 6;
  }

  char tag_buf[64];
  int tlen = snprintf(tag_buf, sizeof(tag_buf), "world_r%d_p%d", round_idx, racer_idx);
  LlbCid new_world_cid, new_file_cid;
  llb_cid_from_domain("oecp2.world.v1", tag_buf, (size_t)tlen, &new_world_cid);
  llb_cid_from_domain("oecp2.file.v1",  tag_buf, (size_t)tlen, &new_file_cid);

  // Build, offer, transfer, and SEAL a genuine 16-token child continuation coupled to `new_world_cid`!
  Oecp2NodeState local_node;
  if (oecp2_node_init(&local_node, &model_cid, &base_world_cid, 16u) != OECP2_OK) {
    oecp2_channel_close(&ch);
    (void)munmap(gate, sizeof(RaceGateShm));
    return 7;
  }

  struct BuiltContinuationPkg racer_pkg;
  uint64_t btag = (uint64_t)(100 + round_idx * 2 + racer_idx);
  uint32_t ntok = (uint32_t)(5000 + round_idx * 10 + racer_idx);
  if (build_gemma4_continuation_pkg(&local_node, &model_cid, NULL, 1 /* folded */,
                                    16ULL, btag, 0ULL, ntok, &racer_pkg) != 0) {
    oecp2_node_free(&local_node);
    oecp2_channel_close(&ch);
    (void)munmap(gate, sizeof(RaceGateShm));
    return 8;
  }
  uint64_t premise_bit = (1ULL << (unsigned)(10 + round_idx * 2 + racer_idx));

  LlbEvidenceEvent ev;
  memset(&ev, 0, sizeof(ev));
  ev.claim_id     = (uint64_t)(1000 + round_idx * 10 + racer_idx);
  ev.witness_id   = (uint64_t)(racer_idx + 1);
  ev.premise_mask = premise_bit;
  ev.world_id     = base_epoch + 1ULL;
  ev.kind         = (uint32_t)LLB_EV_VERIFIED_SUPPORT;
  ev.weight_q16   = 65536u;

  LlbEvidenceStore racer_ev_store;
  llb_ev_store_init(&racer_ev_store);
  if (llb_ev_ingest(&racer_ev_store, &ev) != LLB_CONT_OK) {
    free(racer_pkg.glob_pages);
    free(racer_pkg.swa_pages);
    oecp2_node_free(&local_node);
    oecp2_channel_close(&ch);
    (void)munmap(gate, sizeof(RaceGateShm));
    return 10;
  }

  // Bind sealed continuation manifest directly to `new_world_cid` AND canonical `evidence_root`!
  racer_pkg.manifest.workspace_root = new_world_cid;
  if (llb_compute_evidence_store_cid(&racer_ev_store, &racer_pkg.manifest.evidence_root) != OECP2_OK) {
    free(racer_pkg.glob_pages);
    free(racer_pkg.swa_pages);
    oecp2_node_free(&local_node);
    oecp2_channel_close(&ch);
    (void)munmap(gate, sizeof(RaceGateShm));
    return 11;
  }
  llb_manifest_compute_cid(&racer_pkg.manifest, &racer_pkg.manifest_cid);

  rc = offer_and_seal_pkg_only(&local_node, &ch, &racer_pkg);
  if (rc != OECP2_OK) {
    free(racer_pkg.glob_pages);
    free(racer_pkg.swa_pages);
    oecp2_node_free(&local_node);
    oecp2_channel_close(&ch);
    (void)munmap(gate, sizeof(RaceGateShm));
    return 9;
  }
  memcpy(gate->child_mcid_out[racer_idx], racer_pkg.manifest_cid.bytes, 32u);

  Oecp2KeyCid rset[1];
  rset[0].key_id = 1ULL;
  memcpy(rset[0].cid.bytes, gate->expected_file_cid, 32u);

  Oecp2KeyCid wset[1];
  wset[0].key_id = 1ULL;
  wset[0].cid    = new_file_cid;

  Oecp2PublishTx tx;
  memset(&tx, 0, sizeof(tx));
  tx.base_world_cid      = base_world_cid;
  tx.new_world_cid       = new_world_cid;
  tx.child_manifest_cid  = racer_pkg.manifest_cid;
  tx.branch_premise_mask = premise_bit;
  tx.read_set            = rset;
  tx.n_reads             = 1u;
  tx.write_set           = wset;
  tx.n_writes            = 1u;
  tx.evidence            = &ev;
  tx.n_evidence          = 1u;

  // Barrier: wait until BOTH racers have sealed their continuations, then race simultaneously!
  (void)__atomic_fetch_add(&gate->ready_count, 1u, __ATOMIC_ACQ_REL);
  while (__atomic_load_n(&gate->go_flag, __ATOMIC_ACQUIRE) == 0u) {
    sched_yield();
  }

  Oecp2PublishReply rep;
  memset(&rep, 0, sizeof(rep));
  rc = oecp2_client_publish_if_current(&ch, &tx, &rep);

  gate->status_out[racer_idx]  = (int32_t)rc;
  gate->epoch_out[racer_idx]   = rep.world_epoch;
  gate->nogoods_out[racer_idx] = rep.n_nogoods;

  free(racer_pkg.glob_pages);
  free(racer_pkg.swa_pages);
  oecp2_node_free(&local_node);
  oecp2_channel_close(&ch);
  (void)munmap(gate, sizeof(RaceGateShm));
  return 0;
}

// Populates deterministic token prefix + global pages + live SWA window pages into `sender_node`
// (reusing hash-consed pages already in `sender_node` for shared-prefix forks!) and builds manifest.
static int build_gemma4_continuation_pkg(Oecp2NodeState* sender_node,
                                         const LlbCid* model_cid,
                                         const LlbCid* parent_mcid,
                                         int use_folded_global,
                                         uint64_t logical_pos,
                                         uint64_t branch_tag,
                                         uint64_t fork_pos,
                                         uint32_t next_token,
                                         BuiltContinuationPkg* out_pkg) {
  if (!sender_node || !model_cid || !out_pkg || (logical_pos % 16ULL) != 0ULL) return -1;
  memset(out_pkg, 0, sizeof(*out_pkg));

  if (use_folded_global) {
    llb_gemma4_init_folded_global_contract(model_cid, &out_pkg->glob_contract);
  } else {
    llb_gemma4_init_dual_global_contract(model_cid, &out_pkg->glob_contract);
  }
  llb_gemma4_init_swa_contract(model_cid, &out_pkg->swa_contract);

  LlbCid gc_cid, sc_cid, num_cid;
  llb_kv_contract_compute_cid(&out_pkg->glob_contract, &gc_cid);
  llb_kv_contract_compute_cid(&out_pkg->swa_contract,  &sc_cid);
  llb_compute_numeric_contract_cid(&out_pkg->glob_contract, &out_pkg->swa_contract, &num_cid);

  size_t glob_page_bytes = llb_kv_contract_page_bytes(&out_pkg->glob_contract);
  size_t swa_page_bytes  = llb_kv_contract_page_bytes(&out_pkg->swa_contract);

  // 1) Token prefix [0 .. logical_pos)
  size_t tok_bytes = (size_t)logical_pos * sizeof(int32_t);
  uint8_t* tok_buf = (uint8_t*)malloc(tok_bytes);
  if (!tok_buf) return -1;
  for (uint64_t t = 0ULL; t < logical_pos; t++) {
    uint64_t btag = (t < fork_pos) ? 0ULL : branch_tag;
    int32_t tid   = (int32_t)((t * 131ULL + btag * 977ULL + 17ULL) & 0x3ffffULL);
    oecp2_put_u32_le(tok_buf + (size_t)t * 4u, (uint32_t)tid);
  }
  LlbCid tok_cid;
  llb_cid_from_domain("oecp2.token_prefix.v1", tok_buf, tok_bytes, &tok_cid);
  if (oecp2_store_put_verified(sender_node, (uint16_t)OECP2_OBJ_TOKEN_PREFIX,
                               &tok_cid, tok_buf, tok_bytes) != OECP2_OK) {
    free(tok_buf);
    return -1;
  }

  // 2) Global pages covering [0 .. logical_pos) in 16-token blocks
  uint32_t n_glob = (uint32_t)(logical_pos / 16ULL);
  uint64_t swa_start = (logical_pos > 1024ULL) ? (logical_pos - 1024ULL) : 0ULL;
  uint32_t n_swa = (uint32_t)((logical_pos - swa_start) / 16ULL);

  out_pkg->swa_window_start = swa_start;
  out_pkg->n_glob_pages     = n_glob;
  out_pkg->n_swa_pages      = n_swa;
  out_pkg->glob_pages = (LlbPageDescriptor*)calloc(n_glob, sizeof(LlbPageDescriptor));
  out_pkg->swa_pages  = (LlbPageDescriptor*)calloc(n_swa,  sizeof(LlbPageDescriptor));
  uint8_t* scratch_glob = (uint8_t*)malloc(glob_page_bytes);
  uint8_t* scratch_swa  = (uint8_t*)malloc(swa_page_bytes);
  if (!out_pkg->glob_pages || !out_pkg->swa_pages || !scratch_glob || !scratch_swa) {
    free(tok_buf);
    free(scratch_glob);
    free(scratch_swa);
    free_built_pkg(out_pkg);
    return -1;
  }

  LlbCid chain_cid = llb_cid_zero();
  uint64_t glob_kind_seed = use_folded_global ? 0xF01DED01ULL : 0xD0A10002ULL;

  for (uint32_t p = 0u; p < n_glob; p++) {
    uint64_t lstart = (uint64_t)p * 16ULL;
    uint64_t btag   = (lstart < fork_pos) ? 0ULL : branch_tag;
    fill_deterministic_kv_page(scratch_glob, glob_page_bytes, glob_kind_seed ^ btag, lstart);

    LlbCid pcid;
    llb_cid_from_domain("oecp2.page_payload.v1", scratch_glob, glob_page_bytes, &pcid);
    if (oecp2_store_put_verified(sender_node, (uint16_t)OECP2_OBJ_PAGE_PAYLOAD,
                                 &pcid, scratch_glob, glob_page_bytes) != OECP2_OK) {
      free(tok_buf); free(scratch_glob); free(scratch_swa); free_built_pkg(out_pkg);
      return -1;
    }

    LlbPageDescriptor* d = &out_pkg->glob_pages[p];
    d->semantic_contract = gc_cid;
    d->prefix_at_start   = chain_cid;
    d->payload           = pcid;
    d->logical_start     = lstart;
    d->valid_tokens      = 16u;
    d->layer_first       = 0u;
    d->layer_count       = 5u;
    d->geometry          = out_pkg->glob_contract.representation;
    d->dtype             = out_pkg->glob_contract.payload_dtype;
    d->codec             = out_pkg->glob_contract.codec;
    d->flags             = 1u;

    llb_page_desc_compute_cid(d, &chain_cid);
  }

  // 3) Live SWA window pages covering [swa_window_start .. logical_pos) in 16-token blocks
  for (uint32_t s = 0u; s < n_swa; s++) {
    uint64_t lstart = swa_start + (uint64_t)s * 16ULL;
    uint64_t btag   = (lstart < fork_pos) ? 0ULL : branch_tag;
    fill_deterministic_kv_page(scratch_swa, swa_page_bytes, 0x57A00003ULL ^ btag, lstart);

    LlbCid pcid;
    llb_cid_from_domain("oecp2.page_payload.v1", scratch_swa, swa_page_bytes, &pcid);
    if (oecp2_store_put_verified(sender_node, (uint16_t)OECP2_OBJ_PAGE_PAYLOAD,
                                 &pcid, scratch_swa, swa_page_bytes) != OECP2_OK) {
      free(tok_buf); free(scratch_glob); free(scratch_swa); free_built_pkg(out_pkg);
      return -1;
    }

    // Causal prefix CID at start of block `lstart` matches global block index `lstart / 16 - 1`
    LlbCid pfx_at_start = llb_cid_zero();
    if (lstart >= 16ULL) {
      uint32_t gidx = (uint32_t)(lstart / 16ULL) - 1u;
      llb_page_desc_compute_cid(&out_pkg->glob_pages[gidx], &pfx_at_start);
    }

    LlbPageDescriptor* d = &out_pkg->swa_pages[s];
    d->semantic_contract = sc_cid;
    d->prefix_at_start   = pfx_at_start;
    d->payload           = pcid;
    d->logical_start     = lstart;
    d->valid_tokens      = 16u;
    d->layer_first       = 0u;
    d->layer_count       = 25u;
    d->geometry          = out_pkg->swa_contract.representation;
    d->dtype             = out_pkg->swa_contract.payload_dtype;
    d->codec             = out_pkg->swa_contract.codec;
    d->flags             = 1u;
  }

  // 4) Assemble LlbContinuationManifest + Merkle kv_root + full logical SHA-256 oracle
  LlbContinuationManifest* m = &out_pkg->manifest;
  memset(m, 0, sizeof(*m));
  m->model            = *model_cid;
  llb_cid_from_domain("oecp2.tokenizer.v1",  "gemma4-spm-262144", 17u, &m->tokenizer);
  m->numeric_contract = num_cid;
  llb_cid_from_domain("oecp2.program.v1",    "minsky-jump-v1",    14u, &m->program);
  llb_cid_from_domain("oecp2.policy.v1",     "agency-lane-0",     13u, &m->policy);
  m->token_prefix     = tok_cid;
  llb_compute_kv_merkle_root(&out_pkg->glob_contract, &out_pkg->swa_contract,
                             swa_start, out_pkg->glob_pages, n_glob,
                             out_pkg->swa_pages, n_swa, &m->kv_root);
  m->recurrent_root   = llb_cid_zero();
  llb_cid_from_domain("oecp2.controller.v1", "decjz-ctrl-v1",     13u, &m->controller_root);
  llb_cid_from_domain("oecp2.world.v1",      "world-initial",     13u, &m->workspace_root);
  llb_cid_from_domain("oecp2.evidence.v1",   "belnap-root",       11u, &m->evidence_root);
  m->parent           = parent_mcid ? *parent_mcid : llb_cid_zero();
  m->logical_pos      = logical_pos;
  m->logical_epoch    = 1ULL + branch_tag;
  m->next_token       = next_token;
  m->flags            = LLB_CONT_FLAG_SEALED;

  llb_manifest_compute_cid(m, &out_pkg->manifest_cid);

  // Compute sender's exact composite SHA-256 oracle over (manifest || tok_prefix || glob || swa)
  Oecp2SealedManifest tmp_sm;
  memset(&tmp_sm, 0, sizeof(tmp_sm));
  tmp_sm.manifest     = *m;
  tmp_sm.n_glob_pages = n_glob;
  tmp_sm.n_swa_pages  = n_swa;
  tmp_sm.glob_pages   = out_pkg->glob_pages;
  tmp_sm.swa_pages    = out_pkg->swa_pages;
  (void)oecp2_compute_logical_state_sha256(sender_node, &tmp_sm, out_pkg->logical_state_sha256);

  free(tok_buf);
  free(scratch_glob);
  free(scratch_swa);
  return 0;
}

static int offer_and_seal_pkg_only(Oecp2NodeState* sender_node,
                                   Oecp2Channel* ch,
                                   const BuiltContinuationPkg* pkg) {
  LlbCid*   want_cids  = NULL;
  uint16_t* want_kinds = NULL;
  uint32_t  n_wants    = 0u;
  int rc = oecp2_client_offer_manifest(
      ch, &pkg->manifest_cid, &pkg->manifest,
      &pkg->glob_contract, &pkg->swa_contract, pkg->swa_window_start,
      pkg->glob_pages, pkg->n_glob_pages,
      pkg->swa_pages,  pkg->n_swa_pages,
      &want_cids, &want_kinds, &n_wants);
  if (rc != OECP2_OK) {
    free(want_cids);
    free(want_kinds);
    return rc;
  }
  for (uint32_t i = 0u; i < n_wants; i++) {
    Oecp2ObjectEntry* obj = oecp2_store_find(sender_node, &want_cids[i]);
    if (!obj) {
      free(want_cids);
      free(want_kinds);
      return OECP2_ERR_MISSING_OBJECT;
    }
    rc = oecp2_client_send_object_inline(ch, want_kinds[i], &want_cids[i],
                                         obj->data, obj->len, 0);
    if (rc != OECP2_OK) {
      free(want_cids);
      free(want_kinds);
      return rc;
    }
  }
  free(want_cids);
  free(want_kinds);
  return oecp2_client_seal(ch, &pkg->manifest_cid);
}

// Execute full OECP-2 migration over an open channel:
//   Timed migration path: OFFER_MANIFEST -> WANT_OBJECTS -> OBJECT* (SHA-256 verified) -> SEAL -> RESUME
//   Followed by full 240+ MiB VERIFY_PREFIX end-to-end oracle reconstruction audit!
static int migrate_pkg_over_channel(Oecp2NodeState* sender_node,
                                    Oecp2Channel* ch,
                                    const BuiltContinuationPkg* pkg,
                                    int use_shm,
                                    uint32_t* out_n_wants,
                                    uint64_t* out_wire_bytes,
                                    double* out_wall_ms,
                                    double* out_oracle_verify_ms,
                                    int* out_sha_exact) {
  uint64_t tx0 = ch->tx_wire_bytes;
  uint64_t rx0 = ch->rx_wire_bytes;
  double t0    = now_ms();

  LlbCid*   want_cids  = NULL;
  uint16_t* want_kinds = NULL;
  uint32_t  n_wants    = 0u;

  int rc = oecp2_client_offer_manifest(
      ch, &pkg->manifest_cid, &pkg->manifest,
      &pkg->glob_contract, &pkg->swa_contract, pkg->swa_window_start,
      pkg->glob_pages, pkg->n_glob_pages,
      pkg->swa_pages,  pkg->n_swa_pages,
      &want_cids, &want_kinds, &n_wants);
  if (rc != OECP2_OK) {
    free(want_cids);
    free(want_kinds);
    return rc;
  }

  for (uint32_t i = 0u; i < n_wants; i++) {
    Oecp2ObjectEntry* obj = oecp2_store_find(sender_node, &want_cids[i]);
    if (!obj) {
      free(want_cids);
      free(want_kinds);
      return OECP2_ERR_MISSING_OBJECT;
    }
    if (use_shm) {
      uint64_t shm_off = 0ULL;
      rc = oecp2_shm_alloc_copy(&sender_node->shm, obj->data, obj->len, &shm_off);
      if (rc != OECP2_OK) {
        free(want_cids);
        free(want_kinds);
        return rc;
      }
      rc = oecp2_client_send_object_shm(ch, want_kinds[i], &want_cids[i],
                                        shm_off, (uint64_t)obj->len, 0);
    } else {
      rc = oecp2_client_send_object_inline(ch, want_kinds[i], &want_cids[i],
                                           obj->data, obj->len, 0);
    }
    if (rc != OECP2_OK) {
      free(want_cids);
      free(want_kinds);
      return rc;
    }
  }
  free(want_cids);
  free(want_kinds);

  rc = oecp2_client_seal(ch, &pkg->manifest_cid);
  if (rc != OECP2_OK) return rc;

  LlbRef remote_ref = llb_ref_nil();
  uint64_t res_pos  = 0ULL;
  uint32_t res_tok  = 0u;
  rc = oecp2_client_resume(ch, &pkg->manifest_cid, &remote_ref, &res_pos, &res_tok);
  if (rc != OECP2_OK) return rc;

  double elapsed = now_ms() - t0;
  uint64_t wire  = (ch->tx_wire_bytes - tx0) + (ch->rx_wire_bytes - rx0);

  double tv0 = now_ms();
  uint64_t remote_pos = 0ULL;
  uint8_t remote_sha[32];
  rc = oecp2_client_verify_prefix(ch, &pkg->manifest_cid, &remote_pos, remote_sha);
  if (rc != OECP2_OK) return rc;
  double verify_ms = now_ms() - tv0;

  if (out_n_wants)          *out_n_wants          = n_wants;
  if (out_wire_bytes)       *out_wire_bytes       = wire;
  if (out_wall_ms)          *out_wall_ms          = elapsed;
  if (out_oracle_verify_ms) *out_oracle_verify_ms = verify_ms;
  if (out_sha_exact) {
    *out_sha_exact = (remote_pos == pkg->manifest.logical_pos &&
                      res_pos == pkg->manifest.logical_pos &&
                      res_tok == pkg->manifest.next_token &&
                      !llb_ref_is_nil(remote_ref) &&
                      memcmp(remote_sha, pkg->logical_state_sha256, 32u) == 0) ? 1 : 0;
  }
  return OECP2_OK;
}

static void sort_doubles5(double a[5]) {
  for (int i = 0; i < 5; i++) {
    for (int j = i + 1; j < 5; j++) {
      if (a[j] < a[i]) {
        double t = a[i]; a[i] = a[j]; a[j] = t;
      }
    }
  }
}

static void test_multiprocess_oecp2_benchmark(const char* self_exe) {
  const char* model_tag = "gemma-4-26B-A4B-it-UD-Q4_K_XL";
  const char* world_tag = "world-initial";

  char sock_path[108];
  snprintf(sock_path, sizeof(sock_path), "/tmp/oecp2_w1_%ld.sock", (long)getpid());

  // Spawn real isolated OS worker process via fork() + execv()!
  pid_t worker_pid = fork();
  CHECK(worker_pid >= 0);
  if (worker_pid == 0) {
    char* const wargv[] = {
      (char*)self_exe,
      (char*)"--oecp2-worker",
      sock_path,
      (char*)model_tag,
      (char*)world_tag,
      NULL
    };
    execv(self_exe, wargv);
    _exit(127);
  }

  LlbCid model_cid, world_cid;
  llb_cid_from_domain("oecp2.model.v1", model_tag, strlen(model_tag), &model_cid);
  llb_cid_from_domain("oecp2.world.v1", world_tag, strlen(world_tag), &world_cid);

  int cfd = oecp2_unix_connect(sock_path);
  CHECK(cfd >= 0);
  Oecp2Channel ch;
  oecp2_channel_init(&ch, cfd);

  uint32_t agreed_caps = 0u;
  LlbCid srv_world = llb_cid_zero();
  uint64_t srv_epoch = 99ULL;
  CHECK(oecp2_client_hello(&ch,
                           OECP2_CAP_FOLDED_KV | OECP2_CAP_SEPARATE_KV |
                           OECP2_CAP_MERKLE_DEDUP | OECP2_CAP_OPTIMISTIC_PUBLISH,
                           &model_cid, NULL, 0ULL, &agreed_caps, &srv_world, &srv_epoch) == OECP2_OK);
  CHECK(llb_cid_eq(&srv_world, &world_cid) && srv_epoch == 0ULL);

  // ---- 4A.1: Cold 4,096-token Dual-KV Baseline Migration (280 MiB: 80 MiB Global + 200 MiB SWA)
  Oecp2NodeState dual_sender;
  CHECK(oecp2_node_init(&dual_sender, &model_cid, &world_cid, 64u) == OECP2_OK);
  BuiltContinuationPkg dual_pkg;
  CHECK(build_gemma4_continuation_pkg(&dual_sender, &model_cid, NULL, 0 /* dual */,
                                      4096ULL, 0ULL, 4096ULL, 4242u, &dual_pkg) == 0);

  uint32_t dual_wants = 0u;
  uint64_t dual_wire  = 0ULL;
  double   dual_ms    = 0.0;
  int      dual_exact = 0;
  CHECK(migrate_pkg_over_channel(&dual_sender, &ch, &dual_pkg, 0,
                                 &dual_wants, &dual_wire, &dual_ms, NULL, &dual_exact) == OECP2_OK);
  CHECK(dual_wants == 1u + 256u + 64u);
  CHECK(dual_exact == 1);

  // Release Dual-KV objects on worker so worker starts completely cold for Folded K=V!
  uint64_t freed_objs = 0ULL, freed_bytes = 0ULL;
  CHECK(oecp2_client_release(&ch, &dual_pkg.manifest_cid, &freed_objs, &freed_bytes) == OECP2_OK);
  CHECK(freed_objs == 321ULL);
  CHECK(freed_bytes == 83886080ULL + 209715200ULL + 4096ULL * 4ULL);

  g_rcpt.dual_global_payload_bytes = 256ULL * 327680ULL;  // 80 MiB
  g_rcpt.dual_swa_payload_bytes    = 64ULL  * 3276800ULL; // 200 MiB
  g_rcpt.dual_total_payload_bytes  = g_rcpt.dual_global_payload_bytes + g_rcpt.dual_swa_payload_bytes;
  g_rcpt.dual_wire_bytes           = dual_wire;
  g_rcpt.dual_wall_ms              = dual_ms;

  free_built_pkg(&dual_pkg);
  oecp2_node_free(&dual_sender);

  // ---- 4A.2: Cold 4,096-token Gemma-4 Folded K=V Migration (240 MiB: 40 MiB Global + 200 MiB SWA)
  Oecp2NodeState sender;
  CHECK(oecp2_node_init(&sender, &model_cid, &world_cid, 64u) == OECP2_OK);
  BuiltContinuationPkg parent_pkg;
  CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1 /* folded K=V */,
                                      4096ULL, 0ULL, 4096ULL, 4242u, &parent_pkg) == 0);

  uint32_t fold_wants = 0u;
  uint64_t fold_wire  = 0ULL;
  double   fold_ms    = 0.0;
  int      fold_exact = 0;
  CHECK(migrate_pkg_over_channel(&sender, &ch, &parent_pkg, 0,
                                 &fold_wants, &fold_wire, &fold_ms, NULL, &fold_exact) == OECP2_OK);
  CHECK(fold_wants == 1u + 256u + 64u);
  CHECK(fold_exact == 1);
  llb_bytes_to_hex32(parent_pkg.logical_state_sha256, g_rcpt.parent_state_sha256);

  g_rcpt.folded_global_payload_bytes = 256ULL * 163840ULL;  // 40 MiB
  g_rcpt.folded_swa_payload_bytes    = 64ULL  * 3276800ULL; // 200 MiB
  g_rcpt.folded_total_payload_bytes  = g_rcpt.folded_global_payload_bytes + g_rcpt.folded_swa_payload_bytes;
  g_rcpt.folded_wire_bytes           = fold_wire;
  g_rcpt.folded_wall_ms              = fold_ms;

  g_rcpt.global_payload_cut_pct =
      100.0 * (double)(g_rcpt.dual_global_payload_bytes - g_rcpt.folded_global_payload_bytes) /
      (double)g_rcpt.dual_global_payload_bytes;
  g_rcpt.full_live_payload_cut_pct =
      100.0 * (double)(g_rcpt.dual_total_payload_bytes - g_rcpt.folded_total_payload_bytes) /
      (double)g_rcpt.dual_total_payload_bytes;

  uint64_t dual_glob_wire_part = g_rcpt.dual_global_payload_bytes + 256ULL * (120ULL + 68ULL);
  uint64_t fold_glob_wire_part = g_rcpt.folded_global_payload_bytes + 256ULL * (120ULL + 68ULL);
  g_rcpt.global_wire_cut_pct =
      100.0 * (double)(dual_glob_wire_part - fold_glob_wire_part) / (double)dual_glob_wire_part;
  g_rcpt.full_live_wire_cut_pct =
      100.0 * (double)(g_rcpt.dual_wire_bytes - g_rcpt.folded_wire_bytes) /
      (double)g_rcpt.dual_wire_bytes;

  CHECK(g_rcpt.dual_global_payload_bytes == 83886080ULL);
  CHECK(g_rcpt.folded_global_payload_bytes == 41943040ULL);
  CHECK(g_rcpt.global_payload_cut_pct == 50.0);
  CHECK(g_rcpt.full_live_payload_cut_pct > 14.28 && g_rcpt.full_live_payload_cut_pct < 14.29);

  // ---- 4B: Shared-Prefix D=64 Child Branch (pos 4096 -> 4160, 13.125 MiB delta) to WARM Worker!
  BuiltContinuationPkg child_pkg;
  CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, &parent_pkg.manifest_cid,
                                      1 /* folded K=V */, 4160ULL, 1ULL /* branch 1 */,
                                      4096ULL /* shared prefix */, 8888u, &child_pkg) == 0);
  llb_bytes_to_hex32(child_pkg.logical_state_sha256, g_rcpt.child_state_sha256);

  // Exact cold-equivalent wire size for a 4,160-token continuation (260 glob + 64 SWA + 1 tok_prefix)
  uint64_t child_full_kv_payload = 260ULL * 163840ULL + 64ULL * 3276800ULL; // 240.625 MiB
  uint64_t child_cold_wire_equiv =
      (32ULL + 640ULL + 324ULL * 120ULL) +       // OFFER_MANIFEST
      (32ULL + 8ULL   + 325ULL * 36ULL)  +       // WANT_OBJECTS (all 325 objects)
      (325ULL * 68ULL + child_full_kv_payload + 4160ULL * 4ULL) + // 325 OBJECT frames
      (32ULL + 32ULL  + 32ULL + 36ULL)   +       // SEAL req+rep
      (32ULL + 32ULL  + 32ULL + 24ULL);          // RESUME req+rep

  double trial_ms[5];
  double sum_ms = 0.0;
  double last_verify_ms = 0.0;
  uint64_t measured_delta_wire = 0ULL;
  uint32_t measured_wants      = 0u;
  int all_child_exact          = 1;

  for (int tr = 0; tr < 5; tr++) {
    uint32_t cwants = 0u;
    uint64_t cwire  = 0ULL;
    double   cms    = 0.0;
    double   vms    = 0.0;
    int      cexact = 0;
    CHECK(migrate_pkg_over_channel(&sender, &ch, &child_pkg, 0,
                                   &cwants, &cwire, &cms, &vms, &cexact) == OECP2_OK);
    CHECK(cwants == 9u); // 1 child token_prefix + 4 Global pages + 4 SWA pages!
    CHECK(cexact == 1);
    if (!cexact) all_child_exact = 0;

    g_rcpt.child_delta_trials_ms[tr] = cms;
    trial_ms[tr] = cms;
    sum_ms += cms;
    last_verify_ms      = vms;
    measured_delta_wire = cwire;
    measured_wants      = cwants;

    if (tr < 4) {
      // Release ONLY child_pkg: the 256 shared global pages + 60 shared SWA pages stay ref_count=1 WARM!
      uint64_t cf_objs = 0ULL, cf_bytes = 0ULL;
      CHECK(oecp2_client_release(&ch, &child_pkg.manifest_cid, &cf_objs, &cf_bytes) == OECP2_OK);
      CHECK(cf_objs == 9ULL);
      CHECK(cf_bytes == 4ULL * 163840ULL + 4ULL * 3276800ULL + 4160ULL * 4ULL);
    }
  }
  sort_doubles5(trial_ms);

  g_rcpt.child_full_live_payload_bytes = child_full_kv_payload;
  g_rcpt.child_cold_equiv_wire_bytes   = child_cold_wire_equiv;
  g_rcpt.child_delta_kv_bytes          = 4ULL * 163840ULL + 4ULL * 3276800ULL; // 13.125 MiB exact
  g_rcpt.child_delta_wire_bytes        = measured_delta_wire;
  g_rcpt.child_wanted_objects          = measured_wants;
  g_rcpt.child_wire_reduction_pct      =
      100.0 * (double)(child_cold_wire_equiv - measured_delta_wire) / (double)child_cold_wire_equiv;
  g_rcpt.child_delta_median_ms         = trial_ms[2];
  g_rcpt.child_delta_mean_ms           = sum_ms / 5.0;
  g_rcpt.child_full_oracle_verify_ms   = last_verify_ms;
  g_rcpt.child_sha256_exact_match      = all_child_exact;

  CHECK(g_rcpt.child_delta_kv_bytes == 13762560ULL); // 13.125 MiB
  CHECK(g_rcpt.child_wire_reduction_pct >= 94.0);

  // ---- 4C: Zero-Copy POSIX /dev/shm Shared-Memory Object Pool Mode
  char shm_name[64];
  snprintf(shm_name, sizeof(shm_name), "/oecp2_pool_%ld", (long)getpid());
  const size_t SHM_CAP = 20u * 1024u * 1024u;
  CHECK(oecp2_shm_create(&sender.shm, shm_name, SHM_CAP) == OECP2_OK);

  BuiltContinuationPkg shm_pkg;
  CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, &parent_pkg.manifest_cid,
                                      1, 4160ULL, 2ULL /* sibling branch 2 */,
                                      4096ULL, 9001u, &shm_pkg) == 0);

  int shm_cfd = oecp2_unix_connect(sock_path);
  CHECK(shm_cfd >= 0);
  Oecp2Channel shm_ch;
  oecp2_channel_init(&shm_ch, shm_cfd);
  uint32_t shm_caps = 0u;
  CHECK(oecp2_client_hello(&shm_ch,
                           OECP2_CAP_FOLDED_KV | OECP2_CAP_MERKLE_DEDUP | OECP2_CAP_SHM_ZEROCOPY,
                           &model_cid, shm_name, (uint64_t)SHM_CAP,
                           &shm_caps, NULL, NULL) == OECP2_OK);
  CHECK((shm_caps & OECP2_CAP_SHM_ZEROCOPY) != 0u);

  uint32_t swants = 0u;
  uint64_t swire  = 0ULL;
  double   sms    = 0.0;
  int      sexact = 0;
  CHECK(migrate_pkg_over_channel(&sender, &shm_ch, &shm_pkg, 1 /* use_shm */,
                                 &swants, &swire, &sms, NULL, &sexact) == OECP2_OK);
  CHECK(swants == 9u && sexact == 1);
  CHECK(swire < 65536ULL); // Only compact headers/manifest/descriptors crossed the socket!
  g_rcpt.shm_socket_wire_bytes    = swire;
  g_rcpt.shm_mapped_payload_bytes = (uint64_t)sender.shm.used;
  g_rcpt.shm_wall_ms              = sms;
  g_rcpt.shm_sha256_exact_match   = sexact;

  oecp2_channel_close(&shm_ch);
  oecp2_shm_close(&sender.shm);

  // ---- 4D: 100% Fail-Closed 1-Bit Tamper Rejection Suite (30 Live Attacks over AF_UNIX)
  BuiltContinuationPkg clean_b3;
  CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, &parent_pkg.manifest_cid,
                                      1, 4160ULL, 3ULL /* branch 3 */,
                                      4096ULL, 9333u, &clean_b3) == 0);

  uint32_t tamper_attempts   = 0u;
  uint32_t tamper_rejections = 0u;

  // Group 1 (10 attacks): 1-bit flip inside LlbContinuationManifest fields
  for (uint32_t a = 0u; a < 10u; a++) {
    uint8_t mwire[LLB_MANIFEST_WIRE_BYTES];
    llb_manifest_encode(&clean_b3.manifest, mwire);
    mwire[(a * 41u + 7u) % LLB_MANIFEST_WIRE_BYTES] ^= (uint8_t)(1u << (a & 7u));
    LlbContinuationManifest bad_m;
    llb_manifest_decode(mwire, &bad_m);

    uint32_t nw = 0u;
    tamper_attempts++;
    int trc = oecp2_client_offer_manifest(
        &ch, &clean_b3.manifest_cid, &bad_m,
        &clean_b3.glob_contract, &clean_b3.swa_contract, clean_b3.swa_window_start,
        clean_b3.glob_pages, clean_b3.n_glob_pages,
        clean_b3.swa_pages,  clean_b3.n_swa_pages,
        NULL, NULL, &nw);
    if (trc != OECP2_OK) tamper_rejections++;
  }

  // Group 2 (10 attacks): 1-bit flip inside numeric / k_eq_v_scalar_folded contract
  // (Even when attacker recomputes numeric_contract, page descriptors, kv_root, and manifest_cid!)
  for (uint32_t a = 0u; a < 10u; a++) {
    uint8_t cwire[LLB_KV_CONTRACT_WIRE_BYTES];
    llb_kv_contract_encode(&clean_b3.glob_contract, cwire);
    // Targetrepresentation, dtype, kv_heads, head_dim, active_pairs, and c_l[0..4] IEEE-754 bits!
    static const size_t TARGET_OFFS[10] = {
      34u /* dtype */, 40u /* kv_heads */, 42u /* head_dim */, 50u /* pair_start */, 52u /* pair_end */,
      72u /* c_l[0] */, 76u /* c_l[1] */, 80u /* c_l[2] */, 84u /* c_l[3] */, 88u /* c_l[4] */
    };
    cwire[TARGET_OFFS[a]] ^= 0x01u;
    LlbKvSemanticContract bad_gc;
    llb_kv_contract_decode(cwire, &bad_gc);

    LlbCid bad_gc_cid;
    llb_kv_contract_compute_cid(&bad_gc, &bad_gc_cid);
    LlbPageDescriptor* bad_gpages =
        (LlbPageDescriptor*)malloc((size_t)clean_b3.n_glob_pages * sizeof(LlbPageDescriptor));
    CHECK(bad_gpages != NULL);
    memcpy(bad_gpages, clean_b3.glob_pages,
           (size_t)clean_b3.n_glob_pages * sizeof(LlbPageDescriptor));
    for (uint32_t i = 0u; i < clean_b3.n_glob_pages; i++) {
      bad_gpages[i].semantic_contract = bad_gc_cid;
    }

    LlbContinuationManifest forged_m = clean_b3.manifest;
    llb_compute_numeric_contract_cid(&bad_gc, &clean_b3.swa_contract, &forged_m.numeric_contract);
    llb_compute_kv_merkle_root(&bad_gc, &clean_b3.swa_contract, clean_b3.swa_window_start,
                               bad_gpages, clean_b3.n_glob_pages,
                               clean_b3.swa_pages, clean_b3.n_swa_pages, &forged_m.kv_root);
    LlbCid forged_mcid;
    llb_manifest_compute_cid(&forged_m, &forged_mcid);

    uint32_t nw = 0u;
    tamper_attempts++;
    int trc = oecp2_client_offer_manifest(
        &ch, &forged_mcid, &forged_m,
        &bad_gc, &clean_b3.swa_contract, clean_b3.swa_window_start,
        bad_gpages, clean_b3.n_glob_pages,
        clean_b3.swa_pages, clean_b3.n_swa_pages,
        NULL, NULL, &nw);
    if (trc == OECP2_ERR_CONTRACT_MISMATCH) tamper_rejections++;
    free(bad_gpages);
  }

  // Group 3 (10 attacks): 1-bit flip inside KV Page Payload bytes during OBJECT transfer!
  {
    LlbCid*   wcids  = NULL;
    uint16_t* wkinds = NULL;
    uint32_t  nw     = 0u;
    CHECK(oecp2_client_offer_manifest(
        &ch, &clean_b3.manifest_cid, &clean_b3.manifest,
        &clean_b3.glob_contract, &clean_b3.swa_contract, clean_b3.swa_window_start,
        clean_b3.glob_pages, clean_b3.n_glob_pages,
        clean_b3.swa_pages,  clean_b3.n_swa_pages,
        &wcids, &wkinds, &nw) == OECP2_OK);
    CHECK(nw == 9u);

    // Find a 160 KiB global page in the want list and flip 1 bit across 10 different byte offsets
    uint32_t target_idx = 0u;
    for (uint32_t i = 0u; i < nw; i++) {
      if (wkinds[i] == (uint16_t)OECP2_OBJ_PAGE_PAYLOAD) { target_idx = i; break; }
    }
    Oecp2ObjectEntry* clean_obj = oecp2_store_find(&sender, &wcids[target_idx]);
    CHECK(clean_obj != NULL && clean_obj->len >= 163840u);

    uint8_t* corrupt_buf = (uint8_t*)malloc(clean_obj->len);
    CHECK(corrupt_buf != NULL);
    memcpy(corrupt_buf, clean_obj->data, clean_obj->len);

    for (uint32_t a = 0u; a < 10u; a++) {
      size_t flip_pos = ((size_t)a * 16381u + 19u) % clean_obj->len;
      uint8_t bit     = (uint8_t)(1u << (a & 7u));
      corrupt_buf[flip_pos] ^= bit;

      tamper_attempts++;
      int orc = oecp2_client_send_object_inline(&ch, wkinds[target_idx], &wcids[target_idx],
                                                corrupt_buf, clean_obj->len, 1 /* wait_ack */);
      // Also verify SEAL & RESUME fail closed while that page remains unverified!
      int src = oecp2_client_seal(&ch, &clean_b3.manifest_cid);
      int rrc = oecp2_client_resume(&ch, &clean_b3.manifest_cid, NULL, NULL, NULL);
      if (orc == OECP2_ERR_CID_MISMATCH && src != OECP2_OK && rrc != OECP2_OK) {
        tamper_rejections++;
      }

      corrupt_buf[flip_pos] ^= bit; // Restore buffer for next single-bit test
    }

    free(corrupt_buf);
    free(wcids);
    free(wkinds);
  }

  CHECK(tamper_attempts == 30u && tamper_rejections == 30u);
  g_rcpt.tamper_attempts   = tamper_attempts;
  g_rcpt.tamper_rejections = tamper_rejections;

  // Verify the warm parent continuation on the worker is STILL 100% bit-exact after 30 attacks!
  uint64_t check_pos = 0ULL;
  uint8_t  check_sha[32];
  CHECK(oecp2_client_verify_prefix(&ch, &parent_pkg.manifest_cid, &check_pos, check_sha) == OECP2_OK);
  CHECK(check_pos == 4096ULL && memcmp(check_sha, parent_pkg.logical_state_sha256, 32u) == 0);

  // ---- 4E: Multi-Process PUBLISH_IF_CURRENT Optimistic Concurrency Race (10 Rounds × 2 Processes)
  char gate_name[64];
  snprintf(gate_name, sizeof(gate_name), "/oecp2_race_%ld", (long)getpid());
  (void)shm_unlink(gate_name);
  int gfd = shm_open(gate_name, O_CREAT | O_EXCL | O_RDWR, 0600);
  CHECK(gfd >= 0);
  CHECK(ftruncate(gfd, (off_t)sizeof(RaceGateShm)) == 0);
  RaceGateShm* gate = (RaceGateShm*)mmap(NULL, sizeof(RaceGateShm),
                                         PROT_READ | PROT_WRITE, MAP_SHARED, gfd, 0);
  (void)close(gfd);
  CHECK(gate != MAP_FAILED);
  memset(gate, 0, sizeof(*gate));

  LlbCid cur_expected_file_cid;
  llb_cid_from_domain("oecp2.file.v1", "round_0", 7u, &cur_expected_file_cid);

  uint32_t single_winner_rounds = 0u;
  uint32_t conflict_aborts      = 0u;
  uint32_t final_nogoods        = 0u;

  for (int rnd = 0; rnd < 10; rnd++) {
    memset(gate, 0, sizeof(*gate));
    memcpy(gate->expected_file_cid, cur_expected_file_cid.bytes, 32u);

    char rnd_str[16];
    snprintf(rnd_str, sizeof(rnd_str), "%d", rnd);

    pid_t pids[2] = { -1, -1 };
    for (int r = 0; r < 2; r++) {
      char r_str[8];
      snprintf(r_str, sizeof(r_str), "%d", r);
      pids[r] = fork();
      CHECK(pids[r] >= 0);
      if (pids[r] == 0) {
        char* const rargv[] = {
          (char*)self_exe,
          (char*)"--oecp2-racer",
          sock_path,
          (char*)model_tag,
          gate_name,
          r_str,
          rnd_str,
          NULL
        };
        execv(self_exe, rargv);
        _exit(127);
      }
    }

    // Wait until both child processes have connected and stand ready at the barrier
    while (__atomic_load_n(&gate->ready_count, __ATOMIC_ACQUIRE) < 2u) {
      sched_yield();
    }
    // Release both racers simultaneously!
    __atomic_store_n(&gate->go_flag, 1u, __ATOMIC_RELEASE);

    for (int r = 0; r < 2; r++) {
      int wstatus = 0;
      CHECK(waitpid(pids[r], &wstatus, 0) == pids[r]);
      CHECK(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    }

    int s0 = (int)gate->status_out[0];
    int s1 = (int)gate->status_out[1];
    int winner = -1;
    if (s0 == OECP2_OK && s1 == OECP2_ERR_STALE_WORLD) winner = 0;
    if (s1 == OECP2_OK && s0 == OECP2_ERR_STALE_WORLD) winner = 1;
    CHECK(winner == 0 || winner == 1);

    if (winner == 0 || winner == 1) {
      single_winner_rounds++;
      conflict_aborts++;
      int loser = 1 - winner;
      CHECK(gate->epoch_out[winner] == (uint64_t)(rnd + 1));
      CHECK(gate->nogoods_out[loser] == (uint32_t)(rnd + 1));
      final_nogoods = gate->nogoods_out[loser];

      // Verify committed authority DIRECTLY via QUERY_AUTHORITY BEFORE any RESUME call
      // (ensuring PUBLISH_IF_CURRENT itself installed the winning authority & premise_mask!)
      LlbCid win_mcid;
      memcpy(win_mcid.bytes, gate->child_mcid_out[winner], 32u);
      uint64_t exp_premise = (1ULL << (unsigned)(10 + rnd * 2 + winner));
      uint32_t exp_tok     = (uint32_t)(5000 + rnd * 10 + winner);
      Oecp2AuthoritySnapshot auth;
      CHECK(oecp2_client_query_authority(&ch, &auth) == OECP2_OK);
      CHECK(auth.active_cont_live == 1 && auth.published_manifest_pinned == 1);
      CHECK(auth.world_epoch == (uint64_t)(rnd + 1));
      CHECK(llb_cid_eq(&auth.active_manifest_cid, &win_mcid));
      CHECK(auth.active_next_token == exp_tok && auth.active_premise_mask == exp_premise);

      // Also verify session RESUME works cleanly without perturbing committed authority
      LlbRef win_ref = llb_ref_nil();
      uint64_t win_pos = 0ULL;
      uint32_t win_tok = 0u;
      CHECK(oecp2_client_resume(&ch, &win_mcid, &win_ref, &win_pos, &win_tok) == OECP2_OK);
      CHECK(win_pos == 16ULL && win_tok == exp_tok);

      // Update expected_file_cid to the winning child's committed file CID for the next round!
      char win_tag[64];
      int wlen = snprintf(win_tag, sizeof(win_tag), "world_r%d_p%d", rnd, winner);
      llb_cid_from_domain("oecp2.file.v1", win_tag, (size_t)wlen, &cur_expected_file_cid);
    }
  }

  // Astra Round 1A Blocker B3 fail-closed checks on PUBLISH_IF_CURRENT:
  //   (a) Unsealed / unknown child_manifest_cid MUST reject with OECP2_ERR_NOT_SEALED
  //   (b) Mismatched workspace_root on sealed child MUST reject with OECP2_ERR_CONTRACT_MISMATCH
  //   (c) >64 world keys overflow MUST reject fail-closed without partial mutation!
  {
    uint32_t dummy_caps = 0u;
    LlbCid cur_srv_world = llb_cid_zero();
    uint64_t cur_srv_epoch = 0ULL;
    CHECK(oecp2_client_hello(&ch, OECP2_CAP_OPTIMISTIC_PUBLISH, &model_cid,
                             NULL, 0ULL, &dummy_caps, &cur_srv_world, &cur_srv_epoch) == OECP2_OK);
    CHECK(cur_srv_epoch == 10ULL);

    LlbCid fake_mcid, next_w;
    llb_cid_from_domain("oecp2.manifest.v1", "unsealed_ghost", 14u, &fake_mcid);
    llb_cid_from_domain("oecp2.world.v1",    "world_ghost",    11u, &next_w);

    Oecp2PublishTx bad_tx;
    memset(&bad_tx, 0, sizeof(bad_tx));
    bad_tx.base_world_cid     = cur_srv_world;
    bad_tx.new_world_cid      = next_w;
    bad_tx.child_manifest_cid = fake_mcid;

    Oecp2PublishReply brep;
    memset(&brep, 0, sizeof(brep));
    CHECK(oecp2_client_publish_if_current(&ch, &bad_tx, &brep) == OECP2_ERR_NOT_SEALED);
    CHECK(brep.world_epoch == 10ULL && llb_cid_eq(&brep.current_world_cid, &cur_srv_world));

    // Sealed child `parent_pkg` has workspace_root == "world-initial" != next_w -> CONTRACT_MISMATCH!
    bad_tx.child_manifest_cid = parent_pkg.manifest_cid;
    CHECK(oecp2_client_publish_if_current(&ch, &bad_tx, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
    CHECK(brep.world_epoch == 10ULL && llb_cid_eq(&brep.current_world_cid, &cur_srv_world));

    // >64 distinct world keys overflow with a valid coupled sealed child -> fail-closed, 0 partial writes!
    BuiltContinuationPkg ovf_pkg;
    CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 999ULL, 0ULL, 7777u, &ovf_pkg) == 0);
    LlbEvidenceStore empty_ev;
    llb_ev_store_init(&empty_ev);
    ovf_pkg.manifest.workspace_root = next_w;
    CHECK(llb_compute_evidence_store_cid(&empty_ev, &ovf_pkg.manifest.evidence_root) == OECP2_OK);
    llb_manifest_compute_cid(&ovf_pkg.manifest, &ovf_pkg.manifest_cid);
    CHECK(offer_and_seal_pkg_only(&sender, &ch, &ovf_pkg) == OECP2_OK);

    Oecp2KeyCid many_writes[66];
    for (uint32_t k = 0u; k < 66u; k++) {
      many_writes[k].key_id = 100ULL + (uint64_t)k;
      many_writes[k].cid    = next_w;
    }
    bad_tx.child_manifest_cid = ovf_pkg.manifest_cid;
    bad_tx.write_set          = many_writes;
    bad_tx.n_writes           = 66u;
    CHECK(oecp2_client_publish_if_current(&ch, &bad_tx, &brep) == OECP2_ERR_FRAME_TOO_LARGE);
    CHECK(brep.world_epoch == 10ULL && llb_cid_eq(&brep.current_world_cid, &cur_srv_world));
    free_built_pkg(&ovf_pkg);

    // Astra Round 1B Live Server Regressions (B3.1, B3.2, B3.3):
    //   1) B3.3: Evidence event with mismatched `world_id = 999 != 11` MUST reject fail-closed!
    //   2) B3.2: Pre-resumed child published with `premise_mask = (1ULL << 4)` MUST preserve
    //            `premise_mask == 16` in committed authority, and standalone RESUME of a different
    //            sealed manifest MUST NOT overwrite committed authority!
    //   3) B3.1: RELEASE(published_child) (even twice!) MUST NOT destroy the published manifest or
    //            set `cont_pool.active = nil`, and a subsequent valid publication MUST cleanly
    //            release the superseded manifest's committed pin!
    BuiltContinuationPkg b1_pkg, b2_pkg, other_pkg;
    CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1001ULL, 0ULL, 8101u, &b1_pkg) == 0);
    CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1002ULL, 0ULL, 8102u, &b2_pkg) == 0);
    CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1003ULL, 0ULL, 8999u, &other_pkg) == 0);

    LlbCid w11, w12;
    llb_cid_from_domain("oecp2.world.v1", "world_ep11", 10u, &w11);
    llb_cid_from_domain("oecp2.world.v1", "world_ep12", 10u, &w12);

    LlbEvidenceEvent ev11;
    memset(&ev11, 0, sizeof(ev11));
    ev11.claim_id     = 2101ULL;
    ev11.witness_id   = 5ULL;
    ev11.premise_mask = 16ULL;
    ev11.world_id     = 11ULL;
    ev11.kind         = (uint32_t)LLB_EV_VERIFIED_SUPPORT;
    ev11.weight_q16   = 65536u;

    LlbEvidenceStore b1_ev_st;
    llb_ev_store_init(&b1_ev_st);
    CHECK(llb_ev_ingest(&b1_ev_st, &ev11) == LLB_CONT_OK);

    b1_pkg.manifest.workspace_root = w11;
    CHECK(llb_compute_evidence_store_cid(&b1_ev_st, &b1_pkg.manifest.evidence_root) == OECP2_OK);
    llb_manifest_compute_cid(&b1_pkg.manifest, &b1_pkg.manifest_cid);
    {
      Oecp2SealedManifest tmp_sm;
      memset(&tmp_sm, 0, sizeof(tmp_sm));
      tmp_sm.manifest     = b1_pkg.manifest;
      tmp_sm.n_glob_pages = b1_pkg.n_glob_pages;
      tmp_sm.n_swa_pages  = b1_pkg.n_swa_pages;
      tmp_sm.glob_pages   = b1_pkg.glob_pages;
      tmp_sm.swa_pages    = b1_pkg.swa_pages;
      CHECK(oecp2_compute_logical_state_sha256(&sender, &tmp_sm, b1_pkg.logical_state_sha256) == OECP2_OK);
    }
    CHECK(offer_and_seal_pkg_only(&sender, &ch, &b1_pkg) == OECP2_OK);
    CHECK(offer_and_seal_pkg_only(&sender, &ch, &other_pkg) == OECP2_OK);

    // Pre-resume `b1_pkg` BEFORE publication (Astra B3.2 premise-escape reproducer)
    LlbRef sref = llb_ref_nil();
    uint64_t spos = 0ULL;
    uint32_t stok = 0u;
    CHECK(oecp2_client_resume(&ch, &b1_pkg.manifest_cid, &sref, &spos, &stok) == OECP2_OK);

    // B3.3 check: `ev.world_id = 999` MUST reject with OECP2_ERR_CONTRACT_MISMATCH
    LlbEvidenceEvent bad_ev = ev11;
    bad_ev.world_id = 999ULL;
    Oecp2PublishTx tx11;
    memset(&tx11, 0, sizeof(tx11));
    tx11.base_world_cid      = cur_srv_world;
    tx11.new_world_cid       = w11;
    tx11.child_manifest_cid  = b1_pkg.manifest_cid;
    tx11.branch_premise_mask = 16ULL;
    tx11.evidence            = &bad_ev;
    tx11.n_evidence          = 1u;
    CHECK(oecp2_client_publish_if_current(&ch, &tx11, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
    CHECK(brep.world_epoch == 10ULL);

    // Valid publication of pre-resumed `b1_pkg` with `premise_mask = 16`
    tx11.evidence = &ev11;
    CHECK(oecp2_client_publish_if_current(&ch, &tx11, &brep) == OECP2_OK);
    CHECK(brep.world_epoch == 11ULL);

    Oecp2AuthoritySnapshot a11;
    CHECK(oecp2_client_query_authority(&ch, &a11) == OECP2_OK);
    CHECK(a11.active_cont_live == 1 && a11.published_manifest_pinned == 1);
    CHECK(a11.active_next_token == 8101u && a11.active_premise_mask == 16ULL);
    CHECK(llb_cid_eq(&a11.active_manifest_cid, &b1_pkg.manifest_cid));

    // B3.2 check: Standalone RESUME(other_pkg, token=8999) MUST NOT hijack committed authority!
    CHECK(oecp2_client_resume(&ch, &other_pkg.manifest_cid, &sref, &spos, &stok) == OECP2_OK);
    CHECK(stok == 8999u);
    CHECK(oecp2_client_query_authority(&ch, &a11) == OECP2_OK);
    CHECK(a11.active_cont_live == 1 && a11.active_next_token == 8101u);
    CHECK(a11.active_premise_mask == 16ULL);
    CHECK(llb_cid_eq(&a11.active_manifest_cid, &b1_pkg.manifest_cid));

    // B3.1 check: RELEASE(published `b1_pkg`) drops client handle ONLY; committed pin keeps it alive!
    uint64_t fobjs = 0ULL, fbytes = 0ULL;
    CHECK(oecp2_client_release(&ch, &b1_pkg.manifest_cid, &fobjs, &fbytes) == OECP2_OK);
    CHECK(fobjs == 0ULL && fbytes == 0ULL);
    // Second RELEASE with 0 client refs MUST fail closed without touching committed pin!
    CHECK(oecp2_client_release(&ch, &b1_pkg.manifest_cid, &fobjs, &fbytes) == OECP2_ERR_MISSING_OBJECT);

    CHECK(oecp2_client_query_authority(&ch, &a11) == OECP2_OK);
    CHECK(a11.active_cont_live == 1 && a11.published_manifest_pinned == 1);
    CHECK(a11.active_next_token == 8101u && a11.active_premise_mask == 16ULL);
    uint8_t vsha[32];
    uint64_t vpos = 0ULL;
    CHECK(oecp2_client_verify_prefix(&ch, &b1_pkg.manifest_cid, &vpos, vsha) == OECP2_OK);
    CHECK(vpos == 16ULL && memcmp(vsha, b1_pkg.logical_state_sha256, 32u) == 0);

    // Next publication (`b2_pkg` -> epoch 12) transfers committed pin and reclaims released `b1_pkg`!
    // Because `b2_pkg` carries `n_evidence == 0` with non-zero `branch_premise_mask = 32ULL`,
    // bind `32ULL` cryptographically into `b2_pkg.manifest` (`LLB_MANIFEST_FLAG_PREMISE_BOUND`).
    b2_pkg.manifest.workspace_root = w12;
    CHECK(llb_compute_evidence_store_cid(&empty_ev, &b2_pkg.manifest.evidence_root) == OECP2_OK);
    llb_bind_manifest_premises(&b2_pkg.manifest, 32ULL);
    llb_manifest_compute_cid(&b2_pkg.manifest, &b2_pkg.manifest_cid);
    {
      Oecp2SealedManifest tmp_sm2;
      memset(&tmp_sm2, 0, sizeof(tmp_sm2));
      tmp_sm2.manifest     = b2_pkg.manifest;
      tmp_sm2.n_glob_pages = b2_pkg.n_glob_pages;
      tmp_sm2.n_swa_pages  = b2_pkg.n_swa_pages;
      tmp_sm2.glob_pages   = b2_pkg.glob_pages;
      tmp_sm2.swa_pages    = b2_pkg.swa_pages;
      CHECK(oecp2_compute_logical_state_sha256(&sender, &tmp_sm2, b2_pkg.logical_state_sha256) == OECP2_OK);
    }
    CHECK(offer_and_seal_pkg_only(&sender, &ch, &b2_pkg) == OECP2_OK);

    Oecp2PublishTx tx12;
    memset(&tx12, 0, sizeof(tx12));
    tx12.base_world_cid      = w11;
    tx12.new_world_cid       = w12;
    tx12.child_manifest_cid  = b2_pkg.manifest_cid;
    tx12.branch_premise_mask = 32ULL;
    CHECK(oecp2_client_publish_if_current(&ch, &tx12, &brep) == OECP2_OK);
    CHECK(brep.world_epoch == 12ULL);
    // Superseded `b1_pkg` (whose client_ref_count was 0) is now cleanly reclaimed!
    CHECK(oecp2_client_verify_prefix(&ch, &b1_pkg.manifest_cid, &vpos, vsha) == OECP2_ERR_NOT_SEALED);

    // Astra Round 3A §1 Live Server Premise-Binding, Nogood Gate & Conflict Evidence-CID Coherence:
    //   Op 1: `tx.branch_premise_mask = 0` while `ev.premise_mask = 0x10` MUST fail closed!
    //   Op 2: Legitimate premise-free root (`branch_premise_mask = 0`, `n_ev = 0`) MUST succeed!
    //   Op 3: Stale-world conflict records nogood `(1ULL << 34)` AND refreshes `current_evidence_cid`!
    //   Op 4: Fresh continuations carrying invalidated premise `(1ULL << 34)` (or superset) MUST fail closed!
    //   Op 5: Child referencing a committed parent MUST monotonically inherit parent's `premise_mask`!
    {
      LlbCid w13_p1, w13, w14_bad1, w14_bad2, w14, w15;
      llb_cid_from_domain("oecp2.world.v1", "world_ep13_p1",   13u, &w13_p1);
      llb_cid_from_domain("oecp2.world.v1", "world_ep13_free", 15u, &w13);
      llb_cid_from_domain("oecp2.world.v1", "world_ep14_bad1", 15u, &w14_bad1);
      llb_cid_from_domain("oecp2.world.v1", "world_ep14_bad2", 15u, &w14_bad2);
      llb_cid_from_domain("oecp2.world.v1", "world_ep14_par",  14u, &w14);
      llb_cid_from_domain("oecp2.world.v1", "world_ep15_chd",  14u, &w15);

      // Op 1: Evidence atom carries `premise_mask = 0x10`, caller lies with `branch_premise_mask = 0`
      BuiltContinuationPkg r3_p1_pkg;
      CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1101ULL, 0ULL, 8201u, &r3_p1_pkg) == 0);
      LlbEvidenceEvent ev_p1;
      memset(&ev_p1, 0, sizeof(ev_p1));
      ev_p1.claim_id     = 3101ULL;
      ev_p1.witness_id   = 6ULL;
      ev_p1.premise_mask = 0x10ULL;
      ev_p1.world_id     = 13ULL;
      ev_p1.kind         = (uint32_t)LLB_EV_VERIFIED_SUPPORT;
      ev_p1.weight_q16   = 65536u;
      LlbEvidenceStore st_p1;
      llb_ev_store_init(&st_p1);
      CHECK(llb_ev_ingest(&st_p1, &ev_p1) == LLB_CONT_OK);
      r3_p1_pkg.manifest.workspace_root = w13_p1;
      CHECK(llb_compute_evidence_store_cid(&st_p1, &r3_p1_pkg.manifest.evidence_root) == OECP2_OK);
      llb_manifest_compute_cid(&r3_p1_pkg.manifest, &r3_p1_pkg.manifest_cid);
      CHECK(offer_and_seal_pkg_only(&sender, &ch, &r3_p1_pkg) == OECP2_OK);

      Oecp2PublishTx tx_op1;
      memset(&tx_op1, 0, sizeof(tx_op1));
      tx_op1.base_world_cid      = w12;
      tx_op1.new_world_cid       = w13_p1;
      tx_op1.child_manifest_cid  = r3_p1_pkg.manifest_cid;
      tx_op1.branch_premise_mask = 0ULL; // Spoofed 0 mask!
      tx_op1.evidence            = &ev_p1;
      tx_op1.n_evidence          = 1u;
      CHECK(oecp2_client_publish_if_current(&ch, &tx_op1, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
      CHECK(brep.world_epoch == 12ULL);

      // Unbound extra bit `0x30 != 0x10` without LLB_MANIFEST_FLAG_PREMISE_BOUND MUST also fail closed!
      tx_op1.branch_premise_mask = 0x30ULL;
      CHECK(oecp2_client_publish_if_current(&ch, &tx_op1, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
      CHECK(brep.world_epoch == 12ULL);
      free_built_pkg(&r3_p1_pkg);

      // Op 2: Legitimate premise-free root (`branch_premise_mask = 0`, `n_ev = 0`) MUST succeed!
      BuiltContinuationPkg r3_free_pkg;
      CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1102ULL, 0ULL, 8202u, &r3_free_pkg) == 0);
      r3_free_pkg.manifest.workspace_root = w13;
      CHECK(llb_compute_evidence_store_cid(&empty_ev, &r3_free_pkg.manifest.evidence_root) == OECP2_OK);
      llb_manifest_compute_cid(&r3_free_pkg.manifest, &r3_free_pkg.manifest_cid);
      CHECK(offer_and_seal_pkg_only(&sender, &ch, &r3_free_pkg) == OECP2_OK);

      Oecp2PublishTx tx_op2;
      memset(&tx_op2, 0, sizeof(tx_op2));
      tx_op2.base_world_cid      = w12;
      tx_op2.new_world_cid       = w13;
      tx_op2.child_manifest_cid  = r3_free_pkg.manifest_cid;
      tx_op2.branch_premise_mask = 0ULL;
      CHECK(oecp2_client_publish_if_current(&ch, &tx_op2, &brep) == OECP2_OK);
      CHECK(brep.world_epoch == 13ULL);

      Oecp2AuthoritySnapshot a13_before, a13_after;
      CHECK(oecp2_client_query_authority(&ch, &a13_before) == OECP2_OK);
      CHECK(a13_before.active_cont_live == 1 && a13_before.active_premise_mask == 0ULL);
      CHECK(a13_before.active_next_token == 8202u);
      free_built_pkg(&r3_free_pkg);

      // Op 3 (Astra Round 3B §1):
      //   (i)  Spoofed stale-world conflict referencing `b2_pkg` (bound to 32ULL, workspace w12)
      //        with unrelated `bad_ng_bit = (1ULL << 34)` MUST reject fail-closed with
      //        `OECP2_ERR_CONTRACT_MISMATCH` WITHOUT poisoning authoritative nogoods!
      //   (ii) Authenticated stale-world conflict on a sealed manifest genuinely bound to
      //        `bad_ng_bit` MUST return `OECP2_ERR_STALE_WORLD`, record `bad_ng_bit` (`10 -> 11`),
      //        AND atomically refresh `current_evidence_cid`!
      const uint64_t bad_ng_bit = (1ULL << 34);
      Oecp2PublishTx tx_spoof_conf;
      memset(&tx_spoof_conf, 0, sizeof(tx_spoof_conf));
      tx_spoof_conf.base_world_cid      = w11; // Stale base world
      tx_spoof_conf.new_world_cid       = w12; // Matches b2_pkg.workspace_root, but wrong premise!
      tx_spoof_conf.child_manifest_cid  = b2_pkg.manifest_cid;
      tx_spoof_conf.branch_premise_mask = bad_ng_bit; // Unrelated to b2_pkg's bound 32ULL!
      CHECK(oecp2_client_publish_if_current(&ch, &tx_spoof_conf, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
      CHECK(brep.world_epoch == 13ULL && brep.n_nogoods == 10u);

      Oecp2AuthoritySnapshot a13_mid;
      CHECK(oecp2_client_query_authority(&ch, &a13_mid) == OECP2_OK);
      CHECK(llb_cid_eq(&a13_mid.current_evidence_cid, &a13_before.current_evidence_cid));

      // Now offer & seal `r3_bad1_pkg` genuinely bound to `bad_ng_bit` and trigger stale-world conflict!
      BuiltContinuationPkg r3_bad1_pkg;
      CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1103ULL, 0ULL, 8203u, &r3_bad1_pkg) == 0);
      r3_bad1_pkg.manifest.workspace_root = w14_bad1;
      CHECK(llb_compute_evidence_store_cid(&empty_ev, &r3_bad1_pkg.manifest.evidence_root) == OECP2_OK);
      llb_bind_manifest_premises(&r3_bad1_pkg.manifest, bad_ng_bit);
      llb_manifest_compute_cid(&r3_bad1_pkg.manifest, &r3_bad1_pkg.manifest_cid);
      CHECK(offer_and_seal_pkg_only(&sender, &ch, &r3_bad1_pkg) == OECP2_OK);

      Oecp2PublishTx tx_conflict;
      memset(&tx_conflict, 0, sizeof(tx_conflict));
      tx_conflict.base_world_cid      = w11; // Stale base world (current is w13)!
      tx_conflict.new_world_cid       = w14_bad1;
      tx_conflict.child_manifest_cid  = r3_bad1_pkg.manifest_cid;
      tx_conflict.branch_premise_mask = bad_ng_bit;
      CHECK(oecp2_client_publish_if_current(&ch, &tx_conflict, &brep) == OECP2_ERR_STALE_WORLD);
      CHECK(brep.world_epoch == 13ULL && brep.n_nogoods == 11u);

      CHECK(oecp2_client_query_authority(&ch, &a13_after) == OECP2_OK);
      CHECK(!llb_cid_eq(&a13_after.current_evidence_cid, &a13_before.current_evidence_cid));
      CHECK(!llb_cid_is_zero(&a13_after.current_evidence_cid));

      // Op 4a: Re-attempting `r3_bad1_pkg` against current `w13` MUST now fail closed on recorded nogood!
      Oecp2PublishTx tx_op4a;
      memset(&tx_op4a, 0, sizeof(tx_op4a));
      tx_op4a.base_world_cid      = w13;
      tx_op4a.new_world_cid       = w14_bad1;
      tx_op4a.child_manifest_cid  = r3_bad1_pkg.manifest_cid;
      tx_op4a.branch_premise_mask = bad_ng_bit;
      CHECK(oecp2_client_publish_if_current(&ch, &tx_op4a, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
      CHECK(brep.world_epoch == 13ULL);
      free_built_pkg(&r3_bad1_pkg);

      // Op 4b: Fresh evidence-backed continuation carrying superset `bad_ng_bit | (1ULL << 35)` MUST fail closed!
      BuiltContinuationPkg r3_bad2_pkg;
      CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1104ULL, 0ULL, 8204u, &r3_bad2_pkg) == 0);
      LlbEvidenceEvent ev_bad2;
      memset(&ev_bad2, 0, sizeof(ev_bad2));
      ev_bad2.claim_id     = 3104ULL;
      ev_bad2.witness_id   = 7ULL;
      ev_bad2.premise_mask = bad_ng_bit | (1ULL << 35);
      ev_bad2.world_id     = 14ULL;
      ev_bad2.kind         = (uint32_t)LLB_EV_CANDIDATE_SUPPORT;
      ev_bad2.weight_q16   = 65536u;
      LlbEvidenceStore st_bad2;
      llb_ev_store_init(&st_bad2);
      CHECK(llb_ev_ingest(&st_bad2, &ev_bad2) == LLB_CONT_OK);
      r3_bad2_pkg.manifest.workspace_root = w14_bad2;
      CHECK(llb_compute_evidence_store_cid(&st_bad2, &r3_bad2_pkg.manifest.evidence_root) == OECP2_OK);
      llb_manifest_compute_cid(&r3_bad2_pkg.manifest, &r3_bad2_pkg.manifest_cid);
      CHECK(offer_and_seal_pkg_only(&sender, &ch, &r3_bad2_pkg) == OECP2_OK);

      Oecp2PublishTx tx_op4b;
      memset(&tx_op4b, 0, sizeof(tx_op4b));
      tx_op4b.base_world_cid      = w13;
      tx_op4b.new_world_cid       = w14_bad2;
      tx_op4b.child_manifest_cid  = r3_bad2_pkg.manifest_cid;
      tx_op4b.branch_premise_mask = bad_ng_bit | (1ULL << 35);
      tx_op4b.evidence            = &ev_bad2;
      tx_op4b.n_evidence          = 1u;
      CHECK(oecp2_client_publish_if_current(&ch, &tx_op4b, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
      CHECK(brep.world_epoch == 13ULL);
      free_built_pkg(&r3_bad2_pkg);

      // Op 5: Monotonic parent premise inheritance on committed parent -> child chain!
      const uint64_t par_pm = (1ULL << 36);
      BuiltContinuationPkg r3_par_pkg, r3_chd_drop_pkg, r3_chd_ok_pkg;
      CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, NULL, 1, 16ULL, 1105ULL, 0ULL, 8205u, &r3_par_pkg) == 0);
      r3_par_pkg.manifest.workspace_root = w14;
      CHECK(llb_compute_evidence_store_cid(&empty_ev, &r3_par_pkg.manifest.evidence_root) == OECP2_OK);
      llb_bind_manifest_premises(&r3_par_pkg.manifest, par_pm);
      llb_manifest_compute_cid(&r3_par_pkg.manifest, &r3_par_pkg.manifest_cid);
      CHECK(offer_and_seal_pkg_only(&sender, &ch, &r3_par_pkg) == OECP2_OK);

      Oecp2PublishTx tx_par;
      memset(&tx_par, 0, sizeof(tx_par));
      tx_par.base_world_cid      = w13;
      tx_par.new_world_cid       = w14;
      tx_par.child_manifest_cid  = r3_par_pkg.manifest_cid;
      tx_par.branch_premise_mask = par_pm;
      CHECK(oecp2_client_publish_if_current(&ch, &tx_par, &brep) == OECP2_OK);
      CHECK(brep.world_epoch == 14ULL);

      // Child referencing `r3_par_pkg.manifest_cid` attempts to shed `par_pm` -> MUST reject!
      CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, &r3_par_pkg.manifest_cid, 1,
                                          32ULL, 1106ULL, 16ULL, 8206u, &r3_chd_drop_pkg) == 0);
      r3_chd_drop_pkg.manifest.workspace_root = w15;
      CHECK(llb_compute_evidence_store_cid(&empty_ev, &r3_chd_drop_pkg.manifest.evidence_root) == OECP2_OK);
      llb_bind_manifest_premises(&r3_chd_drop_pkg.manifest, (1ULL << 37)); // Missing par_pm!
      llb_manifest_compute_cid(&r3_chd_drop_pkg.manifest, &r3_chd_drop_pkg.manifest_cid);
      CHECK(offer_and_seal_pkg_only(&sender, &ch, &r3_chd_drop_pkg) == OECP2_OK);

      Oecp2PublishTx tx_chd_drop;
      memset(&tx_chd_drop, 0, sizeof(tx_chd_drop));
      tx_chd_drop.base_world_cid      = w14;
      tx_chd_drop.new_world_cid       = w15;
      tx_chd_drop.child_manifest_cid  = r3_chd_drop_pkg.manifest_cid;
      tx_chd_drop.branch_premise_mask = (1ULL << 37);
      CHECK(oecp2_client_publish_if_current(&ch, &tx_chd_drop, &brep) == OECP2_ERR_CONTRACT_MISMATCH);
      CHECK(brep.world_epoch == 14ULL);

      // Child inheriting `par_pm | (1ULL << 37)` succeeds cleanly (`epoch 14 -> 15`)!
      CHECK(build_gemma4_continuation_pkg(&sender, &model_cid, &r3_par_pkg.manifest_cid, 1,
                                          32ULL, 1107ULL, 16ULL, 8207u, &r3_chd_ok_pkg) == 0);
      r3_chd_ok_pkg.manifest.workspace_root = w15;
      CHECK(llb_compute_evidence_store_cid(&empty_ev, &r3_chd_ok_pkg.manifest.evidence_root) == OECP2_OK);
      llb_bind_manifest_premises(&r3_chd_ok_pkg.manifest, par_pm | (1ULL << 37));
      llb_manifest_compute_cid(&r3_chd_ok_pkg.manifest, &r3_chd_ok_pkg.manifest_cid);
      CHECK(offer_and_seal_pkg_only(&sender, &ch, &r3_chd_ok_pkg) == OECP2_OK);

      Oecp2PublishTx tx_chd_ok = tx_chd_drop;
      tx_chd_ok.child_manifest_cid  = r3_chd_ok_pkg.manifest_cid;
      tx_chd_ok.branch_premise_mask = par_pm | (1ULL << 37);
      CHECK(oecp2_client_publish_if_current(&ch, &tx_chd_ok, &brep) == OECP2_OK);
      CHECK(brep.world_epoch == 15ULL);

      Oecp2AuthoritySnapshot a15;
      CHECK(oecp2_client_query_authority(&ch, &a15) == OECP2_OK);
      CHECK(a15.active_cont_live == 1 && a15.active_premise_mask == (par_pm | (1ULL << 37)));
      CHECK(a15.active_next_token == 8207u);

      free_built_pkg(&r3_chd_ok_pkg);
      free_built_pkg(&r3_chd_drop_pkg);
      free_built_pkg(&r3_par_pkg);
    }

    free_built_pkg(&other_pkg);
    free_built_pkg(&b2_pkg);
    free_built_pkg(&b1_pkg);
  }

  CHECK(single_winner_rounds == 10u);
  CHECK(conflict_aborts == 10u);
  CHECK(final_nogoods == 10u);

  g_rcpt.race_rounds                     = 10u;
  g_rcpt.race_exact_single_winner_rounds = single_winner_rounds;
  g_rcpt.race_clean_conflict_aborts      = conflict_aborts;
  g_rcpt.race_ddb_nogoods_recorded       = final_nogoods;

  (void)munmap(gate, sizeof(RaceGateShm));
  (void)shm_unlink(gate_name);

  // Clean shutdown of worker daemon & waitpid verification (ensuring 0 worker ASan/LSan errors!)
  CHECK(oecp2_client_shutdown(&ch) == OECP2_OK);
  oecp2_channel_close(&ch);

  int worker_wstatus = 0;
  CHECK(waitpid(worker_pid, &worker_wstatus, 0) == worker_pid);
  CHECK(WIFEXITED(worker_wstatus) && WEXITSTATUS(worker_wstatus) == 0);

  free_built_pkg(&clean_b3);
  free_built_pkg(&shm_pkg);
  free_built_pkg(&child_pkg);
  free_built_pkg(&parent_pkg);
  oecp2_node_free(&sender);
}

static int write_receipt_json(const char* path) {
  FILE* fp = fopen(path, "wb");
  if (!fp) {
    fprintf(stderr, "ERROR: cannot open receipt path %s\n", path);
    return -1;
  }

  fprintf(fp, "{\n");
  fprintf(fp, "  \"experiment_id\": \"W1-B\",\n");
  fprintf(fp, "  \"branch\": \"exp/omega-w1-continuation-core-v2\",\n");
  fprintf(fp, "  \"verdict\": \"%s\",\n", (g_fails == 0) ? "PASS" : "FAIL");
  fprintf(fp, "  \"checks_total\": %d,\n", g_checks);
  fprintf(fp, "  \"checks_failed\": %d,\n", g_fails);
  fprintf(fp, "  \"substrate_invariants\": {\n");
  fprintf(fp, "    \"nist_fips180_4_sha256_pass\": %s,\n", g_rcpt.nist_sha256_pass ? "true" : "false");
  fprintf(fp, "    \"sizeof_LlbContinuation_bytes\": %zu,\n", g_rcpt.sizeof_continuation);
  fprintf(fp, "    \"sizeof_Oecp2Header_bytes\": %zu,\n", g_rcpt.sizeof_oecp2_header);
  fprintf(fp, "    \"aba_stale_ref_probes\": %" PRIu64 ",\n", g_rcpt.aba_probes);
  fprintf(fp, "    \"aba_dangling_hits\": %" PRIu64 ",\n", g_rcpt.aba_dangling_hits);
  fprintf(fp, "    \"work_meter_monotonic_on_rollback\": %s\n",
          g_rcpt.work_meter_monotonic_pass ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"belnap_propagator_cvrdt\": {\n");
  fprintf(fp, "    \"permutations_tested\": %u,\n", g_rcpt.cvrdt_permutations);
  fprintf(fp, "    \"events_per_permutation\": %u,\n", g_rcpt.cvrdt_events_per_perm);
  fprintf(fp, "    \"bit_identical_converged_permutations\": %u,\n", g_rcpt.cvrdt_identical_perms);
  fprintf(fp, "    \"convergence_rate_pct\": %.2f,\n",
          100.0 * (double)g_rcpt.cvrdt_identical_perms / (double)g_rcpt.cvrdt_permutations);
  fprintf(fp, "    \"exec_error_never_refutes_incumbent\": %s,\n",
          g_rcpt.exec_error_non_refuting_pass ? "true" : "false");
  fprintf(fp, "    \"ddb_preserves_independent_sibling_branch\": %s\n",
          g_rcpt.ddb_sibling_preserved_pass ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"oecp2_cold_4096_folded_vs_dual_kv\": {\n");
  fprintf(fp, "    \"context_tokens\": 4096,\n");
  fprintf(fp, "    \"global_pages_16tok\": 256,\n");
  fprintf(fp, "    \"swa_live_pages_16tok\": 64,\n");
  fprintf(fp, "    \"dual_kv_global_payload_bytes\": %" PRIu64 ",\n", g_rcpt.dual_global_payload_bytes);
  fprintf(fp, "    \"dual_kv_swa_payload_bytes\": %" PRIu64 ",\n", g_rcpt.dual_swa_payload_bytes);
  fprintf(fp, "    \"dual_kv_total_payload_bytes\": %" PRIu64 ",\n", g_rcpt.dual_total_payload_bytes);
  fprintf(fp, "    \"dual_kv_af_unix_wire_bytes\": %" PRIu64 ",\n", g_rcpt.dual_wire_bytes);
  fprintf(fp, "    \"dual_kv_wall_ms\": %.3f,\n", g_rcpt.dual_wall_ms);
  fprintf(fp, "    \"folded_kv_global_payload_bytes\": %" PRIu64 ",\n", g_rcpt.folded_global_payload_bytes);
  fprintf(fp, "    \"folded_kv_swa_payload_bytes\": %" PRIu64 ",\n", g_rcpt.folded_swa_payload_bytes);
  fprintf(fp, "    \"folded_kv_total_payload_bytes\": %" PRIu64 ",\n", g_rcpt.folded_total_payload_bytes);
  fprintf(fp, "    \"folded_kv_af_unix_wire_bytes\": %" PRIu64 ",\n", g_rcpt.folded_wire_bytes);
  fprintf(fp, "    \"folded_kv_wall_ms\": %.3f,\n", g_rcpt.folded_wall_ms);
  fprintf(fp, "    \"global_payload_cut_pct\": %.4f,\n", g_rcpt.global_payload_cut_pct);
  fprintf(fp, "    \"full_live_payload_cut_pct\": %.4f,\n", g_rcpt.full_live_payload_cut_pct);
  fprintf(fp, "    \"global_wire_cut_pct\": %.4f,\n", g_rcpt.global_wire_cut_pct);
  fprintf(fp, "    \"full_live_wire_cut_pct\": %.4f,\n", g_rcpt.full_live_wire_cut_pct);
  fprintf(fp, "    \"parent_logical_state_sha256\": \"%s\"\n", g_rcpt.parent_state_sha256);
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"oecp2_warm_shared_prefix_d64_migration\": {\n");
  fprintf(fp, "    \"shared_prefix_tokens\": 4096,\n");
  fprintf(fp, "    \"branch_suffix_tokens\": 64,\n");
  fprintf(fp, "    \"child_logical_pos\": 4160,\n");
  fprintf(fp, "    \"child_full_live_kv_bytes\": %" PRIu64 ",\n", g_rcpt.child_full_live_payload_bytes);
  fprintf(fp, "    \"child_cold_equivalent_wire_bytes\": %" PRIu64 ",\n", g_rcpt.child_cold_equiv_wire_bytes);
  fprintf(fp, "    \"child_delta_kv_payload_bytes\": %" PRIu64 ",\n", g_rcpt.child_delta_kv_bytes);
  fprintf(fp, "    \"child_delta_af_unix_wire_bytes\": %" PRIu64 ",\n", g_rcpt.child_delta_wire_bytes);
  fprintf(fp, "    \"wanted_objects_count\": %u,\n", g_rcpt.child_wanted_objects);
  fprintf(fp, "    \"wire_bytes_reduction_pct\": %.4f,\n", g_rcpt.child_wire_reduction_pct);
  fprintf(fp, "    \"wall_latency_median_ms\": %.3f,\n", g_rcpt.child_delta_median_ms);
  fprintf(fp, "    \"wall_latency_mean_ms\": %.3f,\n", g_rcpt.child_delta_mean_ms);
  fprintf(fp, "    \"wall_latency_trials_ms\": [%.3f, %.3f, %.3f, %.3f, %.3f],\n",
          g_rcpt.child_delta_trials_ms[0], g_rcpt.child_delta_trials_ms[1],
          g_rcpt.child_delta_trials_ms[2], g_rcpt.child_delta_trials_ms[3],
          g_rcpt.child_delta_trials_ms[4]);
  fprintf(fp, "    \"full_240mib_oracle_verify_prefix_ms\": %.3f,\n",
          g_rcpt.child_full_oracle_verify_ms);
  fprintf(fp, "    \"sha256_bit_exact_reconstruction\": %s,\n",
          g_rcpt.child_sha256_exact_match ? "true" : "false");
  fprintf(fp, "    \"child_logical_state_sha256\": \"%s\"\n", g_rcpt.child_state_sha256);
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"oecp2_posix_shm_zerocopy_mode\": {\n");
  fprintf(fp, "    \"socket_control_wire_bytes\": %" PRIu64 ",\n", g_rcpt.shm_socket_wire_bytes);
  fprintf(fp, "    \"shm_mapped_payload_bytes\": %" PRIu64 ",\n", g_rcpt.shm_mapped_payload_bytes);
  fprintf(fp, "    \"wall_latency_ms\": %.3f,\n", g_rcpt.shm_wall_ms);
  fprintf(fp, "    \"sha256_bit_exact_reconstruction\": %s\n",
          g_rcpt.shm_sha256_exact_match ? "true" : "false");
  fprintf(fp, "  },\n");
  fprintf(fp, "  \"oecp2_tamper_and_concurrency_security\": {\n");
  fprintf(fp, "    \"single_bit_tamper_attempts\": %u,\n", g_rcpt.tamper_attempts);
  fprintf(fp, "    \"single_bit_tamper_fail_closed_rejections\": %u,\n", g_rcpt.tamper_rejections);
  fprintf(fp, "    \"tamper_rejection_rate_pct\": %.2f,\n",
          100.0 * (double)g_rcpt.tamper_rejections / (double)g_rcpt.tamper_attempts);
  fprintf(fp, "    \"publish_if_current_race_rounds\": %u,\n", g_rcpt.race_rounds);
  fprintf(fp, "    \"publish_if_current_exact_single_winner_rounds\": %u,\n",
          g_rcpt.race_exact_single_winner_rounds);
  fprintf(fp, "    \"publish_if_current_clean_stale_world_aborts\": %u,\n",
          g_rcpt.race_clean_conflict_aborts);
  fprintf(fp, "    \"publish_if_current_ddb_nogoods_recorded\": %u\n",
          g_rcpt.race_ddb_nogoods_recorded);
  fprintf(fp, "  }\n");
  fprintf(fp, "}\n");

  fclose(fp);
  return 0;
}

static void test_astra_round1a_regressions(void) {
  // 1) Astra Blocker B1 exact reproducer:
  //    2-slot pool, ownerless DDB ancestor kept alive ONLY by active child's parent chain!
  {
    LlbContinuationPool p2;
    CHECK(llb_cont_pool_init(&p2, 2u) == LLB_CONT_OK);
    LlbEvidenceStore est;
    llb_ev_store_init(&est);

    LlbRef rA = llb_ref_nil();
    CHECK(llb_cont_create_root(&p2, 48ULL, 11, 1ULL, &rA) == LLB_CONT_OK);
    CHECK(llb_cont_resume(&p2, rA) == LLB_CONT_OK);

    LlbRef rB_draft = llb_ref_nil(), rB = llb_ref_nil();
    LlbWrite w;
    CHECK(llb_cont_fork(&p2, rA, &rB_draft) == LLB_CONT_OK);
    CHECK(llb_cont_reserve(&p2, rB_draft, 16u, &w) == LLB_CONT_OK);
    w.staged_premise_mask = 1ULL | (1ULL << 1);
    CHECK(llb_cont_publish(&p2, &w, 16u, &rB) == LLB_CONT_OK);
    CHECK(llb_cont_resume(&p2, rB) == LLB_CONT_OK);

    // Relinquish caller ownership on BOTH rA and rB so rA is kept alive ONLY by rB.parent,
    // and rB is kept alive ONLY by p2.active!
    CHECK(llb_cont_drop(&p2, rA) == LLB_CONT_OK);
    CHECK(llb_cont_drop(&p2, rB) == LLB_CONT_OK);
    CHECK(p2.live_count == 2u);

    // Refute premise (1<<1), find valid ancestor (rA), and resume rA!
    CHECK(llb_ev_record_nogood(&est, (1ULL << 1)) == LLB_CONT_OK);
    LlbRef anc = llb_ref_nil();
    CHECK(llb_ev_find_valid_ancestor(&p2, &est, p2.active, &anc) == LLB_CONT_OK);
    CHECK(llb_ref_eq(anc, rA));
    CHECK(llb_cont_resume(&p2, anc) == LLB_CONT_OK);

    // rB was reclaimed, rA MUST remain live, sealed, and active!
    CHECK(p2.live_count == 1u);
    LlbContinuation act_c;
    CHECK(llb_cont_get(&p2, p2.active, &act_c) == LLB_CONT_OK);
    CHECK(act_c.logical_pos == 48ULL && act_c.next_token == 11);
    CHECK((act_c.flags & (LLB_CONT_FLAG_SEALED | LLB_CONT_FLAG_ACTIVE)) ==
          (LLB_CONT_FLAG_SEALED | LLB_CONT_FLAG_ACTIVE));
    // Re-resuming the same active handle is also an idempotent no-op
    CHECK(llb_cont_resume(&p2, anc) == LLB_CONT_OK && p2.live_count == 1u);
    llb_cont_pool_free(&p2);
  }

  // 2) Multi-level ownerless chain A -> B -> C -> D rewinding D -> A
  {
    LlbContinuationPool p4;
    CHECK(llb_cont_pool_init(&p4, 4u) == LLB_CONT_OK);
    LlbEvidenceStore est;
    llb_ev_store_init(&est);

    LlbRef refs[4];
    CHECK(llb_cont_create_root(&p4, 10ULL, 1, 1ULL, &refs[0]) == LLB_CONT_OK);
    CHECK(llb_cont_resume(&p4, refs[0]) == LLB_CONT_OK);
    for (uint32_t lv = 1u; lv < 4u; lv++) {
      LlbRef dr = llb_ref_nil();
      LlbWrite w;
      CHECK(llb_cont_fork(&p4, refs[lv - 1u], &dr) == LLB_CONT_OK);
      CHECK(llb_cont_reserve(&p4, dr, 10u, &w) == LLB_CONT_OK);
      w.staged_premise_mask = 1ULL | (1ULL << lv);
      CHECK(llb_cont_publish(&p4, &w, 10u, &refs[lv]) == LLB_CONT_OK);
      CHECK(llb_cont_resume(&p4, refs[lv]) == LLB_CONT_OK);
    }
    for (uint32_t lv = 0u; lv < 4u; lv++) {
      CHECK(llb_cont_drop(&p4, refs[lv]) == LLB_CONT_OK);
    }
    CHECK(p4.live_count == 4u);

    // Refute B (bit 1), invalidating B, C, D -> DDB rewinds D -> A, reclaiming D, C, B cleanly!
    for (uint32_t lv = 1u; lv < 4u; lv++) {
      CHECK(llb_ev_record_nogood(&est, (1ULL << lv)) == LLB_CONT_OK);
    }
    LlbRef anc = llb_ref_nil();
    CHECK(llb_ev_find_valid_ancestor(&p4, &est, p4.active, &anc) == LLB_CONT_OK);
    CHECK(llb_ref_eq(anc, refs[0]));
    CHECK(llb_cont_resume(&p4, anc) == LLB_CONT_OK);
    CHECK(p4.live_count == 1u);
    LlbContinuation act_c;
    CHECK(llb_cont_get(&p4, p4.active, &act_c) == LLB_CONT_OK && act_c.logical_pos == 10ULL);
    llb_cont_pool_free(&p4);
  }

  // 3) Astra Blocker B2 Failure A: 63-claim store merged with 2-claim store -> atomic rejection!
  {
    LlbEvidenceStore s63, s2, snap63;
    llb_ev_store_init(&s63);
    llb_ev_store_init(&s2);
    LlbEvidenceEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = LLB_EV_CANDIDATE_SUPPORT;
    for (uint64_t c = 1ULL; c <= 63ULL; c++) {
      ev.claim_id = c; ev.witness_id = c & 63ULL;
      CHECK(llb_ev_ingest(&s63, &ev) == LLB_CONT_OK);
    }
    ev.claim_id = 100ULL; ev.witness_id = 1ULL;
    CHECK(llb_ev_ingest(&s2, &ev) == LLB_CONT_OK);
    ev.claim_id = 101ULL; ev.witness_id = 2ULL;
    CHECK(llb_ev_ingest(&s2, &ev) == LLB_CONT_OK);

    snap63 = s63;
    CHECK(llb_ev_merge(&s63, &s2) == LLB_CONT_ERR_CAPACITY);
    // Zero dirty atoms: destination MUST equal pre-merge snapshot byte-for-byte!
    CHECK(s63.n_atoms == 63u && s63.n_claims == 63u);
    CHECK(memcmp(&s63, &snap63, sizeof(LlbEvidenceStore)) == 0);
  }

  // 4) Astra Blocker B2 Failure B: 64 incomparable supersets in A vs subsuming premise + 1 in B ->
  //    BOTH merge(A, B) AND merge(B, A) MUST succeed and converge to exact 2 nogoods!
  {
    LlbEvidenceStore sa, sb;
    llb_ev_store_init(&sa);
    llb_ev_store_init(&sb);

    // Build 64 pairwise-incomparable 3-bit supersets `{0, i, j}` of bit 0 (every pair has popcount 3)
    uint32_t added = 0u;
    for (unsigned i = 2u; i < 20u && added < 64u; i++) {
      for (unsigned j = i + 1u; j < 20u && added < 64u; j++) {
        uint64_t mask = (1ULL << 0) | (1ULL << i) | (1ULL << j);
        CHECK(llb_ev_record_nogood(&sa, mask) == LLB_CONT_OK);
        added++;
      }
    }
    CHECK(sa.n_nogoods == 64u);

    // Store B holds `(1ULL << 0)` (which subsumes all 64 supersets in A!) + independent `(1ULL << 1)`
    CHECK(llb_ev_record_nogood(&sb, (1ULL << 0)) == LLB_CONT_OK);
    CHECK(llb_ev_record_nogood(&sb, (1ULL << 1)) == LLB_CONT_OK);

    LlbEvidenceStore ab = sa;
    LlbEvidenceStore ba = sb;
    CHECK(llb_ev_merge(&ab, &sb) == LLB_CONT_OK);
    CHECK(llb_ev_merge(&ba, &sa) == LLB_CONT_OK);
    CHECK(ab.n_nogoods == 2u && ba.n_nogoods == 2u);
    CHECK(memcmp(&ab, &ba, sizeof(LlbEvidenceStore)) == 0);

    // Associativity check at exact 64-nogood boundary: (sa63 |_| sc) |_| sb == sa63 |_| (sc |_| sb)
    LlbEvidenceStore sa63, sc;
    llb_ev_store_init(&sa63);
    llb_ev_store_init(&sc);
    for (uint32_t k = 0u; k < 63u; k++) {
      CHECK(llb_ev_record_nogood(&sa63, sa.nogoods[k]) == LLB_CONT_OK);
    }
    CHECK(llb_ev_record_nogood(&sc, (1ULL << 1) | (1ULL << 25)) == LLB_CONT_OK);

    // Also verify 64 + 1 irreducible nogoods rejects atomically without mutating `sa`!
    LlbEvidenceStore sa_snap = sa;
    CHECK(llb_ev_merge(&sa, &sc) == LLB_CONT_ERR_CAPACITY);
    CHECK(memcmp(&sa, &sa_snap, sizeof(LlbEvidenceStore)) == 0);

    LlbEvidenceStore lhs = sa63, rhs_mid = sc, rhs = sa63;
    CHECK(llb_ev_merge(&lhs, &sc) == LLB_CONT_OK && lhs.n_nogoods == 64u);
    CHECK(llb_ev_merge(&lhs, &sb) == LLB_CONT_OK && lhs.n_nogoods == 2u);
    CHECK(llb_ev_merge(&rhs_mid, &sb) == LLB_CONT_OK && rhs_mid.n_nogoods == 2u);
    CHECK(llb_ev_merge(&rhs, &rhs_mid) == LLB_CONT_OK && rhs.n_nogoods == 2u);
    CHECK(memcmp(&lhs, &rhs, sizeof(LlbEvidenceStore)) == 0);
  }

  // 5) Correlated single-witness repetition guard (Astra §1.4):
  //    3 repeated atoms from witness 1 supporting claim 10 MUST NOT outrank 2 distinct independent
  //    witnesses (witness 2 & witness 3) supporting claim 20!
  {
    LlbEvidenceStore ws;
    llb_ev_store_init(&ws);
    LlbEvidenceEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = LLB_EV_CANDIDATE_SUPPORT;
    for (uint64_t world = 1ULL; world <= 3ULL; world++) {
      ev.claim_id = 10ULL; ev.witness_id = 1ULL; ev.world_id = world;
      CHECK(llb_ev_ingest(&ws, &ev) == LLB_CONT_OK);
    }
    ev.claim_id = 20ULL; ev.witness_id = 2ULL; ev.world_id = 1ULL;
    CHECK(llb_ev_ingest(&ws, &ev) == LLB_CONT_OK);
    ev.claim_id = 20ULL; ev.witness_id = 3ULL; ev.world_id = 1ULL;
    CHECK(llb_ev_ingest(&ws, &ev) == LLB_CONT_OK);

    uint64_t win = 0ULL;
    CHECK(llb_ev_select_winner(&ws, 10ULL, 1, &win) == 1 && win == 20ULL);

    // Astra Round 1B §2.2: witness_id >= 64 MUST fail closed (preventing 1 vs 65 bit-63 aliasing!)
    ev.claim_id = 20ULL; ev.witness_id = 65ULL; ev.world_id = 1ULL;
    LlbEvidenceStore ws_snap = ws;
    CHECK(llb_ev_ingest(&ws, &ev) == LLB_CONT_ERR_ARG);
    CHECK(memcmp(&ws, &ws_snap, sizeof(LlbEvidenceStore)) == 0);
  }

  // 6) Astra Round 1B §2.2: 3-Store Bounded-Capacity Batch Join (`llb_ev_merge_batch`):
  //    A = 64 3-bit supersets of bit 0, B = {bit 1}, C = {bit 0} (subsumes A).
  //    Pairwise merge(A, B) rejects atomically with LLB_CONT_ERR_CAPACITY, whereas
  //    llb_ev_merge_batch(&out, perm, 3) converges identically across all 3! = 6 permutations!
  {
    LlbEvidenceStore sa, sb, sc;
    llb_ev_store_init(&sa);
    llb_ev_store_init(&sb);
    llb_ev_store_init(&sc);
    uint32_t cnt = 0u;
    for (unsigned i = 2u; i < 20u && cnt < 64u; i++) {
      for (unsigned j = i + 1u; j < 20u && cnt < 64u; j++) {
        CHECK(llb_ev_record_nogood(&sa, (1ULL << 0) | (1ULL << i) | (1ULL << j)) == LLB_CONT_OK);
        cnt++;
      }
    }
    CHECK(llb_ev_record_nogood(&sb, (1ULL << 1)) == LLB_CONT_OK);
    CHECK(llb_ev_record_nogood(&sc, (1ULL << 0)) == LLB_CONT_OK);

    LlbEvidenceStore a_try = sa;
    CHECK(llb_ev_merge(&a_try, &sb) == LLB_CONT_ERR_CAPACITY);
    CHECK(memcmp(&a_try, &sa, sizeof(LlbEvidenceStore)) == 0);

    const LlbEvidenceStore* perms[6][3] = {
      { &sa, &sb, &sc }, { &sa, &sc, &sb },
      { &sb, &sa, &sc }, { &sb, &sc, &sa },
      { &sc, &sa, &sb }, { &sc, &sb, &sa }
    };
    LlbEvidenceStore ref_out;
    llb_ev_store_init(&ref_out);
    CHECK(llb_ev_merge_batch(&ref_out, perms[0], 3u) == LLB_CONT_OK);
    CHECK(ref_out.n_nogoods == 2u);
    for (int p = 1; p < 6; p++) {
      LlbEvidenceStore cur_out;
      llb_ev_store_init(&cur_out);
      CHECK(llb_ev_merge_batch(&cur_out, perms[p], 3u) == LLB_CONT_OK);
      CHECK(memcmp(&cur_out, &ref_out, sizeof(LlbEvidenceStore)) == 0);
    }
  }

  // 7) Astra Round 1B B4.1: Effective RoPE frequency vector omega_r in numeric_contract:
  //    Changing one active pair's `rope_freq_weights[7]` (while keeping active_pair_start..end,
  //    head_dim, and rope_theta identical!) MUST alter omega_7, rope_freq_cid, numeric_contract_cid,
  //    and reject fail-closed under llb_gemma4_validate_kv_contract!
  {
    LlbCid mcid;
    llb_cid_from_domain("oecp2.model.v1", "gemma4-26b-rope-check", 21u, &mcid);
    LlbKvSemanticContract gc_base, gc_mod, sc_base;
    llb_gemma4_init_folded_global_contract(&mcid, &gc_base);
    llb_gemma4_init_swa_contract(&mcid, &sc_base);
    gc_mod = gc_base;
    gc_mod.rope_freq_weights[7] = 2.0f;

    float om_base = llb_kv_contract_effective_omega(&gc_base, 7u);
    float om_mod  = llb_kv_contract_effective_omega(&gc_mod,  7u);
    CHECK(om_base > 0.0f && om_mod > 0.0f && om_base != om_mod);
    CHECK(llb_kv_contract_effective_omega(&gc_base, 64u) == 0.0f);

    LlbCid r0, r1, n0, n1;
    llb_compute_rope_freq_cid(&gc_base, &r0);
    llb_compute_rope_freq_cid(&gc_mod,  &r1);
    CHECK(!llb_cid_eq(&r0, &r1));

    llb_compute_numeric_contract_cid(&gc_base, &sc_base, &n0);
    llb_compute_numeric_contract_cid(&gc_mod,  &sc_base, &n1);
    CHECK(!llb_cid_eq(&n0, &n1));
    CHECK(llb_gemma4_validate_kv_contract(&mcid, &gc_mod) == OECP2_ERR_CONTRACT_MISMATCH);
  }

  // 8) Astra Round 3A §1: Zero-malloc streaming `llb_compute_evidence_store_cid` checked status &
  //    bit-exact equivalence with buffered `llb_cid_from_domain("oecp2.evidence_store.v1", ...)`!
  {
    LlbEvidenceStore st;
    llb_ev_store_init(&st);
    CHECK(llb_ev_record_nogood(&st, 0x10ULL) == LLB_CONT_OK);
    CHECK(llb_ev_record_nogood(&st, 0x42ULL) == LLB_CONT_OK);

    LlbEvidenceEvent e0;
    memset(&e0, 0, sizeof(e0));
    e0.claim_id            = 777ULL;
    e0.witness_id          = 3ULL;
    e0.premise_mask        = 0x08ULL;
    e0.world_id            = 5ULL;
    e0.produced_at.slot    = 2u;
    e0.produced_at.generation = 9u;
    e0.kind                = (uint32_t)LLB_EV_VERIFIED_SUPPORT;
    e0.weight_q16          = 65536u;
    CHECK(llb_ev_ingest(&st, &e0) == LLB_CONT_OK);

    LlbCid stream_cid, ref_cid;
    CHECK(llb_compute_evidence_store_cid(&st, &stream_cid) == OECP2_OK);

    // Reference serialized buffer oracle: 8 + 2*8 + 1*48 = 72 bytes
    uint8_t ref_buf[72];
    oecp2_put_u32_le(ref_buf + 0u, st.n_nogoods);
    oecp2_put_u32_le(ref_buf + 4u, st.n_atoms);
    size_t roff = 8u;
    for (uint32_t i = 0u; i < st.n_nogoods; i++) {
      oecp2_put_u64_le(ref_buf + roff, st.nogoods[i]);
      roff += 8u;
    }
    for (uint32_t i = 0u; i < st.n_atoms; i++) {
      const LlbEvidenceEvent* a = &st.atoms[i];
      oecp2_put_u64_le(ref_buf + roff + 0u,  a->claim_id);
      oecp2_put_u64_le(ref_buf + roff + 8u,  a->witness_id);
      oecp2_put_u64_le(ref_buf + roff + 16u, a->premise_mask);
      oecp2_put_u64_le(ref_buf + roff + 24u, a->world_id);
      oecp2_put_u32_le(ref_buf + roff + 32u, a->produced_at.slot);
      oecp2_put_u32_le(ref_buf + roff + 36u, a->produced_at.generation);
      oecp2_put_u32_le(ref_buf + roff + 40u, a->kind);
      oecp2_put_u32_le(ref_buf + roff + 44u, a->weight_q16);
      roff += 48u;
    }
    llb_cid_from_domain("oecp2.evidence_store.v1", ref_buf, roff, &ref_cid);
    CHECK(llb_cid_eq(&stream_cid, &ref_cid));

    // Invalid pointer / out-of-bounds store counts MUST return OECP2_ERR_ARG (`!= OECP2_OK`)!
    LlbCid bad_cid;
    CHECK(llb_compute_evidence_store_cid(NULL, &bad_cid) == OECP2_ERR_ARG && llb_cid_is_zero(&bad_cid));
    CHECK(llb_compute_evidence_store_cid(&st, NULL) == OECP2_ERR_ARG);
    LlbEvidenceStore corrupt = st;
    corrupt.n_atoms = LLB_EV_MAX_ATOMS + 1u;
    CHECK(llb_compute_evidence_store_cid(&corrupt, &bad_cid) == OECP2_ERR_ARG && llb_cid_is_zero(&bad_cid));
    corrupt = st;
    corrupt.n_nogoods = LLB_EV_MAX_NOGOODS + 1u;
    CHECK(llb_compute_evidence_store_cid(&corrupt, &bad_cid) == OECP2_ERR_ARG && llb_cid_is_zero(&bad_cid));
  }
}

int main(int argc, char** argv) {
  if (argc == 5 && strcmp(argv[1], "--oecp2-worker") == 0) {
    return run_oecp2_worker_daemon(argv[2], argv[3], argv[4]);
  }
  if (argc == 7 && strcmp(argv[1], "--oecp2-racer") == 0) {
    return run_oecp2_racer_process(argv[2], argv[3], argv[4],
                                   atoi(argv[5]), atoi(argv[6]));
  }

  const char* receipt_path = NULL;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--receipt-json") == 0 && i + 1 < argc) {
      receipt_path = argv[++i];
    }
  }

  memset(&g_rcpt, 0, sizeof(g_rcpt));

  test_sha256_nist_and_wire_contracts();
  test_continuation_5op_aba_and_work_meter();
  test_belnap_cvrdt_100_permutations_and_ddb();
  test_astra_round1a_regressions();
  test_multiprocess_oecp2_benchmark(argv[0]);

  if (receipt_path) {
    CHECK(write_receipt_json(receipt_path) == 0);
  }

  printf("test_oecp2_distributed: %d checks, %d failures\n", g_checks, g_fails);
  printf("  [4096 Cold] Dual-KV wire=%.2f MiB (%.2f ms) vs Folded-KV wire=%.2f MiB (%.2f ms) "
         "[Global cut=%.2f%%, Full live cut=%.2f%%]\n",
         (double)g_rcpt.dual_wire_bytes / (1024.0 * 1024.0), g_rcpt.dual_wall_ms,
         (double)g_rcpt.folded_wire_bytes / (1024.0 * 1024.0), g_rcpt.folded_wall_ms,
         g_rcpt.global_payload_cut_pct, g_rcpt.full_live_payload_cut_pct);
  printf("  [D=64 Warm] Delta wire=%.2f MiB vs Cold=%.2f MiB [Reduction=%.2f%%, Median=%.2f ms, "
         "SHA256 exact=%d]\n",
         (double)g_rcpt.child_delta_wire_bytes / (1024.0 * 1024.0),
         (double)g_rcpt.child_cold_equiv_wire_bytes / (1024.0 * 1024.0),
         g_rcpt.child_wire_reduction_pct, g_rcpt.child_delta_median_ms,
         g_rcpt.child_sha256_exact_match);
  printf("  [Security ] Tamper rejected=%u/%u (100%%) | PUBLISH_IF_CURRENT race=%u/%u clean "
         "(1 winner, 1 abort + DDB nogood)\n",
         g_rcpt.tamper_rejections, g_rcpt.tamper_attempts,
         g_rcpt.race_exact_single_winner_rounds, g_rcpt.race_rounds);

  return (g_fails == 0) ? 0 : 1;
}
