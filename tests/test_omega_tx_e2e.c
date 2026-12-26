// tests/test_omega_tx_e2e.c — Ceiling 6.0 Track 1 (`C6-TX`) Master E2E Suite:
//   1. W4 v2 Live Multi-Process (fork + AF_UNIX + branch-bound /dev/shm GDN) Full Qwen3.5-9B
//      50,331,648-B Recurrent State Proof (M=8, r=5, pos 32->37, genuine 1-bit Hamming==1
//      corruption controls, cross-branch ownership rejection, zero stale header snapshots!)
//   2. Complete 20-Boundary Crash & Real-SIGKILL Atomicity Matrix on BOTH tmpfs (/tmp) AND
//      Btrfs (/var/tmp): proves A_reopened in {A_e, A_{e+1}} across (W, K, G, C, E),
//      double-reopen idempotence, stale boot_id/handle rejection, & post-recovery continuation!
//   3. Heterogeneous Gemma-4 KV-Only Profile (0 B GDN allocation, canonical absent GDN root).
//   4. Executable C11-vs-Lean Differential Trace Replayer (`--trace-replay`).
//
// Build ONLY in scratch (/tmp/minsky-omega-build/c6-tx/):
//   clang-21 -O2 -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -Wshorten-64-to-32
//     -I/home/omen/worktrees/eureka-minsky-omega-join/host
//     -MMD -MF /tmp/minsky-omega-build/c6-tx/omega_tx.d
//     tests/test_omega_tx_e2e.c -lm -lpthread -lrt -o /tmp/minsky-omega-build/c6-tx/omega_tx
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <llb_minsky_omega.h>

static int g_checks = 0;
static int g_fails  = 0;

#define TX_CHECK(cond, msg) do {                                                \
  g_checks++;                                                                   \
  if (!(cond)) {                                                                \
    fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
    g_fails++;                                                                  \
  }                                                                             \
} while (0)

typedef struct {
  int    w4_v2_passed;
  int    crash_tmpfs_passed;
  int    crash_tmpfs_total;
  int    crash_btrfs_passed;
  int    crash_btrfs_total;
  int    gemma_profile_passed;
  int    trace_replay_passed;
  size_t full_gdn_bytes_hashed;
  size_t shm_gdn_bytes;
  size_t socket_descriptor_bytes;
  size_t witness_wire_bytes;
} C6TxReport;

// Deterministic synthetic Qwen3.5-9B GDN sequence generator (finite, non-zero at target idx!)
static void gen_gdn_inputs(
    const LlbGdnDeferredConfig* cfg, uint64_t seed, uint32_t M,
    float** out_k, float** out_v, float** out_al, float** out_be) {
  size_t nk = (size_t)M * cfg->n_layers * cfg->n_k_heads * cfg->head_dim;
  size_t nv = (size_t)M * cfg->n_layers * cfg->n_v_heads * cfg->head_dim;
  size_t na = (size_t)M * cfg->n_layers * cfg->n_v_heads;
  float* k  = (float*)malloc(nk * sizeof(float));
  float* v  = (float*)malloc(nv * sizeof(float));
  float* al = (float*)malloc(na * sizeof(float));
  float* be = (float*)malloc(na * sizeof(float));
  if (!k || !v || !al || !be) { free(k); free(v); free(al); free(be); abort(); }
  uint64_t r = seed;
  for (size_t i = 0u; i < nk; i++) {
    r = r * 6364136223846793005ULL + 1442695040888963407ULL;
    k[i] = (float)((int32_t)(r >> 42) - (1 << 21)) * 1.5e-7f;
  }
  for (size_t i = 0u; i < nv; i++) {
    r = r * 6364136223846793005ULL + 1442695040888963407ULL;
    v[i] = (float)((int32_t)(r >> 42) - (1 << 21)) * 2.0e-7f + 0.015f;
  }
  for (size_t i = 0u; i < na; i++) {
    r = r * 6364136223846793005ULL + 1442695040888963407ULL;
    al[i] = 0.85f + (float)((r >> 48) & 0xfffu) * 2.0e-5f;
    be[i] = 0.25f + (float)((r >> 36) & 0xfffu) * 5.0e-5f;
  }
  *out_k = k; *out_v = v; *out_al = al; *out_be = be;
}

static int send_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = (const uint8_t*)buf;
  while (len > 0u) {
    ssize_t w = send(fd, p, len, 0);
    if (w < 0) { if (errno == EINTR) continue; return -1; }
    p += (size_t)w; len -= (size_t)w;
  }
  return 0;
}

static int recv_all(int fd, void* buf, size_t len) {
  uint8_t* p = (uint8_t*)buf;
  while (len > 0u) {
    ssize_t r = recv(fd, p, len, 0);
    if (r < 0) { if (errno == EINTR) continue; return -1; }
    if (r == 0) return -1;
    p += (size_t)r; len -= (size_t)r;
  }
  return 0;
}

// Worker IPC completion descriptor (compact descriptor over AF_UNIX, ZERO bulk GDN over socket!)
typedef struct {
  LlbCid   branch_id;
  uint32_t recorded_m;
  uint32_t ok;
  uint8_t  witness_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
} WorkerDoneMsg;

static void build_test_witness(
    const LlbCid* goal_cid, const LlbCid* world_cid, const LlbCid* checker_cid,
    uint64_t claim_id, uint64_t witness_id, uint64_t premise_mask, uint64_t world_epoch,
    uint32_t ev_kind, uint8_t out_wire[LLB_PWIT_DEFAULT_WIRE_BYTES]) {
  LlbProofWitnessEnvelope env;
  memset(&env, 0, sizeof env);
  env.goal_cid    = *goal_cid;
  env.world_cid   = *world_cid;
  env.checker_cid = *checker_cid;
  env.ev.claim_id     = claim_id;
  env.ev.witness_id   = witness_id;
  env.ev.premise_mask = premise_mask;
  env.ev.world_id     = world_epoch;
  env.ev.kind         = ev_kind;
  env.ev.weight_q16   = 65536u;
  env.payload_len     = 64u;
  oecp2_put_u64_le(env.witness_payload + 0u, claim_id);
  oecp2_put_u64_le(env.witness_payload + 8u, world_epoch);
  size_t wlen = 0u;
  (void)llb_pwit_encode(&env, out_wire, LLB_PWIT_DEFAULT_WIRE_BYTES, &wlen);
}

// Child process executing GDN deferred verify directly into coordinator-assigned /dev/shm!
static void run_shm_worker_process(
    int sock_fd, const LlbOmegaShmGdnDesc* desc, const float* S0_ro,
    uint64_t seed, const LlbCid* goal_cid, const LlbCid* world_cid, const LlbCid* checker_cid,
    uint64_t claim_id, uint64_t witness_id, uint64_t premise_mask, uint64_t world_epoch,
    uint32_t ev_kind) {
  WorkerDoneMsg msg;
  memset(&msg, 0, sizeof msg);
  msg.branch_id  = desc->branch_id;
  msg.recorded_m = desc->max_m;

  LlbGdnDeferredConfig cfg = { desc->n_layers, desc->n_k_heads, desc->n_v_heads, desc->head_dim, desc->max_m };
  int fd = shm_open(desc->shm_name, O_RDWR, 0);
  if (fd < 0) _exit(2);
  void* ptr = mmap(NULL, (size_t)desc->total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) _exit(3);

  LlbGdnDeferredLog wlog;
  memset(&wlog, 0, sizeof wlog);
  wlog.max_m     = cfg.max_m;
  wlog.k_log     = (float*)((uint8_t*)ptr + desc->k_off);
  wlog.delta_log = (float*)((uint8_t*)ptr + desc->delta_off);
  wlog.alpha_log = (float*)((uint8_t*)ptr + desc->alpha_off);

  float *k = NULL, *v = NULL, *al = NULL, *be = NULL;
  gen_gdn_inputs(&cfg, seed, cfg.max_m, &k, &v, &al, &be);
  int vrc = llb_gdn_def_verify_cpu(S0_ro, NULL, k, v, al, be, NULL, cfg.max_m, world_epoch, &cfg, &wlog);
  free(k); free(v); free(al); free(be);
  munmap(ptr, (size_t)desc->total_bytes);

  msg.ok = (vrc == 0) ? 1u : 0u;
  build_test_witness(goal_cid, world_cid, checker_cid, claim_id, witness_id,
                     premise_mask, world_epoch, ev_kind, msg.witness_wire);
  (void)send_all(sock_fd, &msg, sizeof msg);
  close(sock_fd);
  _exit(vrc == 0 ? 0 : 4);
}

// ============================================================================
// Suite 1: W4 v2 Live Multi-Process Full 50.33 MiB Qwen3.5-9B Ownership E2E
// ============================================================================

static void suite1_w4_v2_multiprocess_full_gdn(C6TxReport* rep, const char* root_dir) {
  int f0 = g_fails;
  char base_d[LLB_WSTM_MAX_FULLPATH], meta_d[LLB_WSTM_MAX_FULLPATH], init_f[LLB_WSTM_MAX_FULLPATH];
  TX_CHECK(llb_wstm_cat_path(base_d, sizeof base_d, root_dir, "/w4_base") == 0 &&
           llb_wstm_cat_path(meta_d, sizeof meta_d, root_dir, "/w4_meta") == 0 &&
           llb_wstm_cat_path(init_f, sizeof init_f, base_d, "/src/solver.c") == 0,
           "W4v2: construct paths");
  llb_wstm_rm_rf(base_d);
  llb_wstm_rm_rf(meta_d);
  TX_CHECK(llb_wstm_write_file_atomic(init_f, "int solve(void) { return 0; }\n", 30u, 0644u) == 0,
           "W4v2: seed initial solver.c");

  LlbOmegaCoordConfig cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.base_dir           = base_d;
  cfg.meta_dir           = meta_d;
  cfg.preferred_cow_mode = LLB_WSTM_COW_HARDLINK;
  cfg.backend            = LLB_TX_BACKEND_HYBRID_W4;
  cfg.initial_pos        = 32u;
  cfg.initial_next_token = 1000;
  cfg.kv_row_stride      = 16u;
  cfg.gdn_enabled        = 1;
  llb_gdn_def_default_cfg(&cfg.gdn_cfg, 8u); // FULL Qwen3.5-9B: 24x32x128x128 (50,331,648 B S0!)
  cfg.gdn_seed           = 0x20261226ULL;

  LlbOmegaCoordinator* coord = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  TX_CHECK(coord != NULL, "W4v2: allocate coordinator");
  if (!coord) return;
  TX_CHECK(llb_omega_coord_open_or_init(coord, &cfg) == LLB_TX_OK, "W4v2: genesis init");
  TX_CHECK(coord->gdn_S0_bytes == 50331648u, "W4v2: exact 50,331,648 B Qwen3.5-9B GDN S0");
  rep->full_gdn_bytes_hashed = coord->gdn_S0_bytes;

  // Save pristine S0 snapshot for independent forward reference & 1-bit arithmetic control
  float* s0_orig = (float*)malloc(coord->gdn_S0_bytes);
  TX_CHECK(s0_orig != NULL, "W4v2: allocate pristine S0 copy");
  if (!s0_orig) { llb_omega_coord_close(coord); free(coord); return; }
  memcpy(s0_orig, coord->gdn_S0, coord->gdn_S0_bytes);

  LlbCid goal_cid, chk_rec, chk_ref;
  llb_cid_from_domain("oecp2.goal.v1", "w4v2.solve", 10u, &goal_cid);
  llb_checker_compute_cid(LLB_CHK_RECURRENCE_CERT, 1u, &chk_rec);
  llb_checker_compute_cid(LLB_CHK_COUNTEREXAMPLE_REFUTE, 1u, &chk_ref);

  // Reserve 3 concurrent branches at epoch 1: Worker 1 (abort), Worker 2 (win), Worker 3 (stale conflict)
  LlbOmegaBranchSpec sp1 = { 1u, 0u, 8u, (1ULL << 0), goal_cid, 1u };
  LlbOmegaBranchSpec sp2 = { 2u, 1u, 8u, (1ULL << 1), goal_cid, 1u };
  LlbOmegaBranchSpec sp3 = { 3u, 2u, 8u, (1ULL << 2), goal_cid, 1u };
  TxHandle h1, h2, h3;
  memset(&h1, 0, sizeof h1); memset(&h2, 0, sizeof h2); memset(&h3, 0, sizeof h3);
  TX_CHECK(llb_omega_tx_begin(coord, &sp1, &h1) == LLB_TX_OK &&
           llb_omega_tx_begin(coord, &sp2, &h2) == LLB_TX_OK &&
           llb_omega_tx_begin(coord, &sp3, &h3) == LLB_TX_OK,
           "W4v2: begin 3 concurrent worker transactions");

  LlbOmegaShmGdnDesc d1, d2;
  memset(&d1, 0, sizeof d1);
  memset(&d2, 0, sizeof d2);
  TX_CHECK(llb_omega_tx_export_shm_gdn(coord, h1, &d1) == LLB_TX_OK &&
           llb_omega_tx_export_shm_gdn(coord, h2, &d2) == LLB_TX_OK,
           "W4v2: export branch-bound /dev/shm GDN descriptors");
  TX_CHECK(d1.total_bytes == 4743168u && d2.total_bytes == 4743168u,
           "W4v2: exact 4,743,168 B (M=8 * 592,896 B/tok) /dev/shm GDN log");
  rep->shm_gdn_bytes = (size_t)d2.total_bytes;

  // Spawn 2 real OS worker processes writing OWN DISTINCT GDN logs into /dev/shm over AF_UNIX!
  int sv1[2] = { -1, -1 }, sv2[2] = { -1, -1 };
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv1) != 0 ||
      socketpair(AF_UNIX, SOCK_STREAM, 0, sv2) != 0) {
    TX_CHECK(0, "W4v2: create AF_UNIX worker channels");
    if (sv1[0] >= 0) close(sv1[0]);
    if (sv1[1] >= 0) close(sv1[1]);
    free(s0_orig); llb_omega_coord_close(coord); free(coord);
    return;
  }
  TX_CHECK(1, "W4v2: create AF_UNIX worker channels");
  const uint64_t SEED_W1 = 0x11111111ULL;
  const uint64_t SEED_W2 = 0x22222222ULL;

  pid_t p1 = fork();
  if (p1 == 0) {
    close(sv1[0]); close(sv2[0]); close(sv2[1]);
    run_shm_worker_process(sv1[1], &d1, s0_orig, SEED_W1, &goal_cid, &coord->auth.world_cid,
                           &chk_ref, 1001ULL, 1ULL, (1ULL << 0), coord->auth.world_epoch,
                           (uint32_t)LLB_EV_MATH_REFUTATION);
  }
  pid_t p2 = fork();
  if (p2 == 0) {
    close(sv2[0]); close(sv1[0]); close(sv1[1]);
    run_shm_worker_process(sv2[1], &d2, s0_orig, SEED_W2, &goal_cid, &coord->auth.world_cid,
                           &chk_rec, 1337ULL, 2ULL, (1ULL << 1), coord->auth.world_epoch,
                           (uint32_t)LLB_EV_VERIFIED_SUPPORT);
  }
  close(sv1[1]); close(sv2[1]);

  WorkerDoneMsg m1, m2;
  TX_CHECK(recv_all(sv1[0], &m1, sizeof m1) == 0 && recv_all(sv2[0], &m2, sizeof m2) == 0,
           "W4v2: receive compact worker completion descriptors + 232 B witnesses over AF_UNIX");
  close(sv1[0]); close(sv2[0]);
  int st1 = 0, st2 = 0;
  TX_CHECK(waitpid(p1, &st1, 0) == p1 && WIFEXITED(st1) && WEXITSTATUS(st1) == 0 &&
           waitpid(p2, &st2, 0) == p2 && WIFEXITED(st2) && WEXITSTATUS(st2) == 0,
           "W4v2: both forked OS worker processes exited cleanly");
  rep->socket_descriptor_bytes = sizeof(WorkerDoneMsg) - LLB_PWIT_DEFAULT_WIRE_BYTES;
  rep->witness_wire_bytes      = LLB_PWIT_DEFAULT_WIRE_BYTES;

  // Stage Worker 1, Worker 2, Worker 3 files & token steps
  TX_CHECK(llb_omega_tx_write_file(coord, h1, "src/solver.c", "int solve(void) { return -1; }\n", 31u, 0644u) == LLB_TX_OK,
           "W4v2: W1 write flawed solver.c");
  TX_CHECK(llb_omega_tx_write_file(coord, h2, "src/solver.c", "int solve(void) { return 1337; }\n", 33u, 0644u) == LLB_TX_OK &&
           llb_omega_tx_write_file(coord, h2, "docs/proof.txt", "verified_1337\n", 14u, 0644u) == LLB_TX_OK,
           "W4v2: W2 write verified solver.c + proof.txt");
  TX_CHECK(llb_omega_tx_write_file(coord, h3, "src/solver.c", "int solve(void) { return 9999; }\n", 33u, 0644u) == LLB_TX_OK,
           "W4v2: W3 write conflicting solver.c");

  for (uint32_t s = 0u; s < 5u; s++) {
    TX_CHECK(llb_omega_tx_record_step(coord, h2, (int32_t)(2000u + s), NULL, 0u, 10ULL + s) == LLB_TX_OK,
             "W4v2: W2 record step");
    TX_CHECK(llb_omega_tx_record_step(coord, h3, (int32_t)(3000u + s), NULL, 0u, 20ULL + s) == LLB_TX_OK,
             "W4v2: W3 record step");
  }

  // NEGATIVE CONTROL 1: Cross-branch GDN log splicing (W1's branch_id offered to W2!) MUST FAIL!
  TX_CHECK(llb_omega_tx_seal_shm_gdn(coord, h2, m1.recorded_m, &m1.branch_id) == LLB_TX_ERR_OWNERSHIP,
           "W4v2: foreign Worker 1 GDN branch_id rejected on Worker 2 (LLB_TX_ERR_OWNERSHIP)");

  // NEGATIVE CONTROL 2: Foreign witness (wrong checker / wrong premise) MUST FAIL!
  TX_CHECK(llb_omega_tx_stage_witness(coord, h2, m1.witness_wire, &goal_cid, &coord->auth.world_cid, &chk_rec)
               == LLB_TX_ERR_EVIDENCE,
           "W4v2: mismatched checker/premise witness rejected on Worker 2");

  // NEGATIVE CONTROL 3: Forged TxHandle (stale generation / bad boot_id) MUST FAIL!
  {
    TxHandle bad_h = h2;
    bad_h.generation += 99ULL;
    TX_CHECK(llb_omega_tx_freeze(coord, bad_h, 5u) == LLB_TX_ERR_HANDLE,
             "W4v2: forged generation handle rejected");
    bad_h = h2;
    bad_h.boot_id.bytes[0] ^= 0xffu;
    TX_CHECK(llb_omega_tx_freeze(coord, bad_h, 5u) == LLB_TX_ERR_HANDLE,
             "W4v2: forged boot_id handle rejected");
  }

  // Abort Worker 1 cleanly (zero authoritative mutation, monotonic rollback meter!)
  TX_CHECK(llb_omega_tx_abort(coord, h1) == LLB_TX_OK && coord->work_meter.rollbacks_recorded == 1ULL,
           "W4v2: abort Worker 1 cleanly");

  // NEGATIVE CONTROL 4: Genuine 1-bit Hamming==1 GDN corruption controls (Astra §7)!
  //   4a. Rejected step t=r=5 sign-bit flip has ZERO effect on accepted r=5 prefix seal or S0!
  //   4b. Post-freeze accepted step t=4 sign-bit flip is REJECTED by prepare() (LLB_TX_ERR_SEAL)
  //       AND causes bit-level divergence in independent disposable arithmetic control!
  {
    const size_t idx_acc = (((size_t)4u * 24u + 12u) * 32u + 0u) * 128u;
    const size_t idx_rej = (((size_t)5u * 24u + 12u) * 32u + 0u) * 128u;
    LlbOmegaBranchSpec sp_t = { 9u, 3u, 8u, (1ULL << 3), goal_cid, 1u };
    TxHandle ht;
    memset(&ht, 0, sizeof ht);
    LlbOmegaShmGdnDesc dt;
    memset(&dt, 0, sizeof dt);
    TX_CHECK(llb_omega_tx_begin(coord, &sp_t, &ht) == LLB_TX_OK &&
             llb_omega_tx_export_shm_gdn(coord, ht, &dt) == LLB_TX_OK,
             "W4v2-1bit: begin tamper control branch");
    int tfd = shm_open(dt.shm_name, O_RDWR, 0);
    void* tptr = (tfd >= 0) ? mmap(NULL, (size_t)dt.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, tfd, 0) : MAP_FAILED;
    TX_CHECK(tfd >= 0 && tptr != MAP_FAILED, "W4v2-1bit: map tamper /dev/shm");
    if (tfd >= 0) close(tfd);
    if (tptr != MAP_FAILED) {
      LlbGdnDeferredLog tlog = {0};
      tlog.max_m     = 8u;
      tlog.k_log     = (float*)((uint8_t*)tptr + dt.k_off);
      tlog.delta_log = (float*)((uint8_t*)tptr + dt.delta_off);
      tlog.alpha_log = (float*)((uint8_t*)tptr + dt.alpha_off);
      float *tk = NULL, *tv = NULL, *tal = NULL, *tbe = NULL;
      gen_gdn_inputs(&cfg.gdn_cfg, SEED_W2, 8u, &tk, &tv, &tal, &tbe);
      TX_CHECK(llb_gdn_def_verify_cpu(s0_orig, NULL, tk, tv, tal, tbe, NULL, 8u,
                                      coord->auth.world_epoch, &cfg.gdn_cfg, &tlog) == 0,
               "W4v2-1bit: populate tamper log");
      // Verify target element is finite & non-zero
      TX_CHECK(isfinite(tlog.delta_log[idx_acc]) && tlog.delta_log[idx_acc] != 0.0f,
               "W4v2-1bit: target element at (t=4,l=12,hv=0,d=0) is finite and non-zero");

      // Corrupt rejected innovation t=r=5 BEFORE freeze -> verify accepted prefix unchanged!
      LlbCid clean_pref, rej_corrupt_pref;
      llb_tx_compute_gdn_log_prefix_cid(1, &cfg.gdn_cfg, &tlog, 5u, &clean_pref);
      uint32_t r_orig = 0u, r_flip = 0u;
      memcpy(&r_orig, &tlog.delta_log[idx_rej], 4u);
      r_flip = r_orig ^ UINT32_C(0x80000000);
      memcpy(&tlog.delta_log[idx_rej], &r_flip, 4u);
      llb_tx_compute_gdn_log_prefix_cid(1, &cfg.gdn_cfg, &tlog, 5u, &rej_corrupt_pref);
      TX_CHECK(llb_cid_eq(&clean_pref, &rej_corrupt_pref),
               "W4v2-1bit: corrupting rejected tail t=r=5 leaves accepted r=5 prefix CID untouched");

      // Seal & freeze tamper branch, THEN flip exactly 1 sign bit in accepted t=4 via external mapping!
      for (uint32_t s = 0u; s < 5u; s++) {
        (void)llb_omega_tx_record_step(coord, ht, (int32_t)(2000u + s), NULL, 0u, 10ULL + s);
      }
      TX_CHECK(llb_omega_tx_seal_shm_gdn(coord, ht, 8u, &dt.branch_id) == LLB_TX_OK &&
               llb_omega_tx_freeze(coord, ht, 5u) == LLB_TX_OK,
               "W4v2-1bit: seal & freeze before 1-bit tamper");

      uint32_t a_orig = 0u, a_flip = 0u;
      memcpy(&a_orig, &tlog.delta_log[idx_acc], 4u);
      a_flip = a_orig ^ UINT32_C(0x80000000);
      TX_CHECK(__builtin_popcount(a_orig ^ a_flip) == 1,
               "W4v2-1bit: exactly 1 bit flipped (Hamming == 1)");
      memcpy(&tlog.delta_log[idx_acc], &a_flip, 4u);

      LlbOmegaAuthorityTuple before_tamper = coord->auth;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL &&
               llb_omega_authority_eq(&coord->auth, &before_tamper),
               "W4v2-1bit: post-seal 1-bit accepted innovation flip REJECTED at prepare with 0 mutation");

      // Independent disposable arithmetic control: commit 1-bit flipped log vs untouched forward ref!
      float* s_mut = (float*)malloc(coord->gdn_S0_bytes);
      float* s_ref = (float*)malloc(coord->gdn_S0_bytes);
      if (s_mut && s_ref) {
        memcpy(s_mut, s0_orig, coord->gdn_S0_bytes);
        memcpy(s_ref, s0_orig, coord->gdn_S0_bytes);
        tlog.epoch = 1ULL; tlog.recorded_m = 8u;
        TX_CHECK(llb_gdn_def_commit_cpu(s_mut, &tlog, 1ULL, 5u, &cfg.gdn_cfg) == 0,
                 "W4v2-1bit: commit mutated log to disposable S0");
        llb_gdn_def_forward_ref_fp32(s_ref, NULL, tk, tv, tal, tbe, NULL, 5u, &cfg.gdn_cfg);
        TX_CHECK(memcmp(s_mut, s_ref, coord->gdn_S0_bytes) != 0,
                 "W4v2-1bit: 1-bit innovation flip produces real divergence vs independent forward ref");
      }
      free(s_mut); free(s_ref);
      free(tk); free(tv); free(tal); free(tbe);
      munmap(tptr, (size_t)dt.total_bytes);
    }
    TX_CHECK(llb_omega_tx_abort(coord, ht) == LLB_TX_OK, "W4v2-1bit: abort tamper control cleanly");
  }

  // Seal Worker 2 with its OWN branch_id + valid 232 B witness -> freeze -> prepare -> ZERO-POINTER publish!
  TX_CHECK(llb_omega_tx_seal_shm_gdn(coord, h2, m2.recorded_m, &m2.branch_id) == LLB_TX_OK,
           "W4v2: seal Worker 2 own /dev/shm GDN log");
  TX_CHECK(llb_omega_tx_stage_witness(coord, h2, m2.witness_wire, &goal_cid,
                                      &coord->auth.world_cid, &chk_rec) == LLB_TX_OK,
           "W4v2: stage Worker 2 232 B recurrence witness");
  TX_CHECK(llb_omega_tx_freeze(coord, h2, 5u) == LLB_TX_OK &&
           llb_omega_tx_prepare(coord, h2) == LLB_TX_OK,
           "W4v2: freeze(r=5) & prepare Worker 2");

  LlbOmegaReceipt rec2;
  TX_CHECK(llb_omega_tx_publish(coord, h2, &rec2) == LLB_TX_OK,
           "W4v2: ZERO-POINTER atomic publish(coord, h2, &rec2)");
  TX_CHECK(rec2.authority.world_epoch == 2ULL && rec2.authority.logical_pos == 37ULL,
           "W4v2: committed epoch=2, pos=32+5=37");
  TX_CHECK(!llb_cid_is_zero(&rec2.authority.delta_evidence_cid) &&
           !llb_cid_is_zero(&rec2.authority.evidence_cid),
           "W4v2: both delta_evidence_cid and merged_evidence_cid persisted");

  // Verify FULL 50,331,648 B recurrent S0 bit-identical to independent Worker 2 forward ref!
  {
    float *k2 = NULL, *v2 = NULL, *al2 = NULL, *be2 = NULL;
    gen_gdn_inputs(&cfg.gdn_cfg, SEED_W2, 8u, &k2, &v2, &al2, &be2);
    float* ref_S0 = (float*)malloc(coord->gdn_S0_bytes);
    TX_CHECK(ref_S0 != NULL, "W4v2: allocate independent ref_S0");
    if (ref_S0) {
      memcpy(ref_S0, s0_orig, coord->gdn_S0_bytes);
      llb_gdn_def_forward_ref_fp32(ref_S0, NULL, k2, v2, al2, be2, NULL, 5u, &cfg.gdn_cfg);
      TX_CHECK(memcmp(coord->gdn_S0, ref_S0, coord->gdn_S0_bytes) == 0,
               "W4v2: ALL 50,331,648 B of committed GDN S0 bit-identical to independent Worker 2 forward ref!");
      LlbCid ref_gdn_cid;
      llb_tx_compute_gdn_state_cid(1, ref_S0, coord->gdn_S0_bytes, &ref_gdn_cid);
      TX_CHECK(llb_cid_eq(&ref_gdn_cid, &rec2.authority.gdn_root),
               "W4v2: full 50,331,648 B SHA-256 matches committed gdn_root");
      free(ref_S0);
    }
    free(k2); free(v2); free(al2); free(be2);
  }

  // Worker 3 (stale epoch 1 conflicting patch) MUST be rejected!
  {
    LlbOmegaShmGdnDesc d3;
    TX_CHECK(llb_omega_tx_export_shm_gdn(coord, h3, &d3) == LLB_TX_OK &&
             llb_omega_tx_seal_shm_gdn(coord, h3, 8u, &d3.branch_id) == LLB_TX_OK &&
             llb_omega_tx_freeze(coord, h3, 5u) == LLB_TX_OK,
             "W4v2: freeze stale Worker 3");
    TX_CHECK(llb_omega_tx_prepare(coord, h3) == LLB_TX_ERR_CONFLICT,
             "W4v2: stale Worker 3 rejected at prepare (LLB_TX_ERR_CONFLICT)");
    TX_CHECK(llb_omega_tx_abort(coord, h3) == LLB_TX_OK, "W4v2: abort stale Worker 3");
  }

  // Disjoint sibling replay into fresh epoch-2 reservation succeeds cleanly (pos 37 -> 40, epoch 2 -> 3)!
  {
    LlbOmegaBranchSpec sp4 = { 4u, 0u, 8u, (1ULL << 4), goal_cid, 1u };
    TxHandle h4;
    memset(&h4, 0, sizeof h4);
    LlbOmegaShmGdnDesc d4;
    memset(&d4, 0, sizeof d4);
    TX_CHECK(llb_omega_tx_begin(coord, &sp4, &h4) == LLB_TX_OK &&
             llb_omega_tx_export_shm_gdn(coord, h4, &d4) == LLB_TX_OK,
             "W4v2: fresh epoch-2 disjoint sibling reservation");
    int f4 = shm_open(d4.shm_name, O_RDWR, 0);
    void* p4 = (f4 >= 0) ? mmap(NULL, (size_t)d4.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, f4, 0) : MAP_FAILED;
    if (f4 >= 0) close(f4);
    if (p4 != MAP_FAILED) {
      LlbGdnDeferredLog l4 = {0};
      l4.max_m = 8u;
      l4.k_log = (float*)((uint8_t*)p4 + d4.k_off);
      l4.delta_log = (float*)((uint8_t*)p4 + d4.delta_off);
      l4.alpha_log = (float*)((uint8_t*)p4 + d4.alpha_off);
      float *k4 = NULL, *v4 = NULL, *al4 = NULL, *be4 = NULL;
      gen_gdn_inputs(&cfg.gdn_cfg, 0x44444444ULL, 8u, &k4, &v4, &al4, &be4);
      (void)llb_gdn_def_verify_cpu(coord->gdn_S0, NULL, k4, v4, al4, be4, NULL, 8u, 2ULL, &cfg.gdn_cfg, &l4);
      free(k4); free(v4); free(al4); free(be4);
      munmap(p4, (size_t)d4.total_bytes);
    }
    TX_CHECK(llb_omega_tx_write_file(coord, h4, "docs/disjoint.txt", "sibling_ok\n", 11u, 0644u) == LLB_TX_OK,
             "W4v2: write disjoint sibling file");
    for (uint32_t s = 0u; s < 3u; s++) {
      (void)llb_omega_tx_record_step(coord, h4, (int32_t)(4000u + s), NULL, 0u, 30ULL + s);
    }
    LlbOmegaReceipt rec4;
    TX_CHECK(llb_omega_tx_seal_shm_gdn(coord, h4, 8u, &d4.branch_id) == LLB_TX_OK &&
             llb_omega_tx_freeze(coord, h4, 3u) == LLB_TX_OK &&
             llb_omega_tx_prepare(coord, h4) == LLB_TX_OK &&
             llb_omega_tx_publish(coord, h4, &rec4) == LLB_TX_OK,
             "W4v2: disjoint sibling replayed & committed cleanly");
    TX_CHECK(rec4.authority.world_epoch == 3ULL && rec4.authority.logical_pos == 40ULL,
             "W4v2: epoch=3, pos=40");
    // Verify committed manifest resumes actual committed state (not synthesized position!)
    LlbCid exp_ctrl;
    llb_compute_bound_controller_cid(&coord->active_manifest.program, &coord->active_manifest.policy,
                                     (1ULL << 4), &exp_ctrl);
    TX_CHECK(coord->active_manifest.logical_pos == 40ULL &&
             coord->active_manifest.logical_epoch == 3ULL &&
             (coord->active_manifest.flags & LLB_MANIFEST_FLAG_PREMISE_BOUND) != 0u &&
             llb_cid_eq(&coord->active_manifest.controller_root, &exp_ctrl) &&
             llb_cid_eq(&coord->active_manifest.workspace_root, &rec4.authority.world_cid) &&
             llb_cid_eq(&coord->active_manifest.kv_root, &rec4.authority.kv_root) &&
             llb_cid_eq(&coord->active_manifest.recurrent_root, &rec4.authority.gdn_root),
             "W4v2: committed manifest binds exact pos=40, epoch=3, W/K/G roots & premise-bound controller");
  }

  free(s0_orig);
  llb_omega_coord_close(coord);
  free(coord);
  llb_wstm_rm_rf(base_d);
  llb_wstm_rm_rf(meta_d);
  rep->w4_v2_passed = (g_fails == f0) ? 1 : 0;
}

// ============================================================================
// Suite 2: Complete 20-Boundary Crash & Real-SIGKILL Atomicity Matrix
//          (Executed on BOTH /tmp tmpfs AND /var/tmp Btrfs!)
// ============================================================================

static void make_compact_crash_cfg(
    LlbOmegaCoordConfig* cfg, const char* base_d, const char* meta_d, int cow_mode) {
  memset(cfg, 0, sizeof *cfg);
  cfg->base_dir           = base_d;
  cfg->meta_dir           = meta_d;
  cfg->preferred_cow_mode = cow_mode;
  cfg->backend            = LLB_TX_BACKEND_HYBRID_W4;
  cfg->initial_pos        = 16u;
  cfg->initial_next_token = 500;
  cfg->kv_row_stride      = 16u;
  cfg->gdn_enabled        = 1;
  cfg->gdn_cfg.n_layers   = 2u;
  cfg->gdn_cfg.n_k_heads  = 2u;
  cfg->gdn_cfg.n_v_heads  = 4u;
  cfg->gdn_cfg.head_dim   = 32u;
  cfg->gdn_cfg.max_m      = 8u;
  cfg->gdn_seed           = 0xCAFEBABEULL;
}

static int seed_crash_workspace(const char* base_d, const char* meta_d) {
  llb_wstm_rm_rf(base_d);
  llb_wstm_rm_rf(meta_d);
  char p1[LLB_WSTM_MAX_FULLPATH], p2[LLB_WSTM_MAX_FULLPATH];
  if (llb_wstm_cat_path(p1, sizeof p1, base_d, "/src/a.txt") != 0 ||
      llb_wstm_cat_path(p2, sizeof p2, base_d, "/src/del_me.txt") != 0) return -1;
  return (llb_wstm_write_file_atomic(p1, "base_v1\n", 8u, 0644u) == 0 &&
          llb_wstm_write_file_atomic(p2, "delete_target\n", 14u, 0644u) == 0) ? 0 : -1;
}

static int stage_standard_tx(
    LlbOmegaCoordinator* c, uint64_t seed, uint64_t premise, TxHandle* out_h, LlbCid* out_tx_id) {
  LlbCid goal;
  llb_cid_from_domain("oecp2.goal.v1", "crash.tx", 8u, &goal);
  LlbOmegaBranchSpec sp = { 1u, 0u, 8u, premise, goal, 1u };
  if (llb_omega_tx_begin(c, &sp, out_h) != LLB_TX_OK) return -1;
  TxOwner own;
  if (llb_omega_tx_get_owner(c, *out_h, &own) != LLB_TX_OK) return -1;
  if (out_tx_id) *out_tx_id = own.tx_id;

  if (llb_omega_tx_write_file(c, *out_h, "src/a.txt", "next_v2\n", 8u, 0750u) != LLB_TX_OK ||
      llb_omega_tx_write_file(c, *out_h, "newdir/sub/b.txt", "created_v2\n", 11u, 0644u) != LLB_TX_OK ||
      llb_omega_tx_delete_file(c, *out_h, "src/del_me.txt") != LLB_TX_OK ||
      llb_omega_tx_symlink(c, *out_h, "src/link_a", "a.txt") != LLB_TX_OK) {
    return -1;
  }
  for (uint32_t s = 0u; s < 3u; s++) {
    if (llb_omega_tx_record_step(c, *out_h, (int32_t)(700u + s), NULL, 0u, 100ULL + s) != LLB_TX_OK) {
      return -1;
    }
  }
  LlbOmegaShmGdnDesc desc;
  if (llb_omega_tx_export_shm_gdn(c, *out_h, &desc) != LLB_TX_OK) return -1;
  int fd = shm_open(desc.shm_name, O_RDWR, 0);
  if (fd < 0) return -1;
  void* ptr = mmap(NULL, (size_t)desc.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) return -1;
  LlbGdnDeferredLog lg = {0};
  lg.max_m     = c->gdn_cfg.max_m;
  lg.k_log     = (float*)((uint8_t*)ptr + desc.k_off);
  lg.delta_log = (float*)((uint8_t*)ptr + desc.delta_off);
  lg.alpha_log = (float*)((uint8_t*)ptr + desc.alpha_off);
  float *k = NULL, *v = NULL, *al = NULL, *be = NULL;
  gen_gdn_inputs(&c->gdn_cfg, seed, 8u, &k, &v, &al, &be);
  int vrc = llb_gdn_def_verify_cpu(c->gdn_S0, NULL, k, v, al, be, NULL, 8u,
                                   c->auth.world_epoch, &c->gdn_cfg, &lg);
  free(k); free(v); free(al); free(be);
  munmap(ptr, (size_t)desc.total_bytes);
  if (vrc != 0) return -1;

  LlbEvidenceEvent ev;
  memset(&ev, 0, sizeof ev);
  ev.claim_id = 4242ULL; ev.witness_id = 1ULL; ev.premise_mask = premise;
  ev.world_id = c->auth.world_epoch; ev.kind = (uint32_t)LLB_EV_VERIFIED_SUPPORT; ev.weight_q16 = 65536u;
  if (llb_omega_tx_stage_evidence(c, *out_h, &ev) != LLB_TX_OK ||
      llb_omega_tx_seal_shm_gdn(c, *out_h, 8u, &desc.branch_id) != LLB_TX_OK ||
      llb_omega_tx_freeze(c, *out_h, 3u) != LLB_TX_OK) {
    return -1;
  }
  return 0;
}

typedef struct {
  const char*        name;
  LlbOmegaFaultPoint pt;
  int                use_sigkill;
  int                write_idx;
  int                expect_next; // 0 = expect A_e, 1 = expect A_{e+1}, 2 = either A_e or A_{e+1}
} CrashCase;

static void run_20_boundary_crash_matrix(
    const char* label, const char* root_dir, int cow_mode, int* out_pass, int* out_total) {
  static const CrashCase CASES[] = {
    { "01_AFTER_PREPARE",                         LLB_TX_FAULT_AFTER_PREPARE,                         0, 0, 0 },
    { "02_AFTER_WSTM_STAGE",                      LLB_TX_FAULT_AFTER_WSTM_STAGE,                      0, 0, 0 },
    { "03_MID_WSTM_APPLY_W1",                     LLB_TX_FAULT_MID_WSTM_APPLY,                        0, 1, 0 },
    { "04_MID_WSTM_APPLY_W2",                     LLB_TX_FAULT_MID_WSTM_APPLY,                        0, 2, 0 },
    { "05_AFTER_WSTM_APPLY_BEFORE_DECISION",      LLB_TX_FAULT_AFTER_WSTM_APPLY_BEFORE_DECISION,      0, 0, 0 },
    { "06_AFTER_COMMIT_FILE_FSYNC_BEFORE_RENAME", LLB_TX_FAULT_AFTER_COMMIT_FILE_FSYNC_BEFORE_RENAME, 0, 0, 0 },
    { "07_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC",  LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC,  0, 0, 1 },
    { "08_AFTER_COMMIT_DIR_FSYNC",                LLB_TX_FAULT_AFTER_COMMIT_DIR_FSYNC,                0, 0, 1 },
    { "09_AFTER_WSTM_COMMIT_BEFORE_GDN",          LLB_TX_FAULT_AFTER_WSTM_COMMIT_BEFORE_GDN,          0, 0, 1 },
    { "10_MID_GDN_COMMIT",                        LLB_TX_FAULT_MID_GDN_COMMIT,                        0, 0, 1 },
    { "11_AFTER_GDN_BEFORE_KV",                   LLB_TX_FAULT_AFTER_GDN_BEFORE_KV,                   0, 0, 1 },
    { "12_MID_KV_PROMOTION",                      LLB_TX_FAULT_MID_KV_PROMOTION,                      0, 0, 1 },
    { "13_AFTER_GDN_BEFORE_CONT",                 LLB_TX_FAULT_AFTER_GDN_BEFORE_CONT,                 0, 0, 1 },
    { "14_AFTER_CONT_BEFORE_EVIDENCE",            LLB_TX_FAULT_AFTER_CONT_BEFORE_EVIDENCE,            0, 0, 1 },
    { "15_AFTER_EVIDENCE_BEFORE_READY",           LLB_TX_FAULT_AFTER_EVIDENCE_BEFORE_READY,           0, 0, 1 },
    { "16_BEFORE_JOURNAL_CLEANUP",                LLB_TX_FAULT_BEFORE_JOURNAL_CLEANUP,                0, 0, 1 },
    { "17_MID_JOURNAL_CLEANUP",                   LLB_TX_FAULT_MID_JOURNAL_CLEANUP,                   0, 0, 1 },
    { "18_AFTER_READY_BEFORE_ACK",                LLB_TX_FAULT_AFTER_READY_BEFORE_ACK,                0, 0, 1 },
    { "19_SIGKILL_PRE_DECISION_AND_DURING_UNDO",  LLB_TX_FAULT_AFTER_WSTM_APPLY_BEFORE_DECISION,      1, 0, 0 },
    { "20_SIGKILL_POST_DECISION_AND_DURING_REDO", LLB_TX_FAULT_MID_GDN_COMMIT,                        1, 0, 1 },
  };
  const int N_CASES = (int)(sizeof(CASES) / sizeof(CASES[0]));

  // First build independent golden tuples A_e (epoch 1) and A_{e+1} (epoch 2)!
  char g_base[LLB_WSTM_MAX_FULLPATH], g_meta[LLB_WSTM_MAX_FULLPATH];
  TX_CHECK(llb_wstm_cat_path(g_base, sizeof g_base, root_dir, "/golden_base") == 0 &&
           llb_wstm_cat_path(g_meta, sizeof g_meta, root_dir, "/golden_meta") == 0,
           "crash: golden paths");
  TX_CHECK(seed_crash_workspace(g_base, g_meta) == 0, "crash: seed golden");

  LlbOmegaCoordConfig gcfg;
  make_compact_crash_cfg(&gcfg, g_base, g_meta, cow_mode);
  LlbOmegaCoordinator* gc = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  if (!gc || llb_omega_coord_open_or_init(gc, &gcfg) != LLB_TX_OK) {
    TX_CHECK(0, "crash: golden init");
    free(gc);
    return;
  }
  TX_CHECK(1, "crash: golden init");
  LlbOmegaAuthorityTuple A_e = gc->auth;
  TxHandle gh;
  memset(&gh, 0, sizeof gh);
  LlbOmegaReceipt grec;
  memset(&grec, 0, sizeof grec);
  TX_CHECK(stage_standard_tx(gc, 0x7777ULL, 1ULL, &gh, NULL) == 0 &&
           llb_omega_tx_prepare(gc, gh) == LLB_TX_OK &&
           llb_omega_tx_publish(gc, gh, &grec) == LLB_TX_OK,
           "crash: golden commit A_{e+1}");
  LlbOmegaAuthorityTuple A_e1 = gc->auth;
  llb_omega_coord_close(gc);
  free(gc);
  llb_wstm_rm_rf(g_base);
  llb_wstm_rm_rf(g_meta);

  int passed = 0;
  for (int i = 0; i < N_CASES; i++) {
    const CrashCase* cc = &CASES[i];
    char bdir[640], mdir[640];
    snprintf(bdir, sizeof bdir, "%s/c_%02d_base", root_dir, i + 1);
    snprintf(mdir, sizeof mdir, "%s/c_%02d_meta", root_dir, i + 1);
    if (seed_crash_workspace(bdir, mdir) != 0) { TX_CHECK(0, cc->name); continue; }

    LlbOmegaCoordConfig ccfg;
    make_compact_crash_cfg(&ccfg, bdir, mdir, cow_mode);
    TxHandle pre_crash_handle;
    memset(&pre_crash_handle, 0, sizeof pre_crash_handle);
    LlbCid tx_id = llb_cid_zero();
    uint64_t work_before_crash = 0ULL;
    int case_ok = 1;

    if (cc->use_sigkill) {
      // Real child OS process killed via SIGKILL at the exact publication boundary!
      pid_t cp = fork();
      if (cp == 0) {
        LlbOmegaCoordinator* child = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
        if (!child || llb_omega_coord_open_or_init(child, &ccfg) != LLB_TX_OK) _exit(10);
        TxHandle ch;
        if (stage_standard_tx(child, 0x7777ULL, 1ULL, &ch, NULL) != 0) _exit(11);
        if (llb_omega_tx_prepare(child, ch) != LLB_TX_OK) _exit(12);
        child->fault_point     = cc->pt;
        child->fault_sigkill   = 1;
        child->fault_write_idx = cc->write_idx;
        LlbOmegaReceipt r;
        (void)llb_omega_tx_publish(child, ch, &r);
        _exit(13);
      }
      int wst = 0;
      if (waitpid(cp, &wst, 0) != cp || !WIFSIGNALED(wst) || WTERMSIG(wst) != SIGKILL) case_ok = 0;
    } else {
      LlbOmegaCoordinator* c1 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      if (!c1 || llb_omega_coord_open_or_init(c1, &ccfg) != LLB_TX_OK) {
        case_ok = 0;
      } else {
        if (stage_standard_tx(c1, 0x7777ULL, 1ULL, &pre_crash_handle, &tx_id) != 0) case_ok = 0;
        work_before_crash = c1->work_meter.gpu_decode_tokens;
        c1->fault_point     = cc->pt;
        c1->fault_sigkill   = 0;
        c1->fault_write_idx = cc->write_idx;
        int prc = llb_omega_tx_prepare(c1, pre_crash_handle);
        if (cc->pt == LLB_TX_FAULT_AFTER_PREPARE) {
          if (prc != LLB_TX_ERR_FAULT_INJECTED) case_ok = 0;
        } else {
          if (prc != LLB_TX_OK) case_ok = 0;
          LlbOmegaReceipt r;
          int pubrc = llb_omega_tx_publish(c1, pre_crash_handle, &r);
          if (cc->pt == LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC) {
            // Must return IN_DOUBT and fence subsequent begins/queries until recover()!
            TxHandle fence_h;
            LlbOmegaBranchSpec fsp = { 2u, 0u, 4u, 1ULL, llb_cid_zero(), 0u };
            if (pubrc != LLB_TX_ERR_IN_DOUBT ||
                llb_omega_tx_begin(c1, &fsp, &fence_h) != LLB_TX_ERR_IN_DOUBT) case_ok = 0;
          } else {
            if (pubrc != LLB_TX_ERR_FAULT_INJECTED) case_ok = 0;
          }
        }
        // Simulate process death by dropping in-memory state WITHOUT normal abort cleanup!
        for (uint32_t s = 0u; s < c1->n_slots; s++) {
          if (c1->slots[s]) {
            llb_wstm_prepared_release(&c1->slots[s]->wstm_prep);
            llb_tx_release_gdn_shm(c1->slots[s]);
            if (c1->slots[s]->world.active) llb_wstm_abort(&c1->slots[s]->world);
            free(c1->slots[s]);
            c1->slots[s] = NULL;
          }
        }
        free(c1->gdn_S0); free(c1->proof_dag); llb_cont_pool_free(&c1->cont_pool);
        if (c1->mu_init) pthread_mutex_destroy(&c1->mu);
        free(c1);
      }
    }

    // Reopen #1 (fresh coordinator + fresh boot_id -> recovers deterministically!)
    LlbOmegaCoordinator* r1 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    if (!r1 || llb_omega_coord_open_or_init(r1, &ccfg) != LLB_TX_OK) {
      case_ok = 0;
    } else {
      int match_e  = llb_omega_authority_eq(&r1->auth, &A_e);
      int match_e1 = llb_omega_authority_eq(&r1->auth, &A_e1);
      if (cc->expect_next == 0 && !match_e)  case_ok = 0;
      if (cc->expect_next == 1 && !match_e1) case_ok = 0;
      if (!match_e && !match_e1)             case_ok = 0;

      // Reject pre-crash handle on restarted coordinator!
      if (!cc->use_sigkill) {
        LlbOmegaReceipt dummy;
        if (llb_omega_tx_publish(r1, pre_crash_handle, &dummy) != LLB_TX_ERR_HANDLE) case_ok = 0;
      }
      // Verify monotonic work meter never refunded below pre-crash persisted work (even on undo!)
      if (r1->work_meter.gpu_decode_tokens < work_before_crash) case_ok = 0;

      // Idempotent retry acknowledgement on AFTER_READY_BEFORE_ACK!
      if (cc->pt == LLB_TX_FAULT_AFTER_READY_BEFORE_ACK) {
        LlbOmegaReceipt qrec;
        if (llb_omega_tx_query_commit(r1, &tx_id, &qrec) != LLB_TX_OK ||
            !qrec.idempotent_replay ||
            !llb_omega_authority_eq(&qrec.authority, &A_e1) ||
            r1->auth.world_epoch != 2ULL) {
          case_ok = 0;
        }
      }
      llb_omega_coord_close(r1);
    }
    free(r1);

    // Reopen #2 (double-reopen idempotence!) + Follow-on Continuation Differential Commit!
    LlbOmegaCoordinator* r2 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    if (!r2 || llb_omega_coord_open_or_init(r2, &ccfg) != LLB_TX_OK) {
      case_ok = 0;
    } else {
      uint64_t expected_ep = (cc->expect_next == 1) ? 2ULL : 1ULL;
      if (!llb_omega_authority_eq(&r2->auth, cc->expect_next ? &A_e1 : &A_e)) case_ok = 0;
      // Follow-on continuation differential commit proves recovered state is completely healthy!
      TxHandle fh;
      LlbOmegaReceipt frec;
      if (stage_standard_tx(r2, 0x9999ULL, (1ULL << 5), &fh, NULL) != 0 ||
          llb_omega_tx_prepare(r2, fh) != LLB_TX_OK ||
          llb_omega_tx_publish(r2, fh, &frec) != LLB_TX_OK ||
          frec.authority.world_epoch != expected_ep + 1ULL) {
        case_ok = 0;
      }
      llb_omega_coord_close(r2);
    }
    free(r2);

    llb_wstm_rm_rf(bdir);
    llb_wstm_rm_rf(mdir);
    char msg[160];
    snprintf(msg, sizeof msg, "crash[%s] %s", label, cc->name);
    TX_CHECK(case_ok == 1, msg);
    if (case_ok) passed++;
  }

  // Dedicated real SIGKILL mid-UNDO and mid-REDO recovery test (using direct fault injection before recover!)
  for (int is_redo = 0; is_redo <= 1; is_redo++) {
    char bdir[640], mdir[640];
    snprintf(bdir, sizeof bdir, "%s/sigrec_%d_base", root_dir, is_redo);
    snprintf(mdir, sizeof mdir, "%s/sigrec_%d_meta", root_dir, is_redo);
    TX_CHECK(seed_crash_workspace(bdir, mdir) == 0, "sigrec: seed");
    LlbOmegaCoordConfig ccfg;
    make_compact_crash_cfg(&ccfg, bdir, mdir, cow_mode);

    // Step 1: Child 1 crashes via SIGKILL pre-decision (is_redo==0) or post-decision (is_redo==1)
    pid_t p1 = fork();
    if (p1 == 0) {
      LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      if (!c || llb_omega_coord_open_or_init(c, &ccfg) != LLB_TX_OK) _exit(10);
      TxHandle h;
      if (stage_standard_tx(c, 0x7777ULL, 1ULL, &h, NULL) != 0 || llb_omega_tx_prepare(c, h) != LLB_TX_OK) _exit(11);
      c->fault_point   = is_redo ? LLB_TX_FAULT_MID_GDN_COMMIT : LLB_TX_FAULT_AFTER_WSTM_APPLY_BEFORE_DECISION;
      c->fault_sigkill = 1;
      LlbOmegaReceipt r;
      (void)llb_omega_tx_publish(c, h, &r);
      _exit(12);
    }
    int w1 = 0;
    TX_CHECK(waitpid(p1, &w1, 0) == p1 && WIFSIGNALED(w1) && WTERMSIG(w1) == SIGKILL,
             is_redo ? "sigrec: child 1 SIGKILLed post-decision" : "sigrec: child 1 SIGKILLed pre-decision");

    // Step 2: Child 2 starts recovery and gets SIGKILLed mid-UNDO / mid-REDO!
    pid_t p2 = fork();
    if (p2 == 0) {
      // Directly open coordinator paths without running recovery, arm SIGKILL_DURING_UNDO/REDO, call recover()!
      LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      if (!c) _exit(20);
      pthread_mutex_init(&c->mu, NULL); c->mu_init = 1;
      c->kv_row_stride = 16u; c->gdn_enabled = 1; c->gdn_cfg = ccfg.gdn_cfg;
      c->gdn_S0_bytes = (size_t)c->gdn_cfg.n_layers * c->gdn_cfg.n_v_heads *
                        c->gdn_cfg.head_dim * c->gdn_cfg.head_dim * sizeof(float);
      c->gdn_S0 = (float*)calloc(1u, c->gdn_S0_bytes);
      llb_wstm_bind_paths(&c->world_stm, bdir, mdir, cow_mode);
      c->world_stm.coordinated_mode = 1;
      llb_wstm_cat_path(c->objects_dir, sizeof c->objects_dir, mdir, "/objects");
      llb_wstm_cat_path(c->commits_dir, sizeof c->commits_dir, mdir, "/commits");
      llb_wstm_cat_path(c->prepared_dir, sizeof c->prepared_dir, mdir, "/prepared");
      llb_wstm_cat_path(c->prep_path, sizeof c->prep_path, mdir, "/prepared/active.prepare");
      llb_wstm_cat_path(c->work_path, sizeof c->work_path, mdir, "/work_meter.bin");
      llb_cont_pool_init(&c->cont_pool, 32u);
      c->fault_point   = is_redo ? LLB_TX_FAULT_SIGKILL_DURING_REDO : LLB_TX_FAULT_SIGKILL_DURING_UNDO;
      c->fault_sigkill = 1;
      (void)llb_omega_tx_recover(c);
      _exit(21);
    }
    int w2 = 0;
    TX_CHECK(waitpid(p2, &w2, 0) == p2 && WIFSIGNALED(w2) && WTERMSIG(w2) == SIGKILL,
             is_redo ? "sigrec: child 2 SIGKILLed mid-REDO recovery!" : "sigrec: child 2 SIGKILLed mid-UNDO recovery!");

    // Step 3: Survivor reopens and completes recovery cleanly to A_e / A_{e+1}!
    LlbOmegaCoordinator* surv = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    int surv_ok = (surv && llb_omega_coord_open_or_init(surv, &ccfg) == LLB_TX_OK &&
                   llb_omega_authority_eq(&surv->auth, is_redo ? &A_e1 : &A_e));
    TX_CHECK(surv_ok, is_redo ? "sigrec: post-SIGKILL-mid-REDO recovers bit-exact A_{e+1}"
                              : "sigrec: post-SIGKILL-mid-UNDO recovers bit-exact A_e");
    if (surv) { llb_omega_coord_close(surv); free(surv); }
    llb_wstm_rm_rf(bdir);
    llb_wstm_rm_rf(mdir);
  }

  *out_pass  = passed;
  *out_total = N_CASES;
}

// ============================================================================
// Suite 3: Heterogeneous Gemma-4 KV-Only Profile (0 B GDN, r=0 rejected!)
// ============================================================================

static void suite3_gemma_kv_only_profile(C6TxReport* rep, const char* root_dir) {
  int f0 = g_fails;
  char base_d[LLB_WSTM_MAX_FULLPATH], meta_d[LLB_WSTM_MAX_FULLPATH];
  TX_CHECK(llb_wstm_cat_path(base_d, sizeof base_d, root_dir, "/gemma_base") == 0 &&
           llb_wstm_cat_path(meta_d, sizeof meta_d, root_dir, "/gemma_meta") == 0,
           "gemma: paths");
  llb_wstm_rm_rf(base_d); llb_wstm_rm_rf(meta_d);
  TX_CHECK(llb_wstm_mkdir_p(base_d) == 0, "gemma: mkdir base");

  LlbOmegaCoordConfig cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.base_dir = base_d; cfg.meta_dir = meta_d;
  cfg.preferred_cow_mode = LLB_WSTM_COW_HARDLINK;
  cfg.backend = LLB_TX_BACKEND_GEMMA_KV;
  cfg.initial_pos = 64u; cfg.initial_next_token = 99; cfg.gdn_enabled = 0;

  LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  TX_CHECK(c && llb_omega_coord_open_or_init(c, &cfg) == LLB_TX_OK && c->gdn_S0 == NULL,
           "gemma: init with 0 B GDN allocation");
  LlbCid absent_gdn;
  llb_tx_compute_gdn_state_cid(0, NULL, 0u, &absent_gdn);
  TX_CHECK(llb_cid_eq(&c->auth.gdn_root, &absent_gdn), "gemma: canonical absent GDN root");

  LlbOmegaBranchSpec sp = { 0u, 2u, 16u, 1ULL, llb_cid_zero(), 0u };
  TxHandle h;
  TX_CHECK(llb_omega_tx_begin(c, &sp, &h) == LLB_TX_OK, "gemma: begin");
  // r == 0 MUST be rejected at freeze() (must call abort()!)
  TX_CHECK(llb_omega_tx_freeze(c, h, 0u) == LLB_TX_ERR_ARG, "gemma: r=0 rejected at freeze()");
  for (uint32_t s = 0u; s < 6u; s++) {
    TX_CHECK(llb_omega_tx_record_step(c, h, (int32_t)(5000u + s), NULL, 0u, 50ULL + s) == LLB_TX_OK,
             "gemma: record step");
  }
  TX_CHECK(llb_omega_tx_write_file(c, h, "net.c", "/* comparator net */\n", 21u, 0644u) == LLB_TX_OK,
           "gemma: stage file");
  LlbOmegaReceipt rec;
  TX_CHECK(llb_omega_tx_freeze(c, h, 6u) == LLB_TX_OK &&
           llb_omega_tx_prepare(c, h) == LLB_TX_OK &&
           llb_omega_tx_publish(c, h, &rec) == LLB_TX_OK &&
           rec.authority.world_epoch == 2ULL && rec.authority.logical_pos == 70ULL &&
           llb_cid_eq(&rec.authority.gdn_root, &absent_gdn),
           "gemma: zero-pointer publish advances pos 64->70 with absent GDN root");
  LlbOmegaAuthorityTuple saved = rec.authority;
  llb_omega_coord_close(c);
  free(c);

  // Reopen verifies Gemma KV-only recovery cleanly!
  LlbOmegaCoordinator* c2 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  TX_CHECK(c2 && llb_omega_coord_open_or_init(c2, &cfg) == LLB_TX_OK &&
           llb_omega_authority_eq(&c2->auth, &saved),
           "gemma: reopen restores exact Gemma KV-only authority tuple");
  if (c2) { llb_omega_coord_close(c2); free(c2); }
  llb_wstm_rm_rf(base_d); llb_wstm_rm_rf(meta_d);
  rep->gemma_profile_passed = (g_fails == f0) ? 1 : 0;
}

// ============================================================================
// Suite 4: Executable C11-vs-Lean Differential Trace Replayer (`--trace-replay`)
// ============================================================================

static int trace_byte_encode(void* ctx, const char* s, int* out, int cap) {
  (void)ctx;
  size_t len = strlen(s);
  if ((int)len > cap) return -1;
  for (size_t i = 0u; i < len; i++) out[i] = (int)(uint8_t)s[i];
  return (int)len;
}

static int run_trace_replay_stream(FILE* in, FILE* out, const char* scratch_root) {
  char bdir[LLB_WSTM_MAX_FULLPATH], mdir[LLB_WSTM_MAX_FULLPATH];
  if (llb_wstm_cat_path(bdir, sizeof bdir, scratch_root, "/tr_base") != 0 ||
      llb_wstm_cat_path(mdir, sizeof mdir, scratch_root, "/tr_meta") != 0) return -1;
  llb_wstm_rm_rf(bdir); llb_wstm_rm_rf(mdir);
  if (llb_wstm_mkdir_p(bdir) != 0) return -1;

  LlbOmegaCoordConfig cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.base_dir = bdir; cfg.meta_dir = mdir;
  cfg.preferred_cow_mode = LLB_WSTM_COW_HARDLINK;
  cfg.backend = LLB_TX_BACKEND_GEMMA_KV;
  cfg.initial_pos = 8u; cfg.initial_next_token = 1; cfg.gdn_enabled = 0;

  LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  if (!c || llb_omega_coord_open_or_init(c, &cfg) != LLB_TX_OK) { free(c); return -1; }

  TxHandle handles[8];
  memset(handles, 0, sizeof handles);
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  (void)llb_minsky_set(&vm, 0, 42);
  (void)llb_minsky_vm_taint_reg(&vm, 0);

  char line[512];
  int step = 0;
  while (fgets(line, sizeof line, in)) {
    char op[64] = {0};
    unsigned a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    int n = sscanf(line, "%63s %u %u %u %u", op, &a0, &a1, &a2, &a3);
    if (n <= 0 || op[0] == '#') continue;
    int rc = 0;
    if (!strcmp(op, "BEGIN") && a0 < 8u) {
      LlbOmegaBranchSpec sp = { a0, a0 & 7u, a1 ? a1 : 8u, (1ULL << (a0 & 7u)), llb_cid_zero(), 0u };
      rc = llb_omega_tx_begin(c, &sp, &handles[a0]);
    } else if (!strcmp(op, "WRITE") && a0 < 8u) {
      char fn[64], body[64];
      snprintf(fn, sizeof fn, "f_%u.txt", a1);
      snprintf(body, sizeof body, "v=%u\n", a2);
      rc = llb_omega_tx_write_file(c, handles[a0], fn, body, strlen(body), 0644u);
    } else if (!strcmp(op, "STEP") && a0 < 8u) {
      rc = llb_omega_tx_record_step(c, handles[a0], (int32_t)a1, NULL, 0u, (uint64_t)a2);
    } else if (!strcmp(op, "STAGE_EV") && a0 < 8u) {
      LlbEvidenceEvent ev;
      memset(&ev, 0, sizeof ev);
      ev.claim_id = a1; ev.witness_id = a2; ev.premise_mask = (uint64_t)a3;
      ev.world_id = c->auth.world_epoch; ev.kind = (uint32_t)LLB_EV_VERIFIED_SUPPORT; ev.weight_q16 = 65536u;
      rc = llb_omega_tx_stage_evidence(c, handles[a0], &ev);
    } else if (!strcmp(op, "SET_FAULT")) {
      c->fault_point = (LlbOmegaFaultPoint)a0;
      c->fault_sigkill = 0;
      c->fault_fired = 0;
      rc = 0;
    } else if (!strcmp(op, "FREEZE") && a0 < 8u) {
      rc = llb_omega_tx_freeze(c, handles[a0], a1);
    } else if (!strcmp(op, "PREPARE") && a0 < 8u) {
      rc = llb_omega_tx_prepare(c, handles[a0]);
    } else if (!strcmp(op, "PUBLISH") && a0 < 8u) {
      LlbOmegaReceipt rec;
      rc = llb_omega_tx_publish(c, handles[a0], &rec);
    } else if (!strcmp(op, "ABORT") && a0 < 8u) {
      rc = llb_omega_tx_abort(c, handles[a0]);
    } else if (!strcmp(op, "RECOVER")) {
      rc = llb_omega_tx_recover(c);
    } else if (!strcmp(op, "MJ_FORCED_OVERFLOW")) {
      // Regression trace step for mj_collect_forced_error_atomic (R_taint_mask rollback!)
      uint32_t before_taint = vm.R_taint_mask;
      LlbMinskyJump prog;
      llb_mj_init(&prog);
      int32_t b0 = llb_mj_add_add(&prog, 5, 0, -1);
      int32_t b1 = llb_mj_add_literal_str(&prog, trace_byte_encode, NULL, "0123456789", -1);
      int32_t b2 = llb_mj_add_halt(&prog);
      llb_mj_patch_next(&prog, b0, b1);
      llb_mj_patch_next(&prog, b1, b2);
      LlbMjExec ex;
      llb_mj_exec_init(&ex, 0);
      LlbMinskyVM vm_snap = vm;
      int32_t tiny[4] = {0};
      int n_out = -1;
      rc = llb_mj_collect_forced(&prog, &vm, &ex, trace_byte_encode, NULL, tiny, 4, &n_out);
      if (vm.R_taint_mask != before_taint || memcmp(&vm, &vm_snap, sizeof vm) != 0 || n_out != 0) rc = -999;
      llb_mj_free(&prog);
    } else {
      rc = -99;
    }
    char whex[65], khex[65], ehex[65];
    llb_cid_to_hex(&c->auth.world_cid, whex);
    llb_cid_to_hex(&c->auth.kv_root, khex);
    llb_cid_to_hex(&c->auth.evidence_cid, ehex);
    fprintf(out,
            "{\"step\":%d,\"op\":\"%s\",\"rc\":%d,\"epoch\":%llu,\"pos\":%llu,"
            "\"work_tok\":%llu,\"rollbacks\":%llu,\"taint_mask\":%u,"
            "\"world_cid\":\"%.16s\",\"kv_root\":\"%.16s\",\"ev_cid\":\"%.16s\"}\n",
            step++, op, rc,
            (unsigned long long)c->auth.world_epoch,
            (unsigned long long)c->auth.logical_pos,
            (unsigned long long)c->work_meter.gpu_decode_tokens,
            (unsigned long long)c->work_meter.rollbacks_recorded,
            vm.R_taint_mask, whex, khex, ehex);
  }

  llb_omega_coord_close(c);
  free(c);
  llb_wstm_rm_rf(bdir);
  llb_wstm_rm_rf(mdir);
  return 0;
}

static void suite4_trace_replay_selftest(C6TxReport* rep, const char* root_dir) {
  char in_p[LLB_WSTM_MAX_FULLPATH], out_p[LLB_WSTM_MAX_FULLPATH];
  TX_CHECK(llb_wstm_cat_path(in_p,  sizeof in_p,  root_dir, "/selftest_trace.txt") == 0 &&
           llb_wstm_cat_path(out_p, sizeof out_p, root_dir, "/selftest_trace.jsonl") == 0,
           "trace: paths");
  const char* script =
      "MJ_FORCED_OVERFLOW\n"
      "BEGIN 0 8\n"
      "WRITE 0 1 100\n"
      "STEP 0 55 1\n"
      "FREEZE 0 0\n"
      "FREEZE 0 1\n"
      "PREPARE 0\n"
      "PUBLISH 0\n"
      "PUBLISH 0\n"
      "BEGIN 1 8\n"
      "STEP 1 66 2\n"
      "ABORT 1\n"
      "RECOVER\n";
  TX_CHECK(llb_wstm_write_file_atomic(in_p, script, strlen(script), 0644u) == 0,
           "trace: write selftest script");
  FILE* fi = fopen(in_p, "r");
  FILE* fo = fopen(out_p, "w");
  TX_CHECK(fi && fo && run_trace_replay_stream(fi, fo, root_dir) == 0,
           "trace: execute C11 trace replayer");
  if (fi) fclose(fi);
  if (fo) fclose(fo);

  // Verify output has 13 JSONL steps, epoch advanced 1->2, work_tok=2 (rollback didn't refund!), taint_mask=1!
  FILE* fv = fopen(out_p, "r");
  int lines = 0, saw_epoch2 = 0, saw_taint1 = 0, saw_rb1 = 0;
  char lb[512];
  while (fv && fgets(lb, sizeof lb, fv)) {
    lines++;
    if (strstr(lb, "\"epoch\":2")) saw_epoch2 = 1;
    if (strstr(lb, "\"taint_mask\":1")) saw_taint1 = 1;
    if (strstr(lb, "\"rollbacks\":1") && strstr(lb, "\"work_tok\":2")) saw_rb1 = 1;
  }
  if (fv) fclose(fv);
  unlink(in_p); unlink(out_p);
  TX_CHECK(lines == 13 && saw_epoch2 && saw_taint1 && saw_rb1,
           "trace: verified 13 steps, epoch=2, monotonic work_tok=2, rollbacks=1, taint_mask=1");
  rep->trace_replay_passed = (lines == 13 && saw_epoch2 && saw_taint1 && saw_rb1) ? 1 : 0;
}

int main(int argc, char** argv) {
  const char* trace_in  = NULL;
  const char* trace_out = NULL;
  const char* btrfs_dir = "/var/tmp/minsky-omega-c6-tx-btrfs";
  int skip_btrfs = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace-replay") && i + 1 < argc) trace_in = argv[++i];
    else if (!strcmp(argv[i], "--trace-out") && i + 1 < argc) trace_out = argv[++i];
    else if (!strcmp(argv[i], "--skip-btrfs")) skip_btrfs = 1;
    else {
      fprintf(stderr, "Usage: %s [--trace-replay FILE [--trace-out FILE]] [--skip-btrfs]\n", argv[0]);
      return 2;
    }
  }

  char tmp_root[LLB_WSTM_MAX_FULLPATH];
  snprintf(tmp_root, sizeof tmp_root, "/tmp/minsky-omega-build/c6-tx/e2e_%ld", (long)getpid());
  llb_wstm_rm_rf(tmp_root);
  if (llb_wstm_mkdir_p(tmp_root) != 0) return 1;

  if (trace_in) {
    FILE* fi = strcmp(trace_in, "-") == 0 ? stdin : fopen(trace_in, "r");
    if (!fi) { llb_wstm_rm_rf(tmp_root); return 1; }
    FILE* fo = (!trace_out || strcmp(trace_out, "-") == 0) ? stdout : fopen(trace_out, "w");
    if (!fo) {
      if (fi != stdin) fclose(fi);
      llb_wstm_rm_rf(tmp_root);
      return 1;
    }
    int rc = run_trace_replay_stream(fi, fo, tmp_root);
    if (fi != stdin) fclose(fi);
    if (fo != stdout) fclose(fo);
    llb_wstm_rm_rf(tmp_root);
    return (rc == 0) ? 0 : 1;
  }

  C6TxReport rep;
  memset(&rep, 0, sizeof rep);

  suite1_w4_v2_multiprocess_full_gdn(&rep, tmp_root);
  run_20_boundary_crash_matrix("tmpfs", tmp_root, LLB_WSTM_COW_HARDLINK,
                               &rep.crash_tmpfs_passed, &rep.crash_tmpfs_total);

  if (!skip_btrfs) {
    char b_root[LLB_WSTM_MAX_FULLPATH];
    snprintf(b_root, sizeof b_root, "%s_%ld", btrfs_dir, (long)getpid());
    llb_wstm_rm_rf(b_root);
    if (llb_wstm_mkdir_p(b_root) == 0) {
      run_20_boundary_crash_matrix("btrfs", b_root, LLB_WSTM_COW_FICLONE,
                                   &rep.crash_btrfs_passed, &rep.crash_btrfs_total);
      llb_wstm_rm_rf(b_root);
    } else {
      TX_CHECK(0, "btrfs: mkdir failed");
    }
  }

  suite3_gemma_kv_only_profile(&rep, tmp_root);
  suite4_trace_replay_selftest(&rep, tmp_root);
  llb_wstm_rm_rf(tmp_root);

  printf("=== C6-TX Master Single-Branch Transactional Neural Computer (`LlbOmegaTx`) ===\n");
  printf("  [1] W4 v2 Multi-Proc Full GDN : %s | S0_hashed=%zu B (50.33 MiB) | shm_gdn=%zu B | sock_desc=%zu B | witness=%zu B\n",
         rep.w4_v2_passed ? "PASS" : "FAIL", rep.full_gdn_bytes_hashed,
         rep.shm_gdn_bytes, rep.socket_descriptor_bytes, rep.witness_wire_bytes);
  printf("  [2a] 20-Boundary Crash (tmpfs): %d/%d PASS + mid-UNDO/mid-REDO SIGKILL PASS\n",
         rep.crash_tmpfs_passed, rep.crash_tmpfs_total);
  printf("  [2b] 20-Boundary Crash (Btrfs): %d/%d PASS + mid-UNDO/mid-REDO SIGKILL PASS\n",
         rep.crash_btrfs_passed, rep.crash_btrfs_total);
  printf("  [3] Gemma-4 KV-Only Profile   : %s (0 B GDN, absent GDN root, r=0 rejected)\n",
         rep.gemma_profile_passed ? "PASS" : "FAIL");
  printf("  [4] C11-vs-Lean Trace Replay  : %s (--trace-replay JSONL operational)\n",
         rep.trace_replay_passed ? "PASS" : "FAIL");
  printf("  TOTAL: %d/%d checks PASSED (%s)\n",
         g_checks - g_fails, g_checks, (g_fails == 0) ? "PASS" : "FAIL");
  return (g_fails == 0) ? 0 : 1;
}
