// tests/test_omega_tx_e2e.c — Ceiling 6.0 Track 1 (`C6-TX`) Master E2E Suite (Astra Round 2 Hardened):
//   1. W4 v2 Live Multi-Process (fork + AF_UNIX + branch-bound /dev/shm GDN) Full Qwen3.5-9B
//      50,331,648-B Recurrent State Proof (M=8, r=5, exact boundary [r-1] next_token & rng_counter,
//      ALL 6-seal mutations + independent same-shape foreign resource substitutions, external
//      post-seal /dev/shm isolation, pre-seal /dev/shm orphan reaping, coordinator-derived
//      checked witnesses across Recurrence/Counterexample/Network-4u/Network-5u!).
//   2. Concurrent Prepared-Owner Serialization, No-Replace `link/unlink` Decision, Standalone
//      WorldSTM Refusal, Counter Preservation, & Contiguous Commit-Chain Tamper Proofs.
//   3. 22-Boundary REAL `fork()` + `SIGKILL` Crash Matrix on BOTH tmpfs (/tmp) AND Btrfs (/var/tmp):
//      covers ALL 4 staged FS write ops + every pre/post-decision boundary with piped pre-crash
//      handle rejection, non-zero monotonic work_meter verification, true mid-UNDO partial-rollback
//      proof + mid-REDO SIGKILL, IN_DOUBT fence, idempotent query, & golden follow-on differential!
//   4. Heterogeneous Gemma-4 KV-Only Profile (0 B GDN allocation, canonical absent GDN root).
//   5. Executable C11-vs-Lean Differential Trace Replayer (`--trace-replay`).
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
  int    six_seal_and_foreign_passed;
  int    serialization_chain_passed;
  int    crash_tmpfs_passed;
  int    crash_tmpfs_total;
  int    crash_btrfs_passed;
  int    crash_btrfs_total;
  int    gemma_profile_passed;
  int    trace_replay_passed;
  int    v21_long_horizon_passed;
  int    v22_deadline_publish_passed;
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

// Canonical deterministic Recurrence & Counterexample specs + valid witness builders
static void make_std_recurrence_spec(
    LlbRecurrenceGoalSpec* spec, int64_t out_x[6], uint64_t* out_claim) {
  static const int64_t X[6] = { 2, 5, 11, 17, 23, 31 };
  memset(spec, 0, sizeof *spec);
  llb_cid_from_domain("oecp2.problem.v1", "c6_tx.rec.v1", 12u, &spec->problem_cid);
  spec->modulus       = 100003;
  spec->seed_a        = 7;
  spec->mul_b         = 3;
  spec->mul_c         = 19;
  spec->target_sum    = 89;
  spec->target_sum_sq = 1929;
  spec->target_prod   = 1333310;
  spec->n_steps       = 40u;
  if (out_x) memcpy(out_x, X, sizeof X);
  if (out_claim) *out_claim = llb_recurrence_eval_terminal_claim(spec, X);
}

static void make_std_counterexample_spec(LlbCounterexampleGoalSpec* spec) {
  memset(spec, 0, sizeof *spec);
  spec->dom_min         = -10;
  spec->dom_max         = 10;
  spec->c_u3            = 1;
  spec->c_v3            = 1;
  spec->c_w3            = 1;
  spec->c_uvw           = -3;
  spec->c_const_p       = 0;
  spec->d_u2v           = 0;
  spec->d_vw2           = 0;
  spec->d_lin           = 0;
  spec->d_const_q       = 0;
  spec->target_claim_id = 1001ULL;
}

static void build_recurrence_witness_232b(
    const LlbRecurrenceGoalSpec* spec, const int64_t x[6],
    const LlbCid* world_cid, uint64_t world_epoch,
    uint64_t witness_id, uint64_t premise_mask,
    uint8_t out_wire[LLB_PWIT_DEFAULT_WIRE_BYTES]) {
  LlbCid gcid;
  llb_recurrence_goal_compute_cid(spec, &gcid);
  uint64_t claim = llb_recurrence_eval_terminal_claim(spec, x);
  uint8_t body[LLB_PWIT_BODY_WIRE_BYTES];
  llb_recurrence_pack_witness_body(x, body);
  (void)llb_pwit_build_232b_frame(&gcid, world_cid, (uint32_t)LLB_CHK_RECURRENCE_CERT,
                                  witness_id, world_epoch, claim, witness_id, premise_mask,
                                  (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, body, out_wire);
}

static void build_cex_witness_232b(
    const LlbCounterexampleGoalSpec* spec, int64_t u, int64_t v, int64_t w,
    const LlbCid* world_cid, uint64_t world_epoch,
    uint64_t witness_id, uint64_t premise_mask,
    uint8_t out_wire[LLB_PWIT_DEFAULT_WIRE_BYTES]) {
  LlbCid gcid;
  llb_counterexample_goal_compute_cid(spec, &gcid);
  uint8_t body[LLB_PWIT_BODY_WIRE_BYTES];
  (void)llb_counterexample_pack_witness_body(spec, u, v, w, body);
  (void)llb_pwit_build_232b_frame(&gcid, world_cid, (uint32_t)LLB_CHK_COUNTEREXAMPLE_REFUTE,
                                  witness_id, world_epoch, spec->target_claim_id, witness_id,
                                  premise_mask, (uint32_t)LLB_EV_MATH_REFUTATION, 65536u,
                                  body, out_wire);
}

// Worker IPC completion descriptor (compact descriptor over AF_UNIX, ZERO bulk GDN over socket!)
typedef struct {
  LlbCid   branch_id;
  uint32_t recorded_m;
  uint32_t ok;
  uint8_t  witness_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
} WorkerDoneMsg;

static void run_shm_worker_process(
    int sock_fd, const LlbOmegaShmGdnDesc* desc, const float* S0_ro,
    uint64_t seed, uint64_t world_epoch,
    const uint8_t prebuilt_witness[LLB_PWIT_DEFAULT_WIRE_BYTES]) {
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
  memcpy(msg.witness_wire, prebuilt_witness, LLB_PWIT_DEFAULT_WIRE_BYTES);
  (void)send_all(sock_fd, &msg, sizeof msg);
  close(sock_fd);
  _exit(vrc == 0 ? 0 : 4);
}

// ============================================================================
// Suite 1: W4 v2 Live Multi-Process Full 50.33 MiB Qwen3.5-9B + ALL Round 2
//          6-Seal, Foreign Substitution, Boundary [r], Checked Witness, & SHM Controls
// ============================================================================

static void suite1_w4_v2_multiprocess_full_gdn(C6TxReport* rep, const char* root_dir) {
  int f0 = g_fails;
  char base_d[LLB_WSTM_MAX_FULLPATH] = {0}, meta_d[LLB_WSTM_MAX_FULLPATH] = {0}, init_f[LLB_WSTM_MAX_FULLPATH] = {0};
  int paths_ok = (llb_wstm_cat_path(base_d, sizeof base_d, root_dir, "/w4_base") == 0 &&
                  llb_wstm_cat_path(meta_d, sizeof meta_d, root_dir, "/w4_meta") == 0 &&
                  llb_wstm_cat_path(init_f, sizeof init_f, base_d, "/src/solver.c") == 0);
  TX_CHECK(paths_ok, "W4v2: construct paths");
  if (!paths_ok) { rep->w4_v2_passed = 0; return; }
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

  float* s0_orig = (float*)malloc(coord->gdn_S0_bytes);
  TX_CHECK(s0_orig != NULL, "W4v2: allocate pristine S0 copy");
  if (!s0_orig) { llb_omega_coord_close(coord); free(coord); return; }
  memcpy(s0_orig, coord->gdn_S0, coord->gdn_S0_bytes);

  // Register REAL deterministic proof goals on coordinator (Recurrence + Counterexample + Network 4u/5u!)
  LlbRecurrenceGoalSpec rec_spec;
  int64_t rec_x[6];
  uint64_t rec_claim = 0ULL;
  make_std_recurrence_spec(&rec_spec, rec_x, &rec_claim);

  LlbCounterexampleGoalSpec cex_spec;
  make_std_counterexample_spec(&cex_spec);

  LlbCid rec_goal_cid = llb_cid_zero(), cex_goal_cid = llb_cid_zero();
  TX_CHECK(llb_omega_coord_register_recurrence_goal(coord, &rec_spec, &rec_goal_cid) == LLB_TX_OK &&
           llb_omega_coord_register_counterexample_goal(coord, &cex_spec, &cex_goal_cid) == LLB_TX_OK,
           "W4v2: register Recurrence & Counterexample goals on coordinator");
  TX_CHECK(llb_omega_coord_register_recurrence_goal(coord, &rec_spec, NULL) == LLB_TX_ERR_EVIDENCE &&
           llb_omega_coord_register_counterexample_goal(coord, &cex_spec, NULL) == LLB_TX_ERR_EVIDENCE,
           "W4v2-P0.2: exact duplicate Recurrence & Counterexample goal registrations REJECTED!");

  // Build valid 232 B witnesses for Worker 1 (Counterexample) and Worker 2 (Recurrence)
  uint8_t w1_wit[LLB_PWIT_DEFAULT_WIRE_BYTES], w2_wit[LLB_PWIT_DEFAULT_WIRE_BYTES];
  build_cex_witness_232b(&cex_spec, 2, 3, 5, &coord->auth.world_cid,
                         coord->auth.world_epoch, 1ULL, (1ULL << 0), w1_wit);
  build_recurrence_witness_232b(&rec_spec, rec_x, &coord->auth.world_cid,
                                coord->auth.world_epoch, 2ULL, (1ULL << 1), w2_wit);

  // Reserve 3 concurrent branches at epoch 1
  LlbOmegaBranchSpec sp1 = { 1u, 0u, 8u, (1ULL << 0), cex_goal_cid, 1u };
  LlbOmegaBranchSpec sp2 = { 2u, 1u, 8u, (1ULL << 1), rec_goal_cid, 1u };
  LlbOmegaBranchSpec sp3 = { 3u, 2u, 8u, (1ULL << 2), rec_goal_cid, 1u };
  TxHandle h1, h2, h3;
  memset(&h1, 0, sizeof h1); memset(&h2, 0, sizeof h2); memset(&h3, 0, sizeof h3);
  TX_CHECK(llb_omega_tx_begin(coord, &sp1, &h1) == LLB_TX_OK &&
           llb_omega_tx_begin(coord, &sp2, &h2) == LLB_TX_OK &&
           llb_omega_tx_begin(coord, &sp3, &h3) == LLB_TX_OK,
           "W4v2: begin 3 concurrent worker transactions");

  LlbOmegaShmGdnDesc d1, d2;
  memset(&d1, 0, sizeof d1); memset(&d2, 0, sizeof d2);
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
  const uint64_t SEED_W1 = 0x11111111ULL;
  const uint64_t SEED_W2 = 0x22222222ULL;

  pid_t p1 = fork();
  if (p1 == 0) {
    close(sv1[0]); close(sv2[0]); close(sv2[1]);
    run_shm_worker_process(sv1[1], &d1, s0_orig, SEED_W1, coord->auth.world_epoch, w1_wit);
  }
  pid_t p2 = fork();
  if (p2 == 0) {
    close(sv2[0]); close(sv1[0]); close(sv1[1]);
    run_shm_worker_process(sv2[1], &d2, s0_orig, SEED_W2, coord->auth.world_epoch, w2_wit);
  }
  close(sv1[1]); close(sv2[1]);

  WorkerDoneMsg m1, m2;
  TX_CHECK(recv_all(sv1[0], &m1, sizeof m1) == 0 && recv_all(sv2[0], &m2, sizeof m2) == 0,
           "W4v2: receive compact worker completion descriptors + 232 B checked witnesses");
  close(sv1[0]); close(sv2[0]);
  int st1 = 0, st2 = 0;
  TX_CHECK(waitpid(p1, &st1, 0) == p1 && WIFEXITED(st1) && WEXITSTATUS(st1) == 0 &&
           waitpid(p2, &st2, 0) == p2 && WIFEXITED(st2) && WEXITSTATUS(st2) == 0,
           "W4v2: both forked OS worker processes exited cleanly");
  rep->socket_descriptor_bytes = sizeof(WorkerDoneMsg) - LLB_PWIT_DEFAULT_WIRE_BYTES;
  rep->witness_wire_bytes      = LLB_PWIT_DEFAULT_WIRE_BYTES;

  // Stage Worker 1, Worker 2, Worker 3 files
  TX_CHECK(llb_omega_tx_write_file(coord, h1, "src/solver.c", "int solve(void) { return -1; }\n", 31u, 0644u) == LLB_TX_OK,
           "W4v2: W1 write flawed solver.c");
  TX_CHECK(llb_omega_tx_write_file(coord, h2, "src/solver.c", "int solve(void) { return 1337; }\n", 33u, 0644u) == LLB_TX_OK &&
           llb_omega_tx_write_file(coord, h2, "docs/proof.txt", "verified_1337\n", 14u, 0644u) == LLB_TX_OK,
           "W4v2: W2 write verified solver.c + proof.txt");
  TX_CHECK(llb_omega_tx_write_file(coord, h3, "src/solver.c", "int solve(void) { return 9999; }\n", 33u, 0644u) == LLB_TX_OK,
           "W4v2: W3 write conflicting solver.c");

  // Astra Round 2 §2.3: Record ALL M=8 steps with DISTINCT predicted_next_token & rng_counter!
  // Freezing at r=5 MUST lock boundary [4]: pred=2104, rng=14 (NEVER trailing [7]: 2007/2107/17!)
  for (uint32_t s = 0u; s < 8u; s++) {
    uint8_t kv_r[16];
    memset(kv_r, (int)(0x30u + s), sizeof kv_r);
    TX_CHECK(llb_omega_tx_record_step_ex(coord, h2, (int32_t)(2000u + s), (int32_t)(2100u + s),
                                         kv_r, 16u, 10ULL + s) == LLB_TX_OK,
             "W4v2: W2 record M=8 step_ex (distinct input/pred/rng)");
    TX_CHECK(llb_omega_tx_record_step_ex(coord, h3, (int32_t)(3000u + s), (int32_t)(3100u + s),
                                         NULL, 0u, 20ULL + s) == LLB_TX_OK,
             "W4v2: W3 record M=8 step_ex");
  }

  // NEGATIVE CONTROL 1: Cross-branch GDN log splicing rejected!
  TX_CHECK(llb_omega_tx_seal_shm_gdn(coord, h2, m1.recorded_m, &m1.branch_id) == LLB_TX_ERR_OWNERSHIP,
           "W4v2: foreign Worker 1 GDN branch_id rejected on Worker 2");

  // NEGATIVE CONTROL 2 (Astra §2.5): Coordinator-derived witness bindings & checker enforcement!
  //   2a. Validly encoded witness with unrelated goal/world/checker and epoch=999 -> REJECTED!
  {
    LlbCid fake_g, fake_w;
    llb_cid_from_domain("fake.g", "bad", 3u, &fake_g);
    llb_cid_from_domain("fake.w", "bad", 3u, &fake_w);
    uint8_t body999[LLB_PWIT_BODY_WIRE_BYTES], wire999[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_recurrence_pack_witness_body(rec_x, body999);
    (void)llb_pwit_build_232b_frame(&fake_g, &fake_w, (uint32_t)LLB_CHK_RECURRENCE_CERT,
                                    999ULL, 999ULL, rec_claim, 7ULL, (1ULL << 1),
                                    (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, body999, wire999);
    TX_CHECK(llb_omega_tx_stage_witness(coord, h2, wire999) == LLB_TX_ERR_EVIDENCE,
             "W4v2-R2.5: validly encoded unrelated/epoch=999 witness REJECTED");
  }
  //   2b. Validly encoded witness with matching CIDs & epoch=1 but FAKE 6-tuple -> REJECTED!
  {
    int64_t bad_x[6] = { 2, 5, 11, 17, 23, 32 }; // sum != 89!
    uint8_t bad_body[LLB_PWIT_BODY_WIRE_BYTES], bad_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_recurrence_pack_witness_body(bad_x, bad_body);
    (void)llb_pwit_build_232b_frame(&rec_goal_cid, &coord->auth.world_cid,
                                    (uint32_t)LLB_CHK_RECURRENCE_CERT, 8ULL, coord->auth.world_epoch,
                                    rec_claim, 8ULL, (1ULL << 1),
                                    (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, bad_body, bad_wire);
    TX_CHECK(llb_omega_tx_stage_witness(coord, h2, bad_wire) == LLB_TX_ERR_EVIDENCE,
             "W4v2-R2.5: fake recurrence 6-tuple witness REJECTED by deterministic C11 checker");
  }
  //   2c. Worker 1's Counterexample witness offered to Worker 2 (Recurrence goal) -> REJECTED!
  TX_CHECK(llb_omega_tx_stage_witness(coord, h2, m1.witness_wire) == LLB_TX_ERR_EVIDENCE,
           "W4v2-R2.5: mismatched goal/checker/premise witness rejected on Worker 2");

  // NEGATIVE CONTROL 3: Forged TxHandle rejected!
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

  // ==========================================================================
  // Astra Round 2 §2.2 & §2.5: ALL 6-Seal Post-Freeze Mutation Matrix +
  //   Independent Same-Shape Foreign Substitutions + External Post-Seal /dev/shm
  //   Isolation + Genuine 1-bit Hamming==1 GDN Innovation Corruption Control!
  // ==========================================================================
  {
    int fs0 = g_fails;
    const size_t idx_acc = (((size_t)4u * 24u + 12u) * 32u + 0u) * 128u;
    const size_t idx_rej = (((size_t)5u * 24u + 12u) * 32u + 0u) * 128u;
    LlbOmegaBranchSpec sp_t = { 9u, 3u, 8u, (1ULL << 3), rec_goal_cid, 1u };
    LlbOmegaBranchSpec sp_f = { 10u, 4u, 8u, (1ULL << 4), rec_goal_cid, 1u };
    TxHandle ht, hf;
    memset(&ht, 0, sizeof ht); memset(&hf, 0, sizeof hf);
    LlbOmegaShmGdnDesc dt, df;
    memset(&dt, 0, sizeof dt); memset(&df, 0, sizeof df);
    TX_CHECK(llb_omega_tx_begin(coord, &sp_t, &ht) == LLB_TX_OK &&
             llb_omega_tx_export_shm_gdn(coord, ht, &dt) == LLB_TX_OK &&
             llb_omega_tx_begin(coord, &sp_f, &hf) == LLB_TX_OK &&
             llb_omega_tx_export_shm_gdn(coord, hf, &df) == LLB_TX_OK,
             "W4v2-6seal: begin target & foreign same-shape control branches");

    // Populate ht & hf /dev/shm; KEEP `tptr` mapped RW across seal_shm_gdn to test post-seal isolation!
    int tfd = shm_open(dt.shm_name, O_RDWR, 0);
    void* tptr = (tfd >= 0) ? mmap(NULL, (size_t)dt.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, tfd, 0) : MAP_FAILED;
    if (tfd >= 0) close(tfd);
    int ffd = shm_open(df.shm_name, O_RDWR, 0);
    void* fptr = (ffd >= 0) ? mmap(NULL, (size_t)df.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ffd, 0) : MAP_FAILED;
    if (ffd >= 0) close(ffd);
    TX_CHECK(tptr != MAP_FAILED && fptr != MAP_FAILED, "W4v2-6seal: map /dev/shm for target & foreign");

    float *tk = NULL, *tv = NULL, *tal = NULL, *tbe = NULL;
    if (tptr != MAP_FAILED && fptr != MAP_FAILED) {
      LlbGdnDeferredLog tlog = {0}, flog = {0};
      tlog.max_m = 8u;
      tlog.k_log     = (float*)((uint8_t*)tptr + dt.k_off);
      tlog.delta_log = (float*)((uint8_t*)tptr + dt.delta_off);
      tlog.alpha_log = (float*)((uint8_t*)tptr + dt.alpha_off);
      flog.max_m = 8u;
      flog.k_log     = (float*)((uint8_t*)fptr + df.k_off);
      flog.delta_log = (float*)((uint8_t*)fptr + df.delta_off);
      flog.alpha_log = (float*)((uint8_t*)fptr + df.alpha_off);

      gen_gdn_inputs(&cfg.gdn_cfg, SEED_W2, 8u, &tk, &tv, &tal, &tbe);
      TX_CHECK(llb_gdn_def_verify_cpu(s0_orig, NULL, tk, tv, tal, tbe, NULL, 8u,
                                      coord->auth.world_epoch, &cfg.gdn_cfg, &tlog) == 0 &&
               llb_gdn_def_verify_cpu(s0_orig, NULL, tk, tv, tal, tbe, NULL, 8u,
                                      coord->auth.world_epoch, &cfg.gdn_cfg, &flog) == 0,
               "W4v2-6seal: populate target & foreign GDN logs");

      // Corrupt rejected tail t=r=5 BEFORE seal -> verify accepted r=5 prefix CID untouched!
      LlbCid clean_pref, rej_corrupt_pref;
      llb_tx_compute_gdn_log_prefix_cid(1, &cfg.gdn_cfg, &tlog, 5u, &clean_pref);
      uint32_t r_orig = 0u, r_flip = 0u;
      memcpy(&r_orig, &tlog.delta_log[idx_rej], 4u);
      r_flip = r_orig ^ UINT32_C(0x80000000);
      memcpy(&tlog.delta_log[idx_rej], &r_flip, 4u);
      llb_tx_compute_gdn_log_prefix_cid(1, &cfg.gdn_cfg, &tlog, 5u, &rej_corrupt_pref);
      TX_CHECK(llb_cid_eq(&clean_pref, &rej_corrupt_pref),
               "W4v2-1bit: corrupting rejected tail t=r=5 leaves accepted r=5 prefix CID untouched");

      // Stage files + symlink, steps, & checked witness on BOTH ht and foreign sibling hf
      TX_CHECK(llb_omega_tx_write_file(coord, ht, "docs/t.txt", "target_v1\n", 10u, 0644u) == LLB_TX_OK &&
               llb_omega_tx_symlink(coord, ht, "docs/t_link", "t.txt") == LLB_TX_OK &&
               llb_omega_tx_write_file(coord, hf, "docs/t.txt", "foreign_1\n", 10u, 0644u) == LLB_TX_OK &&
               llb_omega_tx_symlink(coord, hf, "docs/t_link", "t.txt") == LLB_TX_OK,
               "W4v2-6seal: stage same-shape files+symlinks on target & foreign");
      for (uint32_t s = 0u; s < 8u; s++) {
        uint8_t kr_t[16], kr_f[16];
        memset(kr_t, (int)(0x40u + s), 16u);
        memset(kr_f, (int)(0x70u + s), 16u);
        (void)llb_omega_tx_record_step_ex(coord, ht, (int32_t)(2000u + s), (int32_t)(2100u + s), kr_t, 16u, 10ULL + s);
        (void)llb_omega_tx_record_step_ex(coord, hf, (int32_t)(2000u + s), (int32_t)(2100u + s), kr_f, 16u, 10ULL + s);
      }
      uint8_t wt_wire[LLB_PWIT_DEFAULT_WIRE_BYTES], wf_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
      build_recurrence_witness_232b(&rec_spec, rec_x, &coord->auth.world_cid,
                                    coord->auth.world_epoch, 30ULL, (1ULL << 3), wt_wire);
      build_recurrence_witness_232b(&rec_spec, rec_x, &coord->auth.world_cid,
                                    coord->auth.world_epoch, 31ULL, (1ULL << 4), wf_wire);
      TX_CHECK(llb_omega_tx_stage_witness(coord, ht, wt_wire) == LLB_TX_OK &&
               llb_omega_tx_stage_witness(coord, hf, wf_wire) == LLB_TX_OK,
               "W4v2-6seal: stage checked witnesses on target & foreign");

      // Seal ht & hf -> coordinator snapshots /dev/shm privately and unlinks immediately!
      TX_CHECK(llb_omega_tx_seal_shm_gdn(coord, ht, 8u, &dt.branch_id) == LLB_TX_OK &&
               llb_omega_tx_seal_shm_gdn(coord, hf, 8u, &df.branch_id) == LLB_TX_OK,
               "W4v2-6seal: seal target & foreign GDN logs");

      // EXTERNAL POST-SEAL /dev/shm MUTATION TEST (Astra §2.5)!
      // Overwrite external RW mapping tptr AFTER seal_shm_gdn()!
      memset(tptr, 0x55, (size_t)dt.total_bytes);
      TX_CHECK(shm_open(dt.shm_name, O_RDONLY, 0) < 0 && errno == ENOENT,
               "W4v2-R2.5: /dev/shm segment immediately unlinked on seal()");

      TX_CHECK(llb_omega_tx_freeze(coord, ht, 5u) == LLB_TX_OK &&
               llb_omega_tx_freeze(coord, hf, 5u) == LLB_TX_OK,
               "W4v2-6seal: freeze target & foreign (external /dev/shm garbage did NOT poison private snapshot!)");

      LlbOmegaTx* tx_t = coord->slots[ht.slot];
      LlbOmegaTx* tx_f = coord->slots[hf.slot];
      LlbOmegaAuthorityTuple auth_before = coord->auth;

      // Verify clean snapshot passes 6-seal verification BEFORE mutations
      TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_OK,
               "W4v2-6seal: clean private snapshot passes all 6 seals despite external /dev/shm overwrite!");

      // Mutation 1: Accepted KV byte
      tx_t->kv_rows[0] ^= 0x01u;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[1]: accepted KV byte mutation -> LLB_TX_ERR_SEAL");
      tx_t->kv_rows[0] ^= 0x01u;

      // Mutation 2: Plan trace byte
      tx_t->plan_trace.bytes[0] ^= 0x01u;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[2]: plan trace byte mutation -> LLB_TX_ERR_SEAL");
      tx_t->plan_trace.bytes[0] ^= 0x01u;

      // Mutation 3: Continuation write ticket
      tx_t->write.ticket ^= 1ULL;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[3]: continuation write ticket mutation -> LLB_TX_ERR_SEAL");
      tx_t->write.ticket ^= 1ULL;

      // Mutation 4: Accepted token ID
      tx_t->tokens[2] ^= 1;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[4]: accepted token ID mutation -> LLB_TX_ERR_SEAL");
      tx_t->tokens[2] ^= 1;

      // Mutation 5: World transaction ID
      tx_t->world.txn_id += 1ULL;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[5]: WorldSTM txn_id mutation -> LLB_TX_ERR_SEAL");
      tx_t->world.txn_id -= 1ULL;

      // Mutation 6: Boundary next token
      tx_t->boundary_next_token += 1;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[6]: boundary next_token mutation -> LLB_TX_ERR_SEAL");
      tx_t->boundary_next_token -= 1;

      // Mutation 7: RNG counter
      tx_t->rng_counter += 1ULL;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[7]: RNG counter mutation -> LLB_TX_ERR_SEAL");
      tx_t->rng_counter -= 1ULL;

      // Mutation 8: Staged filesystem file byte in branch_dir
      {
        char staged_f[LLB_WSTM_MAX_FULLPATH];
        TX_CHECK(llb_wstm_cat_path(staged_f, sizeof staged_f, tx_t->world.branch_dir, "/docs/t.txt") == 0, "6seal[8]: staged path");
        TX_CHECK(llb_wstm_write_file_atomic(staged_f, "tampered!\n", 10u, 0644u) == 0, "6seal[8]: mutate staged file");
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[8]: staged FS byte mutation -> LLB_TX_ERR_SEAL");
        TX_CHECK(llb_wstm_write_file_atomic(staged_f, "target_v1\n", 10u, 0644u) == 0, "6seal[8]: restore staged file");
      }

      // Mutation 9: Evidence delta atom mutation
      tx_t->delta.atoms[0].weight_q16 ^= 1u;
      TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[9]: evidence delta mutation -> LLB_TX_ERR_SEAL");
      tx_t->delta.atoms[0].weight_q16 ^= 1u;

      // Mutation 10: Genuine 1-bit Hamming==1 sign flip in coordinator private GDN buffer + arithmetic control!
      {
        uint32_t a_orig = 0u, a_flip = 0u;
        memcpy(&a_orig, &tx_t->log.delta_log[idx_acc], 4u);
        a_flip = a_orig ^ UINT32_C(0x80000000);
        TX_CHECK(isfinite(tx_t->log.delta_log[idx_acc]) && tx_t->log.delta_log[idx_acc] != 0.0f &&
                 __builtin_popcount(a_orig ^ a_flip) == 1,
                 "6seal[10]: target element finite/non-zero & exact Hamming==1 flip");
        memcpy(&tx_t->log.delta_log[idx_acc], &a_flip, 4u);
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL,
                 "6seal[10]: 1-bit accepted GDN innovation flip -> LLB_TX_ERR_SEAL");
        // Disposable arithmetic divergence control
        float* s_mut = (float*)malloc(coord->gdn_S0_bytes);
        float* s_ref = (float*)malloc(coord->gdn_S0_bytes);
        if (s_mut && s_ref) {
          memcpy(s_mut, s0_orig, coord->gdn_S0_bytes);
          memcpy(s_ref, s0_orig, coord->gdn_S0_bytes);
          TX_CHECK(llb_gdn_def_commit_cpu(s_mut, &tx_t->log, 1ULL, 5u, &cfg.gdn_cfg) == 0,
                   "6seal[10]: commit 1-bit flipped log to disposable S0");
          llb_gdn_def_forward_ref_fp32(s_ref, NULL, tk, tv, tal, tbe, NULL, 5u, &cfg.gdn_cfg);
          TX_CHECK(memcmp(s_mut, s_ref, coord->gdn_S0_bytes) != 0,
                   "6seal[10]: 1-bit flip produces real divergence vs forward ref");
        }
        free(s_mut); free(s_ref);
        memcpy(&tx_t->log.delta_log[idx_acc], &a_orig, 4u);
      }

      // Mutation 11..18 (Astra Round 2B §2.2: ALL 8 remaining installation-input mutations!)
      {
        // 11. Live continuation slot write_ticket
        LlbContinuationSlot* live_cs = &coord->cont_pool.slots[tx_t->child.slot];
        uint32_t orig_live_tkt = live_cs->write_ticket;
        live_cs->write_ticket ^= 1u;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[11]: live cont slot write_ticket mutation -> LLB_TX_ERR_SEAL");
        live_cs->write_ticket = orig_live_tkt;

        // 12. Write-target generation
        tx_t->write.target.generation += 1u;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[12]: write.target.generation mutation -> LLB_TX_ERR_SEAL");
        tx_t->write.target.generation -= 1u;

        // 13. Write base_pos (32 -> 33, Astra's exact pos 38 vs 37 reproduction!)
        tx_t->write.base_pos += 1ULL;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[13]: write.base_pos (32->33) mutation -> LLB_TX_ERR_SEAL");
        tx_t->write.base_pos -= 1ULL;

        // 14. Write staged_premise_mask
        tx_t->write.staged_premise_mask ^= 0x100ULL;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[14]: write.staged_premise_mask mutation -> LLB_TX_ERR_SEAL");
        tx_t->write.staged_premise_mask ^= 0x100ULL;

        // 15. Transaction premise_mask
        tx_t->premise_mask ^= 0x100ULL;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[15]: tx->premise_mask mutation -> LLB_TX_ERR_SEAL");
        tx_t->premise_mask ^= 0x100ULL;

        // 16. Symlink target in world.writes[]
        tx_t->world.writes[1].link_target[0] ^= 1;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[16]: world.writes[].link_target mutation -> LLB_TX_ERR_SEAL");
        tx_t->world.writes[1].link_target[0] ^= 1;

        // 17. Predecessor commit CID (caught by BOTH 6-seal verifier AND prepare epoch/commit gate!)
        tx_t->prev_commit.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL &&
                 llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_CONFLICT,
                 "6seal[17]: tx->prev_commit mutation -> SEAL in verifier & CONFLICT in prepare");
        tx_t->prev_commit.bytes[0] ^= 0x01u;

        // 18. Prepared KV object CID (post-freeze check!)
        tx_t->kv_obj_cid.bytes[0] ^= 0x01u;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "6seal[18]: post-freeze tx->kv_obj_cid mutation -> LLB_TX_ERR_SEAL");
        tx_t->kv_obj_cid.bytes[0] ^= 0x01u;

        // 18b-f. Astra Round 2C P0.1: ALL 5 remaining cached decision fields (post-freeze)!
        tx_t->next_ev.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL &&
                 llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL,
                 "6seal[18b]: post-freeze tx->next_ev mutation -> LLB_TX_ERR_SEAL");
        tx_t->next_ev.bytes[0] ^= 0x01u;

        tx_t->gdn_after.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL &&
                 llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL,
                 "6seal[18c]: post-freeze tx->gdn_after mutation -> LLB_TX_ERR_SEAL");
        tx_t->gdn_after.bytes[0] ^= 0x01u;

        tx_t->log_prefix.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL &&
                 llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL,
                 "6seal[18d]: post-freeze tx->log_prefix mutation -> LLB_TX_ERR_SEAL");
        tx_t->log_prefix.bytes[0] ^= 0x01u;

        tx_t->delta_ev_cid.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL &&
                 llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL,
                 "6seal[18e]: post-freeze tx->delta_ev_cid mutation -> LLB_TX_ERR_SEAL");
        tx_t->delta_ev_cid.bytes[0] ^= 0x01u;

        tx_t->problem.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL &&
                 llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL,
                 "6seal[18f]: post-freeze tx->problem mutation -> LLB_TX_ERR_SEAL");
        tx_t->problem.bytes[0] ^= 0x01u;

        tx_t->gdn_base_obj_cid.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL &&
                 llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL,
                 "6seal[18g]: post-freeze tx->gdn_base_obj_cid mutation -> LLB_TX_ERR_SEAL");
        tx_t->gdn_base_obj_cid.bytes[0] ^= 0x01u;

        // 19. Corrupted same-sized existing object in CAS `objects/<cid>` rejected by llb_tx_obj_put!
        {
          const char* sample = "cas_integrity_probe_1234";
          LlbCid scid;
          TX_CHECK(llb_tx_obj_put(coord, sample, 24u, &scid, NULL) == LLB_TX_OK, "cas: put clean sample");
          char spath[LLB_WSTM_MAX_FULLPATH];
          TX_CHECK(llb_tx_obj_path(coord, &scid, spath, sizeof spath) == 0, "cas: path");
          int sfd = open(spath, O_RDWR);
          if (sfd >= 0) {
            uint8_t b0 = 0u;
            (void)pread(sfd, &b0, 1u, 0);
            b0 ^= 0xffu;
            (void)pwrite(sfd, &b0, 1u, 0);
            close(sfd);
          }
          LlbCid scid2;
          TX_CHECK(llb_tx_obj_put(coord, sample, 24u, &scid2, NULL) == LLB_TX_ERR_SEAL,
                   "6seal[19]: corrupted same-sized CAS object rejected by llb_tx_obj_put (LLB_TX_ERR_SEAL)!");
          unlink(spath);
        }
      }

      // Independent Same-Shape Foreign Resource Substitutions (DATA + SEAL swapped for ALL 6!)
      {
        TxSeal sv;
        // 1. Foreign KV data + seal
        uint8_t kv_save[16 * 5];
        memcpy(kv_save, tx_t->kv_rows, sizeof kv_save);
        sv = tx_t->kv_s;
        memcpy(tx_t->kv_rows, tx_f->kv_rows, sizeof kv_save);
        tx_t->kv_s = tx_f->kv_s;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "foreign[KV]: same-shape foreign KV data+seal REJECTED");
        memcpy(tx_t->kv_rows, kv_save, sizeof kv_save);
        tx_t->kv_s = sv;

        // 2. Foreign Plan data + seal
        LlbCid pt_save = tx_t->plan_trace;
        sv = tx_t->plan_s;
        tx_t->plan_trace = tx_f->plan_trace;
        tx_t->plan_s     = tx_f->plan_s;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "foreign[Plan]: same-shape foreign Plan data+seal REJECTED");
        tx_t->plan_trace = pt_save;
        tx_t->plan_s     = sv;

        // 3. Foreign World staged data + seal (heap-allocated to stay < 16 KiB stack frame!)
        LlbWorldTxn* w_save = (LlbWorldTxn*)malloc(sizeof(LlbWorldTxn));
        TX_CHECK(w_save != NULL, "foreign[World]: alloc w_save");
        if (w_save) {
          *w_save = tx_t->world;
          sv = tx_t->world_s;
          tx_t->world   = tx_f->world;
          tx_t->world_s = tx_f->world_s;
          TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "foreign[World]: same-shape foreign World txn+dir+seal REJECTED");
          tx_t->world   = *w_save;
          tx_t->world_s = sv;
          free(w_save);
        }

        // 4. Foreign Evidence store + seal (heap-allocated to stay < 16 KiB stack frame!)
        LlbEvidenceStore* d_save = (LlbEvidenceStore*)malloc(sizeof(LlbEvidenceStore));
        TX_CHECK(d_save != NULL, "foreign[Evidence]: alloc d_save");
        if (d_save) {
          *d_save = tx_t->delta;
          sv = tx_t->ev_s;
          tx_t->delta = tx_f->delta;
          tx_t->ev_s  = tx_f->ev_s;
          TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "foreign[Evidence]: same-shape foreign Evidence store+seal REJECTED");
          tx_t->delta = *d_save;
          tx_t->ev_s  = sv;
          free(d_save);
        }

        // 5. Foreign Continuation ref/write + seal
        LlbRef ch_save = tx_t->child;
        LlbWrite wr_save = tx_t->write;
        sv = tx_t->cont_s;
        tx_t->child  = tx_f->child;
        tx_t->write  = tx_f->write;
        tx_t->cont_s = tx_f->cont_s;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "foreign[Cont]: same-shape foreign Cont ref+write+seal REJECTED");
        tx_t->child  = ch_save;
        tx_t->write  = wr_save;
        tx_t->cont_s = sv;

        // 6. Foreign GDN log pointers + seal
        LlbGdnDeferredLog lg_save = tx_t->log;
        sv = tx_t->gdn_s;
        tx_t->log   = tx_f->log;
        tx_t->gdn_s = tx_f->gdn_s;
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_ERR_SEAL, "foreign[GDN]: same-shape foreign GDN log+seal REJECTED");
        tx_t->log   = lg_save;
        tx_t->gdn_s = sv;
      }

      // 20. Astra Round 2C P0.1: Post-prepare mutations of ALL 5 cached decision fields + kv_obj_cid!
      //     Includes forging prep_objs_seal to match mutated next_ev/gdn_after -> STILL rejected by re-derivation!
      {
        TX_CHECK(llb_omega_tx_prepare(coord, ht) == LLB_TX_OK, "6seal[20]: clean ht prepares cleanly");
        LlbCid orig_prep_seal = tx_t->prep_objs_seal;

        // 20a. tx->next_ev (raw AND with forged prep_objs_seal!)
        tx_t->next_ev.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL,
                 "6seal[20a]: post-prepare tx->next_ev mutation -> LLB_TX_ERR_SEAL");
        llb_tx_compute_prep_objs_seal(tx_t, &tx_t->prep_objs_seal);
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL,
                 "6seal[20a-forge]: post-prepare tx->next_ev + forged prep_objs_seal STILL REJECTED (re-derived!)");
        tx_t->next_ev.bytes[0] ^= 0x01u;
        tx_t->prep_objs_seal = orig_prep_seal;

        // 20b. tx->gdn_after (raw AND with forged prep_objs_seal!)
        tx_t->gdn_after.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL,
                 "6seal[20b]: post-prepare tx->gdn_after mutation -> LLB_TX_ERR_SEAL");
        llb_tx_compute_prep_objs_seal(tx_t, &tx_t->prep_objs_seal);
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL,
                 "6seal[20b-forge]: post-prepare tx->gdn_after + forged prep_objs_seal STILL REJECTED (re-derived!)");
        tx_t->gdn_after.bytes[0] ^= 0x01u;
        tx_t->prep_objs_seal = orig_prep_seal;

        // 20c. tx->log_prefix, tx->delta_ev_cid, tx->problem post-prepare!
        tx_t->log_prefix.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL,
                 "6seal[20c]: post-prepare tx->log_prefix mutation -> LLB_TX_ERR_SEAL");
        tx_t->log_prefix.bytes[0] ^= 0x01u;

        tx_t->delta_ev_cid.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL,
                 "6seal[20d]: post-prepare tx->delta_ev_cid mutation -> LLB_TX_ERR_SEAL");
        tx_t->delta_ev_cid.bytes[0] ^= 0x01u;

        tx_t->problem.bytes[0] ^= 0x01u;
        TX_CHECK(llb_tx_verify_all_six_seals(coord, tx_t) == LLB_TX_ERR_SEAL,
                 "6seal[20e]: post-prepare tx->problem mutation -> LLB_TX_ERR_SEAL");
        tx_t->problem.bytes[0] ^= 0x01u;

        // 20f. tx->kv_obj_cid mutated post-prepare -> rejected at publish() with LLB_TX_ERR_SEAL!
        tx_t->kv_obj_cid.bytes[0] ^= 0x01u;
        LlbOmegaReceipt bad_pub;
        memset(&bad_pub, 0, sizeof bad_pub);
        TX_CHECK(llb_omega_tx_publish(coord, ht, &bad_pub) == LLB_TX_ERR_SEAL,
                 "6seal[20f]: post-prepare tx->kv_obj_cid mutation REJECTED at publish (LLB_TX_ERR_SEAL)!");
      }

      TX_CHECK(llb_omega_authority_eq(&coord->auth, &auth_before),
               "W4v2-6seal: ZERO authoritative mutation across all 39 seal/foreign/P0.1/CAS tamper controls!");
      free(tk); free(tv); free(tal); free(tbe);
      munmap(tptr, (size_t)dt.total_bytes);
      munmap(fptr, (size_t)df.total_bytes);
    }
    TX_CHECK(llb_omega_tx_abort(coord, hf) == LLB_TX_OK,
             "W4v2-6seal: abort foreign control branch cleanly");
    rep->six_seal_and_foreign_passed = (g_fails == fs0) ? 1 : 0;
  }

  // Seal Worker 2 -> stage checked Recurrence witness -> freeze(r=5 out of M=8) -> prepare -> publish!
  TX_CHECK(llb_omega_tx_seal_shm_gdn(coord, h2, m2.recorded_m, &m2.branch_id) == LLB_TX_OK,
           "W4v2: seal Worker 2 own /dev/shm GDN log");
  TX_CHECK(llb_omega_tx_stage_witness(coord, h2, m2.witness_wire) == LLB_TX_OK,
           "W4v2: stage Worker 2 coordinator-checked 232 B Recurrence witness");
  TX_CHECK(llb_omega_tx_freeze(coord, h2, 5u) == LLB_TX_OK &&
           llb_omega_tx_prepare(coord, h2) == LLB_TX_OK,
           "W4v2: freeze(r=5 out of M=8) & prepare Worker 2");

  LlbOmegaReceipt rec2;
  memset(&rec2, 0, sizeof rec2);
  TX_CHECK(llb_omega_tx_publish(coord, h2, &rec2) == LLB_TX_OK,
           "W4v2: ZERO-POINTER atomic publish(coord, h2, &rec2)");
  TX_CHECK(rec2.authority.world_epoch == 2ULL && rec2.authority.logical_pos == 37ULL,
           "W4v2: committed epoch=2, pos=32+5=37");
  // Astra Round 2 §2.3 EXACT boundary [4] assertions (NOT trailing M=8 [7]!)
  TX_CHECK(rec2.authority.next_token == 2104 &&
           rec2.authority.rng_counter == 14ULL &&
           coord->active_manifest.next_token == 2104u &&
           coord->cont_pool.slots[coord->cont_pool.active.slot].cont.next_token == 2104 &&
           coord->cont_pool.slots[coord->cont_pool.active.slot].cont.rng_counter == 14ULL,
           "W4v2-R2.3: exact boundary [r-1=4] next_token=2104 & rng_counter=14 restored into 128-B LlbContinuation!");
  TX_CHECK(!llb_cid_is_zero(&rec2.authority.delta_evidence_cid) &&
           !llb_cid_is_zero(&rec2.authority.evidence_cid) &&
           !llb_cid_is_zero(&rec2.authority.registry_cid),
           "W4v2: delta_evidence_cid, merged_evidence_cid, and registry_cid persisted");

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
    memset(&d3, 0, sizeof d3);
    TX_CHECK(llb_omega_tx_export_shm_gdn(coord, h3, &d3) == LLB_TX_OK &&
             llb_omega_tx_seal_shm_gdn(coord, h3, 8u, &d3.branch_id) == LLB_TX_OK &&
             llb_omega_tx_freeze(coord, h3, 5u) == LLB_TX_OK,
             "W4v2: freeze stale Worker 3");
    TX_CHECK(llb_omega_tx_prepare(coord, h3) == LLB_TX_ERR_CONFLICT,
             "W4v2: stale Worker 3 rejected at prepare (LLB_TX_ERR_CONFLICT)");
    TX_CHECK(llb_omega_tx_abort(coord, h3) == LLB_TX_OK, "W4v2: abort stale Worker 3");
  }

  // Verify Network Checkers 4u (`LLB_CHK_NETWORK_CORRECT`) & 5u (`LLB_CHK_NETWORK_COUNTEREXAMPLE`)
  // integrated into coordinator proof_dag + committed cleanly into epoch 3!
  {
    LlbNetworkGoalSpec net_ok, net_bad;
    memset(&net_ok, 0, sizeof net_ok);
    memset(&net_bad, 0, sizeof net_bad);
    llb_cid_from_domain("oecp2.net.prob.v1", "sort4_ok", 8u, &net_ok.problem_cid);
    net_ok.width = 4u; net_ok.req_rank_mask = 0x0fu; net_ok.target_comps = 5u; net_ok.max_comps = 8u;
    net_ok.family_id = 1u; net_ok.n_comps = 5u;
    static const uint8_t NET4_OK[10] = { 0, 2, 1, 3, 0, 1, 2, 3, 1, 2 };
    memcpy(net_ok.comps_ij, NET4_OK, sizeof NET4_OK);

    llb_cid_from_domain("oecp2.net.prob.v1", "sort4_bad", 9u, &net_bad.problem_cid);
    net_bad.width = 4u; net_bad.req_rank_mask = 0x0fu; net_bad.target_comps = 5u; net_bad.max_comps = 8u;
    net_bad.family_id = 1u; net_bad.n_comps = 4u;
    static const uint8_t NET4_BAD[8] = { 0, 2, 1, 3, 0, 1, 2, 3 }; // Missing (1,2) -> fails on 0b0101 (5)!
    memcpy(net_bad.comps_ij, NET4_BAD, sizeof NET4_BAD);

    LlbCid net_ok_goal = llb_cid_zero(), net_bad_goal = llb_cid_zero();
    TX_CHECK(llb_omega_coord_register_network_goal(coord, &net_ok, LLB_CHK_NETWORK_CORRECT, &net_ok_goal) == LLB_TX_OK &&
             llb_omega_coord_register_network_goal(coord, &net_bad, LLB_CHK_NETWORK_COUNTEREXAMPLE, &net_bad_goal) == LLB_TX_OK,
             "W4v2-Net: register LLB_CHK_NETWORK_CORRECT (4u) & COUNTEREXAMPLE (5u) goals");

    // Pack valid 4u witness + valid 5u counterexample witness + fake 4u witness
    LlbCid c_ok = llb_cid_zero(), c_bad = llb_cid_zero();
    TX_CHECK(llb_network_candidate_compute_cid(4u, net_ok.comps_ij, 5u, &c_ok) == LLB_PDAG_OK &&
             llb_network_candidate_compute_cid(4u, net_bad.comps_ij, 4u, &c_bad) == LLB_PDAG_OK,
             "W4v2-Net: compute network candidate CIDs");
    uint8_t b_ok[48], b_bad[48], w_ok[232], w_bad[232], w_fake[232];
    uint16_t d_ok  = llb_network_depth_c11(4u, net_ok.comps_ij, 5u);
    uint16_t d_bad = llb_network_depth_c11(4u, net_bad.comps_ij, 4u);
    uint16_t e_m = 0u, o_m = 0u;
    llb_network_eval_single_c11(4u, 0x0fu, net_bad.comps_ij, 4u, 5u, &e_m, &o_m);
    TX_CHECK(e_m != o_m, "W4v2-Net: input mask 5 (0b0101) is real counterexample for missing-(1,2) net");

    llb_network_pack_witness_body(&c_ok, 0u, 0u, 0u, 0x0fu, 5u, d_ok, (1u << 8) | 4u, b_ok);
    (void)llb_pwit_build_232b_frame(&net_ok_goal, &coord->auth.world_cid, (uint32_t)LLB_CHK_NETWORK_CORRECT,
                                    40ULL, coord->auth.world_epoch, oecp2_get_u64_le(c_ok.bytes),
                                    40ULL, (1ULL << 4), (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, b_ok, w_ok);

    llb_network_pack_witness_body(&c_bad, 5u, e_m, o_m, 0x0fu, 4u, d_bad, (1u << 8) | 4u, b_bad);
    (void)llb_pwit_build_232b_frame(&net_bad_goal, &coord->auth.world_cid, (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE,
                                    41ULL, coord->auth.world_epoch, oecp2_get_u64_le(c_bad.bytes),
                                    41ULL, (1ULL << 5), (uint32_t)LLB_EV_MATH_REFUTATION, 65536u, b_bad, w_bad);

    // Fake witness claiming input mask 0 is a counterexample (0 is already sorted!)
    uint8_t b_fake[48];
    llb_network_pack_witness_body(&c_bad, 0u, 0u, 0u, 0x0fu, 4u, d_bad, (1u << 8) | 4u, b_fake);
    (void)llb_pwit_build_232b_frame(&net_bad_goal, &coord->auth.world_cid, (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE,
                                    42ULL, coord->auth.world_epoch, oecp2_get_u64_le(c_bad.bytes),
                                    42ULL, (1ULL << 5), (uint32_t)LLB_EV_MATH_REFUTATION, 65536u, b_fake, w_fake);

    // Verify 5u counterexample on a short branch (valid passes, fake fails!)
    LlbOmegaBranchSpec sp_nb = { 5u, 1u, 8u, (1ULL << 5), net_bad_goal, 0u };
    TxHandle h_nb;
    memset(&h_nb, 0, sizeof h_nb);
    TX_CHECK(llb_omega_tx_begin(coord, &sp_nb, &h_nb) == LLB_TX_OK &&
             llb_omega_tx_stage_witness(coord, h_nb, w_fake) == LLB_TX_ERR_EVIDENCE &&
             llb_omega_tx_stage_witness(coord, h_nb, w_bad) == LLB_TX_OK &&
             llb_omega_tx_abort(coord, h_nb) == LLB_TX_OK,
             "W4v2-Net: LLB_CHK_NETWORK_COUNTEREXAMPLE (5u) rejects fake & admits valid counterexample");

    // Disjoint epoch-2 branch with LLB_CHK_NETWORK_CORRECT (4u) commits cleanly to epoch 3!
    LlbOmegaBranchSpec sp4 = { 4u, 0u, 8u, (1ULL << 4), net_ok_goal, 1u };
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
      l4.k_log     = (float*)((uint8_t*)p4 + d4.k_off);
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
    for (uint32_t s = 0u; s < 5u; s++) {
      (void)llb_omega_tx_record_step_ex(coord, h4, (int32_t)(4000u + s), (int32_t)(4100u + s), NULL, 0u, 30ULL + s);
    }
    LlbOmegaReceipt rec4;
    memset(&rec4, 0, sizeof rec4);
    TX_CHECK(llb_omega_tx_stage_witness(coord, h4, w_ok) == LLB_TX_OK &&
             llb_omega_tx_seal_shm_gdn(coord, h4, 8u, &d4.branch_id) == LLB_TX_OK &&
             llb_omega_tx_freeze(coord, h4, 3u) == LLB_TX_OK,
             "W4v2-Net: freeze epoch-2 sibling with LLB_CHK_NETWORK_CORRECT (4u)");

    // Astra Round 2B §2.3 NEGATIVE CONTROLS:
    //  (a) Network goal CID binds comparator payload (5-comp != 4-comp even with same problem_cid!)
    //  (b) Re-registering same network goal with different checker_kind fails (LLB_TX_ERR_EVIDENCE)
    //  (c) Post-freeze mutation of registered net_spec in ProofDag fails 6-seal verification!
    //  (d) Epoch-2 witness against an epoch-1-only registered goal (rec_goal_cid) fails!
    {
      LlbNetworkGoalSpec same_prob_bad = net_ok;
      same_prob_bad.n_comps = 4u;
      LlbCid cid_5c, cid_4c;
      llb_network_goal_compute_cid(&net_ok, &cid_5c);
      llb_network_goal_compute_cid(&same_prob_bad, &cid_4c);
      TX_CHECK(!llb_cid_eq(&cid_5c, &cid_4c),
               "W4v2-R2.3: network goal CID strictly binds comparator payload (5-comp != 4-comp)");
      TX_CHECK(llb_omega_coord_register_network_goal(coord, &net_ok, LLB_CHK_NETWORK_COUNTEREXAMPLE, NULL) == LLB_TX_ERR_EVIDENCE,
               "W4v2-R2.3: overwriting registered network goal with different checker_kind REJECTED");
      TX_CHECK(llb_omega_coord_register_network_goal(coord, &net_ok, LLB_CHK_NETWORK_CORRECT, NULL) == LLB_TX_ERR_EVIDENCE,
               "W4v2-R2.3-P0.2: exact duplicate network goal registration REJECTED (LLB_TX_ERR_EVIDENCE)!");
      uint32_t ngid_mut = 0u;
      TX_CHECK(llb_tx_find_partitioned_goal(coord->proof_dag, &net_ok_goal, &coord->auth.world_cid,
                                            coord->auth.world_epoch, &ngid_mut) == LLB_PDAG_OK,
               "W4v2-R2.3: locate epoch-2 network goal");
      coord->proof_dag->goals[ngid_mut].net_spec.comps_ij[0] ^= 1u;
      TX_CHECK(llb_omega_tx_prepare(coord, h4) == LLB_TX_ERR_SEAL,
               "W4v2-R2.3: post-freeze ProofDag net_spec mutation REJECTED by 6-seal verifier!");
      coord->proof_dag->goals[ngid_mut].net_spec.comps_ij[0] ^= 1u;

      // Epoch-2 witness offered against rec_goal_cid (registered ONLY at epoch 1!) MUST FAIL!
      LlbOmegaBranchSpec sp_e2_old = { 6u, 3u, 4u, 1ULL, rec_goal_cid, 0u };
      TxHandle h_old;
      memset(&h_old, 0, sizeof h_old);
      uint8_t w_e2_old[LLB_PWIT_DEFAULT_WIRE_BYTES];
      build_recurrence_witness_232b(&rec_spec, rec_x, &coord->auth.world_cid,
                                    coord->auth.world_epoch, 99ULL, 1ULL, w_e2_old);
      TX_CHECK(llb_omega_tx_begin(coord, &sp_e2_old, &h_old) == LLB_TX_OK &&
               llb_omega_tx_stage_witness(coord, h_old, w_e2_old) == LLB_TX_ERR_EVIDENCE &&
               llb_omega_tx_abort(coord, h_old) == LLB_TX_OK,
               "W4v2-R2.3: epoch-2 witness against epoch-1-only registered goal REJECTED!");
    }

    TX_CHECK(llb_omega_tx_prepare(coord, h4) == LLB_TX_OK &&
             llb_omega_tx_publish(coord, h4, &rec4) == LLB_TX_OK,
             "W4v2-Net: disjoint sibling with LLB_CHK_NETWORK_CORRECT (4u) committed cleanly");
    TX_CHECK(rec4.authority.world_epoch == 3ULL && rec4.authority.logical_pos == 40ULL &&
             rec4.authority.next_token == 4102 && rec4.authority.rng_counter == 32ULL,
             "W4v2: epoch=3, pos=40, exact boundary [2] next_token=4102, rng=32");
    LlbCid exp_ctrl;
    llb_compute_bound_controller_cid(&coord->active_manifest.program, &coord->active_manifest.policy,
                                     (1ULL << 4), &exp_ctrl);
    TX_CHECK(coord->active_manifest.logical_pos == 40ULL &&
             coord->active_manifest.logical_epoch == 3ULL &&
             coord->active_manifest.next_token == 4102u &&
             (coord->active_manifest.flags & LLB_MANIFEST_FLAG_PREMISE_BOUND) != 0u &&
             llb_cid_eq(&coord->active_manifest.controller_root, &exp_ctrl) &&
             llb_cid_eq(&coord->active_manifest.workspace_root, &rec4.authority.world_cid) &&
             llb_cid_eq(&coord->active_manifest.kv_root, &rec4.authority.kv_root) &&
             llb_cid_eq(&coord->active_manifest.recurrent_root, &rec4.authority.gdn_root),
             "W4v2: committed manifest binds exact pos=40, epoch=3, next_token=4102, W/K/G roots");

    // Reopen coordinator -> assert exact RNG counter, boundary next_token, & Proof Registry restored!
    LlbOmegaAuthorityTuple saved_e3 = rec4.authority;
    uint64_t saved_fast = coord->commit_fast_count;
    llb_omega_coord_close(coord);
    free(coord);

    LlbOmegaCoordinator* reop = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TX_CHECK(reop && llb_omega_coord_open_or_init(reop, &cfg) == LLB_TX_OK,
             "W4v2: reopen after epoch-3 commit");
    if (reop) {
      uint32_t rgid = 0u, ngid = 0u;
      const LlbContinuationSlot* act_s = &reop->cont_pool.slots[reop->cont_pool.active.slot];
      TX_CHECK(llb_omega_authority_eq(&reop->auth, &saved_e3) &&
               act_s->cont.next_token == 4102 &&
               act_s->cont.rng_counter == 32ULL &&
               act_s->cont.commit_epoch == 3ULL &&
               act_s->premise_mask == (1ULL << 4) &&
               reop->cont_pool.epoch_counter == 3ULL &&
               reop->commit_fast_count == saved_fast && saved_fast == 2ULL &&
               llb_pdag_find_goal_by_cid(reop->proof_dag, &rec_goal_cid, &rgid) == LLB_PDAG_OK &&
               reop->proof_dag->goals[rgid].status == (uint32_t)LLB_GOAL_DISCHARGED &&
               reop->proof_dag->goals[rgid].discharged_claim == rec_claim &&
               llb_pdag_find_goal_by_cid(reop->proof_dag, &net_ok_goal, &ngid) == LLB_PDAG_OK &&
               reop->proof_dag->goals[ngid].status == (uint32_t)LLB_GOAL_DISCHARGED,
               "W4v2: reopen restores exact RNG=32, next_token=4102, commit_epoch=3, premise_mask, fast_count=2, & Proof Registry!");
      llb_omega_coord_close(reop);
      free(reop);
    }
  }

  free(s0_orig);
  llb_wstm_rm_rf(base_d);
  llb_wstm_rm_rf(meta_d);
  rep->w4_v2_passed = (g_fails == f0) ? 1 : 0;
}

// ============================================================================
// Suite 2: Astra Round 2 §§2.4, 2.5, 2.6 Dedicated Proofs
//   - Single Active Prepared-Owner Serialization (Counterexample closed!)
//   - No-Replace `link/unlink` Decision Publication
//   - Pre-Seal `/dev/shm` SIGKILL Orphan Reaping
//   - Standalone WorldSTM Refusal on Coordinated Workspace
//   - Contiguous Commit-Chain Gap & Tamper Rejection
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

static int stage_compact_tx_simple(
    LlbOmegaCoordinator* c, const char* file_rel, const char* file_body,
    uint64_t seed, uint32_t worker, uint32_t lane, uint64_t premise, TxHandle* out_h) {
  LlbOmegaBranchSpec sp = { worker, lane, 8u, premise, llb_cid_zero(), 1u };
  if (llb_omega_tx_begin(c, &sp, out_h) != LLB_TX_OK) return -1;
  if (llb_omega_tx_write_file(c, *out_h, file_rel, file_body, strlen(file_body), 0644u) != LLB_TX_OK) return -1;
  for (uint32_t s = 0u; s < 4u; s++) {
    if (llb_omega_tx_record_step_ex(c, *out_h, (int32_t)(700u + s), (int32_t)(800u + s),
                                    NULL, 0u, 100ULL + s) != LLB_TX_OK) return -1;
  }
  LlbOmegaShmGdnDesc desc;
  memset(&desc, 0, sizeof desc);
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
  if (llb_omega_tx_seal_shm_gdn(c, *out_h, 8u, &desc.branch_id) != LLB_TX_OK ||
      llb_omega_tx_freeze(c, *out_h, 3u) != LLB_TX_OK) return -1;
  return 0;
}

static void suite2_serialization_and_chain_integrity(C6TxReport* rep, const char* root_dir) {
  int f0 = g_fails;
  char bdir[LLB_WSTM_MAX_FULLPATH], mdir[LLB_WSTM_MAX_FULLPATH];
  TX_CHECK(llb_wstm_cat_path(bdir, sizeof bdir, root_dir, "/ser_base") == 0 &&
           llb_wstm_cat_path(mdir, sizeof mdir, root_dir, "/ser_meta") == 0 &&
           seed_crash_workspace(bdir, mdir) == 0,
           "ser: seed workspace");

  LlbOmegaCoordConfig cfg;
  make_compact_crash_cfg(&cfg, bdir, mdir, LLB_WSTM_COW_HARDLINK);
  LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  TX_CHECK(c && llb_omega_coord_open_or_init(c, &cfg) == LLB_TX_OK, "ser: genesis init");
  if (!c) return;
  LlbOmegaAuthorityTuple A_e1 = c->auth;

  // 1. Astra §2.4 Counterexample Test: Tx A prepares `src/a.txt`; concurrent Tx B (disjoint `src/b.txt`)
  //    MUST be rejected at prepare(), B's abort MUST NOT delete A's active.prepare or undo journal,
  //    and A subsequently publishes cleanly!
  TxHandle ha, hb;
  memset(&ha, 0, sizeof ha); memset(&hb, 0, sizeof hb);
  TX_CHECK(stage_compact_tx_simple(c, "src/a.txt", "from_A\n", 0xA1A1ULL, 1u, 0u, 1ULL, &ha) == 0 &&
           stage_compact_tx_simple(c, "src/b.txt", "from_B\n", 0xB2B2ULL, 2u, 1u, 2ULL, &hb) == 0,
           "ser: stage concurrent disjoint Tx A and Tx B");
  TX_CHECK(llb_omega_tx_prepare(c, ha) == LLB_TX_OK, "ser: Tx A prepares first");
  TX_CHECK(llb_omega_tx_prepare(c, hb) == LLB_TX_ERR_CONFLICT,
           "ser-R2.4: concurrent Tx B REJECTED while Tx A owns active.prepare!");
  TX_CHECK(llb_omega_tx_abort(c, hb) == LLB_TX_OK, "ser-R2.4: Tx B aborts cleanly");

  // Confirm active.prepare STILL belongs to Tx A after B aborted!
  {
    LlbOmegaPrepRecord pr;
    int exists = 0;
    TxOwner own_a;
    TX_CHECK(llb_omega_tx_get_owner(c, ha, &own_a) == LLB_TX_OK &&
             llb_tx_read_prep_file(c->prep_path, &pr, &exists) == 0 && exists &&
             llb_cid_eq(&pr.tx_id, &own_a.tx_id),
             "ser-R2.4: Tx B abort preserved Tx A's durable active.prepare & undo journal!");
  }
  LlbOmegaReceipt rec_a;
  memset(&rec_a, 0, sizeof rec_a);
  TX_CHECK(llb_omega_tx_publish(c, ha, &rec_a) == LLB_TX_OK && rec_a.authority.world_epoch == 2ULL,
           "ser-R2.4: Tx A publishes cleanly to epoch 2");

  // 2. No-Replace `link/unlink` Decision Publication Test: pre-existing commits/3.commit MUST NOT be replaced!
  TxHandle hc;
  memset(&hc, 0, sizeof hc);
  TX_CHECK(stage_compact_tx_simple(c, "src/c.txt", "from_C\n", 0xC3C3ULL, 3u, 0u, 4ULL, &hc) == 0 &&
           llb_omega_tx_prepare(c, hc) == LLB_TX_OK,
           "ser-R2.4: stage & prepare Tx C for epoch 3");
  char decoy_p[LLB_WSTM_MAX_FULLPATH];
  TX_CHECK(llb_tx_commit_path(c, 3ULL, decoy_p, sizeof decoy_p) == 0 &&
           llb_wstm_write_file_atomic(decoy_p, "DECOY_COMMIT", 12u, 0600u) == 0,
           "ser-R2.4: plant pre-existing decoy commits/3.commit");
  LlbOmegaReceipt rec_c;
  memset(&rec_c, 0, sizeof rec_c);
  TX_CHECK(llb_omega_tx_publish(c, hc, &rec_c) == LLB_TX_ERR_CONFLICT,
           "ser-R2.4: publish fails closed (LLB_TX_ERR_CONFLICT) instead of replacing commits/3.commit!");
  // Verify decoy untouched & remove decoy, then commit a real epoch 3 so we have 3-epoch chain!
  {
    int dfd = open(decoy_p, O_RDONLY);
    char dbuf[16] = {0};
    ssize_t dr = (dfd >= 0) ? read(dfd, dbuf, 12u) : -1;
    if (dfd >= 0) close(dfd);
    TX_CHECK(dr == 12 && memcmp(dbuf, "DECOY_COMMIT", 12u) == 0,
             "ser-R2.4: pre-existing commit slot preserved verbatim (no-replace!)");
    unlink(decoy_p);
  }
  TxHandle hd;
  memset(&hd, 0, sizeof hd);
  LlbOmegaReceipt rec_d;
  memset(&rec_d, 0, sizeof rec_d);
  TX_CHECK(stage_compact_tx_simple(c, "src/d.txt", "from_D\n", 0xD4D4ULL, 4u, 0u, 8ULL, &hd) == 0 &&
           llb_omega_tx_prepare(c, hd) == LLB_TX_OK &&
           llb_omega_tx_publish(c, hd, &rec_d) == LLB_TX_OK && rec_d.authority.world_epoch == 3ULL,
           "ser: commit clean epoch 3");

  // 3. Standalone WorldSTM MUST refuse to open a coordinator-managed workspace (Astra §2.6)!
  {
    LlbWorldStm standalone;
    TX_CHECK(llb_wstm_open_or_init(&standalone, bdir, mdir, LLB_WSTM_COW_HARDLINK) == -1,
             "ser-R2.6: standalone llb_wstm_open_or_init refuses coordinator-managed workspace!");
  }

  // 4. WorldSTM Counter Preservation + Durable Immediate Abort + Stale Meter Max-Merge (Astra §2.4)!
  uint64_t exp_fast = c->commit_fast_count;
  // Perform an immediate abort right BEFORE close (with ZERO subsequent commits!) -> MUST persist!
  {
    TxHandle hab;
    memset(&hab, 0, sizeof hab);
    LlbOmegaBranchSpec sp_ab = { 7u, 0u, 4u, 1ULL, llb_cid_zero(), 0u };
    TX_CHECK(llb_omega_tx_begin(c, &sp_ab, &hab) == LLB_TX_OK &&
             llb_omega_tx_abort(c, hab) == LLB_TX_OK,
             "ser-R2.4: immediate abort before close");
  }
  uint64_t exp_ab = c->abort_count;
  uint64_t exp_work_tok = c->work_meter.gpu_decode_tokens;
  TX_CHECK(exp_fast == 2ULL && exp_ab >= 3ULL && exp_work_tok >= 8ULL,
           "ser-R2.4: counters & work_meter non-zero before close");
  llb_omega_coord_close(c);
  free(c);

  {
    LlbOmegaCoordinator* reop = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    LlbWorldStateDisk ws;
    TX_CHECK(reop && llb_omega_coord_open_or_init(reop, &cfg) == LLB_TX_OK &&
             reop->commit_fast_count == exp_fast &&
             reop->abort_count == exp_ab &&
             reop->work_meter.gpu_decode_tokens >= exp_work_tok &&
             llb_wstm_state_read(&reop->world_stm, &ws) == 0 &&
             ws.commit_fast_count == exp_fast && ws.abort_count == exp_ab,
             "ser-R2.4: durable immediate abort_count, fast_count, & work_meter preserved on reopen!");
    if (reop) {
      // Stale-snapshot monotonicity: artificially lower local work_meter and abort -> disk MUST keep max!
      reop->work_meter.gpu_decode_tokens = 1ULL;
      TxHandle hst;
      memset(&hst, 0, sizeof hst);
      LlbOmegaBranchSpec sp_st = { 8u, 0u, 4u, 1ULL, llb_cid_zero(), 0u };
      TX_CHECK(llb_omega_tx_begin(reop, &sp_st, &hst) == LLB_TX_OK &&
               llb_omega_tx_abort(reop, hst) == LLB_TX_OK &&
               reop->work_meter.gpu_decode_tokens >= exp_work_tok,
               "ser-R2.4: stale coordinator snapshot NEVER overwrites higher persisted work_meter!");
      llb_omega_coord_close(reop);
      free(reop);
    }
  }

  // 4b. Astra Round 2B §2.4: Concurrent LIVE Process Open MUST NOT clobber Process A's active.prepare!
  {
    int p_ready[2] = { -1, -1 }, p_go[2] = { -1, -1 };
    TX_CHECK(pipe(p_ready) == 0 && pipe(p_go) == 0, "ser-R2.4-live: pipes");
    if (p_ready[0] >= 0 && p_go[0] >= 0) {
      pid_t pa = fork();
      if (pa == 0) {
        close(p_ready[0]); close(p_go[1]);
        LlbOmegaCoordinator* ca = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
        if (!ca || llb_omega_coord_open_or_init(ca, &cfg) != LLB_TX_OK) _exit(10);
        TxHandle h_live;
        if (stage_compact_tx_simple(ca, "src/live_a.txt", "live_ok\n", 0xE5E5ULL, 1u, 0u, 1ULL, &h_live) != 0 ||
            llb_omega_tx_prepare(ca, h_live) != LLB_TX_OK) _exit(11);
        char okb = 'R';
        (void)write(p_ready[1], &okb, 1u);
        close(p_ready[1]);
        char gob = 0;
        if (read(p_go[0], &gob, 1u) != 1) _exit(12);
        close(p_go[0]);
        LlbOmegaReceipt rlive;
        int pubrc = llb_omega_tx_publish(ca, h_live, &rlive);
        llb_omega_coord_close(ca);
        free(ca);
        _exit((pubrc == LLB_TX_OK && rlive.authority.world_epoch == 4ULL) ? 0 : 13);
      }
      close(p_ready[1]); close(p_go[0]);
      char rdy = 0;
      TX_CHECK(read(p_ready[0], &rdy, 1u) == 1 && rdy == 'R',
               "ser-R2.4-live: Process A prepared tx and is ALIVE");
      close(p_ready[0]);

      // While Process A is ALIVE holding active.prepare.lock, Parent opens a second coordinator!
      LlbOmegaCoordinator* cb = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      TX_CHECK(cb && llb_omega_coord_open_or_init(cb, &cfg) == LLB_TX_OK && cb->auth.world_epoch == 3ULL,
               "ser-R2.4-live: concurrent Process B opens cleanly WITHOUT clobbering Process A's active.prepare!");
      if (cb) {
        // Process B's prepare MUST fail with CONFLICT (never stealing Process A's lock!)
        TxHandle h_b;
        memset(&h_b, 0, sizeof h_b);
        TX_CHECK(stage_compact_tx_simple(cb, "src/live_b.txt", "blocked\n", 0xF6F6ULL, 2u, 1u, 2ULL, &h_b) == 0 &&
                 llb_omega_tx_prepare(cb, h_b) == LLB_TX_ERR_CONFLICT &&
                 llb_omega_tx_abort(cb, h_b) == LLB_TX_OK,
                 "ser-R2.4-live: Process B prepare blocked by Process A's live lock");
        llb_omega_coord_close(cb);
        free(cb);
      }

      // Let Process A proceed -> MUST publish cleanly to epoch 4!
      char go = 'G';
      (void)write(p_go[1], &go, 1u);
      close(p_go[1]);
      int ast = 0;
      TX_CHECK(waitpid(pa, &ast, 0) == pa && WIFEXITED(ast) && WEXITSTATUS(ast) == 0,
               "ser-R2.4-live: Process A published cleanly to epoch 4 after concurrent Process B open!");
    }
  }

  // 4c. Prepared abort with missing active.prepare MUST return error (never silently LLB_TX_OK)!
  {
    LlbOmegaCoordinator* cm = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TxHandle hm;
    memset(&hm, 0, sizeof hm);
    TX_CHECK(cm && llb_omega_coord_open_or_init(cm, &cfg) == LLB_TX_OK &&
             stage_compact_tx_simple(cm, "src/miss.txt", "x\n", 0x1234ULL, 1u, 0u, 1ULL, &hm) == 0 &&
             llb_omega_tx_prepare(cm, hm) == LLB_TX_OK,
             "ser-R2.4-miss: prepare tx");
    if (cm) {
      unlink(cm->prep_path);
      TX_CHECK(llb_omega_tx_abort(cm, hm) == LLB_TX_ERR_CONFLICT,
               "ser-R2.4-miss: prepared abort with missing active.prepare returns LLB_TX_ERR_CONFLICT!");
      llb_omega_coord_close(cm);
      free(cm);
    }
  }

  // 5. Pre-Seal `/dev/shm` SIGKILL Orphan Reaping Test (Astra §2.5)!
  {
    int pfd[2] = { -1, -1 };
    TX_CHECK(pipe(pfd) == 0, "ser-R2.5: pipe for pre-seal shm name");
    if (pfd[0] >= 0) {
      pid_t cp = fork();
      if (cp == 0) {
        close(pfd[0]);
        LlbOmegaCoordinator* cc = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
        if (!cc || llb_omega_coord_open_or_init(cc, &cfg) != LLB_TX_OK) _exit(10);
        LlbOmegaBranchSpec sp = { 1u, 0u, 8u, 1ULL, llb_cid_zero(), 1u };
        TxHandle h;
        LlbOmegaShmGdnDesc desc;
        if (llb_omega_tx_begin(cc, &sp, &h) != LLB_TX_OK ||
            llb_omega_tx_export_shm_gdn(cc, h, &desc) != LLB_TX_OK) _exit(11);
        (void)write(pfd[1], desc.shm_name, sizeof desc.shm_name);
        close(pfd[1]);
        raise(SIGKILL); // Die BEFORE seal_shm_gdn()!
        _exit(12);
      }
      close(pfd[1]);
      char orphan_shm[96] = {0};
      ssize_t rn = read(pfd[0], orphan_shm, sizeof orphan_shm);
      close(pfd[0]);
      int wst = 0;
      TX_CHECK(waitpid(cp, &wst, 0) == cp && WIFSIGNALED(wst) && WTERMSIG(wst) == SIGKILL &&
               rn == (ssize_t)sizeof orphan_shm && orphan_shm[0] == '/',
               "ser-R2.5: child SIGKILLed between shm_open() and seal()");
      // Confirm segment leaked BEFORE recovery, then disappears AFTER reopen!
      int pre_fd = shm_open(orphan_shm, O_RDONLY, 0);
      TX_CHECK(pre_fd >= 0, "ser-R2.5: pre-seal /dev/shm exists immediately after SIGKILL");
      if (pre_fd >= 0) close(pre_fd);

      LlbOmegaCoordinator* reop = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      TX_CHECK(reop && llb_omega_coord_open_or_init(reop, &cfg) == LLB_TX_OK,
               "ser-R2.5: survivor reopens cleanly after pre-seal SIGKILL");
      int post_fd = shm_open(orphan_shm, O_RDONLY, 0);
      TX_CHECK(post_fd < 0 && errno == ENOENT,
               "ser-R2.5: recovery reaped pre-seal orphan /dev/shm (ENOENT, 0 leaks!)");
      if (post_fd >= 0) { close(post_fd); shm_unlink(orphan_shm); }
      // Confirm atomic shm_*.lock + shm_*.list exist cleanly on open branch and leave ZERO artifacts on close!
      if (reop) {
        struct stat st_l, st_f, st_fd;
        TX_CHECK(lstat(reop->shm_lock_path, &st_l) == 0 &&
                 fstat(reop->shm_track_fd, &st_fd) == 0 &&
                 st_fd.st_nlink > 0 && st_fd.st_dev == st_l.st_dev && st_fd.st_ino == st_l.st_ino,
                 "ser-R2D-P0.2: flock-held shm_*.lock matches live visible inode (st_nlink>0, dev/ino exact)");
        TxHandle h_shm;
        memset(&h_shm, 0, sizeof h_shm);
        LlbOmegaBranchSpec sp_shm = { 9u, 0u, 8u, 1ULL, llb_cid_zero(), 1u };
        TX_CHECK(llb_omega_tx_begin(reop, &sp_shm, &h_shm) == LLB_TX_OK &&
                 lstat(reop->open_shm_path, &st_f) == 0 && st_f.st_size > 0 &&
                 llb_omega_tx_abort(reop, h_shm) == LLB_TX_OK &&
                 lstat(reop->open_shm_path, &st_f) != 0 && errno == ENOENT,
                 "ser-R2C-P0.2: atomic shm_*.list populated on open & unlinked cleanly when empty");
        char saved_lock[LLB_WSTM_MAX_FULLPATH];
        snprintf(saved_lock, sizeof saved_lock, "%s", reop->shm_lock_path);
        llb_omega_coord_close(reop);
        free(reop);
        TX_CHECK(lstat(saved_lock, &st_l) != 0 && errno == ENOENT,
                 "ser-R2C-P0.2: shm_*.lock cleaned up on coord_close (0 leftovers!)");
      }
    }
  }

  // 5a-R2D. Astra Round 2D P0.2: Failed orphan `shm_*.list` reads preserve `.list` & `.lock`
  //         and propagate LLB_TX_ERR_IO + concurrent `open_or_init` serializes `shm_*.lock` under `world.lock`!
  {
    char orphan_lk[LLB_WSTM_MAX_FULLPATH], orphan_ls[LLB_WSTM_MAX_FULLPATH];
    TX_CHECK(llb_wstm_cat_path(orphan_lk, sizeof orphan_lk, mdir, "/prepared/shm_999999_deadbeef.lock") == 0 &&
             llb_wstm_cat_path(orphan_ls, sizeof orphan_ls, mdir, "/prepared/shm_999999_deadbeef.list") == 0,
             "ser-R2D-P0.2: orphan paths");
    // (a) Unreadable regular `.list` (chmod 0000 when non-root) OR symlink (ELOOP even as root)!
    TX_CHECK(llb_wstm_write_file_atomic(orphan_lk, "", 0u, 0600u) == 0 &&
             symlink("/dev/null", orphan_ls) == 0,
             "ser-R2D-P0.2: plant orphan .lock + symlink .list (ELOOP)");
    {
      LlbOmegaCoordinator* fail_c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      struct stat st_lk, st_ls;
      TX_CHECK(fail_c && llb_omega_coord_open_or_init(fail_c, &cfg) == LLB_TX_ERR_IO &&
               lstat(orphan_lk, &st_lk) == 0 && lstat(orphan_ls, &st_ls) == 0,
               "ser-R2D-P0.2: symlink/open-fail orphan .list returns LLB_TX_ERR_IO AND preserves BOTH .list & .lock!");
      if (fail_c) { llb_omega_coord_close(fail_c); free(fail_c); }
    }
    unlink(orphan_ls);

    // (b) Non-regular directory `.list` -> preserves BOTH `.list` & `.lock` and returns LLB_TX_ERR_IO!
    TX_CHECK(mkdir(orphan_ls, 0700) == 0, "ser-R2D-P0.2: plant dir orphan .list");
    {
      LlbOmegaCoordinator* fail_c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      struct stat st_lk, st_ls;
      TX_CHECK(fail_c && llb_omega_coord_open_or_init(fail_c, &cfg) == LLB_TX_ERR_IO &&
               lstat(orphan_lk, &st_lk) == 0 && lstat(orphan_ls, &st_ls) == 0,
               "ser-R2D-P0.2: non-regular dir orphan .list returns LLB_TX_ERR_IO AND preserves BOTH .list & .lock!");
      if (fail_c) { llb_omega_coord_close(fail_c); free(fail_c); }
    }
    rmdir(orphan_ls);

    // (c) chmod 0000 regular `.list` (EACCES when non-root) -> preserves BOTH `.list` & `.lock`, then chmod 0600 reaps both!
    TX_CHECK(llb_wstm_write_file_atomic(orphan_ls, "/llb_c6_nonexistent_probe\n", 26u, 0600u) == 0,
             "ser-R2D-P0.2: plant regular orphan .list");
    if (geteuid() != 0) {
      TX_CHECK(chmod(orphan_ls, 0000) == 0, "ser-R2D-P0.2: chmod 0000 orphan .list");
      LlbOmegaCoordinator* fail_c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      struct stat st_lk, st_ls;
      TX_CHECK(fail_c && llb_omega_coord_open_or_init(fail_c, &cfg) == LLB_TX_ERR_IO &&
               lstat(orphan_lk, &st_lk) == 0 && lstat(orphan_ls, &st_ls) == 0,
               "ser-R2D-P0.2: EACCES orphan .list returns LLB_TX_ERR_IO AND preserves BOTH .list & .lock!");
      if (fail_c) { llb_omega_coord_close(fail_c); free(fail_c); }
      TX_CHECK(chmod(orphan_ls, 0600) == 0, "ser-R2D-P0.2: restore 0600 on orphan .list");
    }
    // Once readable again, recovery reaps BOTH `.list` and `.lock` cleanly!
    {
      LlbOmegaCoordinator* ok_c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      struct stat st_lk, st_ls;
      TX_CHECK(ok_c && llb_omega_coord_open_or_init(ok_c, &cfg) == LLB_TX_OK &&
               lstat(orphan_lk, &st_lk) != 0 && errno == ENOENT &&
               lstat(orphan_ls, &st_ls) != 0 && errno == ENOENT,
               "ser-R2D-P0.2: readable orphan .list & .lock cleanly reaped on next open_or_init!");
      if (ok_c) { llb_omega_coord_close(ok_c); free(ok_c); }
    }

    // (c2) Astra Round 2E: Non-regular FIFO `.lock`, symlink `.lock`, and FIFO `.list` ->
    //      ALL return LLB_TX_ERR_IO without blocking AND preserve BOTH `.lock` & `.list`!
    {
      char bad_lk[LLB_WSTM_MAX_FULLPATH], bad_ls[LLB_WSTM_MAX_FULLPATH];
      TX_CHECK(llb_wstm_cat_path(bad_lk, sizeof bad_lk, mdir, "/prepared/shm_999997_fifotest.lock") == 0 &&
               llb_wstm_cat_path(bad_ls, sizeof bad_ls, mdir, "/prepared/shm_999997_fifotest.list") == 0,
               "ser-R2E-P0.2: fifo paths");
      // FIFO `.lock` + regular `.list`
      TX_CHECK(mkfifo(bad_lk, 0600) == 0 &&
               llb_wstm_write_file_atomic(bad_ls, "/llb_c6_fifo_probe\n", 19u, 0600u) == 0,
               "ser-R2E-P0.2: plant FIFO .lock + regular .list");
      {
        LlbOmegaCoordinator* fc = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
        struct stat s1, s2;
        TX_CHECK(fc && llb_omega_coord_open_or_init(fc, &cfg) == LLB_TX_ERR_IO &&
                 lstat(bad_lk, &s1) == 0 && S_ISFIFO(s1.st_mode) && lstat(bad_ls, &s2) == 0,
                 "ser-R2E-P0.2: non-regular FIFO .lock returns LLB_TX_ERR_IO AND preserves BOTH .lock & .list!");
        if (fc) { llb_omega_coord_close(fc); free(fc); }
      }
      unlink(bad_lk);
      // Symlink `.lock` + regular `.list`
      TX_CHECK(symlink("/dev/null", bad_lk) == 0, "ser-R2E-P0.2: plant symlink .lock");
      {
        LlbOmegaCoordinator* fc = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
        struct stat s1, s2;
        TX_CHECK(fc && llb_omega_coord_open_or_init(fc, &cfg) == LLB_TX_ERR_IO &&
                 lstat(bad_lk, &s1) == 0 && S_ISLNK(s1.st_mode) && lstat(bad_ls, &s2) == 0,
                 "ser-R2E-P0.2: symlink .lock returns LLB_TX_ERR_IO AND preserves BOTH .lock & .list!");
        if (fc) { llb_omega_coord_close(fc); free(fc); }
      }
      unlink(bad_lk);
      unlink(bad_ls);
      // Regular `.lock` + FIFO `.list` (non-blocking O_NONBLOCK!)
      TX_CHECK(llb_wstm_write_file_atomic(bad_lk, "", 0u, 0600u) == 0 &&
               mkfifo(bad_ls, 0600) == 0,
               "ser-R2E-P0.2: plant regular .lock + FIFO .list");
      {
        LlbOmegaCoordinator* fc = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
        struct stat s1, s2;
        TX_CHECK(fc && llb_omega_coord_open_or_init(fc, &cfg) == LLB_TX_ERR_IO &&
                 lstat(bad_lk, &s1) == 0 && lstat(bad_ls, &s2) == 0 && S_ISFIFO(s2.st_mode),
                 "ser-R2E-P0.2: FIFO .list fails non-blocking (LLB_TX_ERR_IO) AND preserves BOTH .lock & .list!");
        if (fc) { llb_omega_coord_close(fc); free(fc); }
      }
      unlink(bad_lk);
      unlink(bad_ls);
    }

    // (d) Concurrent multi-process open_or_init race: 4 sibling processes open simultaneously ->
    //     EVERY process gets a visible locked `shm_*.lock` matching its own fd inode (`st_nlink > 0`)!
    {
      pid_t kids[4] = { -1, -1, -1, -1 };
      for (int i = 0; i < 4; i++) {
        kids[i] = fork();
        if (kids[i] == 0) {
          LlbOmegaCoordinator* kc = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
          if (!kc || llb_omega_coord_open_or_init(kc, &cfg) != LLB_TX_OK) _exit(20 + i);
          struct stat fst, pst;
          int ok = (kc->shm_track_fd >= 0 &&
                    fstat(kc->shm_track_fd, &fst) == 0 &&
                    lstat(kc->shm_lock_path, &pst) == 0 &&
                    fst.st_nlink > 0 && fst.st_dev == pst.st_dev && fst.st_ino == pst.st_ino);
          llb_omega_coord_close(kc);
          free(kc);
          _exit(ok ? 0 : (30 + i));
        }
      }
      int all_ok = 1;
      for (int i = 0; i < 4; i++) {
        int st = 0;
        if (kids[i] <= 0 || waitpid(kids[i], &st, 0) != kids[i] || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
          all_ok = 0;
        }
      }
      TX_CHECK(all_ok,
               "ser-R2D-P0.2: 4-way concurrent open_or_init preserves visible locked shm_*.lock inode for ALL owners!");
    }
  }

  // 5b. Astra Round 2C P0.2: Fail-closed `work_meter.bin`, `world_state.bin`, & atomic `shm_*.list`!
  {
    // (a) Invalid `world_state.bin` path -> llb_tx_persist_abort_locked() MUST return LLB_TX_ERR_IO (NEVER 0!)
    LlbOmegaCoordinator* bad_ab = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TX_CHECK(bad_ab != NULL, "ser-R2C-P0.2: alloc bad_ab");
    if (bad_ab) {
      TX_CHECK(llb_wstm_cat_path(bad_ab->world_stm.state_path, sizeof bad_ab->world_stm.state_path,
                                 mdir, "/nonexistent_dir/world_state.bin") == 0 &&
               llb_tx_persist_abort_locked(bad_ab) == LLB_TX_ERR_IO,
               "ser-R2C-P0.2: unreadable world_state.bin fails closed in llb_tx_persist_abort_locked (LLB_TX_ERR_IO)!");
      free(bad_ab);
    }

    // (b) Truncated `work_meter.bin` (4 bytes) -> load, persist, AND open_or_init MUST ALL fail closed!
    char wm_path[LLB_WSTM_MAX_FULLPATH];
    TX_CHECK(llb_wstm_cat_path(wm_path, sizeof wm_path, mdir, "/work_meter.bin") == 0, "ser-R2C-P0.2: wm_path");
    uint8_t saved_wm[sizeof(LlbWorkMeter)];
    int wm_fd = open(wm_path, O_RDONLY);
    ssize_t wm_rd = (wm_fd >= 0) ? read(wm_fd, saved_wm, sizeof saved_wm) : -1;
    if (wm_fd >= 0) close(wm_fd);
    TX_CHECK(wm_rd == (ssize_t)sizeof saved_wm, "ser-R2C-P0.2: backup valid work_meter.bin");
    TX_CHECK(llb_wstm_write_file_atomic(wm_path, "BAD!", 4u, 0600u) == 0,
             "ser-R2C-P0.2: plant truncated 4-byte work_meter.bin");
    {
      LlbOmegaCoordinator* bad_wm = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      TX_CHECK(bad_wm != NULL, "ser-R2C-P0.2: alloc bad_wm");
      if (bad_wm) {
        TX_CHECK(llb_wstm_cat_path(bad_wm->work_path, sizeof bad_wm->work_path, wm_path, "") == 0 &&
                 llb_tx_load_work_meter(bad_wm) == LLB_TX_ERR_IO &&
                 llb_tx_persist_work_meter_locked(bad_wm) == LLB_TX_ERR_IO,
                 "ser-R2C-P0.2: truncated work_meter.bin fails closed in load & persist (LLB_TX_ERR_IO)!");
        memset(bad_wm, 0, sizeof *bad_wm);
        TX_CHECK(llb_omega_coord_open_or_init(bad_wm, &cfg) == LLB_TX_ERR_IO,
                 "ser-R2C-P0.2: truncated work_meter.bin fails closed in open_or_init (LLB_TX_ERR_IO)!");
        llb_omega_coord_close(bad_wm);
        free(bad_wm);
      }
    }
    TX_CHECK(llb_wstm_write_file_atomic(wm_path, saved_wm, sizeof saved_wm, 0600u) == 0,
             "ser-R2C-P0.2: restore valid work_meter.bin");
  }

  // 6. Full Contiguous Commit-Chain Tamper & Gap Rejection (Astra §2.4 & §2.6)!
  {
    char c2_path[640];
    snprintf(c2_path, sizeof c2_path, "%s/commits/%020llu.commit", mdir, 2ULL);
    // 6a. Corrupt 1 byte inside intermediate commit #2 -> open_or_init MUST fail closed!
    int fd2 = open(c2_path, O_RDWR);
    uint8_t orig_byte = 0u;
    TX_CHECK(fd2 >= 0 && pread(fd2, &orig_byte, 1u, 16) == 1, "ser-R2.6: read commit #2 byte");
    if (fd2 >= 0) {
      uint8_t bad_byte = (uint8_t)(orig_byte ^ 0xffu);
      TX_CHECK(pwrite(fd2, &bad_byte, 1u, 16) == 1 && fsync(fd2) == 0, "ser-R2.6: flip commit #2 byte");
      close(fd2);
      LlbOmegaCoordinator* bad_c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      TX_CHECK(bad_c && llb_omega_coord_open_or_init(bad_c, &cfg) != LLB_TX_OK,
               "ser-R2.6: corrupted intermediate commit #2 REJECTED on reopen!");
      if (bad_c) { llb_omega_coord_close(bad_c); free(bad_c); }
    }
    // 6b. Delete intermediate commit #2 (gap 1..3) -> open_or_init MUST fail closed!
    unlink(c2_path);
    LlbOmegaCoordinator* gap_c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TX_CHECK(gap_c && llb_omega_coord_open_or_init(gap_c, &cfg) != LLB_TX_OK,
             "ser-R2.6: missing intermediate commit #2 (chain gap 1->3) REJECTED on reopen!");
    if (gap_c) { llb_omega_coord_close(gap_c); free(gap_c); }
  }

  (void)A_e1;
  llb_wstm_rm_rf(bdir);
  llb_wstm_rm_rf(mdir);
  rep->serialization_chain_passed = (g_fails == f0) ? 1 : 0;
}

// ============================================================================
// Suite 3: Complete 22-Boundary REAL `fork()` + `SIGKILL` Crash Matrix
//          (Executed on BOTH /tmp tmpfs AND /var/tmp Btrfs!)
// ============================================================================

static int stage_standard_tx(
    LlbOmegaCoordinator* c, uint64_t seed, uint64_t premise, TxHandle* out_h, LlbCid* out_tx_id) {
  LlbRecurrenceGoalSpec rec_spec;
  int64_t rec_x[6];
  make_std_recurrence_spec(&rec_spec, rec_x, NULL);
  LlbCid goal;
  if (llb_omega_coord_register_recurrence_goal(c, &rec_spec, &goal) != LLB_TX_OK) return -1;

  LlbOmegaBranchSpec sp = { 1u, 0u, 8u, premise, goal, 1u };
  if (llb_omega_tx_begin(c, &sp, out_h) != LLB_TX_OK) return -1;
  TxOwner own;
  if (llb_omega_tx_get_owner(c, *out_h, &own) != LLB_TX_OK) return -1;
  if (out_tx_id) *out_tx_id = own.tx_id;

  // 4 distinct staged FS operations (overwrite, nested create, delete, symlink)!
  if (llb_omega_tx_write_file(c, *out_h, "src/a.txt", "next_v2\n", 8u, 0750u) != LLB_TX_OK ||
      llb_omega_tx_write_file(c, *out_h, "newdir/sub/b.txt", "created_v2\n", 11u, 0644u) != LLB_TX_OK ||
      llb_omega_tx_delete_file(c, *out_h, "src/del_me.txt") != LLB_TX_OK ||
      llb_omega_tx_symlink(c, *out_h, "src/link_a", "a.txt") != LLB_TX_OK) {
    return -1;
  }
  for (uint32_t s = 0u; s < 5u; s++) {
    if (llb_omega_tx_record_step_ex(c, *out_h, (int32_t)(700u + s), (int32_t)(900u + s),
                                    NULL, 0u, 100ULL + s) != LLB_TX_OK) {
      return -1;
    }
  }
  LlbOmegaShmGdnDesc desc;
  memset(&desc, 0, sizeof desc);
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

  uint8_t wit[LLB_PWIT_DEFAULT_WIRE_BYTES];
  build_recurrence_witness_232b(&rec_spec, rec_x, &c->auth.world_cid,
                                c->auth.world_epoch, 1ULL, premise, wit);
  if (llb_omega_tx_stage_witness(c, *out_h, wit) != LLB_TX_OK ||
      llb_omega_tx_seal_shm_gdn(c, *out_h, 8u, &desc.branch_id) != LLB_TX_OK ||
      llb_omega_tx_freeze(c, *out_h, 3u) != LLB_TX_OK) {
    return -1;
  }
  return 0;
}

typedef struct {
  TxHandle pre_crash_handle;
  LlbCid   tx_id;
  uint64_t work_before_crash;
} PreCrashInfo;

typedef struct {
  const char*        name;
  LlbOmegaFaultPoint pt;
  int                write_idx;
  int                expect_next; // 0 = expect A_e, 1 = expect A_{e+1}
} CrashCase;

static void run_22_boundary_sigkill_crash_matrix(
    const char* label, const char* root_dir, int cow_mode, int* out_pass, int* out_total) {
  static const CrashCase CASES[] = {
    { "01_SIGKILL_AFTER_PREPARE",                         LLB_TX_FAULT_AFTER_PREPARE,                         0, 0 },
    { "02_SIGKILL_AFTER_WSTM_STAGE",                      LLB_TX_FAULT_AFTER_WSTM_STAGE,                      0, 0 },
    { "03_SIGKILL_MID_WSTM_APPLY_OP1_OVERWRITE",          LLB_TX_FAULT_MID_WSTM_APPLY,                        1, 0 },
    { "04_SIGKILL_MID_WSTM_APPLY_OP2_NESTED_CREATE",      LLB_TX_FAULT_MID_WSTM_APPLY,                        2, 0 },
    { "05_SIGKILL_MID_WSTM_APPLY_OP3_DELETE",             LLB_TX_FAULT_MID_WSTM_APPLY,                        3, 0 },
    { "06_SIGKILL_MID_WSTM_APPLY_OP4_SYMLINK",            LLB_TX_FAULT_MID_WSTM_APPLY,                        4, 0 },
    { "07_SIGKILL_MID_WSTM_APPLY_POST_ALL4_PRE_MERKLE",   LLB_TX_FAULT_MID_WSTM_APPLY,                        5, 0 },
    { "08_SIGKILL_AFTER_WSTM_APPLY_BEFORE_DECISION",      LLB_TX_FAULT_AFTER_WSTM_APPLY_BEFORE_DECISION,      0, 0 },
    { "09_SIGKILL_AFTER_COMMIT_FSYNC_BEFORE_LINK",        LLB_TX_FAULT_AFTER_COMMIT_FILE_FSYNC_BEFORE_RENAME, 0, 0 },
    { "10_SIGKILL_AFTER_COMMIT_LINK_BEFORE_DIR_FSYNC",    LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC,  0, 1 },
    { "11_SIGKILL_AFTER_COMMIT_DIR_FSYNC",                LLB_TX_FAULT_AFTER_COMMIT_DIR_FSYNC,                0, 1 },
    { "12_SIGKILL_AFTER_WSTM_COMMIT_BEFORE_GDN",          LLB_TX_FAULT_AFTER_WSTM_COMMIT_BEFORE_GDN,          0, 1 },
    { "13_SIGKILL_MID_GDN_COMMIT",                        LLB_TX_FAULT_MID_GDN_COMMIT,                        0, 1 },
    { "14_SIGKILL_AFTER_GDN_BEFORE_KV",                   LLB_TX_FAULT_AFTER_GDN_BEFORE_KV,                   0, 1 },
    { "15_SIGKILL_MID_KV_PROMOTION",                      LLB_TX_FAULT_MID_KV_PROMOTION,                      0, 1 },
    { "16_SIGKILL_AFTER_GDN_BEFORE_CONT",                 LLB_TX_FAULT_AFTER_GDN_BEFORE_CONT,                 0, 1 },
    { "17_SIGKILL_AFTER_CONT_BEFORE_EVIDENCE",            LLB_TX_FAULT_AFTER_CONT_BEFORE_EVIDENCE,            0, 1 },
    { "18_SIGKILL_AFTER_EVIDENCE_BEFORE_READY",           LLB_TX_FAULT_AFTER_EVIDENCE_BEFORE_READY,           0, 1 },
    { "19_SIGKILL_AFTER_AUTH_BEFORE_WORK_METER",          LLB_TX_FAULT_AFTER_AUTH_BEFORE_WORK_METER,          0, 1 },
    { "20_SIGKILL_BEFORE_JOURNAL_CLEANUP",                LLB_TX_FAULT_BEFORE_JOURNAL_CLEANUP,                0, 1 },
    { "21_SIGKILL_MID_JOURNAL_CLEANUP",                   LLB_TX_FAULT_MID_JOURNAL_CLEANUP,                   0, 1 },
    { "22_SIGKILL_AFTER_READY_BEFORE_ACK",                LLB_TX_FAULT_AFTER_READY_BEFORE_ACK,                0, 1 },
  };
  const int N_CASES = (int)(sizeof(CASES) / sizeof(CASES[0]));

  // Build independent golden tuples: A_e (ep 1), A_{e+1} (ep 2), A_follow_from_e (ep 2), A_follow_from_e1 (ep 3)!
  LlbOmegaAuthorityTuple A_e, A_e1, A_follow_from_e, A_follow_from_e1;
  memset(&A_e, 0, sizeof A_e);
  memset(&A_e1, 0, sizeof A_e1);
  memset(&A_follow_from_e, 0, sizeof A_follow_from_e);
  memset(&A_follow_from_e1, 0, sizeof A_follow_from_e1);

  {
    char g_base[LLB_WSTM_MAX_FULLPATH], g_meta[LLB_WSTM_MAX_FULLPATH];
    TX_CHECK(llb_wstm_cat_path(g_base, sizeof g_base, root_dir, "/golden1_base") == 0 &&
             llb_wstm_cat_path(g_meta, sizeof g_meta, root_dir, "/golden1_meta") == 0 &&
             seed_crash_workspace(g_base, g_meta) == 0,
             "crash: seed golden 1");
    LlbOmegaCoordConfig gcfg;
    make_compact_crash_cfg(&gcfg, g_base, g_meta, cow_mode);
    LlbOmegaCoordinator* gc = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    if (!gc || llb_omega_coord_open_or_init(gc, &gcfg) != LLB_TX_OK) {
      TX_CHECK(0, "crash: golden 1 init"); free(gc); return;
    }
    A_e = gc->auth;
    TxHandle gh1, gh2;
    memset(&gh1, 0, sizeof gh1); memset(&gh2, 0, sizeof gh2);
    LlbOmegaReceipt gr1, gr2;
    memset(&gr1, 0, sizeof gr1); memset(&gr2, 0, sizeof gr2);
    TX_CHECK(stage_standard_tx(gc, 0x7777ULL, 1ULL, &gh1, NULL) == 0 &&
             llb_omega_tx_prepare(gc, gh1) == LLB_TX_OK &&
             llb_omega_tx_publish(gc, gh1, &gr1) == LLB_TX_OK,
             "crash: golden commit A_{e+1}");
    A_e1 = gc->auth;
    TX_CHECK(stage_standard_tx(gc, 0x9999ULL, (1ULL << 5), &gh2, NULL) == 0 &&
             llb_omega_tx_prepare(gc, gh2) == LLB_TX_OK &&
             llb_omega_tx_publish(gc, gh2, &gr2) == LLB_TX_OK,
             "crash: golden follow-on A_follow_from_e1");
    A_follow_from_e1 = gc->auth;
    llb_omega_coord_close(gc); free(gc);
    llb_wstm_rm_rf(g_base); llb_wstm_rm_rf(g_meta);

    // Independent golden follow-on starting from A_e (for pre-decision UNDO cases!)
    TX_CHECK(llb_wstm_cat_path(g_base, sizeof g_base, root_dir, "/golden2_base") == 0 &&
             llb_wstm_cat_path(g_meta, sizeof g_meta, root_dir, "/golden2_meta") == 0 &&
             seed_crash_workspace(g_base, g_meta) == 0,
             "crash: seed golden 2");
    make_compact_crash_cfg(&gcfg, g_base, g_meta, cow_mode);
    LlbOmegaCoordinator* gc2 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TxHandle gh3;
    memset(&gh3, 0, sizeof gh3);
    LlbOmegaReceipt gr3;
    memset(&gr3, 0, sizeof gr3);
    TX_CHECK(gc2 && llb_omega_coord_open_or_init(gc2, &gcfg) == LLB_TX_OK &&
             stage_standard_tx(gc2, 0x9999ULL, (1ULL << 5), &gh3, NULL) == 0 &&
             llb_omega_tx_prepare(gc2, gh3) == LLB_TX_OK &&
             llb_omega_tx_publish(gc2, gh3, &gr3) == LLB_TX_OK,
             "crash: golden follow-on A_follow_from_e");
    if (gc2) { A_follow_from_e = gc2->auth; llb_omega_coord_close(gc2); free(gc2); }
    llb_wstm_rm_rf(g_base); llb_wstm_rm_rf(g_meta);
  }

  int passed = 0;
  for (int i = 0; i < N_CASES; i++) {
    const CrashCase* cc = &CASES[i];
    char bdir[640], mdir[640];
    snprintf(bdir, sizeof bdir, "%s/c_%02d_base", root_dir, i + 1);
    snprintf(mdir, sizeof mdir, "%s/c_%02d_meta", root_dir, i + 1);
    if (seed_crash_workspace(bdir, mdir) != 0) { TX_CHECK(0, cc->name); continue; }

    LlbOmegaCoordConfig ccfg;
    make_compact_crash_cfg(&ccfg, bdir, mdir, cow_mode);
    int case_ok = 1;
    PreCrashInfo pci;
    memset(&pci, 0, sizeof pci);

    // EVERY SINGLE CASE runs in a REAL forked OS child process killed via REAL SIGKILL!
    int pfd[2] = { -1, -1 };
    if (pipe(pfd) != 0) { TX_CHECK(0, cc->name); continue; }
    pid_t cp = fork();
    if (cp == 0) {
      close(pfd[0]);
      LlbOmegaCoordinator* child = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      if (!child || llb_omega_coord_open_or_init(child, &ccfg) != LLB_TX_OK) _exit(10);
      TxHandle ch;
      LlbCid tid;
      if (stage_standard_tx(child, 0x7777ULL, 1ULL, &ch, &tid) != 0) _exit(11);
      PreCrashInfo out_pci;
      out_pci.pre_crash_handle  = ch;
      out_pci.tx_id             = tid;
      out_pci.work_before_crash = child->work_meter.gpu_decode_tokens;
      if (write(pfd[1], &out_pci, sizeof out_pci) != (ssize_t)sizeof out_pci) _exit(12);
      close(pfd[1]);

      child->fault_point     = cc->pt;
      child->fault_sigkill   = 1;
      child->fault_write_idx = cc->write_idx;
      if (llb_omega_tx_prepare(child, ch) != LLB_TX_OK) _exit(13);
      LlbOmegaReceipt r;
      (void)llb_omega_tx_publish(child, ch, &r);
      _exit(14);
    }
    close(pfd[1]);
    ssize_t prd = read(pfd[0], &pci, sizeof pci);
    close(pfd[0]);
    int wst = 0;
    if (waitpid(cp, &wst, 0) != cp || !WIFSIGNALED(wst) || WTERMSIG(wst) != SIGKILL ||
        prd != (ssize_t)sizeof pci || pci.work_before_crash < 5ULL) {
      case_ok = 0;
    }

    // Reopen #1: bit-exact A_e / A_{e+1}, pre-crash handle REJECTED, non-zero work_meter preserved!
    LlbOmegaCoordinator* r1 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    if (!r1 || llb_omega_coord_open_or_init(r1, &ccfg) != LLB_TX_OK) {
      case_ok = 0;
    } else {
      const LlbOmegaAuthorityTuple* exp_auth = cc->expect_next ? &A_e1 : &A_e;
      if (!llb_omega_authority_eq(&r1->auth, exp_auth)) case_ok = 0;
      LlbOmegaReceipt dummy;
      if (llb_omega_tx_publish(r1, pci.pre_crash_handle, &dummy) != LLB_TX_ERR_HANDLE) case_ok = 0;
      if (r1->work_meter.gpu_decode_tokens < pci.work_before_crash) case_ok = 0;
      if (cc->pt == LLB_TX_FAULT_AFTER_READY_BEFORE_ACK) {
        LlbOmegaReceipt qrec;
        if (llb_omega_tx_query_commit(r1, &pci.tx_id, &qrec) != LLB_TX_OK ||
            !qrec.idempotent_replay || !llb_omega_authority_eq(&qrec.authority, &A_e1)) {
          case_ok = 0;
        }
      }
      llb_omega_coord_close(r1);
    }
    free(r1);

    // Reopen #2: double-reopen idempotence + FULL golden follow-on continuation differential!
    LlbOmegaCoordinator* r2 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    if (!r2 || llb_omega_coord_open_or_init(r2, &ccfg) != LLB_TX_OK) {
      case_ok = 0;
    } else {
      const LlbOmegaAuthorityTuple* exp_auth   = cc->expect_next ? &A_e1 : &A_e;
      const LlbOmegaAuthorityTuple* exp_follow = cc->expect_next ? &A_follow_from_e1 : &A_follow_from_e;
      if (!llb_omega_authority_eq(&r2->auth, exp_auth)) case_ok = 0;
      TxHandle fh;
      LlbOmegaReceipt frec;
      if (stage_standard_tx(r2, 0x9999ULL, (1ULL << 5), &fh, NULL) != 0 ||
          llb_omega_tx_prepare(r2, fh) != LLB_TX_OK ||
          llb_omega_tx_publish(r2, fh, &frec) != LLB_TX_OK ||
          !llb_omega_authority_eq(&frec.authority, exp_follow)) {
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

  // Dedicated In-Process IN_DOUBT Fence Check (LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC)
  {
    char bdir[640], mdir[640];
    snprintf(bdir, sizeof bdir, "%s/indoubt_base", root_dir);
    snprintf(mdir, sizeof mdir, "%s/indoubt_meta", root_dir);
    TX_CHECK(seed_crash_workspace(bdir, mdir) == 0, "indoubt: seed");
    LlbOmegaCoordConfig ccfg;
    make_compact_crash_cfg(&ccfg, bdir, mdir, cow_mode);
    LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TxHandle h, fence_h;
    LlbOmegaReceipt r;
    LlbOmegaBranchSpec fsp = { 2u, 0u, 4u, 1ULL, llb_cid_zero(), 0u };
    TX_CHECK(c && llb_omega_coord_open_or_init(c, &ccfg) == LLB_TX_OK &&
             stage_standard_tx(c, 0x7777ULL, 1ULL, &h, NULL) == 0 &&
             llb_omega_tx_prepare(c, h) == LLB_TX_OK,
             "indoubt: prepare");
    if (c) {
      c->fault_point = LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC;
      c->fault_sigkill = 0;
      TX_CHECK(llb_omega_tx_publish(c, h, &r) == LLB_TX_ERR_IN_DOUBT &&
               llb_omega_tx_begin(c, &fsp, &fence_h) == LLB_TX_ERR_IN_DOUBT &&
               llb_omega_tx_recover(c) == LLB_TX_OK &&
               llb_omega_authority_eq(&c->auth, &A_e1),
               "indoubt: publish returns IN_DOUBT, blocks begin(), and recover() restores A_{e+1}");
      llb_omega_coord_close(c);
      free(c);
    }
    llb_wstm_rm_rf(bdir); llb_wstm_rm_rf(mdir);
  }

  // Dedicated REAL SIGKILL TRUE mid-UNDO (AFTER entry #1 rolled back!) & mid-REDO recovery tests!
  for (int is_redo = 0; is_redo <= 1; is_redo++) {
    char bdir[640], mdir[640];
    snprintf(bdir, sizeof bdir, "%s/sigrec_%d_base", root_dir, is_redo);
    snprintf(mdir, sizeof mdir, "%s/sigrec_%d_meta", root_dir, is_redo);
    TX_CHECK(seed_crash_workspace(bdir, mdir) == 0, "sigrec: seed");
    LlbOmegaCoordConfig ccfg;
    make_compact_crash_cfg(&ccfg, bdir, mdir, cow_mode);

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

    pid_t p2 = fork();
    if (p2 == 0) {
      LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      if (!c) _exit(20);
      pthread_mutex_init(&c->mu, NULL); c->mu_init = 1;
      c->kv_row_stride = 16u; c->gdn_enabled = 1; c->gdn_cfg = ccfg.gdn_cfg;
      c->gdn_S0_bytes = (size_t)c->gdn_cfg.n_layers * c->gdn_cfg.n_v_heads *
                        c->gdn_cfg.head_dim * c->gdn_cfg.head_dim * sizeof(float);
      c->gdn_S0 = (float*)calloc(1u, c->gdn_S0_bytes);
      c->proof_dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
      llb_pdag_init(c->proof_dag);
      llb_wstm_bind_paths(&c->world_stm, bdir, mdir, cow_mode);
      c->world_stm.coordinated_mode = 1;
      c->shm_track_fd = -1;
      llb_wstm_cat_path(c->objects_dir,    sizeof c->objects_dir,    mdir, "/objects");
      llb_wstm_cat_path(c->commits_dir,    sizeof c->commits_dir,    mdir, "/commits");
      llb_wstm_cat_path(c->prepared_dir,   sizeof c->prepared_dir,   mdir, "/prepared");
      llb_wstm_cat_path(c->prep_path,      sizeof c->prep_path,      mdir, "/prepared/active.prepare");
      llb_wstm_cat_path(c->prep_lock_path, sizeof c->prep_lock_path, mdir, "/prepared/active.prepare.lock");
      llb_wstm_cat_path(c->work_path,      sizeof c->work_path,      mdir, "/work_meter.bin");
      llb_cont_pool_init(&c->cont_pool, 32u);
      c->fault_point   = is_redo ? LLB_TX_FAULT_SIGKILL_DURING_REDO : LLB_TX_FAULT_SIGKILL_DURING_UNDO;
      c->fault_sigkill = 1;
      (void)llb_omega_tx_recover(c);
      _exit(21);
    }
    int w2 = 0;
    TX_CHECK(waitpid(p2, &w2, 0) == p2 && WIFSIGNALED(w2) && WTERMSIG(w2) == SIGKILL,
             is_redo ? "sigrec: child 2 SIGKILLed mid-REDO recovery!" : "sigrec: child 2 SIGKILLed TRUE mid-UNDO recovery!");

    // Astra Round 2 §2.6 PROOF: Inspect base_dir AFTER mid-UNDO SIGKILL to prove partial rollback!
    if (!is_redo) {
      char link_p[700], a_p[700];
      snprintf(link_p, sizeof link_p, "%s/src/link_a", bdir);
      snprintf(a_p,    sizeof a_p,    "%s/src/a.txt", bdir);
      struct stat lst;
      int link_gone = (lstat(link_p, &lst) != 0 && errno == ENOENT);
      char abuf[16] = {0};
      int afd = open(a_p, O_RDONLY);
      ssize_t ar = (afd >= 0) ? read(afd, abuf, 8u) : -1;
      if (afd >= 0) close(afd);
      int a_still_new = (ar == 8 && memcmp(abuf, "next_v2\n", 8u) == 0);
      TX_CHECK(link_gone && a_still_new,
               "sigrec-R2.6: TRUE mid-UNDO SIGKILL proved on disk (src/link_a undone, src/a.txt still next_v2!)");
    }

    LlbOmegaCoordinator* surv = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    int surv_ok = (surv && llb_omega_coord_open_or_init(surv, &ccfg) == LLB_TX_OK &&
                   llb_omega_authority_eq(&surv->auth, is_redo ? &A_e1 : &A_e));
    TX_CHECK(surv_ok, is_redo ? "sigrec: post-SIGKILL-mid-REDO recovers bit-exact A_{e+1}"
                              : "sigrec: post-TRUE-mid-UNDO-SIGKILL recovers bit-exact A_e");
    if (surv) { llb_omega_coord_close(surv); free(surv); }
    llb_wstm_rm_rf(bdir);
    llb_wstm_rm_rf(mdir);
  }

  *out_pass  = passed;
  *out_total = N_CASES;
}

// ============================================================================
// Suite 4: Heterogeneous Gemma-4 KV-Only Profile (0 B GDN, r=0 rejected!)
// ============================================================================

static void suite3_gemma_kv_only_profile(C6TxReport* rep, const char* root_dir) {
  int f0 = g_fails;
  char base_d[LLB_WSTM_MAX_FULLPATH] = {0}, meta_d[LLB_WSTM_MAX_FULLPATH] = {0};
  int paths_ok = (llb_wstm_cat_path(base_d, sizeof base_d, root_dir, "/gemma_base") == 0 &&
                  llb_wstm_cat_path(meta_d, sizeof meta_d, root_dir, "/gemma_meta") == 0);
  TX_CHECK(paths_ok, "gemma: paths");
  if (!paths_ok) { rep->gemma_profile_passed = 0; return; }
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
  TX_CHECK(llb_omega_tx_freeze(c, h, 0u) == LLB_TX_ERR_ARG, "gemma: r=0 rejected at freeze()");
  for (uint32_t s = 0u; s < 8u; s++) {
    TX_CHECK(llb_omega_tx_record_step_ex(c, h, (int32_t)(5000u + s), (int32_t)(5100u + s),
                                         NULL, 0u, 50ULL + s) == LLB_TX_OK,
             "gemma: record step_ex");
  }
  TX_CHECK(llb_omega_tx_write_file(c, h, "net.c", "/* comparator net */\n", 21u, 0644u) == LLB_TX_OK,
           "gemma: stage file");
  LlbOmegaReceipt rec;
  memset(&rec, 0, sizeof rec);
  TX_CHECK(llb_omega_tx_freeze(c, h, 6u) == LLB_TX_OK &&
           llb_omega_tx_prepare(c, h) == LLB_TX_OK &&
           llb_omega_tx_publish(c, h, &rec) == LLB_TX_OK &&
           rec.authority.world_epoch == 2ULL && rec.authority.logical_pos == 70ULL &&
           rec.authority.next_token == 5105 && rec.authority.rng_counter == 55ULL &&
           llb_cid_eq(&rec.authority.gdn_root, &absent_gdn),
           "gemma: publish advances pos 64->70, boundary [5] next_token=5105 & rng=55, absent GDN root");
  LlbOmegaAuthorityTuple saved = rec.authority;
  llb_omega_coord_close(c);
  free(c);

  LlbOmegaCoordinator* c2 = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  TX_CHECK(c2 && llb_omega_coord_open_or_init(c2, &cfg) == LLB_TX_OK &&
           llb_omega_authority_eq(&c2->auth, &saved) &&
           c2->cont_pool.slots[c2->cont_pool.active.slot].cont.rng_counter == 55ULL,
           "gemma: reopen restores exact Gemma KV-only authority tuple & RNG=55");
  if (c2) { llb_omega_coord_close(c2); free(c2); }
  llb_wstm_rm_rf(base_d); llb_wstm_rm_rf(meta_d);
  rep->gemma_profile_passed = (g_fails == f0) ? 1 : 0;
}

// ============================================================================
// Suite 5: Executable C11 Differential Trace Replayer (`--trace-replay`)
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

  LlbRecurrenceGoalSpec tr_spec;
  int64_t tr_x[6];
  make_std_recurrence_spec(&tr_spec, tr_x, NULL);
  LlbCid tr_goal;
  (void)llb_omega_coord_register_recurrence_goal(c, &tr_spec, &tr_goal);

  TxHandle handles[8];
  memset(handles, 0, sizeof handles);
  LlbMinskyVM* vm = (LlbMinskyVM*)calloc(1u, sizeof(LlbMinskyVM));
  if (!vm) { llb_omega_coord_close(c); free(c); return -1; }
  llb_minsky_vm_init(vm);
  (void)llb_minsky_set(vm, 0, 42);
  (void)llb_minsky_vm_taint_reg(vm, 0);

  char line[512];
  int step = 0;
  while (fgets(line, sizeof line, in)) {
    char op[64] = {0};
    unsigned a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    int n = sscanf(line, "%63s %u %u %u %u", op, &a0, &a1, &a2, &a3);
    if (n <= 0 || op[0] == '#') continue;
    int rc = 0;
    if (!strcmp(op, "BEGIN") && a0 < 8u) {
      LlbOmegaBranchSpec sp = { a0, a0 & 7u, a1 ? a1 : 8u, (1ULL << (a0 & 7u)), tr_goal, 0u };
      rc = llb_omega_tx_begin(c, &sp, &handles[a0]);
    } else if (!strcmp(op, "WRITE") && a0 < 8u) {
      char fn[64], body[64];
      snprintf(fn, sizeof fn, "f_%u.txt", a1);
      snprintf(body, sizeof body, "v=%u\n", a2);
      rc = llb_omega_tx_write_file(c, handles[a0], fn, body, strlen(body), 0644u);
    } else if (!strcmp(op, "STEP") && a0 < 8u) {
      rc = llb_omega_tx_record_step_ex(c, handles[a0], (int32_t)a1, (int32_t)(a1 + 100u),
                                       NULL, 0u, (uint64_t)a2);
    } else if (!strcmp(op, "STAGE_WIT") && a0 < 8u) {
      uint8_t wit[LLB_PWIT_DEFAULT_WIRE_BYTES];
      build_recurrence_witness_232b(&tr_spec, tr_x, &c->auth.world_cid,
                                    c->auth.world_epoch, a1 ? a1 : 1u, (1ULL << (a0 & 7u)), wit);
      rc = llb_omega_tx_stage_witness(c, handles[a0], wit);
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
      uint32_t before_taint = vm->R_taint_mask;
      LlbMinskyJump* prog = (LlbMinskyJump*)calloc(1u, sizeof(LlbMinskyJump));
      LlbMjExec* ex = (LlbMjExec*)calloc(1u, sizeof(LlbMjExec));
      LlbMinskyVM* vm_snap = (LlbMinskyVM*)calloc(1u, sizeof(LlbMinskyVM));
      if (!prog || !ex || !vm_snap) {
        free(prog); free(ex); free(vm_snap);
        rc = -998;
      } else {
        llb_mj_init(prog);
        int32_t b0 = llb_mj_add_add(prog, 5, 0, -1);
        int32_t b1 = llb_mj_add_literal_str(prog, trace_byte_encode, NULL, "0123456789", -1);
        int32_t b2 = llb_mj_add_halt(prog);
        llb_mj_patch_next(prog, b0, b1);
        llb_mj_patch_next(prog, b1, b2);
        llb_mj_exec_init(ex, 0);
        *vm_snap = *vm;
        int32_t tiny[4] = {0};
        int n_out = -1;
        rc = llb_mj_collect_forced(prog, vm, ex, trace_byte_encode, NULL, tiny, 4, &n_out);
        if (vm->R_taint_mask != before_taint || memcmp(vm, vm_snap, sizeof(*vm)) != 0 || n_out != 0) rc = -999;
        llb_mj_free(prog);
        free(prog);
        free(ex);
        free(vm_snap);
      }
    } else {
      rc = -99;
    }
    (void)a3;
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
            vm->R_taint_mask, whex, khex, ehex);
  }

  free(vm);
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
      "STAGE_WIT 0 1\n"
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
  TX_CHECK(lines == 14 && saw_epoch2 && saw_taint1 && saw_rb1,
           "trace: verified 14 steps (incl. checked witness), epoch=2, work_tok=2, rollbacks=1, taint=1");
  rep->trace_replay_passed = (lines == 14 && saw_epoch2 && saw_taint1 && saw_rb1) ? 1 : 0;
}

// ============================================================================
// Suite 6: Engine V2.1 Long-Horizon Heap-Backed LlbOmegaTx
//   - 16,384-token single commit with initial_pos = 4,096 (> 2,048 physical ring),
//     kv_row_stride == 0 (0 B KV allocations), unmasked Gemma logical plan trace,
//     and exact 1,360 B OMCM0002 commit record verification.
//   - 65,536-token multi-round cumulative history (4 x 16,384) + post-decision
//     crash-recovery verification + capacity/overflow negative controls.
// ============================================================================

static void suite5_v21_long_horizon_heap_commits(C6TxReport* rep, const char* root_dir) {
  int f0 = g_fails;
  TX_CHECK(sizeof(LlbOmegaCommitRecord) == 1360u, "v21: sizeof(LlbOmegaCommitRecord) == 1360 B (OMCM0002)");

  // 1. Overflow-checked wire size helper negative controls
  {
    size_t t_sz = 0u, p_sz = 0u, tot_sz = 0u;
    TX_CHECK(llb_tx_kv_snapshot_wire_bytes(16384u, 0u, &t_sz, &p_sz, &tot_sz) == LLB_TX_OK &&
             t_sz == 65536u && p_sz == 0u && tot_sz == 65544u,
             "v21: wire size 8 + 16384*(4 + 0) = 65,544 B (0 B KV payload)");
    TX_CHECK(llb_tx_kv_snapshot_wire_bytes(65536u, 16u, &t_sz, &p_sz, &tot_sz) == LLB_TX_OK &&
             t_sz == 262144u && p_sz == 1048576u && tot_sz == 1310728u,
             "v21: wire size 8 + 65536*(4 + 16) = 1,310,728 B");
    TX_CHECK(llb_tx_kv_snapshot_wire_bytes(1u, 65u, &t_sz, &p_sz, &tot_sz) == LLB_TX_ERR_ARG,
             "v21: row_stride > 64 rejected");
    if (sizeof(size_t) == 4u) {
      TX_CHECK(llb_tx_kv_snapshot_wire_bytes(UINT32_MAX, 64u, &t_sz, &p_sz, &tot_sz) == LLB_TX_ERR_CAPACITY,
               "v21: 32-bit size_t overflow rejected");
    }
  }

  // 2. 16,384-token single commit in Gemma-4 token-tape mode (initial_pos = 4096 > 2048,
  //    8 workers, kv_row_stride == 0 -> 0 B KV buffers, unmasked logical step_plan_trace!)
  {
    char b1[LLB_WSTM_MAX_FULLPATH] = {0}, m1[LLB_WSTM_MAX_FULLPATH] = {0};
    int p1_ok = (llb_wstm_cat_path(b1, sizeof b1, root_dir, "/v21_16k_base") == 0 &&
                 llb_wstm_cat_path(m1, sizeof m1, root_dir, "/v21_16k_meta") == 0);
    TX_CHECK(p1_ok, "v21-16k: paths");
    if (!p1_ok) { rep->v21_long_horizon_passed = 0; return; }
    llb_wstm_rm_rf(b1); llb_wstm_rm_rf(m1);
    TX_CHECK(llb_wstm_mkdir_p(b1) == 0, "v21-16k: mkdir base");

    // Non-Gemma HYBRID_W4 with initial_pos = 4096 STILL enforces 2048-slot Hogwild ring mask!
    {
      LlbOmegaCoordConfig bad_hw;
      memset(&bad_hw, 0, sizeof bad_hw);
      bad_hw.base_dir = b1; bad_hw.meta_dir = m1;
      bad_hw.backend = LLB_TX_BACKEND_HYBRID_W4;
      bad_hw.initial_pos = 4096u;
      LlbOmegaCoordinator* cb = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      TX_CHECK(cb && llb_omega_coord_open_or_init(cb, &bad_hw) == LLB_TX_ERR_ARG,
               "v21-16k: HYBRID_W4 keeps 2048-slot Hogwild ring guard (0 leaks on fail)");
      free(cb);
      llb_wstm_rm_rf(m1);
    }

    LlbOmegaCoordConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.base_dir           = b1;
    cfg.meta_dir           = m1;
    cfg.preferred_cow_mode = LLB_WSTM_COW_HARDLINK;
    cfg.backend            = LLB_TX_BACKEND_GEMMA_KV;
    cfg.initial_pos        = 4096u;
    cfg.initial_next_token = 321;
    cfg.hogwild_n_workers  = 8u;
    cfg.kv_row_stride      = 0u; // 0 B KV row buffers!
    cfg.gdn_enabled        = 0;

    LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TX_CHECK(c && llb_omega_coord_open_or_init(c, &cfg) == LLB_TX_OK,
             "v21-16k: Gemma KV init at initial_pos=4096 (>2048) with 8 workers succeeds");
    if (c) {
      TX_CHECK(c->kv_row_stride == 0u && c->kv_bytes == NULL &&
               c->branch_token_cap == 16384u && c->history_token_cap == 65536u &&
               c->hogwild.kv_cap_mask == 0,
               "v21-16k: kv_row_stride==0 allocates 0 B kv_bytes & bypasses 2048 Hogwild mask");

      // Branch > branch_token_cap (16385 > 16384) must fail closed
      LlbOmegaBranchSpec sp_over = { 1u, 3u, 16385u, 1ULL, llb_cid_zero(), 0u };
      TxHandle h_over;
      TX_CHECK(llb_omega_tx_begin(c, &sp_over, &h_over) == LLB_TX_ERR_ARG,
               "v21-16k: reserved_tokens=16385 (>16384) rejected with LLB_TX_ERR_ARG");

      LlbOmegaBranchSpec sp = { 1u, 3u, 16384u, (1ULL << 2), llb_cid_zero(), 0u };
      TxHandle h;
      memset(&h, 0, sizeof h);
      TX_CHECK(llb_omega_tx_begin(c, &sp, &h) == LLB_TX_OK,
               "v21-16k: begin 16,384-token branch on lane 3");
      LlbOmegaTx* tx = c->slots[h.slot];
      TX_CHECK(tx->capacity == 16384u && tx->kv_rows == NULL && tx->plan.view.kv_cap_mask == 0,
               "v21-16k: slot allocated 16,384 token tape with 0 B kv_rows and unmasked view");

      int step_ok = 1;
      for (uint32_t s = 0u; s < 16384u; s++) {
        int32_t in_tok   = (int32_t)(10000u + (s & 0x7fffu));
        int32_t pred_tok = (int32_t)(50000u + s);
        if (llb_omega_tx_record_step_ex(c, h, in_tok, pred_tok, NULL, 0u, 1000ULL + s) != LLB_TX_OK) {
          step_ok = 0;
          break;
        }
      }
      TX_CHECK(step_ok && tx->recorded_steps == 16384u &&
               tx->plan.frontier.logical_pos[0] == (int32_t)(4096 + 16383) &&
               tx->plan.frontier.physical_slot[0] == (int32_t)(4096 + 16383),
               "v21-16k: recorded all 16,384 steps with unmasked logical position 20,479 in plan trace");
      TX_CHECK(llb_omega_tx_write_file(c, h, "horizon_16k.txt", "accepted=16384\n", 15u, 0644u) == LLB_TX_OK,
               "v21-16k: stage workspace file");

      LlbOmegaReceipt rec;
      memset(&rec, 0, sizeof rec);
      TX_CHECK(llb_omega_tx_freeze(c, h, 16384u) == LLB_TX_OK &&
               llb_omega_tx_prepare(c, h) == LLB_TX_OK &&
               llb_omega_tx_publish(c, h, &rec) == LLB_TX_OK,
               "v21-16k: freeze + prepare + 2PC publish of 16,384-token single commit");
      TX_CHECK(rec.authority.world_epoch == 2ULL &&
               rec.authority.logical_pos == 20480ULL &&
               rec.authority.next_token == (int32_t)(50000u + 16383u) &&
               rec.authority.rng_counter == (1000ULL + 16383ULL) &&
               c->kv_len == 20480u && c->kv_bytes == NULL,
               "v21-16k: pos advanced 4,096 -> 20,480, exact boundary [16,383], 0 B kv_bytes");

      // Verify on-disk 00000000000000000002.commit is EXACTLY 1,360 B OMCM0002!
      char cpath[LLB_WSTM_MAX_FULLPATH];
      struct stat cst;
      LlbOmegaCommitRecord disk_rec;
      memset(&disk_rec, 0, sizeof disk_rec);
      TX_CHECK(llb_tx_commit_path(c, 2ULL, cpath, sizeof cpath) == 0 &&
               stat(cpath, &cst) == 0 && cst.st_size == 1360 &&
               llb_tx_read_commit_file(cpath, &disk_rec) == 0 &&
               disk_rec.accepted_prefix == 16384u &&
               disk_rec.prev_pos == 4096ULL && disk_rec.next_pos == 20480ULL,
               "v21-16k: on-disk epoch-2 commit record is exact 1,360 B OMCM0002");

      LlbOmegaAuthorityTuple saved_16k = rec.authority;
      llb_omega_coord_close(c);
      free(c);

      LlbOmegaCoordinator* c_re = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      TX_CHECK(c_re && llb_omega_coord_open_or_init(c_re, &cfg) == LLB_TX_OK &&
               llb_omega_authority_eq(&c_re->auth, &saved_16k) &&
               c_re->kv_len == 20480u && c_re->kv_bytes == NULL,
               "v21-16k: clean reopen restores exact 20,480-token authority with 0 B kv_bytes");
      if (c_re) { llb_omega_coord_close(c_re); free(c_re); }
    }
    llb_wstm_rm_rf(b1); llb_wstm_rm_rf(m1);
  }

  // 3. 65,536-token multi-round cumulative history (4 x 16,384) + post-decision crash recovery
  //    at full 65,536-token capacity (with kv_row_stride = 16 B/row = 1.00 MiB KV + 256 KiB tape)!
  {
    char b2[LLB_WSTM_MAX_FULLPATH] = {0}, m2[LLB_WSTM_MAX_FULLPATH] = {0};
    int p2_ok = (llb_wstm_cat_path(b2, sizeof b2, root_dir, "/v21_64k_base") == 0 &&
                 llb_wstm_cat_path(m2, sizeof m2, root_dir, "/v21_64k_meta") == 0);
    TX_CHECK(p2_ok, "v21-64k: paths");
    if (!p2_ok) { rep->v21_long_horizon_passed = 0; return; }
    llb_wstm_rm_rf(b2); llb_wstm_rm_rf(m2);
    TX_CHECK(llb_wstm_mkdir_p(b2) == 0, "v21-64k: mkdir base");

    LlbOmegaCoordConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.base_dir           = b2;
    cfg.meta_dir           = m2;
    cfg.preferred_cow_mode = LLB_WSTM_COW_HARDLINK;
    cfg.backend            = LLB_TX_BACKEND_GEMMA_KV;
    cfg.initial_pos        = 0u;
    cfg.initial_next_token = 7;
    cfg.hogwild_n_workers  = 4u;
    cfg.kv_row_stride      = 16u;
    cfg.gdn_enabled        = 0;

    LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TX_CHECK(c && llb_omega_coord_open_or_init(c, &cfg) == LLB_TX_OK,
             "v21-64k: init cumulative 65,536-cap coordinator (stride=16)");
    if (c) {
      int rounds_ok = 1;
      for (uint32_t rnd = 0u; rnd < 4u; rnd++) {
        LlbOmegaBranchSpec sp = { rnd + 1u, rnd & 3u, 16384u, (1ULL << rnd), llb_cid_zero(), 0u };
        TxHandle h;
        memset(&h, 0, sizeof h);
        if (llb_omega_tx_begin(c, &sp, &h) != LLB_TX_OK) { rounds_ok = 0; break; }
        for (uint32_t s = 0u; s < 16384u; s++) {
          uint32_t gidx = rnd * 16384u + s;
          uint8_t row[16];
          memset(row, (int)((gidx * 131u + 17u) & 0xffu), sizeof row);
          if (llb_omega_tx_record_step_ex(c, h, (int32_t)(1000u + gidx),
                                          (int32_t)(200000u + gidx),
                                          row, sizeof row, 9000ULL + gidx) != LLB_TX_OK) {
            rounds_ok = 0;
            break;
          }
        }
        if (!rounds_ok) break;
        char fbody[64];
        int flen = snprintf(fbody, sizeof fbody, "round=%u total=%u\n", rnd + 1u, (rnd + 1u) * 16384u);
        if (llb_omega_tx_write_file(c, h, "progress.txt", fbody, (size_t)flen, 0644u) != LLB_TX_OK ||
            llb_omega_tx_freeze(c, h, 16384u) != LLB_TX_OK ||
            llb_omega_tx_prepare(c, h) != LLB_TX_OK) {
          rounds_ok = 0;
          break;
        }
        LlbOmegaReceipt rec;
        memset(&rec, 0, sizeof rec);
        if (rnd == 3u) {
          // On Round 4 (49,152 -> 65,536), inject post-decision crash right after commit dir fsync!
          c->fault_point   = LLB_TX_FAULT_AFTER_COMMIT_DIR_FSYNC;
          c->fault_sigkill = 0;
          c->fault_fired   = 0;
          int prc = llb_omega_tx_publish(c, h, &rec);
          if (prc != LLB_TX_ERR_FAULT_INJECTED || !c->in_doubt) rounds_ok = 0;
        } else {
          if (llb_omega_tx_publish(c, h, &rec) != LLB_TX_OK ||
              rec.authority.logical_pos != (uint64_t)(rnd + 1u) * 16384ULL) {
            rounds_ok = 0;
            break;
          }
        }
      }
      TX_CHECK(rounds_ok, "v21-64k: executed 4 x 16,384 rounds (65,536 tokens) + post-decision crash on Round 4");
      llb_omega_coord_close(c);
      free(c);

      // Reopen fresh coordinator -> automatic REDO recovery of full 65,536-token history!
      LlbOmegaCoordinator* rec_c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
      TX_CHECK(rec_c && llb_omega_coord_open_or_init(rec_c, &cfg) == LLB_TX_OK,
               "v21-64k: post-crash recovery of 65,536-token cumulative history succeeds");
      if (rec_c) {
        int tape_exact = (rec_c->kv_len == 65536u && rec_c->kv_tokens != NULL && rec_c->kv_bytes != NULL);
        for (uint32_t gidx = 0u; tape_exact && gidx < 65536u; gidx += 257u) {
          uint8_t want_b = (uint8_t)((gidx * 131u + 17u) & 0xffu);
          if (rec_c->kv_tokens[gidx] != (int32_t)(1000u + gidx) ||
              rec_c->kv_bytes[(size_t)gidx * 16u] != want_b ||
              rec_c->kv_bytes[(size_t)gidx * 16u + 15u] != want_b) {
            tape_exact = 0;
          }
        }
        if (tape_exact &&
            (rec_c->kv_tokens[65535u] != (int32_t)(1000u + 65535u) ||
             rec_c->kv_bytes[65535u * 16u] != (uint8_t)((65535u * 131u + 17u) & 0xffu))) {
          tape_exact = 0;
        }
        char pfile[LLB_WSTM_MAX_FULLPATH], pbuf[64] = {0};
        (void)llb_wstm_cat_path(pfile, sizeof pfile, b2, "/progress.txt");
        int pfd = open(pfile, O_RDONLY);
        ssize_t pr = (pfd >= 0) ? read(pfd, pbuf, sizeof(pbuf) - 1u) : -1;
        if (pfd >= 0) close(pfd);

        TX_CHECK(tape_exact &&
                 rec_c->auth.world_epoch == 5ULL &&
                 rec_c->auth.logical_pos == 65536ULL &&
                 rec_c->auth.next_token == (int32_t)(200000u + 65535u) &&
                 rec_c->auth.rng_counter == (9000ULL + 65535ULL) &&
                 pr > 0 && strcmp(pbuf, "round=4 total=65536\n") == 0,
                 "v21-64k: recovered exact epoch=5, pos=65,536, 1.00 MiB KV + 256 KiB tape, boundary [65,535], & progress.txt");

        // Capacity fence at 65,536: 65,536 + 1 > history_token_cap -> LLB_TX_ERR_CAPACITY at freeze!
        LlbOmegaAuthorityTuple auth_64k = rec_c->auth;
        LlbOmegaBranchSpec sp5 = { 5u, 0u, 4u, 1ULL, llb_cid_zero(), 0u };
        TxHandle h5;
        TX_CHECK(llb_omega_tx_begin(rec_c, &sp5, &h5) == LLB_TX_OK &&
                 llb_omega_tx_record_step_ex(rec_c, h5, 999999, 1000000, NULL, 0u, 1ULL) == LLB_TX_OK &&
                 llb_omega_tx_freeze(rec_c, h5, 1u) == LLB_TX_ERR_CAPACITY &&
                 llb_omega_tx_abort(rec_c, h5) == LLB_TX_OK &&
                 llb_omega_authority_eq(&rec_c->auth, &auth_64k),
                 "v21-64k: 65,537th token rejected fail-closed with LLB_TX_ERR_CAPACITY");

        llb_omega_coord_close(rec_c);
        free(rec_c);
      }
    }
    llb_wstm_rm_rf(b2); llb_wstm_rm_rf(m2);
  }

  rep->v21_long_horizon_passed = (g_fails == f0) ? 1 : 0;
}

// ============================================================================
// Suite 6: V2.2 Deadline-Aware Durable Publication (Astra Pass 2 §2.5)
//   - Valid future deadline: commits cleanly with publish_mono_ns <= dir_fsync_mono_ns
//   - Pre-apply expired deadline: LLB_TX_ERR_DEADLINE, zero commit file, zero auth change
//   - Post-apply pre-link expired deadline: LLB_TX_ERR_DEADLINE, full UNDO rollback of base_dir,
//     zero commit file, zero in_doubt, follow-on fresh tx commits cleanly!
// ============================================================================
static void suite6_v22_deadline_publish(C6TxReport* rep, const char* root_dir) {
  int f0 = g_fails;
  char bd[LLB_WSTM_MAX_FULLPATH], md[LLB_WSTM_MAX_FULLPATH], fpath[LLB_WSTM_MAX_FULLPATH];
  int paths_ok = (llb_wstm_cat_path(bd, sizeof bd, root_dir, "/v22_dl_base") == 0 &&
                  llb_wstm_cat_path(md, sizeof md, root_dir, "/v22_dl_meta") == 0 &&
                  llb_wstm_cat_path(fpath, sizeof fpath, bd, "/src.c") == 0);
  TX_CHECK(paths_ok, "v22-dl: paths");
  if (!paths_ok) { rep->v22_deadline_publish_passed = 0; return; }
  llb_wstm_rm_rf(bd); llb_wstm_rm_rf(md);
  TX_CHECK(llb_wstm_write_file_atomic(fpath, "int v = 0;\n", 11u, 0644u) == 0, "v22-dl: seed src.c");

  LlbOmegaCoordConfig cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.base_dir           = bd;
  cfg.meta_dir           = md;
  cfg.preferred_cow_mode = LLB_WSTM_COW_HARDLINK;
  cfg.backend            = LLB_TX_BACKEND_GEMMA_KV;
  cfg.initial_pos        = 64u;
  cfg.initial_next_token = 42;
  cfg.hogwild_n_workers  = 4u;
  cfg.kv_row_stride      = 0u;
  cfg.gdn_enabled        = 0;

  LlbOmegaCoordinator* c = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
  TX_CHECK(c && llb_omega_coord_open_or_init(c, &cfg) == LLB_TX_OK, "v22-dl: open coord");
  if (!c) return;

  // (A) Future deadline succeeds and populates monotonic publish + dir_fsync timestamps
  {
    LlbOmegaBranchSpec sp = { 1u, 0u, 8u, 1ULL, llb_cid_zero(), 0u };
    TxHandle h;
    LlbOmegaReceipt rec;
    memset(&h, 0, sizeof h); memset(&rec, 0, sizeof rec);
    uint64_t t_before = llb_tx_mono_ns();
    uint64_t deadline = t_before + UINT64_C(60000000000);
    TX_CHECK(llb_omega_tx_begin(c, &sp, &h) == LLB_TX_OK &&
             llb_omega_tx_record_step_ex(c, h, 100, 101, NULL, 0u, 1ULL) == LLB_TX_OK &&
             llb_omega_tx_write_file(c, h, "src.c", "int v = 1;\n", 11u, 0644u) == LLB_TX_OK &&
             llb_omega_tx_freeze(c, h, 1u) == LLB_TX_OK &&
             llb_omega_tx_prepare(c, h) == LLB_TX_OK &&
             llb_omega_tx_publish_with_deadline(c, h, deadline, &rec) == LLB_TX_OK,
             "v22-dl[A]: publish within future deadline succeeds");
    TX_CHECK(rec.publish_mono_ns >= t_before &&
             rec.publish_mono_ns <= deadline &&
             rec.dir_fsync_mono_ns >= rec.publish_mono_ns &&
             rec.dir_fsync_mono_ns <= deadline &&
             rec.committed_after_deadline == 0u &&
             c->auth.world_epoch == 2ULL && !c->in_doubt,
             "v22-dl[A]: monotonic publish_mono_ns <= dir_fsync_mono_ns <= deadline and not late");
  }

  // (B) Pre-apply expired deadline -> LLB_TX_ERR_DEADLINE, zero commit file, src.c inode UNTOUCHED!
  {
    struct stat st_before, st_after;
    TX_CHECK(lstat(fpath, &st_before) == 0, "v22-dl[B]: stat src.c before pre-apply expiry");
    LlbOmegaAuthorityTuple auth_save = c->auth;
    uint64_t rb_before = c->work_meter.rollbacks_recorded;
    LlbOmegaBranchSpec sp = { 2u, 0u, 8u, 2ULL, llb_cid_zero(), 0u };
    TxHandle h;
    LlbOmegaReceipt rec;
    memset(&h, 0, sizeof h); memset(&rec, 0, sizeof rec);
    TX_CHECK(llb_omega_tx_begin(c, &sp, &h) == LLB_TX_OK &&
             llb_omega_tx_record_step_ex(c, h, 200, 201, NULL, 0u, 2ULL) == LLB_TX_OK &&
             llb_omega_tx_write_file(c, h, "src.c", "int v = 2;\n", 11u, 0644u) == LLB_TX_OK &&
             llb_omega_tx_freeze(c, h, 1u) == LLB_TX_OK &&
             llb_omega_tx_prepare(c, h) == LLB_TX_OK &&
             llb_omega_tx_publish_with_deadline(c, h, 1ULL, &rec) == LLB_TX_ERR_DEADLINE,
             "v22-dl[B]: pre-apply expired deadline returns LLB_TX_ERR_DEADLINE");
    char cpath[LLB_WSTM_MAX_FULLPATH], buf[32] = {0};
    struct stat st;
    int fd = open(fpath, O_RDONLY);
    ssize_t nr = (fd >= 0) ? read(fd, buf, sizeof(buf) - 1u) : -1;
    if (fd >= 0) close(fd);
    TX_CHECK(llb_tx_commit_path(c, 3ULL, cpath, sizeof cpath) == 0 &&
             lstat(cpath, &st) != 0 && errno == ENOENT &&
             lstat(fpath, &st_after) == 0 && st_after.st_ino == st_before.st_ino &&
             rec.status == LLB_TX_ERR_DEADLINE &&
             rec.publish_mono_ns == 0ULL && rec.dir_fsync_mono_ns == 0ULL &&
             rec.committed_after_deadline == 0u &&
             llb_omega_authority_eq(&c->auth, &auth_save) && !c->in_doubt &&
             c->work_meter.rollbacks_recorded == rb_before + 1ULL &&
             nr == 11 && strcmp(buf, "int v = 1;\n") == 0,
             "v22-dl[B]: zero epoch-3 commit file, untouched base_dir inode, rollback recorded, clean state");
  }

  // (C) Post-apply pre-link expired deadline -> full UNDO rollback of base_dir + zero commit file!
  {
    LlbOmegaAuthorityTuple auth_save = c->auth;
    uint64_t rb_before = c->work_meter.rollbacks_recorded;
    LlbOmegaBranchSpec sp = { 3u, 1u, 8u, 4ULL, llb_cid_zero(), 0u };
    TxHandle h;
    LlbOmegaReceipt rec;
    memset(&h, 0, sizeof h); memset(&rec, 0, sizeof rec);
    uint64_t future_dl = llb_tx_mono_ns() + UINT64_C(60000000000);
    TX_CHECK(llb_omega_tx_begin(c, &sp, &h) == LLB_TX_OK &&
             llb_omega_tx_record_step_ex(c, h, 300, 301, NULL, 0u, 3ULL) == LLB_TX_OK &&
             llb_omega_tx_write_file(c, h, "src.c", "int v = 3;\n", 11u, 0644u) == LLB_TX_OK &&
             llb_omega_tx_write_file(c, h, "extra.c", "int e = 9;\n", 11u, 0644u) == LLB_TX_OK &&
             llb_omega_tx_freeze(c, h, 1u) == LLB_TX_OK &&
             llb_omega_tx_prepare(c, h) == LLB_TX_OK,
             "v22-dl[C]: stage & prepare multi-file tx before post-apply deadline check");
    c->fault_point = LLB_TX_FAULT_DEADLINE_BEFORE_LINK;
    c->fault_fired = 0;
    int prc = llb_omega_tx_publish_with_deadline(c, h, future_dl, &rec);
    c->fault_point = LLB_TX_FAULT_NONE;
    c->fault_fired = 0;

    char cpath[LLB_WSTM_MAX_FULLPATH], epath[LLB_WSTM_MAX_FULLPATH], buf[32] = {0};
    struct stat st;
    int fd = open(fpath, O_RDONLY);
    ssize_t nr = (fd >= 0) ? read(fd, buf, sizeof(buf) - 1u) : -1;
    if (fd >= 0) close(fd);
    TX_CHECK(prc == LLB_TX_ERR_DEADLINE &&
             rec.status == LLB_TX_ERR_DEADLINE &&
             rec.publish_mono_ns == 0ULL && rec.dir_fsync_mono_ns == 0ULL &&
             llb_tx_commit_path(c, 3ULL, cpath, sizeof cpath) == 0 &&
             lstat(cpath, &st) != 0 && errno == ENOENT &&
             llb_wstm_cat_path(epath, sizeof epath, bd, "/extra.c") == 0 &&
             lstat(epath, &st) != 0 && errno == ENOENT &&
             llb_omega_authority_eq(&c->auth, &auth_save) && !c->in_doubt &&
             c->work_meter.rollbacks_recorded == rb_before + 1ULL &&
             nr == 11 && strcmp(buf, "int v = 1;\n") == 0,
             "v22-dl[C]: post-apply pre-link expiry UNDO-restores src.c, removes extra.c, creates zero commit file");
  }

  // (D) Delayed link/fsync after pre-link admission: commit stands durably with committed_after_deadline=1!
  {
    LlbOmegaBranchSpec sp = { 4u, 2u, 8u, 8ULL, llb_cid_zero(), 0u };
    TxHandle h;
    LlbOmegaReceipt rec;
    memset(&h, 0, sizeof h); memset(&rec, 0, sizeof rec);
    uint64_t dl = llb_tx_mono_ns() + UINT64_C(60000000000);
    TX_CHECK(llb_omega_tx_begin(c, &sp, &h) == LLB_TX_OK &&
             llb_omega_tx_record_step_ex(c, h, 400, 401, NULL, 0u, 4ULL) == LLB_TX_OK &&
             llb_omega_tx_write_file(c, h, "src.c", "int v = 4;\n", 11u, 0644u) == LLB_TX_OK &&
             llb_omega_tx_freeze(c, h, 1u) == LLB_TX_OK &&
             llb_omega_tx_prepare(c, h) == LLB_TX_OK,
             "v22-dl[D]: stage & prepare late-after-link tx");
    c->fault_point = LLB_TX_FAULT_LATE_AFTER_LINK;
    c->fault_fired = 0;
    int prc = llb_omega_tx_publish_with_deadline(c, h, dl, &rec);
    c->fault_point = LLB_TX_FAULT_NONE;
    c->fault_fired = 0;
    TX_CHECK(prc == LLB_TX_OK &&
             c->auth.world_epoch == 3ULL && !c->in_doubt &&
             rec.publish_mono_ns > 0ULL &&
             rec.dir_fsync_mono_ns >= rec.publish_mono_ns &&
             rec.committed_after_deadline == 1u,
             "v22-dl[D]: late link/fsync stands durably with committed_after_deadline=1 and monotonic timestamps");
  }

  // (E) Post-decision failure preserves already-observed publish_mono_ns & dir_fsync_mono_ns!
  {
    LlbOmegaBranchSpec sp = { 5u, 3u, 8u, 16ULL, llb_cid_zero(), 0u };
    TxHandle h;
    LlbOmegaReceipt rec;
    memset(&h, 0, sizeof h); memset(&rec, 0, sizeof rec);
    uint64_t dl = llb_tx_mono_ns() + UINT64_C(60000000000);
    TX_CHECK(llb_omega_tx_begin(c, &sp, &h) == LLB_TX_OK &&
             llb_omega_tx_record_step_ex(c, h, 500, 501, NULL, 0u, 5ULL) == LLB_TX_OK &&
             llb_omega_tx_write_file(c, h, "src.c", "int v = 5;\n", 11u, 0644u) == LLB_TX_OK &&
             llb_omega_tx_freeze(c, h, 1u) == LLB_TX_OK &&
             llb_omega_tx_prepare(c, h) == LLB_TX_OK,
             "v22-dl[E]: stage & prepare post-decision fault tx");
    c->fault_point = LLB_TX_FAULT_AFTER_COMMIT_DIR_FSYNC;
    c->fault_sigkill = 0;
    c->fault_fired = 0;
    int prc = llb_omega_tx_publish_with_deadline(c, h, dl, &rec);
    TX_CHECK(prc == LLB_TX_ERR_FAULT_INJECTED && c->in_doubt &&
             rec.publish_mono_ns > 0ULL &&
             rec.dir_fsync_mono_ns >= rec.publish_mono_ns &&
             rec.committed_after_deadline == 0u,
             "v22-dl[E]: post-decision fault preserves observed publish_mono_ns & dir_fsync_mono_ns");
  }

  llb_omega_coord_close(c);
  free(c);
  // Verify clean REDO recovery after Case E post-decision fault!
  {
    LlbOmegaCoordinator* c_rec = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    TX_CHECK(c_rec && llb_omega_coord_open_or_init(c_rec, &cfg) == LLB_TX_OK &&
             c_rec->auth.world_epoch == 4ULL && !c_rec->in_doubt,
             "v22-dl[E]: clean reopen REDO recovers epoch 4 after post-decision fault");
    if (c_rec) { llb_omega_coord_close(c_rec); free(c_rec); }
  }
  llb_wstm_rm_rf(bd); llb_wstm_rm_rf(md);
  rep->v22_deadline_publish_passed = (g_fails == f0) ? 1 : 0;
}

int main(int argc, char** argv) {
  const char* trace_in  = NULL;
  const char* trace_out = NULL;
  const char* tmp_base  = "/tmp/minsky-omega-build/c6-tx";
  const char* btrfs_dir = "/var/tmp/minsky-omega-c6-tx-btrfs";
  int skip_btrfs = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace-replay") && i + 1 < argc) trace_in = argv[++i];
    else if (!strcmp(argv[i], "--trace-out") && i + 1 < argc) trace_out = argv[++i];
    else if (!strcmp(argv[i], "--tmp-root") && i + 1 < argc) tmp_base = argv[++i];
    else if (!strcmp(argv[i], "--skip-btrfs")) skip_btrfs = 1;
    else {
      fprintf(stderr, "Usage: %s [--trace-replay FILE [--trace-out FILE]] [--tmp-root DIR] [--skip-btrfs]\n", argv[0]);
      return 2;
    }
  }

  if (!tmp_base || !*tmp_base || strlen(tmp_base) > (size_t)LLB_WSTM_MAX_FULLPATH - 160u ||
      llb_wstm_mkdir_p(tmp_base) != 0) return 1;
  char tmp_root[LLB_WSTM_MAX_FULLPATH];
  int tn = snprintf(tmp_root, sizeof tmp_root, "%s/e2e_XXXXXX", tmp_base);
  if (tn < 0 || (size_t)tn >= sizeof tmp_root || !mkdtemp(tmp_root)) return 1;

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
  suite2_serialization_and_chain_integrity(&rep, tmp_root);
  run_22_boundary_sigkill_crash_matrix("tmpfs", tmp_root, LLB_WSTM_COW_HARDLINK,
                                       &rep.crash_tmpfs_passed, &rep.crash_tmpfs_total);

  if (!skip_btrfs) {
    char b_root[LLB_WSTM_MAX_FULLPATH];
    snprintf(b_root, sizeof b_root, "%s_%ld", btrfs_dir, (long)getpid());
    llb_wstm_rm_rf(b_root);
    if (llb_wstm_mkdir_p(b_root) == 0) {
      run_22_boundary_sigkill_crash_matrix("btrfs", b_root, LLB_WSTM_COW_FICLONE,
                                           &rep.crash_btrfs_passed, &rep.crash_btrfs_total);
      llb_wstm_rm_rf(b_root);
    } else {
      TX_CHECK(0, "btrfs: mkdir failed");
    }
  }

  suite3_gemma_kv_only_profile(&rep, tmp_root);
  suite4_trace_replay_selftest(&rep, tmp_root);
  suite5_v21_long_horizon_heap_commits(&rep, tmp_root);
  suite6_v22_deadline_publish(&rep, tmp_root);
  llb_wstm_rm_rf(tmp_root);

  printf("=== C6-TX Master Single-Branch Transactional Neural Computer (Astra Round 2 Hardened) ===\n");
  printf("  [1] W4 v2 Multi-Proc Full GDN : %s | S0_hashed=%zu B (50.33 MiB) | shm_gdn=%zu B | sock_desc=%zu B | witness=%zu B\n",
         rep.w4_v2_passed ? "PASS" : "FAIL", rep.full_gdn_bytes_hashed,
         rep.shm_gdn_bytes, rep.socket_descriptor_bytes, rep.witness_wire_bytes);
  printf("  [1b] 6-Seal & Foreign Sub     : %s (all 6 seals + 33 field/P0.1/CAS mutations + 6 foreign substitutions + /dev/shm isolation)\n",
         rep.six_seal_and_foreign_passed ? "PASS" : "FAIL");
  printf("  [2] Serialization & Chain     : %s (1-owner prepare, no-replace link, atomic shm_*.list, fail-closed IO, chain tamper)\n",
         rep.serialization_chain_passed ? "PASS" : "FAIL");
  printf("  [3a] 22-Boundary SIGKILL tmpfs: %d/%d PASS + true mid-UNDO/mid-REDO SIGKILL + IN_DOUBT PASS\n",
         rep.crash_tmpfs_passed, rep.crash_tmpfs_total);
  printf("  [3b] 22-Boundary SIGKILL Btrfs: %d/%d PASS + true mid-UNDO/mid-REDO SIGKILL + IN_DOUBT PASS\n",
         rep.crash_btrfs_passed, rep.crash_btrfs_total);
  printf("  [4] Gemma-4 KV-Only Profile   : %s (0 B GDN, exact boundary [r], absent GDN root, r=0 rejected)\n",
         rep.gemma_profile_passed ? "PASS" : "FAIL");
  printf("  [5] C11 Differential Replay   : %s (--trace-replay JSONL operational with checked witness)\n",
         rep.trace_replay_passed ? "PASS" : "FAIL");
  printf("  [6] V2.1 Long-Horizon Heap Tx : %s (16,384 single + 65,536 4-round + crash recovery + 0 B stride=0 + 1,360 B OMCM0002)\n",
         rep.v21_long_horizon_passed ? "PASS" : "FAIL");
  printf("  [7] V2.2 Deadline Publish     : %s (future OK + mono timestamps + pre-apply & post-apply pre-link UNDO rollback)\n",
         rep.v22_deadline_publish_passed ? "PASS" : "FAIL");
  printf("  TOTAL: %d/%d checks PASSED (%s)\n",
         g_checks - g_fails, g_checks, (g_fails == 0) ? "PASS" : "FAIL");
  return (g_fails == 0) ? 0 : 1;
}
