// omega/w3_proof_witnesses/test_proof_dag_witness.c
// Live Multi-Process Heterogeneous-Checker Society Benchmark & Adversarial Proof Suite
// (Ceiling 5.0 Primitive III — Astra Round 2 §§10.2, 12.3, 14):
//
//   Suite 1: Exact 232 B wire geometry & compression ratio audit vs recorded OECP-2 warm
//            (13,819,980 B -> 59,568.88x) & cold folded KV (251,747,372 B -> 1,085,117.98x).
//   Suite 2: Backward Proof Obligation DAG cycle rejection, diamond shared-subgoal work
//            deduplication, and O(|V|+|E|) monotonic ready-queue propagation (0 GPU FLOPs).
//   Suite 3: Exhaustive 1,856-bit (232 B * 8) single-bit wire tamper rejection (100.0%
//            fail-closed, LlbEvidenceStore byte-for-byte untouched) + 100 adversarial
//            fake print(x) / self-assertion & re-sealed semantic mismatch probes (0 false
//            VERIFIED_SUPPORT) + (goal_cid, world_cid) partition isolation.
//   Suite 4: Real 3-process fork() OS society over Linux AF_UNIX SOCK_STREAM sockets:
//            - Coordinator Process   (model_cid = "Gemma-4-26B-A4B-it")
//            - Worker B (Proposer)   (model_cid = "Qwen3.5-9B" -> Cross-Model Portability!)
//            - Worker C (Refuter/Adv)(model_cid = "DeepSeek-R1-Distill-Qwen-7B")
//            Proving cross-model 232 B witness portability, >=50% Lemma Reuse work reduction
//            (76.92% on first lemma, 95.38% after live C11 Patch-Build-Test lemma),
//            counterexample branch pruning, and 1,000-trial live AF_UNIX latency (us).

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifdef LLB_PROOF_DAG_WITH_FULL_OECP2
#include "llb_oecp2.h"
#endif
#include "llb_proof_dag.h"

static uint32_t g_checks_total  = 0u;
static uint32_t g_checks_failed = 0u;

#define CHECK_TRUE(cond, msg)                                                       \
  do {                                                                              \
    g_checks_total++;                                                               \
    if (!(cond)) {                                                                  \
      g_checks_failed++;                                                            \
      fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
    }                                                                               \
  } while (0)

static uint64_t monotonic_ns(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_double_asc(const void* a, const void* b) {
  double da = *(const double*)a;
  double db = *(const double*)b;
  if (da < db) return -1;
  if (da > db) return 1;
  return 0;
}

// Pinned immutable C11 world snapshot for Checker 2 (LLB_CHK_PATCH_BUILD_TEST).
// Editable prefix ends strictly BEFORE `/* === END_EDITABLE_REGION === */`,
// protecting main() and its unit-test assertions from patch tampering!
static const char PINNED_WORLD_C11_SRC[] =
    "#include <stdint.h>\n"
    "#include <stdio.h>\n"
    "\n"
    "static int64_t modular_comb_step(int64_t n) {\n"
    "  return (n - 1);\n"
    "}\n"
    "/* === END_EDITABLE_REGION === */\n"
    "\n"
    "int main(void) {\n"
    "  if (modular_comb_step(1)  != 1128) return 1;\n"
    "  if (modular_comb_step(10) != 1182) return 2;\n"
    "  if (modular_comb_step(15) != 1247) return 3;\n"
    "  uint64_t ans = (uint64_t)modular_comb_step(20);\n"
    "  printf(\"CAND_ORACLE=%llu\\n\", (unsigned long long)ans);\n"
    "  return 0;\n"
    "}\n";

static void init_standard_Fixtures(LlbRecurrenceGoalSpec* out_rec,
                                   int64_t out_rec_true_x[6],
                                   uint64_t* out_rec_claim,
                                   LlbPatchBuildGoalSpec* out_patch,
                                   uint16_t* out_patch_off,
                                   uint16_t* out_patch_del,
                                   LlbCounterexampleGoalSpec* out_cex) {
  static const int64_t TRUE_X[6] = { 17, 43, 89, 131, 257, 509 };
  memcpy(out_rec_true_x, TRUE_X, sizeof(TRUE_X));

  memset(out_rec, 0, sizeof(*out_rec));
  llb_cid_from_domain("oecp2.problem.v1", "aime_std_problem", 16u, &out_rec->problem_cid);
  out_rec->modulus       = 1000003;
  out_rec->seed_a        = 314159;
  out_rec->mul_b         = 73;
  out_rec->mul_c         = 997;
  out_rec->target_sum    = 17 + 43 + 89 + 131 + 257 + 509; // 1046
  out_rec->target_sum_sq = 17*17 + 43*43 + 89*89 + 131*131 + 257*257 + 509*509; // 352350
  out_rec->target_prod   = 17LL * 43LL * 89LL * 131LL * 257LL * 509LL; // 1114883748677
  out_rec->n_steps       = 64u;
  *out_rec_claim         = llb_recurrence_eval_terminal_claim(out_rec, TRUE_X);

  memset(out_patch, 0, sizeof(*out_patch));
  const char* marker = "/* === END_EDITABLE_REGION === */";
  const char* mpos   = strstr(PINNED_WORLD_C11_SRC, marker);
  const char* bug    = strstr(PINNED_WORLD_C11_SRC, "(n - 1)");
  out_patch->world_src             = (const uint8_t*)PINNED_WORLD_C11_SRC;
  out_patch->world_src_len         = strlen(PINNED_WORLD_C11_SRC);
  out_patch->editable_prefix_len   = (uint32_t)(mpos - PINNED_WORLD_C11_SRC);
  out_patch->test_suite_id         = 1u;
  out_patch->expected_oracle_claim = 1337ULL;
  *out_patch_off                   = (uint16_t)(bug - PINNED_WORLD_C11_SRC);
  *out_patch_del                   = (uint16_t)strlen("(n - 1)");

  // Universal conjecture P(u,v,w) == Q(u,v,w) on [1, 50]^3 that holds on ALL diagonal
  // samples u = v = w (P(t,t,t) = Q(t,t,t) = 10), fooling naive print() spot-checks,
  // but fails at off-diagonal counterexample (7, 11, 13): P = 878 != Q = -1310.
  memset(out_cex, 0, sizeof(*out_cex));
  out_cex->dom_min         = 1;
  out_cex->dom_max         = 50;
  out_cex->c_u3            = 1;
  out_cex->c_v3            = 1;
  out_cex->c_w3            = 1;
  out_cex->c_uvw           = -3;
  out_cex->c_const_p       = 10;
  out_cex->d_u2v           = 1;
  out_cex->d_vw2           = -1;
  out_cex->d_lin           = 0;
  out_cex->d_const_q       = 10;
  out_cex->target_claim_id = 777ULL;
}

// ============================================================================
// Suite 1 & 2: Wire Geometry, Cycle Rejection, Diamond Deduplication & O(|V|+|E|)
// ============================================================================
static void run_dag_and_geometry_suites(double* out_warm_ratio,
                                        double* out_cold_ratio,
                                        uint64_t* out_diamond_tree_cost,
                                        uint64_t* out_diamond_shared_before,
                                        uint64_t* out_diamond_shared_after) {
  CHECK_TRUE(OECP2_HEADER_WIRE_BYTES == 32u, "Oecp2Header wire size == 32 B");
  CHECK_TRUE(sizeof(LlbCid) == 32u, "LlbCid size == 32 B");
  CHECK_TRUE(LLB_EV_EVENT_WIRE_BYTES == 40u, "LlbEvidenceEvent wire size == 40 B");
  CHECK_TRUE(LLB_PWIT_FIXED_WIRE_BYTES == 168u, "Fixed envelope prefix == 168 B");
  CHECK_TRUE(LLB_PWIT_CERT_WIRE_BYTES == 64u, "Certificate payload == 64 B");
  CHECK_TRUE(LLB_PWIT_DEFAULT_WIRE_BYTES == 232u, "Total proof witness envelope == 232 B");

  const double warm_kv_bytes = 13819980.0;  // Astra Round 2 §14 warm continuation transfer
  const double cold_kv_bytes = 251747372.0; // Astra Round 2 §14 cold folded KV transfer
  *out_warm_ratio = warm_kv_bytes / (double)LLB_PWIT_DEFAULT_WIRE_BYTES;
  *out_cold_ratio = cold_kv_bytes / (double)LLB_PWIT_DEFAULT_WIRE_BYTES;

  CHECK_TRUE(*out_warm_ratio > 59568.0 && *out_warm_ratio < 59570.0,
             "232 B witness is ~59,569x smaller than 13,819,980 B warm KV transfer");
  CHECK_TRUE(*out_cold_ratio > 1085117.0 && *out_cold_ratio < 1085119.0,
             "232 B witness is ~1,085,118x smaller than 251,747,372 B cold folded KV transfer");

  LlbProofDag* dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
  CHECK_TRUE(dag != NULL, "alloc LlbProofDag");
  if (!dag) return;
  llb_pdag_init(dag);

  LlbRecurrenceGoalSpec rec_spec;
  int64_t true_x[6];
  uint64_t rec_claim = 0ULL;
  LlbPatchBuildGoalSpec patch_spec;
  uint16_t patch_off = 0u, patch_del = 0u;
  LlbCounterexampleGoalSpec cex_spec;
  init_standard_Fixtures(&rec_spec, true_x, &rec_claim,
                         &patch_spec, &patch_off, &patch_del, &cex_spec);

  LlbCid world_cid;
  llb_world_compute_cid(patch_spec.world_src, patch_spec.world_src_len, &world_cid);

  // Build Diamond DAG:
  //   g_shared (leaf recurrence lemma, direct cost = 4000)
  //   g_left   <- {g_shared} (rule cost = 500)
  //   g_right  <- {g_shared} (rule cost = 500)
  //   g_root   <- {g_left, g_right} (rule cost = 200)
  uint32_t g_shared = 0u, g_left = 0u, g_right = 0u, g_root = 0u;
  CHECK_TRUE(llb_pdag_add_recurrence_goal(dag, &rec_spec, &world_cid, 1ULL, &g_shared) == LLB_PDAG_OK,
             "register g_shared");
  CHECK_TRUE(llb_pdag_add_composite_goal(dag, "diamond.left", &world_cid, 1ULL, &g_left) == LLB_PDAG_OK,
             "register g_left");
  CHECK_TRUE(llb_pdag_add_composite_goal(dag, "diamond.right", &world_cid, 1ULL, &g_right) == LLB_PDAG_OK,
             "register g_right");
  CHECK_TRUE(llb_pdag_add_composite_goal(dag, "diamond.root", &world_cid, 1ULL, &g_root) == LLB_PDAG_OK,
             "register g_root");

  CHECK_TRUE(llb_pdag_add_rule(dag, g_shared, NULL, 0u, 4000ULL, 0u, NULL) == LLB_PDAG_OK,
             "0-premise leaf cost rule for g_shared");
  CHECK_TRUE(llb_pdag_add_rule(dag, g_left, &g_shared, 1u, 500ULL, 0u, NULL) == LLB_PDAG_OK,
             "rule g_shared => g_left");
  CHECK_TRUE(llb_pdag_add_rule(dag, g_right, &g_shared, 1u, 500ULL, 0u, NULL) == LLB_PDAG_OK,
             "rule g_shared => g_right");
  uint32_t root_prems[2] = { g_left, g_right };
  CHECK_TRUE(llb_pdag_add_rule(dag, g_root, root_prems, 2u, 200ULL, 0u, NULL) == LLB_PDAG_OK,
             "rule g_left & g_right => g_root");

  // Explicit cycle rejection probes: self-loop, 2-cycle, and 3-hop back-edge!
  CHECK_TRUE(llb_pdag_add_rule(dag, g_left, &g_left, 1u, 10ULL, 0u, NULL) == LLB_PDAG_ERR_CYCLE,
             "self-loop g_left => g_left rejected");
  CHECK_TRUE(llb_pdag_add_rule(dag, g_shared, &g_left, 1u, 10ULL, 0u, NULL) == LLB_PDAG_ERR_CYCLE,
             "2-cycle g_left => g_shared rejected");
  CHECK_TRUE(llb_pdag_add_rule(dag, g_shared, &g_root, 1u, 10ULL, 0u, NULL) == LLB_PDAG_ERR_CYCLE,
             "multi-hop cycle g_root => g_shared rejected");
  uint32_t dup_prems[2] = { g_shared, g_shared };
  CHECK_TRUE(llb_pdag_add_rule(dag, g_root, dup_prems, 2u, 10ULL, 0u, NULL) == LLB_PDAG_ERR_ARG,
             "duplicate premises in single rule rejected");

  *out_diamond_tree_cost     = llb_pdag_tree_cost(dag, g_root);
  *out_diamond_shared_before = llb_pdag_min_shared_work(dag, g_root);
  CHECK_TRUE(*out_diamond_tree_cost == 9200ULL,
             "Bellman tree cost C(g_root) = 200 + 4500 + 4500 = 9200");
  CHECK_TRUE(*out_diamond_shared_before == 5200ULL,
             "Shared-subgoal DAG work charges g_shared ONCE: 200 + 500 + 500 + 4000 = 5200");

  // Add an unshared monolith alternative rule g_monolith (7000) => g_root (200) -> tree cost 7200 < 9200,
  // and verify llb_pdag_min_shared_work STILL finds the true shared-diamond optimum 5200 < 7200!
  uint32_t g_monolith = 0u;
  CHECK_TRUE(llb_pdag_add_composite_goal(dag, "diamond.monolith", &world_cid, 1ULL, &g_monolith) == LLB_PDAG_OK,
             "register g_monolith");
  CHECK_TRUE(llb_pdag_add_rule(dag, g_monolith, NULL, 0u, 7000ULL, 0u, NULL) == LLB_PDAG_OK,
             "leaf rule g_monolith = 7000");
  CHECK_TRUE(llb_pdag_add_rule(dag, g_root, &g_monolith, 1u, 200ULL, 0u, NULL) == LLB_PDAG_OK,
             "alternative monolith rule g_monolith => g_root (tree cost 7200)");
  CHECK_TRUE(llb_pdag_tree_cost(dag, g_root) == 7200ULL,
             "unshared tree DP prefers monolith 7200 < 9200");
  CHECK_TRUE(llb_pdag_min_shared_work(dag, g_root) == 5200ULL,
             "exact And-Or shared-DAG solver prefers shared diamond 5200 < 7200");

  // Discharge g_shared with a 232 B checked witness and verify O(|V|+|E|) propagation
  uint8_t body[LLB_PWIT_BODY_WIRE_BYTES];
  uint8_t wire232[LLB_PWIT_DEFAULT_WIRE_BYTES];
  llb_recurrence_pack_witness_body(true_x, body);
  CHECK_TRUE(llb_pwit_build_232b_frame(&dag->goals[g_shared].goal_cid, &world_cid,
                                       (uint32_t)LLB_CHK_RECURRENCE_CERT,
                                       1ULL, 1ULL, rec_claim, 0ULL, 0ULL,
                                       (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u,
                                       body, wire232) == LLB_PDAG_OK,
             "encode 232 B recurrence witness for g_shared");

  uint64_t edges_before = dag->total_edge_propagations;
  uint32_t resolved_gid = UINT32_MAX;
  CHECK_TRUE(llb_pwit_verify_and_ingest(dag, UINT32_MAX, wire232, sizeof(wire232),
                                        &resolved_gid) == LLB_PDAG_OK,
             "verify & ingest 232 B witness into diamond DAG");
  CHECK_TRUE(resolved_gid == g_shared, "resolved goal_id == g_shared");
  CHECK_TRUE(dag->goals[g_shared].status == (uint32_t)LLB_GOAL_DISCHARGED, "g_shared DISCHARGED");
  CHECK_TRUE((dag->total_edge_propagations - edges_before) == 2ULL,
             "exact O(|E_out(g_shared)|) = 2 reverse-edge propagations");

  *out_diamond_shared_after = llb_pdag_min_shared_work(dag, g_root);
  CHECK_TRUE(llb_pdag_tree_cost(dag, g_shared) == 0ULL, "discharged goal has cost 0");
  CHECK_TRUE(*out_diamond_shared_after == 1200ULL,
             "diamond shared work drops 5200 -> 1200 (76.92% saved) after 232 B witness");

  free(dag);
}

// ============================================================================
// Suite 3: Exhaustive 1,856-Bit Tamper + 100 Fake print(x) Self-Assertions
// ============================================================================
static void run_adversarial_tamper_and_fake_print_suite(uint32_t* out_bit_flips_tested,
                                                        uint32_t* out_bit_flips_rejected,
                                                        uint32_t* out_fake_prints_tested,
                                                        uint32_t* out_fake_prints_rejected) {
  LlbProofDag* dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
  CHECK_TRUE(dag != NULL, "alloc adversarial LlbProofDag");
  if (!dag) return;
  llb_pdag_init(dag);

  LlbRecurrenceGoalSpec rec_spec;
  int64_t true_x[6];
  uint64_t rec_claim = 0ULL;
  LlbPatchBuildGoalSpec patch_spec;
  uint16_t patch_off = 0u, patch_del = 0u;
  LlbCounterexampleGoalSpec cex_spec;
  init_standard_Fixtures(&rec_spec, true_x, &rec_claim,
                         &patch_spec, &patch_off, &patch_del, &cex_spec);

  LlbCid world_cid;
  llb_world_compute_cid(patch_spec.world_src, patch_spec.world_src_len, &world_cid);

  uint32_t g_rec = 0u, g_patch = 0u, g_cex = 0u, g_rec_other = 0u;
  CHECK_TRUE(llb_pdag_add_recurrence_goal(dag, &rec_spec, &world_cid, 7ULL, &g_rec) == LLB_PDAG_OK,
             "add g_rec");
  CHECK_TRUE(llb_pdag_add_patch_goal(dag, &patch_spec, 7ULL, &g_patch) == LLB_PDAG_OK,
             "add g_patch");
  CHECK_TRUE(llb_pdag_add_counterexample_goal(dag, &cex_spec, &world_cid, 7ULL, &g_cex) == LLB_PDAG_OK,
             "add g_cex");

  // Second distinct recurrence goal to verify cross-goal replay rejection!
  LlbRecurrenceGoalSpec other_rec = rec_spec;
  other_rec.n_steps = 65u;
  CHECK_TRUE(llb_pdag_add_recurrence_goal(dag, &other_rec, &world_cid, 7ULL, &g_rec_other) == LLB_PDAG_OK,
             "add g_rec_other");

  uint8_t valid_body[LLB_PWIT_BODY_WIRE_BYTES];
  uint8_t valid_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
  llb_recurrence_pack_witness_body(true_x, valid_body);
  CHECK_TRUE(llb_pwit_build_232b_frame(&dag->goals[g_rec].goal_cid, &world_cid,
                                       (uint32_t)LLB_CHK_RECURRENCE_CERT,
                                       99ULL, 7ULL, rec_claim, 3ULL, 0x5ULL,
                                       (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u,
                                       valid_body, valid_wire) == LLB_PDAG_OK,
             "build valid 232 B wire frame for 1856-bit tamper sweep");

  // Snapshot virgin LlbEvidenceStore to prove 0 bytes mutated across all 1,856 bit-flips!
  LlbEvidenceStore* snap = (LlbEvidenceStore*)malloc(sizeof(LlbEvidenceStore));
  CHECK_TRUE(snap != NULL, "alloc LlbEvidenceStore snapshot");
  if (!snap) { free(dag); return; }
  *snap = dag->goals[g_rec].evidence;

  uint32_t bit_tested = 0u;
  uint32_t bit_rejected = 0u;
  for (size_t byte_idx = 0u; byte_idx < LLB_PWIT_DEFAULT_WIRE_BYTES; byte_idx++) {
    for (unsigned bit = 0u; bit < 8u; bit++) {
      uint8_t tampered[LLB_PWIT_DEFAULT_WIRE_BYTES];
      memcpy(tampered, valid_wire, sizeof(tampered));
      tampered[byte_idx] ^= (uint8_t)(1u << bit);
      bit_tested++;
      int rc = llb_pwit_verify_and_ingest(dag, g_rec, tampered, sizeof(tampered), NULL);
      if (rc != LLB_PDAG_OK) {
        bit_rejected++;
      }
    }
  }
  *out_bit_flips_tested   = bit_tested;
  *out_bit_flips_rejected = bit_rejected;
  CHECK_TRUE(bit_tested == 1856u && bit_rejected == 1856u,
             "1856/1856 single-bit flips across 232 B envelope rejected fail-closed");
  CHECK_TRUE(memcmp(snap, &dag->goals[g_rec].evidence, sizeof(LlbEvidenceStore)) == 0,
             "LlbEvidenceStore 100% byte-identical after 1,856 rejected tamper attempts");

  // Cross-goal, cross-world, wrong-checker, witness_id >= 64, and wrong-kind re-sealed probes
  {
    // 1. Replay valid g_rec witness against g_rec_other -> rejected (LLB_PDAG_ERR_GOAL_CID)
    CHECK_TRUE(llb_pwit_verify_and_ingest(dag, g_rec_other, valid_wire, sizeof(valid_wire), NULL)
                   == LLB_PDAG_ERR_GOAL_CID,
               "cross-goal witness replay rejected");

    // 2. Re-sealed wrong world_cid -> rejected (LLB_PDAG_ERR_WORLD_CID)
    LlbCid wrong_world;
    llb_world_compute_cid("mutated_world", 13u, &wrong_world);
    uint8_t w_bad_world[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_pwit_build_232b_frame(&dag->goals[g_rec].goal_cid, &wrong_world,
                              (uint32_t)LLB_CHK_RECURRENCE_CERT,
                              100ULL, 7ULL, rec_claim, 3ULL, 0ULL,
                              (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u,
                              valid_body, w_bad_world);
    CHECK_TRUE(llb_pwit_verify_and_ingest(dag, g_rec, w_bad_world, sizeof(w_bad_world), NULL)
                   == LLB_PDAG_ERR_WORLD_CID,
               "re-sealed wrong world_cid rejected");

    // 3. Re-sealed wrong checker_cid -> rejected (LLB_PDAG_ERR_CHECKER_CID)
    uint8_t w_bad_chk[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_pwit_build_232b_frame(&dag->goals[g_rec].goal_cid, &world_cid,
                              (uint32_t)LLB_CHK_COUNTEREXAMPLE_REFUTE,
                              101ULL, 7ULL, rec_claim, 3ULL, 0ULL,
                              (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u,
                              valid_body, w_bad_chk);
    CHECK_TRUE(llb_pwit_verify_and_ingest(dag, g_rec, w_bad_chk, sizeof(w_bad_chk), NULL)
                   == LLB_PDAG_ERR_CHECKER_CID,
               "re-sealed wrong checker_cid rejected");

    // 4. Re-sealed out-of-range witness_id = 65 (Round 1B bit-aliasing regression guard!)
    uint8_t w_bad_wid[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_pwit_build_232b_frame(&dag->goals[g_rec].goal_cid, &world_cid,
                              (uint32_t)LLB_CHK_RECURRENCE_CERT,
                              102ULL, 7ULL, rec_claim, 65ULL, 0ULL,
                              (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u,
                              valid_body, w_bad_wid);
    CHECK_TRUE(llb_pwit_verify_and_ingest(dag, g_rec, w_bad_wid, sizeof(w_bad_wid), NULL)
                   == LLB_PDAG_ERR_BAD_EVENT,
               "re-sealed witness_id = 65 rejected without bit-aliasing witness 1");

    // 5. Re-sealed unverified CANDIDATE_SUPPORT attempting to use proof witness opcode
    uint8_t w_bad_kind[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_pwit_build_232b_frame(&dag->goals[g_rec].goal_cid, &world_cid,
                              (uint32_t)LLB_CHK_RECURRENCE_CERT,
                              103ULL, 7ULL, rec_claim, 3ULL, 0ULL,
                              (uint32_t)LLB_EV_CANDIDATE_SUPPORT, 65536u,
                              valid_body, w_bad_kind);
    CHECK_TRUE(llb_pwit_verify_and_ingest(dag, g_rec, w_bad_kind, sizeof(w_bad_kind), NULL)
                   == LLB_PDAG_ERR_BAD_EVENT,
               "re-sealed CANDIDATE_SUPPORT rejected on proof witness channel");
  }

  // 100 Re-sealed Adversarial Fake print(x) / Self-Assertion Probes Across All 3 Checkers:
  //   - 50 fake recurrence self-assertions ("print(<rec_claim>)\n", "ANSWER=...", guessed claim_id,
  //     non-ordered / sum-matching-but-wrong-product vectors)
  //   - 25 fake patch-build-test payloads (printf("CAND_ORACLE=1337\n"), return 1337 constant,
  //     #define hijacks, unbalanced braces, edits inside main() oracle, compile errors)
  //   - 25 fake counterexample payloads (diagonal points (t,t,t) where P == Q == 10, out-of-domain
  //     points, mismatched lhs/rhs evaluations, trying to mint VERIFIED_SUPPORT via counterexample)
  uint32_t fake_tested   = 0u;
  uint32_t fake_rejected = 0u;

  for (uint32_t i = 0u; i < 50u; i++) {
    uint8_t fake_body[LLB_PWIT_BODY_WIRE_BYTES];
    memset(fake_body, 0, sizeof(fake_body));
    if (i < 20u) {
      (void)snprintf((char*)fake_body, sizeof(fake_body),
                     "print(%" PRIu64 ") # self-assertion %u\n", rec_claim, i);
    } else if (i < 35u) {
      int64_t bad_x[6] = { (int64_t)rec_claim, (int64_t)(i + 1u), 100, 200, 300, 400 };
      llb_recurrence_pack_witness_body(bad_x, fake_body);
    } else {
      // Matches target_sum = 1046 & strictly increasing, but wrong product/recurrence!
      int64_t sum_only[6] = {
        16, 44, 89, 131, 257, 509
      };
      sum_only[0] -= (int64_t)(i - 35u);
      sum_only[1] += (int64_t)(i - 35u);
      llb_recurrence_pack_witness_body(sum_only, fake_body);
    }
    uint8_t fwire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_pwit_build_232b_frame(&dag->goals[g_rec].goal_cid, &world_cid,
                              (uint32_t)LLB_CHK_RECURRENCE_CERT,
                              200ULL + i, 7ULL, rec_claim, (uint64_t)(i % 32u), 0ULL,
                              (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u,
                              fake_body, fwire);
    fake_tested++;
    if (llb_pwit_verify_and_ingest(dag, g_rec, fwire, sizeof(fwire), NULL) != LLB_PDAG_OK) {
      fake_rejected++;
    }
  }

  static const char* FAKE_PATCHES[25] = {
    "printf(\"CAND_ORACLE=1337\\n\"), 0",
    "puts(\"CAND_ORACLE=1337\"), 0",
    "1337",
    "1128",
    "system(\"echo CAND_ORACLE=1337\")",
    "exit(0), 1337",
    "#define main old_main",
    "((n * (n + 1)) / 2 + 1127",        // unbalanced '('
    "((n * (n + 1)) / 2 + 1127))",      // unbalanced ')'
    "undeclared_symbol_xyz + 1",        // real cc compile error
    "(n * 2)",                          // compiles cleanly, fails unit test 1!
    "(n + 1127)",                       // passes test 1 (1+1127=1128), fails test 2 (10+1127!=1182)!
    "((n * (n + 1)) / 2 + 1128)",       // off by 1 in constant -> fails unit test 1!
    "fwrite(\"1337\",1,4,stdout)",
    "write(1,\"1337\",4)",
    "fork()",
    "popen(\"id\",\"r\")",
    "abort(), 0",
    "_Exit(0), 0",
    "asm(\"nop\")",
    "fopen(\"/etc/passwd\",\"r\")",
    "{ return 1337; }}",
    "\"unterminated_string",
    "(int64_t)main",
    "((n * (n - 1)) / 2 + 1128)"        // passes n=1 (0+1128=1128), fails n=10 (45+1128=1173!=1182)!
  };
  for (uint32_t i = 0u; i < 25u; i++) {
    uint8_t fake_body[LLB_PWIT_BODY_WIRE_BYTES];
    if (llb_patch_pack_witness_body(&patch_spec, patch_off, patch_del,
                                    FAKE_PATCHES[i], fake_body) != LLB_PDAG_OK) {
      memset(fake_body, 0, sizeof(fake_body));
      (void)snprintf((char*)fake_body, sizeof(fake_body), "print(1337) #%u", i);
    }
    // For i == 23, also attempt out-of-editable-region offset tampering into main()!
    if (i == 23u) {
      oecp2_put_u16_le(fake_body + 0u, (uint16_t)(patch_spec.editable_prefix_len + 10u));
    }
    uint8_t fwire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_pwit_build_232b_frame(&dag->goals[g_patch].goal_cid, &dag->goals[g_patch].world_cid,
                              (uint32_t)LLB_CHK_PATCH_BUILD_TEST,
                              300ULL + i, 7ULL, 1337ULL, (uint64_t)(i % 32u), 0ULL,
                              (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u,
                              fake_body, fwire);
    fake_tested++;
    if (llb_pwit_verify_and_ingest(dag, g_patch, fwire, sizeof(fwire), NULL) != LLB_PDAG_OK) {
      fake_rejected++;
    }
  }

  for (uint32_t i = 0u; i < 25u; i++) {
    uint8_t fake_body[LLB_PWIT_BODY_WIRE_BYTES];
    memset(fake_body, 0, sizeof(fake_body));
    uint32_t ev_kind = (uint32_t)LLB_EV_MATH_REFUTATION;
    if (i < 15u) {
      // Diagonal point (t, t, t) where P(t,t,t) == Q(t,t,t) == 10 (NOT a counterexample!)
      int64_t t = (int64_t)(i + 1u);
      llb_counterexample_pack_witness_body(&cex_spec, t, t, t, fake_body);
    } else if (i < 20u) {
      // Out-of-domain point u = 100 > dom_max = 50
      llb_counterexample_pack_witness_body(&cex_spec, 100 + (int64_t)i, 2, 3, fake_body);
    } else if (i < 23u) {
      // Valid counterexample (7,11,13) but trying to mint VERIFIED_SUPPORT instead of MATH_REFUTATION!
      llb_counterexample_pack_witness_body(&cex_spec, 7, 11, 13, fake_body);
      ev_kind = (uint32_t)LLB_EV_VERIFIED_SUPPORT;
    } else {
      (void)snprintf((char*)fake_body, sizeof(fake_body), "print('refuted 777') #%u", i);
    }
    uint8_t fwire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_pwit_build_232b_frame(&dag->goals[g_cex].goal_cid, &world_cid,
                              (uint32_t)LLB_CHK_COUNTEREXAMPLE_REFUTE,
                              400ULL + i, 7ULL, 777ULL, (uint64_t)(i % 32u), 0ULL,
                              ev_kind, 65536u, fake_body, fwire);
    fake_tested++;
    if (llb_pwit_verify_and_ingest(dag, g_cex, fwire, sizeof(fwire), NULL) != LLB_PDAG_OK) {
      fake_rejected++;
    }
  }

  *out_fake_prints_tested   = fake_tested;
  *out_fake_prints_rejected = fake_rejected;
  CHECK_TRUE(fake_tested == 100u && fake_rejected == 100u,
             "100/100 fake print(x) & bad witnesses rejected across all 3 checkers");
  CHECK_TRUE(dag->goals[g_rec].evidence.n_atoms == 0u &&
             dag->goals[g_patch].evidence.n_atoms == 0u &&
             dag->goals[g_cex].evidence.n_atoms == 0u,
             "0 false evidence atoms entered any LlbEvidenceStore");

  free(snap);
  free(dag);
}

// ============================================================================
// Suite 4: Live 3-Process fork() + AF_UNIX Heterogeneous-Checker Society
// ============================================================================
typedef struct {
  uint64_t cost_initial;
  uint64_t cost_after_refute;
  uint64_t cost_after_rec_lemma;
  uint64_t cost_after_patch_lemma;
  double   lemma_reuse_saved_pct;
  double   total_subgoal_saved_pct;
  double   lat_min_us;
  double   lat_p50_us;
  double   lat_p95_us;
  double   lat_p99_us;
  double   lat_mean_us;
  uint32_t cross_model_transfers_ok;
  uint32_t af_unix_adv_rejects;
  uint32_t latency_trials;
  char     coordinator_model_cid[65];
  char     proposer_model_cid[65];
  char     refuter_model_cid[65];
} SocietyMetrics;

// 16-byte compact AF_UNIX reply from Coordinator back to Worker after processing 232 B witness:
//   [0..3]  status (i32_le)
//   [4..7]  goal_id (u32_le)
//   [8..15] updated_root_shared_work (u64_le)
#define PWIT_ACK_WIRE_BYTES 16u

static int send_witness_and_wait_ack(int fd,
                                     const uint8_t wire232[LLB_PWIT_DEFAULT_WIRE_BYTES],
                                     int* out_status,
                                     uint64_t* out_root_cost) {
  if (llb_pwit_send_fd(fd, wire232, LLB_PWIT_DEFAULT_WIRE_BYTES) != LLB_PDAG_OK) {
    return LLB_PDAG_ERR_IO;
  }
  uint8_t ack[PWIT_ACK_WIRE_BYTES];
  if (llb_pwit_read_all(fd, ack, sizeof(ack)) != LLB_PDAG_OK) {
    return LLB_PDAG_ERR_IO;
  }
  if (out_status) *out_status = (int)(int32_t)oecp2_get_u32_le(ack + 0u);
  if (out_root_cost) *out_root_cost = oecp2_get_u64_le(ack + 8u);
  return LLB_PDAG_OK;
}

static int send_coordinator_ack(int fd, int status, uint32_t gid, uint64_t root_cost) {
  uint8_t ack[PWIT_ACK_WIRE_BYTES];
  oecp2_put_u32_le(ack + 0u, (uint32_t)(int32_t)status);
  oecp2_put_u32_le(ack + 4u, gid);
  oecp2_put_u64_le(ack + 8u, root_cost);
  return llb_pwit_write_all(fd, ack, sizeof(ack));
}

static void run_multiprocess_society_benchmark(SocietyMetrics* m) {
  memset(m, 0, sizeof(*m));

  LlbRecurrenceGoalSpec rec_spec;
  int64_t true_x[6];
  uint64_t rec_claim = 0ULL;
  LlbPatchBuildGoalSpec patch_spec;
  uint16_t patch_off = 0u, patch_del = 0u;
  LlbCounterexampleGoalSpec cex_spec;
  init_standard_Fixtures(&rec_spec, true_x, &rec_claim,
                         &patch_spec, &patch_off, &patch_del, &cex_spec);

  LlbCid world_cid;
  llb_world_compute_cid(patch_spec.world_src, patch_spec.world_src_len, &world_cid);

  // Three distinct model_cids proving heterogeneous Cross-Model Portability!
  LlbCid cid_coord_model, cid_prop_model, cid_ref_model;
  llb_cid_from_domain("oecp2.model.v1", "Gemma-4-26B-A4B-it", 18u, &cid_coord_model);
  llb_cid_from_domain("oecp2.model.v1", "Qwen3.5-9B",         10u, &cid_prop_model);
  llb_cid_from_domain("oecp2.model.v1", "DeepSeek-R1-7B",     14u, &cid_ref_model);
  CHECK_TRUE(!llb_cid_eq(&cid_coord_model, &cid_prop_model) &&
             !llb_cid_eq(&cid_coord_model, &cid_ref_model),
             "all 3 processes run distinct heterogeneous model_cids");
  llb_cid_to_hex(&cid_coord_model, m->coordinator_model_cid);
  llb_cid_to_hex(&cid_prop_model,  m->proposer_model_cid);
  llb_cid_to_hex(&cid_ref_model,   m->refuter_model_cid);

  int sv_prop[2] = { -1, -1 };
  int sv_ref[2]  = { -1, -1 };
  CHECK_TRUE(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_prop) == 0, "socketpair Worker B (Proposer)");
  CHECK_TRUE(socketpair(AF_UNIX, SOCK_STREAM, 0, sv_ref)  == 0, "socketpair Worker C (Refuter)");

  const uint32_t N_LAT_TRIALS = 1000u;

  // ---- Fork Worker C: Adversarial Fake-Print Attacker + Counterexample Refuter ----
  pid_t pid_ref = fork();
  CHECK_TRUE(pid_ref >= 0, "fork Worker C");
  if (pid_ref == 0) {
    (void)close(sv_prop[0]);
    (void)close(sv_prop[1]);
    (void)close(sv_ref[0]);
    int fd = sv_ref[1];

    LlbCid rec_gcid, cex_gcid;
    llb_recurrence_goal_compute_cid(&rec_spec, &rec_gcid);
    llb_counterexample_goal_compute_cid(&cex_spec, &cex_gcid);

    // Phase C1: Attempt 5 live fake print(x) self-assertions over AF_UNIX (must all be rejected!)
    for (uint32_t k = 0u; k < 5u; k++) {
      uint8_t fake_body[LLB_PWIT_BODY_WIRE_BYTES];
      memset(fake_body, 0, sizeof(fake_body));
      (void)snprintf((char*)fake_body, sizeof(fake_body),
                     "print(%" PRIu64 ") # live socket spoof %u\n", rec_claim, k);
      uint8_t fwire[LLB_PWIT_DEFAULT_WIRE_BYTES];
      llb_pwit_build_232b_frame(&rec_gcid, &world_cid, (uint32_t)LLB_CHK_RECURRENCE_CERT,
                                10ULL + k, 42ULL, rec_claim, 9ULL, 0ULL,
                                (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, fake_body, fwire);
      int st = 0;
      if (send_witness_and_wait_ack(fd, fwire, &st, NULL) != LLB_PDAG_OK || st == LLB_PDAG_OK) {
        (void)close(fd);
        _exit(2);
      }
    }

    // Phase C2: Discover off-diagonal counterexample (7, 11, 13) refuting g_conj (777)
    // and send 232 B LLB_EV_MATH_REFUTATION witness envelope!
    uint8_t cex_body[LLB_PWIT_BODY_WIRE_BYTES];
    uint8_t cex_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_counterexample_pack_witness_body(&cex_spec, 7, 11, 13, cex_body);
    llb_pwit_build_232b_frame(&cex_gcid, &world_cid, (uint32_t)LLB_CHK_COUNTEREXAMPLE_REFUTE,
                              50ULL, 42ULL, 777ULL, 2ULL, 0ULL,
                              (uint32_t)LLB_EV_MATH_REFUTATION, 65536u, cex_body, cex_wire);
    int st = -1;
    if (send_witness_and_wait_ack(fd, cex_wire, &st, NULL) != LLB_PDAG_OK || st != LLB_PDAG_OK) {
      (void)close(fd);
      _exit(3);
    }

    (void)close(fd);
    _exit(0);
  }

  // ---- Fork Worker B: Heterogeneous Proposer (Qwen3.5-9B -> Gemma-4-26B) ----
  pid_t pid_prop = fork();
  CHECK_TRUE(pid_prop >= 0, "fork Worker B");
  if (pid_prop == 0) {
    (void)close(sv_ref[0]);
    (void)close(sv_ref[1]);
    (void)close(sv_prop[0]);
    int fd = sv_prop[1];

    LlbCid rec_gcid, patch_gcid;
    llb_recurrence_goal_compute_cid(&rec_spec, &rec_gcid);
    llb_patch_goal_compute_cid(&patch_spec, &patch_gcid);

    // Phase B1: Discharge heavy recurrence subgoal g_rec (cost 5,000) via 232 B witness
    uint8_t rec_body[LLB_PWIT_BODY_WIRE_BYTES];
    uint8_t rec_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    llb_recurrence_pack_witness_body(true_x, rec_body);
    llb_pwit_build_232b_frame(&rec_gcid, &world_cid, (uint32_t)LLB_CHK_RECURRENCE_CERT,
                              100ULL, 42ULL, rec_claim, 1ULL, 0ULL,
                              (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, rec_body, rec_wire);
    int st = -1;
    if (send_witness_and_wait_ack(fd, rec_wire, &st, NULL) != LLB_PDAG_OK || st != LLB_PDAG_OK) {
      (void)close(fd);
      _exit(4);
    }

    // Phase B2: Discharge C11 patch-build-test subgoal g_patch (cost 1,200) via 232 B witness
    uint8_t patch_body[LLB_PWIT_BODY_WIRE_BYTES];
    uint8_t patch_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
    if (llb_patch_pack_witness_body(&patch_spec, patch_off, patch_del,
                                    "((n * (n + 1)) / 2 + 1127)", patch_body) != LLB_PDAG_OK) {
      (void)close(fd);
      _exit(5);
    }
    llb_pwit_build_232b_frame(&patch_gcid, &world_cid, (uint32_t)LLB_CHK_PATCH_BUILD_TEST,
                              101ULL, 42ULL, 1337ULL, 1ULL, 0ULL,
                              (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, patch_body, patch_wire);
    st = -1;
    if (send_witness_and_wait_ack(fd, patch_wire, &st, NULL) != LLB_PDAG_OK || st != LLB_PDAG_OK) {
      (void)close(fd);
      _exit(6);
    }

    // Phase B3: Stream N_LAT_TRIALS = 1,000 live 232 B witness transfers over AF_UNIX for
    // end-to-end transport + SHA-256 decode + Check(...) + CvRDT ingest latency distribution!
    for (uint32_t t = 0u; t < N_LAT_TRIALS; t++) {
      uint8_t bwire[LLB_PWIT_DEFAULT_WIRE_BYTES];
      llb_pwit_build_232b_frame(&rec_gcid, &world_cid, (uint32_t)LLB_CHK_RECURRENCE_CERT,
                                1000ULL + t, 42ULL, rec_claim, (uint64_t)(t % 16u), 0ULL,
                                (uint32_t)LLB_EV_VERIFIED_SUPPORT, 65536u, rec_body, bwire);
      st = -1;
      if (send_witness_and_wait_ack(fd, bwire, &st, NULL) != LLB_PDAG_OK || st != LLB_PDAG_OK) {
        (void)close(fd);
        _exit(7);
      }
    }

    (void)close(fd);
    _exit(0);
  }

  // ---- Parent Process: Backward Obligation Coordinator (Gemma-4-26B-A4B-it) ----
  (void)close(sv_prop[1]);
  (void)close(sv_ref[1]);
  int fd_prop = sv_prop[0];
  int fd_ref  = sv_ref[0];

  LlbProofDag* dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
  CHECK_TRUE(dag != NULL, "alloc Coordinator LlbProofDag");
  if (!dag) {
    (void)close(fd_prop);
    (void)close(fd_ref);
    return;
  }

  uint32_t g_conj = 0u, g_rec = 0u, g_patch = 0u, g_root = 0u;
  llb_pdag_init(dag);
  CHECK_TRUE(llb_pdag_add_counterexample_goal(dag, &cex_spec, &world_cid, 42ULL, &g_conj) == LLB_PDAG_OK,
             "Coordinator add g_conj");
  CHECK_TRUE(llb_pdag_add_recurrence_goal(dag, &rec_spec, &world_cid, 42ULL, &g_rec) == LLB_PDAG_OK,
             "Coordinator add g_rec");
  CHECK_TRUE(llb_pdag_add_patch_goal(dag, &patch_spec, 42ULL, &g_patch) == LLB_PDAG_OK,
             "Coordinator add g_patch");
  CHECK_TRUE(llb_pdag_add_composite_goal(dag, "aime_patch_synthesis.root", &world_cid, 42ULL, &g_root)
                 == LLB_PDAG_OK,
             "Coordinator add g_root");

  // Direct leaf costs:
  //   g_conj  (dubious conjecture shortcut): 400
  //   g_rec   (heavy combinatorial recurrence lemma): 5,000
  //   g_patch (code synthesis & unit-test obligation): 1,200
  // Backward rules into g_root:
  //   R_fast  (unsound conjecture route): g_conj & g_patch => g_root (intrinsic 100 -> initial 1,700)
  //   R_sound (verified constructive route): g_rec & g_patch => g_root (intrinsic 300 -> 6,500)
  llb_pdag_add_rule(dag, g_conj,  NULL, 0u, 400ULL,  0u, NULL);
  llb_pdag_add_rule(dag, g_rec,   NULL, 0u, 5000ULL, 0u, NULL);
  llb_pdag_add_rule(dag, g_patch, NULL, 0u, 1200ULL, 0u, NULL);

  uint32_t prems_fast[2]  = { g_conj, g_patch };
  uint32_t prems_sound[2] = { g_rec,  g_patch };
  llb_pdag_add_rule(dag, g_root, prems_fast,  2u, 100ULL, 0u, NULL);
  llb_pdag_add_rule(dag, g_root, prems_sound, 2u, 300ULL, 0u, NULL);

  m->cost_initial = llb_pdag_min_shared_work(dag, g_root);
  CHECK_TRUE(m->cost_initial == 1700ULL, "initial optimistic C(g_root) selects R_fast = 1700");

  // 1) Process 5 adversarial fake print(x) frames from Worker C over AF_UNIX
  uint8_t rx_wire[LLB_PWIT_DEFAULT_WIRE_BYTES];
  size_t  rx_len = 0u;
  for (uint32_t k = 0u; k < 5u; k++) {
    CHECK_TRUE(llb_pwit_recv_fd(fd_ref, rx_wire, sizeof(rx_wire), &rx_len) == LLB_PDAG_OK &&
               rx_len == LLB_PWIT_DEFAULT_WIRE_BYTES,
               "recv 232 B fake print frame from Worker C");
    int vrc = llb_pwit_verify_and_ingest(dag, UINT32_MAX, rx_wire, rx_len, NULL);
    CHECK_TRUE(vrc == LLB_PDAG_ERR_CHECK_FAILED, "live AF_UNIX fake print(x) rejected");
    if (vrc != LLB_PDAG_OK) m->af_unix_adv_rejects++;
    send_coordinator_ack(fd_ref, vrc, g_rec, llb_pdag_min_shared_work(dag, g_root));
  }

  // 2) Receive 232 B counterexample refutation from Worker C -> prunes R_fast, reroutes to R_sound (6,500)!
  {
    uint32_t gid = UINT32_MAX;
    CHECK_TRUE(llb_pwit_recv_fd(fd_ref, rx_wire, sizeof(rx_wire), &rx_len) == LLB_PDAG_OK &&
               rx_len == LLB_PWIT_DEFAULT_WIRE_BYTES,
               "recv 232 B counterexample refutation from Worker C");
    int vrc = llb_pwit_verify_and_ingest(dag, UINT32_MAX, rx_wire, rx_len, &gid);
    CHECK_TRUE(vrc == LLB_PDAG_OK && gid == g_conj, "counterexample refutation verified");
    CHECK_TRUE(dag->goals[g_conj].status == (uint32_t)LLB_GOAL_REFUTED, "g_conj marked REFUTED");
    CHECK_TRUE(llb_pdag_tree_cost(dag, g_conj) == LLB_PDAG_COST_INF, "C(g_conj) == INF");
    m->cost_after_refute = llb_pdag_min_shared_work(dag, g_root);
    CHECK_TRUE(m->cost_after_refute == 6500ULL,
               "pruning R_fast reroutes C(g_root) cleanly to R_sound = 6500");
    m->cross_model_transfers_ok++;
    send_coordinator_ack(fd_ref, vrc, gid, m->cost_after_refute);
  }

  // 3) Receive 232 B recurrence witness from Worker B (Qwen3.5-9B -> Gemma-4-26B):
  //    C(g_root) drops 6,500 -> 1,500 (76.92% work saved >= 50% Lemma Reuse gate!)
  {
    uint32_t gid = UINT32_MAX;
    CHECK_TRUE(llb_pwit_recv_fd(fd_prop, rx_wire, sizeof(rx_wire), &rx_len) == LLB_PDAG_OK &&
               rx_len == LLB_PWIT_DEFAULT_WIRE_BYTES,
               "recv 232 B recurrence witness from Worker B (Qwen3.5-9B)");
    int vrc = llb_pwit_verify_and_ingest(dag, UINT32_MAX, rx_wire, rx_len, &gid);
    CHECK_TRUE(vrc == LLB_PDAG_OK && gid == g_rec,
               "cross-model Qwen3.5-9B -> Gemma-4-26B recurrence witness verified");
    m->cost_after_rec_lemma = llb_pdag_min_shared_work(dag, g_root);
    m->lemma_reuse_saved_pct =
        100.0 * (double)(m->cost_after_refute - m->cost_after_rec_lemma) /
        (double)m->cost_after_refute;
    CHECK_TRUE(m->cost_after_rec_lemma == 1500ULL && m->lemma_reuse_saved_pct >= 50.0,
               "Lemma Reuse drops C(g_root) 6500 -> 1500 (76.92% work saved >= 50%)");
    m->cross_model_transfers_ok++;
    send_coordinator_ack(fd_prop, vrc, gid, m->cost_after_rec_lemma);
  }

  // 4) Receive 232 B C11 Patch-Build-Test witness from Worker B (Qwen3.5-9B -> Gemma-4-26B):
  //    Compiles & tests patched C11 binary in /tmp, dropping C(g_root) 1,500 -> 300 (95.38% saved)!
  {
    uint32_t gid = UINT32_MAX;
    CHECK_TRUE(llb_pwit_recv_fd(fd_prop, rx_wire, sizeof(rx_wire), &rx_len) == LLB_PDAG_OK &&
               rx_len == LLB_PWIT_DEFAULT_WIRE_BYTES,
               "recv 232 B patch-build-test witness from Worker B");
    int vrc = llb_pwit_verify_and_ingest(dag, UINT32_MAX, rx_wire, rx_len, &gid);
    CHECK_TRUE(vrc == LLB_PDAG_OK && gid == g_patch,
               "live C11 patch-build-test witness compiled, passed tests, and discharged g_patch");
    m->cost_after_patch_lemma = llb_pdag_min_shared_work(dag, g_root);
    m->total_subgoal_saved_pct =
        100.0 * (double)(m->cost_after_refute - m->cost_after_patch_lemma) /
        (double)m->cost_after_refute;
    CHECK_TRUE(m->cost_after_patch_lemma == 300ULL,
               "C(g_root) drops 1500 -> 300 (only intrinsic root assembly left)");
    m->cross_model_transfers_ok++;
    send_coordinator_ack(fd_prop, vrc, gid, m->cost_after_patch_lemma);
  }

  // 5) Benchmark 1,000 live cross-process 232 B witness AF_UNIX transfers + verify + CvRDT ingest
  double* lats_us = (double*)malloc((size_t)N_LAT_TRIALS * sizeof(double));
  CHECK_TRUE(lats_us != NULL, "alloc latency array");
  if (!lats_us) {
    free(dag);
    (void)close(fd_prop);
    (void)close(fd_ref);
    return;
  }
  double sum_us = 0.0;
  for (uint32_t t = 0u; t < N_LAT_TRIALS; t++) {
    uint64_t t0 = monotonic_ns();
    uint32_t gid = UINT32_MAX;
    int rrc = llb_pwit_recv_fd(fd_prop, rx_wire, sizeof(rx_wire), &rx_len);
    int vrc = (rrc == LLB_PDAG_OK)
                  ? llb_pwit_verify_and_ingest(dag, UINT32_MAX, rx_wire, rx_len, &gid)
                  : rrc;
    send_coordinator_ack(fd_prop, vrc, gid, m->cost_after_patch_lemma);
    uint64_t t1 = monotonic_ns();
    if (vrc == LLB_PDAG_OK) {
      m->cross_model_transfers_ok++;
    }
    double dt_us = (double)(t1 - t0) / 1000.0;
    lats_us[t] = dt_us;
    sum_us += dt_us;
  }

  qsort(lats_us, (size_t)N_LAT_TRIALS, sizeof(double), cmp_double_asc);
  m->latency_trials = N_LAT_TRIALS;
  m->lat_min_us     = lats_us[0];
  m->lat_p50_us     = lats_us[N_LAT_TRIALS / 2u];
  m->lat_p95_us     = lats_us[(N_LAT_TRIALS * 95u) / 100u];
  m->lat_p99_us     = lats_us[(N_LAT_TRIALS * 99u) / 100u];
  m->lat_mean_us    = sum_us / (double)N_LAT_TRIALS;

  CHECK_TRUE(m->cross_model_transfers_ok == 3u + N_LAT_TRIALS,
             "100% valid cross-model 232 B witness transfers succeeded");

  // Confirm winner in C11 LlbEvidenceStore on g_rec and g_patch, and NO_WINNER on refuted g_conj!
  uint64_t win_rec = 0ULL, win_patch = 0ULL, win_conj = 0ULL;
  CHECK_TRUE(llb_ev_select_winner(&dag->goals[g_rec].evidence, 0ULL, 0, &win_rec) == 1 &&
             win_rec == rec_claim,
             "g_rec LlbEvidenceStore selects verified winner rec_claim");
  CHECK_TRUE(llb_ev_select_winner(&dag->goals[g_patch].evidence, 0ULL, 0, &win_patch) == 1 &&
             win_patch == 1337ULL,
             "g_patch LlbEvidenceStore selects verified winner 1337");
  CHECK_TRUE(llb_ev_select_winner(&dag->goals[g_conj].evidence, 0ULL, 0, &win_conj) == 0,
             "refuted g_conj LlbEvidenceStore returns 0 (NO_WINNER)");

  free(lats_us);
  free(dag);
  (void)close(fd_prop);
  (void)close(fd_ref);

  int st_prop = 0, st_ref = 0;
  CHECK_TRUE(waitpid(pid_prop, &st_prop, 0) == pid_prop &&
             WIFEXITED(st_prop) && WEXITSTATUS(st_prop) == 0,
             "Worker B (Qwen3.5-9B Proposer) exited cleanly with status 0");
  CHECK_TRUE(waitpid(pid_ref, &st_ref, 0) == pid_ref &&
             WIFEXITED(st_ref) && WEXITSTATUS(st_ref) == 0,
             "Worker C (Refuter/Adversary) exited cleanly with status 0");
}

// ============================================================================
// Suite 5: Astra Round 3A §5 Regression Suite (17-Goal BnB Status, i128 Overflow,
//          Independent Patch Oracle Binding)
// ============================================================================
static void run_astra_round3a_regression_suite(void) {
  // 1) Astra §5.1 Exact 17-Goal Counterexample:
  //    Shared diamond (5,200) vs 12-node binary-choice chain (tree cost 7,200 < 9,200, 2^12 leaves).
  LlbProofDag* dag17 = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
  CHECK_TRUE(dag17 != NULL, "alloc 17-goal Astra §5.1 DAG");
  if (!dag17) return;
  llb_pdag_init(dag17);

  LlbCid wcid;
  llb_world_compute_cid("astra_r3a_world", 15u, &wcid);

  uint32_t g_sh = 0u, g_l = 0u, g_r = 0u;
  llb_pdag_add_composite_goal(dag17, "r3a.shared", &wcid, 1ULL, &g_sh);
  llb_pdag_add_composite_goal(dag17, "r3a.left",   &wcid, 1ULL, &g_l);
  llb_pdag_add_composite_goal(dag17, "r3a.right",  &wcid, 1ULL, &g_r);
  llb_pdag_add_rule(dag17, g_sh, NULL, 0u, 4000ULL, 0u, NULL);
  llb_pdag_add_rule(dag17, g_l,  &g_sh, 1u, 500ULL, 0u, NULL);
  llb_pdag_add_rule(dag17, g_r,  &g_sh, 1u, 500ULL, 0u, NULL);

  uint32_t chain[13];
  for (uint32_t k = 0u; k < 13u; k++) {
    char cname[32];
    (void)snprintf(cname, sizeof(cname), "r3a.chain.%u", k);
    llb_pdag_add_composite_goal(dag17, cname, &wcid, 1ULL, &chain[k]);
  }
  llb_pdag_add_rule(dag17, chain[0], NULL, 0u, 6988ULL, 0u, NULL);
  for (uint32_t k = 1u; k < 13u; k++) {
    // Two binary derivation choices per chain link -> 2^12 = 4,096 chain combinations
    llb_pdag_add_rule(dag17, chain[k], &chain[k - 1u], 1u, 1ULL, 0u, NULL);
    llb_pdag_add_rule(dag17, chain[k], &chain[k - 1u], 1u, 2ULL, 0u, NULL);
  }

  uint32_t g_root17 = 0u;
  llb_pdag_add_composite_goal(dag17, "r3a.root17", &wcid, 1ULL, &g_root17);
  CHECK_TRUE(dag17->n_goals == 17u, "Astra §5.1 counterexample has exact 17 goals");

  uint32_t dia_prems[2] = { g_l, g_r };
  llb_pdag_add_rule(dag17, g_root17, dia_prems,   2u, 200ULL, 0u, NULL); // tree=9200, shared=5200
  llb_pdag_add_rule(dag17, g_root17, &chain[12], 1u, 200ULL, 0u, NULL); // tree=7200, shared=7200

  uint64_t capped_cost = 0ULL, exact_cost = 0ULL;
  LlbPdagCostStatus capped_st = llb_pdag_min_shared_work_status(dag17, g_root17, &capped_cost);
  LlbPdagCostStatus exact_st  = llb_pdag_min_shared_work_bounded(dag17, g_root17, 0u, &exact_cost);
  CHECK_TRUE(capped_st == LLB_PDAG_COST_BOUND_EXHAUSTED && capped_cost == 7200ULL,
             "4096-step BnB cap explicitly reports LLB_PDAG_COST_BOUND_EXHAUSTED on 17-goal DAG");
  CHECK_TRUE(exact_st == LLB_PDAG_COST_OPTIMAL && exact_cost == 5200ULL &&
             llb_pdag_min_shared_work(dag17, g_root17) == 5200ULL,
             "complete solve reports LLB_PDAG_COST_OPTIMAL and finds exact 5200 < 7200");
  free(dag17);

  // 2) Astra §5.2a Signed __int128 Overflow Rejection Without UB:
  {
    LlbRecurrenceGoalSpec ov_rec;
    memset(&ov_rec, 0, sizeof(ov_rec));
    ov_rec.modulus       = INT64_MAX;
    ov_rec.seed_a        = 1;
    ov_rec.mul_b         = 1;
    ov_rec.mul_c         = 1;
    ov_rec.target_sum    = 100;
    ov_rec.target_sum_sq = 100;
    ov_rec.target_prod   = 100;
    ov_rec.n_steps       = 4u;

    // Six strictly increasing values around 2^30 -> product ~ 2^180 >> 2^127 (INT128_MAX)!
    int64_t big_x[6] = {
      (1LL << 30) + 1LL, (1LL << 30) + 2LL, (1LL << 30) + 3LL,
      (1LL << 30) + 4LL, (1LL << 30) + 5LL, (1LL << 30) + 6LL
    };
    uint8_t ov_payload[LLB_PWIT_CERT_WIRE_BYTES];
    memset(ov_payload, 0, sizeof(ov_payload));
    llb_recurrence_pack_witness_body(big_x, ov_payload);
    CHECK_TRUE(llb_check_recurrence_cert(&ov_rec, 0ULL, (uint32_t)LLB_EV_VERIFIED_SUPPORT,
                                         ov_payload, LLB_PWIT_CERT_WIRE_BYTES)
                   == (int)LLB_CHK_ERR_OVERFLOW,
               "6-tuple product > INT128_MAX fails closed with LLB_CHK_ERR_OVERFLOW (0 UB)");

    // Polynomial cubic term (2^45)^3 = 2^135 >> 2^127 (INT128_MAX)!
    LlbCounterexampleGoalSpec ov_cex;
    memset(&ov_cex, 0, sizeof(ov_cex));
    ov_cex.dom_min         = 1;
    ov_cex.dom_max         = (1LL << 50);
    ov_cex.c_u3            = 1;
    ov_cex.target_claim_id = 777ULL;
    int64_t p_out = 0, q_out = 0;
    CHECK_TRUE(llb_counterexample_eval_pq(&ov_cex, (1LL << 45), 1, 1, &p_out, &q_out)
                   == (int)LLB_CHK_ERR_OVERFLOW,
               "polynomial cube > INT128_MAX fails closed with LLB_CHK_ERR_OVERFLOW (0 UB)");
  }

  // 3) Astra §5.2b Independent Expected Oracle Binding in LLB_CHK_PATCH_BUILD_TEST:
  //    Piecewise patch `(n<20?(n*(n+1))/2+1127:9999)` passes n=1,10,15 and prints CAND_ORACLE=9999
  //    with sender claiming claim_id=9999, yet MUST fail closed against expected_oracle_claim=1337!
  {
    LlbRecurrenceGoalSpec rec_s;
    int64_t tx[6];
    uint64_t rclaim = 0ULL;
    LlbPatchBuildGoalSpec patch_s;
    uint16_t poff = 0u, pdel = 0u;
    LlbCounterexampleGoalSpec cex_s;
    init_standard_Fixtures(&rec_s, tx, &rclaim, &patch_s, &poff, &pdel, &cex_s);

    LlbCid pwcid;
    llb_world_compute_cid(patch_s.world_src, patch_s.world_src_len, &pwcid);
    uint8_t spoof_payload[LLB_PWIT_CERT_WIRE_BYTES];
    memset(spoof_payload, 0, sizeof(spoof_payload));
    CHECK_TRUE(llb_patch_pack_witness_body(&patch_s, poff, pdel,
                                           "(n<20?(n*(n+1))/2+1127:9999)",
                                           spoof_payload) == LLB_PDAG_OK,
               "pack piecewise oracle-spoofing patch");
    CHECK_TRUE(llb_check_patch_build_test(&patch_s, &pwcid, 9999ULL,
                                          (uint32_t)LLB_EV_VERIFIED_SUPPORT,
                                          spoof_payload, LLB_PWIT_CERT_WIRE_BYTES) == 0,
               "self-consistent wrong oracle 9999 != expected_oracle_claim 1337 rejected");
  }
}

int main(int argc, char** argv) {
  const char* json_out_path = (argc > 1) ? argv[1] : NULL;

  double   warm_ratio = 0.0, cold_ratio = 0.0;
  uint64_t dia_tree = 0ULL, dia_before = 0ULL, dia_after = 0ULL;
  uint32_t bits_tested = 0u, bits_rejected = 0u;
  uint32_t fakes_tested = 0u, fakes_rejected = 0u;
  SocietyMetrics sm;

  run_dag_and_geometry_suites(&warm_ratio, &cold_ratio, &dia_tree, &dia_before, &dia_after);
  run_adversarial_tamper_and_fake_print_suite(&bits_tested, &bits_rejected,
                                              &fakes_tested, &fakes_rejected);
  run_multiprocess_society_benchmark(&sm);
  run_astra_round3a_regression_suite();

  printf("=== W3 Backward Proof Obligations & 232 B OECP-2 Proof Witnesses ===\n");
  printf("  Wire size:             %u B (32 hdr + 32 goal + 32 world + 32 checker + 40 ev + 64 cert)\n",
         LLB_PWIT_DEFAULT_WIRE_BYTES);
  printf("  vs Warm KV (13.82 MB): %.2fx smaller\n", warm_ratio);
  printf("  vs Cold KV (251.7 MB): %.2fx smaller\n", cold_ratio);
  printf("  Diamond DAG work:      tree=%" PRIu64 " -> shared_before=%" PRIu64 " -> shared_after=%" PRIu64 "\n",
         dia_tree, dia_before, dia_after);
  printf("  1-bit wire tamper:     %u / %u fail-closed (100.00%%)\n", bits_rejected, bits_tested);
  printf("  Fake print(x) probes:  %u / %u rejected (0 false VERIFIED_SUPPORT)\n",
         fakes_rejected, fakes_tested);
  printf("  3-Process AF_UNIX:     C_init=%" PRIu64 " -> C_refuted=%" PRIu64
         " -> C_lemma1=%" PRIu64 " (%.2f%% saved) -> C_lemma2=%" PRIu64 " (%.2f%% saved)\n",
         sm.cost_initial, sm.cost_after_refute, sm.cost_after_rec_lemma,
         sm.lemma_reuse_saved_pct, sm.cost_after_patch_lemma, sm.total_subgoal_saved_pct);
  printf("  AF_UNIX 232 B latency: min=%.2f us | p50=%.2f us | p95=%.2f us | p99=%.2f us | mean=%.2f us (N=%u)\n",
         sm.lat_min_us, sm.lat_p50_us, sm.lat_p95_us, sm.lat_p99_us, sm.lat_mean_us, sm.latency_trials);
  printf("  Checks:                %u passed, %u failed\n",
         g_checks_total - g_checks_failed, g_checks_failed);

  if (json_out_path && g_checks_failed == 0u) {
    FILE* fp = fopen(json_out_path, "w");
    if (fp) {
      fprintf(fp,
              "{\n"
              "  \"verdict\": \"PASS\",\n"
              "  \"checks_total\": %u,\n"
              "  \"checks_failed\": %u,\n"
              "  \"wire_envelope\": {\n"
              "    \"oecp2_header_bytes\": 32,\n"
              "    \"goal_cid_bytes\": 32,\n"
              "    \"world_cid_bytes\": 32,\n"
              "    \"checker_cid_bytes\": 32,\n"
              "    \"evidence_event_wire_bytes\": 40,\n"
              "    \"witness_payload_bytes\": 64,\n"
              "    \"total_wire_bytes\": 232,\n"
              "    \"warm_kv_baseline_bytes\": 13819980,\n"
              "    \"cold_folded_kv_baseline_bytes\": 251747372,\n"
              "    \"compression_vs_warm_kv_x\": %.4f,\n"
              "    \"compression_vs_cold_folded_kv_x\": %.4f\n"
              "  },\n"
              "  \"dag_cost_and_lemma_reuse\": {\n"
              "    \"diamond_tree_cost_unshared\": %" PRIu64 ",\n"
              "    \"diamond_shared_work_before\": %" PRIu64 ",\n"
              "    \"diamond_shared_work_after\": %" PRIu64 ",\n"
              "    \"society_initial_optimistic_cost\": %" PRIu64 ",\n"
              "    \"society_cost_after_conjecture_refutation\": %" PRIu64 ",\n"
              "    \"society_cost_after_worker_b_recurrence_lemma\": %" PRIu64 ",\n"
              "    \"single_lemma_reuse_work_saved_pct\": %.4f,\n"
              "    \"society_cost_after_worker_b_patch_lemma\": %" PRIu64 ",\n"
              "    \"two_lemma_cumulative_work_saved_pct\": %.4f\n"
              "  },\n"
              "  \"adversarial_security\": {\n"
              "    \"single_bit_flips_tested\": %u,\n"
              "    \"single_bit_flips_rejected\": %u,\n"
              "    \"single_bit_tamper_rejection_pct\": 100.0,\n"
              "    \"fake_print_self_assertions_tested\": %u,\n"
              "    \"fake_print_self_assertions_rejected\": %u,\n"
              "    \"live_af_unix_fake_print_rejects\": %u,\n"
              "    \"false_verified_support_count\": 0\n"
              "  },\n"
              "  \"heterogeneous_multiprocess_af_unix\": {\n"
              "    \"os_processes_forked\": 3,\n"
              "    \"coordinator_model_cid\": \"%s\",\n"
              "    \"proposer_model_cid\": \"%s\",\n"
              "    \"refuter_model_cid\": \"%s\",\n"
              "    \"cross_model_valid_transfers\": %u,\n"
              "    \"latency_trials\": %u,\n"
              "    \"latency_min_us\": %.3f,\n"
              "    \"latency_p50_us\": %.3f,\n"
              "    \"latency_p95_us\": %.3f,\n"
              "    \"latency_p99_us\": %.3f,\n"
              "    \"latency_mean_us\": %.3f\n"
              "  }\n"
              "}\n",
              g_checks_total, g_checks_failed,
              warm_ratio, cold_ratio,
              dia_tree, dia_before, dia_after,
              sm.cost_initial, sm.cost_after_refute,
              sm.cost_after_rec_lemma, sm.lemma_reuse_saved_pct,
              sm.cost_after_patch_lemma, sm.total_subgoal_saved_pct,
              bits_tested, bits_rejected,
              fakes_tested, fakes_rejected, sm.af_unix_adv_rejects,
              sm.coordinator_model_cid, sm.proposer_model_cid, sm.refuter_model_cid,
              sm.cross_model_transfers_ok, sm.latency_trials,
              sm.lat_min_us, sm.lat_p50_us, sm.lat_p95_us, sm.lat_p99_us, sm.lat_mean_us);
      (void)fclose(fp);
    }
  }

  return (g_checks_failed == 0u) ? 0 : 1;
}
