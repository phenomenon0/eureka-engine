// tests/test_minsky_omega_umbrella.c — Single-Translation-Unit Co-Compilation &
// Cross-Subsystem Smoke Verification for `host/llb_minsky_omega.h` (`feat/minsky-omega-v1-unified`).
//
// Build ONLY in scratch (/tmp/minsky-omega-build/v1-unified/).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_minsky_omega.h"

static int g_checks = 0;
static int g_fails  = 0;

#define U_CHECK(cond) do {                                                      \
  g_checks++;                                                                   \
  if (!(cond)) {                                                                \
    fprintf(stderr, "UMBRELLA FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
    g_fails++;                                                                  \
  }                                                                             \
} while (0)

int main(void) {
  U_CHECK(strcmp(llb_minsky_omega_version_tag(), "minsky-omega-v1.1-c6-tx") == 0);
  U_CHECK(LLB_MINSKY_OMEGA_HEADERS_COUNT == 14u);
  U_CHECK(sizeof(LlbContinuation) == 128u);
  U_CHECK(sizeof(Oecp2Header) == 32u);
  U_CHECK(sizeof(LlbKvView) == 320u);
  U_CHECK(sizeof(LlbFrontier) == 88u);
  U_CHECK(sizeof(LlbExecPlan) == 408u);

  // 1. Continuation Pool + Belnap CvRDT + Zero-Malloc Streaming OECP-2 Evidence Store CID
  {
    LlbContinuationPool pool;
    U_CHECK(llb_cont_pool_init(&pool, 8u) == LLB_CONT_OK);
    LlbRef root = llb_ref_nil(), draft = llb_ref_nil(), child = llb_ref_nil();
    U_CHECK(llb_cont_create_root(&pool, 64ULL, 42, 1ULL, &root) == LLB_CONT_OK);
    U_CHECK(llb_cont_fork(&pool, root, &draft) == LLB_CONT_OK);
    LlbWrite w;
    U_CHECK(llb_cont_reserve(&pool, draft, 16u, &w) == LLB_CONT_OK);
    w.staged_premise_mask = 1ULL | 2ULL;
    U_CHECK(llb_cont_publish(&pool, &w, 16u, &child) == LLB_CONT_OK);
    U_CHECK(llb_cont_resume(&pool, child) == LLB_CONT_OK);

    LlbEvidenceStore evs;
    llb_ev_store_init(&evs);
    LlbEvidenceEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.claim_id     = 1337ULL;
    ev.witness_id   = 1ULL;
    ev.premise_mask = 3ULL;
    ev.world_id     = 1ULL;
    ev.kind         = (uint32_t)LLB_EV_VERIFIED_SUPPORT;
    ev.weight_q16   = 65536u;
    U_CHECK(llb_ev_ingest(&evs, &ev) == LLB_CONT_OK);
    U_CHECK(llb_ev_claim_state(&evs, 1337ULL) == LLB_BELNAP_SUPPORTED);

    LlbCid ev_cid;
    U_CHECK(llb_compute_evidence_store_cid(&evs, &ev_cid) == OECP2_OK);
    U_CHECK(!llb_cid_is_zero(&ev_cid));
    U_CHECK(llb_compute_evidence_store_cid(NULL, &ev_cid) == OECP2_ERR_ARG);

    LlbContinuationManifest m;
    memset(&m, 0, sizeof(m));
    llb_bind_manifest_premises(&m, 3ULL);
    U_CHECK((m.flags & LLB_MANIFEST_FLAG_PREMISE_BOUND) != 0u);
    llb_cont_pool_free(&pool);
  }

  // 2. Proof Obligation DAG (W3-PIII) with Explicit Optimality Status
  {
    LlbProofDag* dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
    U_CHECK(dag != NULL);
    if (dag) {
      llb_pdag_init(dag);
      LlbCid wcid;
      llb_cid_from_domain("oecp2.world.v1", "w0", 2u, &wcid);
      uint32_t i0 = 0u, i1 = 0u, i2 = 0u;
      U_CHECK(llb_pdag_add_composite_goal(dag, "root", &wcid, 1ULL, &i0) == LLB_PDAG_OK);
      U_CHECK(llb_pdag_add_composite_goal(dag, "lem1", &wcid, 1ULL, &i1) == LLB_PDAG_OK);
      U_CHECK(llb_pdag_add_composite_goal(dag, "lem2", &wcid, 1ULL, &i2) == LLB_PDAG_OK);
      U_CHECK(llb_pdag_add_rule(dag, i1, NULL, 0u, 250ULL, 0u, NULL) == LLB_PDAG_OK);
      U_CHECK(llb_pdag_add_rule(dag, i2, NULL, 0u, 150ULL, 0u, NULL) == LLB_PDAG_OK);
      uint32_t ch1[1] = { i1 };
      uint32_t ch2[1] = { i2 };
      U_CHECK(llb_pdag_add_rule(dag, i0, ch1, 1u, 10ULL, 1u, NULL) == LLB_PDAG_OK);
      U_CHECK(llb_pdag_add_rule(dag, i0, ch2, 1u, 10ULL, 1u, NULL) == LLB_PDAG_OK);
      uint64_t opt_cost = 0ULL;
      LlbPdagCostStatus st = llb_pdag_min_shared_work_bounded(dag, i0, 0u, &opt_cost);
      U_CHECK(st == LLB_PDAG_COST_OPTIMAL && opt_cost == 160ULL);
      free(dag);
    }
  }

  // 3. CoW World STM (W3-2) Reserved Namespace + Durable Undo-Journal Commit
  {
    U_CHECK(llb_wstm_safe_relpath("src/clean.c") == 0);
    U_CHECK(llb_wstm_safe_relpath("src/.wstm.tmp.fixture") != 0);
    U_CHECK(llb_wstm_safe_relpath("src/.wstm_custom") != 0);
    char root_d[128], base_d[160], meta_d[160], f0[192];
    snprintf(root_d, sizeof(root_d), "/tmp/minsky-omega-build/v1-unified/umb_wstm_%ld", (long)getpid());
    snprintf(base_d, sizeof(base_d), "%s/repo", root_d);
    snprintf(meta_d, sizeof(meta_d), "%s/meta", root_d);
    llb_wstm_rm_rf(root_d);
    snprintf(f0, sizeof(f0), "%s/a.txt", base_d);
    U_CHECK(llb_wstm_write_file_atomic(f0, "v1\n", 3u, 0644u) == 0);
    LlbWorldStm w;
    U_CHECK(llb_wstm_init(&w, base_d, meta_d, LLB_WSTM_COW_AUTO) == 0);
    LlbWorldTxn* txn = (LlbWorldTxn*)calloc(1u, sizeof(LlbWorldTxn));
    U_CHECK(txn != NULL);
    if (txn) {
      U_CHECK(llb_wstm_fork(&w, 0u, 1ULL, txn) == 0);
      U_CHECK(llb_wstm_write_file(txn, "a.txt", "v2\n", 3u, 0644u) == 0);
      LlbWorldConflict cf;
      U_CHECK(llb_wstm_validate_and_commit(&w, txn, &cf) == LLB_WSTM_COMMIT_FAST);
      free(txn);
    }
    llb_wstm_rm_rf(root_d);
  }

  // 4. Hogwild Ring-Wrap Prefix-Alias Guard (W3-PII) + Deferred GDN Footprint (W3-PI) +
  //    Certified FP64+Gerschgorin QR Guard on Astra 3-Key Counterexample (W2-4)
  {
    LlbHogwildBoard* brd = (LlbHogwildBoard*)calloc(1u, sizeof(LlbHogwildBoard));
    U_CHECK(brd != NULL);
    if (brd) {
      // 64 + 4*672 = 2752 > 2048 ring capacity MUST reject fail-closed!
      U_CHECK(llb_hogwild_init(brd, 64, 4, 672, 2047) != 0);
      U_CHECK(llb_hogwild_init(brd, 64, 4, 256, 2047) == 0);
      free(brd);
    }

    LlbGdnDeferredConfig dcfg;
    LlbGdnDeferredFootprint dfp;
    llb_gdn_def_default_cfg(&dcfg, 7u);
    llb_gdn_def_footprint(&dcfg, &dfp);
    U_CHECK(dfp.log_bytes_per_tok == 592896u && dfp.total_recovery_bytes <= 13u * 1024u * 1024u);

    float k3[3u * 128u];
    memset(k3, 0, sizeof(k3));
    k3[0u * 128u + 0u] =  0.4f;       k3[0u * 128u + 1u] = 0.916497f;
    k3[1u * 128u + 0u] =  0.9999998f; k3[1u * 128u + 1u] = 0.0f;
    k3[2u * 128u + 0u] = -0.4f;       k3[2u * 128u + 1u] = 0.916497f;
    float al3[3] = { 0.49365473f, 1.0f, 1.0f };
    float be3[3] = { 0.99f,       0.8f, 0.99f };
    int sp = 0;
    double ckap = llb_gdn_subspace_qr_kappa(k3, 128u, 0u, al3, be3, 1u, 0u, 0u, 3u, 128u, 0.10f, 1000.0f, &sp);
    U_CHECK(ckap > 1000.0 && sp == 1);
  }

  // 5. ReTree Cost-Aware Admission (W2-3) & QJL Footprint Sanity (W2-1)
  {
    G4ReTreeAdmissionInfo adm;
    memset(&adm, 0, sizeof(adm));
    adm.n_layer           = 30;
    adm.n_vocab           = 262144;
    adm.ctx_cap           = 4096;
    adm.m_max             = 8;
    adm.pos               = 128;
    adm.anchor_valid      = 1;
    adm.full_rope_p64_only = 1;
    adm.any_folded_global = 1;
    char err[128] = {0};
    U_CHECK(g4_retree_check_admission_info(&adm, 1, err, sizeof(err)) == 0);
    adm.paged_enabled = 1;
    U_CHECK(g4_retree_check_admission_info(&adm, 1, err, sizeof(err)) != 0);
  }

  // 6. Suffix-Batch Ring-Slack Address Parity (W1-A vs W3-PII LlbKvView) & AIM-516 Banding
  {
    U_CHECK(sizeof(LlbMonitor) == 72u);
    LlbKvView vw;
    U_CHECK(llb_kv_view_init_suffix_lane(&vw, 2047, 64, 5, 17, 2047) == 0);
    U_CHECK(vw.total_len == 2047 + 17);
    U_CHECK(llb_kv_view_resolve(&vw, 2046, NULL, NULL, NULL) == g4_suffix_slot(2046, 5, 2047, 64, 2047));
    U_CHECK(llb_kv_view_resolve(&vw, 2047, NULL, NULL, NULL) == g4_suffix_slot(2047, 5, 2047, 64, 2047));
    U_CHECK(llb_kv_view_resolve(&vw, 2063, NULL, NULL, NULL) == g4_suffix_slot(2063, 5, 2047, 64, 2047));
    U_CHECK(g4_agency_band_weight(5, 6, 24, 15.0f, 4.0f) == 0.0f);
    U_CHECK(g4_agency_band_weight(15, 6, 24, 15.0f, 4.0f) == 1.0f);
  }

  // 7. Ceiling 6.0 LlbOmegaTx Zero-Pointer 2PC Smoke (Gemma KV-only profile)
  {
    char tx_root[128], tx_base[160], tx_meta[160];
    snprintf(tx_root, sizeof tx_root, "/tmp/minsky-omega-build/c6-tx/umb_tx_%ld", (long)getpid());
    snprintf(tx_base, sizeof tx_base, "%s/repo", tx_root);
    snprintf(tx_meta, sizeof tx_meta, "%s/meta", tx_root);
    llb_wstm_rm_rf(tx_root);
    U_CHECK(llb_wstm_mkdir_p(tx_base) == 0);
    LlbOmegaCoordConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.base_dir           = tx_base;
    cfg.meta_dir           = tx_meta;
    cfg.preferred_cow_mode = LLB_WSTM_COW_HARDLINK;
    cfg.backend            = LLB_TX_BACKEND_GEMMA_KV;
    cfg.initial_pos        = 16u;
    cfg.initial_next_token = 42;
    LlbOmegaCoordinator* coord = (LlbOmegaCoordinator*)calloc(1u, sizeof(LlbOmegaCoordinator));
    U_CHECK(coord != NULL);
    if (coord) {
      U_CHECK(llb_omega_coord_open_or_init(coord, &cfg) == LLB_TX_OK);
      LlbOmegaBranchSpec sp;
      memset(&sp, 0, sizeof sp);
      sp.worker = 1u; sp.lane = 0u; sp.reserved_tokens = 8u; sp.premise_mask = 1ULL;
      TxHandle h;
      U_CHECK(llb_omega_tx_begin(coord, &sp, &h) == LLB_TX_OK);
      U_CHECK(llb_omega_tx_write_file(coord, h, "ok.txt", "c6\n", 3u, 0644u) == LLB_TX_OK);
      U_CHECK(llb_omega_tx_record_step(coord, h, 77, NULL, 0u, 2ULL) == LLB_TX_OK);
      U_CHECK(llb_omega_tx_freeze(coord, h, 1u) == LLB_TX_OK);
      U_CHECK(llb_omega_tx_prepare(coord, h) == LLB_TX_OK);
      LlbOmegaReceipt rec;
      U_CHECK(llb_omega_tx_publish(coord, h, &rec) == LLB_TX_OK);
      U_CHECK(rec.authority.world_epoch == 2ULL && rec.authority.logical_pos == 17ULL);
      llb_omega_coord_close(coord);
      free(coord);
    }
    llb_wstm_rm_rf(tx_root);
  }

  printf("PASS test_minsky_omega_umbrella (14 co-compiled headers: %d/%d checks, %d failures)\n",
         g_checks - g_fails, g_checks, g_fails);
  return (g_fails == 0) ? 0 : 1;
}
