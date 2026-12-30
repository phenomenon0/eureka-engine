// host/llb_omega_tx.h — Ceiling 6.0 Track 1 (`C6-TX`): Single-Branch Transactional
// Neural Computer (`LlbOmegaTx` + Single-Decision 2PC + Crash-Recoverable Recovery).
//
// Astra Round 2 Hardened:
//   - Zero-pointer `llb_omega_tx_publish(c, h, &receipt)` with all 6 TxSeals verified in prepare().
//   - Exact boundary [r] `(predicted_next_token, rng_counter, plan_trace)` selected at freeze(r)
//     and restored identically into `128 B` `LlbContinuation` on publish & recovery.
//   - Single active prepared-owner serialization under `world.lock` + no-replace `link/unlink`
//     decision publication + full contiguous commit-chain validation.
//   - Coordinator-derived witness bindings `(goal_cid, world_cid, checker_cid, epoch)` +
//     deterministic C11 checker execution (incl. `LLB_CHK_NETWORK_{CORRECT,COUNTEREXAMPLE}`).
//   - Private immutable GDN snapshot at `seal` + pre-seal `/dev/shm` orphan tracking (`0` leaks).
//   - Preserves ALL existing ABIs untouched (`LlbRef 8 B`, `LlbContinuation 128 B`,
//     `LlbKvView 320 B`, `LlbFrontier 88 B`, `LlbExecPlan 408 B`, `Oecp2Header 32 B`).
#ifndef LLB_OMEGA_TX_H
#define LLB_OMEGA_TX_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "llb_continuation.h"
#include "llb_oecp2.h"
#include "llb_proof_dag.h"
#include "llb_kv_view.h"
#include "llb_gemma4_join_hogwild.h"
#include "llb_qwen_gdn_deferred.h"
#include "llb_world_stm.h"

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(LlbRef)          ==   8, "LlbRef ABI must remain 8 B");
_Static_assert(sizeof(LlbContinuation) == 128, "LlbContinuation ABI must remain 128 B");
_Static_assert(sizeof(Oecp2Header)     ==  32, "Oecp2Header ABI must remain 32 B");
_Static_assert(sizeof(LlbKvView)       == 320, "LlbKvView ABI must remain 320 B");
_Static_assert(sizeof(LlbFrontier)     ==  88, "LlbFrontier ABI must remain 88 B");
_Static_assert(sizeof(LlbExecPlan)     == 408, "LlbExecPlan ABI must remain 408 B");
#endif

#define LLB_OMEGA_TX_MAX_SLOTS              16u
#define LLB_OMEGA_TX_DEFAULT_BRANCH_TOKENS  16384u
#define LLB_OMEGA_TX_DEFAULT_HISTORY_TOKENS 65536u
#define LLB_OMEGA_TX_MAX_TOKENS             LLB_OMEGA_TX_DEFAULT_BRANCH_TOKENS
#define LLB_OMEGA_TX_MAX_HISTORY_TOKENS     262144u
#define LLB_OMEGA_TX_MAX_KV_ROW_STRIDE      64u
#define LLB_OMEGA_TX_MAX_KV_BYTES           (LLB_OMEGA_TX_MAX_TOKENS * LLB_OMEGA_TX_MAX_KV_ROW_STRIDE)
#define LLB_OMEGA_COMMIT_MAGIC              0x4f4d434d30303032ULL /* "OMCM0002" */
#define LLB_OMEGA_PREP_MAGIC      0x4f4d505230303033ULL /* "OMPR0003" */
#define LLB_OMEGA_REDO_MAGIC      0x4f4d524430303031ULL /* "OMRD0001" */
#define LLB_OMEGA_REG_MAGIC       0x4f4d524730303031ULL /* "OMRG0001" */
#define LLB_OMEGA_COMMIT_VERSION  2u

enum {
  LLB_TX_OK                 =  0,
  LLB_TX_ERR_ARG            = -1,
  LLB_TX_ERR_HANDLE         = -2,
  LLB_TX_ERR_STATE          = -3,
  LLB_TX_ERR_OWNERSHIP      = -4,
  LLB_TX_ERR_SEAL           = -5,
  LLB_TX_ERR_CONFLICT       = -6,
  LLB_TX_ERR_EVIDENCE       = -7,
  LLB_TX_ERR_GDN            = -8,
  LLB_TX_ERR_IO             = -9,
  LLB_TX_ERR_OOM            = -10,
  LLB_TX_ERR_FAULT_INJECTED = -11,
  LLB_TX_ERR_IN_DOUBT       = -12,
  LLB_TX_ERR_CAPACITY       = -13,
  LLB_TX_ERR_DEADLINE       = -14
};

enum {
  LLB_TX_BACKEND_GEMMA_KV  = 1u,
  LLB_TX_BACKEND_QWEN_GDN  = 2u,
  LLB_TX_BACKEND_HYBRID_W4 = 3u
};

enum {
  LLB_TX_RES_CONT     = 1u,
  LLB_TX_RES_PLAN     = 2u,
  LLB_TX_RES_KV       = 3u,
  LLB_TX_RES_GDN      = 4u,
  LLB_TX_RES_WORLD    = 5u,
  LLB_TX_RES_EVIDENCE = 6u
};

typedef enum {
  TX_FREE = 0, TX_OPEN, TX_FROZEN, TX_PREPARED, TX_APPLYING,
  TX_DECIDED, TX_READY, TX_ABORTED, TX_RECOVERING
} TxState;

typedef enum {
  LLB_TX_FAULT_NONE = 0,
  LLB_TX_FAULT_AFTER_PREPARE,
  LLB_TX_FAULT_AFTER_WSTM_STAGE,
  LLB_TX_FAULT_MID_WSTM_APPLY,
  LLB_TX_FAULT_AFTER_WSTM_APPLY_BEFORE_DECISION,
  LLB_TX_FAULT_AFTER_COMMIT_FILE_FSYNC_BEFORE_RENAME,
  LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC,
  LLB_TX_FAULT_AFTER_COMMIT_DIR_FSYNC,
  LLB_TX_FAULT_AFTER_WSTM_COMMIT_BEFORE_GDN,
  LLB_TX_FAULT_MID_GDN_COMMIT,
  LLB_TX_FAULT_AFTER_GDN_BEFORE_KV,
  LLB_TX_FAULT_MID_KV_PROMOTION,
  LLB_TX_FAULT_AFTER_GDN_BEFORE_CONT,
  LLB_TX_FAULT_AFTER_CONT_BEFORE_EVIDENCE,
  LLB_TX_FAULT_AFTER_EVIDENCE_BEFORE_READY,
  LLB_TX_FAULT_AFTER_AUTH_BEFORE_WORK_METER,
  LLB_TX_FAULT_BEFORE_JOURNAL_CLEANUP,
  LLB_TX_FAULT_MID_JOURNAL_CLEANUP,
  LLB_TX_FAULT_AFTER_READY_BEFORE_ACK,
  LLB_TX_FAULT_SIGKILL_DURING_UNDO,
  LLB_TX_FAULT_SIGKILL_DURING_REDO,
  LLB_TX_FAULT_DEADLINE_BEFORE_LINK,
  LLB_TX_FAULT_LATE_AFTER_LINK
} LlbOmegaFaultPoint;

typedef struct {
  LlbCid   tx_id, branch_id, parent_cont_cid, base_world_cid;
  uint64_t world_epoch, generation;
  uint32_t worker, lane;
} TxOwner;

typedef struct {
  TxOwner  owner;
  uint32_t accepted_prefix;
  LlbCid   tape_cid;
} TxKey;

typedef struct {
  TxKey    key;
  uint32_t kind;
  uint64_t length;
  LlbCid   payload_cid, seal;
} TxSeal;

typedef struct {
  LlbCid   boot_id;
  uint64_t generation;
  uint32_t slot;
} TxHandle;

typedef struct {
  uint32_t worker;
  uint32_t lane;
  uint32_t reserved_tokens;
  uint64_t premise_mask;
  LlbCid   problem_cid;
  uint32_t allocate_shm_gdn;
} LlbOmegaBranchSpec;

typedef struct {
  char     shm_name[96];
  LlbCid   branch_id;
  uint64_t total_bytes;
  uint64_t k_off;
  uint64_t delta_off;
  uint64_t alpha_off;
  uint32_t max_m;
  uint32_t n_layers;
  uint32_t n_k_heads;
  uint32_t n_v_heads;
  uint32_t head_dim;
} LlbOmegaShmGdnDesc;

typedef struct {
  uint64_t world_epoch;
  uint64_t logical_pos;
  int32_t  next_token;
  uint64_t rng_counter;
  LlbCid   world_cid;          // W
  LlbCid   kv_root;            // K
  LlbCid   gdn_root;           // G
  LlbCid   cont_manifest_cid;  // C
  LlbCid   evidence_cid;       // E (merged)
  LlbCid   delta_evidence_cid;
  LlbCid   registry_cid;       // Canonical checker + proof obligation registry
  LlbCid   commit_cid;
} LlbOmegaAuthorityTuple;

typedef struct {
  int                    status;
  int                    wstm_status;
  int                    idempotent_replay;
  TxKey                  key;
  LlbOmegaAuthorityTuple authority;
  LlbRef                 committed_cont;
  uint64_t               durable_recovery_bytes;
  uint64_t               shm_payload_bytes;
  uint64_t               publish_mono_ns;
  uint64_t               dir_fsync_mono_ns;
  uint32_t               committed_after_deadline;
  char                   conflict_path[LLB_WSTM_MAX_PATH];
} LlbOmegaReceipt;

typedef struct {
  uint64_t magic;
  uint32_t version;
  uint32_t backend;
  LlbCid   prev_commit_cid;
  LlbCid   tx_id;
  LlbCid   branch_id;
  LlbCid   parent_cont_cid;
  uint64_t generation;
  uint32_t worker;
  uint32_t lane;
  uint64_t prev_epoch;
  uint64_t next_epoch;
  uint64_t commit_fast_count;
  uint64_t commit_merged_count;
  uint64_t abort_count;
  LlbCid   base_world_cid;
  LlbCid   target_world_cid;
  uint32_t is_fast;
  uint32_t accepted_prefix;
  uint64_t prev_pos;
  uint64_t next_pos;
  int32_t  winning_next_token;
  uint32_t pad0;
  uint64_t rng_counter;
  LlbCid   tape_cid;
  LlbCid   plan_trace_cid;
  LlbCid   prev_kv_root;
  LlbCid   next_kv_root;
  LlbCid   prev_gdn_root;
  LlbCid   gdn_log_prefix_cid;
  LlbCid   next_gdn_root;
  LlbCid   gdn_base_obj_cid;
  LlbCid   gdn_log_obj_cid;
  LlbCid   kv_obj_cid;
  LlbCid   redo_fs_obj_cid;
  LlbCid   problem_cid;
  uint64_t premise_mask;
  LlbCid   prev_evidence_cid;
  LlbCid   delta_evidence_cid;
  LlbCid   merged_evidence_cid;
  LlbCid   merged_ev_obj_cid;
  LlbCid   registry_cid;
  LlbCid   registry_obj_cid;
  LlbCid   manifest_cid;
  uint8_t  manifest_wire[LLB_MANIFEST_WIRE_BYTES];
  LlbCid   record_cid;
} LlbOmegaCommitRecord;

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(LlbOmegaCommitRecord) == 1360, "OMCM0002 ABI");
_Static_assert(offsetof(LlbOmegaCommitRecord, lane)               ==  156, "OMCM0002 lane offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, accepted_prefix)    ==  268, "OMCM0002 accepted_prefix offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, prev_pos)           ==  272, "OMCM0002 prev_pos offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, next_pos)           ==  280, "OMCM0002 next_pos offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, winning_next_token) ==  288, "OMCM0002 winning_next_token offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, rng_counter)        ==  296, "OMCM0002 rng_counter offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, tape_cid)           ==  304, "OMCM0002 tape_cid offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, manifest_wire)      ==  920, "OMCM0002 manifest_wire offset");
_Static_assert(offsetof(LlbOmegaCommitRecord, record_cid)         == 1328, "OMCM0002 record_cid offset");
#endif

typedef struct {
  uint64_t magic;
  uint64_t prev_epoch;
  uint64_t next_epoch;
  uint64_t wstm_txn_id;
  LlbCid   prev_commit_cid;
  LlbCid   tx_id;
  LlbCid   branch_id;
  LlbCid   prev_world_cid;
  LlbCid   target_world_cid;
  LlbCid   journal_cid;
  LlbCid   next_gdn_root;
  LlbCid   merged_evidence_cid;
  LlbCid   gdn_base_obj_cid;
  LlbCid   gdn_log_obj_cid;
  LlbCid   next_kv_obj_cid;
  LlbCid   next_ev_obj_cid;
  LlbCid   next_reg_obj_cid;
  LlbCid   redo_fs_obj_cid;
  LlbCid   prev_kv_obj_cid;
  LlbCid   prev_ev_obj_cid;
  char     shm_name[96];
  LlbCid   record_cid;
} LlbOmegaPrepRecord;

typedef struct {
  char     rel_path[LLB_WSTM_MAX_PATH];
  int      op;
  uint32_t mode;
  uint64_t size;
  LlbCid   blob_cid;
  char     link_target[LLB_WSTM_MAX_PATH];
} LlbOmegaRedoEntry;

typedef struct {
  uint64_t          magic;
  uint32_t          n_entries;
  uint32_t          pad0;
  LlbOmegaRedoEntry entries[LLB_WSTM_MAX_WRITES];
} LlbOmegaRedoManifest;

// Canonical persisted Proof Obligation & Checker Registry (zero raw pointers!)
typedef struct {
  LlbCid                    goal_cid;
  LlbCid                    world_cid;
  LlbCid                    checker_cid;
  uint64_t                  expected_world_id;
  uint32_t                  checker_kind;
  uint32_t                  status;
  uint64_t                  discharged_claim;
  LlbRecurrenceGoalSpec     rec_spec;
  LlbCounterexampleGoalSpec cex_spec;
  LlbNetworkGoalSpec        net_spec;
} LlbOmegaGoalEntryDisk;

typedef struct {
  uint64_t              magic;
  uint32_t              n_goals;
  uint32_t              pad0;
  LlbCid                checker_cids[5];
  LlbOmegaGoalEntryDisk goals[LLB_PDAG_MAX_GOALS];
} LlbOmegaRegistryDisk;

typedef struct {
  uint32_t goal_id;
  uint32_t next_status;
  uint64_t claim_id;
} LlbOmegaGoalUpdate;

typedef struct LlbOmegaTx {
  TxState state;
  TxKey   key;

  LlbRef                  parent, child;
  LlbWrite                write;
  uint64_t                expected_ticket;
  LlbExecPlan             plan;
  LlbWorldTxn             world;
  LlbWstmPrepared         wstm_prep;

  LlbGdnDeferredConfig    cfg;
  LlbGdnDeferredLog       log;
  int                     gdn_shm_mapped;
  int                     gdn_shm_sealed;
  char                    gdn_shm_name[96];
  ino_t                   gdn_shm_ino;
  size_t                  gdn_shm_bytes;
  void*                   gdn_shm_ptr;
  void*                   gdn_private_buf; // Immutable coordinator-private copy post-seal!

  LlbEvidenceStore        delta, next;
  LlbContinuationManifest manifest;

  TxSeal cont_s, plan_s, kv_s, gdn_s, world_s, ev_s;

  LlbCid prev_commit, problem, registry, new_world, next_ev, numeric_contract_cid;
  LlbCid plan_trace, kv_root, gdn_base, log_prefix;
  LlbCid gdn_after, manifest_cid, delta_ev_cid;
  LlbCid gdn_base_obj_cid, gdn_log_obj_cid, kv_obj_cid, merged_ev_obj_cid, redo_fs_obj_cid;
  LlbCid registry_obj_cid, prep_objs_seal;
  int    prep_owner_lock_fd;
  LlbOmegaGoalUpdate staged_goal_updates[8];
  uint32_t           n_staged_goal_updates;

  uint64_t  premise_mask, batch_gen, rng_counter;
  uint32_t  backend, recorded, capacity, recorded_steps;
  int32_t   boundary_next_token;
  int32_t*  tokens;
  int32_t*  step_pred_next;
  uint64_t* step_rng;
  LlbCid*   step_plan_trace;
  uint8_t*  kv_rows;
  uint32_t  kv_row_stride;
  uint64_t  durable_recovery_bytes;
  int       kv_fd, log_fd, branch_fd;
} LlbOmegaTx;

typedef struct {
  const char*          base_dir;
  const char*          meta_dir;
  int                  preferred_cow_mode;
  uint32_t             backend;
  uint32_t             initial_pos;
  int32_t              initial_next_token;
  uint32_t             cont_capacity;
  uint32_t             hogwild_n_workers;
  uint32_t             kv_row_stride;
  int                  gdn_enabled;
  LlbGdnDeferredConfig gdn_cfg;
  const float*         initial_gdn_S0;
  uint64_t             gdn_seed;
  uint32_t             branch_token_cap;
  uint32_t             history_token_cap;
  int                  allow_zero_kv_stride;
} LlbOmegaCoordConfig;

typedef struct {
  pthread_mutex_t      mu;
  int                  mu_init;
  int                  in_doubt;
  LlbCid               boot_id;
  uint64_t             next_seq;
  uint64_t             next_gen;

  char                 objects_dir[LLB_WSTM_MAX_FULLPATH];
  char                 commits_dir[LLB_WSTM_MAX_FULLPATH];
  char                 prepared_dir[LLB_WSTM_MAX_FULLPATH];
  char                 prep_path[LLB_WSTM_MAX_FULLPATH];
  char                 prep_lock_path[LLB_WSTM_MAX_FULLPATH];
  char                 shm_lock_path[LLB_WSTM_MAX_FULLPATH];
  char                 open_shm_path[LLB_WSTM_MAX_FULLPATH];
  char                 work_path[LLB_WSTM_MAX_FULLPATH];
  int                  shm_track_fd;

  uint32_t             backend;
  uint32_t             kv_row_stride;
  uint32_t             branch_token_cap;
  uint32_t             history_token_cap;
  LlbCid               numeric_contract_cid;
  uint64_t             commit_fast_count;
  uint64_t             commit_merged_count;
  uint64_t             abort_count;
  LlbWorldStm          world_stm;
  LlbContinuationPool  cont_pool;
  LlbWorkMeter         work_meter;
  LlbEvidenceStore     evidence_store;
  LlbProofDag*         proof_dag;
  LlbHogwildBoard      hogwild;

  int                  gdn_enabled;
  LlbGdnDeferredConfig gdn_cfg;
  float*               gdn_S0;
  size_t               gdn_S0_bytes;
  LlbCid               gdn_base_obj_cid;

  uint32_t             kv_len;
  uint32_t             kv_alloc_cap;
  int32_t*             kv_tokens;
  uint8_t*             kv_bytes;
  LlbCid               kv_obj_cid;
  LlbCid               ev_obj_cid;
  LlbCid               registry_obj_cid;

  LlbOmegaAuthorityTuple  auth;
  LlbContinuationManifest active_manifest;

  LlbOmegaTx*          slots[LLB_OMEGA_TX_MAX_SLOTS];
  uint32_t             n_slots;

  LlbOmegaFaultPoint   fault_point;
  int                  fault_sigkill;
  int                  fault_write_idx;
  int                  fault_fired;
} LlbOmegaCoordinator;

// ============================================================================
// 1. Canonical Domain-Separated Hashing & Content-Addressed Object Storage
// ============================================================================

static inline void llb_tx_sha_u32(LlbSha256Ctx* ctx, uint32_t v) {
  uint8_t b[4]; oecp2_put_u32_le(b, v); llb_sha256_update(ctx, b, 4u);
}

static inline void llb_tx_sha_u64(LlbSha256Ctx* ctx, uint64_t v) {
  uint8_t b[8]; oecp2_put_u64_le(b, v); llb_sha256_update(ctx, b, 8u);
}

static inline void llb_tx_sha_cid(LlbSha256Ctx* ctx, const LlbCid* cid) {
  llb_sha256_update(ctx, cid->bytes, 32u);
}

static inline void llb_tx_hash_owner(LlbSha256Ctx* ctx, const TxOwner* o) {
  llb_tx_sha_cid(ctx, &o->tx_id);
  llb_tx_sha_cid(ctx, &o->branch_id);
  llb_tx_sha_cid(ctx, &o->parent_cont_cid);
  llb_tx_sha_cid(ctx, &o->base_world_cid);
  llb_tx_sha_u64(ctx, o->world_epoch);
  llb_tx_sha_u64(ctx, o->generation);
  llb_tx_sha_u32(ctx, o->worker);
  llb_tx_sha_u32(ctx, o->lane);
}

static inline void llb_tx_compute_tx_id(const LlbCid* boot_id, uint64_t seq, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.tx.v1", 11u);
  llb_tx_sha_cid(&ctx, boot_id);
  llb_tx_sha_u64(&ctx, seq);
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_branch_id(const TxOwner* o, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.branch.v1", 15u);
  llb_tx_sha_cid(&ctx, &o->tx_id);
  llb_tx_sha_cid(&ctx, &o->parent_cont_cid);
  llb_tx_sha_cid(&ctx, &o->base_world_cid);
  llb_tx_sha_u64(&ctx, o->world_epoch);
  llb_tx_sha_u32(&ctx, o->worker);
  llb_tx_sha_u32(&ctx, o->lane);
  llb_tx_sha_u64(&ctx, o->generation);
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_tape_cid(
    uint64_t parent_pos, uint32_t accepted_prefix, const int32_t* tokens, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.accepted_tape.v1", 22u);
  llb_tx_sha_u64(&ctx, parent_pos);
  llb_tx_sha_u32(&ctx, accepted_prefix);
  for (uint32_t i = 0u; i < accepted_prefix; i++) llb_tx_sha_u32(&ctx, (uint32_t)tokens[i]);
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_seal(
    const TxKey* key, uint32_t kind, uint64_t length, const LlbCid* payload_cid, TxSeal* out) {
  memset(out, 0, sizeof *out);
  out->key         = *key;
  out->kind        = kind;
  out->length      = length;
  out->payload_cid = *payload_cid;
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.resource.v1", 17u);
  llb_tx_hash_owner(&ctx, &key->owner);
  llb_tx_sha_u32(&ctx, key->accepted_prefix);
  llb_tx_sha_cid(&ctx, &key->tape_cid);
  llb_tx_sha_u32(&ctx, kind);
  llb_tx_sha_u64(&ctx, length);
  llb_tx_sha_cid(&ctx, payload_cid);
  llb_sha256_final(&ctx, out->seal.bytes);
}

static inline void llb_tx_compute_cont_payload_cid(const LlbOmegaTx* tx, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.cont_res.v3", 17u);
  llb_tx_sha_cid(&ctx, &tx->prev_commit);
  llb_tx_sha_cid(&ctx, &tx->key.owner.parent_cont_cid);
  llb_tx_sha_u32(&ctx, tx->child.slot);
  llb_tx_sha_u32(&ctx, tx->child.generation);
  llb_tx_sha_u32(&ctx, tx->write.target.slot);
  llb_tx_sha_u32(&ctx, tx->write.target.generation);
  llb_tx_sha_u64(&ctx, tx->write.base_pos);
  llb_tx_sha_u64(&ctx, tx->write.ticket);
  llb_tx_sha_u32(&ctx, tx->write.reserved_tokens);
  llb_tx_sha_u64(&ctx, tx->write.staged_premise_mask);
  llb_tx_sha_u64(&ctx, tx->premise_mask);
  llb_tx_sha_u32(&ctx, tx->key.accepted_prefix);
  llb_tx_sha_u32(&ctx, (uint32_t)tx->boundary_next_token);
  llb_tx_sha_u64(&ctx, tx->rng_counter);
  llb_tx_sha_cid(&ctx, &tx->key.tape_cid);
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_prep_objs_seal(const LlbOmegaTx* tx, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.prep_objs.v2", 18u);
  llb_tx_hash_owner(&ctx, &tx->key.owner);
  llb_tx_sha_cid(&ctx, &tx->prev_commit);
  llb_tx_sha_cid(&ctx, &tx->gdn_base);
  llb_tx_sha_cid(&ctx, &tx->gdn_after);
  llb_tx_sha_cid(&ctx, &tx->next_ev);
  llb_tx_sha_cid(&ctx, &tx->gdn_base_obj_cid);
  llb_tx_sha_cid(&ctx, &tx->gdn_log_obj_cid);
  llb_tx_sha_cid(&ctx, &tx->kv_obj_cid);
  llb_tx_sha_cid(&ctx, &tx->merged_ev_obj_cid);
  llb_tx_sha_cid(&ctx, &tx->registry_obj_cid);
  llb_tx_sha_cid(&ctx, &tx->redo_fs_obj_cid);
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_plan_payload_cid(const LlbOmegaTx* tx, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.plan_res.v2", 17u);
  llb_tx_sha_cid(&ctx, &tx->plan_trace);
  llb_tx_sha_cid(&ctx, &tx->numeric_contract_cid);
  llb_tx_sha_u32(&ctx, tx->key.owner.lane);
  llb_tx_sha_u32(&ctx, tx->key.accepted_prefix);
  llb_sha256_final(&ctx, out->bytes);
}

static inline int llb_tx_compute_world_meta_cid(const LlbWorldTxn* w, LlbCid* out) {
  LlbCid staged_cid;
  if (llb_wstm_merkle_dir(w->branch_dir, staged_cid.bytes) != 0) return -1;
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.world_meta.v2", 19u);
  llb_tx_sha_u64(&ctx, w->txn_id);
  llb_tx_sha_u64(&ctx, w->base_epoch);
  llb_sha256_update(&ctx, w->base_world_cid, 32u);
  llb_tx_sha_u32(&ctx, (uint32_t)w->n_reads);
  for (int i = 0; i < w->n_reads; i++) {
    const LlbWstmReadEntry* r = &w->reads[i];
    uint32_t plen = (uint32_t)strlen(r->rel_path);
    llb_tx_sha_u32(&ctx, plen);
    llb_sha256_update(&ctx, r->rel_path, plen);
    llb_tx_sha_u32(&ctx, (uint32_t)r->is_dir_listing);
    llb_tx_sha_u32(&ctx, (uint32_t)r->expected_id.entry_type);
    llb_tx_sha_u32(&ctx, r->expected_id.mode);
    llb_tx_sha_u64(&ctx, r->expected_id.size);
    llb_sha256_update(&ctx, r->expected_id.digest, 32u);
  }
  llb_tx_sha_u32(&ctx, (uint32_t)w->n_writes);
  for (int i = 0; i < w->n_writes; i++) {
    const LlbWstmWriteEntry* we = &w->writes[i];
    uint32_t plen = (uint32_t)strlen(we->rel_path);
    llb_tx_sha_u32(&ctx, plen);
    llb_sha256_update(&ctx, we->rel_path, plen);
    llb_tx_sha_u32(&ctx, (uint32_t)we->op);
    llb_tx_sha_u32(&ctx, (uint32_t)we->base_id.entry_type);
    llb_tx_sha_u32(&ctx, we->base_id.mode);
    llb_tx_sha_u64(&ctx, we->base_id.size);
    llb_sha256_update(&ctx, we->base_id.digest, 32u);
    llb_tx_sha_u32(&ctx, (uint32_t)we->new_id.entry_type);
    llb_tx_sha_u32(&ctx, we->new_id.mode);
    llb_tx_sha_u64(&ctx, we->new_id.size);
    llb_sha256_update(&ctx, we->new_id.digest, 32u);
    uint32_t tlen = (uint32_t)strlen(we->link_target);
    llb_tx_sha_u32(&ctx, tlen);
    if (tlen > 0u) llb_sha256_update(&ctx, we->link_target, tlen);
  }
  llb_tx_sha_cid(&ctx, &staged_cid);
  llb_sha256_final(&ctx, out->bytes);
  return 0;
}

static inline void llb_tx_compute_gdn_state_cid(
    int gdn_enabled, const float* S0, size_t S0_bytes, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  if (!gdn_enabled || !S0 || S0_bytes == 0u) {
    llb_sha256_update(&ctx, "omega.gdn_absent.v1", 19u);
  } else {
    llb_sha256_update(&ctx, "omega.gdn_state.v1", 18u);
    llb_tx_sha_u64(&ctx, (uint64_t)S0_bytes);
    llb_sha256_update(&ctx, S0, S0_bytes);
  }
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_gdn_log_prefix_cid(
    int gdn_enabled, const LlbGdnDeferredConfig* cfg, const LlbGdnDeferredLog* log,
    uint32_t accepted_r, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  if (!gdn_enabled || !cfg || !log || accepted_r == 0u) {
    llb_sha256_update(&ctx, "omega.gdn_log_absent.v1", 23u);
  } else {
    size_t k_per = (size_t)cfg->n_layers * cfg->n_k_heads * cfg->head_dim * sizeof(float);
    size_t d_per = (size_t)cfg->n_layers * cfg->n_v_heads * cfg->head_dim * sizeof(float);
    size_t a_per = (size_t)cfg->n_layers * cfg->n_v_heads * sizeof(float);
    llb_sha256_update(&ctx, "omega.gdn_log_prefix.v1", 23u);
    llb_tx_sha_u32(&ctx, accepted_r);
    llb_tx_sha_u32(&ctx, cfg->n_layers);
    llb_tx_sha_u32(&ctx, cfg->n_k_heads);
    llb_tx_sha_u32(&ctx, cfg->n_v_heads);
    llb_tx_sha_u32(&ctx, cfg->head_dim);
    llb_sha256_update(&ctx, log->k_log,     (size_t)accepted_r * k_per);
    llb_sha256_update(&ctx, log->delta_log, (size_t)accepted_r * d_per);
    llb_sha256_update(&ctx, log->alpha_log, (size_t)accepted_r * a_per);
  }
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_kv_state_cid(
    uint32_t len, uint32_t stride, const int32_t* tokens, const uint8_t* kv_bytes, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.kv_state.v1", 17u);
  llb_tx_sha_u32(&ctx, len);
  llb_tx_sha_u32(&ctx, stride);
  for (uint32_t i = 0u; i < len; i++) llb_tx_sha_u32(&ctx, (uint32_t)tokens[i]);
  if (len > 0u && stride > 0u) llb_sha256_update(&ctx, kv_bytes, (size_t)len * stride);
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_commit_cid(const LlbOmegaCommitRecord* rec, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.commit.v2", 15u);
  llb_sha256_update(&ctx, rec, offsetof(LlbOmegaCommitRecord, record_cid));
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_prep_cid(const LlbOmegaPrepRecord* rec, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.prepare.v3", 16u);
  llb_sha256_update(&ctx, rec, offsetof(LlbOmegaPrepRecord, record_cid));
  llb_sha256_final(&ctx, out->bytes);
}

static inline int llb_omega_authority_eq(
    const LlbOmegaAuthorityTuple* a, const LlbOmegaAuthorityTuple* b) {
  if (!a || !b) return 0;
  return a->world_epoch == b->world_epoch &&
         a->logical_pos == b->logical_pos &&
         a->next_token  == b->next_token  &&
         a->rng_counter == b->rng_counter &&
         llb_cid_eq(&a->world_cid,         &b->world_cid) &&
         llb_cid_eq(&a->kv_root,           &b->kv_root) &&
         llb_cid_eq(&a->gdn_root,          &b->gdn_root) &&
         llb_cid_eq(&a->cont_manifest_cid, &b->cont_manifest_cid) &&
         llb_cid_eq(&a->evidence_cid,      &b->evidence_cid) &&
         llb_cid_eq(&a->registry_cid,      &b->registry_cid);
}

static inline void llb_tx_build_registry_disk(
    const LlbProofDag* dag, const LlbOmegaGoalUpdate* updates, uint32_t n_updates,
    LlbOmegaRegistryDisk* out_disk, size_t* out_bytes, LlbCid* out_cid) {
  memset(out_disk, 0, sizeof *out_disk);
  out_disk->magic   = LLB_OMEGA_REG_MAGIC;
  out_disk->n_goals = (dag && dag->n_goals <= LLB_PDAG_MAX_GOALS) ? dag->n_goals : 0u;
  for (uint32_t k = 0u; k < 5u; k++) {
    llb_checker_compute_cid(k + 1u, 1u, &out_disk->checker_cids[k]);
  }
  for (uint32_t i = 0u; i < out_disk->n_goals; i++) {
    const LlbProofGoal* g = &dag->goals[i];
    LlbOmegaGoalEntryDisk* e = &out_disk->goals[i];
    e->goal_cid          = g->goal_cid;
    e->world_cid         = g->world_cid;
    e->checker_cid       = g->checker_cid;
    e->expected_world_id = g->expected_world_id;
    e->checker_kind      = g->checker_kind;
    e->status            = g->status;
    e->discharged_claim  = g->discharged_claim;
    e->rec_spec          = g->rec_spec;
    e->cex_spec          = g->cex_spec;
    e->net_spec          = g->net_spec;
    for (uint32_t u = 0u; u < n_updates; u++) {
      if (updates[u].goal_id == i) {
        e->status = updates[u].next_status;
        if (updates[u].next_status == (uint32_t)LLB_GOAL_DISCHARGED) {
          e->discharged_claim = updates[u].claim_id;
        }
      }
    }
  }
  size_t active_bytes = offsetof(LlbOmegaRegistryDisk, goals) +
                        (size_t)out_disk->n_goals * sizeof(LlbOmegaGoalEntryDisk);
  if (out_bytes) *out_bytes = active_bytes;
  if (out_cid) {
    LlbSha256Ctx ctx;
    llb_sha256_init(&ctx);
    llb_sha256_update(&ctx, "omega.proof_registry.v2", 23u);
    llb_tx_sha_u32(&ctx, out_disk->n_goals);
    for (uint32_t k = 0u; k < 5u; k++) llb_tx_sha_cid(&ctx, &out_disk->checker_cids[k]);
    for (uint32_t i = 0u; i < out_disk->n_goals; i++) {
      const LlbOmegaGoalEntryDisk* e = &out_disk->goals[i];
      llb_tx_sha_cid(&ctx, &e->goal_cid);
      llb_tx_sha_cid(&ctx, &e->world_cid);
      llb_tx_sha_cid(&ctx, &e->checker_cid);
      llb_tx_sha_u64(&ctx, e->expected_world_id);
      llb_tx_sha_u32(&ctx, e->checker_kind);
      llb_tx_sha_u32(&ctx, e->status);
      llb_tx_sha_u64(&ctx, e->discharged_claim);
      if (e->checker_kind == (uint32_t)LLB_CHK_RECURRENCE_CERT) {
        LlbCid sc;
        llb_recurrence_goal_compute_cid(&e->rec_spec, &sc);
        llb_tx_sha_cid(&ctx, &sc);
      } else if (e->checker_kind == (uint32_t)LLB_CHK_COUNTEREXAMPLE_REFUTE) {
        LlbCid sc;
        llb_counterexample_goal_compute_cid(&e->cex_spec, &sc);
        llb_tx_sha_cid(&ctx, &sc);
      } else if (e->checker_kind == (uint32_t)LLB_CHK_NETWORK_CORRECT ||
                 e->checker_kind == (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE) {
        LlbCid sc;
        llb_network_goal_compute_cid(&e->net_spec, &sc);
        llb_tx_sha_cid(&ctx, &sc);
        uint16_t nc = (e->net_spec.n_comps <= LLB_NET_MAX_COMPS) ? e->net_spec.n_comps : (uint16_t)LLB_NET_MAX_COMPS;
        llb_tx_sha_u32(&ctx, (uint32_t)nc);
        if (nc > 0u) llb_sha256_update(&ctx, e->net_spec.comps_ij, (size_t)nc * 2u);
      }
    }
    llb_sha256_final(&ctx, out_cid->bytes);
  }
}

static inline void llb_tx_compute_ev_and_reg_payload_cid(
    const LlbCid* problem_cid, const LlbCid* delta_ev_cid, const LlbCid* reg_cid, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.ev_reg_res.v3", 19u);
  llb_tx_sha_cid(&ctx, problem_cid);
  llb_tx_sha_cid(&ctx, delta_ev_cid);
  llb_tx_sha_cid(&ctx, reg_cid);
  llb_sha256_final(&ctx, out->bytes);
}

static inline int llb_tx_obj_path(
    const LlbOmegaCoordinator* c, const LlbCid* cid, char* out, size_t cap) {
  char hex[65];
  llb_cid_to_hex(cid, hex);
  int n = snprintf(out, cap, "%s/%s", c->objects_dir, hex);
  return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static inline int llb_tx_obj_put(
    const LlbOmegaCoordinator* c, const void* data, size_t len,
    LlbCid* out_cid, uint64_t* io_written_bytes) {
  llb_cid_from_domain("omega.obj.v1", data ? data : "", len, out_cid);
  char path[LLB_WSTM_MAX_FULLPATH];
  if (llb_tx_obj_path(c, out_cid, path, sizeof path) != 0) return LLB_TX_ERR_IO;
  struct stat st;
  if (lstat(path, &st) == 0) {
    // Astra Round 2B §2.2: Never trust same-size existing object without full SHA-256 verification!
    if (!S_ISREG(st.st_mode) || (size_t)st.st_size != len) return LLB_TX_ERR_SEAL;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return LLB_TX_ERR_IO;
    uint8_t* ex = (uint8_t*)malloc(len > 0u ? len : 1u);
    if (!ex) { close(fd); return LLB_TX_ERR_OOM; }
    size_t got = 0u;
    while (got < len) {
      ssize_t r = read(fd, ex + got, len - got);
      if (r < 0) { if (errno == EINTR) continue; free(ex); close(fd); return LLB_TX_ERR_IO; }
      if (r == 0) break;
      got += (size_t)r;
    }
    close(fd);
    LlbCid actual;
    if (got != len) { free(ex); return LLB_TX_ERR_SEAL; }
    llb_cid_from_domain("omega.obj.v1", ex, len, &actual);
    free(ex);
    return llb_cid_eq(&actual, out_cid) ? LLB_TX_OK : LLB_TX_ERR_SEAL;
  }
  if (errno != ENOENT) return LLB_TX_ERR_IO;
  if (llb_wstm_write_file_atomic(path, data ? data : "", len, 0600u) != 0) return LLB_TX_ERR_IO;
  if (io_written_bytes) *io_written_bytes += (uint64_t)len;
  return LLB_TX_OK;
}

static inline int llb_tx_obj_get(
    const LlbOmegaCoordinator* c, const LlbCid* cid, void** out_buf, size_t* out_len) {
  char path[LLB_WSTM_MAX_FULLPATH];
  if (llb_tx_obj_path(c, cid, path, sizeof path) != 0) return LLB_TX_ERR_IO;
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return LLB_TX_ERR_IO;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    close(fd);
    return LLB_TX_ERR_IO;
  }
  size_t sz = (size_t)st.st_size;
  uint8_t* buf = (uint8_t*)malloc(sz > 0u ? sz : 1u);
  if (!buf) { close(fd); return LLB_TX_ERR_OOM; }
  size_t got = 0u;
  while (got < sz) {
    ssize_t r = read(fd, buf + got, sz - got);
    if (r < 0) { if (errno == EINTR) continue; free(buf); close(fd); return LLB_TX_ERR_IO; }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(fd);
  if (got != sz) { free(buf); return LLB_TX_ERR_IO; }
  LlbCid actual;
  llb_cid_from_domain("omega.obj.v1", buf, sz, &actual);
  if (!llb_cid_eq(&actual, cid)) { free(buf); return LLB_TX_ERR_SEAL; }
  *out_buf = buf;
  *out_len = sz;
  return LLB_TX_OK;
}

static inline int llb_tx_commit_path(
    const LlbOmegaCoordinator* c, uint64_t epoch, char* out, size_t cap) {
  int n = snprintf(out, cap, "%s/%020llu.commit", c->commits_dir, (unsigned long long)epoch);
  return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static inline int llb_tx_read_commit_file(const char* path, LlbOmegaCommitRecord* out) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != (off_t)sizeof(*out)) {
    close(fd);
    return -1;
  }
  size_t need = sizeof(*out), got = 0u;
  uint8_t* dst = (uint8_t*)out;
  while (got < need) {
    ssize_t r = read(fd, dst + got, need - got);
    if (r < 0) { if (errno == EINTR) continue; close(fd); return -1; }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(fd);
  if (got != need || out->magic != LLB_OMEGA_COMMIT_MAGIC ||
      out->version != LLB_OMEGA_COMMIT_VERSION || out->next_epoch == 0ULL) return -1;
  LlbCid exp;
  llb_tx_compute_commit_cid(out, &exp);
  return llb_cid_eq(&exp, &out->record_cid) ? 0 : -1;
}

// Astra Round 2 §2.4 & §2.6: Validate contiguous commit chain 1..max_epoch AND predecessor CIDs!
static inline int llb_tx_find_latest_commit(
    const LlbOmegaCoordinator* c, LlbOmegaCommitRecord* out, int* out_found) {
  *out_found = 0;
  DIR* d = opendir(c->commits_dir);
  if (!d) return (errno == ENOENT) ? 0 : -1;
  struct dirent* de;
  uint64_t max_ep = 0ULL;
  uint64_t count  = 0ULL;
  while ((de = readdir(d)) != NULL) {
    size_t nl = strlen(de->d_name);
    if (nl != 27u || strcmp(de->d_name + 20u, ".commit") != 0) continue;
    char full[LLB_WSTM_MAX_FULLPATH];
    if (snprintf(full, sizeof full, "%s/%s", c->commits_dir, de->d_name) >= (int)sizeof full) {
      closedir(d);
      return -1;
    }
    LlbOmegaCommitRecord cur;
    if (llb_tx_read_commit_file(full, &cur) != 0) {
      closedir(d);
      return -1;
    }
    count++;
    if (cur.next_epoch > max_ep) max_ep = cur.next_epoch;
  }
  closedir(d);
  if (count == 0ULL) return 0;
  if (count != max_ep) return -1; // Missing or duplicate epoch in commit chain!

  LlbOmegaCommitRecord prev;
  memset(&prev, 0, sizeof prev);
  for (uint64_t ep = 1ULL; ep <= max_ep; ep++) {
    char cpath[LLB_WSTM_MAX_FULLPATH];
    LlbOmegaCommitRecord cur;
    if (llb_tx_commit_path(c, ep, cpath, sizeof cpath) != 0 ||
        llb_tx_read_commit_file(cpath, &cur) != 0) return -1;
    if (cur.next_epoch != ep || cur.prev_epoch != ep - 1ULL) return -1;
    if (ep == 1ULL) {
      if (!llb_cid_is_zero(&cur.prev_commit_cid)) return -1;
    } else {
      if (!llb_cid_eq(&cur.prev_commit_cid, &prev.record_cid) ||
          !llb_cid_eq(&cur.base_world_cid, &prev.target_world_cid)) {
        return -1;
      }
    }
    prev = cur;
  }
  *out = prev;
  *out_found = 1;
  return 0;
}

static inline int llb_tx_read_prep_file(const char* path, LlbOmegaPrepRecord* out, int* out_exists) {
  *out_exists = 0;
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return (errno == ENOENT) ? 0 : -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != (off_t)sizeof(*out)) {
    close(fd);
    return -1;
  }
  ssize_t r = read(fd, out, sizeof *out);
  close(fd);
  if (r != (ssize_t)sizeof(*out) || out->magic != LLB_OMEGA_PREP_MAGIC) return -1;
  LlbCid exp;
  llb_tx_compute_prep_cid(out, &exp);
  if (!llb_cid_eq(&exp, &out->record_cid)) return -1;
  *out_exists = 1;
  return 0;
}

static inline int llb_tx_check_fault(LlbOmegaCoordinator* c, LlbOmegaFaultPoint pt) {
  if (c && c->fault_point == pt && !c->fault_fired) {
    c->fault_fired = 1;
    if (c->fault_sigkill) raise(SIGKILL);
    return LLB_TX_ERR_FAULT_INJECTED;
  }
  return LLB_TX_OK;
}

// ============================================================================
// 2. Branch GDN /dev/shm Tracking, Immutable Snapshots & Redo FS Helpers
// ============================================================================

static inline size_t llb_tx_gdn_shm_total_bytes(
    const LlbGdnDeferredConfig* cfg, uint64_t* k_off, uint64_t* d_off, uint64_t* a_off) {
  size_t M = cfg->max_m, nl = cfg->n_layers, nk = cfg->n_k_heads, nv = cfg->n_v_heads, hd = cfg->head_dim;
  size_t k_sz = M * nl * nk * hd * sizeof(float);
  size_t d_sz = M * nl * nv * hd * sizeof(float);
  size_t a_sz = M * nl * nv * sizeof(float);
  if (k_off) *k_off = 0ULL;
  if (d_off) *d_off = (uint64_t)k_sz;
  if (a_off) *a_off = (uint64_t)(k_sz + d_sz);
  return k_sz + d_sz + a_sz;
}

// Astra Round 2C P0.2: Atomic write+fsync+rename `shm_*.list` (NEVER O_TRUNC in place!)
// paired with a dedicated per-coordinator flock-held `shm_*.lock` so live siblings are untouched!
static inline int llb_tx_write_shm_list_atomic(
    const LlbOmegaCoordinator* c, const char* extra_shm_name) {
  if (!c || c->shm_track_fd < 0 || !c->open_shm_path[0]) return LLB_TX_ERR_IO;
  char buf[(LLB_OMEGA_TX_MAX_SLOTS + 1u) * 112u];
  size_t off = 0u;
  for (uint32_t i = 0u; i < c->n_slots; i++) {
    const LlbOmegaTx* s = c->slots[i];
    if (s && s->gdn_shm_mapped && s->gdn_shm_name[0]) {
      if (extra_shm_name && strcmp(s->gdn_shm_name, extra_shm_name) == 0) continue;
      int n = snprintf(buf + off, sizeof(buf) - off, "%s\n", s->gdn_shm_name);
      if (n <= 0 || (size_t)n >= sizeof(buf) - off) return LLB_TX_ERR_IO;
      off += (size_t)n;
    }
  }
  if (extra_shm_name && extra_shm_name[0] == '/') {
    int n = snprintf(buf + off, sizeof(buf) - off, "%s\n", extra_shm_name);
    if (n <= 0 || (size_t)n >= sizeof(buf) - off) return LLB_TX_ERR_IO;
    off += (size_t)n;
  }
  if (off == 0u) {
    if ((unlink(c->open_shm_path) != 0 && errno != ENOENT) ||
        llb_wstm_fsync_dir(c->prepared_dir) != 0) return LLB_TX_ERR_IO;
    return LLB_TX_OK;
  }
  return (llb_wstm_write_file_atomic(c->open_shm_path, buf, off, 0600u) == 0)
             ? LLB_TX_OK
             : LLB_TX_ERR_IO;
}

static inline int llb_tx_register_shm_precreate(
    const LlbOmegaCoordinator* c, const char* shm_name) {
  if (!shm_name || shm_name[0] != '/') return LLB_TX_ERR_IO;
  return llb_tx_write_shm_list_atomic(c, shm_name);
}

static inline void llb_tx_sync_open_shm_list(const LlbOmegaCoordinator* c) {
  if (!c || c->shm_track_fd < 0) return;
  (void)llb_tx_write_shm_list_atomic(c, NULL);
}

// Astra Round 2D P0.2: Fail closed on ANY open/stat/read/shm_unlink error on orphan `shm_*.list`!
// NEVER unlink `.list` (or its sibling `.lock`) unless reading & reaping succeeded or file is ENOENT!
static inline int llb_tx_unlink_shm_list_file(const char* list_path) {
  int fd = open(list_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) {
    return (errno == ENOENT) ? LLB_TX_OK : LLB_TX_ERR_IO;
  }
  struct stat st;
  char rbuf[(LLB_OMEGA_TX_MAX_SLOTS + 1u) * 112u + 1u];
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
      (size_t)st.st_size >= sizeof(rbuf)) {
    close(fd);
    return LLB_TX_ERR_IO;
  }
  size_t want = (size_t)st.st_size;
  size_t got = 0u;
  while (got < want) {
    ssize_t rn = read(fd, rbuf + got, want - got);
    if (rn < 0) {
      if (errno == EINTR) continue;
      close(fd);
      return LLB_TX_ERR_IO;
    }
    if (rn == 0) {
      close(fd);
      return LLB_TX_ERR_IO;
    }
    got += (size_t)rn;
  }
  close(fd);
  rbuf[got] = '\0';
  char* cur = rbuf;
  while (*cur) {
    char* nl = strchr(cur, '\n');
    if (nl) *nl = '\0';
    if (cur[0] == '/') {
      if (shm_unlink(cur) != 0 && errno != ENOENT) return LLB_TX_ERR_IO;
    }
    if (!nl) break;
    cur = nl + 1;
  }
  if (unlink(list_path) != 0 && errno != ENOENT) return LLB_TX_ERR_IO;
  return LLB_TX_OK;
}

// Astra Round 2D P0.2: Acquire per-coordinator `shm_*.lock` under `world.lock` AND verify
// post-flock inode identity (`st_nlink > 0` && `fstat == lstat`) so a concurrent reaper can
// NEVER unlink our lock inode before we lock it!
static inline int llb_tx_acquire_shm_lock_locked(LlbOmegaCoordinator* c) {
  if (!c || !c->shm_lock_path[0] || !c->prepared_dir[0]) return LLB_TX_ERR_IO;
  for (int attempt = 0; attempt < 4; attempt++) {
    int fd = open(c->shm_lock_path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return LLB_TX_ERR_IO;
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
      close(fd);
      return LLB_TX_ERR_IO;
    }
    struct stat fst, pst;
    if (fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode) && lstat(c->shm_lock_path, &pst) == 0 &&
        S_ISREG(pst.st_mode) && fst.st_nlink > 0 &&
        fst.st_dev == pst.st_dev && fst.st_ino == pst.st_ino) {
      if (llb_wstm_fsync_dir(c->prepared_dir) != 0) {
        (void)unlink(c->shm_lock_path);
        flock(fd, LOCK_UN);
        close(fd);
        return LLB_TX_ERR_IO;
      }
      c->shm_track_fd = fd;
      return LLB_TX_OK;
    }
    flock(fd, LOCK_UN);
    close(fd);
  }
  return LLB_TX_ERR_IO;
}

static inline void llb_tx_release_shm_lock(LlbOmegaCoordinator* c) {
  if (!c || c->shm_track_fd < 0) return;
  if (c->open_shm_path[0]) (void)unlink(c->open_shm_path);
  if (c->shm_lock_path[0]) (void)unlink(c->shm_lock_path);
  if (c->prepared_dir[0])  (void)llb_wstm_fsync_dir(c->prepared_dir);
  flock(c->shm_track_fd, LOCK_UN);
  close(c->shm_track_fd);
  c->shm_track_fd = -1;
}

// Always called under `world.lock`! Preserves `.list` & `.lock` on any I/O or metadata failure and propagates LLB_TX_ERR_IO.
static inline int llb_tx_reap_orphan_shms(const LlbOmegaCoordinator* c) {
  if (!c || !c->prepared_dir[0]) return LLB_TX_ERR_IO;
  DIR* d = opendir(c->prepared_dir);
  if (!d) return LLB_TX_ERR_IO;
  int rc = LLB_TX_OK;
  int removed = 0;
  for (;;) {
    errno = 0;
    struct dirent* de = readdir(d);
    if (!de) {
      if (errno != 0) rc = LLB_TX_ERR_IO;
      break;
    }
    size_t nl = strlen(de->d_name);
    if (strncmp(de->d_name, "shm_", 4u) != 0 || nl < 10u || strcmp(de->d_name + nl - 5u, ".lock") != 0) {
      continue;
    }
    char lock_full[LLB_WSTM_MAX_FULLPATH];
    if (snprintf(lock_full, sizeof lock_full, "%s/%s", c->prepared_dir, de->d_name) >= (int)sizeof lock_full) {
      rc = LLB_TX_ERR_IO;
      continue;
    }
    if (c->shm_lock_path[0] && strcmp(lock_full, c->shm_lock_path) == 0) continue;
    int lfd = open(lock_full, O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (lfd < 0) {
      if (errno != ENOENT) rc = LLB_TX_ERR_IO;
      continue;
    }
    struct stat fst, pst;
    if (fstat(lfd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
      rc = LLB_TX_ERR_IO;
      close(lfd);
      continue;
    }
    // Only reap if owning coordinator is DEAD (flock LOCK_EX | LOCK_NB succeeds)!
    if (flock(lfd, LOCK_EX | LOCK_NB) != 0) {
      int ferr = errno;
      close(lfd);
      if (ferr != EWOULDBLOCK && ferr != EAGAIN) rc = LLB_TX_ERR_IO;
      continue;
    }
    if (fstat(lfd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
      rc = LLB_TX_ERR_IO;
      flock(lfd, LOCK_UN);
      close(lfd);
      continue;
    }
    if (lstat(lock_full, &pst) != 0) {
      if (errno != ENOENT) rc = LLB_TX_ERR_IO;
      flock(lfd, LOCK_UN);
      close(lfd);
      continue;
    }
    if (fst.st_nlink == 0 || fst.st_dev != pst.st_dev || fst.st_ino != pst.st_ino) {
      flock(lfd, LOCK_UN);
      close(lfd);
      continue;
    }
    if (!S_ISREG(pst.st_mode)) {
      rc = LLB_TX_ERR_IO;
      flock(lfd, LOCK_UN);
      close(lfd);
      continue;
    }
    char list_full[LLB_WSTM_MAX_FULLPATH];
    size_t stem_len = nl - 5u;
    if (snprintf(list_full, sizeof list_full, "%s/%.*s.list",
                 c->prepared_dir, (int)stem_len, de->d_name) >= (int)sizeof list_full) {
      rc = LLB_TX_ERR_IO;
      flock(lfd, LOCK_UN);
      close(lfd);
      continue;
    }
    int lrc = llb_tx_unlink_shm_list_file(list_full);
    if (lrc != LLB_TX_OK) {
      // Preserve BOTH `.list` AND `.lock` so orphan tracking is NEVER discarded on I/O failure!
      rc = lrc;
      flock(lfd, LOCK_UN);
      close(lfd);
      continue;
    }
    if (unlink(lock_full) != 0 && errno != ENOENT) {
      rc = LLB_TX_ERR_IO;
    } else {
      removed = 1;
    }
    flock(lfd, LOCK_UN);
    close(lfd);
  }
  if (closedir(d) != 0) rc = LLB_TX_ERR_IO;
  if (removed && llb_wstm_fsync_dir(c->prepared_dir) != 0) rc = LLB_TX_ERR_IO;
  return rc;
}

static inline void llb_tx_release_prep_lock(LlbOmegaTx* tx) {
  if (tx && tx->prep_owner_lock_fd >= 0) {
    flock(tx->prep_owner_lock_fd, LOCK_UN);
    close(tx->prep_owner_lock_fd);
    tx->prep_owner_lock_fd = -1;
  }
}

static inline void llb_tx_release_gdn_mem(LlbOmegaTx* tx) {
  if (!tx) return;
  if (tx->gdn_shm_ptr && tx->gdn_shm_ptr != MAP_FAILED && tx->gdn_shm_bytes > 0u) {
    munmap(tx->gdn_shm_ptr, tx->gdn_shm_bytes);
  }
  tx->gdn_shm_ptr = NULL;
  if (tx->log_fd >= 0) { close(tx->log_fd); tx->log_fd = -1; }
  if (tx->gdn_shm_name[0]) {
    (void)shm_unlink(tx->gdn_shm_name);
    tx->gdn_shm_name[0] = '\0';
  }
  free(tx->gdn_private_buf);
  tx->gdn_private_buf = NULL;
  memset(&tx->log, 0, sizeof tx->log);
  tx->gdn_shm_mapped = 0;
  tx->gdn_shm_sealed = 0;
}

static inline void llb_tx_free_slot_buffers(LlbOmegaTx* tx) {
  if (!tx) return;
  free(tx->tokens);          tx->tokens = NULL;
  free(tx->step_pred_next);  tx->step_pred_next = NULL;
  free(tx->step_rng);        tx->step_rng = NULL;
  free(tx->step_plan_trace); tx->step_plan_trace = NULL;
  free(tx->kv_rows);         tx->kv_rows = NULL;
  tx->capacity = 0u;
}

static inline int llb_tx_alloc_slot_buffers(
    LlbOmegaTx* tx, uint32_t cap, uint32_t row_stride) {
  if (!tx || cap == 0u || row_stride > LLB_OMEGA_TX_MAX_KV_ROW_STRIDE) return LLB_TX_ERR_ARG;
  llb_tx_free_slot_buffers(tx);
  tx->tokens          = (int32_t*)calloc((size_t)cap, sizeof(int32_t));
  tx->step_pred_next  = (int32_t*)calloc((size_t)cap, sizeof(int32_t));
  tx->step_rng        = (uint64_t*)calloc((size_t)cap, sizeof(uint64_t));
  tx->step_plan_trace = (LlbCid*)calloc((size_t)cap, sizeof(LlbCid));
  if (!tx->tokens || !tx->step_pred_next || !tx->step_rng || !tx->step_plan_trace) {
    llb_tx_free_slot_buffers(tx);
    return LLB_TX_ERR_OOM;
  }
  if (row_stride > 0u) {
    tx->kv_rows = (uint8_t*)calloc((size_t)cap, (size_t)row_stride);
    if (!tx->kv_rows) {
      llb_tx_free_slot_buffers(tx);
      return LLB_TX_ERR_OOM;
    }
  }
  tx->capacity = cap;
  return LLB_TX_OK;
}

static inline int llb_tx_kv_snapshot_wire_bytes(
    uint32_t len, uint32_t row_stride,
    size_t* out_tok_bytes, size_t* out_kv_bytes, size_t* out_total_bytes) {
  if (row_stride > LLB_OMEGA_TX_MAX_KV_ROW_STRIDE) return LLB_TX_ERR_ARG;
  size_t per_tok = sizeof(int32_t) + (size_t)row_stride;
  if ((size_t)len > (SIZE_MAX - 8u) / per_tok) return LLB_TX_ERR_CAPACITY;
  size_t tok_sz = (size_t)len * sizeof(int32_t);
  size_t pay_sz = (size_t)len * (size_t)row_stride;
  size_t tot_sz = 8u + (size_t)len * per_tok;
  if (out_tok_bytes)   *out_tok_bytes   = tok_sz;
  if (out_kv_bytes)    *out_kv_bytes    = pay_sz;
  if (out_total_bytes) *out_total_bytes = tot_sz;
  return LLB_TX_OK;
}

static inline int llb_tx_reserve_coord_kv(LlbOmegaCoordinator* c, uint32_t needed_len) {
  if (!c) return LLB_TX_ERR_ARG;
  if (c->history_token_cap == 0u) {
    c->history_token_cap = LLB_OMEGA_TX_DEFAULT_HISTORY_TOKENS;
  }
  if (needed_len > c->history_token_cap) return LLB_TX_ERR_CAPACITY;
  if (needed_len == 0u || needed_len <= c->kv_alloc_cap) return LLB_TX_OK;

  size_t dummy_tok = 0u, dummy_pay = 0u, dummy_tot = 0u;
  uint32_t new_cap = (c->kv_alloc_cap >= 256u) ? c->kv_alloc_cap : 256u;
  while (new_cap < needed_len) {
    if (new_cap > c->history_token_cap / 2u) {
      new_cap = c->history_token_cap;
      break;
    }
    new_cap *= 2u;
  }
  if (new_cap > c->history_token_cap) new_cap = c->history_token_cap;
  if (llb_tx_kv_snapshot_wire_bytes(new_cap, c->kv_row_stride,
                                    &dummy_tok, &dummy_pay, &dummy_tot) != LLB_TX_OK) {
    return LLB_TX_ERR_CAPACITY;
  }

  int32_t* new_tok = (int32_t*)calloc((size_t)new_cap, sizeof(int32_t));
  if (!new_tok) return LLB_TX_ERR_OOM;
  uint8_t* new_kv = NULL;
  if (c->kv_row_stride > 0u) {
    new_kv = (uint8_t*)calloc((size_t)new_cap, (size_t)c->kv_row_stride);
    if (!new_kv) {
      free(new_tok);
      return LLB_TX_ERR_OOM;
    }
  }
  if (c->kv_len > 0u && c->kv_tokens) {
    memcpy(new_tok, c->kv_tokens, (size_t)c->kv_len * sizeof(int32_t));
  }
  if (c->kv_len > 0u && c->kv_row_stride > 0u && c->kv_bytes) {
    memcpy(new_kv, c->kv_bytes, (size_t)c->kv_len * (size_t)c->kv_row_stride);
  }
  free(c->kv_tokens);
  free(c->kv_bytes);
  c->kv_tokens    = new_tok;
  c->kv_bytes     = new_kv;
  c->kv_alloc_cap = new_cap;
  return LLB_TX_OK;
}

static inline int llb_tx_alloc_combined_kv(
    const LlbOmegaCoordinator* c, const LlbOmegaTx* tx, uint32_t accepted_r,
    uint32_t* out_new_len, int32_t** out_tok, uint8_t** out_kv) {
  if (!c || !tx || !out_new_len || !out_tok || !out_kv) return LLB_TX_ERR_ARG;
  *out_new_len = 0u;
  *out_tok     = NULL;
  *out_kv      = NULL;
  uint32_t hcap = c->history_token_cap ? c->history_token_cap : LLB_OMEGA_TX_DEFAULT_HISTORY_TOKENS;
  if (c->kv_len > hcap || accepted_r > hcap - c->kv_len) return LLB_TX_ERR_CAPACITY;
  uint32_t new_kv_len = c->kv_len + accepted_r;
  size_t tok_sz = 0u, pay_sz = 0u, tot_sz = 0u;
  int wrc = llb_tx_kv_snapshot_wire_bytes(new_kv_len, c->kv_row_stride, &tok_sz, &pay_sz, &tot_sz);
  if (wrc != LLB_TX_OK) return wrc;

  int32_t* full_tok = (tok_sz > 0u) ? (int32_t*)calloc((size_t)new_kv_len, sizeof(int32_t)) : NULL;
  if (tok_sz > 0u && !full_tok) return LLB_TX_ERR_OOM;
  uint8_t* full_kv = (pay_sz > 0u) ? (uint8_t*)calloc((size_t)new_kv_len, (size_t)c->kv_row_stride) : NULL;
  if (pay_sz > 0u && !full_kv) {
    free(full_tok);
    return LLB_TX_ERR_OOM;
  }
  if (c->kv_len > 0u) {
    memcpy(full_tok, c->kv_tokens, (size_t)c->kv_len * sizeof(int32_t));
    if (c->kv_row_stride > 0u) {
      memcpy(full_kv, c->kv_bytes, (size_t)c->kv_len * (size_t)c->kv_row_stride);
    }
  }
  if (accepted_r > 0u) {
    memcpy(full_tok + c->kv_len, tx->tokens, (size_t)accepted_r * sizeof(int32_t));
    if (c->kv_row_stride > 0u) {
      memcpy(full_kv + (size_t)c->kv_len * (size_t)c->kv_row_stride, tx->kv_rows,
             (size_t)accepted_r * (size_t)c->kv_row_stride);
    }
  }
  *out_new_len = new_kv_len;
  *out_tok     = full_tok;
  *out_kv      = full_kv;
  return LLB_TX_OK;
}

static inline void llb_tx_slot_cleanup(LlbOmegaCoordinator* c, LlbOmegaTx* tx) {
  if (!tx) return;
  int had_shm = (tx->gdn_shm_mapped || tx->gdn_shm_name[0] != '\0');
  llb_tx_release_prep_lock(tx);
  llb_wstm_prepared_release(&tx->wstm_prep);
  llb_tx_release_gdn_mem(tx);
  llb_tx_free_slot_buffers(tx);
  if (tx->world.active) llb_wstm_abort(&tx->world);
  if (c && tx->write.active) (void)llb_cont_abort(&c->cont_pool, &tx->write);
  if (c && !llb_ref_is_nil(tx->child)) (void)llb_cont_drop(&c->cont_pool, tx->child);
  tx->child = llb_ref_nil();
  tx->state = TX_FREE;
  if (c && had_shm) llb_tx_sync_open_shm_list(c);
}

static inline LlbOmegaTx* llb_tx_resolve(
    LlbOmegaCoordinator* c, TxHandle h, TxState req_state, int* out_err) {
  if (!c) { if (out_err) *out_err = LLB_TX_ERR_ARG; return NULL; }
  if (c->in_doubt) { if (out_err) *out_err = LLB_TX_ERR_IN_DOUBT; return NULL; }
  if (!llb_cid_eq(&h.boot_id, &c->boot_id) || h.slot >= c->n_slots) {
    if (out_err) *out_err = LLB_TX_ERR_HANDLE;
    return NULL;
  }
  LlbOmegaTx* tx = c->slots[h.slot];
  if (!tx || tx->state == TX_FREE || tx->key.owner.generation != h.generation) {
    if (out_err) *out_err = LLB_TX_ERR_HANDLE;
    return NULL;
  }
  if (req_state != TX_FREE && tx->state != req_state) {
    if (out_err) *out_err = LLB_TX_ERR_STATE;
    return NULL;
  }
  return tx;
}

static inline int llb_tx_persist_kv_snapshot(
    const LlbOmegaCoordinator* c, uint32_t len, const int32_t* tokens,
    const uint8_t* kv_bytes, LlbCid* out_obj_cid, uint64_t* io_bytes) {
  size_t tok_sz = 0u, pay_sz = 0u, tot = 0u;
  int wrc = llb_tx_kv_snapshot_wire_bytes(len, c->kv_row_stride, &tok_sz, &pay_sz, &tot);
  if (wrc != LLB_TX_OK) return wrc;
  uint8_t* buf = (uint8_t*)malloc(tot);
  if (!buf) return LLB_TX_ERR_OOM;
  oecp2_put_u32_le(buf + 0u, len);
  oecp2_put_u32_le(buf + 4u, c->kv_row_stride);
  if (tok_sz > 0u) memcpy(buf + 8u, tokens, tok_sz);
  if (pay_sz > 0u) memcpy(buf + 8u + tok_sz, kv_bytes, pay_sz);
  int rc = llb_tx_obj_put(c, buf, tot, out_obj_cid, io_bytes);
  free(buf);
  return rc;
}

static inline int llb_tx_restore_kv_snapshot(
    LlbOmegaCoordinator* c, const LlbCid* obj_cid, const LlbCid* exp_kv_root) {
  void* raw = NULL;
  size_t sz = 0u;
  int rc = llb_tx_obj_get(c, obj_cid, &raw, &sz);
  if (rc != LLB_TX_OK) return rc;
  if (sz < 8u) { free(raw); return LLB_TX_ERR_SEAL; }
  const uint8_t* b = (const uint8_t*)raw;
  uint32_t len = oecp2_get_u32_le(b + 0u);
  uint32_t st  = oecp2_get_u32_le(b + 4u);
  uint32_t hcap = c->history_token_cap ? c->history_token_cap : LLB_OMEGA_TX_DEFAULT_HISTORY_TOKENS;
  size_t tok_sz = 0u, pay_sz = 0u, expect_sz = 0u;
  if (len > hcap || st != c->kv_row_stride ||
      llb_tx_kv_snapshot_wire_bytes(len, st, &tok_sz, &pay_sz, &expect_sz) != LLB_TX_OK ||
      sz != expect_sz) {
    free(raw);
    return LLB_TX_ERR_SEAL;
  }
  int32_t* tmp_tok = (tok_sz > 0u) ? (int32_t*)calloc((size_t)len, sizeof(int32_t)) : NULL;
  if (tok_sz > 0u && !tmp_tok) { free(raw); return LLB_TX_ERR_OOM; }
  uint8_t* tmp_kv = (pay_sz > 0u) ? (uint8_t*)calloc((size_t)len, (size_t)st) : NULL;
  if (pay_sz > 0u && !tmp_kv) { free(tmp_tok); free(raw); return LLB_TX_ERR_OOM; }
  if (tok_sz > 0u) memcpy(tmp_tok, b + 8u, tok_sz);
  if (pay_sz > 0u) memcpy(tmp_kv, b + 8u + tok_sz, pay_sz);
  free(raw);

  LlbCid check;
  llb_tx_compute_kv_state_cid(len, st, tmp_tok, tmp_kv, &check);
  if (!llb_cid_eq(&check, exp_kv_root)) {
    free(tmp_tok);
    free(tmp_kv);
    return LLB_TX_ERR_SEAL;
  }
  rc = llb_tx_reserve_coord_kv(c, len);
  if (rc != LLB_TX_OK) {
    free(tmp_tok);
    free(tmp_kv);
    return rc;
  }
  c->kv_len = len;
  if (tok_sz > 0u) memcpy(c->kv_tokens, tmp_tok, tok_sz);
  if (pay_sz > 0u) memcpy(c->kv_bytes, tmp_kv, pay_sz);
  free(tmp_tok);
  free(tmp_kv);
  c->kv_obj_cid = *obj_cid;
  return LLB_TX_OK;
}

static inline int llb_tx_apply_redo_fs(
    const LlbOmegaCoordinator* c, const LlbCid* redo_obj_cid, const LlbCid* exp_world_cid) {
  if (llb_cid_is_zero(redo_obj_cid)) {
    uint8_t cur[32];
    if (llb_wstm_merkle_dir(c->world_stm.base_dir, cur) != 0 ||
        memcmp(cur, exp_world_cid->bytes, 32u) != 0) return LLB_TX_ERR_IO;
    return LLB_TX_OK;
  }
  void* raw = NULL;
  size_t sz = 0u;
  int rc = llb_tx_obj_get(c, redo_obj_cid, &raw, &sz);
  if (rc != LLB_TX_OK) return rc;
  if (sz != sizeof(LlbOmegaRedoManifest)) { free(raw); return LLB_TX_ERR_SEAL; }
  const LlbOmegaRedoManifest* rm = (const LlbOmegaRedoManifest*)raw;
  if (rm->magic != LLB_OMEGA_REDO_MAGIC || rm->n_entries > LLB_WSTM_MAX_WRITES) {
    free(raw);
    return LLB_TX_ERR_SEAL;
  }
  int base_dfd = llb_wstm_open_root_dir(c->world_stm.base_dir);
  if (base_dfd < 0) { free(raw); return LLB_TX_ERR_IO; }

  for (uint32_t i = 0u; i < rm->n_entries; i++) {
    const LlbOmegaRedoEntry* re = &rm->entries[i];
    if (re->op == LLB_WSTM_OP_WRITE_FILE) {
      void* fbuf = NULL;
      size_t fsz = 0u;
      if (llb_tx_obj_get(c, &re->blob_cid, &fbuf, &fsz) != LLB_TX_OK || fsz != (size_t)re->size) {
        free(fbuf); close(base_dfd); free(raw); return LLB_TX_ERR_IO;
      }
      int wrc = llb_wstm_write_file_atomic_at(base_dfd, re->rel_path, fbuf, fsz, re->mode);
      free(fbuf);
      if (wrc != 0) { close(base_dfd); free(raw); return LLB_TX_ERR_IO; }
    } else if (re->op == LLB_WSTM_OP_SYMLINK) {
      if (llb_wstm_symlink_atomic_at(base_dfd, re->rel_path, re->link_target) != 0) {
        close(base_dfd); free(raw); return LLB_TX_ERR_IO;
      }
    } else if (re->op == LLB_WSTM_OP_DELETE_FILE) {
      int bpfd = -1;
      char bleaf[LLB_WSTM_MAX_PATH];
      if (llb_wstm_resolve_parent_at(base_dfd, re->rel_path, 0, &bpfd, bleaf) == 0) {
        int urc = unlinkat(bpfd, bleaf, 0);
        int sv = errno;
        int src = (urc == 0) ? fsync(bpfd) : 0;
        close(bpfd);
        if ((urc != 0 && sv != ENOENT) || src != 0) {
          close(base_dfd); free(raw); return LLB_TX_ERR_IO;
        }
      } else if (errno != ENOENT) {
        close(base_dfd); free(raw); return LLB_TX_ERR_IO;
      }
    }
  }
  uint8_t actual[32];
  int mrc = llb_wstm_merkle_dir_fd(base_dfd, actual);
  close(base_dfd);
  free(raw);
  if (mrc != 0 || memcmp(actual, exp_world_cid->bytes, 32u) != 0) return LLB_TX_ERR_SEAL;
  return LLB_TX_OK;
}

static inline int llb_tx_install_from_commit(
    LlbOmegaCoordinator* c, const LlbOmegaCommitRecord* rec) {
  int rc = llb_tx_apply_redo_fs(c, &rec->redo_fs_obj_cid, &rec->target_world_cid);
  if (rc != LLB_TX_OK) return rc;

  // Astra Round 2B §2.4: Preserve WorldSTM counters & durable post-commit abort increments!
  LlbWorldStateDisk ws, old_ws;
  memset(&ws, 0, sizeof ws);
  memset(&old_ws, 0, sizeof old_ws);
  uint64_t merged_aborts = rec->abort_count;
  if (llb_wstm_state_read_ex(&c->world_stm, &old_ws) == 0 &&
      old_ws.world_epoch == rec->next_epoch &&
      old_ws.abort_count > merged_aborts) {
    merged_aborts = old_ws.abort_count;
  }
  ws.world_epoch         = rec->next_epoch;
  ws.commit_fast_count   = rec->commit_fast_count;
  ws.commit_merged_count = rec->commit_merged_count;
  ws.abort_count         = merged_aborts;
  memcpy(ws.world_cid, rec->target_world_cid.bytes, 32u);
  if (llb_wstm_state_write(&c->world_stm, &ws) != 0) return LLB_TX_ERR_IO;
  c->commit_fast_count   = rec->commit_fast_count;
  c->commit_merged_count = rec->commit_merged_count;
  c->abort_count         = merged_aborts;

  if (llb_tx_check_fault(c, LLB_TX_FAULT_SIGKILL_DURING_REDO) != LLB_TX_OK) {
    return LLB_TX_ERR_FAULT_INJECTED;
  }

  if (c->gdn_enabled) {
    void* base_raw = NULL;
    size_t base_sz = 0u;
    rc = llb_tx_obj_get(c, &rec->gdn_base_obj_cid, &base_raw, &base_sz);
    if (rc != LLB_TX_OK || base_sz != c->gdn_S0_bytes) { free(base_raw); return LLB_TX_ERR_GDN; }
    float* tmp_S = (float*)malloc(c->gdn_S0_bytes);
    if (!tmp_S) { free(base_raw); return LLB_TX_ERR_OOM; }
    memcpy(tmp_S, base_raw, c->gdn_S0_bytes);
    free(base_raw);

    if (rec->accepted_prefix > 0u) {
      void* log_raw = NULL;
      size_t log_sz = 0u;
      rc = llb_tx_obj_get(c, &rec->gdn_log_obj_cid, &log_raw, &log_sz);
      if (rc != LLB_TX_OK) { free(tmp_S); return rc; }
      size_t k_per = (size_t)c->gdn_cfg.n_layers * c->gdn_cfg.n_k_heads * c->gdn_cfg.head_dim * sizeof(float);
      size_t d_per = (size_t)c->gdn_cfg.n_layers * c->gdn_cfg.n_v_heads * c->gdn_cfg.head_dim * sizeof(float);
      size_t a_per = (size_t)c->gdn_cfg.n_layers * c->gdn_cfg.n_v_heads * sizeof(float);
      size_t expect_log = (size_t)rec->accepted_prefix * (k_per + d_per + a_per);
      if (log_sz != expect_log) { free(log_raw); free(tmp_S); return LLB_TX_ERR_GDN; }
      LlbGdnDeferredLog rlog;
      memset(&rlog, 0, sizeof rlog);
      rlog.epoch      = rec->prev_epoch;
      rlog.max_m      = rec->accepted_prefix;
      rlog.recorded_m = rec->accepted_prefix;
      rlog.k_log      = (float*)log_raw;
      rlog.delta_log  = (float*)((uint8_t*)log_raw + (size_t)rec->accepted_prefix * k_per);
      rlog.alpha_log  = (float*)((uint8_t*)log_raw + (size_t)rec->accepted_prefix * (k_per + d_per));
      int crc = llb_gdn_def_commit_cpu(tmp_S, &rlog, rec->prev_epoch, rec->accepted_prefix, &c->gdn_cfg);
      free(log_raw);
      if (crc != 0) { free(tmp_S); return LLB_TX_ERR_GDN; }
    }
    LlbCid check_gdn;
    llb_tx_compute_gdn_state_cid(1, tmp_S, c->gdn_S0_bytes, &check_gdn);
    if (!llb_cid_eq(&check_gdn, &rec->next_gdn_root)) { free(tmp_S); return LLB_TX_ERR_SEAL; }
    memcpy(c->gdn_S0, tmp_S, c->gdn_S0_bytes);
    free(tmp_S);
    if (llb_tx_obj_put(c, c->gdn_S0, c->gdn_S0_bytes, &c->gdn_base_obj_cid, NULL) != LLB_TX_OK) {
      return LLB_TX_ERR_IO;
    }
  }

  rc = llb_tx_restore_kv_snapshot(c, &rec->kv_obj_cid, &rec->next_kv_root);
  if (rc != LLB_TX_OK) return rc;

  {
    void* ev_raw = NULL;
    size_t ev_sz = 0u;
    rc = llb_tx_obj_get(c, &rec->merged_ev_obj_cid, &ev_raw, &ev_sz);
    if (rc != LLB_TX_OK || ev_sz != sizeof(LlbEvidenceStore)) { free(ev_raw); return LLB_TX_ERR_EVIDENCE; }
    LlbCid check_ev;
    if (llb_compute_evidence_store_cid((const LlbEvidenceStore*)ev_raw, &check_ev) != OECP2_OK ||
        !llb_cid_eq(&check_ev, &rec->merged_evidence_cid)) {
      free(ev_raw);
      return LLB_TX_ERR_SEAL;
    }
    memcpy(&c->evidence_store, ev_raw, sizeof(LlbEvidenceStore));
    free(ev_raw);
    c->ev_obj_cid = rec->merged_ev_obj_cid;
  }

  // Restore canonical Proof Obligation & Checker Registry from verified immutable object!
  if (c->proof_dag) {
    void* reg_raw = NULL;
    size_t reg_sz = 0u;
    rc = llb_tx_obj_get(c, &rec->registry_obj_cid, &reg_raw, &reg_sz);
    if (rc != LLB_TX_OK || reg_sz < offsetof(LlbOmegaRegistryDisk, goals)) {
      free(reg_raw);
      return LLB_TX_ERR_EVIDENCE;
    }
    const LlbOmegaRegistryDisk* rd = (const LlbOmegaRegistryDisk*)reg_raw;
    size_t expect_reg_sz = offsetof(LlbOmegaRegistryDisk, goals) +
                           (size_t)rd->n_goals * sizeof(LlbOmegaGoalEntryDisk);
    if (rd->magic != LLB_OMEGA_REG_MAGIC || rd->n_goals > LLB_PDAG_MAX_GOALS ||
        reg_sz != expect_reg_sz) {
      free(reg_raw);
      return LLB_TX_ERR_SEAL;
    }
    LlbProofDag* tmp_dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
    if (!tmp_dag) { free(reg_raw); return LLB_TX_ERR_OOM; }
    llb_pdag_init(tmp_dag);
    for (uint32_t i = 0u; i < rd->n_goals; i++) {
      const LlbOmegaGoalEntryDisk* e = &rd->goals[i];
      uint32_t gid = 0u;
      if (llb_pdag_register_goal_common(tmp_dag, &e->goal_cid, &e->world_cid,
                                        e->expected_world_id, e->checker_kind, &gid) != LLB_PDAG_OK) {
        free(tmp_dag); free(reg_raw); return LLB_TX_ERR_SEAL;
      }
      tmp_dag->goals[gid].status           = e->status;
      tmp_dag->goals[gid].discharged_claim = e->discharged_claim;
      tmp_dag->goals[gid].rec_spec         = e->rec_spec;
      tmp_dag->goals[gid].cex_spec         = e->cex_spec;
      tmp_dag->goals[gid].net_spec         = e->net_spec;
    }
    free(reg_raw);
    LlbOmegaRegistryDisk* check_rd = (LlbOmegaRegistryDisk*)calloc(1u, sizeof(LlbOmegaRegistryDisk));
    if (!check_rd) { free(tmp_dag); return LLB_TX_ERR_OOM; }
    LlbCid check_rcid;
    llb_tx_build_registry_disk(tmp_dag, NULL, 0u, check_rd, NULL, &check_rcid);
    free(check_rd);
    if (!llb_cid_eq(&check_rcid, &rec->registry_cid)) {
      free(tmp_dag);
      return LLB_TX_ERR_SEAL;
    }
    memcpy(c->proof_dag, tmp_dag, sizeof(LlbProofDag));
    free(tmp_dag);
    c->registry_obj_cid = rec->registry_obj_cid;
  }

  LlbContinuationManifest m;
  llb_manifest_decode(rec->manifest_wire, &m);
  LlbCid mcid;
  llb_manifest_compute_cid(&m, &mcid);
  if (!llb_cid_eq(&mcid, &rec->manifest_cid)) return LLB_TX_ERR_SEAL;

  uint32_t cap = c->cont_pool.capacity ? c->cont_pool.capacity : 64u;
  llb_cont_pool_free(&c->cont_pool);
  if (llb_cont_pool_init(&c->cont_pool, cap) != LLB_CONT_OK) return LLB_TX_ERR_OOM;
  // Astra Round 2B §2.4: Pass `rec->premise_mask` as 4th arg (premise_mask, NOT next_epoch!),
  // and synchronize exact `commit_epoch`, `epoch_counter`, and `rng_counter`!
  LlbRef root_ref = llb_ref_nil();
  if (llb_cont_create_root(&c->cont_pool, rec->next_pos, rec->winning_next_token,
                           rec->premise_mask, &root_ref) != LLB_CONT_OK ||
      llb_cont_resume(&c->cont_pool, root_ref) != LLB_CONT_OK) {
    return LLB_TX_ERR_IO;
  }
  if (root_ref.slot < c->cont_pool.capacity) {
    c->cont_pool.slots[root_ref.slot].cont.rng_counter  = rec->rng_counter;
    c->cont_pool.slots[root_ref.slot].cont.commit_epoch = rec->next_epoch;
    c->cont_pool.slots[root_ref.slot].premise_mask      = rec->premise_mask;
  }
  c->cont_pool.epoch_counter = rec->next_epoch;
  c->active_manifest = m;

  c->auth.world_epoch        = rec->next_epoch;
  c->auth.logical_pos        = rec->next_pos;
  c->auth.next_token         = rec->winning_next_token;
  c->auth.rng_counter        = rec->rng_counter;
  c->auth.world_cid          = rec->target_world_cid;
  c->auth.kv_root            = rec->next_kv_root;
  c->auth.gdn_root           = rec->next_gdn_root;
  c->auth.cont_manifest_cid  = rec->manifest_cid;
  c->auth.evidence_cid       = rec->merged_evidence_cid;
  c->auth.delta_evidence_cid = rec->delta_evidence_cid;
  c->auth.registry_cid       = rec->registry_cid;
  c->auth.commit_cid         = rec->record_cid;
  return LLB_TX_OK;
}

// ============================================================================
// 3. Monotonic Work Meter Persistence & Crash Recovery (`llb_omega_tx_recover`)
// ============================================================================

// Astra Round 2C P0.2: Fail closed on any corrupt, truncated, or unreadable `work_meter.bin`!
// Returns LLB_TX_OK only if file is genuinely absent (ENOENT) or fully read and valid.
static inline int llb_tx_load_work_meter(LlbOmegaCoordinator* c) {
  int fd = open(c->work_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return (errno == ENOENT) ? LLB_TX_OK : LLB_TX_ERR_IO;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != (off_t)sizeof(LlbWorkMeter)) {
    close(fd);
    return LLB_TX_ERR_IO;
  }
  LlbWorkMeter wm;
  size_t need = sizeof wm, got = 0u;
  uint8_t* dst = (uint8_t*)&wm;
  while (got < need) {
    ssize_t r = read(fd, dst + got, need - got);
    if (r < 0) { if (errno == EINTR) continue; close(fd); return LLB_TX_ERR_IO; }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(fd);
  if (got != need) return LLB_TX_ERR_IO;
  if (wm.gpu_prefill_tokens > c->work_meter.gpu_prefill_tokens) c->work_meter.gpu_prefill_tokens = wm.gpu_prefill_tokens;
  if (wm.gpu_decode_tokens  > c->work_meter.gpu_decode_tokens)  c->work_meter.gpu_decode_tokens  = wm.gpu_decode_tokens;
  if (wm.draft_tokens       > c->work_meter.draft_tokens)       c->work_meter.draft_tokens       = wm.draft_tokens;
  if (wm.tool_calls         > c->work_meter.tool_calls)         c->work_meter.tool_calls         = wm.tool_calls;
  if (wm.wall_ns            > c->work_meter.wall_ns)            c->work_meter.wall_ns            = wm.wall_ns;
  if (wm.bytes_copied       > c->work_meter.bytes_copied)       c->work_meter.bytes_copied       = wm.bytes_copied;
  if (wm.rollbacks_recorded > c->work_meter.rollbacks_recorded) c->work_meter.rollbacks_recorded = wm.rollbacks_recorded;
  return LLB_TX_OK;
}

static inline int llb_tx_persist_work_meter_locked(LlbOmegaCoordinator* c) {
  int lrc = llb_tx_load_work_meter(c);
  if (lrc != LLB_TX_OK) return lrc;
  return (llb_wstm_write_file_atomic(c->work_path, &c->work_meter, sizeof c->work_meter, 0600u) == 0)
             ? LLB_TX_OK
             : LLB_TX_ERR_IO;
}

// Astra Round 2C P0.2: Fail closed if `world_state.bin` is missing, unreadable, or corrupt!
static inline int llb_tx_persist_abort_locked(LlbOmegaCoordinator* c) {
  LlbWorldStateDisk ws;
  if (llb_wstm_state_read_ex(&c->world_stm, &ws) != 0) return LLB_TX_ERR_IO;
  uint64_t next_ab = (ws.abort_count > c->abort_count) ? ws.abort_count : c->abort_count;
  next_ab++;
  ws.abort_count = next_ab;
  c->abort_count = next_ab;
  return (llb_wstm_state_write(&c->world_stm, &ws) == 0) ? LLB_TX_OK : LLB_TX_ERR_IO;
}

static inline void llb_tx_reap_orphan_tmp_commits(const LlbOmegaCoordinator* c) {
  DIR* d = opendir(c->commits_dir);
  if (!d) return;
  int removed = 0;
  struct dirent* de;
  while ((de = readdir(d)) != NULL) {
    if (strncmp(de->d_name, ".wstm.commit.", 13u) == 0) {
      char full[LLB_WSTM_MAX_FULLPATH];
      if (snprintf(full, sizeof full, "%s/%s", c->commits_dir, de->d_name) < (int)sizeof full) {
        if (unlink(full) == 0) removed = 1;
      }
    }
  }
  closedir(d);
  if (removed) (void)llb_wstm_fsync_dir(c->commits_dir);
}

static inline int llb_omega_tx_recover_locked(LlbOmegaCoordinator* c) {
  for (uint32_t i = 0u; i < c->n_slots; i++) {
    if (c->slots[i] && c->slots[i]->state != TX_FREE) llb_tx_slot_cleanup(c, c->slots[i]);
  }
  if (llb_tx_load_work_meter(c) != LLB_TX_OK) return LLB_TX_ERR_IO;
  if (llb_tx_reap_orphan_shms(c) != LLB_TX_OK) return LLB_TX_ERR_IO;
  llb_tx_reap_orphan_tmp_commits(c);

  LlbOmegaCommitRecord latest;
  memset(&latest, 0, sizeof latest);
  int have_commit = 0;
  if (llb_tx_find_latest_commit(c, &latest, &have_commit) != 0 || !have_commit) {
    return LLB_TX_ERR_IO;
  }

  LlbOmegaPrepRecord prep;
  memset(&prep, 0, sizeof prep);
  int have_prep = 0;
  if (llb_tx_read_prep_file(c->prep_path, &prep, &have_prep) != 0) {
    return LLB_TX_ERR_SEAL;
  }

  int rc = LLB_TX_OK;
  int live_prep_owner = 0;
  int probe_pfd = -1;
  if (have_prep && latest.next_epoch < prep.next_epoch) {
    // Astra Round 2B §2.4: Probe `active.prepare.lock` via non-blocking flock!
    // If another LIVE coordinator holds the prepare lock, DO NOT treat it as crashed!
    probe_pfd = open(c->prep_lock_path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (probe_pfd < 0) return LLB_TX_ERR_IO;
    if (flock(probe_pfd, LOCK_EX | LOCK_NB) != 0) {
      int ferr = errno;
      close(probe_pfd);
      probe_pfd = -1;
      if (ferr == EWOULDBLOCK) {
        live_prep_owner = 1;
        rc = llb_tx_install_from_commit(c, &latest);
      } else {
        return LLB_TX_ERR_IO;
      }
    } else {
      // Owner is genuinely dead -> verify journal ownership & execute UNDO via non-destructive preimages!
      struct stat jst;
      if (lstat(c->world_stm.journal_path, &jst) == 0) {
        LlbWstmJournalDisk* jnl = (LlbWstmJournalDisk*)calloc(1u, sizeof(LlbWstmJournalDisk));
        if (!jnl) { rc = LLB_TX_ERR_OOM; }
        else {
          int jfd = open(c->world_stm.journal_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
          ssize_t jr = (jfd >= 0) ? read(jfd, jnl, sizeof(*jnl)) : -1;
          if (jfd >= 0) close(jfd);
          LlbCid actual_jcid;
          if (jr != (ssize_t)sizeof(*jnl) || jnl->magic != LLB_WSTM_JOURNAL_MAGIC) {
            rc = LLB_TX_ERR_SEAL;
          } else {
            llb_cid_from_domain("omega.wstm_journal.v1", jnl, sizeof(*jnl), &actual_jcid);
            if (jnl->prev_state.world_epoch != prep.prev_epoch ||
                memcmp(jnl->prev_state.world_cid, prep.prev_world_cid.bytes, 32u) != 0 ||
                !llb_cid_eq(&actual_jcid, &prep.journal_cid)) {
              rc = LLB_TX_ERR_SEAL;
            } else {
              // Astra Round 2 §2.6: True mid-UNDO SIGKILL fires AFTER entry #1 actually rolled back!
              if (c->fault_point == LLB_TX_FAULT_SIGKILL_DURING_UNDO && !c->fault_fired) {
                c->fault_fired = 1;
                if (c->fault_sigkill) c->world_stm.sigkill_during_undo_after_step = 1;
                else { free(jnl); flock(probe_pfd, LOCK_UN); close(probe_pfd); return LLB_TX_ERR_FAULT_INJECTED; }
              }
              int rrc = llb_wstm_journal_rollback_locked(&c->world_stm, jnl);
              c->world_stm.sigkill_during_undo_after_step = 0;
              if (rrc != 0) rc = LLB_TX_ERR_IO;
            }
          }
          free(jnl);
        }
      }
      if (rc == LLB_TX_OK) rc = llb_tx_install_from_commit(c, &latest);
    }
  } else {
    // POST-DECISION CRASH OR CLEAN REOPEN -> IDEMPOTENT REDO to `latest`!
    rc = llb_tx_install_from_commit(c, &latest);
  }

  if (rc == LLB_TX_OK && !live_prep_owner) {
    if (have_prep) {
      if (prep.shm_name[0]) (void)shm_unlink(prep.shm_name);
      if ((unlink(c->prep_path) != 0 && errno != ENOENT) ||
          llb_wstm_fsync_dir(c->prepared_dir) != 0) {
        if (probe_pfd >= 0) { flock(probe_pfd, LOCK_UN); close(probe_pfd); }
        return LLB_TX_ERR_IO;
      }
    }
    if (llb_wstm_retire_dir_durable(c->world_stm.meta_dir, c->world_stm.journal_dir) != 0) {
      if (probe_pfd >= 0) { flock(probe_pfd, LOCK_UN); close(probe_pfd); }
      return LLB_TX_ERR_IO;
    }
    c->in_doubt = 0;
  } else if (rc == LLB_TX_OK && live_prep_owner) {
    c->in_doubt = 0;
  }
  if (probe_pfd >= 0) { flock(probe_pfd, LOCK_UN); close(probe_pfd); }
  return rc;
}

static inline int llb_omega_tx_recover(LlbOmegaCoordinator* c) {
  if (!c) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int lfd = llb_wstm_lock_raw(&c->world_stm);
  if (lfd < 0) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IO; }
  int rc = llb_omega_tx_recover_locked(c);
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline void llb_omega_coord_close(LlbOmegaCoordinator* c);

static inline int llb_omega_coord_open_or_init(
    LlbOmegaCoordinator* c, const LlbOmegaCoordConfig* cfg) {
  if (!c || !cfg || !cfg->base_dir || !cfg->meta_dir) return LLB_TX_ERR_ARG;
  memset(c, 0, sizeof *c);
  c->shm_track_fd = -1;
  if (pthread_mutex_init(&c->mu, NULL) != 0) return LLB_TX_ERR_IO;
  c->mu_init = 1;

  {
    static uint64_t s_boot_seq = 0ULL;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    LlbSha256Ctx ctx;
    llb_sha256_init(&ctx);
    llb_sha256_update(&ctx, "omega.boot.v1", 13u);
    llb_tx_sha_u64(&ctx, (uint64_t)getpid());
    llb_tx_sha_u64(&ctx, (uint64_t)ts.tv_sec);
    llb_tx_sha_u64(&ctx, (uint64_t)ts.tv_nsec);
    llb_tx_sha_u64(&ctx, ++s_boot_seq);
    llb_sha256_final(&ctx, c->boot_id.bytes);
  }
  c->next_gen = 1ULL;
  c->backend  = cfg->backend ? cfg->backend : LLB_TX_BACKEND_HYBRID_W4;
  c->branch_token_cap = cfg->branch_token_cap ? cfg->branch_token_cap : LLB_OMEGA_TX_DEFAULT_BRANCH_TOKENS;
  c->history_token_cap = cfg->history_token_cap ? cfg->history_token_cap : LLB_OMEGA_TX_DEFAULT_HISTORY_TOKENS;
  if (c->branch_token_cap == 0u || c->history_token_cap < c->branch_token_cap ||
      c->history_token_cap > LLB_OMEGA_TX_MAX_HISTORY_TOKENS ||
      cfg->initial_pos > c->history_token_cap ||
      cfg->kv_row_stride > LLB_OMEGA_TX_MAX_KV_ROW_STRIDE) {
    llb_omega_coord_close(c);
    return LLB_TX_ERR_ARG;
  }
  if (cfg->kv_row_stride > 0u) {
    c->kv_row_stride = cfg->kv_row_stride;
  } else if (c->backend == LLB_TX_BACKEND_GEMMA_KV || cfg->allow_zero_kv_stride) {
    c->kv_row_stride = 0u;
  } else {
    c->kv_row_stride = 16u;
  }
  llb_cid_from_domain("omega.numeric.v1", &c->backend, sizeof c->backend, &c->numeric_contract_cid);

  if (llb_wstm_bind_paths(&c->world_stm, cfg->base_dir, cfg->meta_dir, cfg->preferred_cow_mode) != 0) {
    llb_omega_coord_close(c);
    return LLB_TX_ERR_IO;
  }
  c->world_stm.coordinated_mode = 1;

  if (llb_wstm_cat_path(c->objects_dir,    sizeof c->objects_dir,    cfg->meta_dir, "/objects") != 0 ||
      llb_wstm_cat_path(c->commits_dir,    sizeof c->commits_dir,    cfg->meta_dir, "/commits") != 0 ||
      llb_wstm_cat_path(c->prepared_dir,   sizeof c->prepared_dir,   cfg->meta_dir, "/prepared") != 0 ||
      llb_wstm_cat_path(c->prep_path,      sizeof c->prep_path,      cfg->meta_dir, "/prepared/active.prepare") != 0 ||
      llb_wstm_cat_path(c->prep_lock_path, sizeof c->prep_lock_path, cfg->meta_dir, "/prepared/active.prepare.lock") != 0 ||
      llb_wstm_cat_path(c->work_path,      sizeof c->work_path,      cfg->meta_dir, "/work_meter.bin") != 0) {
    llb_omega_coord_close(c);
    return LLB_TX_ERR_IO;
  }
  if (llb_wstm_mkdir_p(c->objects_dir) != 0 ||
      llb_wstm_mkdir_p(c->commits_dir) != 0 ||
      llb_wstm_mkdir_p(c->prepared_dir) != 0) {
    llb_omega_coord_close(c);
    return LLB_TX_ERR_IO;
  }
  if (snprintf(c->shm_lock_path, sizeof c->shm_lock_path, "%s/shm_%ld_%02x%02x%02x%02x.lock",
               c->prepared_dir, (long)getpid(),
               c->boot_id.bytes[0], c->boot_id.bytes[1],
               c->boot_id.bytes[2], c->boot_id.bytes[3]) >= (int)sizeof c->shm_lock_path ||
      snprintf(c->open_shm_path, sizeof c->open_shm_path, "%s/shm_%ld_%02x%02x%02x%02x.list",
               c->prepared_dir, (long)getpid(),
               c->boot_id.bytes[0], c->boot_id.bytes[1],
               c->boot_id.bytes[2], c->boot_id.bytes[3]) >= (int)sizeof c->open_shm_path) {
    llb_omega_coord_close(c);
    return LLB_TX_ERR_IO;
  }

  if (llb_cont_pool_init(&c->cont_pool, cfg->cont_capacity ? cfg->cont_capacity : 64u) != LLB_CONT_OK) {
    llb_omega_coord_close(c);
    return LLB_TX_ERR_OOM;
  }
  llb_work_meter_init(&c->work_meter, 0ULL, 0ULL, 0ULL);
  llb_ev_store_init(&c->evidence_store);
  c->proof_dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
  if (!c->proof_dag) { llb_omega_coord_close(c); return LLB_TX_ERR_OOM; }
  llb_pdag_init(c->proof_dag);

  {
    int32_t hw_workers = (int32_t)(cfg->hogwild_n_workers ? cfg->hogwild_n_workers : 4u);
    int32_t hw_mask    = (c->backend == LLB_TX_BACKEND_GEMMA_KV) ? 0 : 2047;
    if (llb_hogwild_init(&c->hogwild, (int32_t)cfg->initial_pos, hw_workers, 64, hw_mask) != 0) {
      llb_omega_coord_close(c);
      return LLB_TX_ERR_ARG;
    }
  }

  c->gdn_enabled = cfg->gdn_enabled ? 1 : 0;
  if (c->gdn_enabled) {
    c->gdn_cfg = cfg->gdn_cfg;
    c->gdn_S0_bytes = (size_t)c->gdn_cfg.n_layers * c->gdn_cfg.n_v_heads *
                      c->gdn_cfg.head_dim * c->gdn_cfg.head_dim * sizeof(float);
    c->gdn_S0 = (float*)calloc(1u, c->gdn_S0_bytes);
    if (!c->gdn_S0) { llb_omega_coord_close(c); return LLB_TX_ERR_OOM; }
    if (cfg->initial_gdn_S0) {
      memcpy(c->gdn_S0, cfg->initial_gdn_S0, c->gdn_S0_bytes);
    } else {
      uint64_t rng = cfg->gdn_seed ? cfg->gdn_seed : 0xC6000001ULL;
      size_t n_f = c->gdn_S0_bytes / sizeof(float);
      for (size_t i = 0u; i < n_f; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        c->gdn_S0[i] = (float)((int32_t)(rng >> 40) - (1 << 23)) * 1.0e-8f;
      }
    }
  }

  c->n_slots = LLB_OMEGA_TX_MAX_SLOTS;
  for (uint32_t i = 0u; i < c->n_slots; i++) {
    c->slots[i] = (LlbOmegaTx*)calloc(1u, sizeof(LlbOmegaTx));
    if (!c->slots[i]) { llb_omega_coord_close(c); return LLB_TX_ERR_OOM; }
    c->slots[i]->log_fd = c->slots[i]->kv_fd = c->slots[i]->branch_fd = -1;
    c->slots[i]->prep_owner_lock_fd = -1;
    llb_wstm_prepared_init(&c->slots[i]->wstm_prep);
  }

  // Astra Round 2 §2.6 + Round 2D P0.2: Acquire raw `world.lock` BEFORE creating `shm_*.lock`
  // or discovering authority, serializing lock creation against concurrent orphan-shm recovery!
  int lfd = llb_wstm_lock_raw(&c->world_stm);
  if (lfd < 0) { llb_omega_coord_close(c); return LLB_TX_ERR_IO; }

  if (llb_tx_acquire_shm_lock_locked(c) != LLB_TX_OK) {
    llb_wstm_unlock(lfd);
    llb_omega_coord_close(c);
    return LLB_TX_ERR_IO;
  }

  LlbOmegaCommitRecord existing;
  int have_commit = 0;
  if (llb_tx_find_latest_commit(c, &existing, &have_commit) != 0) {
    llb_wstm_unlock(lfd);
    llb_omega_coord_close(c);
    return LLB_TX_ERR_IO;
  }
  if (have_commit) {
    int rrc = llb_omega_tx_recover_locked(c);
    llb_wstm_unlock(lfd);
    if (rrc != LLB_TX_OK) llb_omega_coord_close(c);
    return rrc;
  }

  // Genuinely new genesis workspace -> create epoch 1 atomically under `world.lock`!
  int irc = LLB_TX_OK;
  LlbOmegaCommitRecord gen;
  memset(&gen, 0, sizeof gen);
  gen.magic              = LLB_OMEGA_COMMIT_MAGIC;
  gen.version            = LLB_OMEGA_COMMIT_VERSION;
  gen.backend            = c->backend;
  gen.prev_epoch         = 0ULL;
  gen.next_epoch         = 1ULL;
  gen.prev_pos           = cfg->initial_pos;
  gen.next_pos           = cfg->initial_pos;
  gen.winning_next_token = cfg->initial_next_token;
  gen.rng_counter        = 1ULL;
  if (llb_wstm_merkle_dir(c->world_stm.base_dir, gen.target_world_cid.bytes) != 0) {
    irc = LLB_TX_ERR_IO; goto fail_genesis;
  }
  gen.base_world_cid = gen.target_world_cid;

  c->kv_len = (cfg->initial_pos <= c->history_token_cap) ? cfg->initial_pos : 0u;
  if (c->kv_len > 0u) {
    irc = llb_tx_reserve_coord_kv(c, c->kv_len);
    if (irc != LLB_TX_OK) goto fail_genesis;
    for (uint32_t i = 0u; i < c->kv_len; i++) {
      c->kv_tokens[i] = (int32_t)(100u + i);
      if (c->kv_row_stride > 0u) {
        memset(c->kv_bytes + (size_t)i * (size_t)c->kv_row_stride,
               (int)((i + 1u) & 0xffu), c->kv_row_stride);
      }
    }
  }
  llb_tx_compute_kv_state_cid(c->kv_len, c->kv_row_stride, c->kv_tokens, c->kv_bytes, &gen.next_kv_root);
  gen.prev_kv_root = gen.next_kv_root;
  if (llb_tx_persist_kv_snapshot(c, c->kv_len, c->kv_tokens, c->kv_bytes, &gen.kv_obj_cid, NULL) != LLB_TX_OK) {
    irc = LLB_TX_ERR_IO; goto fail_genesis;
  }

  llb_tx_compute_gdn_state_cid(c->gdn_enabled, c->gdn_S0, c->gdn_S0_bytes, &gen.next_gdn_root);
  gen.prev_gdn_root = gen.next_gdn_root;
  if (c->gdn_enabled) {
    if (llb_tx_obj_put(c, c->gdn_S0, c->gdn_S0_bytes, &gen.gdn_base_obj_cid, NULL) != LLB_TX_OK) {
      irc = LLB_TX_ERR_IO; goto fail_genesis;
    }
  }

  if (llb_compute_evidence_store_cid(&c->evidence_store, &gen.merged_evidence_cid) != OECP2_OK ||
      llb_tx_obj_put(c, &c->evidence_store, sizeof c->evidence_store, &gen.merged_ev_obj_cid, NULL) != LLB_TX_OK) {
    irc = LLB_TX_ERR_IO; goto fail_genesis;
  }
  gen.prev_evidence_cid  = gen.merged_evidence_cid;
  gen.delta_evidence_cid = gen.merged_evidence_cid;

  {
    LlbOmegaRegistryDisk* grd = (LlbOmegaRegistryDisk*)calloc(1u, sizeof(LlbOmegaRegistryDisk));
    if (!grd) { irc = LLB_TX_ERR_OOM; goto fail_genesis; }
    size_t grd_sz = 0u;
    llb_tx_build_registry_disk(c->proof_dag, NULL, 0u, grd, &grd_sz, &gen.registry_cid);
    int rprc = llb_tx_obj_put(c, grd, grd_sz, &gen.registry_obj_cid, NULL);
    free(grd);
    if (rprc != LLB_TX_OK) { irc = LLB_TX_ERR_IO; goto fail_genesis; }
  }

  LlbContinuationManifest gm;
  memset(&gm, 0, sizeof gm);
  gm.numeric_contract = c->numeric_contract_cid;
  gm.logical_pos      = gen.next_pos;
  gm.logical_epoch    = gen.next_epoch;
  gm.next_token       = (uint32_t)gen.winning_next_token;
  gm.workspace_root   = gen.target_world_cid;
  gm.evidence_root    = gen.merged_evidence_cid;
  gm.kv_root          = gen.next_kv_root;
  gm.recurrent_root   = gen.next_gdn_root;
  llb_bind_manifest_premises(&gm, 0ULL);
  llb_manifest_encode(&gm, gen.manifest_wire);
  llb_manifest_compute_cid(&gm, &gen.manifest_cid);
  llb_tx_compute_commit_cid(&gen, &gen.record_cid);

  char cpath[LLB_WSTM_MAX_FULLPATH];
  if (llb_tx_commit_path(c, 1ULL, cpath, sizeof cpath) != 0 ||
      llb_wstm_write_file_atomic(cpath, &gen, sizeof gen, 0600u) != 0) {
    irc = LLB_TX_ERR_IO; goto fail_genesis;
  }
  irc = llb_tx_install_from_commit(c, &gen);
  if (irc == LLB_TX_OK) irc = llb_tx_persist_work_meter_locked(c);
fail_genesis:
  llb_wstm_unlock(lfd);
  if (irc != LLB_TX_OK) llb_omega_coord_close(c);
  return irc;
}

static inline void llb_omega_coord_close(LlbOmegaCoordinator* c) {
  if (!c) return;
  for (uint32_t i = 0u; i < c->n_slots; i++) {
    if (c->slots[i]) {
      llb_tx_slot_cleanup(c, c->slots[i]);
      free(c->slots[i]);
      c->slots[i] = NULL;
    }
  }
  llb_tx_release_shm_lock(c);
  free(c->kv_tokens);  c->kv_tokens = NULL;
  free(c->kv_bytes);   c->kv_bytes = NULL;
  c->kv_alloc_cap = 0u;
  c->kv_len       = 0u;
  free(c->gdn_S0);     c->gdn_S0 = NULL;
  free(c->proof_dag);  c->proof_dag = NULL;
  llb_cont_pool_free(&c->cont_pool);
  if (c->mu_init) { pthread_mutex_destroy(&c->mu); c->mu_init = 0; }
}

// ============================================================================
// 4. Zero-Pointer Transaction API (`begin / record / freeze / prepare / publish / abort`)
// ============================================================================

static inline int llb_omega_tx_begin(
    LlbOmegaCoordinator* c, const LlbOmegaBranchSpec* spec, TxHandle* out) {
  if (!c || !spec || !out || spec->reserved_tokens == 0u) return LLB_TX_ERR_ARG;

  pthread_mutex_lock(&c->mu);
  if (c->in_doubt) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IN_DOUBT; }
  uint32_t bcap = c->branch_token_cap ? c->branch_token_cap : LLB_OMEGA_TX_DEFAULT_BRANCH_TOKENS;
  if (spec->reserved_tokens > bcap) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }

  uint32_t slot = c->n_slots;
  for (uint32_t i = 0u; i < c->n_slots; i++) {
    if (c->slots[i]->state == TX_FREE) { slot = i; break; }
  }
  if (slot >= c->n_slots) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_CAPACITY; }

  LlbOmegaTx* tx = c->slots[slot];
  llb_tx_free_slot_buffers(tx);
  memset(tx, 0, sizeof *tx);
  tx->log_fd = tx->kv_fd = tx->branch_fd = -1;
  tx->prep_owner_lock_fd = -1;
  llb_wstm_prepared_init(&tx->wstm_prep);
  if (llb_tx_alloc_slot_buffers(tx, spec->reserved_tokens, c->kv_row_stride) != LLB_TX_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_OOM;
  }

  uint64_t seq = ++c->next_seq;
  uint64_t gen = ++c->next_gen;

  tx->key.owner.parent_cont_cid = c->auth.cont_manifest_cid;
  tx->key.owner.base_world_cid  = c->auth.world_cid;
  tx->key.owner.world_epoch     = c->auth.world_epoch;
  tx->key.owner.generation      = gen;
  tx->key.owner.worker          = spec->worker;
  tx->key.owner.lane            = spec->lane;
  llb_tx_compute_tx_id(&c->boot_id, seq, &tx->key.owner.tx_id);
  llb_tx_compute_branch_id(&tx->key.owner, &tx->key.owner.branch_id);

  tx->prev_commit          = c->auth.commit_cid;
  tx->problem              = spec->problem_cid;
  tx->numeric_contract_cid = c->numeric_contract_cid;
  tx->premise_mask         = spec->premise_mask;
  tx->backend              = c->backend;
  tx->kv_row_stride        = c->kv_row_stride;
  tx->gdn_base             = c->auth.gdn_root;
  tx->boundary_next_token  = c->auth.next_token;
  tx->rng_counter          = c->auth.rng_counter;
  llb_ev_store_init(&tx->delta);
  llb_ev_store_init(&tx->next);

  tx->parent = c->cont_pool.active;
  if (llb_cont_fork(&c->cont_pool, tx->parent, &tx->child) != LLB_CONT_OK ||
      llb_cont_reserve(&c->cont_pool, tx->child, spec->reserved_tokens, &tx->write) != LLB_CONT_OK) {
    llb_tx_slot_cleanup(c, tx);
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_CAPACITY;
  }
  tx->expected_ticket           = tx->write.ticket;
  tx->write.staged_premise_mask = spec->premise_mask;

  {
    uint64_t max_phys = c->auth.logical_pos +
                        (uint64_t)spec->lane * (uint64_t)spec->reserved_tokens +
                        (uint64_t)spec->reserved_tokens;
    int32_t plan_mask = (tx->backend == LLB_TX_BACKEND_GEMMA_KV) ? 0 : 2047;
    if (c->auth.logical_pos > (uint64_t)INT32_MAX || max_phys > (uint64_t)INT32_MAX ||
        llb_kv_view_init_suffix_lane(&tx->plan.view, (int32_t)c->auth.logical_pos,
                                     (int32_t)spec->reserved_tokens, (int32_t)spec->lane,
                                     0, plan_mask) != 0) {
      llb_tx_slot_cleanup(c, tx);
      pthread_mutex_unlock(&c->mu);
      return LLB_TX_ERR_ARG;
    }
  }
  llb_cid_from_domain("omega.plan_trace.v1", tx->key.owner.branch_id.bytes, 32u, &tx->plan_trace);

  if (llb_wstm_fork(&c->world_stm, spec->worker, spec->premise_mask, &tx->world) != 0) {
    llb_tx_slot_cleanup(c, tx);
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_IO;
  }

  if (c->gdn_enabled && spec->allocate_shm_gdn) {
    tx->cfg = c->gdn_cfg;
    uint64_t k_off = 0, d_off = 0, a_off = 0;
    size_t tot = llb_tx_gdn_shm_total_bytes(&tx->cfg, &k_off, &d_off, &a_off);
    char bhex[65];
    llb_cid_to_hex(&tx->key.owner.branch_id, bhex);
    snprintf(tx->gdn_shm_name, sizeof tx->gdn_shm_name, "/llb_c6_%ld_%.16s", (long)getpid(), bhex);
    // Astra Round 2B §2.4: Durably register `/dev/shm` name BEFORE calling `shm_open()`!
    if (llb_tx_register_shm_precreate(c, tx->gdn_shm_name) != LLB_TX_OK) {
      tx->gdn_shm_name[0] = '\0';
      llb_tx_slot_cleanup(c, tx);
      pthread_mutex_unlock(&c->mu);
      return LLB_TX_ERR_IO;
    }
    (void)shm_unlink(tx->gdn_shm_name);
    int fd = shm_open(tx->gdn_shm_name, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0 || ftruncate(fd, (off_t)tot) != 0) {
      if (fd >= 0) close(fd);
      llb_tx_slot_cleanup(c, tx);
      pthread_mutex_unlock(&c->mu);
      return LLB_TX_ERR_IO;
    }
    struct stat sst;
    if (fstat(fd, &sst) != 0) {
      close(fd);
      llb_tx_slot_cleanup(c, tx);
      pthread_mutex_unlock(&c->mu);
      return LLB_TX_ERR_IO;
    }
    void* ptr = mmap(NULL, tot, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
      close(fd);
      llb_tx_slot_cleanup(c, tx);
      pthread_mutex_unlock(&c->mu);
      return LLB_TX_ERR_OOM;
    }
    tx->log_fd         = fd;
    tx->gdn_shm_ino    = sst.st_ino;
    tx->gdn_shm_bytes  = tot;
    tx->gdn_shm_ptr    = ptr;
    tx->gdn_shm_mapped = 1;
    tx->log.epoch      = c->auth.world_epoch;
    tx->log.max_m      = tx->cfg.max_m;
    tx->log.k_log      = (float*)((uint8_t*)ptr + k_off);
    tx->log.delta_log  = (float*)((uint8_t*)ptr + d_off);
    tx->log.alpha_log  = (float*)((uint8_t*)ptr + a_off);
  }

  tx->state       = TX_OPEN;
  out->boot_id    = c->boot_id;
  out->generation = gen;
  out->slot       = slot;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_tx_get_owner(
    LlbOmegaCoordinator* c, TxHandle h, TxOwner* out_owner) {
  if (!out_owner) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_FREE, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  *out_owner = tx->key.owner;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_tx_write_file(
    LlbOmegaCoordinator* c, TxHandle h, const char* rel_path,
    const void* data, size_t len, uint32_t mode) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  int rc = (llb_wstm_write_file(&tx->world, rel_path, data, len, mode) == 0) ? LLB_TX_OK : LLB_TX_ERR_IO;
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline int llb_omega_tx_read_file(
    LlbOmegaCoordinator* c, TxHandle h, const char* rel_path,
    void* buf, size_t cap, size_t* out_len) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if (llb_wstm_read_track(&tx->world, rel_path) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_IO;
  }
  int rc = LLB_TX_OK;
  if (buf && cap > 0u) {
    int bdfd = llb_wstm_open_root_dir(tx->world.branch_dir);
    int pfd = -1;
    char leaf[LLB_WSTM_MAX_PATH];
    if (bdfd < 0 || llb_wstm_resolve_parent_at(bdfd, rel_path, 0, &pfd, leaf) != 0) {
      if (bdfd >= 0) close(bdfd);
      pthread_mutex_unlock(&c->mu);
      return LLB_TX_ERR_IO;
    }
    int fd = openat(pfd, leaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    close(pfd);
    close(bdfd);
    if (fd < 0) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IO; }
    ssize_t r = read(fd, buf, cap);
    close(fd);
    if (r < 0) rc = LLB_TX_ERR_IO;
    else if (out_len) *out_len = (size_t)r;
  }
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline int llb_omega_tx_delete_file(
    LlbOmegaCoordinator* c, TxHandle h, const char* rel_path) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  int rc = (llb_wstm_delete_file(&tx->world, rel_path) == 0) ? LLB_TX_OK : LLB_TX_ERR_IO;
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline int llb_omega_tx_symlink(
    LlbOmegaCoordinator* c, TxHandle h, const char* rel_path, const char* target) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  int rc = (llb_wstm_symlink(&tx->world, rel_path, target) == 0) ? LLB_TX_OK : LLB_TX_ERR_IO;
  pthread_mutex_unlock(&c->mu);
  return rc;
}

// Astra Round 2 §2.3: Record per-step input token, boundary predicted next token, RNG counter,
// KV row, and cumulative plan digest so freeze(r) selects EXACT boundary [r-1] (never trailing M)!
static inline int llb_omega_tx_record_step_ex(
    LlbOmegaCoordinator* c, TxHandle h, int32_t input_token_id, int32_t predicted_next_token,
    const uint8_t* kv_row, uint32_t kv_row_len, uint64_t rng_counter) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if (tx->recorded_steps >= tx->write.reserved_tokens ||
      tx->recorded_steps >= tx->capacity ||
      (kv_row != NULL && kv_row_len != tx->kv_row_stride) ||
      (kv_row == NULL && kv_row_len != 0u)) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  uint32_t s = tx->recorded_steps;
  tx->tokens[s]         = input_token_id;
  tx->step_pred_next[s] = predicted_next_token;
  tx->step_rng[s]       = rng_counter;
  if (tx->kv_row_stride > 0u) {
    if (kv_row) {
      memcpy(tx->kv_rows + (size_t)s * (size_t)tx->kv_row_stride, kv_row, tx->kv_row_stride);
    } else {
      memset(tx->kv_rows + (size_t)s * (size_t)tx->kv_row_stride,
             (int)((input_token_id ^ (int32_t)s) & 0xff), tx->kv_row_stride);
    }
  }
  tx->recorded_steps++;
  (void)llb_work_charge_tokens(&c->work_meter, 0ULL, 1ULL, 0ULL);

  int is_gemma_kv   = (tx->backend == LLB_TX_BACKEND_GEMMA_KV);
  int32_t plan_mask = is_gemma_kv ? 0 : 2047;
  uint64_t cur_log  = c->auth.logical_pos + (uint64_t)s;
  if (cur_log > (uint64_t)INT32_MAX ||
      llb_kv_view_init_suffix_lane(&tx->plan.view, (int32_t)c->auth.logical_pos,
                                   (int32_t)tx->write.reserved_tokens, (int32_t)tx->key.owner.lane,
                                   (int32_t)tx->recorded_steps, plan_mask) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  tx->plan.frontier.nrows            = 1u;
  tx->plan.frontier.logical_pos[0]   = (int32_t)cur_log;
  tx->plan.frontier.physical_slot[0] = is_gemma_kv
      ? (int32_t)cur_log
      : (int32_t)((c->auth.logical_pos +
                   (uint64_t)tx->key.owner.lane * (uint64_t)tx->write.reserved_tokens +
                   (uint64_t)s) & 2047ULL);
  tx->plan.frontier.visible_rows[0]  = 1u;
  tx->plan.frontier.lane_id[0]       = (uint8_t)(tx->key.owner.lane & 7u);
  if (llb_exec_plan_validate(&tx->plan) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  LlbCid prev_pt = (s == 0u) ? tx->plan_trace : tx->step_plan_trace[s - 1u];
  LlbSha256Ctx pctx;
  llb_sha256_init(&pctx);
  llb_sha256_update(&pctx, "omega.plan_step.v2", 18u);
  llb_tx_sha_cid(&pctx, &prev_pt);
  llb_tx_sha_u32(&pctx, s);
  llb_tx_sha_u32(&pctx, (uint32_t)input_token_id);
  llb_tx_sha_u32(&pctx, (uint32_t)predicted_next_token);
  llb_tx_sha_u64(&pctx, rng_counter);
  llb_tx_sha_u32(&pctx, (uint32_t)tx->plan.frontier.logical_pos[0]);
  llb_tx_sha_u32(&pctx, (uint32_t)tx->plan.frontier.physical_slot[0]);
  llb_tx_sha_u32(&pctx, (uint32_t)tx->plan.frontier.lane_id[0]);
  llb_sha256_final(&pctx, tx->step_plan_trace[s].bytes);

  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_tx_record_step(
    LlbOmegaCoordinator* c, TxHandle h, int32_t token_id,
    const uint8_t* kv_row, uint32_t kv_row_len, uint64_t rng_counter) {
  return llb_omega_tx_record_step_ex(c, h, token_id, token_id, kv_row, kv_row_len, rng_counter);
}

// Lookup registered proof goal strictly partitioned by (goal_cid, world_cid, world_epoch)!
static inline int llb_tx_find_partitioned_goal(
    const LlbProofDag* dag, const LlbCid* goal_cid, const LlbCid* world_cid,
    uint64_t world_epoch, uint32_t* out_gid) {
  if (!dag || !goal_cid || !world_cid) return LLB_PDAG_ERR_ARG;
  for (uint32_t i = 0u; i < dag->n_goals; i++) {
    const LlbProofGoal* g = &dag->goals[i];
    if (llb_cid_eq(&g->goal_cid, goal_cid) &&
        llb_cid_eq(&g->world_cid, world_cid) &&
        g->expected_world_id == world_epoch) {
      if (out_gid) *out_gid = i;
      return LLB_PDAG_OK;
    }
  }
  return LLB_PDAG_ERR_NOT_FOUND;
}

// Astra Round 2C P0.2: Strict non-overwrite, non-duplicate world/epoch-partitioned Goal Registration!
static inline int llb_omega_coord_register_recurrence_goal(
    LlbOmegaCoordinator* c, const LlbRecurrenceGoalSpec* spec, LlbCid* out_goal_cid) {
  if (!c || !spec) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  if (c->in_doubt) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IN_DOUBT; }
  LlbCid gcid;
  llb_recurrence_goal_compute_cid(spec, &gcid);
  uint32_t gid = 0u;
  if (llb_tx_find_partitioned_goal(c->proof_dag, &gcid, &c->auth.world_cid,
                                   c->auth.world_epoch, &gid) == LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  if (llb_pdag_add_recurrence_goal(c->proof_dag, spec, &c->auth.world_cid,
                                   c->auth.world_epoch, &gid) != LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_CAPACITY;
  }
  if (out_goal_cid) *out_goal_cid = gcid;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_coord_register_counterexample_goal(
    LlbOmegaCoordinator* c, const LlbCounterexampleGoalSpec* spec, LlbCid* out_goal_cid) {
  if (!c || !spec) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  if (c->in_doubt) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IN_DOUBT; }
  LlbCid gcid;
  llb_counterexample_goal_compute_cid(spec, &gcid);
  uint32_t gid = 0u;
  if (llb_tx_find_partitioned_goal(c->proof_dag, &gcid, &c->auth.world_cid,
                                   c->auth.world_epoch, &gid) == LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  if (llb_pdag_add_counterexample_goal(c->proof_dag, spec, &c->auth.world_cid,
                                       c->auth.world_epoch, &gid) != LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_CAPACITY;
  }
  if (out_goal_cid) *out_goal_cid = gcid;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_coord_register_network_goal(
    LlbOmegaCoordinator* c, const LlbNetworkGoalSpec* spec,
    LlbCheckerKind checker_kind, LlbCid* out_goal_cid) {
  if (!c || !spec) return LLB_TX_ERR_ARG;
  if (checker_kind != LLB_CHK_NETWORK_CORRECT && checker_kind != LLB_CHK_NETWORK_COUNTEREXAMPLE) {
    return LLB_TX_ERR_ARG;
  }
  if (spec->n_comps > LLB_NET_MAX_COMPS) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  if (c->in_doubt) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IN_DOUBT; }
  LlbCid gcid;
  llb_network_goal_compute_cid(spec, &gcid);
  uint32_t gid = 0u;
  if (llb_tx_find_partitioned_goal(c->proof_dag, &gcid, &c->auth.world_cid,
                                   c->auth.world_epoch, &gid) == LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  if (llb_pdag_add_network_goal(c->proof_dag, spec, (uint32_t)checker_kind,
                                &c->auth.world_cid, c->auth.world_epoch, &gid) != LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_CAPACITY;
  }
  if (out_goal_cid) *out_goal_cid = gcid;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

// Coordinator-derived checked witness admission (ZERO caller-supplied CIDs, epochs, or specs!)
static inline int llb_omega_tx_stage_witness(
    LlbOmegaCoordinator* c, TxHandle h, const uint8_t wire[LLB_PWIT_DEFAULT_WIRE_BYTES]) {
  if (!wire) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }

  LlbProofWitnessEnvelope env;
  if (llb_pwit_decode(wire, LLB_PWIT_DEFAULT_WIRE_BYTES, &env) != LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }

  // Astra Round 2B §2.3: Strictly match (goal_cid, world_cid, expected_world_id) partition!
  uint32_t gid = 0u;
  if (!c->proof_dag || llb_cid_is_zero(&tx->problem) ||
      llb_tx_find_partitioned_goal(c->proof_dag, &tx->problem, &tx->key.owner.base_world_cid,
                                   tx->key.owner.world_epoch, &gid) != LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  const LlbProofGoal* g = &c->proof_dag->goals[gid];

  // Coordinator derives ALL bindings strictly from registered goal partition & tx ownership!
  if (!llb_cid_eq(&env.goal_cid, &g->goal_cid) ||
      !llb_cid_eq(&env.world_cid, &g->world_cid) ||
      !llb_cid_eq(&env.checker_cid, &g->checker_cid) ||
      env.hdr.epoch != g->expected_world_id ||
      env.ev.world_id != g->expected_world_id ||
      (env.ev.premise_mask & ~tx->premise_mask) != 0ULL) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }

  // Execute the registered deterministic C11 checker on the decoded witness payload!
  if (llb_pdag_check_goal_witness(g, &env) != (int)LLB_CHK_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }

  if (llb_ev_ingest(&tx->delta, &env.ev) != LLB_CONT_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }

  // Record staged goal status update (applied to c->proof_dag ONLY upon atomic publish!)
  if (tx->n_staged_goal_updates < 8u) {
    LlbOmegaGoalUpdate* gu = &tx->staged_goal_updates[tx->n_staged_goal_updates++];
    gu->goal_id     = gid;
    gu->claim_id    = env.ev.claim_id;
    gu->next_status = (env.ev.kind == (uint32_t)LLB_EV_VERIFIED_SUPPORT)
                          ? (uint32_t)LLB_GOAL_DISCHARGED
                          : (uint32_t)LLB_GOAL_REFUTED;
  }
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_tx_export_shm_gdn(
    LlbOmegaCoordinator* c, TxHandle h, LlbOmegaShmGdnDesc* out) {
  if (!out) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx || !tx->gdn_shm_mapped) {
    pthread_mutex_unlock(&c->mu);
    return tx ? LLB_TX_ERR_GDN : err;
  }
  memset(out, 0, sizeof *out);
  snprintf(out->shm_name, sizeof out->shm_name, "%s", tx->gdn_shm_name);
  out->branch_id   = tx->key.owner.branch_id;
  out->total_bytes = (uint64_t)tx->gdn_shm_bytes;
  (void)llb_tx_gdn_shm_total_bytes(&tx->cfg, &out->k_off, &out->delta_off, &out->alpha_off);
  out->max_m     = tx->cfg.max_m;
  out->n_layers  = tx->cfg.n_layers;
  out->n_k_heads = tx->cfg.n_k_heads;
  out->n_v_heads = tx->cfg.n_v_heads;
  out->head_dim  = tx->cfg.head_dim;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

// Astra Round 2 §2.5: Seal branch-bound /dev/shm GDN log into a genuinely immutable
// coordinator-private snapshot, immediately unmapping & unlinking /dev/shm so no external
// process holding a stale writable mapping can mutate GDN bytes after seal()!
static inline int llb_omega_tx_seal_shm_gdn(
    LlbOmegaCoordinator* c, TxHandle h, uint32_t recorded_m, const LlbCid* producer_branch_id) {
  if (!producer_branch_id) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if (!c->gdn_enabled || !tx->gdn_shm_mapped || tx->gdn_shm_sealed) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_GDN;
  }
  if (!llb_cid_eq(producer_branch_id, &tx->key.owner.branch_id)) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_OWNERSHIP;
  }
  if (recorded_m == 0u || recorded_m > tx->cfg.max_m) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_GDN;
  }
  struct stat sst;
  if (fstat(tx->log_fd, &sst) != 0 || sst.st_ino != tx->gdn_shm_ino ||
      (size_t)sst.st_size != tx->gdn_shm_bytes) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_OWNERSHIP;
  }

  void* priv = malloc(tx->gdn_shm_bytes);
  if (!priv) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_OOM; }
  memcpy(priv, tx->gdn_shm_ptr, tx->gdn_shm_bytes);

  // Immediately revoke & unlink shared mapping (external writers can no longer touch tx->log!)
  munmap(tx->gdn_shm_ptr, tx->gdn_shm_bytes);
  tx->gdn_shm_ptr = NULL;
  close(tx->log_fd);
  tx->log_fd = -1;
  if (tx->gdn_shm_name[0]) {
    (void)shm_unlink(tx->gdn_shm_name);
    tx->gdn_shm_name[0] = '\0';
  }
  tx->gdn_shm_mapped = 0;
  llb_tx_sync_open_shm_list(c);

  uint64_t k_off = 0, d_off = 0, a_off = 0;
  (void)llb_tx_gdn_shm_total_bytes(&tx->cfg, &k_off, &d_off, &a_off);
  tx->gdn_private_buf = priv;
  tx->log.k_log       = (float*)((uint8_t*)priv + k_off);
  tx->log.delta_log   = (float*)((uint8_t*)priv + d_off);
  tx->log.alpha_log   = (float*)((uint8_t*)priv + a_off);
  tx->log.recorded_m  = recorded_m;
  tx->log.epoch       = tx->key.owner.world_epoch;
  tx->recorded        = recorded_m;
  tx->gdn_shm_sealed  = 1;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_tx_freeze(
    LlbOmegaCoordinator* c, TxHandle h, uint32_t accepted_prefix) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if (accepted_prefix == 0u || accepted_prefix > tx->recorded_steps ||
      accepted_prefix > tx->write.reserved_tokens) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  if (c->gdn_enabled && (!tx->gdn_shm_sealed || !tx->gdn_private_buf || accepted_prefix > tx->recorded)) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_GDN;
  }

  // Astra Round 2 §2.3: Lock EXACT boundary [accepted_prefix - 1] (never trailing rejected suffix!)
  uint32_t b              = accepted_prefix - 1u;
  tx->key.accepted_prefix = accepted_prefix;
  tx->boundary_next_token = tx->step_pred_next[b];
  tx->rng_counter         = tx->step_rng[b];
  tx->plan_trace          = tx->step_plan_trace[b];
  llb_tx_compute_tape_cid(c->auth.logical_pos, accepted_prefix, tx->tokens, &tx->key.tape_cid);

  // Compute ALL 6 canonical resource seals bound to TxKey!
  LlbCid cont_p, plan_p;
  llb_tx_compute_cont_payload_cid(tx, &cont_p);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_CONT, accepted_prefix, &cont_p, &tx->cont_s);

  llb_tx_compute_plan_payload_cid(tx, &plan_p);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_PLAN, accepted_prefix, &plan_p, &tx->plan_s);

  {
    uint32_t new_kv_len = 0u;
    int32_t* full_tok   = NULL;
    uint8_t* full_kv    = NULL;
    int krc = llb_tx_alloc_combined_kv(c, tx, accepted_prefix, &new_kv_len, &full_tok, &full_kv);
    if (krc != LLB_TX_OK) {
      pthread_mutex_unlock(&c->mu);
      return krc;
    }
    llb_tx_compute_kv_state_cid(new_kv_len, c->kv_row_stride, full_tok, full_kv, &tx->kv_root);
    free(full_tok);
    free(full_kv);
    llb_tx_compute_seal(&tx->key, LLB_TX_RES_KV, (uint64_t)new_kv_len * (uint64_t)c->kv_row_stride,
                        &tx->kv_root, &tx->kv_s);
  }

  llb_tx_compute_gdn_log_prefix_cid(c->gdn_enabled, &tx->cfg, &tx->log, accepted_prefix, &tx->log_prefix);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_GDN,
                      c->gdn_enabled ? (uint64_t)tx->gdn_shm_bytes : 0ULL,
                      &tx->log_prefix, &tx->gdn_s);

  LlbCid w_meta_cid;
  if (llb_tx_compute_world_meta_cid(&tx->world, &w_meta_cid) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_IO;
  }
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_WORLD, (uint64_t)tx->world.n_writes, &w_meta_cid, &tx->world_s);

  if (llb_compute_evidence_store_cid(&tx->delta, &tx->delta_ev_cid) != OECP2_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  {
    LlbOmegaRegistryDisk* rd = (LlbOmegaRegistryDisk*)calloc(1u, sizeof(LlbOmegaRegistryDisk));
    if (!rd) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_OOM; }
    llb_tx_build_registry_disk(c->proof_dag, tx->staged_goal_updates, tx->n_staged_goal_updates,
                               rd, NULL, &tx->registry);
    free(rd);
    LlbCid ev_reg_p;
    llb_tx_compute_ev_and_reg_payload_cid(&tx->problem, &tx->delta_ev_cid, &tx->registry, &ev_reg_p);
    llb_tx_compute_seal(&tx->key, LLB_TX_RES_EVIDENCE, tx->delta.n_atoms, &ev_reg_p, &tx->ev_s);
  }

  tx->state = TX_FROZEN;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_tx_seal_matches(const TxSeal* a, const TxSeal* b) {
  return a->kind == b->kind &&
         a->length == b->length &&
         llb_cid_eq(&a->payload_cid, &b->payload_cid) &&
         llb_cid_eq(&a->seal, &b->seal);
}

// Verify ALL 6 seals + live slot ticket + write fields + prev_commit + prepared obj seal (Astra §2.2)
static inline int llb_tx_verify_all_six_seals(
    const LlbOmegaCoordinator* c, const LlbOmegaTx* tx) {
  uint32_t r = tx->key.accepted_prefix;
  if (r == 0u || r > tx->recorded_steps || r > tx->write.reserved_tokens) return LLB_TX_ERR_SEAL;
  if (!tx->write.active || tx->write.pool != &c->cont_pool ||
      tx->write.ticket != tx->expected_ticket ||
      tx->write.target.slot != tx->child.slot ||
      tx->write.target.generation != tx->child.generation ||
      tx->write.base_pos != c->auth.logical_pos ||
      tx->write.staged_premise_mask != tx->premise_mask ||
      tx->backend != c->backend ||
      !llb_cid_eq(&tx->numeric_contract_cid, &c->numeric_contract_cid) ||
      !llb_cid_eq(&tx->gdn_base, &c->auth.gdn_root) ||
      !llb_cid_eq(&tx->prev_commit, &c->auth.commit_cid)) {
    return LLB_TX_ERR_SEAL;
  }
  const LlbContinuationSlot* cs = NULL;
  if (llb_cont_resolve_slot_const(&c->cont_pool, tx->child, &cs) != LLB_CONT_OK) return LLB_TX_ERR_SEAL;
  if ((cs->cont.flags & LLB_CONT_FLAG_WRITING) == 0u ||
      cs->write_ticket != tx->write.ticket ||
      cs->cont.logical_pos != tx->write.base_pos) {
    return LLB_TX_ERR_SEAL;
  }
  // Astra Round 2C P0.1: Verify ALL prepared decision fields (`gdn_after`, `next_ev`, & 6 obj CIDs)
  // AND re-derive `next_ev` and `gdn_after` from verified base + sealed delta/log in TX_PREPARED+!
  if (tx->state == TX_FROZEN) {
    if (!llb_cid_is_zero(&tx->gdn_after) || !llb_cid_is_zero(&tx->next_ev) ||
        !llb_cid_is_zero(&tx->gdn_base_obj_cid) || !llb_cid_is_zero(&tx->gdn_log_obj_cid) ||
        !llb_cid_is_zero(&tx->kv_obj_cid) || !llb_cid_is_zero(&tx->merged_ev_obj_cid) ||
        !llb_cid_is_zero(&tx->registry_obj_cid) || !llb_cid_is_zero(&tx->redo_fs_obj_cid)) {
      return LLB_TX_ERR_SEAL;
    }
  } else if (tx->state >= TX_PREPARED) {
    LlbCid re_prep_objs, re_next_ev, re_merged_ev, re_gdn_after;
    llb_tx_compute_prep_objs_seal(tx, &re_prep_objs);
    if (!llb_cid_eq(&re_prep_objs, &tx->prep_objs_seal)) return LLB_TX_ERR_SEAL;
    if (c->gdn_enabled) {
      if (!llb_cid_eq(&tx->gdn_base_obj_cid, &c->gdn_base_obj_cid)) return LLB_TX_ERR_SEAL;
    } else {
      if (!llb_cid_is_zero(&tx->gdn_base_obj_cid)) return LLB_TX_ERR_SEAL;
    }
    if (llb_compute_evidence_store_cid(&tx->next, &re_next_ev) != OECP2_OK ||
        !llb_cid_eq(&re_next_ev, &tx->next_ev)) {
      return LLB_TX_ERR_SEAL;
    }
    {
      LlbEvidenceStore* re_ev_store = (LlbEvidenceStore*)malloc(sizeof(LlbEvidenceStore));
      if (!re_ev_store) return LLB_TX_ERR_OOM;
      *re_ev_store = c->evidence_store;
      int mrc = (llb_ev_merge(re_ev_store, &tx->delta) == LLB_CONT_OK &&
                 llb_ev_premises_valid(re_ev_store, tx->premise_mask) &&
                 llb_compute_evidence_store_cid(re_ev_store, &re_merged_ev) == OECP2_OK)
                    ? LLB_TX_OK
                    : LLB_TX_ERR_SEAL;
      free(re_ev_store);
      if (mrc != LLB_TX_OK || !llb_cid_eq(&re_merged_ev, &tx->next_ev)) return LLB_TX_ERR_SEAL;
    }
    if (c->gdn_enabled) {
      float* re_S = (float*)malloc(c->gdn_S0_bytes);
      if (!re_S) return LLB_TX_ERR_OOM;
      memcpy(re_S, c->gdn_S0, c->gdn_S0_bytes);
      int grc = llb_gdn_def_commit_cpu(re_S, &tx->log, tx->key.owner.world_epoch, r, &tx->cfg);
      if (grc == 0) llb_tx_compute_gdn_state_cid(1, re_S, c->gdn_S0_bytes, &re_gdn_after);
      free(re_S);
      if (grc != 0 || !llb_cid_eq(&re_gdn_after, &tx->gdn_after)) return LLB_TX_ERR_SEAL;
    } else {
      llb_tx_compute_gdn_state_cid(0, NULL, 0u, &re_gdn_after);
      if (!llb_cid_eq(&re_gdn_after, &tx->gdn_after)) return LLB_TX_ERR_SEAL;
    }
  }
  if (tx->boundary_next_token != tx->step_pred_next[r - 1u] ||
      tx->rng_counter         != tx->step_rng[r - 1u] ||
      !llb_cid_eq(&tx->plan_trace, &tx->step_plan_trace[r - 1u])) {
    return LLB_TX_ERR_SEAL;
  }

  // Recompute accepted tape CID
  LlbCid re_tape;
  llb_tx_compute_tape_cid(c->auth.logical_pos, r, tx->tokens, &re_tape);
  if (!llb_cid_eq(&re_tape, &tx->key.tape_cid)) return LLB_TX_ERR_SEAL;

  // 1. Continuation seal
  LlbCid re_cont_p;
  TxSeal re_cont;
  llb_tx_compute_cont_payload_cid(tx, &re_cont_p);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_CONT, r, &re_cont_p, &re_cont);
  if (!llb_tx_seal_matches(&re_cont, &tx->cont_s)) return LLB_TX_ERR_SEAL;

  // 2. Plan seal
  LlbCid re_plan_p;
  TxSeal re_plan;
  llb_tx_compute_plan_payload_cid(tx, &re_plan_p);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_PLAN, r, &re_plan_p, &re_plan);
  if (!llb_tx_seal_matches(&re_plan, &tx->plan_s)) return LLB_TX_ERR_SEAL;

  // 3. KV seal
  {
    uint32_t new_kv_len = 0u;
    int32_t* full_tok   = NULL;
    uint8_t* full_kv    = NULL;
    int krc = llb_tx_alloc_combined_kv(c, tx, r, &new_kv_len, &full_tok, &full_kv);
    if (krc != LLB_TX_OK) return krc;
    LlbCid re_kv_root;
    TxSeal re_kv;
    llb_tx_compute_kv_state_cid(new_kv_len, c->kv_row_stride, full_tok, full_kv, &re_kv_root);
    free(full_tok);
    free(full_kv);
    llb_tx_compute_seal(&tx->key, LLB_TX_RES_KV, (uint64_t)new_kv_len * (uint64_t)c->kv_row_stride,
                        &re_kv_root, &re_kv);
    if (!llb_tx_seal_matches(&re_kv, &tx->kv_s) || !llb_cid_eq(&re_kv_root, &tx->kv_root)) {
      return LLB_TX_ERR_SEAL;
    }
  }

  // 4. GDN prefix seal (verify BOTH seal AND cached `tx->log_prefix`!)
  LlbCid re_log_prefix;
  TxSeal re_gdn;
  llb_tx_compute_gdn_log_prefix_cid(c->gdn_enabled, &tx->cfg, &tx->log, r, &re_log_prefix);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_GDN,
                      c->gdn_enabled ? (uint64_t)tx->gdn_shm_bytes : 0ULL, &re_log_prefix, &re_gdn);
  if (!llb_tx_seal_matches(&re_gdn, &tx->gdn_s) || !llb_cid_eq(&re_log_prefix, &tx->log_prefix)) {
    return LLB_TX_ERR_SEAL;
  }

  // 5. World metadata + staged directory seal (binds txn_id, base_epoch, R/W sets, link_target, staged dir!)
  LlbCid re_w_meta;
  TxSeal re_ws;
  if (llb_tx_compute_world_meta_cid(&tx->world, &re_w_meta) != 0) return LLB_TX_ERR_IO;
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_WORLD, (uint64_t)tx->world.n_writes, &re_w_meta, &re_ws);
  if (!llb_tx_seal_matches(&re_ws, &tx->world_s)) return LLB_TX_ERR_SEAL;

  // 6. Evidence delta + problem + canonical proof registry seal (verify BOTH seal AND cached CIDs!)
  LlbCid re_delta_ev, re_reg_cid, re_ev_reg_p;
  TxSeal re_ev;
  if (llb_compute_evidence_store_cid(&tx->delta, &re_delta_ev) != OECP2_OK) return LLB_TX_ERR_EVIDENCE;
  LlbOmegaRegistryDisk* rd = (LlbOmegaRegistryDisk*)calloc(1u, sizeof(LlbOmegaRegistryDisk));
  if (!rd) return LLB_TX_ERR_OOM;
  llb_tx_build_registry_disk(c->proof_dag, tx->staged_goal_updates, tx->n_staged_goal_updates,
                             rd, NULL, &re_reg_cid);
  free(rd);
  llb_tx_compute_ev_and_reg_payload_cid(&tx->problem, &re_delta_ev, &re_reg_cid, &re_ev_reg_p);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_EVIDENCE, tx->delta.n_atoms, &re_ev_reg_p, &re_ev);
  if (!llb_tx_seal_matches(&re_ev, &tx->ev_s) ||
      !llb_cid_eq(&re_delta_ev, &tx->delta_ev_cid) ||
      !llb_cid_eq(&re_reg_cid, &tx->registry)) {
    return LLB_TX_ERR_SEAL;
  }

  return LLB_TX_OK;
}

static inline int llb_omega_tx_prepare(LlbOmegaCoordinator* c, TxHandle h) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_FROZEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }

  int lfd = llb_wstm_lock_raw(&c->world_stm);
  if (lfd < 0) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IO; }

  int rc = LLB_TX_OK;
  LlbWorldStateDisk cur_ws;
  LlbWorldConflict wcf;
  memset(&wcf, 0, sizeof wcf);
  LlbOmegaRedoManifest* rm = NULL;
  float* tmp_S = NULL;

  // Astra Round 2B §2.4: Acquire non-blocking live prepare-owner lock BEFORE touching active.prepare!
  {
    int pfd = open(c->prep_lock_path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (pfd < 0) { rc = LLB_TX_ERR_IO; goto out_unlock; }
    if (flock(pfd, LOCK_EX | LOCK_NB) != 0) {
      int ferr = errno;
      close(pfd);
      rc = (ferr == EWOULDBLOCK) ? LLB_TX_ERR_CONFLICT : LLB_TX_ERR_IO;
      goto out_unlock;
    }
    struct stat pst;
    if (lstat(c->prep_path, &pst) == 0) {
      flock(pfd, LOCK_UN);
      close(pfd);
      rc = LLB_TX_ERR_CONFLICT;
      goto out_unlock;
    }
    if (errno != ENOENT) {
      flock(pfd, LOCK_UN);
      close(pfd);
      rc = LLB_TX_ERR_IO;
      goto out_unlock;
    }
    tx->prep_owner_lock_fd = pfd;
  }

  // 1. Verify active continuation, epoch, predecessor commit, and base world CID
  if (tx->key.owner.world_epoch != c->auth.world_epoch ||
      !llb_cid_eq(&tx->prev_commit, &c->auth.commit_cid) ||
      !llb_cid_eq(&tx->key.owner.base_world_cid, &c->auth.world_cid) ||
      !llb_cid_eq(&tx->key.owner.parent_cont_cid, &c->auth.cont_manifest_cid)) {
    rc = LLB_TX_ERR_CONFLICT;
    goto out_unlock;
  }
  if (llb_wstm_state_read(&c->world_stm, &cur_ws) != 0 ||
      cur_ws.world_epoch != c->auth.world_epoch ||
      memcmp(cur_ws.world_cid, c->auth.world_cid.bytes, 32u) != 0) {
    rc = LLB_TX_ERR_CONFLICT;
    goto out_unlock;
  }

  // 2. Recompute and validate ALL 6 SEALS + ticket + tape + boundary [r] (Astra Round 2 §2.2!)
  rc = llb_tx_verify_all_six_seals(c, tx);
  if (rc != LLB_TX_OK) goto out_unlock;

  // 3. Recompute full GDN state on private copy -> full S0_bytes SHA-256
  if (c->gdn_enabled) {
    tmp_S = (float*)malloc(c->gdn_S0_bytes);
    if (!tmp_S) { rc = LLB_TX_ERR_OOM; goto out_unlock; }
    memcpy(tmp_S, c->gdn_S0, c->gdn_S0_bytes);
    if (llb_gdn_def_commit_cpu(tmp_S, &tx->log, tx->key.owner.world_epoch,
                               tx->key.accepted_prefix, &tx->cfg) != 0) {
      rc = LLB_TX_ERR_GDN;
      goto out_unlock;
    }
    size_t nf = c->gdn_S0_bytes / sizeof(float);
    for (size_t i = 0u; i < nf; i++) {
      if (!isfinite(tmp_S[i])) { rc = LLB_TX_ERR_GDN; goto out_unlock; }
    }
    llb_tx_compute_gdn_state_cid(1, tmp_S, c->gdn_S0_bytes, &tx->gdn_after);
    free(tmp_S);
    tmp_S = NULL;

    tx->gdn_base_obj_cid = c->gdn_base_obj_cid;
    size_t k_per = (size_t)tx->cfg.n_layers * tx->cfg.n_k_heads * tx->cfg.head_dim * sizeof(float);
    size_t d_per = (size_t)tx->cfg.n_layers * tx->cfg.n_v_heads * tx->cfg.head_dim * sizeof(float);
    size_t a_per = (size_t)tx->cfg.n_layers * tx->cfg.n_v_heads * sizeof(float);
    size_t r = tx->key.accepted_prefix;
    size_t log_tot = r * (k_per + d_per + a_per);
    uint8_t* lbuf = (uint8_t*)malloc(log_tot);
    if (!lbuf) { rc = LLB_TX_ERR_OOM; goto out_unlock; }
    memcpy(lbuf,                       tx->log.k_log,     r * k_per);
    memcpy(lbuf + r * k_per,           tx->log.delta_log, r * d_per);
    memcpy(lbuf + r * (k_per + d_per), tx->log.alpha_log, r * a_per);
    rc = llb_tx_obj_put(c, lbuf, log_tot, &tx->gdn_log_obj_cid, &tx->durable_recovery_bytes);
    free(lbuf);
    if (rc != LLB_TX_OK) goto out_unlock;
  } else {
    llb_tx_compute_gdn_state_cid(0, NULL, 0u, &tx->gdn_after);
  }

  // 4. Merge branch evidence privately -> verify premises & persist immutable merged store
  tx->next = c->evidence_store;
  if (llb_ev_merge(&tx->next, &tx->delta) != LLB_CONT_OK ||
      !llb_ev_premises_valid(&tx->next, tx->premise_mask) ||
      llb_compute_evidence_store_cid(&tx->next, &tx->next_ev) != OECP2_OK) {
    rc = LLB_TX_ERR_EVIDENCE;
    goto out_unlock;
  }
  rc = llb_tx_obj_put(c, &tx->next, sizeof tx->next, &tx->merged_ev_obj_cid, &tx->durable_recovery_bytes);
  if (rc != LLB_TX_OK) goto out_unlock;

  // Persist canonical Proof Obligation & Checker Registry object alongside merged evidence!
  {
    LlbOmegaRegistryDisk* rd = (LlbOmegaRegistryDisk*)calloc(1u, sizeof(LlbOmegaRegistryDisk));
    if (!rd) { rc = LLB_TX_ERR_OOM; goto out_unlock; }
    size_t rd_sz = 0u;
    LlbCid rd_cid;
    llb_tx_build_registry_disk(c->proof_dag, tx->staged_goal_updates, tx->n_staged_goal_updates,
                               rd, &rd_sz, &rd_cid);
    if (!llb_cid_eq(&rd_cid, &tx->registry)) { free(rd); rc = LLB_TX_ERR_SEAL; goto out_unlock; }
    rc = llb_tx_obj_put(c, rd, rd_sz, &tx->registry_obj_cid, &tx->durable_recovery_bytes);
    free(rd);
    if (rc != LLB_TX_OK) goto out_unlock;
  }

  // 5. Persist validated immutable KV snapshot object (publish installs from this immutable object!)
  {
    uint32_t new_kv_len = 0u;
    int32_t* full_tok   = NULL;
    uint8_t* full_kv    = NULL;
    rc = llb_tx_alloc_combined_kv(c, tx, tx->key.accepted_prefix, &new_kv_len, &full_tok, &full_kv);
    if (rc != LLB_TX_OK) goto out_unlock;
    rc = llb_tx_persist_kv_snapshot(c, new_kv_len, full_tok, full_kv,
                                    &tx->kv_obj_cid, &tx->durable_recovery_bytes);
    free(full_tok);
    free(full_kv);
    if (rc != LLB_TX_OK) goto out_unlock;
  }

  // 6. Stage WorldSTM validation + durable undo preimages + journal.bin
  if (llb_wstm_prepare_locked(&c->world_stm, &tx->world, &cur_ws, &tx->wstm_prep, &wcf) != 0) {
    rc = (wcf.status == LLB_WSTM_ABORT_CORRUPT_STAGING) ? LLB_TX_ERR_SEAL : LLB_TX_ERR_CONFLICT;
    goto out_unlock;
  }

  // 7. Persist immutable Redo FS manifest + content blobs
  rm = (LlbOmegaRedoManifest*)calloc(1u, sizeof(LlbOmegaRedoManifest));
  if (!rm) { rc = LLB_TX_ERR_OOM; goto fail_wstm_abort; }
  rm->magic     = LLB_OMEGA_REDO_MAGIC;
  rm->n_entries = (uint32_t)tx->world.n_writes;
  for (int i = 0; i < tx->world.n_writes; i++) {
    const LlbWstmWriteEntry* we = &tx->world.writes[i];
    LlbOmegaRedoEntry* re = &rm->entries[i];
    snprintf(re->rel_path, sizeof re->rel_path, "%s", we->rel_path);
    re->op   = we->op;
    re->mode = we->new_id.mode;
    re->size = we->new_id.size;
    if (we->op == LLB_WSTM_OP_SYMLINK) {
      snprintf(re->link_target, sizeof re->link_target, "%s", we->link_target);
    } else if (we->op == LLB_WSTM_OP_WRITE_FILE) {
      int spfd = -1;
      char sleaf[LLB_WSTM_MAX_PATH];
      if (llb_wstm_resolve_parent_at(tx->wstm_prep.branch_dfd, we->rel_path, 0, &spfd, sleaf) != 0) {
        rc = LLB_TX_ERR_IO;
        goto fail_wstm_abort;
      }
      int sfd = openat(spfd, sleaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
      close(spfd);
      if (sfd < 0) { rc = LLB_TX_ERR_IO; goto fail_wstm_abort; }
      size_t fsz = (size_t)we->new_id.size;
      uint8_t* fbuf = (uint8_t*)malloc(fsz > 0u ? fsz : 1u);
      if (!fbuf) { close(sfd); rc = LLB_TX_ERR_OOM; goto fail_wstm_abort; }
      size_t got = 0u;
      while (got < fsz) {
        ssize_t r = read(sfd, fbuf + got, fsz - got);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) break;
        got += (size_t)r;
      }
      close(sfd);
      int prc = (got == fsz) ? llb_tx_obj_put(c, fbuf, fsz, &re->blob_cid, &tx->durable_recovery_bytes)
                             : LLB_TX_ERR_IO;
      free(fbuf);
      if (prc != LLB_TX_OK) { rc = prc; goto fail_wstm_abort; }
    }
  }
  rc = llb_tx_obj_put(c, rm, sizeof(*rm), &tx->redo_fs_obj_cid, &tx->durable_recovery_bytes);
  free(rm);
  rm = NULL;
  if (rc != LLB_TX_OK) goto fail_wstm_abort;

  // 8. Persist monotonic work meter (max of disk & local) + full-sealed `active.prepare`!
  if (llb_tx_persist_work_meter_locked(c) != LLB_TX_OK) {
    rc = LLB_TX_ERR_IO;
    goto fail_wstm_abort;
  }
  llb_tx_compute_prep_objs_seal(tx, &tx->prep_objs_seal);
  {
    LlbOmegaPrepRecord pr;
    memset(&pr, 0, sizeof pr);
    pr.magic            = LLB_OMEGA_PREP_MAGIC;
    pr.prev_epoch       = c->auth.world_epoch;
    pr.next_epoch       = c->auth.world_epoch + 1ULL;
    pr.wstm_txn_id      = tx->world.txn_id;
    pr.prev_commit_cid  = c->auth.commit_cid;
    pr.tx_id            = tx->key.owner.tx_id;
    pr.branch_id        = tx->key.owner.branch_id;
    pr.prev_world_cid   = c->auth.world_cid;
    if (tx->wstm_prep.jnl) {
      llb_cid_from_domain("omega.wstm_journal.v1", tx->wstm_prep.jnl,
                          sizeof(*tx->wstm_prep.jnl), &pr.journal_cid);
    }
    pr.next_gdn_root       = tx->gdn_after;
    pr.merged_evidence_cid = tx->next_ev;
    pr.gdn_base_obj_cid    = tx->gdn_base_obj_cid;
    pr.gdn_log_obj_cid     = tx->gdn_log_obj_cid;
    pr.next_kv_obj_cid     = tx->kv_obj_cid;
    pr.next_ev_obj_cid     = tx->merged_ev_obj_cid;
    pr.next_reg_obj_cid    = tx->registry_obj_cid;
    pr.redo_fs_obj_cid     = tx->redo_fs_obj_cid;
    pr.prev_kv_obj_cid  = c->kv_obj_cid;
    pr.prev_ev_obj_cid  = c->ev_obj_cid;
    if (tx->gdn_shm_name[0]) snprintf(pr.shm_name, sizeof pr.shm_name, "%s", tx->gdn_shm_name);
    llb_tx_compute_prep_cid(&pr, &pr.record_cid);
    if (llb_wstm_write_file_atomic(c->prep_path, &pr, sizeof pr, 0600u) != 0) {
      rc = LLB_TX_ERR_IO;
      goto fail_wstm_abort;
    }
  }

  tx->state = TX_PREPARED;
  rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_PREPARE);
  goto out_unlock;

fail_wstm_abort:
  free(rm);
  if (llb_wstm_abort_prepared_locked(&c->world_stm, &tx->wstm_prep, 0) != 0) {
    c->in_doubt = 1;
    rc = LLB_TX_ERR_IO;
  } else {
    llb_tx_release_prep_lock(tx);
  }
out_unlock:
  if (rc != LLB_TX_OK && rc != LLB_TX_ERR_FAULT_INJECTED && tx->state != TX_PREPARED) {
    llb_tx_release_prep_lock(tx);
  }
  free(tmp_S);
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline uint64_t llb_tx_mono_ns(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return UINT64_MAX;
  return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

// ZERO-POINTER SINGLE-DECISION 2PC PUBLICATION (Astra Ceiling 6.0 Round 2 Hardened)
static inline int llb_omega_tx_publish_with_deadline(
    LlbOmegaCoordinator* c, TxHandle h, uint64_t deadline_mono_ns, LlbOmegaReceipt* out) {
  if (!c || !out) return LLB_TX_ERR_ARG;
  memset(out, 0, sizeof *out);

  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_PREPARED, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }

  int lfd = llb_wstm_lock_raw(&c->world_stm);
  if (lfd < 0) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IO; }

  int rc = LLB_TX_OK;
  int arc = 0;
  int world_applied = 0;
  int tmp_created = 0;
  uint64_t pub_mono_ns = 0ULL;
  uint64_t fsync_mono_ns = 0ULL;
  LlbRef sealed_child = llb_ref_nil();
  LlbOmegaCommitRecord rec;
  memset(&rec, 0, sizeof rec);
  char tmp_cpath[LLB_WSTM_MAX_FULLPATH], final_cpath[LLB_WSTM_MAX_FULLPATH];

  // Astra Round 2B §2.2 & §2.4: Confirm THIS tx owns durable `active.prepare` + exact prepared objects!
  {
    LlbOmegaPrepRecord pr;
    int have_pr = 0;
    if (llb_tx_read_prep_file(c->prep_path, &pr, &have_pr) != 0 || !have_pr ||
        !llb_cid_eq(&pr.tx_id, &tx->key.owner.tx_id) ||
        !llb_cid_eq(&pr.branch_id, &tx->key.owner.branch_id) ||
        pr.prev_epoch != c->auth.world_epoch ||
        !llb_cid_eq(&pr.prev_commit_cid, &c->auth.commit_cid)) {
      rc = LLB_TX_ERR_CONFLICT;
      goto fail_not_owner;
    }
    if (!llb_cid_eq(&pr.prev_commit_cid, &tx->prev_commit) ||
        !llb_cid_eq(&pr.next_gdn_root, &tx->gdn_after) ||
        !llb_cid_eq(&pr.merged_evidence_cid, &tx->next_ev) ||
        !llb_cid_eq(&pr.gdn_base_obj_cid, &tx->gdn_base_obj_cid) ||
        !llb_cid_eq(&pr.gdn_log_obj_cid, &tx->gdn_log_obj_cid) ||
        !llb_cid_eq(&pr.next_kv_obj_cid, &tx->kv_obj_cid) ||
        !llb_cid_eq(&pr.next_ev_obj_cid, &tx->merged_ev_obj_cid) ||
        !llb_cid_eq(&pr.next_reg_obj_cid, &tx->registry_obj_cid) ||
        !llb_cid_eq(&pr.redo_fs_obj_cid, &tx->redo_fs_obj_cid)) {
      rc = LLB_TX_ERR_SEAL;
      goto fail_pre_decision;
    }
  }

  // Re-verify epoch, persisted world_state, target commit slot absence, AND all 6 seals!
  LlbWorldStateDisk ws_now;
  memset(&ws_now, 0, sizeof ws_now);
  {
    struct stat cst;
    if (tx->key.owner.world_epoch != c->auth.world_epoch ||
        llb_wstm_state_read(&c->world_stm, &ws_now) != 0 ||
        ws_now.world_epoch != tx->key.owner.world_epoch ||
        memcmp(ws_now.world_cid, tx->key.owner.base_world_cid.bytes, 32u) != 0) {
      rc = LLB_TX_ERR_CONFLICT;
      goto fail_pre_decision;
    }
    if (llb_tx_commit_path(c, c->auth.world_epoch + 1ULL, final_cpath, sizeof final_cpath) != 0) {
      rc = LLB_TX_ERR_IO;
      goto fail_pre_decision;
    }
    if (lstat(final_cpath, &cst) == 0) {
      rc = LLB_TX_ERR_CONFLICT;
      goto fail_pre_decision;
    }
    if (errno != ENOENT) {
      rc = LLB_TX_ERR_IO;
      goto fail_pre_decision;
    }
    rc = llb_tx_verify_all_six_seals(c, tx);
    if (rc != LLB_TX_OK) goto fail_pre_decision;
    if (deadline_mono_ns > 0ULL && llb_tx_mono_ns() > deadline_mono_ns) {
      rc = LLB_TX_ERR_DEADLINE;
      goto fail_pre_decision;
    }
  }

  tx->state = TX_APPLYING;
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_WSTM_STAGE)) != LLB_TX_OK) goto fail_injected_crash;

  // Step 1: Apply verified FS write set into `base_dir`
  if (c->fault_point == LLB_TX_FAULT_MID_WSTM_APPLY && !c->fault_fired) {
    int step = (c->fault_write_idx > 0) ? c->fault_write_idx : 1;
    if (c->fault_sigkill) c->world_stm.sigkill_at_publish_step = step;
    else                  c->world_stm.fail_at_publish_step    = step;
    c->fault_fired = 1;
  }
  world_applied = 1;
  arc = llb_wstm_apply_prepared_locked(&c->world_stm, &tx->world, &tx->wstm_prep);
  c->world_stm.sigkill_at_publish_step = 0;
  c->world_stm.fail_at_publish_step    = 0;
  if (arc != 0) {
    if (c->fault_point == LLB_TX_FAULT_MID_WSTM_APPLY) {
      rc = LLB_TX_ERR_FAULT_INJECTED;
      goto fail_injected_crash;
    }
    rc = LLB_TX_ERR_IO;
    goto fail_pre_decision;
  }
  memcpy(tx->new_world.bytes, tx->wstm_prep.applied_world_cid, 32u);
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_WSTM_APPLY_BEFORE_DECISION)) != LLB_TX_OK) {
    goto fail_injected_crash;
  }

  // Step 2: Build canonical 408-B ContinuationManifest & single Commit Decision Record
  memset(&tx->manifest, 0, sizeof tx->manifest);
  tx->manifest.numeric_contract = tx->numeric_contract_cid;
  tx->manifest.parent           = c->auth.cont_manifest_cid;
  tx->manifest.logical_pos      = c->auth.logical_pos + tx->key.accepted_prefix;
  tx->manifest.logical_epoch    = c->auth.world_epoch + 1ULL;
  tx->manifest.next_token       = (uint32_t)tx->boundary_next_token;
  tx->manifest.workspace_root   = tx->new_world;
  tx->manifest.evidence_root    = tx->delta_ev_cid;
  tx->manifest.kv_root          = tx->kv_root;
  tx->manifest.recurrent_root   = tx->gdn_after;
  llb_bind_manifest_premises(&tx->manifest, tx->premise_mask);
  llb_manifest_encode(&tx->manifest, rec.manifest_wire);
  llb_manifest_compute_cid(&tx->manifest, &tx->manifest_cid);

  rec.magic               = LLB_OMEGA_COMMIT_MAGIC;
  rec.version             = LLB_OMEGA_COMMIT_VERSION;
  rec.backend             = tx->backend;
  rec.prev_commit_cid     = tx->prev_commit;
  rec.tx_id               = tx->key.owner.tx_id;
  rec.branch_id           = tx->key.owner.branch_id;
  rec.parent_cont_cid     = tx->key.owner.parent_cont_cid;
  rec.generation          = tx->key.owner.generation;
  rec.worker              = tx->key.owner.worker;
  rec.lane                = tx->key.owner.lane;
  rec.prev_epoch          = c->auth.world_epoch;
  rec.next_epoch          = c->auth.world_epoch + 1ULL;
  rec.commit_fast_count   = c->commit_fast_count   + (tx->wstm_prep.is_fast ? 1ULL : 0ULL);
  rec.commit_merged_count = c->commit_merged_count + (tx->wstm_prep.is_fast ? 0ULL : 1ULL);
  rec.abort_count         = (ws_now.abort_count > c->abort_count) ? ws_now.abort_count : c->abort_count;
  rec.base_world_cid      = c->auth.world_cid;
  rec.target_world_cid    = tx->new_world;
  rec.is_fast             = (uint32_t)tx->wstm_prep.is_fast;
  rec.accepted_prefix     = tx->key.accepted_prefix;
  rec.prev_pos            = c->auth.logical_pos;
  rec.next_pos            = c->auth.logical_pos + tx->key.accepted_prefix;
  rec.winning_next_token  = tx->boundary_next_token;
  rec.rng_counter         = tx->rng_counter;
  rec.tape_cid            = tx->key.tape_cid;
  rec.plan_trace_cid      = tx->plan_trace;
  rec.prev_kv_root        = c->auth.kv_root;
  rec.next_kv_root        = tx->kv_root;
  rec.prev_gdn_root       = c->auth.gdn_root;
  rec.gdn_log_prefix_cid  = tx->log_prefix;
  rec.next_gdn_root       = tx->gdn_after;
  rec.gdn_base_obj_cid    = tx->gdn_base_obj_cid;
  rec.gdn_log_obj_cid     = tx->gdn_log_obj_cid;
  rec.kv_obj_cid          = tx->kv_obj_cid;
  rec.redo_fs_obj_cid     = tx->redo_fs_obj_cid;
  rec.problem_cid         = tx->problem;
  rec.premise_mask        = tx->premise_mask;
  rec.prev_evidence_cid   = c->auth.evidence_cid;
  rec.delta_evidence_cid  = tx->delta_ev_cid;
  rec.merged_evidence_cid = tx->next_ev;
  rec.merged_ev_obj_cid   = tx->merged_ev_obj_cid;
  rec.registry_cid        = tx->registry;
  rec.registry_obj_cid    = tx->registry_obj_cid;
  rec.manifest_cid        = tx->manifest_cid;
  llb_tx_compute_commit_cid(&rec, &rec.record_cid);

  // Step 3: Write temp commit file, fsync, close -> NO-REPLACE ATOMIC link/unlink -> fsync(commits/)!
  if (llb_tx_commit_path(c, rec.next_epoch, final_cpath, sizeof final_cpath) != 0 ||
      snprintf(tmp_cpath, sizeof tmp_cpath, "%s/.wstm.commit.%020llu.%ld",
               c->commits_dir, (unsigned long long)rec.next_epoch, (long)getpid()) >= (int)sizeof tmp_cpath) {
    rc = LLB_TX_ERR_IO;
    goto fail_pre_decision;
  }
  {
    int cfd = open(tmp_cpath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (cfd < 0) { rc = LLB_TX_ERR_IO; goto fail_pre_decision; }
    tmp_created = 1;
    const uint8_t* p = (const uint8_t*)&rec;
    size_t left = sizeof rec;
    while (left > 0u) {
      ssize_t w = write(cfd, p, left);
      if (w < 0) {
        if (errno == EINTR) continue;
        (void)close(cfd);
        rc = LLB_TX_ERR_IO;
        goto fail_pre_decision;
      }
      p += (size_t)w; left -= (size_t)w;
    }
    int fs_rc = fsync(cfd);
    int cl_rc = close(cfd);
    if (fs_rc != 0 || cl_rc != 0) {
      rc = LLB_TX_ERR_IO;
      goto fail_pre_decision;
    }
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_COMMIT_FILE_FSYNC_BEFORE_RENAME)) != LLB_TX_OK) {
    goto fail_injected_crash;
  }

  // === NO-REPLACE SINGLE LINEARIZABLE COMMIT POINT (Astra Round 2 §2.4 + Pass 2 §2.5) ===
  if (deadline_mono_ns > 0ULL && c->fault_point == LLB_TX_FAULT_DEADLINE_BEFORE_LINK && !c->fault_fired) {
    c->fault_fired = 1;
    deadline_mono_ns = 1ULL;
  }
  if (deadline_mono_ns > 0ULL && llb_tx_mono_ns() > deadline_mono_ns) {
    rc = LLB_TX_ERR_DEADLINE;
    goto fail_pre_decision;
  }
  if (link(tmp_cpath, final_cpath) != 0) {
    int lerr = errno;
    rc = (lerr == EEXIST) ? LLB_TX_ERR_CONFLICT : LLB_TX_ERR_IO;
    goto fail_pre_decision;
  }
  tmp_created = 0;
  if (deadline_mono_ns > 0ULL && c->fault_point == LLB_TX_FAULT_LATE_AFTER_LINK && !c->fault_fired) {
    c->fault_fired = 1;
    deadline_mono_ns = 1ULL;
  }
  pub_mono_ns = llb_tx_mono_ns();
  out->publish_mono_ns = pub_mono_ns;
  if (deadline_mono_ns > 0ULL && pub_mono_ns > deadline_mono_ns) {
    out->committed_after_deadline = 1u;
  }
  (void)unlink(tmp_cpath);
  tx->state = TX_DECIDED;

  if (llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC) != LLB_TX_OK) {
    c->in_doubt = 1;
    rc = LLB_TX_ERR_IN_DOUBT;
    goto fail_post_decision;
  }
  if (llb_wstm_fsync_dir(c->commits_dir) != 0) {
    c->in_doubt = 1;
    rc = LLB_TX_ERR_IN_DOUBT;
    goto fail_post_decision;
  }
  fsync_mono_ns = llb_tx_mono_ns();
  out->dir_fsync_mono_ns = fsync_mono_ns;
  if (deadline_mono_ns > 0ULL && fsync_mono_ns > deadline_mono_ns) {
    out->committed_after_deadline = 1u;
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_COMMIT_DIR_FSYNC)) != LLB_TX_OK) {
    goto fail_post_decision;
  }

  // Step 4: Install `world_state.bin` with persisted counters from durable decision
  {
    LlbWorldStateDisk new_ws;
    memset(&new_ws, 0, sizeof new_ws);
    new_ws.world_epoch         = rec.next_epoch;
    new_ws.commit_fast_count   = rec.commit_fast_count;
    new_ws.commit_merged_count = rec.commit_merged_count;
    new_ws.abort_count         = rec.abort_count;
    memcpy(new_ws.world_cid, rec.target_world_cid.bytes, 32u);
    if (llb_wstm_state_write(&c->world_stm, &new_ws) != 0) {
      rc = LLB_TX_ERR_IO;
      goto fail_post_decision;
    }
    c->commit_fast_count   = rec.commit_fast_count;
    c->commit_merged_count = rec.commit_merged_count;
    c->abort_count         = rec.abort_count;
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_WSTM_COMMIT_BEFORE_GDN)) != LLB_TX_OK) {
    goto fail_post_decision;
  }

  // Step 5: Materialize accepted GDN prefix from immutable private snapshot
  if (c->gdn_enabled) {
    if (c->fault_point == LLB_TX_FAULT_MID_GDN_COMMIT && !c->fault_fired) {
      c->gdn_S0[0] += 1234.5f;
      if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_MID_GDN_COMMIT)) != LLB_TX_OK) goto fail_post_decision;
    }
    if (llb_gdn_def_commit_cpu(c->gdn_S0, &tx->log, rec.prev_epoch, rec.accepted_prefix, &tx->cfg) != 0) {
      rc = LLB_TX_ERR_GDN;
      goto fail_post_decision;
    }
    LlbCid check_g;
    llb_tx_compute_gdn_state_cid(1, c->gdn_S0, c->gdn_S0_bytes, &check_g);
    if (!llb_cid_eq(&check_g, &rec.next_gdn_root) ||
        llb_tx_obj_put(c, c->gdn_S0, c->gdn_S0_bytes, &c->gdn_base_obj_cid, NULL) != LLB_TX_OK) {
      rc = LLB_TX_ERR_SEAL;
      goto fail_post_decision;
    }
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_GDN_BEFORE_KV)) != LLB_TX_OK) goto fail_post_decision;

  // Step 6: Install KV exclusively from validated immutable object `rec.kv_obj_cid`!
  if (c->fault_point == LLB_TX_FAULT_MID_KV_PROMOTION && !c->fault_fired) {
    (void)llb_tx_reserve_coord_kv(c, c->kv_len + 1u);
    if (c->kv_tokens && c->kv_len < c->kv_alloc_cap) c->kv_tokens[c->kv_len] = tx->tokens[0];
    if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_MID_KV_PROMOTION)) != LLB_TX_OK) goto fail_post_decision;
  }
  if ((rc = llb_tx_restore_kv_snapshot(c, &rec.kv_obj_cid, &rec.next_kv_root)) != LLB_TX_OK) {
    goto fail_post_decision;
  }

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_GDN_BEFORE_CONT)) != LLB_TX_OK) goto fail_post_decision;

  // Step 7: Seal & resume winning 128-B LlbContinuation with EXACT boundary next_token + rng_counter!
  tx->write.staged.next_token  = rec.winning_next_token;
  tx->write.staged.rng_counter = rec.rng_counter;
  sealed_child = llb_ref_nil();
  if (llb_cont_publish(&c->cont_pool, &tx->write, rec.accepted_prefix, &sealed_child) != LLB_CONT_OK ||
      llb_cont_resume(&c->cont_pool, sealed_child) != LLB_CONT_OK) {
    rc = LLB_TX_ERR_IO;
    goto fail_post_decision;
  }
  c->active_manifest = tx->manifest;

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_CONT_BEFORE_EVIDENCE)) != LLB_TX_OK) goto fail_post_decision;

  // Step 8: Install verified merged LlbEvidenceStore & Proof Registry from immutable objects
  {
    void* ev_raw = NULL;
    size_t ev_sz = 0u;
    if (llb_tx_obj_get(c, &rec.merged_ev_obj_cid, &ev_raw, &ev_sz) != LLB_TX_OK ||
        ev_sz != sizeof(LlbEvidenceStore)) {
      free(ev_raw);
      rc = LLB_TX_ERR_EVIDENCE;
      goto fail_post_decision;
    }
    memcpy(&c->evidence_store, ev_raw, sizeof(LlbEvidenceStore));
    free(ev_raw);
    c->ev_obj_cid = rec.merged_ev_obj_cid;
    if (c->proof_dag) {
      for (uint32_t u = 0u; u < tx->n_staged_goal_updates; u++) {
        uint32_t gid = tx->staged_goal_updates[u].goal_id;
        if (gid < c->proof_dag->n_goals) {
          c->proof_dag->goals[gid].status = tx->staged_goal_updates[u].next_status;
          if (tx->staged_goal_updates[u].next_status == (uint32_t)LLB_GOAL_DISCHARGED) {
            c->proof_dag->goals[gid].discharged_claim = tx->staged_goal_updates[u].claim_id;
          }
        }
      }
      c->registry_obj_cid = rec.registry_obj_cid;
    }
  }

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_EVIDENCE_BEFORE_READY)) != LLB_TX_OK) goto fail_post_decision;

  // Step 9: Expose complete authoritative generation atomically
  c->auth.world_epoch        = rec.next_epoch;
  c->auth.logical_pos        = rec.next_pos;
  c->auth.next_token         = rec.winning_next_token;
  c->auth.rng_counter        = rec.rng_counter;
  c->auth.world_cid          = rec.target_world_cid;
  c->auth.kv_root            = rec.next_kv_root;
  c->auth.gdn_root           = rec.next_gdn_root;
  c->auth.cont_manifest_cid  = rec.manifest_cid;
  c->auth.evidence_cid       = rec.merged_evidence_cid;
  c->auth.delta_evidence_cid = rec.delta_evidence_cid;
  c->auth.registry_cid       = rec.registry_cid;
  c->auth.commit_cid         = rec.record_cid;
  tx->state = TX_READY;
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_AUTH_BEFORE_WORK_METER)) != LLB_TX_OK) {
    goto fail_post_decision;
  }
  if (llb_tx_persist_work_meter_locked(c) != LLB_TX_OK) {
    rc = LLB_TX_ERR_IO;
    goto fail_post_decision;
  }

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_BEFORE_JOURNAL_CLEANUP)) != LLB_TX_OK) goto fail_post_decision;

  // Step 10: Retire prepare marker & undo journal durably (checking errors!)
  if ((unlink(c->prep_path) != 0 && errno != ENOENT) ||
      llb_wstm_fsync_dir(c->prepared_dir) != 0) {
    rc = LLB_TX_ERR_IO;
    goto fail_post_decision;
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_MID_JOURNAL_CLEANUP)) != LLB_TX_OK) goto fail_post_decision;
  if (llb_wstm_retire_dir_durable(c->world_stm.meta_dir, c->world_stm.journal_dir) != 0) {
    rc = LLB_TX_ERR_IO;
    goto fail_post_decision;
  }
  tx->wstm_prep.journal_activated = 0;

  out->status                 = LLB_TX_OK;
  out->wstm_status            = rec.is_fast ? LLB_WSTM_COMMIT_FAST : LLB_WSTM_COMMIT_MERGED;
  out->key                    = tx->key;
  out->authority              = c->auth;
  out->committed_cont         = sealed_child;
  out->durable_recovery_bytes = tx->durable_recovery_bytes + (uint64_t)sizeof rec;
  out->shm_payload_bytes      = (uint64_t)tx->gdn_shm_bytes;
  out->publish_mono_ns        = pub_mono_ns;
  out->dir_fsync_mono_ns      = fsync_mono_ns;

  tx->child = llb_ref_nil();
  llb_tx_slot_cleanup(c, tx);

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_READY_BEFORE_ACK)) != LLB_TX_OK) {
    llb_wstm_unlock(lfd);
    pthread_mutex_unlock(&c->mu);
    return rc;
  }

  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;

fail_injected_crash:
  // Simulated hard crash: leave on-disk journal/active.prepare untouched so recover() runs UNDO!
  c->in_doubt = 1;
  out->status = rc;
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;

fail_pre_decision:
  if (tmp_created && unlink(tmp_cpath) != 0 && errno != ENOENT) {
    c->in_doubt = 1;
    rc = LLB_TX_ERR_IO;
  }
  {
    int abort_wstm_rc = 0;
    if (world_applied) {
      abort_wstm_rc = llb_wstm_abort_prepared_locked(&c->world_stm, &tx->wstm_prep, 0);
    } else {
      if (tx->wstm_prep.journal_activated) {
        if (llb_wstm_retire_dir_durable(c->world_stm.meta_dir, c->world_stm.journal_dir) != 0) {
          abort_wstm_rc = -1;
        } else {
          tx->wstm_prep.journal_activated = 0;
        }
      }
      llb_wstm_prepared_release(&tx->wstm_prep);
    }
    if (abort_wstm_rc != 0) {
      c->in_doubt = 1;
      rc = LLB_TX_ERR_IO;
    } else {
      if ((unlink(c->prep_path) != 0 && errno != ENOENT) ||
          llb_wstm_fsync_dir(c->prepared_dir) != 0) {
        c->in_doubt = 1;
        rc = LLB_TX_ERR_IO;
      } else {
        llb_tx_release_prep_lock(tx);
      }
    }
  }
  if (llb_tx_persist_abort_locked(c) != LLB_TX_OK) rc = LLB_TX_ERR_IO;
  llb_work_record_rollback(&c->work_meter);
  if (llb_tx_persist_work_meter_locked(c) != LLB_TX_OK) rc = LLB_TX_ERR_IO;
  llb_tx_slot_cleanup(c, tx);
  out->status = rc;
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;

fail_not_owner:
  // Do NOT touch active.prepare or journal owned by another prepared transaction!
  llb_tx_slot_cleanup(c, tx);
  out->status = rc;
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;

fail_post_decision:
  c->in_doubt = 1;
  out->status = rc;
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline int llb_omega_tx_publish(
    LlbOmegaCoordinator* c, TxHandle h, LlbOmegaReceipt* out) {
  return llb_omega_tx_publish_with_deadline(c, h, 0ULL, out);
}

static inline int llb_omega_tx_abort(LlbOmegaCoordinator* c, TxHandle h) {
  if (!c) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_FREE, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  int rc = LLB_TX_OK;
  int lfd = llb_wstm_lock_raw(&c->world_stm);
  if (lfd < 0) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IO; }
  if (tx->state == TX_PREPARED) {
    LlbOmegaPrepRecord pr;
    int have_pr = 0;
    // Astra Round 2B §2.4: Fail closed if active.prepare is missing, unreadable, or owned by another tx!
    if (llb_tx_read_prep_file(c->prep_path, &pr, &have_pr) != 0 || !have_pr ||
        !llb_cid_eq(&pr.tx_id, &tx->key.owner.tx_id) ||
        !llb_cid_eq(&pr.branch_id, &tx->key.owner.branch_id) ||
        pr.prev_epoch != tx->key.owner.world_epoch) {
      rc = LLB_TX_ERR_CONFLICT;
    } else if (llb_wstm_abort_prepared_locked(&c->world_stm, &tx->wstm_prep, 0) != 0 ||
               (unlink(c->prep_path) != 0 && errno != ENOENT) ||
               llb_wstm_fsync_dir(c->prepared_dir) != 0) {
      c->in_doubt = 1;
      rc = LLB_TX_ERR_IO;
    } else {
      llb_tx_release_prep_lock(tx);
    }
  }
  if (llb_tx_persist_abort_locked(c) != LLB_TX_OK && rc == LLB_TX_OK) rc = LLB_TX_ERR_IO;
  llb_work_record_rollback(&c->work_meter);
  if (llb_tx_persist_work_meter_locked(c) != LLB_TX_OK && rc == LLB_TX_OK) rc = LLB_TX_ERR_IO;
  llb_wstm_unlock(lfd);
  llb_tx_slot_cleanup(c, tx);
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline int llb_omega_tx_query_commit(
    LlbOmegaCoordinator* c, const LlbCid* tx_id, LlbOmegaReceipt* out) {
  if (!c || !tx_id || !out) return LLB_TX_ERR_ARG;
  memset(out, 0, sizeof *out);
  pthread_mutex_lock(&c->mu);
  if (c->in_doubt) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IN_DOUBT; }
  DIR* d = opendir(c->commits_dir);
  if (!d) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IO; }
  struct dirent* de;
  int found = 0;
  LlbOmegaCommitRecord rec;
  memset(&rec, 0, sizeof rec);
  while ((de = readdir(d)) != NULL) {
    size_t nl = strlen(de->d_name);
    if (nl != 27u || strcmp(de->d_name + 20u, ".commit") != 0) continue;
    char full[LLB_WSTM_MAX_FULLPATH];
    if (snprintf(full, sizeof full, "%s/%s", c->commits_dir, de->d_name) >= (int)sizeof full) continue;
    if (llb_tx_read_commit_file(full, &rec) == 0 && llb_cid_eq(&rec.tx_id, tx_id)) {
      found = 1;
      break;
    }
  }
  closedir(d);
  if (!found) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_HANDLE; }
  out->status                       = LLB_TX_OK;
  out->idempotent_replay            = 1;
  out->wstm_status                  = rec.is_fast ? LLB_WSTM_COMMIT_FAST : LLB_WSTM_COMMIT_MERGED;
  out->authority.world_epoch        = rec.next_epoch;
  out->authority.logical_pos        = rec.next_pos;
  out->authority.next_token         = rec.winning_next_token;
  out->authority.rng_counter        = rec.rng_counter;
  out->authority.world_cid          = rec.target_world_cid;
  out->authority.kv_root            = rec.next_kv_root;
  out->authority.gdn_root           = rec.next_gdn_root;
  out->authority.cont_manifest_cid  = rec.manifest_cid;
  out->authority.evidence_cid       = rec.merged_evidence_cid;
  out->authority.delta_evidence_cid = rec.delta_evidence_cid;
  out->authority.registry_cid       = rec.registry_cid;
  out->authority.commit_cid         = rec.record_cid;
  out->committed_cont               = c->cont_pool.active;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_OMEGA_TX_H
