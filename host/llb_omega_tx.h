// host/llb_omega_tx.h — Ceiling 6.0 Track 1 (`C6-TX`): Single-Branch Transactional
// Neural Computer (`LlbOmegaTx` + Single-Decision 2PC + Crash-Recoverable Recovery).
//
// Binds `LlbContinuation` (128 B), `LlbExecPlan` (408 B), `LlbKvView` (320 B),
// `LlbGdnDeferredLog` (branch-bound `/dev/shm`), `LlbEvidenceStore` (delta + merged CIDs),
// `LlbProofDag`, and `LlbWorldStm` to ONE coordinator-issued `(branch_id, world_epoch,
// accepted_prefix)` with ZERO-POINTER publication (`llb_omega_tx_publish(c, h, &receipt)`).
// Preserves ALL existing struct ABIs untouched (`_Static_assert`ed below).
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

#define LLB_OMEGA_TX_MAX_SLOTS    16u
#define LLB_OMEGA_TX_MAX_TOKENS   512u
#define LLB_OMEGA_TX_MAX_KV_BYTES (LLB_OMEGA_TX_MAX_TOKENS * 64u)
#define LLB_OMEGA_COMMIT_MAGIC    0x4f4d434d30303031ULL /* "OMCM0001" */
#define LLB_OMEGA_PREP_MAGIC      0x4f4d505230303031ULL /* "OMPR0001" */
#define LLB_OMEGA_REDO_MAGIC      0x4f4d524430303031ULL /* "OMRD0001" */
#define LLB_OMEGA_COMMIT_VERSION  1u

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
  LLB_TX_ERR_CAPACITY       = -13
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
  LLB_TX_FAULT_BEFORE_JOURNAL_CLEANUP,
  LLB_TX_FAULT_MID_JOURNAL_CLEANUP,
  LLB_TX_FAULT_AFTER_READY_BEFORE_ACK,
  LLB_TX_FAULT_SIGKILL_DURING_UNDO,
  LLB_TX_FAULT_SIGKILL_DURING_REDO
} LlbOmegaFaultPoint;

// Exact Astra Ceiling 6.0 §2 Ownership & Capability Types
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
  uint32_t allocate_shm_gdn; // 1 = allocate branch-bound /dev/shm GDN innovation region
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
  LlbCid   world_cid;        // W
  LlbCid   kv_root;          // K
  LlbCid   gdn_root;         // G
  LlbCid   cont_manifest_cid;// C
  LlbCid   evidence_cid;     // E (merged)
  LlbCid   delta_evidence_cid;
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
  LlbCid   manifest_cid;
  uint8_t  manifest_wire[LLB_MANIFEST_WIRE_BYTES];
  LlbCid   record_cid;
} LlbOmegaCommitRecord;

typedef struct {
  uint64_t magic;
  uint64_t prev_epoch;
  uint64_t next_epoch;
  LlbCid   tx_id;
  LlbCid   branch_id;
  LlbCid   prev_world_cid;
  LlbCid   target_world_cid;
  LlbCid   gdn_base_obj_cid;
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

// Private coordinator-owned transaction slot (allocated on heap inside Coordinator)
typedef struct LlbOmegaTx {
  TxState state;
  TxKey   key;

  LlbRef                  parent, child;
  LlbWrite                write;
  LlbExecPlan             plan;
  LlbWorldTxn             world;
  LlbWstmPrepared         wstm_prep;

  LlbGdnDeferredConfig    cfg;
  LlbGdnDeferredLog       log;
  int                     gdn_shm_mapped;
  int                     gdn_shm_sealed;
  int                     gdn_shm_readonly;
  char                    gdn_shm_name[96];
  ino_t                   gdn_shm_ino;
  size_t                  gdn_shm_bytes;
  void*                   gdn_shm_ptr;

  LlbEvidenceStore        delta, next;
  LlbContinuationManifest manifest;

  TxSeal cont_s, plan_s, kv_s, gdn_s, world_s, ev_s;

  LlbCid prev_commit, problem, registry, new_world, next_ev;
  LlbCid plan_trace, kv_root, gdn_base, log_prefix;
  LlbCid gdn_after, manifest_cid, delta_ev_cid;
  LlbCid gdn_base_obj_cid, gdn_log_obj_cid, kv_obj_cid, merged_ev_obj_cid, redo_fs_obj_cid;

  uint64_t premise_mask, batch_gen, rng_counter;
  uint32_t backend, recorded, capacity, recorded_steps;
  int32_t  boundary_next_token;
  int32_t  tokens[LLB_OMEGA_TX_MAX_TOKENS];
  uint8_t  kv_rows[LLB_OMEGA_TX_MAX_KV_BYTES];
  uint32_t kv_row_stride;
  uint64_t durable_recovery_bytes;
  int      kv_fd, log_fd, branch_fd;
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
  uint32_t             kv_row_stride;       // synthetic/test KV row payload bytes (default 16)
  int                  gdn_enabled;
  LlbGdnDeferredConfig gdn_cfg;
  const float*         initial_gdn_S0;      // optional genesis S0 (NULL -> deterministic seed)
  uint64_t             gdn_seed;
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
  char                 work_path[LLB_WSTM_MAX_FULLPATH];

  uint32_t             backend;
  uint32_t             kv_row_stride;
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
  int32_t              kv_tokens[LLB_OMEGA_TX_MAX_TOKENS];
  uint8_t              kv_bytes[LLB_OMEGA_TX_MAX_KV_BYTES];
  LlbCid               kv_obj_cid;
  LlbCid               ev_obj_cid;

  LlbOmegaAuthorityTuple auth;
  LlbContinuationManifest active_manifest;

  LlbOmegaTx*          slots[LLB_OMEGA_TX_MAX_SLOTS];
  uint32_t             n_slots;

  // Deterministic fault & SIGKILL injection controls (Astra §6 20-boundary matrix)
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
  llb_sha256_update(&ctx, "omega.commit.v1", 15u);
  llb_sha256_update(&ctx, rec, offsetof(LlbOmegaCommitRecord, record_cid));
  llb_sha256_final(&ctx, out->bytes);
}

static inline void llb_tx_compute_prep_cid(const LlbOmegaPrepRecord* rec, LlbCid* out) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, "omega.prepare.v1", 16u);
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
         llb_cid_eq(&a->world_cid,          &b->world_cid) &&
         llb_cid_eq(&a->kv_root,            &b->kv_root) &&
         llb_cid_eq(&a->gdn_root,           &b->gdn_root) &&
         llb_cid_eq(&a->cont_manifest_cid,  &b->cont_manifest_cid) &&
         llb_cid_eq(&a->evidence_cid,       &b->evidence_cid);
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
  if (lstat(path, &st) == 0 && S_ISREG(st.st_mode) && (size_t)st.st_size == len) {
    return LLB_TX_OK; // Immutable content-addressed deduplication
  }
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

static inline int llb_tx_find_latest_commit(
    const LlbOmegaCoordinator* c, LlbOmegaCommitRecord* out, int* out_found) {
  *out_found = 0;
  DIR* d = opendir(c->commits_dir);
  if (!d) return (errno == ENOENT) ? 0 : -1;
  struct dirent* de;
  uint64_t best_ep = 0ULL;
  LlbOmegaCommitRecord best;
  memset(&best, 0, sizeof best);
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
    if (cur.next_epoch > best_ep) {
      best_ep = cur.next_epoch;
      best = cur;
      *out_found = 1;
    }
  }
  closedir(d);
  if (*out_found) *out = best;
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
// 2. Helper Operations: Branch GDN /dev/shm Lifecycle, KV/Evidence/Redo Snapshots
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

static inline void llb_tx_release_gdn_shm(LlbOmegaTx* tx) {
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
  memset(&tx->log, 0, sizeof tx->log);
  tx->gdn_shm_mapped   = 0;
  tx->gdn_shm_sealed   = 0;
  tx->gdn_shm_readonly = 0;
}

static inline void llb_tx_slot_cleanup(LlbOmegaCoordinator* c, LlbOmegaTx* tx) {
  if (!tx) return;
  llb_wstm_prepared_release(&tx->wstm_prep);
  llb_tx_release_gdn_shm(tx);
  if (tx->world.active) llb_wstm_abort(&tx->world);
  if (c && tx->write.active) (void)llb_cont_abort(&c->cont_pool, &tx->write);
  if (c && !llb_ref_is_nil(tx->child)) (void)llb_cont_drop(&c->cont_pool, tx->child);
  tx->child = llb_ref_nil();
  tx->state = TX_FREE;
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
  size_t hdr_sz = 8u;
  size_t tok_sz = (size_t)len * sizeof(int32_t);
  size_t pay_sz = (size_t)len * c->kv_row_stride;
  size_t tot = hdr_sz + tok_sz + pay_sz;
  uint8_t* buf = (uint8_t*)malloc(tot);
  if (!buf) return LLB_TX_ERR_OOM;
  oecp2_put_u32_le(buf + 0u, len);
  oecp2_put_u32_le(buf + 4u, c->kv_row_stride);
  if (tok_sz) memcpy(buf + hdr_sz, tokens, tok_sz);
  if (pay_sz) memcpy(buf + hdr_sz + tok_sz, kv_bytes, pay_sz);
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
  size_t expect_sz = 8u + (size_t)len * sizeof(int32_t) + (size_t)len * st;
  if (len > LLB_OMEGA_TX_MAX_TOKENS || st != c->kv_row_stride || sz != expect_sz) {
    free(raw);
    return LLB_TX_ERR_SEAL;
  }
  int32_t tmp_tok[LLB_OMEGA_TX_MAX_TOKENS];
  uint8_t tmp_kv[LLB_OMEGA_TX_MAX_KV_BYTES];
  if (len) {
    memcpy(tmp_tok, b + 8u, (size_t)len * sizeof(int32_t));
    memcpy(tmp_kv, b + 8u + (size_t)len * sizeof(int32_t), (size_t)len * st);
  }
  free(raw);
  LlbCid check;
  llb_tx_compute_kv_state_cid(len, st, tmp_tok, tmp_kv, &check);
  if (!llb_cid_eq(&check, exp_kv_root)) return LLB_TX_ERR_SEAL;
  c->kv_len = len;
  if (len) {
    memcpy(c->kv_tokens, tmp_tok, (size_t)len * sizeof(int32_t));
    memcpy(c->kv_bytes,  tmp_kv,  (size_t)len * st);
  }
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
  // 1. Apply/verify filesystem redo -> exact target_world_cid
  int rc = llb_tx_apply_redo_fs(c, &rec->redo_fs_obj_cid, &rec->target_world_cid);
  if (rc != LLB_TX_OK) return rc;

  // 2. Persist reconstructed `world_state.bin` cache from authoritative decision
  LlbWorldStateDisk ws;
  memset(&ws, 0, sizeof ws);
  ws.world_epoch = rec->next_epoch;
  memcpy(ws.world_cid, rec->target_world_cid.bytes, 32u);
  if (llb_wstm_state_write(&c->world_stm, &ws) != 0) return LLB_TX_ERR_IO;

  if (llb_tx_check_fault(c, LLB_TX_FAULT_SIGKILL_DURING_REDO) != LLB_TX_OK) {
    return LLB_TX_ERR_FAULT_INJECTED;
  }

  // 3. Reconstruct GDN state cleanly from immutable pre-commit base + accepted prefix (idempotent!)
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

  // 4. Restore KV snapshot + verify KV root
  rc = llb_tx_restore_kv_snapshot(c, &rec->kv_obj_cid, &rec->next_kv_root);
  if (rc != LLB_TX_OK) return rc;

  // 5. Restore merged EvidenceStore + verify merged_evidence_cid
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

  // 6. Restore canonical active Continuation & manifest
  LlbContinuationManifest m;
  llb_manifest_decode(rec->manifest_wire, &m);
  LlbCid mcid;
  llb_manifest_compute_cid(&m, &mcid);
  if (!llb_cid_eq(&mcid, &rec->manifest_cid)) return LLB_TX_ERR_SEAL;

  uint32_t cap = c->cont_pool.capacity ? c->cont_pool.capacity : 64u;
  llb_cont_pool_free(&c->cont_pool);
  if (llb_cont_pool_init(&c->cont_pool, cap) != LLB_CONT_OK) return LLB_TX_ERR_OOM;
  LlbRef root_ref = llb_ref_nil();
  if (llb_cont_create_root(&c->cont_pool, rec->next_pos, rec->winning_next_token,
                           rec->next_epoch, &root_ref) != LLB_CONT_OK ||
      llb_cont_resume(&c->cont_pool, root_ref) != LLB_CONT_OK) {
    return LLB_TX_ERR_IO;
  }
  if (root_ref.slot < c->cont_pool.capacity) {
    c->cont_pool.slots[root_ref.slot].premise_mask = rec->premise_mask;
  }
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
  c->auth.commit_cid         = rec->record_cid;
  return LLB_TX_OK;
}

// ============================================================================
// 3. Coordinator Lifecycle & Crash Recovery (`llb_omega_tx_recover`)
// ============================================================================

static inline void llb_tx_persist_work_meter(const LlbOmegaCoordinator* c) {
  (void)llb_wstm_write_file_atomic(c->work_path, &c->work_meter, sizeof c->work_meter, 0600u);
}

static inline void llb_tx_load_work_meter(LlbOmegaCoordinator* c) {
  int fd = open(c->work_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return;
  LlbWorkMeter wm;
  if (read(fd, &wm, sizeof wm) == (ssize_t)sizeof wm) {
    if (wm.gpu_decode_tokens >= c->work_meter.gpu_decode_tokens) c->work_meter = wm;
  }
  close(fd);
}

static inline int llb_omega_tx_recover(LlbOmegaCoordinator* c) {
  if (!c) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int lfd = llb_wstm_lock_raw(&c->world_stm);
  if (lfd < 0) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IO; }

  // Clear all in-flight handles/slots on recovery (pre-crash handles invalid!)
  for (uint32_t i = 0u; i < c->n_slots; i++) {
    if (c->slots[i] && c->slots[i]->state != TX_FREE) llb_tx_slot_cleanup(c, c->slots[i]);
  }
  llb_tx_load_work_meter(c);

  LlbOmegaCommitRecord latest;
  memset(&latest, 0, sizeof latest);
  int have_commit = 0;
  if (llb_tx_find_latest_commit(c, &latest, &have_commit) != 0 || !have_commit) {
    llb_wstm_unlock(lfd);
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_IO;
  }

  // Inspect any active prepared record (`meta/prepared/active.prepare`)
  LlbOmegaPrepRecord prep;
  memset(&prep, 0, sizeof prep);
  int have_prep = 0;
  {
    int pfd = open(c->prep_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (pfd >= 0) {
      ssize_t r = read(pfd, &prep, sizeof prep);
      close(pfd);
      if (r == (ssize_t)sizeof prep && prep.magic == LLB_OMEGA_PREP_MAGIC) {
        LlbCid exp;
        llb_tx_compute_prep_cid(&prep, &exp);
        if (llb_cid_eq(&exp, &prep.record_cid)) have_prep = 1;
      }
      if (!have_prep) {
        llb_wstm_unlock(lfd);
        pthread_mutex_unlock(&c->mu);
        return LLB_TX_ERR_SEAL;
      }
    } else if (errno != ENOENT) {
      llb_wstm_unlock(lfd);
      pthread_mutex_unlock(&c->mu);
      return LLB_TX_ERR_IO;
    }
  }

  int rc = LLB_TX_OK;
  if (have_prep && latest.next_epoch < prep.next_epoch) {
    // PRE-DECISION CRASH -> UNDO via intact non-destructive undo journal!
    struct stat jst;
    if (lstat(c->world_stm.journal_path, &jst) == 0) {
      LlbWstmJournalDisk* jnl = (LlbWstmJournalDisk*)calloc(1u, sizeof(LlbWstmJournalDisk));
      if (!jnl) { rc = LLB_TX_ERR_OOM; }
      else {
        int jfd = open(c->world_stm.journal_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        ssize_t jr = (jfd >= 0) ? read(jfd, jnl, sizeof(*jnl)) : -1;
        if (jfd >= 0) close(jfd);
        if (jr != (ssize_t)sizeof(*jnl) || jnl->magic != LLB_WSTM_JOURNAL_MAGIC) {
          rc = LLB_TX_ERR_SEAL;
        } else {
          if (llb_tx_check_fault(c, LLB_TX_FAULT_SIGKILL_DURING_UNDO) != LLB_TX_OK) {
            free(jnl);
            llb_wstm_unlock(lfd);
            pthread_mutex_unlock(&c->mu);
            return LLB_TX_ERR_FAULT_INJECTED;
          }
          if (llb_wstm_journal_rollback_locked(&c->world_stm, jnl) != 0) rc = LLB_TX_ERR_IO;
        }
        free(jnl);
      }
    }
    if (rc == LLB_TX_OK) rc = llb_tx_install_from_commit(c, &latest);
  } else {
    // POST-DECISION CRASH OR CLEAN REOPEN -> IDEMPOTENT REDO to `latest`!
    rc = llb_tx_install_from_commit(c, &latest);
  }

  if (rc == LLB_TX_OK) {
    // Retire stale prepare marker, orphan /dev/shm name, & undo journal ONLY after all 5 roots verified!
    if (have_prep) {
      if (prep.shm_name[0]) (void)shm_unlink(prep.shm_name);
      (void)unlink(c->prep_path);
      (void)llb_wstm_fsync_dir(c->prepared_dir);
    }
    (void)llb_wstm_retire_dir_durable(c->world_stm.meta_dir, c->world_stm.journal_dir);
    c->in_doubt = 0;
  }

  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline int llb_omega_coord_open_or_init(
    LlbOmegaCoordinator* c, const LlbOmegaCoordConfig* cfg) {
  if (!c || !cfg || !cfg->base_dir || !cfg->meta_dir) return LLB_TX_ERR_ARG;
  memset(c, 0, sizeof *c);
  if (pthread_mutex_init(&c->mu, NULL) != 0) return LLB_TX_ERR_IO;
  c->mu_init = 1;

  // Fresh unique boot_id on every coordinator instance -> invalidates pre-crash TxHandles!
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
  c->next_gen      = 1ULL;
  c->backend       = cfg->backend ? cfg->backend : LLB_TX_BACKEND_HYBRID_W4;
  c->kv_row_stride = cfg->kv_row_stride ? cfg->kv_row_stride : 16u;
  if (c->kv_row_stride > 64u) return LLB_TX_ERR_ARG;

  if (llb_wstm_bind_paths(&c->world_stm, cfg->base_dir, cfg->meta_dir, cfg->preferred_cow_mode) != 0) {
    return LLB_TX_ERR_IO;
  }
  c->world_stm.coordinated_mode = 1;

  if (llb_wstm_cat_path(c->objects_dir,  sizeof c->objects_dir,  cfg->meta_dir, "/objects") != 0 ||
      llb_wstm_cat_path(c->commits_dir,  sizeof c->commits_dir,  cfg->meta_dir, "/commits") != 0 ||
      llb_wstm_cat_path(c->prepared_dir, sizeof c->prepared_dir, cfg->meta_dir, "/prepared") != 0 ||
      llb_wstm_cat_path(c->prep_path,    sizeof c->prep_path,    cfg->meta_dir, "/prepared/active.prepare") != 0 ||
      llb_wstm_cat_path(c->work_path,    sizeof c->work_path,    cfg->meta_dir, "/work_meter.bin") != 0) {
    return LLB_TX_ERR_IO;
  }
  if (llb_wstm_mkdir_p(c->objects_dir) != 0 ||
      llb_wstm_mkdir_p(c->commits_dir) != 0 ||
      llb_wstm_mkdir_p(c->prepared_dir) != 0) {
    return LLB_TX_ERR_IO;
  }

  if (llb_cont_pool_init(&c->cont_pool, cfg->cont_capacity ? cfg->cont_capacity : 64u) != LLB_CONT_OK) {
    return LLB_TX_ERR_OOM;
  }
  llb_work_meter_init(&c->work_meter, 0ULL, 0ULL, 0ULL);
  llb_ev_store_init(&c->evidence_store);
  c->proof_dag = (LlbProofDag*)calloc(1u, sizeof(LlbProofDag));
  if (!c->proof_dag) return LLB_TX_ERR_OOM;
  llb_pdag_init(c->proof_dag);

  if (llb_hogwild_init(&c->hogwild, (int32_t)cfg->initial_pos,
                       (int32_t)(cfg->hogwild_n_workers ? cfg->hogwild_n_workers : 4u),
                       64, 2047) != 0) {
    return LLB_TX_ERR_ARG;
  }

  c->gdn_enabled = cfg->gdn_enabled ? 1 : 0;
  if (c->gdn_enabled) {
    c->gdn_cfg = cfg->gdn_cfg;
    c->gdn_S0_bytes = (size_t)c->gdn_cfg.n_layers * c->gdn_cfg.n_v_heads *
                      c->gdn_cfg.head_dim * c->gdn_cfg.head_dim * sizeof(float);
    c->gdn_S0 = (float*)calloc(1u, c->gdn_S0_bytes);
    if (!c->gdn_S0) return LLB_TX_ERR_OOM;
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
    if (!c->slots[i]) return LLB_TX_ERR_OOM;
    c->slots[i]->log_fd = c->slots[i]->kv_fd = c->slots[i]->branch_fd = -1;
    llb_wstm_prepared_init(&c->slots[i]->wstm_prep);
  }

  // Check if commit chain already exists -> coordinated crash-safe recovery!
  LlbOmegaCommitRecord existing;
  int have_commit = 0;
  if (llb_tx_find_latest_commit(c, &existing, &have_commit) != 0) return LLB_TX_ERR_IO;
  if (have_commit) {
    return llb_omega_tx_recover(c);
  }

  // Genuinely new genesis workspace -> create epoch 1 atomically!
  int lfd = llb_wstm_lock_raw(&c->world_stm);
  if (lfd < 0) return LLB_TX_ERR_IO;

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
    llb_wstm_unlock(lfd);
    return LLB_TX_ERR_IO;
  }
  gen.base_world_cid = gen.target_world_cid;

  // Genesis KV snapshot (`initial_pos` tokens)
  c->kv_len = (cfg->initial_pos <= LLB_OMEGA_TX_MAX_TOKENS) ? cfg->initial_pos : 0u;
  for (uint32_t i = 0u; i < c->kv_len; i++) {
    c->kv_tokens[i] = (int32_t)(100u + i);
    memset(c->kv_bytes + (size_t)i * c->kv_row_stride, (int)((i + 1u) & 0xffu), c->kv_row_stride);
  }
  llb_tx_compute_kv_state_cid(c->kv_len, c->kv_row_stride, c->kv_tokens, c->kv_bytes, &gen.next_kv_root);
  gen.prev_kv_root = gen.next_kv_root;
  if (llb_tx_persist_kv_snapshot(c, c->kv_len, c->kv_tokens, c->kv_bytes, &gen.kv_obj_cid, NULL) != LLB_TX_OK) {
    llb_wstm_unlock(lfd);
    return LLB_TX_ERR_IO;
  }

  // Genesis GDN state object
  llb_tx_compute_gdn_state_cid(c->gdn_enabled, c->gdn_S0, c->gdn_S0_bytes, &gen.next_gdn_root);
  gen.prev_gdn_root = gen.next_gdn_root;
  if (c->gdn_enabled) {
    if (llb_tx_obj_put(c, c->gdn_S0, c->gdn_S0_bytes, &gen.gdn_base_obj_cid, NULL) != LLB_TX_OK) {
      llb_wstm_unlock(lfd);
      return LLB_TX_ERR_IO;
    }
  }

  // Genesis EvidenceStore object
  if (llb_compute_evidence_store_cid(&c->evidence_store, &gen.merged_evidence_cid) != OECP2_OK ||
      llb_tx_obj_put(c, &c->evidence_store, sizeof c->evidence_store, &gen.merged_ev_obj_cid, NULL) != LLB_TX_OK) {
    llb_wstm_unlock(lfd);
    return LLB_TX_ERR_IO;
  }
  gen.prev_evidence_cid  = gen.merged_evidence_cid;
  gen.delta_evidence_cid = gen.merged_evidence_cid;

  // Genesis Continuation Manifest (408 B wire, LLB_MANIFEST_FLAG_PREMISE_BOUND)
  LlbContinuationManifest gm;
  memset(&gm, 0, sizeof gm);
  gm.logical_pos    = gen.next_pos;
  gm.logical_epoch  = gen.next_epoch;
  gm.next_token     = (uint32_t)gen.winning_next_token;
  gm.workspace_root = gen.target_world_cid;
  gm.evidence_root  = gen.merged_evidence_cid;
  gm.kv_root        = gen.next_kv_root;
  gm.recurrent_root = gen.next_gdn_root;
  llb_bind_manifest_premises(&gm, 0ULL);
  llb_manifest_encode(&gm, gen.manifest_wire);
  llb_manifest_compute_cid(&gm, &gen.manifest_cid);
  llb_tx_compute_commit_cid(&gen, &gen.record_cid);

  char cpath[LLB_WSTM_MAX_FULLPATH];
  if (llb_tx_commit_path(c, 1ULL, cpath, sizeof cpath) != 0 ||
      llb_wstm_write_file_atomic(cpath, &gen, sizeof gen, 0600u) != 0) {
    llb_wstm_unlock(lfd);
    return LLB_TX_ERR_IO;
  }
  int irc = llb_tx_install_from_commit(c, &gen);
  llb_tx_persist_work_meter(c);
  llb_wstm_unlock(lfd);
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
  if (!c || !spec || !out || spec->reserved_tokens == 0u ||
      spec->reserved_tokens > LLB_OMEGA_TX_MAX_TOKENS) return LLB_TX_ERR_ARG;

  pthread_mutex_lock(&c->mu);
  if (c->in_doubt) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_IN_DOUBT; }

  uint32_t slot = c->n_slots;
  for (uint32_t i = 0u; i < c->n_slots; i++) {
    if (c->slots[i]->state == TX_FREE) { slot = i; break; }
  }
  if (slot >= c->n_slots) { pthread_mutex_unlock(&c->mu); return LLB_TX_ERR_CAPACITY; }

  LlbOmegaTx* tx = c->slots[slot];
  memset(tx, 0, sizeof *tx);
  tx->log_fd = tx->kv_fd = tx->branch_fd = -1;
  llb_wstm_prepared_init(&tx->wstm_prep);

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

  tx->prev_commit    = c->auth.commit_cid;
  tx->problem        = spec->problem_cid;
  tx->premise_mask   = spec->premise_mask;
  tx->backend        = c->backend;
  tx->kv_row_stride  = c->kv_row_stride;
  tx->gdn_base       = c->auth.gdn_root;
  tx->boundary_next_token = c->auth.next_token;
  tx->rng_counter    = c->auth.rng_counter;
  llb_ev_store_init(&tx->delta);
  llb_ev_store_init(&tx->next);

  // Reserve Continuation child + LlbWrite atomically
  tx->parent = c->cont_pool.active;
  if (llb_cont_fork(&c->cont_pool, tx->parent, &tx->child) != LLB_CONT_OK ||
      llb_cont_reserve(&c->cont_pool, tx->child, spec->reserved_tokens, &tx->write) != LLB_CONT_OK) {
    llb_tx_slot_cleanup(c, tx);
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_CAPACITY;
  }
  tx->write.staged_premise_mask = spec->premise_mask;

  // Initialize execution plan baseline & rolling plan_trace CID
  if (llb_kv_view_init_suffix_lane(&tx->plan.view, (int32_t)c->auth.logical_pos,
                                   (int32_t)spec->reserved_tokens, (int32_t)spec->lane, 0, 2047) != 0) {
    llb_tx_slot_cleanup(c, tx);
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  llb_cid_from_domain("omega.plan_trace.v1", tx->key.owner.branch_id.bytes, 32u, &tx->plan_trace);

  // Fork isolated coordinator-owned Linux CoW workspace transaction
  if (llb_wstm_fork(&c->world_stm, spec->worker, spec->premise_mask, &tx->world) != 0) {
    llb_tx_slot_cleanup(c, tx);
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_IO;
  }

  // Optional branch-bound /dev/shm GDN innovation log region (0 socket bulk copy!)
  if (c->gdn_enabled && spec->allocate_shm_gdn) {
    tx->cfg = c->gdn_cfg;
    uint64_t k_off = 0, d_off = 0, a_off = 0;
    size_t tot = llb_tx_gdn_shm_total_bytes(&tx->cfg, &k_off, &d_off, &a_off);
    char bhex[65];
    llb_cid_to_hex(&tx->key.owner.branch_id, bhex);
    snprintf(tx->gdn_shm_name, sizeof tx->gdn_shm_name, "/llb_c6_%ld_%.16s", (long)getpid(), bhex);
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

static inline int llb_omega_tx_record_step(
    LlbOmegaCoordinator* c, TxHandle h, int32_t token_id,
    const uint8_t* kv_row, uint32_t kv_row_len, uint64_t rng_counter) {
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if (tx->recorded_steps >= tx->write.reserved_tokens ||
      tx->recorded_steps >= LLB_OMEGA_TX_MAX_TOKENS ||
      (kv_row && kv_row_len != tx->kv_row_stride)) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  uint32_t s = tx->recorded_steps;
  tx->tokens[s] = token_id;
  if (kv_row) {
    memcpy(tx->kv_rows + (size_t)s * tx->kv_row_stride, kv_row, tx->kv_row_stride);
  } else {
    memset(tx->kv_rows + (size_t)s * tx->kv_row_stride, (int)((token_id ^ (int32_t)s) & 0xff), tx->kv_row_stride);
  }
  tx->recorded_steps++;
  tx->boundary_next_token = token_id;
  tx->rng_counter         = rng_counter;
  (void)llb_work_charge_tokens(&c->work_meter, 0ULL, 1ULL, 0ULL);

  // Update per-step LlbExecPlan & rolling plan_trace digest (covers ALL steps 0..r-1!)
  if (llb_kv_view_init_suffix_lane(&tx->plan.view, (int32_t)c->auth.logical_pos,
                                   (int32_t)tx->write.reserved_tokens, (int32_t)tx->key.owner.lane,
                                   (int32_t)tx->recorded_steps, 2047) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  tx->plan.frontier.nrows = 1u;
  tx->plan.frontier.logical_pos[0]   = (int32_t)(c->auth.logical_pos + s);
  tx->plan.frontier.physical_slot[0] = (int32_t)((c->auth.logical_pos +
      (uint64_t)tx->key.owner.lane * tx->write.reserved_tokens + s) & 2047ULL);
  tx->plan.frontier.visible_rows[0]  = 1u;
  tx->plan.frontier.lane_id[0]       = (uint8_t)(tx->key.owner.lane & 7u);
  if (llb_exec_plan_validate(&tx->plan) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_ARG;
  }
  LlbSha256Ctx pctx;
  llb_sha256_init(&pctx);
  llb_sha256_update(&pctx, "omega.plan_step.v1", 18u);
  llb_tx_sha_cid(&pctx, &tx->plan_trace);
  llb_tx_sha_u32(&pctx, s);
  llb_tx_sha_u32(&pctx, (uint32_t)token_id);
  llb_tx_sha_u32(&pctx, (uint32_t)tx->plan.frontier.logical_pos[0]);
  llb_tx_sha_u32(&pctx, (uint32_t)tx->plan.frontier.physical_slot[0]);
  llb_tx_sha_u32(&pctx, (uint32_t)tx->plan.frontier.lane_id[0]);
  llb_sha256_final(&pctx, tx->plan_trace.bytes);

  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_tx_stage_evidence(
    LlbOmegaCoordinator* c, TxHandle h, const LlbEvidenceEvent* ev) {
  if (!ev) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if ((ev->premise_mask & ~tx->premise_mask) != 0ULL) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  if (llb_ev_ingest(&tx->delta, ev) != LLB_CONT_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

static inline int llb_omega_tx_stage_witness(
    LlbOmegaCoordinator* c, TxHandle h, const uint8_t wire[LLB_PWIT_DEFAULT_WIRE_BYTES],
    const LlbCid* exp_goal_cid, const LlbCid* exp_world_cid, const LlbCid* exp_checker_cid) {
  if (!wire || !exp_goal_cid || !exp_world_cid || !exp_checker_cid) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  LlbProofWitnessEnvelope env;
  if (llb_pwit_decode(wire, LLB_PWIT_DEFAULT_WIRE_BYTES, &env) != LLB_PDAG_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  if (!llb_cid_eq(&env.goal_cid, exp_goal_cid) ||
      !llb_cid_eq(&env.world_cid, exp_world_cid) ||
      !llb_cid_eq(&env.checker_cid, exp_checker_cid) ||
      (env.ev.premise_mask & ~tx->premise_mask) != 0ULL ||
      llb_ev_ingest(&tx->delta, &env.ev) != LLB_CONT_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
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

// Seal branch-bound /dev/shm GDN log: rejects foreign branch_id, verifies inode+size,
// revokes writable mapping -> remaps PROT_READ!
static inline int llb_omega_tx_seal_shm_gdn(
    LlbOmegaCoordinator* c, TxHandle h, uint32_t recorded_m, const LlbCid* producer_branch_id) {
  if (!producer_branch_id) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_OPEN, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if (!c->gdn_enabled || !tx->gdn_shm_mapped) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_GDN;
  }
  // Structural ownership check: reject foreign worker/branch log even if shape & epoch match!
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
  // Revoke RW mapping and remap read-only (PROT_READ); unlink /dev/shm name now so
  // even a subsequent SIGKILL never leaves an orphaned /dev/shm entry on disk!
  if (mprotect(tx->gdn_shm_ptr, tx->gdn_shm_bytes, PROT_READ) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_IO;
  }
  if (tx->gdn_shm_name[0]) {
    (void)shm_unlink(tx->gdn_shm_name);
    tx->gdn_shm_name[0] = '\0';
  }
  tx->log.recorded_m   = recorded_m;
  tx->log.epoch        = tx->key.owner.world_epoch;
  tx->recorded         = recorded_m;
  tx->gdn_shm_readonly = 1;
  tx->gdn_shm_sealed   = 1;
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
  if (c->gdn_enabled && (!tx->gdn_shm_sealed || accepted_prefix > tx->recorded)) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_GDN;
  }

  tx->key.accepted_prefix = accepted_prefix;
  llb_tx_compute_tape_cid(c->auth.logical_pos, accepted_prefix, tx->tokens, &tx->key.tape_cid);

  // Compute all 6 immutable resource seals bound to canonical TxKey!
  LlbCid cont_p;
  llb_cid_from_domain("omega.cont_res.v1", &tx->write.ticket, sizeof tx->write.ticket, &cont_p);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_CONT, accepted_prefix, &cont_p, &tx->cont_s);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_PLAN, accepted_prefix, &tx->plan_trace, &tx->plan_s);

  // KV seal covers exact accepted prefix [0..accepted_prefix)
  uint32_t new_kv_len = c->kv_len + accepted_prefix;
  if (new_kv_len > LLB_OMEGA_TX_MAX_TOKENS) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_CAPACITY;
  }
  int32_t full_tok[LLB_OMEGA_TX_MAX_TOKENS];
  uint8_t full_kv[LLB_OMEGA_TX_MAX_KV_BYTES];
  if (c->kv_len) {
    memcpy(full_tok, c->kv_tokens, (size_t)c->kv_len * sizeof(int32_t));
    memcpy(full_kv,  c->kv_bytes,  (size_t)c->kv_len * c->kv_row_stride);
  }
  memcpy(full_tok + c->kv_len, tx->tokens, (size_t)accepted_prefix * sizeof(int32_t));
  memcpy(full_kv + (size_t)c->kv_len * c->kv_row_stride, tx->kv_rows,
         (size_t)accepted_prefix * c->kv_row_stride);
  llb_tx_compute_kv_state_cid(new_kv_len, c->kv_row_stride, full_tok, full_kv, &tx->kv_root);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_KV, (uint64_t)new_kv_len * c->kv_row_stride,
                      &tx->kv_root, &tx->kv_s);

  // GDN innovation-prefix seal (binds accepted prefix 0..r-1 in /dev/shm!)
  llb_tx_compute_gdn_log_prefix_cid(c->gdn_enabled, &tx->cfg, &tx->log, accepted_prefix, &tx->log_prefix);
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_GDN,
                      c->gdn_enabled ? (uint64_t)tx->gdn_shm_bytes : 0ULL,
                      &tx->log_prefix, &tx->gdn_s);

  // World staging seal (binds staged branch directory Merkle CID!)
  LlbCid w_stage_cid;
  if (llb_wstm_merkle_dir(tx->world.branch_dir, w_stage_cid.bytes) != 0) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_IO;
  }
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_WORLD, (uint64_t)tx->world.n_writes, &w_stage_cid, &tx->world_s);

  // Evidence delta seal
  if (llb_compute_evidence_store_cid(&tx->delta, &tx->delta_ev_cid) != OECP2_OK) {
    pthread_mutex_unlock(&c->mu);
    return LLB_TX_ERR_EVIDENCE;
  }
  llb_tx_compute_seal(&tx->key, LLB_TX_RES_EVIDENCE, tx->delta.n_atoms, &tx->delta_ev_cid, &tx->ev_s);

  tx->state = TX_FROZEN;
  pthread_mutex_unlock(&c->mu);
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

  // 1. Verify active continuation, epoch, and base world CID match tx ownership
  if (tx->key.owner.world_epoch != c->auth.world_epoch ||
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

  // Re-verify immutable seals (detects post-freeze 1-bit /dev/shm or branch tamper!)
  {
    LlbCid re_log_prefix;
    llb_tx_compute_gdn_log_prefix_cid(c->gdn_enabled, &tx->cfg, &tx->log,
                                      tx->key.accepted_prefix, &re_log_prefix);
    TxSeal re_gdn;
    llb_tx_compute_seal(&tx->key, LLB_TX_RES_GDN,
                        c->gdn_enabled ? (uint64_t)tx->gdn_shm_bytes : 0ULL,
                        &re_log_prefix, &re_gdn);
    if (!llb_cid_eq(&re_gdn.seal, &tx->gdn_s.seal)) {
      rc = LLB_TX_ERR_SEAL;
      goto out_unlock;
    }
    LlbCid re_w_stage;
    if (llb_wstm_merkle_dir(tx->world.branch_dir, re_w_stage.bytes) != 0) {
      rc = LLB_TX_ERR_IO;
      goto out_unlock;
    }
    TxSeal re_ws;
    llb_tx_compute_seal(&tx->key, LLB_TX_RES_WORLD, (uint64_t)tx->world.n_writes, &re_w_stage, &re_ws);
    if (!llb_cid_eq(&re_ws.seal, &tx->world_s.seal)) {
      rc = LLB_TX_ERR_SEAL;
      goto out_unlock;
    }
    LlbCid re_delta_ev;
    if (llb_compute_evidence_store_cid(&tx->delta, &re_delta_ev) != OECP2_OK) {
      rc = LLB_TX_ERR_EVIDENCE;
      goto out_unlock;
    }
    TxSeal re_ev;
    llb_tx_compute_seal(&tx->key, LLB_TX_RES_EVIDENCE, tx->delta.n_atoms, &re_delta_ev, &re_ev);
    if (!llb_cid_eq(&re_ev.seal, &tx->ev_s.seal)) {
      rc = LLB_TX_ERR_SEAL;
      goto out_unlock;
    }
  }

  // 3. Recompute full GDN state on private copy -> full S0_bytes SHA-256 (never 4 KiB!)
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

    // Persist durable pre-commit base S0 & accepted innovation-log slice
    tx->gdn_base_obj_cid = c->gdn_base_obj_cid;
    size_t k_per = (size_t)tx->cfg.n_layers * tx->cfg.n_k_heads * tx->cfg.head_dim * sizeof(float);
    size_t d_per = (size_t)tx->cfg.n_layers * tx->cfg.n_v_heads * tx->cfg.head_dim * sizeof(float);
    size_t a_per = (size_t)tx->cfg.n_layers * tx->cfg.n_v_heads * sizeof(float);
    size_t r = tx->key.accepted_prefix;
    size_t log_tot = r * (k_per + d_per + a_per);
    uint8_t* lbuf = (uint8_t*)malloc(log_tot);
    if (!lbuf) { rc = LLB_TX_ERR_OOM; goto out_unlock; }
    memcpy(lbuf,                   tx->log.k_log,     r * k_per);
    memcpy(lbuf + r * k_per,       tx->log.delta_log, r * d_per);
    memcpy(lbuf + r * (k_per + d_per), tx->log.alpha_log, r * a_per);
    rc = llb_tx_obj_put(c, lbuf, log_tot, &tx->gdn_log_obj_cid, &tx->durable_recovery_bytes);
    free(lbuf);
    if (rc != LLB_TX_OK) goto out_unlock;
  } else {
    llb_tx_compute_gdn_state_cid(0, NULL, 0u, &tx->gdn_after);
  }

  // 4. Merge branch evidence privately -> verify premises & compute merged_evidence_cid
  tx->next = c->evidence_store;
  if (llb_ev_merge(&tx->next, &tx->delta) != LLB_CONT_OK ||
      !llb_ev_premises_valid(&tx->next, tx->premise_mask) ||
      llb_compute_evidence_store_cid(&tx->next, &tx->next_ev) != OECP2_OK) {
    rc = LLB_TX_ERR_EVIDENCE;
    goto out_unlock;
  }
  rc = llb_tx_obj_put(c, &tx->next, sizeof tx->next, &tx->merged_ev_obj_cid, &tx->durable_recovery_bytes);
  if (rc != LLB_TX_OK) goto out_unlock;

  // 5. Persist target KV snapshot object
  {
    uint32_t new_kv_len = c->kv_len + tx->key.accepted_prefix;
    int32_t full_tok[LLB_OMEGA_TX_MAX_TOKENS];
    uint8_t full_kv[LLB_OMEGA_TX_MAX_KV_BYTES];
    if (c->kv_len) {
      memcpy(full_tok, c->kv_tokens, (size_t)c->kv_len * sizeof(int32_t));
      memcpy(full_kv,  c->kv_bytes,  (size_t)c->kv_len * c->kv_row_stride);
    }
    memcpy(full_tok + c->kv_len, tx->tokens, (size_t)tx->key.accepted_prefix * sizeof(int32_t));
    memcpy(full_kv + (size_t)c->kv_len * c->kv_row_stride, tx->kv_rows,
           (size_t)tx->key.accepted_prefix * c->kv_row_stride);
    rc = llb_tx_persist_kv_snapshot(c, new_kv_len, full_tok, full_kv,
                                    &tx->kv_obj_cid, &tx->durable_recovery_bytes);
    if (rc != LLB_TX_OK) goto out_unlock;
  }

  // 6. Stage WorldSTM validation + durable non-destructive undo preimages + journal.bin!
  if (llb_wstm_prepare_locked(&c->world_stm, &tx->world, &cur_ws, &tx->wstm_prep, &wcf) != 0) {
    rc = (wcf.status == LLB_WSTM_ABORT_CORRUPT_STAGING) ? LLB_TX_ERR_SEAL : LLB_TX_ERR_CONFLICT;
    goto out_unlock;
  }

  // 7. Persist immutable Redo FS manifest + content blobs (enables post-decision idempotent redo!)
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

  // 8. Persist monotonic work meter & durable `active.prepare` record BEFORE leaving prepare()!
  llb_tx_persist_work_meter(c);
  {
    LlbOmegaPrepRecord pr;
    memset(&pr, 0, sizeof pr);
    pr.magic            = LLB_OMEGA_PREP_MAGIC;
    pr.prev_epoch       = c->auth.world_epoch;
    pr.next_epoch       = c->auth.world_epoch + 1ULL;
    pr.tx_id            = tx->key.owner.tx_id;
    pr.branch_id        = tx->key.owner.branch_id;
    pr.prev_world_cid   = c->auth.world_cid;
    pr.gdn_base_obj_cid = c->gdn_base_obj_cid;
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
  (void)llb_wstm_abort_prepared_locked(&c->world_stm, &tx->wstm_prep, 0);
out_unlock:
  free(tmp_S);
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;
}

// ZERO-POINTER SINGLE-DECISION 2PC PUBLICATION (Astra Ceiling 6.0 §§2, 5.6, 6):
// Takes ONLY Coordinator + TxHandle + Receipt output (ZERO external pointers/prefixes!).
static inline int llb_omega_tx_publish(
    LlbOmegaCoordinator* c, TxHandle h, LlbOmegaReceipt* out) {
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
  LlbRef sealed_child = llb_ref_nil();
  LlbOmegaCommitRecord rec;
  memset(&rec, 0, sizeof rec);
  char tmp_cpath[LLB_WSTM_MAX_FULLPATH], final_cpath[LLB_WSTM_MAX_FULLPATH];

  if (tx->key.owner.world_epoch != c->auth.world_epoch) {
    rc = LLB_TX_ERR_CONFLICT;
    goto fail_pre_decision;
  }
  {
    LlbWorldStateDisk ws_now;
    LlbCid re_w_stage;
    TxSeal re_ws;
    if (llb_wstm_state_read(&c->world_stm, &ws_now) != 0 ||
        ws_now.world_epoch != tx->key.owner.world_epoch ||
        memcmp(ws_now.world_cid, tx->key.owner.base_world_cid.bytes, 32u) != 0) {
      rc = LLB_TX_ERR_CONFLICT;
      goto fail_pre_decision;
    }
    if (llb_wstm_merkle_dir(tx->world.branch_dir, re_w_stage.bytes) != 0) {
      rc = LLB_TX_ERR_IO;
      goto fail_pre_decision;
    }
    llb_tx_compute_seal(&tx->key, LLB_TX_RES_WORLD, (uint64_t)tx->world.n_writes, &re_w_stage, &re_ws);
    if (!llb_cid_eq(&re_ws.seal, &tx->world_s.seal)) {
      rc = LLB_TX_ERR_SEAL;
      goto fail_pre_decision;
    }
  }

  tx->state = TX_APPLYING;
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_WSTM_STAGE)) != LLB_TX_OK) goto fail_pre_decision;

  // Step 1: Apply verified FS write set into `base_dir` (honoring MID_WSTM_APPLY fault!)
  if (c->fault_point == LLB_TX_FAULT_MID_WSTM_APPLY && !c->fault_fired) {
    int step = (c->fault_write_idx > 0) ? c->fault_write_idx : 1;
    if (c->fault_sigkill) c->world_stm.sigkill_at_publish_step = step;
    else                  c->world_stm.fail_at_publish_step    = step;
    c->fault_fired = 1;
  }
  arc = llb_wstm_apply_prepared_locked(&c->world_stm, &tx->world, &tx->wstm_prep);
  c->world_stm.sigkill_at_publish_step = 0;
  c->world_stm.fail_at_publish_step    = 0;
  if (arc != 0) {
    rc = (c->fault_point == LLB_TX_FAULT_MID_WSTM_APPLY) ? LLB_TX_ERR_FAULT_INJECTED : LLB_TX_ERR_IO;
    goto fail_pre_decision;
  }
  memcpy(tx->new_world.bytes, tx->wstm_prep.applied_world_cid, 32u);
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_WSTM_APPLY_BEFORE_DECISION)) != LLB_TX_OK) {
    goto fail_pre_decision;
  }

  // Step 2: Build canonical 408-B ContinuationManifest & single Commit Decision Record
  memset(&tx->manifest, 0, sizeof tx->manifest);
  tx->manifest.parent         = c->auth.cont_manifest_cid;
  tx->manifest.logical_pos    = c->auth.logical_pos + tx->key.accepted_prefix;
  tx->manifest.logical_epoch  = c->auth.world_epoch + 1ULL;
  tx->manifest.next_token     = (uint32_t)tx->boundary_next_token;
  tx->manifest.workspace_root = tx->new_world;
  tx->manifest.evidence_root  = tx->delta_ev_cid; // Branch manifest authenticates delta CID!
  tx->manifest.kv_root        = tx->kv_root;
  tx->manifest.recurrent_root = tx->gdn_after;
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
  rec.manifest_cid        = tx->manifest_cid;
  llb_tx_compute_commit_cid(&rec, &rec.record_cid);

  // Step 3: Write temp commit file, fsync, close -> SINGLE LINEARIZABLE RENAME -> fsync(commits/)!
  if (llb_tx_commit_path(c, rec.next_epoch, final_cpath, sizeof final_cpath) != 0 ||
      snprintf(tmp_cpath, sizeof tmp_cpath, "%s/.wstm.commit.%020llu.%ld",
               c->commits_dir, (unsigned long long)rec.next_epoch, (long)getpid()) >= (int)sizeof tmp_cpath) {
    rc = LLB_TX_ERR_IO;
    goto fail_pre_decision;
  }
  {
    int cfd = open(tmp_cpath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (cfd < 0) { rc = LLB_TX_ERR_IO; goto fail_pre_decision; }
    const uint8_t* p = (const uint8_t*)&rec;
    size_t left = sizeof rec;
    while (left > 0u) {
      ssize_t w = write(cfd, p, left);
      if (w < 0) { if (errno == EINTR) continue; close(cfd); unlink(tmp_cpath); rc = LLB_TX_ERR_IO; goto fail_pre_decision; }
      p += (size_t)w; left -= (size_t)w;
    }
    if (fsync(cfd) != 0 || close(cfd) != 0) {
      (void)close(cfd); unlink(tmp_cpath); rc = LLB_TX_ERR_IO; goto fail_pre_decision;
    }
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_COMMIT_FILE_FSYNC_BEFORE_RENAME)) != LLB_TX_OK) {
    (void)unlink(tmp_cpath);
    goto fail_pre_decision;
  }

  // === LINEARIZABLE SINGLE COMMIT POINT ===
  if (rename(tmp_cpath, final_cpath) != 0) {
    (void)unlink(tmp_cpath);
    rc = LLB_TX_ERR_IO;
    goto fail_pre_decision;
  }
  tx->state = TX_DECIDED;

  if (llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC) != LLB_TX_OK) {
    // Uncertain durability window after rename: return IN_DOUBT & fence readers!
    c->in_doubt = 1;
    rc = LLB_TX_ERR_IN_DOUBT;
    goto fail_post_decision;
  }
  if (llb_wstm_fsync_dir(c->commits_dir) != 0) {
    c->in_doubt = 1;
    rc = LLB_TX_ERR_IN_DOUBT;
    goto fail_post_decision;
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_COMMIT_DIR_FSYNC)) != LLB_TX_OK) {
    goto fail_post_decision;
  }

  // Step 4: Install `world_state.bin` from durable commit record
  {
    LlbWorldStateDisk new_ws = tx->wstm_prep.prev_state;
    new_ws.world_epoch = rec.next_epoch;
    memcpy(new_ws.world_cid, rec.target_world_cid.bytes, 32u);
    if (tx->wstm_prep.is_fast) new_ws.commit_fast_count++;
    else                       new_ws.commit_merged_count++;
    if (llb_wstm_state_write(&c->world_stm, &new_ws) != 0) {
      rc = LLB_TX_ERR_IO;
      goto fail_post_decision;
    }
  }
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_WSTM_COMMIT_BEFORE_GDN)) != LLB_TX_OK) {
    goto fail_post_decision;
  }

  // Step 5: Materialize accepted GDN prefix into authoritative S0 (fault-testable mid-commit!)
  if (c->gdn_enabled) {
    if (c->fault_point == LLB_TX_FAULT_MID_GDN_COMMIT && !c->fault_fired) {
      // Simulate partial S0 mutation (corrupting half of S0 before crash -> recovery MUST rebuild from immutable base!)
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

  // Step 6: Promote KV rows to `p_parent + r`
  if (c->fault_point == LLB_TX_FAULT_MID_KV_PROMOTION && !c->fault_fired) {
    if (c->kv_len < LLB_OMEGA_TX_MAX_TOKENS) c->kv_tokens[c->kv_len] = tx->tokens[0];
    if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_MID_KV_PROMOTION)) != LLB_TX_OK) goto fail_post_decision;
  }
  memcpy(c->kv_tokens + c->kv_len, tx->tokens, (size_t)rec.accepted_prefix * sizeof(int32_t));
  memcpy(c->kv_bytes + (size_t)c->kv_len * c->kv_row_stride, tx->kv_rows,
         (size_t)rec.accepted_prefix * c->kv_row_stride);
  c->kv_len += rec.accepted_prefix;
  c->kv_obj_cid = rec.kv_obj_cid;

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_GDN_BEFORE_CONT)) != LLB_TX_OK) goto fail_post_decision;

  // Step 7: Seal & resume winning 128-B LlbContinuation
  tx->write.staged.next_token = rec.winning_next_token;
  sealed_child = llb_ref_nil();
  if (llb_cont_publish(&c->cont_pool, &tx->write, rec.accepted_prefix, &sealed_child) != LLB_CONT_OK ||
      llb_cont_resume(&c->cont_pool, sealed_child) != LLB_CONT_OK) {
    rc = LLB_TX_ERR_IO;
    goto fail_post_decision;
  }
  c->active_manifest = tx->manifest;

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_CONT_BEFORE_EVIDENCE)) != LLB_TX_OK) goto fail_post_decision;

  // Step 8: Install verified merged LlbEvidenceStore
  c->evidence_store = tx->next;
  c->ev_obj_cid     = rec.merged_ev_obj_cid;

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
  c->auth.commit_cid         = rec.record_cid;
  tx->state = TX_READY;
  llb_tx_persist_work_meter(c);

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_BEFORE_JOURNAL_CLEANUP)) != LLB_TX_OK) goto fail_post_decision;

  // Step 10: Retire prepare marker & undo journal durably
  (void)unlink(c->prep_path);
  (void)llb_wstm_fsync_dir(c->prepared_dir);
  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_MID_JOURNAL_CLEANUP)) != LLB_TX_OK) goto fail_post_decision;
  (void)llb_wstm_retire_dir_durable(c->world_stm.meta_dir, c->world_stm.journal_dir);
  tx->wstm_prep.journal_activated = 0;

  // Populate receipt & clean up slot
  out->status                 = LLB_TX_OK;
  out->wstm_status            = rec.is_fast ? LLB_WSTM_COMMIT_FAST : LLB_WSTM_COMMIT_MERGED;
  out->key                    = tx->key;
  out->authority              = c->auth;
  out->committed_cont         = sealed_child;
  out->durable_recovery_bytes = tx->durable_recovery_bytes + (uint64_t)sizeof rec;
  out->shm_payload_bytes      = (uint64_t)tx->gdn_shm_bytes;

  tx->child = llb_ref_nil(); // Ownership transferred to active pool!
  llb_tx_slot_cleanup(c, tx);

  if ((rc = llb_tx_check_fault(c, LLB_TX_FAULT_AFTER_READY_BEFORE_ACK)) != LLB_TX_OK) {
    llb_wstm_unlock(lfd);
    pthread_mutex_unlock(&c->mu);
    return rc;
  }

  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;

fail_pre_decision:
  // Undo any partial filesystem mutation before decision!
  (void)llb_wstm_abort_prepared_locked(&c->world_stm, &tx->wstm_prep, 0);
  (void)unlink(c->prep_path);
  (void)llb_wstm_fsync_dir(c->prepared_dir);
  llb_work_record_rollback(&c->work_meter);
  llb_tx_persist_work_meter(c);
  llb_tx_slot_cleanup(c, tx);
  out->status = rc;
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;

fail_post_decision:
  // Decision already persisted on disk: keep `in_doubt` fenced until `llb_omega_tx_recover()` runs!
  c->in_doubt = 1;
  out->status = rc;
  llb_wstm_unlock(lfd);
  pthread_mutex_unlock(&c->mu);
  return rc;
}

static inline int llb_omega_tx_abort(LlbOmegaCoordinator* c, TxHandle h) {
  if (!c) return LLB_TX_ERR_ARG;
  pthread_mutex_lock(&c->mu);
  int err = LLB_TX_OK;
  LlbOmegaTx* tx = llb_tx_resolve(c, h, TX_FREE, &err);
  if (!tx) { pthread_mutex_unlock(&c->mu); return err; }
  if (tx->state == TX_PREPARED) {
    int lfd = llb_wstm_lock_raw(&c->world_stm);
    if (lfd >= 0) {
      (void)llb_wstm_abort_prepared_locked(&c->world_stm, &tx->wstm_prep, 0);
      (void)unlink(c->prep_path);
      (void)llb_wstm_fsync_dir(c->prepared_dir);
      llb_wstm_unlock(lfd);
    }
  }
  llb_work_record_rollback(&c->work_meter);
  llb_tx_persist_work_meter(c);
  llb_tx_slot_cleanup(c, tx);
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

// Idempotent retry acknowledgement query (handles AFTER_READY_BEFORE_ACK without double-commit!)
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
  out->status                     = LLB_TX_OK;
  out->idempotent_replay          = 1;
  out->wstm_status                = rec.is_fast ? LLB_WSTM_COMMIT_FAST : LLB_WSTM_COMMIT_MERGED;
  out->authority.world_epoch      = rec.next_epoch;
  out->authority.logical_pos      = rec.next_pos;
  out->authority.next_token       = rec.winning_next_token;
  out->authority.rng_counter      = rec.rng_counter;
  out->authority.world_cid        = rec.target_world_cid;
  out->authority.kv_root          = rec.next_kv_root;
  out->authority.gdn_root         = rec.next_gdn_root;
  out->authority.cont_manifest_cid= rec.manifest_cid;
  out->authority.evidence_cid     = rec.merged_evidence_cid;
  out->authority.delta_evidence_cid = rec.delta_evidence_cid;
  out->authority.commit_cid       = rec.record_cid;
  out->committed_cont             = c->cont_pool.active;
  pthread_mutex_unlock(&c->mu);
  return LLB_TX_OK;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_OMEGA_TX_H
