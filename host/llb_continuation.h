// host/llb_continuation.h — Via Negativa Continuation Substrate, Monotonic External Work Meter,
// and 4-State Belnap / Radul-Sussman Propagator CvRDT with Dependency-Directed Backtracking (DDB).
//
// Standalone C11 header (compiles with ZERO CUDA headers under strict Clang-21 & GCC-15 + ASan/UBSan):
//   1. Exact 128-byte LlbContinuation with generation-checked LlbRef {slot, generation} (0 ABA hits)
//      and 5-op API: llb_fork / llb_reserve / llb_publish / llb_abort / llb_resume + PUSH/POP/COMMIT.
//   2. Strictly separate monotonic LlbWorkMeter outside LlbContinuation (rollback NEVER refunds work).
//   3. Canonical state-based CvRDT LlbEvidenceStore implementing 4-state Belnap lattice
//      {UNKNOWN, SUPPORTED, REFUTED, CONFLICTED} with LLB_EV_EXEC_ERROR strictly excluded from
//      refute_set, plus premise-tagged DDB Nogood antichain & llb_ev_find_valid_ancestor().
#ifndef LLB_CONTINUATION_H
#define LLB_CONTINUATION_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#define LLB_CONT_THREAD_LOCAL thread_local
#else
#define LLB_CONT_THREAD_LOCAL _Thread_local
#endif

// ---- Status Codes -----------------------------------------------------------
typedef enum {
  LLB_CONT_OK                  =  0,
  LLB_CONT_ERR_ARG             = -1,
  LLB_CONT_ERR_OOM             = -2,
  LLB_CONT_ERR_POOL_FULL       = -3,
  LLB_CONT_ERR_BAD_REF         = -4,
  LLB_CONT_ERR_STALE_GEN       = -5,
  LLB_CONT_ERR_NOT_SEALED      = -6,
  LLB_CONT_ERR_ALREADY_SEALED  = -7,
  LLB_CONT_ERR_BUSY_WRITING    = -8,
  LLB_CONT_ERR_BAD_WRITE       = -9,
  LLB_CONT_ERR_OVERFLOW        = -10,
  LLB_CONT_ERR_STACK_FULL      = -11,
  LLB_CONT_ERR_STACK_EMPTY     = -12,
  LLB_CONT_ERR_BUDGET_EXCEEDED = -13,
  LLB_CONT_ERR_NO_ANCESTOR     = -14,
  LLB_CONT_ERR_CAPACITY        = -15
} LlbContStatus;

// ---- Generation-Checked Local Handle & 128-Byte Continuation ----------------
typedef struct {
  uint32_t slot;
  uint32_t generation;
} LlbRef;

static inline LlbRef llb_ref_nil(void) {
  LlbRef r;
  r.slot       = 0u;
  r.generation = 0u;
  return r;
}

static inline int llb_ref_is_nil(LlbRef r) {
  return r.generation == 0u;
}

static inline int llb_ref_eq(LlbRef a, LlbRef b) {
  return a.slot == b.slot && a.generation == b.generation;
}

#define LLB_CONT_FLAG_SEALED  (1u << 0)
#define LLB_CONT_FLAG_WRITING (1u << 1)
#define LLB_CONT_FLAG_ACTIVE  (1u << 2)
#define LLB_CONT_FLAG_TAINTED (1u << 3)

typedef struct {
  LlbRef parent;
  LlbRef kv;
  LlbRef recurrent;
  LlbRef tokens;
  LlbRef program;
  LlbRef vm;
  LlbRef controller;
  LlbRef anchor;
  LlbRef policy;
  LlbRef workspace;
  LlbRef evidence;
  LlbRef numeric_contract;

  uint64_t logical_pos;
  uint64_t commit_epoch;
  uint64_t rng_counter;

  int32_t  next_token;
  uint32_t flags;
} LlbContinuation;

#ifndef __cplusplus
_Static_assert(sizeof(LlbRef) == 8, "LlbRef must be 8 bytes");
_Static_assert(sizeof(LlbContinuation) == 128, "continuation layout changed");
#endif

// ---- Slot & Pool Representation ---------------------------------------------
typedef struct LlbContinuationPool LlbContinuationPool;

typedef struct {
  LlbContinuation cont;
  uint32_t        generation;   // Monotonic >= 1; bumped on slot reclamation (ABA-proof)
  uint32_t        in_use;       // 1 when live, 0 when on freelist or retired
  uint32_t        owner_alive;  // 1 until explicitly dropped via llb_cont_drop
  uint32_t        child_pins;   // Number of live child slots referencing this slot as parent
  uint32_t        active_pin;   // 1 iff currently pool->active
  uint32_t        stack_pins;   // Number of LIFO stack frames pinning this slot
  uint32_t        write_ticket; // Monotonic ticket guarding LlbWrite transactions
  uint32_t        next_free;    // Freelist link when in_use == 0 (UINT32_MAX = end)
  uint64_t        premise_mask; // DDB active assumption bitmask (up to 64 premises)
} LlbContinuationSlot;

struct LlbContinuationPool {
  LlbContinuationSlot* slots;
  uint32_t             capacity;
  uint32_t             live_count;
  uint32_t             free_head;
  uint32_t             next_ticket;
  uint64_t             epoch_counter;
  LlbRef               active;

  // Accounting metrics for forensic verification
  uint64_t             total_forks;
  uint64_t             total_publishes;
  uint64_t             total_aborts;
  uint64_t             total_resumes;
  uint64_t             total_reclaims;
  uint64_t             stale_ref_rejections;
};

// Private write transaction staged outside the public continuation slot until llb_publish()
typedef struct {
  LlbContinuationPool* pool;
  LlbRef               target;
  uint64_t             base_pos;
  uint32_t             reserved_tokens;
  uint32_t             ticket;
  uint32_t             active;

  // Privately staged post-step handles & cursor fields (committed atomically on llb_publish)
  LlbContinuation      staged;
  uint64_t             staged_premise_mask;
} LlbWrite;

static LLB_CONT_THREAD_LOCAL LlbContinuationPool* g_llb_bound_pool = NULL;

static inline void llb_cont_bind_pool(LlbContinuationPool* pool) {
  g_llb_bound_pool = pool;
}

static inline LlbContinuationPool* llb_cont_bound_pool(void) {
  return g_llb_bound_pool;
}

// ---- Pool Lifecycle & Resolution --------------------------------------------
static inline int llb_cont_pool_init(LlbContinuationPool* pool, uint32_t capacity) {
  if (!pool || capacity == 0u || capacity > (UINT32_MAX / 2u)) return LLB_CONT_ERR_ARG;
  size_t cap_sz = (size_t)capacity;
  if (cap_sz > SIZE_MAX / sizeof(LlbContinuationSlot)) return LLB_CONT_ERR_OVERFLOW;

  memset(pool, 0, sizeof(*pool));
  pool->slots = (LlbContinuationSlot*)calloc((size_t)capacity, sizeof(LlbContinuationSlot));
  if (!pool->slots) return LLB_CONT_ERR_OOM;

  pool->capacity    = capacity;
  pool->free_head   = 0u;
  pool->next_ticket = 1u;
  pool->active      = llb_ref_nil();

  for (uint32_t i = 0u; i < capacity; i++) {
    pool->slots[i].generation = 1u;
    pool->slots[i].in_use     = 0u;
    pool->slots[i].next_free  = (i + 1u < capacity) ? (i + 1u) : UINT32_MAX;
  }
  return LLB_CONT_OK;
}

static inline void llb_cont_pool_free(LlbContinuationPool* pool) {
  if (!pool) return;
  if (g_llb_bound_pool == pool) g_llb_bound_pool = NULL;
  free(pool->slots);
  memset(pool, 0, sizeof(*pool));
}

static inline int llb_cont_resolve_slot_mut(LlbContinuationPool* pool, LlbRef ref,
                                            LlbContinuationSlot** out_slot) {
  if (!pool || !pool->slots || !out_slot) return LLB_CONT_ERR_ARG;
  *out_slot = NULL;
  if (ref.generation == 0u || ref.slot >= pool->capacity) return LLB_CONT_ERR_BAD_REF;
  LlbContinuationSlot* s = &pool->slots[ref.slot];
  if (!s->in_use || s->generation != ref.generation) {
    pool->stale_ref_rejections++;
    return LLB_CONT_ERR_STALE_GEN;
  }
  *out_slot = s;
  return LLB_CONT_OK;
}

static inline int llb_cont_resolve_slot_const(const LlbContinuationPool* pool, LlbRef ref,
                                              const LlbContinuationSlot** out_slot) {
  if (!pool || !pool->slots || !out_slot) return LLB_CONT_ERR_ARG;
  *out_slot = NULL;
  if (ref.generation == 0u || ref.slot >= pool->capacity) return LLB_CONT_ERR_BAD_REF;
  const LlbContinuationSlot* s = &pool->slots[ref.slot];
  if (!s->in_use || s->generation != ref.generation) return LLB_CONT_ERR_STALE_GEN;
  *out_slot = s;
  return LLB_CONT_OK;
}

static inline int llb_cont_get(LlbContinuationPool* pool, LlbRef ref, LlbContinuation* out_cont) {
  if (!out_cont) return LLB_CONT_ERR_ARG;
  LlbContinuationSlot* s = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, ref, &s);
  if (rc != LLB_CONT_OK) return rc;
  *out_cont = s->cont;
  return LLB_CONT_OK;
}

static inline int llb_cont_set_premises(LlbContinuationPool* pool, LlbRef ref, uint64_t premise_mask) {
  LlbContinuationSlot* s = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, ref, &s);
  if (rc != LLB_CONT_OK) return rc;
  s->premise_mask = premise_mask;
  return LLB_CONT_OK;
}

static inline int llb_cont_add_premises(LlbContinuationPool* pool, LlbRef ref, uint64_t premise_mask) {
  LlbContinuationSlot* s = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, ref, &s);
  if (rc != LLB_CONT_OK) return rc;
  s->premise_mask |= premise_mask;
  return LLB_CONT_OK;
}

static inline int llb_cont_get_premises(const LlbContinuationPool* pool, LlbRef ref,
                                        uint64_t* out_premise_mask) {
  if (!out_premise_mask) return LLB_CONT_ERR_ARG;
  const LlbContinuationSlot* s = NULL;
  int rc = llb_cont_resolve_slot_const(pool, ref, &s);
  if (rc != LLB_CONT_OK) return rc;
  *out_premise_mask = s->premise_mask;
  return LLB_CONT_OK;
}

static inline int llb_cont_alloc_slot(LlbContinuationPool* pool, LlbContinuationSlot** out_slot,
                                      LlbRef* out_ref) {
  if (pool->free_head == UINT32_MAX) return LLB_CONT_ERR_POOL_FULL;
  uint32_t idx = pool->free_head;
  LlbContinuationSlot* s = &pool->slots[idx];
  pool->free_head = s->next_free;

  uint32_t gen = s->generation;
  memset(s, 0, sizeof(*s));
  s->generation  = gen;
  s->in_use      = 1u;
  s->owner_alive = 1u;
  s->next_free   = UINT32_MAX;
  pool->live_count++;

  LlbRef r;
  r.slot       = idx;
  r.generation = gen;
  *out_slot    = s;
  *out_ref     = r;
  return LLB_CONT_OK;
}

// Reclaims slot iff zero remaining owners/pins/writes, cascading to unpinned ancestors iteratively.
static inline void llb_cont_try_reclaim_idx(LlbContinuationPool* pool, uint32_t idx) {
  while (idx < pool->capacity) {
    LlbContinuationSlot* s = &pool->slots[idx];
    if (!s->in_use) break;
    if (s->owner_alive != 0u || s->child_pins != 0u || s->active_pin != 0u ||
        s->stack_pins != 0u || (s->cont.flags & LLB_CONT_FLAG_WRITING) != 0u) {
      break;
    }

    LlbRef parent = s->cont.parent;
    uint32_t old_gen = s->generation;
    memset(&s->cont, 0, sizeof(s->cont));
    s->in_use       = 0u;
    s->write_ticket = 0u;
    s->premise_mask = 0ULL;
    if (old_gen < UINT32_MAX) {
      s->generation = old_gen + 1u;
      s->next_free  = pool->free_head;
      pool->free_head = idx;
    } else {
      // Generation exhausted: retire physical slot permanently rather than wrapping to 0/1.
      s->next_free = UINT32_MAX;
    }
    if (pool->live_count > 0u) pool->live_count--;
    pool->total_reclaims++;

    // Decrement parent's child_pins and continue loop if parent also became reclaimable.
    if (!llb_ref_is_nil(parent) && parent.slot < pool->capacity) {
      LlbContinuationSlot* ps = &pool->slots[parent.slot];
      if (ps->in_use && ps->generation == parent.generation && ps->child_pins > 0u) {
        ps->child_pins--;
        idx = parent.slot;
        continue;
      }
    }
    break;
  }
}

// Create a sealed root continuation (e.g. initial system prompt checkpoint).
static inline int llb_cont_create_root(LlbContinuationPool* pool, uint64_t initial_pos,
                                       int32_t initial_next_token, uint64_t premise_mask,
                                       LlbRef* out_root) {
  if (!pool || !out_root) return LLB_CONT_ERR_ARG;
  LlbContinuationSlot* s = NULL;
  LlbRef r = llb_ref_nil();
  int rc = llb_cont_alloc_slot(pool, &s, &r);
  if (rc != LLB_CONT_OK) return rc;

  s->cont.parent       = llb_ref_nil();
  s->cont.logical_pos  = initial_pos;
  s->cont.commit_epoch = ++pool->epoch_counter;
  s->cont.rng_counter  = 0ULL;
  s->cont.next_token   = initial_next_token;
  s->cont.flags        = LLB_CONT_FLAG_SEALED;
  s->premise_mask      = premise_mask;

  *out_root = r;
  return LLB_CONT_OK;
}

// Drop caller's ownership hold on ref; slot reclaims immediately when unpinned (bumping generation).
static inline int llb_cont_drop(LlbContinuationPool* pool, LlbRef ref) {
  LlbContinuationSlot* s = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, ref, &s);
  if (rc != LLB_CONT_OK) return rc;
  if (s->owner_alive == 0u) {
    pool->stale_ref_rejections++;
    return LLB_CONT_ERR_STALE_GEN;
  }
  if ((s->cont.flags & LLB_CONT_FLAG_WRITING) != 0u) return LLB_CONT_ERR_BUSY_WRITING;
  s->owner_alive = 0u;
  llb_cont_try_reclaim_idx(pool, ref.slot);
  return LLB_CONT_OK;
}

// ---- The 5-Operation Continuation Substrate (Astra Round 0 §1.1) ------------

// 1) FORK: Create an unsealed writable child referencing an immutable sealed parent.
static inline int llb_cont_fork(LlbContinuationPool* pool, LlbRef parent, LlbRef* child) {
  if (!pool || !child) return LLB_CONT_ERR_ARG;
  *child = llb_ref_nil();

  LlbContinuationSlot* ps = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, parent, &ps);
  if (rc != LLB_CONT_OK) return rc;
  if ((ps->cont.flags & LLB_CONT_FLAG_SEALED) == 0u) return LLB_CONT_ERR_NOT_SEALED;

  LlbContinuationSlot* cs = NULL;
  LlbRef cref = llb_ref_nil();
  rc = llb_cont_alloc_slot(pool, &cs, &cref);
  if (rc != LLB_CONT_OK) return rc;

  // Re-fetch ps after alloc_slot (slots array does not reallocate, so pointer remains valid).
  cs->cont        = ps->cont;
  cs->cont.parent = parent;
  cs->cont.flags &= ~(LLB_CONT_FLAG_SEALED | LLB_CONT_FLAG_WRITING | LLB_CONT_FLAG_ACTIVE);
  cs->premise_mask = ps->premise_mask;
  ps->child_pins++;

  pool->total_forks++;
  *child = cref;
  return LLB_CONT_OK;
}

// 2) RESERVE: Privately stage a bounded n-token extension without mutating public state.
static inline int llb_cont_reserve(LlbContinuationPool* pool, LlbRef child, uint32_t n,
                                   LlbWrite* w) {
  if (!pool || !w) return LLB_CONT_ERR_ARG;
  memset(w, 0, sizeof(*w));

  LlbContinuationSlot* cs = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, child, &cs);
  if (rc != LLB_CONT_OK) return rc;
  if ((cs->cont.flags & LLB_CONT_FLAG_SEALED) != 0u) return LLB_CONT_ERR_ALREADY_SEALED;
  if ((cs->cont.flags & LLB_CONT_FLAG_WRITING) != 0u) return LLB_CONT_ERR_BUSY_WRITING;
  if (cs->cont.logical_pos > UINT64_MAX - (uint64_t)n) return LLB_CONT_ERR_OVERFLOW;

  uint32_t ticket = pool->next_ticket++;
  if (ticket == 0u) ticket = pool->next_ticket++;

  cs->cont.flags  |= LLB_CONT_FLAG_WRITING;
  cs->write_ticket = ticket;

  w->pool                = pool;
  w->target              = child;
  w->base_pos            = cs->cont.logical_pos;
  w->reserved_tokens     = n;
  w->ticket              = ticket;
  w->active              = 1u;
  w->staged              = cs->cont;
  w->staged.flags       &= ~(LLB_CONT_FLAG_WRITING | LLB_CONT_FLAG_ACTIVE);
  w->staged_premise_mask = cs->premise_mask;
  return LLB_CONT_OK;
}

// 3) PUBLISH: Atomically commit `accepted` (<= reserved) tokens and seal the continuation.
static inline int llb_cont_publish(LlbContinuationPool* pool, LlbWrite* w, uint32_t accepted,
                                   LlbRef* out) {
  if (!pool || !w || !out) return LLB_CONT_ERR_ARG;
  if (!w->active || w->pool != pool || w->ticket == 0u) return LLB_CONT_ERR_BAD_WRITE;
  if (accepted > w->reserved_tokens) return LLB_CONT_ERR_OVERFLOW;

  LlbContinuationSlot* cs = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, w->target, &cs);
  if (rc != LLB_CONT_OK) return rc;
  if ((cs->cont.flags & LLB_CONT_FLAG_WRITING) == 0u || cs->write_ticket != w->ticket) {
    return LLB_CONT_ERR_BAD_WRITE;
  }

  LlbContinuation committed = w->staged;
  committed.parent          = cs->cont.parent; // Parent lineage is immutable after fork.
  committed.logical_pos     = w->base_pos + (uint64_t)accepted;
  committed.commit_epoch    = ++pool->epoch_counter;
  committed.flags          &= ~(LLB_CONT_FLAG_WRITING | LLB_CONT_FLAG_ACTIVE);
  committed.flags          |= LLB_CONT_FLAG_SEALED;

  cs->cont         = committed;
  cs->premise_mask = w->staged_premise_mask;
  cs->write_ticket = 0u;

  w->active = 0u;
  w->ticket = 0u;
  pool->total_publishes++;
  *out = w->target;
  return LLB_CONT_OK;
}

// 4) ABORT: Discard an uncommitted reservation cleanly with zero mutation to the continuation.
static inline int llb_cont_abort(LlbContinuationPool* pool, LlbWrite* w) {
  if (!pool || !w) return LLB_CONT_ERR_ARG;
  if (!w->active || w->pool != pool || w->ticket == 0u) return LLB_CONT_ERR_BAD_WRITE;

  LlbContinuationSlot* cs = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, w->target, &cs);
  if (rc != LLB_CONT_OK) return rc;
  if ((cs->cont.flags & LLB_CONT_FLAG_WRITING) == 0u || cs->write_ticket != w->ticket) {
    return LLB_CONT_ERR_BAD_WRITE;
  }

  cs->cont.flags  &= ~LLB_CONT_FLAG_WRITING;
  cs->write_ticket = 0u;

  w->active = 0u;
  w->ticket = 0u;
  pool->total_aborts++;
  return LLB_CONT_OK;
}

// 5) RESUME: Switch the pool's active authority to a verified, sealed continuation.
static inline int llb_cont_resume(LlbContinuationPool* pool, LlbRef sealed) {
  if (!pool) return LLB_CONT_ERR_ARG;
  LlbContinuationSlot* s = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, sealed, &s);
  if (rc != LLB_CONT_OK) return rc;
  if ((s->cont.flags & LLB_CONT_FLAG_SEALED) == 0u) return LLB_CONT_ERR_NOT_SEALED;
  if ((s->cont.flags & LLB_CONT_FLAG_WRITING) != 0u) return LLB_CONT_ERR_BUSY_WRITING;

  if (llb_ref_eq(pool->active, sealed)) {
    s->active_pin  = 1u;
    s->cont.flags |= LLB_CONT_FLAG_ACTIVE;
    pool->total_resumes++;
    return LLB_CONT_OK;
  }

  // Pin destination BEFORE unpinning & reclaiming `old_act` so resuming an ownerless DDB
  // ancestor kept alive solely by `old_act`'s parent lineage never reclaims `sealed`!
  LlbRef old_act = pool->active;
  s->active_pin  = 1u;
  s->cont.flags |= LLB_CONT_FLAG_ACTIVE;
  pool->active   = sealed;

  if (!llb_ref_is_nil(old_act) && old_act.slot < pool->capacity) {
    LlbContinuationSlot* old_s = &pool->slots[old_act.slot];
    if (old_s->in_use && old_s->generation == old_act.generation) {
      old_s->cont.flags &= ~LLB_CONT_FLAG_ACTIVE;
      if (old_s->active_pin > 0u) old_s->active_pin--;
      llb_cont_try_reclaim_idx(pool, old_act.slot);
    }
  }
  pool->total_resumes++;
  return LLB_CONT_OK;
}

// Exact 5-op signatures from Astra Round 0 §1.1 operating on the thread-bound pool (or w->pool):
static inline int llb_fork(LlbRef parent, LlbRef* child) {
  return llb_cont_fork(g_llb_bound_pool, parent, child);
}

static inline int llb_reserve(LlbRef child, uint32_t n, LlbWrite* w) {
  return llb_cont_reserve(g_llb_bound_pool, child, n, w);
}

static inline int llb_publish(LlbWrite* w, uint32_t accepted, LlbRef* out) {
  if (!w) return LLB_CONT_ERR_ARG;
  return llb_cont_publish(w->pool ? w->pool : g_llb_bound_pool, w, accepted, out);
}

static inline int llb_abort(LlbWrite* w) {
  if (!w) return LLB_CONT_ERR_ARG;
  return llb_cont_abort(w->pool ? w->pool : g_llb_bound_pool, w);
}

static inline int llb_resume(LlbRef sealed) {
  return llb_cont_resume(g_llb_bound_pool, sealed);
}

// ---- LIFO Compatibility Stack Wrappers (PUSH / POP / COMMIT) ----------------
#define LLB_CONT_MAX_LIFO_DEPTH 64u

typedef struct {
  LlbContinuationPool* pool;
  LlbRef               frames[LLB_CONT_MAX_LIFO_DEPTH];
  uint32_t             depth;
} LlbLifoStack;

static inline void llb_lifo_init(LlbLifoStack* st, LlbContinuationPool* pool) {
  if (!st) return;
  memset(st, 0, sizeof(*st));
  st->pool = pool;
}

// Advance the currently active sealed continuation by one committed step (fork -> reserve -> publish -> resume -> drop old).
static inline int llb_lifo_step(LlbLifoStack* st, uint32_t n_tokens, int32_t new_next_token,
                                LlbRef* out_new_active) {
  if (!st || !st->pool) return LLB_CONT_ERR_ARG;
  LlbContinuationPool* pool = st->pool;
  LlbRef prev = pool->active;
  if (llb_ref_is_nil(prev)) return LLB_CONT_ERR_BAD_REF;

  LlbRef draft = llb_ref_nil();
  int rc = llb_cont_fork(pool, prev, &draft);
  if (rc != LLB_CONT_OK) return rc;

  LlbWrite w;
  rc = llb_cont_reserve(pool, draft, n_tokens, &w);
  if (rc != LLB_CONT_OK) {
    (void)llb_cont_drop(pool, draft);
    return rc;
  }
  w.staged.next_token = new_next_token;

  LlbRef sealed = llb_ref_nil();
  rc = llb_cont_publish(pool, &w, n_tokens, &sealed);
  if (rc != LLB_CONT_OK) {
    (void)llb_cont_abort(pool, &w);
    (void)llb_cont_drop(pool, draft);
    return rc;
  }

  rc = llb_cont_resume(pool, sealed);
  if (rc != LLB_CONT_OK) return rc;

  // If prev is NOT pinned on the LIFO checkpoint stack, drop its transient owner hold and
  // re-parent `sealed` to `prev`'s parent so sequential non-pushed steps don't exhaust slots!
  LlbContinuationSlot* prev_s = NULL;
  LlbContinuationSlot* cur_s  = NULL;
  if (llb_cont_resolve_slot_mut(pool, prev, &prev_s) == LLB_CONT_OK &&
      llb_cont_resolve_slot_mut(pool, sealed, &cur_s) == LLB_CONT_OK &&
      prev_s->stack_pins == 0u) {
    LlbRef gp = prev_s->cont.parent;
    if (!llb_ref_is_nil(gp)) {
      LlbContinuationSlot* gps = NULL;
      if (llb_cont_resolve_slot_mut(pool, gp, &gps) == LLB_CONT_OK) {
        gps->child_pins++;
      }
    }
    cur_s->cont.parent = gp;
    if (prev_s->child_pins > 0u) prev_s->child_pins--;
    if (prev_s->owner_alive) {
      prev_s->owner_alive = 0u;
    }
    llb_cont_try_reclaim_idx(pool, prev.slot);
  }

  if (out_new_active) *out_new_active = sealed;
  return LLB_CONT_OK;
}

// PUSH: Pin the active sealed continuation on the LIFO stack and fork+resume a clean child frame.
static inline int llb_lifo_push(LlbLifoStack* st) {
  if (!st || !st->pool) return LLB_CONT_ERR_ARG;
  if (st->depth >= LLB_CONT_MAX_LIFO_DEPTH) return LLB_CONT_ERR_STACK_FULL;
  LlbContinuationPool* pool = st->pool;
  LlbRef saved = pool->active;

  LlbContinuationSlot* ss = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, saved, &ss);
  if (rc != LLB_CONT_OK) return rc;
  if ((ss->cont.flags & LLB_CONT_FLAG_SEALED) == 0u) return LLB_CONT_ERR_NOT_SEALED;

  LlbRef draft = llb_ref_nil();
  rc = llb_cont_fork(pool, saved, &draft);
  if (rc != LLB_CONT_OK) return rc;

  LlbWrite w;
  rc = llb_cont_reserve(pool, draft, 0u, &w);
  if (rc != LLB_CONT_OK) {
    (void)llb_cont_drop(pool, draft);
    return rc;
  }
  LlbRef child_sealed = llb_ref_nil();
  rc = llb_cont_publish(pool, &w, 0u, &child_sealed);
  if (rc != LLB_CONT_OK) {
    (void)llb_cont_drop(pool, draft);
    return rc;
  }

  ss->stack_pins++;
  st->frames[st->depth++] = saved;
  return llb_cont_resume(pool, child_sealed);
}

// POP: Discard the active child frame (reclaiming its slot & bumping generation) and resume saved checkpoint.
static inline int llb_lifo_pop(LlbLifoStack* st) {
  if (!st || !st->pool) return LLB_CONT_ERR_ARG;
  if (st->depth == 0u) return LLB_CONT_ERR_STACK_EMPTY;
  LlbContinuationPool* pool = st->pool;

  LlbRef saved = st->frames[st->depth - 1u];
  LlbContinuationSlot* ss = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, saved, &ss);
  if (rc != LLB_CONT_OK) return rc;

  LlbRef discarded = pool->active;
  rc = llb_cont_resume(pool, saved);
  if (rc != LLB_CONT_OK) return rc;

  st->depth--;
  if (ss->stack_pins > 0u) ss->stack_pins--;

  if (!llb_ref_eq(discarded, saved)) {
    LlbContinuationSlot* ds = NULL;
    if (llb_cont_resolve_slot_mut(pool, discarded, &ds) == LLB_CONT_OK && ds->owner_alive) {
      ds->owner_alive = 0u;
      llb_cont_try_reclaim_idx(pool, discarded.slot);
    }
  }
  return LLB_CONT_OK;
}

// COMMIT: Keep the active child continuation and retire the saved parent checkpoint frame.
static inline int llb_lifo_commit(LlbLifoStack* st) {
  if (!st || !st->pool) return LLB_CONT_ERR_ARG;
  if (st->depth == 0u) return LLB_CONT_ERR_STACK_EMPTY;
  LlbContinuationPool* pool = st->pool;

  LlbRef saved = st->frames[--st->depth];
  LlbContinuationSlot* ss = NULL;
  int rc = llb_cont_resolve_slot_mut(pool, saved, &ss);
  if (rc != LLB_CONT_OK) return rc;
  if (ss->stack_pins > 0u) ss->stack_pins--;

  // Re-parent active continuation around `saved` if `active.parent == saved`, then retire `saved`
  // when it is no longer pinned by another stack level.
  LlbContinuationSlot* as = NULL;
  if (llb_cont_resolve_slot_mut(pool, pool->active, &as) == LLB_CONT_OK &&
      llb_ref_eq(as->cont.parent, saved) && ss->stack_pins == 0u) {
    LlbRef gp = ss->cont.parent;
    if (!llb_ref_is_nil(gp)) {
      LlbContinuationSlot* gps = NULL;
      if (llb_cont_resolve_slot_mut(pool, gp, &gps) == LLB_CONT_OK) {
        gps->child_pins++;
      }
    }
    as->cont.parent = gp;
    if (ss->child_pins > 0u) ss->child_pins--;
  }

  if (ss->stack_pins == 0u && !llb_ref_eq(pool->active, saved) && ss->owner_alive) {
    ss->owner_alive = 0u;
    llb_cont_try_reclaim_idx(pool, saved.slot);
  }
  return LLB_CONT_OK;
}

#define LLB_CONT_PUSH(lifo_ptr)   llb_lifo_push((lifo_ptr))
#define LLB_CONT_POP(lifo_ptr)    llb_lifo_pop((lifo_ptr))
#define LLB_CONT_COMMIT(lifo_ptr) llb_lifo_commit((lifo_ptr))

// Short LIFO compatibility macros are opt-in via LLB_CONT_ENABLE_SHORT_MACROS so including
// host/llb_continuation.h never pollutes global C namespaces uninvited.
#ifdef LLB_CONT_ENABLE_SHORT_MACROS
#ifndef PUSH
#define PUSH(lifo_ptr)   LLB_CONT_PUSH((lifo_ptr))
#endif
#ifndef POP
#define POP(lifo_ptr)    LLB_CONT_POP((lifo_ptr))
#endif
#ifndef COMMIT
#define COMMIT(lifo_ptr) LLB_CONT_COMMIT((lifo_ptr))
#endif
#endif

// ============================================================================
// Strictly Separate Monotonic External Work Meter (Astra Round 0 §1.1)
// ============================================================================
// Rolling back or aborting a continuation NEVER refunds burned GPU tokens,
// tool executions, copied bytes, or wall-clock nanoseconds.
typedef struct {
  uint64_t gpu_prefill_tokens;
  uint64_t gpu_decode_tokens;
  uint64_t draft_tokens;
  uint64_t tool_calls;
  uint64_t wall_ns;
  uint64_t bytes_copied;
  uint64_t rollbacks_recorded;

  // Hard physical limits (0 => unlimited)
  uint64_t max_gpu_tokens;
  uint64_t max_tool_calls;
  uint64_t max_wall_ns;
} LlbWorkMeter;

static inline uint64_t llb_u64_add_sat(uint64_t a, uint64_t b) {
  return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

static inline void llb_work_meter_init(LlbWorkMeter* m, uint64_t max_gpu_tokens,
                                       uint64_t max_tool_calls, uint64_t max_wall_ns) {
  if (!m) return;
  memset(m, 0, sizeof(*m));
  m->max_gpu_tokens = max_gpu_tokens;
  m->max_tool_calls = max_tool_calls;
  m->max_wall_ns    = max_wall_ns;
}

static inline uint64_t llb_work_total_gpu_tokens(const LlbWorkMeter* m) {
  if (!m) return 0ULL;
  return llb_u64_add_sat(m->gpu_prefill_tokens, m->gpu_decode_tokens);
}

static inline int llb_work_can_afford_tokens(const LlbWorkMeter* m, uint64_t add_gpu_tokens) {
  if (!m) return 0;
  if (m->max_gpu_tokens == 0ULL) return 1;
  uint64_t cur = llb_work_total_gpu_tokens(m);
  return (add_gpu_tokens <= m->max_gpu_tokens && cur <= m->max_gpu_tokens - add_gpu_tokens) ? 1 : 0;
}

static inline int llb_work_charge_tokens(LlbWorkMeter* m, uint64_t prefill,
                                         uint64_t decode, uint64_t draft) {
  if (!m) return LLB_CONT_ERR_ARG;
  m->gpu_prefill_tokens = llb_u64_add_sat(m->gpu_prefill_tokens, prefill);
  m->gpu_decode_tokens  = llb_u64_add_sat(m->gpu_decode_tokens, decode);
  m->draft_tokens       = llb_u64_add_sat(m->draft_tokens, draft);
  if (m->max_gpu_tokens > 0ULL && llb_work_total_gpu_tokens(m) > m->max_gpu_tokens) {
    return LLB_CONT_ERR_BUDGET_EXCEEDED;
  }
  return LLB_CONT_OK;
}

static inline int llb_work_charge_tool(LlbWorkMeter* m, uint64_t tool_wall_ns) {
  if (!m) return LLB_CONT_ERR_ARG;
  m->tool_calls = llb_u64_add_sat(m->tool_calls, 1ULL);
  m->wall_ns    = llb_u64_add_sat(m->wall_ns, tool_wall_ns);
  if ((m->max_tool_calls > 0ULL && m->tool_calls > m->max_tool_calls) ||
      (m->max_wall_ns > 0ULL && m->wall_ns > m->max_wall_ns)) {
    return LLB_CONT_ERR_BUDGET_EXCEEDED;
  }
  return LLB_CONT_OK;
}

static inline int llb_work_charge_wall_ns(LlbWorkMeter* m, uint64_t delta_ns) {
  if (!m) return LLB_CONT_ERR_ARG;
  m->wall_ns = llb_u64_add_sat(m->wall_ns, delta_ns);
  if (m->max_wall_ns > 0ULL && m->wall_ns > m->max_wall_ns) {
    return LLB_CONT_ERR_BUDGET_EXCEEDED;
  }
  return LLB_CONT_OK;
}

static inline void llb_work_charge_copy_bytes(LlbWorkMeter* m, uint64_t bytes) {
  if (!m) return;
  m->bytes_copied = llb_u64_add_sat(m->bytes_copied, bytes);
}

static inline void llb_work_record_rollback(LlbWorkMeter* m) {
  if (!m) return;
  m->rollbacks_recorded = llb_u64_add_sat(m->rollbacks_recorded, 1ULL);
}

// ============================================================================
// 4-State Belnap / Radul-Sussman Propagator Evidence Lattice (CvRDT) & DDB
// ============================================================================
// Each claim c holds monotonic (support_set, refute_set) under join:
//   E1 |_| E2 = (S1 U S2, R1 U R2)
// mapping directly to Belnap's 4-valued truth lattice {UNKNOWN, SUPPORTED, REFUTED, CONFLICTED}.
//
// CRITICAL INVARIANT (Astra Round 0 §§2.3, 4.3):
//   LLB_EV_EXEC_ERROR (syntax/indentation/runtime crash/empty stdout) records execution telemetry
//   ONLY and NEVER enters `refute_set` or `support_set` for any answer claim.

typedef enum {
  LLB_BELNAP_UNKNOWN    = 0, // S = empty, R = empty
  LLB_BELNAP_SUPPORTED  = 1, // S != empty, R = empty
  LLB_BELNAP_REFUTED    = 2, // S = empty, R != empty
  LLB_BELNAP_CONFLICTED = 3  // S != empty, R != empty
} LlbBelnapState;

typedef enum {
  LLB_EV_CANDIDATE_SUPPORT = 1, // Model / symbolic candidate assertion (unverified)
  LLB_EV_VERIFIED_SUPPORT  = 2, // Sound independent verifier / executable certificate
  LLB_EV_MATH_REFUTATION   = 3, // Verified mathematical counterexample / assertion failure
  LLB_EV_EXEC_ERROR        = 4  // Tool/script syntax, indentation, timeout, or crash error
} LlbEvidenceKind;

typedef struct {
  uint64_t claim_id;       // Canonical candidate claim / answer identifier
  uint64_t witness_id;     // Source witness / branch / verifier identifier (0..63 mapped in bitset)
  uint64_t premise_mask;   // DDB active assumption bitmask required by this derivation
  uint64_t world_id;       // Coupled workspace version tag
  LlbRef   produced_at;    // Continuation reference where produced
  uint32_t kind;           // LlbEvidenceKind
  uint32_t weight_q16;     // Fixed-point confidence/weight (default 65536 = 1.0 if 0 passed)
} LlbEvidenceEvent;

typedef struct {
  uint64_t       claim_id;
  uint64_t       support_set;             // Bitset of active supporting witnesses (0 <= witness_id < 64)
  uint64_t       verified_support_set;    // Subset of witnesses supplying LLB_EV_VERIFIED_SUPPORT
  uint64_t       refute_set;              // Bitset of active LLB_EV_MATH_REFUTATION witnesses ONLY
  uint64_t       exec_error_set;          // Bitset of LLB_EV_EXEC_ERROR witnesses (zero refutation!)
  uint64_t       active_premise_union;    // Union of premise_masks across active support atoms
  uint64_t       total_support_weight;    // Sum of weight_q16 over active support atoms
  uint64_t       verified_support_weight; // Sum of weight_q16 over active verified support atoms
  uint32_t       support_count;           // Cumulative active supporting atom count
  uint32_t       verified_support_count;  // Cumulative active verified-support atom count
  uint32_t       refute_count;            // Cumulative active math-refutation atom count
  uint32_t       exec_error_count;        // Cumulative execution/syntax error atom count
  uint32_t       invalidated_count;       // Atoms deactivated by DDB Nogoods
  LlbBelnapState state;
} LlbClaimCell;

#define LLB_EV_MAX_ATOMS     256u
#define LLB_EV_MAX_CLAIMS     64u
#define LLB_EV_MAX_NOGOODS    64u
#define LLB_EV_MAX_WITNESSES  64u

// Canonical normal-form bounded state-based CvRDT:
//   - atoms[] is kept strictly sorted & deduplicated under llb_ev_atom_cmp.
//   - nogoods[] is kept in minimal sorted antichain normal form under subset inclusion.
//   - claims[] is deterministically projected from (atoms, nogoods), sorted by claim_id,
//     with all trailing entries zeroed.
// Convergence contract:
//   - Every successful representable join implements (A1 U A2, Min_subset(G1 U G2)), so any
//     permutation of event arrivals or merge trees whose intermediate states fit within
//     (LLB_EV_MAX_ATOMS, LLB_EV_MAX_CLAIMS, LLB_EV_MAX_NOGOODS) produces 100% bit-identical memory.
//   - If an intermediate pairwise join would exceed LLB_EV_MAX_NOGOODS before a later store's
//     subsuming premise collapses the antichain, pairwise llb_ev_merge fails closed with
//     LLB_CONT_ERR_CAPACITY (leaving dst untouched); callers reconcile multi-peer batches via
//     llb_ev_merge_batch(), which minimizes the full N-way antichain before capacity gating.
typedef struct {
  LlbEvidenceEvent atoms[LLB_EV_MAX_ATOMS];
  uint32_t         n_atoms;

  uint64_t         nogoods[LLB_EV_MAX_NOGOODS];
  uint32_t         n_nogoods;

  LlbClaimCell     claims[LLB_EV_MAX_CLAIMS];
  uint32_t         n_claims;
} LlbEvidenceStore;

static inline void llb_ev_store_init(LlbEvidenceStore* st) {
  if (!st) return;
  memset(st, 0, sizeof(*st));
}

static inline LlbBelnapState llb_belnap_join(LlbBelnapState a, LlbBelnapState b) {
  return (LlbBelnapState)(((uint32_t)a | (uint32_t)b) & 3u);
}

static inline const char* llb_belnap_name(LlbBelnapState s) {
  switch (s) {
    case LLB_BELNAP_UNKNOWN:    return "UNKNOWN";
    case LLB_BELNAP_SUPPORTED:  return "SUPPORTED";
    case LLB_BELNAP_REFUTED:    return "REFUTED";
    case LLB_BELNAP_CONFLICTED: return "CONFLICTED";
    default:                    return "INVALID";
  }
}

static inline int llb_ev_kind_valid(uint32_t kind) {
  return kind >= (uint32_t)LLB_EV_CANDIDATE_SUPPORT && kind <= (uint32_t)LLB_EV_EXEC_ERROR;
}

static inline int llb_ev_witness_valid(uint64_t witness_id) {
  return witness_id < (uint64_t)LLB_EV_MAX_WITNESSES;
}

static inline int llb_ev_atom_cmp(const LlbEvidenceEvent* a, const LlbEvidenceEvent* b) {
  if (a->claim_id != b->claim_id) return (a->claim_id < b->claim_id) ? -1 : 1;
  if (a->kind != b->kind) return (a->kind < b->kind) ? -1 : 1;
  if (a->witness_id != b->witness_id) return (a->witness_id < b->witness_id) ? -1 : 1;
  if (a->premise_mask != b->premise_mask) return (a->premise_mask < b->premise_mask) ? -1 : 1;
  if (a->world_id != b->world_id) return (a->world_id < b->world_id) ? -1 : 1;
  if (a->produced_at.slot != b->produced_at.slot) {
    return (a->produced_at.slot < b->produced_at.slot) ? -1 : 1;
  }
  if (a->produced_at.generation != b->produced_at.generation) {
    return (a->produced_at.generation < b->produced_at.generation) ? -1 : 1;
  }
  if (a->weight_q16 != b->weight_q16) return (a->weight_q16 < b->weight_q16) ? -1 : 1;
  return 0;
}

// Returns 1 iff `premise_mask` contains NO recorded DDB nogood subset (`(premise_mask & g) == g`).
static inline int llb_ev_premises_valid(const LlbEvidenceStore* st, uint64_t premise_mask) {
  if (!st) return 0;
  for (uint32_t i = 0u; i < st->n_nogoods; i++) {
    uint64_t g = st->nogoods[i];
    if (g != 0ULL && (premise_mask & g) == g) return 0;
  }
  return 1;
}

// Deterministic canonical projection from (atoms, nogoods) -> claims[].
static inline int llb_ev_recompute_claims(LlbEvidenceStore* st) {
  if (!st) return LLB_CONT_ERR_ARG;
  memset(st->claims, 0, sizeof(st->claims));
  st->n_claims = 0u;

  for (uint32_t i = 0u; i < st->n_atoms; i++) {
    const LlbEvidenceEvent* ev = &st->atoms[i];
    LlbClaimCell* cell = NULL;
    if (st->n_claims > 0u && st->claims[st->n_claims - 1u].claim_id == ev->claim_id) {
      cell = &st->claims[st->n_claims - 1u];
    } else {
      if (st->n_claims >= LLB_EV_MAX_CLAIMS) return LLB_CONT_ERR_CAPACITY;
      cell = &st->claims[st->n_claims++];
      cell->claim_id = ev->claim_id;
      cell->state    = LLB_BELNAP_UNKNOWN;
    }

    if (!llb_ev_witness_valid(ev->witness_id)) return LLB_CONT_ERR_ARG;
    uint64_t wbit = (1ULL << (unsigned)ev->witness_id);
    uint64_t wt   = (uint64_t)(ev->weight_q16 ? ev->weight_q16 : 65536u);

    if (!llb_ev_premises_valid(st, ev->premise_mask)) {
      cell->invalidated_count++;
      continue;
    }

    switch ((LlbEvidenceKind)ev->kind) {
      case LLB_EV_CANDIDATE_SUPPORT:
        cell->support_set          |= wbit;
        cell->support_count++;
        cell->total_support_weight += wt;
        cell->active_premise_union |= ev->premise_mask;
        break;
      case LLB_EV_VERIFIED_SUPPORT:
        cell->support_set             |= wbit;
        cell->verified_support_set    |= wbit;
        cell->support_count++;
        cell->verified_support_count++;
        cell->total_support_weight    += wt;
        cell->verified_support_weight += wt;
        cell->active_premise_union    |= ev->premise_mask;
        break;
      case LLB_EV_MATH_REFUTATION:
        cell->refute_set |= wbit;
        cell->refute_count++;
        break;
      case LLB_EV_EXEC_ERROR:
        // Strictly isolated: NEVER touches support_set or refute_set!
        cell->exec_error_set |= wbit;
        cell->exec_error_count++;
        break;
    }
  }

  for (uint32_t c = 0u; c < st->n_claims; c++) {
    LlbClaimCell* cell = &st->claims[c];
    uint32_t has_sup = (cell->support_count > 0u) ? 1u : 0u;
    uint32_t has_ref = (cell->refute_count > 0u) ? 2u : 0u;
    cell->state = (LlbBelnapState)(has_sup | has_ref);
  }
  return LLB_CONT_OK;
}

static inline uint32_t llb_ev_popcount64(uint64_t x) {
  uint32_t c = 0u;
  while (x != 0ULL) {
    x &= (x - 1ULL);
    c++;
  }
  return c;
}

static inline void llb_ev_normalize_atom(const LlbEvidenceEvent* raw_ev, LlbEvidenceEvent* out) {
  memset(out, 0, sizeof(*out));
  out->claim_id     = raw_ev->claim_id;
  out->witness_id   = raw_ev->witness_id;
  out->premise_mask = raw_ev->premise_mask;
  out->world_id     = raw_ev->world_id;
  out->produced_at  = raw_ev->produced_at;
  out->kind         = raw_ev->kind;
  out->weight_q16   = raw_ev->weight_q16 ? raw_ev->weight_q16 : 65536u;
}

// Atomic staged canonicalizer for (atoms1 U atoms2, min_antichain(nogoods1 U nogoods2)).
// Guarantees:
//   1. Minimal nogood antichain is computed over the COMPLETE union BEFORE enforcing
//      LLB_EV_MAX_NOGOODS -> `merge(A, B)` and `merge(B, A)` are 100% commutative at capacity!
//   2. Distinct claim count and atom capacity are validated BEFORE mutating `dst` -> a rejected
//      ingest/nogood/merge leaves `dst` 100% byte-for-byte unchanged!
static inline int llb_ev_commit_canonical_union(
    LlbEvidenceStore* dst,
    const LlbEvidenceEvent* a1, uint32_t n1,
    const LlbEvidenceEvent* a2, uint32_t n2,
    const uint64_t* ng1, uint32_t m1,
    const uint64_t* ng2, uint32_t m2) {
  if (!dst) return LLB_CONT_ERR_ARG;

  size_t max_ng  = (size_t)m1 + (size_t)m2;
  size_t max_atm = (size_t)n1 + (size_t)n2;

  uint64_t* raw_ng = (max_ng > 0u) ? (uint64_t*)malloc(max_ng * sizeof(uint64_t)) : NULL;
  if (max_ng > 0u && !raw_ng) return LLB_CONT_ERR_OOM;

  size_t k_ng = 0u;
  for (uint32_t i = 0u; i < m1; i++) {
    if (ng1[i] == 0ULL) { free(raw_ng); return LLB_CONT_ERR_ARG; }
    raw_ng[k_ng++] = ng1[i];
  }
  for (uint32_t i = 0u; i < m2; i++) {
    if (ng2[i] == 0ULL) { free(raw_ng); return LLB_CONT_ERR_ARG; }
    raw_ng[k_ng++] = ng2[i];
  }

  // Sort nogoods ascending by uint64_t value (ensures any strict subset `h` precedes superset `g`)
  for (size_t i = 1u; i < k_ng; i++) {
    uint64_t key = raw_ng[i];
    size_t j = i;
    while (j > 0u && raw_ng[j - 1u] > key) {
      raw_ng[j] = raw_ng[j - 1u];
      j--;
    }
    raw_ng[j] = key;
  }

  // Reduce to unique minimal sorted antichain under subset inclusion
  size_t n_min_ng = 0u;
  for (size_t i = 0u; i < k_ng; i++) {
    uint64_t cand = raw_ng[i];
    int subsumed = 0;
    for (size_t j = 0u; j < n_min_ng; j++) {
      uint64_t h = raw_ng[j];
      if ((cand & h) == h) {
        subsumed = 1;
        break;
      }
    }
    if (!subsumed) {
      raw_ng[n_min_ng++] = cand;
    }
  }
  if (n_min_ng > (size_t)LLB_EV_MAX_NOGOODS) {
    free(raw_ng);
    return LLB_CONT_ERR_CAPACITY;
  }

  // Normalize, sort, and deduplicate combined atoms
  LlbEvidenceEvent* raw_atm = (max_atm > 0u)
      ? (LlbEvidenceEvent*)malloc(max_atm * sizeof(LlbEvidenceEvent))
      : NULL;
  if (max_atm > 0u && !raw_atm) {
    free(raw_ng);
    return LLB_CONT_ERR_OOM;
  }

  size_t k_atm = 0u;
  for (uint32_t i = 0u; i < n1; i++) {
    if (!llb_ev_kind_valid(a1[i].kind) || !llb_ev_witness_valid(a1[i].witness_id)) {
      free(raw_ng); free(raw_atm); return LLB_CONT_ERR_ARG;
    }
    llb_ev_normalize_atom(&a1[i], &raw_atm[k_atm++]);
  }
  for (uint32_t i = 0u; i < n2; i++) {
    if (!llb_ev_kind_valid(a2[i].kind) || !llb_ev_witness_valid(a2[i].witness_id)) {
      free(raw_ng); free(raw_atm); return LLB_CONT_ERR_ARG;
    }
    llb_ev_normalize_atom(&a2[i], &raw_atm[k_atm++]);
  }

  for (size_t i = 1u; i < k_atm; i++) {
    LlbEvidenceEvent key = raw_atm[i];
    size_t j = i;
    while (j > 0u && llb_ev_atom_cmp(&raw_atm[j - 1u], &key) > 0) {
      raw_atm[j] = raw_atm[j - 1u];
      j--;
    }
    raw_atm[j] = key;
  }

  size_t n_dedup_atm = 0u;
  for (size_t i = 0u; i < k_atm; i++) {
    if (n_dedup_atm == 0u || llb_ev_atom_cmp(&raw_atm[n_dedup_atm - 1u], &raw_atm[i]) != 0) {
      raw_atm[n_dedup_atm++] = raw_atm[i];
    }
  }
  if (n_dedup_atm > (size_t)LLB_EV_MAX_ATOMS) {
    free(raw_ng);
    free(raw_atm);
    return LLB_CONT_ERR_CAPACITY;
  }

  // Count distinct claims across sorted `raw_atm` BEFORE allocating/committing
  size_t n_distinct_claims = 0u;
  for (size_t i = 0u; i < n_dedup_atm; i++) {
    if (i == 0u || raw_atm[i].claim_id != raw_atm[i - 1u].claim_id) {
      n_distinct_claims++;
    }
  }
  if (n_distinct_claims > (size_t)LLB_EV_MAX_CLAIMS) {
    free(raw_ng);
    free(raw_atm);
    return LLB_CONT_ERR_CAPACITY;
  }

  LlbEvidenceStore* staged = (LlbEvidenceStore*)calloc(1u, sizeof(LlbEvidenceStore));
  if (!staged) {
    free(raw_ng);
    free(raw_atm);
    return LLB_CONT_ERR_OOM;
  }
  if (n_min_ng > 0u) {
    memcpy(staged->nogoods, raw_ng, n_min_ng * sizeof(uint64_t));
  }
  staged->n_nogoods = (uint32_t)n_min_ng;

  if (n_dedup_atm > 0u) {
    memcpy(staged->atoms, raw_atm, n_dedup_atm * sizeof(LlbEvidenceEvent));
  }
  staged->n_atoms = (uint32_t)n_dedup_atm;

  free(raw_ng);
  free(raw_atm);

  int rc = llb_ev_recompute_claims(staged);
  if (rc == LLB_CONT_OK) {
    *dst = *staged;
  }
  free(staged);
  return rc;
}

// Ingest one evidence event into the Belnap/Propagator CvRDT (atomic: untouched on error/capacity).
static inline int llb_ev_ingest(LlbEvidenceStore* st, const LlbEvidenceEvent* ev) {
  if (!st || !ev) return LLB_CONT_ERR_ARG;
  return llb_ev_commit_canonical_union(st, st->atoms, st->n_atoms, ev, 1u,
                                       st->nogoods, st->n_nogoods, NULL, 0u);
}

// Record a DDB Nogood premise conjunction (`premise_mask != 0`), invalidating dependent claims
// while preserving independent sibling claims (atomic: untouched on error/capacity)!
static inline int llb_ev_record_nogood(LlbEvidenceStore* st, uint64_t premise_mask) {
  if (!st || premise_mask == 0ULL) return LLB_CONT_ERR_ARG;
  return llb_ev_commit_canonical_union(st, st->atoms, st->n_atoms, NULL, 0u,
                                       st->nogoods, st->n_nogoods, &premise_mask, 1u);
}

// Bounded State-based CvRDT Join (`dst = dst |_| src`): commutative, idempotent, associative
// across all representable intermediate states, and strictly atomic at capacity (rejected joins
// leave `dst` 100% unmodified). For N-way reconciliation where pairwise intermediates could
// temporarily exceed LLB_EV_MAX_NOGOODS before antichain subsumption, use llb_ev_merge_batch().
static inline int llb_ev_merge(LlbEvidenceStore* dst, const LlbEvidenceStore* src) {
  if (!dst || !src) return LLB_CONT_ERR_ARG;
  if (dst == src) return LLB_CONT_OK;
  return llb_ev_commit_canonical_union(dst,
                                       dst->atoms,   dst->n_atoms,
                                       src->atoms,   src->n_atoms,
                                       dst->nogoods, dst->n_nogoods,
                                       src->nogoods, src->n_nogoods);
}

// N-way batch canonical CvRDT Join (`dst = |_|_{k=0..n_srcs-1} srcs[k]`):
// Stages and minimizes the complete N-store union before enforcing capacity bounds, eliminating
// intermediate pairwise nogood capacity failures prior to subsumption (100% permutation-invariant).
static inline int llb_ev_merge_batch(LlbEvidenceStore* dst,
                                     const LlbEvidenceStore* const* srcs,
                                     uint32_t n_srcs) {
  if (!dst || (n_srcs > 0u && !srcs)) return LLB_CONT_ERR_ARG;
  size_t tot_atm = 0u;
  size_t tot_ng  = 0u;
  for (uint32_t s = 0u; s < n_srcs; s++) {
    if (!srcs[s]) return LLB_CONT_ERR_ARG;
    tot_atm += (size_t)srcs[s]->n_atoms;
    tot_ng  += (size_t)srcs[s]->n_nogoods;
  }
  LlbEvidenceEvent* all_atm = (tot_atm > 0u)
      ? (LlbEvidenceEvent*)malloc(tot_atm * sizeof(LlbEvidenceEvent))
      : NULL;
  if (tot_atm > 0u && !all_atm) return LLB_CONT_ERR_OOM;
  uint64_t* all_ng = (tot_ng > 0u)
      ? (uint64_t*)malloc(tot_ng * sizeof(uint64_t))
      : NULL;
  if (tot_ng > 0u && !all_ng) {
    free(all_atm);
    return LLB_CONT_ERR_OOM;
  }
  size_t ka = 0u, kg = 0u;
  for (uint32_t s = 0u; s < n_srcs; s++) {
    if (srcs[s]->n_atoms > 0u) {
      memcpy(all_atm + ka, srcs[s]->atoms, (size_t)srcs[s]->n_atoms * sizeof(LlbEvidenceEvent));
      ka += (size_t)srcs[s]->n_atoms;
    }
    if (srcs[s]->n_nogoods > 0u) {
      memcpy(all_ng + kg, srcs[s]->nogoods, (size_t)srcs[s]->n_nogoods * sizeof(uint64_t));
      kg += (size_t)srcs[s]->n_nogoods;
    }
  }
  int rc = llb_ev_commit_canonical_union(dst, all_atm, (uint32_t)ka, NULL, 0u,
                                         all_ng, (uint32_t)kg, NULL, 0u);
  free(all_atm);
  free(all_ng);
  return rc;
}

static inline const LlbClaimCell* llb_ev_find_claim(const LlbEvidenceStore* st, uint64_t claim_id) {
  if (!st) return NULL;
  uint32_t lo = 0u, hi = st->n_claims;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2u;
    if (st->claims[mid].claim_id == claim_id) return &st->claims[mid];
    if (st->claims[mid].claim_id < claim_id) lo = mid + 1u;
    else                                     hi = mid;
  }
  return NULL;
}

static inline LlbBelnapState llb_ev_claim_state(const LlbEvidenceStore* st, uint64_t claim_id) {
  const LlbClaimCell* c = llb_ev_find_claim(st, claim_id);
  return c ? c->state : LLB_BELNAP_UNKNOWN;
}

// Partial-order strength comparison between two claims (> 0 iff `a` is STRICTLY stronger than `b`):
//   1. Unconflicted SUPPORTED dominates CONFLICTED, UNKNOWN, and REFUTED.
//   2. Within SUPPORTED, VERIFIED_SUPPORT (>=1 distinct verified witnesses) strictly dominates unverified assertions.
//   3. Within the same verification tier, distinct witness count (`popcount(verified_support_set)` /
//      `popcount(support_set)`) takes precedence over cumulative atom weight/count so repeated
//      correlated emissions from the same witness (Astra Round 0 §4.4, Round 1A §1.4) cannot
//      outrank independent multi-witness agreement!
static inline int llb_ev_cell_strictly_stronger(const LlbClaimCell* a, const LlbClaimCell* b) {
  if (!a || a->state != LLB_BELNAP_SUPPORTED) return 0;
  if (!b || b->state != LLB_BELNAP_SUPPORTED) return 1;

  uint32_t a_ver_wit = llb_ev_popcount64(a->verified_support_set);
  uint32_t b_ver_wit = llb_ev_popcount64(b->verified_support_set);
  int a_has_ver = (a_ver_wit > 0u) ? 1 : 0;
  int b_has_ver = (b_ver_wit > 0u) ? 1 : 0;
  if (a_has_ver != b_has_ver) return a_has_ver > b_has_ver;

  if (a_ver_wit != b_ver_wit) return a_ver_wit > b_ver_wit;

  uint32_t a_sup_wit = llb_ev_popcount64(a->support_set);
  uint32_t b_sup_wit = llb_ev_popcount64(b->support_set);
  if (a_sup_wit != b_sup_wit) return a_sup_wit > b_sup_wit;

  if (a->verified_support_weight != b->verified_support_weight) {
    return a->verified_support_weight > b->verified_support_weight;
  }
  if (a->total_support_weight != b->total_support_weight) {
    return a->total_support_weight > b->total_support_weight;
  }
  if (a->support_count != b->support_count) {
    return a->support_count > b->support_count;
  }
  return 0;
}

// Incumbent-preserving winner selection (Astra Round 0 §§2.5, 4.4):
//   - If `has_incumbent != 0` and incumbent is currently SUPPORTED, a challenger replaces the
//     incumbent ONLY when strictly stronger under `llb_ev_cell_strictly_stronger`.
//   - Among non-incumbent ties, breaks deterministically by lowest canonical `claim_id`
//     (guaranteeing 100% permutation-invariance).
//   - Returns 1 if an admissible SUPPORTED winner exists (writing `*out_claim_id`), else 0.
static inline int llb_ev_select_winner(const LlbEvidenceStore* st, uint64_t incumbent_claim_id,
                                       int has_incumbent, uint64_t* out_claim_id) {
  if (!st || !out_claim_id) return 0;
  const LlbClaimCell* best = NULL;
  if (has_incumbent) {
    const LlbClaimCell* inc = llb_ev_find_claim(st, incumbent_claim_id);
    if (inc && inc->state == LLB_BELNAP_SUPPORTED) {
      best = inc;
    }
  }

  for (uint32_t i = 0u; i < st->n_claims; i++) {
    const LlbClaimCell* cand = &st->claims[i];
    if (cand->state != LLB_BELNAP_SUPPORTED) continue;
    if (!best) {
      best = cand;
    } else if (cand->claim_id != best->claim_id && llb_ev_cell_strictly_stronger(cand, best)) {
      best = cand;
    }
  }

  if (!best) return 0;
  *out_claim_id = best->claim_id;
  return 1;
}

// Premise-tagged DDB valid-ancestor search (Astra Round 0 §4.3):
// Walks `start -> parent -> ...` and returns the deepest/latest sealed continuation whose
// `premise_mask` contains zero recorded Nogoods.
static inline int llb_ev_find_valid_ancestor(const LlbContinuationPool* pool,
                                             const LlbEvidenceStore* st,
                                             LlbRef start, LlbRef* out_valid_ancestor) {
  if (!pool || !st || !out_valid_ancestor) return LLB_CONT_ERR_ARG;
  *out_valid_ancestor = llb_ref_nil();

  LlbRef cur = start;
  uint32_t hops = 0u;
  while (!llb_ref_is_nil(cur) && hops <= pool->capacity) {
    const LlbContinuationSlot* s = NULL;
    int rc = llb_cont_resolve_slot_const(pool, cur, &s);
    if (rc != LLB_CONT_OK) return rc;

    if ((s->cont.flags & LLB_CONT_FLAG_SEALED) != 0u &&
        llb_ev_premises_valid(st, s->premise_mask)) {
      *out_valid_ancestor = cur;
      return LLB_CONT_OK;
    }
    cur = s->cont.parent;
    hops++;
  }
  return LLB_CONT_ERR_NO_ANCESTOR;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_CONTINUATION_H
