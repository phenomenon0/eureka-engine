// host/llb_minsky_reg.h — Minsky Register VM & Qwen4 Hybrid Stack-Frame Snapshot Engine (Direction 1)
//
// Standalone C11 header:
//   - Compiles with ZERO CUDA headers on CPU (LlbMinskyVM, LIFO frame metadata, spill-on-pop token arena).
//   - When included from host/llb_qwen4.h (#ifdef LLB_QWEN4_H), exposes Q4MinskyStack for O(1) LIFO KV
//     truncation + exact GDN/PLE/partial-QSA-indexer snapshot & restore in VRAM or pinned host RAM.
#ifndef LLB_MINSKY_REG_H
#define LLB_MINSKY_REG_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Constants & Status Codes -----------------------------------------------
#define LLB_MINSKY_NUM_REGS       32
#define LLB_MINSKY_MAX_FRAMES     64
#define LLB_MINSKY_SPILL_INIT_CAP 64

typedef enum {
  LLB_MR_OK              =  0,
  LLB_MR_ERR_ARG         = -1,
  LLB_MR_ERR_BAD_REG     = -2,
  LLB_MR_ERR_OVERFLOW    = -3,
  LLB_MR_ERR_STACK_FULL  = -4,
  LLB_MR_ERR_STACK_EMPTY = -5,
  LLB_MR_ERR_BAD_HANDLE  = -6,
  LLB_MR_ERR_OOM         = -7,
  LLB_MR_ERR_CUDA        = -8
} LlbMinskyStatus;

// ---- Spill-on-Pop Token Arena Entry -----------------------------------------
typedef struct {
  int64_t  handle;     // 1-based monotonic handle (> 0)
  int32_t  saved_pos;  // parent sequence position at frame push
  uint32_t offset;     // starting index in LlbMinskyVM::spill_tokens
  uint32_t length;     // number of int32_t tokens stored
  uint32_t tag;        // caller-assigned frame tag
} LlbMinskySpillEntry;

// ---- Bounded LIFO Call-Stack Frame Metadata ---------------------------------
typedef struct {
  int32_t  saved_pos;
  int32_t  saved_mtp_pos;
  uint32_t frame_id;
  uint32_t tag;
  uint32_t callee_save_mask;                 // bit r => restore R[r] on pop
  int64_t  saved_regs[LLB_MINSKY_NUM_REGS];  // register snapshot taken on push
} LlbMinskyFrameMeta;

// ---- Standalone C11 Minsky Register Machine VM ------------------------------
typedef struct {
  int64_t R[LLB_MINSKY_NUM_REGS];

  LlbMinskyFrameMeta frames[LLB_MINSKY_MAX_FRAMES];
  int                sp;
  uint32_t           next_frame_id;

  int32_t*             spill_tokens;
  size_t               spill_tok_len;
  size_t               spill_tok_cap;
  LlbMinskySpillEntry* spill_entries;
  size_t               spill_entry_len;
  size_t               spill_entry_cap;
  int64_t              next_handle;

  uint64_t ops_executed;
  uint64_t total_pushes;
  uint64_t total_pops;
  uint64_t total_spilled_tokens;
} LlbMinskyVM;

// ---- Safe Signed int64 Arithmetic Helpers (Zero C11 UB) ---------------------
static inline int llb_minsky_add64_checked(int64_t a, int64_t b, int64_t* out) {
  if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) {
    return LLB_MR_ERR_OVERFLOW;
  }
  *out = a + b;
  return LLB_MR_OK;
}

static inline int llb_minsky_sub64_checked(int64_t a, int64_t b, int64_t* out) {
  if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) {
    return LLB_MR_ERR_OVERFLOW;
  }
  *out = a - b;
  return LLB_MR_OK;
}

// ---- Lifecycle --------------------------------------------------------------
static inline void llb_minsky_vm_init(LlbMinskyVM* vm) {
  if (!vm) return;
  memset(vm, 0, sizeof(*vm));
  vm->next_frame_id = 1u;
  vm->next_handle   = 1;
}

static inline void llb_minsky_vm_free(LlbMinskyVM* vm) {
  if (!vm) return;
  free(vm->spill_tokens);
  free(vm->spill_entries);
  memset(vm, 0, sizeof(*vm));
}

static inline void llb_minsky_vm_reset(LlbMinskyVM* vm) {
  if (!vm) return;
  memset(vm->R, 0, sizeof(vm->R));
  memset(vm->frames, 0, sizeof(vm->frames));
  vm->sp                   = 0;
  vm->next_frame_id        = 1u;
  vm->spill_tok_len        = 0;
  vm->spill_entry_len      = 0;
  vm->next_handle          = 1;
  vm->ops_executed         = 0;
  vm->total_pushes         = 0;
  vm->total_pops           = 0;
  vm->total_spilled_tokens = 0;
}

// ---- Register Instructions (SET, INC, DECJZ, ADD, SUB, CMP) -----------------
static inline int llb_minsky_reg_valid(int reg) {
  return reg >= 0 && reg < LLB_MINSKY_NUM_REGS;
}

static inline int llb_minsky_set(LlbMinskyVM* vm, int reg, int64_t val) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg)) return LLB_MR_ERR_BAD_REG;
  vm->R[reg] = val;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_get(const LlbMinskyVM* vm, int reg, int64_t* out_val) {
  if (!vm || !out_val) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg)) return LLB_MR_ERR_BAD_REG;
  *out_val = vm->R[reg];
  return LLB_MR_OK;
}

static inline int llb_minsky_inc(LlbMinskyVM* vm, int reg) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg)) return LLB_MR_ERR_BAD_REG;
  int64_t next = 0;
  if (llb_minsky_add64_checked(vm->R[reg], 1, &next) != LLB_MR_OK) {
    return LLB_MR_ERR_OVERFLOW;
  }
  vm->R[reg] = next;
  vm->ops_executed++;
  return LLB_MR_OK;
}

// Minsky DECJZ: if R[reg] > 0, decrement R[reg] and set *out_is_zero = 0 (non-zero branch);
// otherwise leave R[reg] unchanged and set *out_is_zero = 1 (zero branch).
static inline int llb_minsky_decjz(LlbMinskyVM* vm, int reg, int* out_is_zero) {
  if (!vm || !out_is_zero) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg)) return LLB_MR_ERR_BAD_REG;
  if (vm->R[reg] > 0) {
    vm->R[reg]--;
    *out_is_zero = 0;
  } else {
    *out_is_zero = 1;
  }
  vm->ops_executed++;
  return LLB_MR_OK;
}

// Convenience DECJZ wrapper: returns 0 (decremented), 1 (zero branch), or < 0 on error.
static inline int llb_minsky_decjz_branch(LlbMinskyVM* vm, int reg) {
  int is_zero = 0;
  int rc = llb_minsky_decjz(vm, reg, &is_zero);
  return (rc == LLB_MR_OK) ? is_zero : rc;
}

static inline int llb_minsky_add(LlbMinskyVM* vm, int dst, int src) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(dst) || !llb_minsky_reg_valid(src)) return LLB_MR_ERR_BAD_REG;
  int64_t next = 0;
  if (llb_minsky_add64_checked(vm->R[dst], vm->R[src], &next) != LLB_MR_OK) {
    return LLB_MR_ERR_OVERFLOW;
  }
  vm->R[dst] = next;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_add_imm(LlbMinskyVM* vm, int dst, int64_t imm) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(dst)) return LLB_MR_ERR_BAD_REG;
  int64_t next = 0;
  if (llb_minsky_add64_checked(vm->R[dst], imm, &next) != LLB_MR_OK) {
    return LLB_MR_ERR_OVERFLOW;
  }
  vm->R[dst] = next;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_sub(LlbMinskyVM* vm, int dst, int src) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(dst) || !llb_minsky_reg_valid(src)) return LLB_MR_ERR_BAD_REG;
  int64_t next = 0;
  if (llb_minsky_sub64_checked(vm->R[dst], vm->R[src], &next) != LLB_MR_OK) {
    return LLB_MR_ERR_OVERFLOW;
  }
  vm->R[dst] = next;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_sub_imm(LlbMinskyVM* vm, int dst, int64_t imm) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(dst)) return LLB_MR_ERR_BAD_REG;
  int64_t next = 0;
  if (llb_minsky_sub64_checked(vm->R[dst], imm, &next) != LLB_MR_OK) {
    return LLB_MR_ERR_OVERFLOW;
  }
  vm->R[dst] = next;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_cmp(LlbMinskyVM* vm, int reg_a, int reg_b, int* out_cmp) {
  if (!vm || !out_cmp) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg_a) || !llb_minsky_reg_valid(reg_b)) return LLB_MR_ERR_BAD_REG;
  int64_t a = vm->R[reg_a], b = vm->R[reg_b];
  *out_cmp = (a < b) ? -1 : (a > b ? 1 : 0);
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_cmp_imm(LlbMinskyVM* vm, int reg_a, int64_t imm, int* out_cmp) {
  if (!vm || !out_cmp) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg_a)) return LLB_MR_ERR_BAD_REG;
  int64_t a = vm->R[reg_a];
  *out_cmp = (a < imm) ? -1 : (a > imm ? 1 : 0);
  vm->ops_executed++;
  return LLB_MR_OK;
}

// ---- Bounded LIFO Call-Stack Metadata Table ---------------------------------
static inline int llb_minsky_meta_push(LlbMinskyVM* vm, int32_t saved_pos, int32_t saved_mtp_pos,
                                       uint32_t tag, uint32_t callee_save_mask) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (vm->sp < 0 || vm->sp >= LLB_MINSKY_MAX_FRAMES) return LLB_MR_ERR_STACK_FULL;
  LlbMinskyFrameMeta* f = &vm->frames[vm->sp];
  f->saved_pos        = saved_pos;
  f->saved_mtp_pos    = saved_mtp_pos;
  f->frame_id         = vm->next_frame_id++;
  f->tag              = tag;
  f->callee_save_mask = callee_save_mask;
  if (callee_save_mask != 0u) {
    memcpy(f->saved_regs, vm->R, sizeof(f->saved_regs));
  } else {
    memset(f->saved_regs, 0, sizeof(f->saved_regs));
  }
  vm->sp++;
  vm->total_pushes++;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_meta_pop(LlbMinskyVM* vm, LlbMinskyFrameMeta* out_meta) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (vm->sp <= 0 || vm->sp > LLB_MINSKY_MAX_FRAMES) return LLB_MR_ERR_STACK_EMPTY;
  vm->sp--;
  const LlbMinskyFrameMeta* f = &vm->frames[vm->sp];
  if (f->callee_save_mask != 0u) {
    for (int r = 0; r < LLB_MINSKY_NUM_REGS; r++) {
      if ((f->callee_save_mask >> (unsigned)r) & 1u) {
        vm->R[r] = f->saved_regs[r];
      }
    }
  }
  if (out_meta) *out_meta = *f;
  vm->total_pops++;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline const LlbMinskyFrameMeta* llb_minsky_meta_top(const LlbMinskyVM* vm) {
  if (!vm || vm->sp <= 0 || vm->sp > LLB_MINSKY_MAX_FRAMES) return NULL;
  return &vm->frames[vm->sp - 1];
}

// ---- Host Spill-on-Pop Token Arena (STORE / LOAD) ---------------------------
static inline int llb_minsky_spill_store(LlbMinskyVM* vm, const int32_t* tokens, size_t n_tokens,
                                         int32_t saved_pos, uint32_t tag, int dst_reg,
                                         int64_t* out_handle) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (n_tokens > 0 && !tokens) return LLB_MR_ERR_ARG;
  if (dst_reg >= 0 && !llb_minsky_reg_valid(dst_reg)) return LLB_MR_ERR_BAD_REG;
  if (vm->next_handle <= 0 || vm->next_handle == INT64_MAX) return LLB_MR_ERR_OVERFLOW;
  if (n_tokens > (size_t)UINT32_MAX || vm->spill_tok_len > (size_t)UINT32_MAX - n_tokens) {
    return LLB_MR_ERR_OVERFLOW;
  }

  // Ensure entry table capacity
  if (vm->spill_entry_len == vm->spill_entry_cap) {
    size_t new_cap = vm->spill_entry_cap ? vm->spill_entry_cap * 2u : (size_t)LLB_MINSKY_SPILL_INIT_CAP;
    if (new_cap < vm->spill_entry_cap || new_cap > SIZE_MAX / sizeof(LlbMinskySpillEntry)) {
      return LLB_MR_ERR_OOM;
    }
    LlbMinskySpillEntry* ne = (LlbMinskySpillEntry*)realloc(vm->spill_entries, new_cap * sizeof(*ne));
    if (!ne) return LLB_MR_ERR_OOM;
    vm->spill_entries   = ne;
    vm->spill_entry_cap = new_cap;
  }

  // Ensure token arena capacity
  size_t need_tok = vm->spill_tok_len + n_tokens;
  if (need_tok > vm->spill_tok_cap) {
    size_t new_cap = vm->spill_tok_cap ? vm->spill_tok_cap : 1024u;
    while (new_cap < need_tok) {
      if (new_cap > SIZE_MAX / (2u * sizeof(int32_t))) {
        new_cap = need_tok;
        break;
      }
      new_cap *= 2u;
    }
    if (new_cap > SIZE_MAX / sizeof(int32_t)) return LLB_MR_ERR_OOM;
    int32_t* nt = (int32_t*)realloc(vm->spill_tokens, new_cap * sizeof(*nt));
    if (!nt) return LLB_MR_ERR_OOM;
    vm->spill_tokens  = nt;
    vm->spill_tok_cap = new_cap;
  }

  uint32_t off = (uint32_t)vm->spill_tok_len;
  if (n_tokens > 0) {
    memcpy(vm->spill_tokens + off, tokens, n_tokens * sizeof(int32_t));
    vm->spill_tok_len += n_tokens;
  }

  int64_t handle = vm->next_handle++;
  LlbMinskySpillEntry* e = &vm->spill_entries[vm->spill_entry_len++];
  e->handle    = handle;
  e->saved_pos = saved_pos;
  e->offset    = off;
  e->length    = (uint32_t)n_tokens;
  e->tag       = tag;

  vm->total_spilled_tokens += (uint64_t)n_tokens;
  if (dst_reg >= 0) vm->R[dst_reg] = handle;
  if (out_handle) *out_handle = handle;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_spill_load(const LlbMinskyVM* vm, int64_t handle,
                                        const int32_t** out_tokens, size_t* out_len,
                                        LlbMinskySpillEntry* out_entry) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (handle <= 0) return LLB_MR_ERR_BAD_HANDLE;
  uint64_t idx = (uint64_t)(handle - 1);
  if (idx >= (uint64_t)vm->spill_entry_len) return LLB_MR_ERR_BAD_HANDLE;
  const LlbMinskySpillEntry* e = &vm->spill_entries[idx];
  if (e->handle != handle) return LLB_MR_ERR_BAD_HANDLE;
  if ((size_t)e->offset + (size_t)e->length > vm->spill_tok_len) return LLB_MR_ERR_BAD_HANDLE;
  if (out_tokens) *out_tokens = (e->length > 0) ? (vm->spill_tokens + e->offset) : NULL;
  if (out_len)    *out_len    = (size_t)e->length;
  if (out_entry)  *out_entry  = *e;
  return LLB_MR_OK;
}

static inline int llb_minsky_spill_load_from_reg(const LlbMinskyVM* vm, int reg,
                                                 const int32_t** out_tokens, size_t* out_len,
                                                 LlbMinskySpillEntry* out_entry) {
  int64_t handle = 0;
  int rc = llb_minsky_get(vm, reg, &handle);
  if (rc != LLB_MR_OK) return rc;
  return llb_minsky_spill_load(vm, handle, out_tokens, out_len, out_entry);
}

static inline size_t llb_minsky_spill_bytes(const LlbMinskyVM* vm) {
  if (!vm) return 0;
  return vm->spill_tok_len * sizeof(int32_t);
}

// ============================================================================
// Qwen4 Hybrid Stack-Frame Snapshot Engine (CUDA, compiled ONLY inside llb_qwen4.h)
// ============================================================================
#ifdef LLB_QWEN4_H

typedef enum {
  Q4_MINSKY_TIER_VRAM = 0,  // VRAM-resident snapshots (cuMemcpyDtoDAsync)
  Q4_MINSKY_TIER_HOST = 1   // Pinned-host-spill snapshots (cuMemAllocHost + Async DtoH/HtoD)
} Q4MinskyTier;

typedef struct {
  CUdeviceptr d_buf;   // non-zero when tier == Q4_MINSKY_TIER_VRAM
  uint8_t*    h_buf;   // non-NULL when tier == Q4_MINSKY_TIER_HOST
  int32_t     saved_pos;
  int32_t     saved_mtp_pos;
  int32_t     idx_pool_blk;                        // saved_pos / kpool (partial block index, or -1)
  int32_t     saved_ple_prev_hist[Q4_MAX_PLE_NGRAM];
} Q4MinskySlot;

typedef struct {
  int           initialized;
  Q4MinskyTier  tier;
  int           max_depth;
  int           depth;

  // Model-derived layer maps & exact state byte geometry
  int           n_gdn;
  int           gdn_layers[Q4_MAX_LAYERS];
  int           n_qsa;
  int           qsa_layers[Q4_MAX_LAYERS];
  int           ple_layer;
  int           kpool;

  size_t        gdn_S_bytes;
  size_t        gdn_conv_bytes;
  size_t        ple_conv_bytes;
  size_t        idx_pool_blk_bytes;

  size_t        off_gdn_S;
  size_t        off_gdn_conv;
  size_t        off_ple_conv;
  size_t        off_idx_pool;
  size_t        bytes_per_frame;

  Q4MinskySlot* slots;
  LlbMinskyVM   vm;

  // Telemetry
  uint64_t      push_count;
  uint64_t      pop_count;
  double        total_push_ms;
  double        total_pop_ms;
} Q4MinskyStack;

static inline size_t q4_minsky_align256(size_t n) {
  return (n + 255u) & ~(size_t)255u;
}

static inline void q4_minsky_stack_reset(Q4MinskyStack* st) {
  if (!st || !st->initialized) return;
  st->depth = 0;
  llb_minsky_vm_reset(&st->vm);
}

static inline void q4_minsky_stack_free(Q4MinskyStack* st) {
  if (!st) return;
  if (st->slots) {
    for (int i = 0; i < st->max_depth; i++) {
      if (st->slots[i].d_buf) {
        cuMemFree(st->slots[i].d_buf);
        st->slots[i].d_buf = 0;
      }
      if (st->slots[i].h_buf) {
        cuMemFreeHost(st->slots[i].h_buf);
        st->slots[i].h_buf = NULL;
      }
    }
    free(st->slots);
    st->slots = NULL;
  }
  llb_minsky_vm_free(&st->vm);
  memset(st, 0, sizeof(*st));
}

static inline int q4_minsky_stack_init(Q4MinskyStack* st, const Q4Runtime* rt,
                                       int max_depth, Q4MinskyTier tier) {
  if (!st || !rt) return LLB_MR_ERR_ARG;
  if (rt->mtp_ready) return LLB_MR_ERR_ARG; // Fail closed: blk.40 MTP state not snapshotted
  if (max_depth <= 0 || max_depth > LLB_MINSKY_MAX_FRAMES) return LLB_MR_ERR_ARG;
  if (tier != Q4_MINSKY_TIER_VRAM && tier != Q4_MINSKY_TIER_HOST) return LLB_MR_ERR_ARG;

  memset(st, 0, sizeof(*st));
  llb_minsky_vm_init(&st->vm);
  st->tier      = tier;
  st->max_depth = max_depth;
  st->ple_layer = -1;

  const Q4HParams* hp = &rt->meta.hp;
  st->kpool = (hp->idx_kpool > 0) ? hp->idx_kpool : 4;

  // Inspect trunk layers (0..hp->n_layer-1) for exact mutable recurrent / indexer state
  for (int il = 0; il < hp->n_layer && il < Q4_MAX_LAYERS; il++) {
    const Q4LayerDev* L = &rt->layers[il];
    if (L->is_recr) {
      if (L->gdn_S && L->gdn_conv_hist) {
        st->gdn_layers[st->n_gdn++] = il;
      }
    } else {
      if (L->idx_pool_cache) {
        st->qsa_layers[st->n_qsa++] = il;
      }
    }
    if (L->is_ple && L->ple_conv_hist && st->ple_layer < 0) {
      st->ple_layer = il;
    }
  }

  if (hp->ssm_dt_rank < 0 || hp->ssm_d_state < 0 || hp->ssm_n_group < 0 ||
      hp->ssm_d_inner < 0 || hp->hc_count < 0 || hp->n_embd < 0 || hp->idx_head_dim < 0) {
    q4_minsky_stack_free(st);
    return LLB_MR_ERR_ARG;
  }

  size_t conv_dim = (size_t)hp->ssm_n_group * (size_t)hp->ssm_d_state * 2u + (size_t)hp->ssm_d_inner;
  st->gdn_S_bytes        = (size_t)hp->ssm_dt_rank * (size_t)hp->ssm_d_state * (size_t)hp->ssm_d_state * sizeof(float);
  st->gdn_conv_bytes     = 4u * conv_dim * sizeof(float);
  st->ple_conv_bytes     = (st->ple_layer >= 0) ? (16u * (size_t)hp->hc_count * (size_t)hp->n_embd * sizeof(float)) : 0u;
  st->idx_pool_blk_bytes = (st->n_qsa > 0 && hp->idx_head_dim > 0) ? ((size_t)hp->idx_head_dim * sizeof(float)) : 0u;

  size_t off = 0;
  st->off_gdn_S    = off; off = q4_minsky_align256(off + (size_t)st->n_gdn * st->gdn_S_bytes);
  st->off_gdn_conv = off; off = q4_minsky_align256(off + (size_t)st->n_gdn * st->gdn_conv_bytes);
  st->off_ple_conv = off; off = q4_minsky_align256(off + st->ple_conv_bytes);
  st->off_idx_pool = off; off = q4_minsky_align256(off + (size_t)st->n_qsa * st->idx_pool_blk_bytes);
  st->bytes_per_frame = off;

  if (st->bytes_per_frame == 0) {
    q4_minsky_stack_free(st);
    return LLB_MR_ERR_ARG;
  }

  st->slots = (Q4MinskySlot*)calloc((size_t)max_depth, sizeof(Q4MinskySlot));
  if (!st->slots) {
    q4_minsky_stack_free(st);
    return LLB_MR_ERR_OOM;
  }

  for (int i = 0; i < max_depth; i++) {
    if (tier == Q4_MINSKY_TIER_VRAM) {
      CUresult cr = cuMemAlloc(&st->slots[i].d_buf, st->bytes_per_frame);
      if (cr != CUDA_SUCCESS || !st->slots[i].d_buf) {
        q4_minsky_stack_free(st);
        return LLB_MR_ERR_OOM;
      }
    } else {
      void* p = NULL;
      CUresult cr = cuMemAllocHost(&p, st->bytes_per_frame);
      if (cr != CUDA_SUCCESS || !p) {
        q4_minsky_stack_free(st);
        return LLB_MR_ERR_OOM;
      }
      st->slots[i].h_buf = (uint8_t*)p;
    }
  }

  st->initialized = 1;
  return LLB_MR_OK;
}

static inline int q4_minsky_frame_push(Q4MinskyStack* st, Q4Runtime* rt, uint32_t tag,
                                       uint32_t callee_save_mask, double* out_ms) {
  if (!st || !rt || !st->initialized) return LLB_MR_ERR_ARG;
  if (st->depth < 0 || st->depth >= st->max_depth) return LLB_MR_ERR_STACK_FULL;
  if (rt->pos < 0 || rt->pos > rt->opts.ctx_cap) return LLB_MR_ERR_ARG;

  int mrc = llb_minsky_meta_push(&st->vm, rt->pos, rt->mtp_pos, tag, callee_save_mask);
  if (mrc != LLB_MR_OK) return mrc;

  Q4MinskySlot* slot = &st->slots[st->depth];
  slot->saved_pos     = rt->pos;
  slot->saved_mtp_pos = rt->mtp_pos;
  memcpy(slot->saved_ple_prev_hist, rt->ple_prev_hist, sizeof(slot->saved_ple_prev_hist));

  int max_blks  = rt->opts.ctx_cap / st->kpool + 1;
  int b_partial = rt->pos / st->kpool;
  slot->idx_pool_blk = (st->n_qsa > 0 && b_partial >= 0 && b_partial < max_blks) ? b_partial : -1;

  CUstream stream = rt->qc.stream;
  CUresult cr = CUDA_SUCCESS;
  double t0 = q4_now_ms();

  if (st->tier == Q4_MINSKY_TIER_VRAM) {
    for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
      const Q4LayerDev* L = &rt->layers[st->gdn_layers[i]];
      cr = cuMemcpyDtoDAsync(slot->d_buf + st->off_gdn_S + (size_t)i * st->gdn_S_bytes,
                             L->gdn_S, st->gdn_S_bytes, stream);
      if (cr == CUDA_SUCCESS) {
        cr = cuMemcpyDtoDAsync(slot->d_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_bytes,
                               L->gdn_conv_hist, st->gdn_conv_bytes, stream);
      }
    }
    if (cr == CUDA_SUCCESS && st->ple_layer >= 0 && st->ple_conv_bytes > 0) {
      cr = cuMemcpyDtoDAsync(slot->d_buf + st->off_ple_conv,
                             rt->layers[st->ple_layer].ple_conv_hist, st->ple_conv_bytes, stream);
    }
    if (cr == CUDA_SUCCESS && slot->idx_pool_blk >= 0 && st->idx_pool_blk_bytes > 0) {
      size_t blk_off = (size_t)slot->idx_pool_blk * st->idx_pool_blk_bytes;
      for (int i = 0; i < st->n_qsa && cr == CUDA_SUCCESS; i++) {
        const Q4LayerDev* L = &rt->layers[st->qsa_layers[i]];
        cr = cuMemcpyDtoDAsync(slot->d_buf + st->off_idx_pool + (size_t)i * st->idx_pool_blk_bytes,
                               L->idx_pool_cache + blk_off, st->idx_pool_blk_bytes, stream);
      }
    }
  } else {
    for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
      const Q4LayerDev* L = &rt->layers[st->gdn_layers[i]];
      cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_gdn_S + (size_t)i * st->gdn_S_bytes,
                             L->gdn_S, st->gdn_S_bytes, stream);
      if (cr == CUDA_SUCCESS) {
        cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_bytes,
                               L->gdn_conv_hist, st->gdn_conv_bytes, stream);
      }
    }
    if (cr == CUDA_SUCCESS && st->ple_layer >= 0 && st->ple_conv_bytes > 0) {
      cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_ple_conv,
                             rt->layers[st->ple_layer].ple_conv_hist, st->ple_conv_bytes, stream);
    }
    if (cr == CUDA_SUCCESS && slot->idx_pool_blk >= 0 && st->idx_pool_blk_bytes > 0) {
      size_t blk_off = (size_t)slot->idx_pool_blk * st->idx_pool_blk_bytes;
      for (int i = 0; i < st->n_qsa && cr == CUDA_SUCCESS; i++) {
        const Q4LayerDev* L = &rt->layers[st->qsa_layers[i]];
        cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_idx_pool + (size_t)i * st->idx_pool_blk_bytes,
                               L->idx_pool_cache + blk_off, st->idx_pool_blk_bytes, stream);
      }
    }
  }

  if (cr == CUDA_SUCCESS) cr = cuStreamSynchronize(stream);
  double elapsed = q4_now_ms() - t0;

  if (cr != CUDA_SUCCESS) {
    (void)llb_minsky_meta_pop(&st->vm, NULL);
    return LLB_MR_ERR_CUDA;
  }

  st->depth++;
  st->push_count++;
  st->total_push_ms += elapsed;
  if (out_ms) *out_ms = elapsed;
  return LLB_MR_OK;
}

static inline int q4_minsky_frame_pop(Q4MinskyStack* st, Q4Runtime* rt,
                                      const int32_t* spill_tokens, size_t n_spill_tokens,
                                      int spill_dst_reg, int64_t* out_spill_handle,
                                      double* out_ms) {
  if (!st || !rt || !st->initialized) return LLB_MR_ERR_ARG;
  if (st->depth <= 0 || st->depth > st->max_depth) return LLB_MR_ERR_STACK_EMPTY;
  if (n_spill_tokens > 0 && !spill_tokens) return LLB_MR_ERR_ARG;
  if (spill_dst_reg >= 0 && !llb_minsky_reg_valid(spill_dst_reg)) return LLB_MR_ERR_BAD_REG;

  const Q4MinskySlot* slot = &st->slots[st->depth - 1];
  const LlbMinskyFrameMeta* top_meta = llb_minsky_meta_top(&st->vm);
  uint32_t tag = top_meta ? top_meta->tag : 0u;

  // Spill popped raw token slice BEFORE mutating stack/GPU state so OOM leaves frame intact.
  int did_spill = (spill_tokens != NULL || n_spill_tokens > 0 || spill_dst_reg >= 0 || out_spill_handle != NULL);
  int64_t spill_handle = 0;
  if (did_spill) {
    int src = llb_minsky_spill_store(&st->vm, spill_tokens, n_spill_tokens,
                                     slot->saved_pos, tag, -1, &spill_handle);
    if (src != LLB_MR_OK) return src;
  }

  CUstream stream = rt->qc.stream;
  CUresult cr = CUDA_SUCCESS;
  double t0 = q4_now_ms();

  if (st->tier == Q4_MINSKY_TIER_VRAM) {
    for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
      const Q4LayerDev* L = &rt->layers[st->gdn_layers[i]];
      cr = cuMemcpyDtoDAsync(L->gdn_S,
                             slot->d_buf + st->off_gdn_S + (size_t)i * st->gdn_S_bytes,
                             st->gdn_S_bytes, stream);
      if (cr == CUDA_SUCCESS) {
        cr = cuMemcpyDtoDAsync(L->gdn_conv_hist,
                               slot->d_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_bytes,
                               st->gdn_conv_bytes, stream);
      }
    }
    if (cr == CUDA_SUCCESS && st->ple_layer >= 0 && st->ple_conv_bytes > 0) {
      cr = cuMemcpyDtoDAsync(rt->layers[st->ple_layer].ple_conv_hist,
                             slot->d_buf + st->off_ple_conv, st->ple_conv_bytes, stream);
    }
    if (cr == CUDA_SUCCESS && slot->idx_pool_blk >= 0 && st->idx_pool_blk_bytes > 0) {
      size_t blk_off = (size_t)slot->idx_pool_blk * st->idx_pool_blk_bytes;
      for (int i = 0; i < st->n_qsa && cr == CUDA_SUCCESS; i++) {
        const Q4LayerDev* L = &rt->layers[st->qsa_layers[i]];
        cr = cuMemcpyDtoDAsync(L->idx_pool_cache + blk_off,
                               slot->d_buf + st->off_idx_pool + (size_t)i * st->idx_pool_blk_bytes,
                               st->idx_pool_blk_bytes, stream);
      }
    }
  } else {
    for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
      const Q4LayerDev* L = &rt->layers[st->gdn_layers[i]];
      cr = cuMemcpyHtoDAsync(L->gdn_S,
                             slot->h_buf + st->off_gdn_S + (size_t)i * st->gdn_S_bytes,
                             st->gdn_S_bytes, stream);
      if (cr == CUDA_SUCCESS) {
        cr = cuMemcpyHtoDAsync(L->gdn_conv_hist,
                               slot->h_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_bytes,
                               st->gdn_conv_bytes, stream);
      }
    }
    if (cr == CUDA_SUCCESS && st->ple_layer >= 0 && st->ple_conv_bytes > 0) {
      cr = cuMemcpyHtoDAsync(rt->layers[st->ple_layer].ple_conv_hist,
                             slot->h_buf + st->off_ple_conv, st->ple_conv_bytes, stream);
    }
    if (cr == CUDA_SUCCESS && slot->idx_pool_blk >= 0 && st->idx_pool_blk_bytes > 0) {
      size_t blk_off = (size_t)slot->idx_pool_blk * st->idx_pool_blk_bytes;
      for (int i = 0; i < st->n_qsa && cr == CUDA_SUCCESS; i++) {
        const Q4LayerDev* L = &rt->layers[st->qsa_layers[i]];
        cr = cuMemcpyHtoDAsync(L->idx_pool_cache + blk_off,
                               slot->h_buf + st->off_idx_pool + (size_t)i * st->idx_pool_blk_bytes,
                               st->idx_pool_blk_bytes, stream);
      }
    }
  }

  // Keep device-side d_pos synchronized with restored host pos (safe for d_pos CUDA graphs too)
  if (cr == CUDA_SUCCESS && rt->d_pos != 0) {
    cr = cuMemcpyHtoDAsync(rt->d_pos, &slot->saved_pos, sizeof(slot->saved_pos), stream);
  }
  if (cr == CUDA_SUCCESS) cr = cuStreamSynchronize(stream);
  double elapsed = q4_now_ms() - t0;

  if (cr != CUDA_SUCCESS) {
    if (did_spill && st->vm.spill_entry_len > 0) {
      st->vm.spill_entry_len--;
      st->vm.spill_tok_len -= n_spill_tokens;
      st->vm.next_handle--;
      st->vm.total_spilled_tokens -= (uint64_t)n_spill_tokens;
    }
    return LLB_MR_ERR_CUDA;
  }

  // Commit O(1) LIFO KV/indexer truncation & host sequence state restoration
  rt->pos     = slot->saved_pos;
  rt->mtp_pos = slot->saved_mtp_pos;
  memcpy(rt->ple_prev_hist, slot->saved_ple_prev_hist, sizeof(rt->ple_prev_hist));

  st->depth--;
  (void)llb_minsky_meta_pop(&st->vm, NULL);
  if (did_spill) {
    if (spill_dst_reg >= 0) st->vm.R[spill_dst_reg] = spill_handle;
    if (out_spill_handle)   *out_spill_handle = spill_handle;
  }

  st->pop_count++;
  st->total_pop_ms += elapsed;
  if (out_ms) *out_ms = elapsed;
  return LLB_MR_OK;
}

// ---- Direction 1 Silicon Test & Benchmark Drivers ---------------------------
static inline void q4_minsky_fill_tokens(const Q4Runtime* rt, int32_t* dst, int n,
                                         uint32_t seed, int kind) {
  static const char* kParentSnippets[] = {
    "System specification: maintain exact invariants across multi-turn tool execution without drifting counters. ",
    "Architecture notes: hybrid GDN linear recurrence layers pair with sparse block-4 QSA attention and layer-1 Engram PLE. ",
    "Invariant check: LIFO stack frame boundaries preserve RoPE positions 0..saved_pos with zero prefix invalidation. ",
    "Protocol: commit only verified structured summaries and exact integer register deltas to the parent frame. "
  };
  static const char* kScratchSnippets[] = {
    "[tool:grep] /src/runtime/scheduler.c:412 warning: transient retry buffer overflow detected during burst probe 0x9f3a1c. ",
    "[trace] worker=7 depth=3 latency_us=1842 status=RETRY_EAGAIN payload={\"delta\":-17,\"crc\":\"e4b801\",\"flags\":[1,0,1,1]}. ",
    "[tool:build] compiling module kv_indexer_v2.cu -> ptx86 ok; checking sparse pool alignment mod 4 on block boundary. ",
    "[scratchpad] evaluating candidate hypothesis B vs C; discarding intermediate diagnostic dump before parent commit. "
  };
  static const char* kSummarySnippets[] = {
    "Summary commit: verified subgoal result OK; updated register counters and stored raw trace handle in spill arena. ",
    "Parent delta: turn completed cleanly with zero budget drift; advancing to next planned verification step. "
  };
  const Q4HParams* hp = &rt->meta.hp;
  const char** pool = (kind == 0) ? kParentSnippets : ((kind == 1) ? kScratchSnippets : kSummarySnippets);
  int n_pool = (kind == 0) ? 4 : ((kind == 1) ? 4 : 2);
  int32_t tmp[512];
  int filled = 0;
  uint32_t st = seed * 2654435761u + 17u;
  int iter = 0;
  while (filled < n) {
    char line[384];
    st = st * 1664525u + 1013904223u;
    int idx = (int)((st >> 16) % (uint32_t)n_pool);
    snprintf(line, sizeof line, "[#%u:%d] %s", (unsigned)(seed + (uint32_t)iter), iter, pool[idx]);
    int got = q4_tok_encode(&rt->meta.tok, line, 0, tmp, 512);
    if (got <= 0) {
      int32_t fallback = 760 + (int32_t)((st >> 8) % 4000u);
      if (fallback == hp->eos_token_id || fallback == hp->pad_token_id) fallback = 761;
      dst[filled++] = fallback;
    } else {
      for (int i = 0; i < got && filled < n; i++) {
        int32_t t = tmp[i];
        if (t == hp->eos_token_id || t == hp->pad_token_id || t < 0 || t >= hp->n_vocab) {
          t = 760 + ((filled + iter) % 1000);
        }
        dst[filled++] = t;
      }
    }
    iter++;
  }
}

static inline int q4_minsky_cmp_double(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da < db) ? -1 : (da > db ? 1 : 0);
}

static inline double q4_minsky_median(const double* xs, int n) {
  if (!xs || n <= 0) return 0.0;
  double buf[128];
  double* tmp = (n <= 128) ? buf : (double*)malloc((size_t)n * sizeof(double));
  if (!tmp) return xs[0];
  memcpy(tmp, xs, (size_t)n * sizeof(double));
  qsort(tmp, (size_t)n, sizeof(double), q4_minsky_cmp_double);
  double med = (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
  if (tmp != buf) free(tmp);
  return med;
}

typedef struct {
  int    passed;
  int    matched_toks;
  int    gen_n;
  int    saved_pos;
  int    scratch_total;
  int    spill_ok;
  int    pre_push_match;
  double max_abs_logit_diff;
  double cosine_sim;
  double push_ms;
  double pop_ms;
  size_t snapshot_bytes;
} Q4MinskyTestCaseResult;

static inline int q4_minsky_test_one_case(Q4Runtime* rt, int saved_pos, int scratch_total,
                                          int gen_n, Q4MinskyTier tier, const char* name,
                                          Q4MinskyTestCaseResult* out_res) {
  memset(out_res, 0, sizeof(*out_res));
  out_res->saved_pos     = saved_pos;
  out_res->scratch_total = scratch_total;
  out_res->gen_n         = gen_n;

  if (saved_pos + scratch_total > rt->opts.ctx_cap || saved_pos + gen_n > rt->opts.ctx_cap) {
    fprintf(stderr, "minsky-test-d1 [%s]: ERROR ctx_cap=%d too small for saved_pos=%d scratch=%d gen=%d\n",
            name, rt->opts.ctx_cap, saved_pos, scratch_total, gen_n);
    return -1;
  }

  int scratch_decode  = (scratch_total >= 32) ? 16 : (scratch_total / 4);
  if (scratch_decode < 1) scratch_decode = 1;
  int scratch_prefill = scratch_total - scratch_decode;
  int V = rt->meta.hp.n_vocab;

  int32_t* parent_ids   = (int32_t*)malloc((size_t)saved_pos * sizeof(int32_t));
  int32_t* scratch_ids  = (int32_t*)malloc((size_t)scratch_prefill * sizeof(int32_t));
  int32_t* spill_trace  = (int32_t*)malloc((size_t)scratch_total * sizeof(int32_t));
  int32_t* oracle_toks  = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* popped_toks  = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  float*   oracle_log0  = (float*)malloc((size_t)V * sizeof(float));
  float*   popped_log0  = (float*)malloc((size_t)V * sizeof(float));
  if (!parent_ids || !scratch_ids || !spill_trace || !oracle_toks || !popped_toks || !oracle_log0 || !popped_log0) {
    free(parent_ids); free(scratch_ids); free(spill_trace);
    free(oracle_toks); free(popped_toks); free(oracle_log0); free(popped_log0);
    return -1;
  }

  q4_minsky_fill_tokens(rt, parent_ids, saved_pos, (uint32_t)(100 + saved_pos), 0);
  q4_minsky_fill_tokens(rt, scratch_ids, scratch_prefill, (uint32_t)(9000 + saved_pos), 1);

  // ---- Arm A: Clean Oracle Continuation ----
  q4_rt_reset(rt);
  int32_t cur_a = 0;
  if (q4_prefill_ids(rt, parent_ids, saved_pos, &cur_a, NULL) != 0 || rt->pos != saved_pos) {
    fprintf(stderr, "minsky-test-d1 [%s]: Arm A prefill failed\n", name);
    goto fail;
  }
  int32_t pre_tok_a = cur_a;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_a, 1, 0, 0, &nxt, (g == 0) ? oracle_log0 : NULL) != 0) {
      fprintf(stderr, "minsky-test-d1 [%s]: Arm A decode failed at g=%d\n", name, g);
      goto fail;
    }
    oracle_toks[g] = nxt;
    cur_a = nxt;
  }

  // ---- Arm B: PUSH -> Noisy Scratchpad (Prefill+Decode) -> POP -> Continuation ----
  Q4MinskyStack st;
  if (q4_minsky_stack_init(&st, rt, 4, tier) != LLB_MR_OK) {
    fprintf(stderr, "minsky-test-d1 [%s]: stack_init failed (tier=%d)\n", name, (int)tier);
    goto fail;
  }
  out_res->snapshot_bytes = st.bytes_per_frame;

  q4_rt_reset(rt);
  int32_t cur_b = 0;
  if (q4_prefill_ids(rt, parent_ids, saved_pos, &cur_b, NULL) != 0 || rt->pos != saved_pos) {
    fprintf(stderr, "minsky-test-d1 [%s]: Arm B prefill failed\n", name);
    q4_minsky_stack_free(&st);
    goto fail;
  }
  out_res->pre_push_match = (cur_b == pre_tok_a) ? 1 : 0;

  double push_ms = 0.0, pop_ms = 0.0;
  llb_minsky_set(&st.vm, 0, scratch_decode);
  if (q4_minsky_frame_push(&st, rt, 1u, 0u, &push_ms) != LLB_MR_OK) {
    fprintf(stderr, "minsky-test-d1 [%s]: frame_push failed\n", name);
    q4_minsky_stack_free(&st);
    goto fail;
  }

  // Execute noisy scratchpad (prefill + DECJZ-bounded decode)
  memcpy(spill_trace, scratch_ids, (size_t)scratch_prefill * sizeof(int32_t));
  int32_t sc_tok = 0;
  if (q4_prefill_ids(rt, scratch_ids, scratch_prefill, &sc_tok, NULL) != 0) {
    fprintf(stderr, "minsky-test-d1 [%s]: scratchpad prefill failed\n", name);
    q4_minsky_stack_free(&st);
    goto fail;
  }
  int sc_gen = 0;
  while (llb_minsky_decjz_branch(&st.vm, 0) == 0) {
    spill_trace[scratch_prefill + sc_gen] = sc_tok;
    int32_t sc_nxt = 0;
    if (q4_forward_chunk(rt, &sc_tok, 1, 0, 0, &sc_nxt, NULL) != 0) {
      fprintf(stderr, "minsky-test-d1 [%s]: scratchpad decode failed at %d\n", name, sc_gen);
      q4_minsky_stack_free(&st);
      goto fail;
    }
    sc_tok = sc_nxt;
    sc_gen++;
  }
  if (sc_gen != scratch_decode || rt->pos != saved_pos + scratch_total) {
    fprintf(stderr, "minsky-test-d1 [%s]: scratchpad pos mismatch (%d vs %d)\n",
            name, rt->pos, saved_pos + scratch_total);
    q4_minsky_stack_free(&st);
    goto fail;
  }

  // Pop frame back to saved_pos and spill trace into host arena
  int64_t spill_handle = 0;
  if (q4_minsky_frame_pop(&st, rt, spill_trace, (size_t)scratch_total, 1, &spill_handle, &pop_ms) != LLB_MR_OK ||
      rt->pos != saved_pos) {
    fprintf(stderr, "minsky-test-d1 [%s]: frame_pop failed (pos=%d expected=%d)\n", name, rt->pos, saved_pos);
    q4_minsky_stack_free(&st);
    goto fail;
  }

  // Verify spill arena LOAD(handle) roundtrip integrity
  const int32_t* loaded_toks = NULL;
  size_t loaded_len = 0;
  int spill_ok = (llb_minsky_spill_load_from_reg(&st.vm, 1, &loaded_toks, &loaded_len, NULL) == LLB_MR_OK &&
                  loaded_len == (size_t)scratch_total && loaded_toks != NULL &&
                  memcmp(loaded_toks, spill_trace, loaded_len * sizeof(int32_t)) == 0);
  out_res->spill_ok = spill_ok;

  // Continue parent generation from saved_pos
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_b, 1, 0, 0, &nxt, (g == 0) ? popped_log0 : NULL) != 0) {
      fprintf(stderr, "minsky-test-d1 [%s]: Arm B post-pop decode failed at g=%d\n", name, g);
      q4_minsky_stack_free(&st);
      goto fail;
    }
    popped_toks[g] = nxt;
    cur_b = nxt;
  }
  q4_minsky_stack_free(&st);

  // Compare tokens and first-step logits
  int matched = 0;
  for (int g = 0; g < gen_n; g++) {
    if (oracle_toks[g] == popped_toks[g]) matched++;
  }
  double max_diff = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (int v = 0; v < V; v++) {
    double a = (double)oracle_log0[v], b = (double)popped_log0[v];
    double d = fabs(a - b);
    if (d > max_diff) max_diff = d;
    dot += a * b;
    na  += a * a;
    nb  += b * b;
  }
  double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;

  out_res->matched_toks       = matched;
  out_res->max_abs_logit_diff = max_diff;
  out_res->cosine_sim         = cos_sim;
  out_res->push_ms            = push_ms;
  out_res->pop_ms             = pop_ms;
  out_res->passed             = (matched == gen_n && max_diff <= 1e-5 && spill_ok && out_res->pre_push_match) ? 1 : 0;

  printf("MINSKY_D1_TEST {\"case\":\"%s\",\"mode\":\"%s\",\"tier\":\"%s\",\"saved_pos\":%d,\"scratch_tokens\":%d,"
         "\"matched\":%d,\"total\":%d,\"max_abs_logit_diff\":%.9g,\"cosine_sim\":%.12f,"
         "\"push_ms\":%.4f,\"pop_ms\":%.4f,\"push_pop_ms\":%.4f,\"snapshot_bytes\":%zu,"
         "\"spill_ok\":%d,\"pre_push_match\":%d,\"pass\":%d}\n",
         name, rt->opts.exact_mode ? "exact" : "fast",
         tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
         saved_pos, scratch_total, matched, gen_n, max_diff, cos_sim,
         push_ms, pop_ms, push_ms + pop_ms, out_res->snapshot_bytes,
         spill_ok, out_res->pre_push_match, out_res->passed);
  fflush(stdout);

  free(parent_ids); free(scratch_ids); free(spill_trace);
  free(oracle_toks); free(popped_toks); free(oracle_log0); free(popped_log0);
  return out_res->passed ? 0 : 1;

fail:
  free(parent_ids); free(scratch_ids); free(spill_trace);
  free(oracle_toks); free(popped_toks); free(oracle_log0); free(popped_log0);
  return -1;
}

static inline int q4_minsky_run_test_d1(Q4Runtime* rt, int smoke_only) {
  Q4MinskyTestCaseResult r;
  int all_ok = 1;
  if (smoke_only) {
    if (q4_minsky_test_one_case(rt, 127, 64, 4, Q4_MINSKY_TIER_VRAM, "smoke_dense_127_vram", &r) != 0) all_ok = 0;
    if (q4_minsky_test_one_case(rt, 127, 64, 4, Q4_MINSKY_TIER_HOST, "smoke_dense_127_host", &r) != 0) all_ok = 0;
  } else {
    if (q4_minsky_test_one_case(rt,  127, 512, 32, Q4_MINSKY_TIER_VRAM, "dense_127_vram",   &r) != 0) all_ok = 0;
    if (q4_minsky_test_one_case(rt,  127, 512, 32, Q4_MINSKY_TIER_HOST, "dense_127_host",   &r) != 0) all_ok = 0;
    if (q4_minsky_test_one_case(rt, 2113, 512, 32, Q4_MINSKY_TIER_VRAM, "sparse_2113_vram", &r) != 0) all_ok = 0;
    if (q4_minsky_test_one_case(rt, 2113, 512, 32, Q4_MINSKY_TIER_HOST, "sparse_2113_host", &r) != 0) all_ok = 0;
  }
  printf("MINSKY_D1_TEST_SUMMARY {\"mode\":\"%s\",\"smoke\":%d,\"all_pass\":%d}\n",
         rt->opts.exact_mode ? "exact" : "fast", smoke_only ? 1 : 0, all_ok);
  fflush(stdout);
  return all_ok ? 0 : 1;
}

typedef struct {
  double wall_ms;
  double pp_ms;
  double tg_total_ms;
  double tg_late_ms;
  double tg_total_tps;
  double tg_late_tps;
  double turn_tg_ms[8];
  double turn_tg_tps[8];
  double turn_pp_ms[8];
  double push_ms[8];
  double pop_ms[8];
  double push_ms_med;
  double pop_ms_med;
  double push_pop_total_ms;
  int    peak_kv;
  int    final_kv;
  size_t snapshot_bytes;
  size_t spill_bytes;
  int    reg_invariants_ok;
} Q4MinskyArmMetrics;

static inline int q4_minsky_run_arm_flat(Q4Runtime* rt, const int32_t* prefix_ids, int prefix_n,
                                         int32_t* const scratch_ids[8], int scratch_n,
                                         int32_t* const summary_ids[8], int summary_n,
                                         int decode_n, Q4MinskyArmMetrics* m) {
  memset(m, 0, sizeof(*m));
  q4_rt_reset(rt);
  double t_all0 = q4_now_ms();
  int32_t cur_tok = 0;

  double tp0 = q4_now_ms();
  if (q4_prefill_ids(rt, prefix_ids, prefix_n, &cur_tok, NULL) != 0) return -1;
  m->pp_ms += q4_now_ms() - tp0;
  if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;

  for (int t = 0; t < 8; t++) {
    double t_pp0 = q4_now_ms();
    if (q4_prefill_ids(rt, scratch_ids[t], scratch_n, &cur_tok, NULL) != 0) return -1;
    double dt_pp = q4_now_ms() - t_pp0;
    m->turn_pp_ms[t] = dt_pp;
    m->pp_ms += dt_pp;

    double t_tg0 = q4_now_ms();
    for (int g = 0; g < decode_n; g++) {
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &cur_tok, 1, 0, 0, &nxt, NULL) != 0) return -1;
      cur_tok = nxt;
    }
    double dt_tg = q4_now_ms() - t_tg0;
    m->turn_tg_ms[t]  = dt_tg;
    m->turn_tg_tps[t] = decode_n * 1000.0 / (dt_tg > 1e-6 ? dt_tg : 1e-6);
    m->tg_total_ms   += dt_tg;
    if (t >= 4) m->tg_late_ms += dt_tg;

    double t_sum0 = q4_now_ms();
    if (q4_prefill_ids(rt, summary_ids[t], summary_n, &cur_tok, NULL) != 0) return -1;
    m->pp_ms += q4_now_ms() - t_sum0;
    if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;
  }

  m->wall_ms      = q4_now_ms() - t_all0;
  m->final_kv     = rt->pos;
  m->tg_total_tps = (8 * decode_n) * 1000.0 / (m->tg_total_ms > 1e-6 ? m->tg_total_ms : 1e-6);
  m->tg_late_tps  = (4 * decode_n) * 1000.0 / (m->tg_late_ms  > 1e-6 ? m->tg_late_ms  : 1e-6);
  m->reg_invariants_ok = 1;
  return 0;
}

static inline int q4_minsky_run_arm_folded(Q4Runtime* rt, Q4MinskyStack* st,
                                           const int32_t* prefix_ids, int prefix_n,
                                           int32_t* const scratch_ids[8], int scratch_n,
                                           int32_t* const summary_ids[8], int summary_n,
                                           int decode_n, int32_t* turn_trace_buf,
                                           Q4MinskyArmMetrics* m) {
  memset(m, 0, sizeof(*m));
  m->snapshot_bytes = st->bytes_per_frame;
  st->depth = 0;
  llb_minsky_vm_reset(&st->vm);
  // R[0] = remaining turn budget (8), R[1] = completed turns (0), R[2] = spilled token count (0), R[3..10] = handles
  llb_minsky_set(&st->vm, 0, 8);

  q4_rt_reset(rt);
  double t_all0 = q4_now_ms();
  int32_t cur_tok = 0;

  double tp0 = q4_now_ms();
  if (q4_prefill_ids(rt, prefix_ids, prefix_n, &cur_tok, NULL) != 0) return -1;
  m->pp_ms += q4_now_ms() - tp0;
  if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;

  int inv_ok = 1;
  for (int t = 0; t < 8; t++) {
    if (llb_minsky_decjz_branch(&st->vm, 0) != 0) inv_ok = 0;

    double push_ms = 0.0, pop_ms = 0.0;
    if (q4_minsky_frame_push(st, rt, (uint32_t)(t + 1), 0u, &push_ms) != LLB_MR_OK) return -1;
    m->push_ms[t] = push_ms;

    double t_pp0 = q4_now_ms();
    if (q4_prefill_ids(rt, scratch_ids[t], scratch_n, &cur_tok, NULL) != 0) return -1;
    double dt_pp = q4_now_ms() - t_pp0;
    m->turn_pp_ms[t] = dt_pp;
    m->pp_ms += dt_pp;
    memcpy(turn_trace_buf, scratch_ids[t], (size_t)scratch_n * sizeof(int32_t));

    double t_tg0 = q4_now_ms();
    for (int g = 0; g < decode_n; g++) {
      turn_trace_buf[scratch_n + g] = cur_tok;
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &cur_tok, 1, 0, 0, &nxt, NULL) != 0) return -1;
      cur_tok = nxt;
    }
    double dt_tg = q4_now_ms() - t_tg0;
    m->turn_tg_ms[t]  = dt_tg;
    m->turn_tg_tps[t] = decode_n * 1000.0 / (dt_tg > 1e-6 ? dt_tg : 1e-6);
    m->tg_total_ms   += dt_tg;
    if (t >= 4) m->tg_late_ms += dt_tg;
    if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;

    int64_t handle = 0;
    if (q4_minsky_frame_pop(st, rt, turn_trace_buf, (size_t)(scratch_n + decode_n),
                            3 + t, &handle, &pop_ms) != LLB_MR_OK) return -1;
    m->pop_ms[t] = pop_ms;
    m->push_pop_total_ms += (push_ms + pop_ms);

    if (llb_minsky_inc(&st->vm, 1) != LLB_MR_OK) inv_ok = 0;
    if (llb_minsky_add_imm(&st->vm, 2, (int64_t)(scratch_n + decode_n)) != LLB_MR_OK) inv_ok = 0;

    double t_sum0 = q4_now_ms();
    if (q4_prefill_ids(rt, summary_ids[t], summary_n, &cur_tok, NULL) != 0) return -1;
    m->pp_ms += q4_now_ms() - t_sum0;
    if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;
  }

  // Exact post-loop register & spill invariants
  if (llb_minsky_decjz_branch(&st->vm, 0) != 1) inv_ok = 0;
  if (st->vm.R[1] != 8) inv_ok = 0;
  if (st->vm.R[2] != (int64_t)(8 * (scratch_n + decode_n))) inv_ok = 0;
  if (rt->pos != prefix_n + 8 * summary_n) inv_ok = 0;
  for (int t = 0; t < 8; t++) {
    const int32_t* p = NULL;
    size_t len = 0;
    if (llb_minsky_spill_load_from_reg(&st->vm, 3 + t, &p, &len, NULL) != LLB_MR_OK ||
        len != (size_t)(scratch_n + decode_n) || p == NULL) {
      inv_ok = 0;
    }
  }

  m->wall_ms           = q4_now_ms() - t_all0;
  m->final_kv          = rt->pos;
  m->tg_total_tps      = (8 * decode_n) * 1000.0 / (m->tg_total_ms > 1e-6 ? m->tg_total_ms : 1e-6);
  m->tg_late_tps       = (4 * decode_n) * 1000.0 / (m->tg_late_ms  > 1e-6 ? m->tg_late_ms  : 1e-6);
  m->push_ms_med       = q4_minsky_median(m->push_ms, 8);
  m->pop_ms_med        = q4_minsky_median(m->pop_ms, 8);
  m->spill_bytes       = llb_minsky_spill_bytes(&st->vm);
  m->reg_invariants_ok = inv_ok;
  return 0;
}

static inline int q4_minsky_run_bench_d1(Q4Runtime* rt, Q4MinskyTier tier, int n_rounds) {
  const int prefix_n  = 1024;
  const int scratch_n = 1536;
  const int decode_n  = 128;
  const int summary_n = 64;
  const int need_ctx  = prefix_n + 8 * (scratch_n + decode_n + summary_n); // 14,848
  if (n_rounds < 1) n_rounds = 5;
  if (n_rounds > 32) n_rounds = 32;
  if (rt->opts.ctx_cap < need_ctx) {
    fprintf(stderr, "minsky-bench-d1: ERROR --ctx %d < required %d\n", rt->opts.ctx_cap, need_ctx);
    return 1;
  }

  int32_t* prefix_ids = (int32_t*)malloc((size_t)prefix_n * sizeof(int32_t));
  int32_t* turn_trace = (int32_t*)malloc((size_t)(scratch_n + decode_n) * sizeof(int32_t));
  int32_t* scratch_ids[8] = {0};
  int32_t* summary_ids[8] = {0};
  int alloc_ok = (prefix_ids != NULL && turn_trace != NULL);
  for (int t = 0; t < 8; t++) {
    scratch_ids[t] = (int32_t*)malloc((size_t)scratch_n * sizeof(int32_t));
    summary_ids[t] = (int32_t*)malloc((size_t)summary_n * sizeof(int32_t));
    if (!scratch_ids[t] || !summary_ids[t]) alloc_ok = 0;
  }
  if (!alloc_ok) {
    free(prefix_ids); free(turn_trace);
    for (int t = 0; t < 8; t++) { free(scratch_ids[t]); free(summary_ids[t]); }
    return 1;
  }

  q4_minsky_fill_tokens(rt, prefix_ids, prefix_n, 42u, 0);
  for (int t = 0; t < 8; t++) {
    q4_minsky_fill_tokens(rt, scratch_ids[t], scratch_n, (uint32_t)(1000 + t * 97), 1);
    q4_minsky_fill_tokens(rt, summary_ids[t], summary_n, (uint32_t)(5000 + t * 31), 2);
  }

  Q4MinskyStack st;
  if (q4_minsky_stack_init(&st, rt, 4, tier) != LLB_MR_OK) {
    fprintf(stderr, "minsky-bench-d1: ERROR stack_init failed (tier=%d)\n", (int)tier);
    free(prefix_ids); free(turn_trace);
    for (int t = 0; t < 8; t++) { free(scratch_ids[t]); free(summary_ids[t]); }
    return 1;
  }

  double flat_wall[32], fold_wall[32], flat_late[32], fold_late[32], flat_tot[32], fold_tot[32];
  double push_meds[32], pop_meds[32];
  int all_inv_ok = 1;
  int peak_flat = 0, peak_fold = 0, final_fold = 0;
  size_t spill_b = 0;

  // Round 0 = warmup (discarded); Rounds 1..n_rounds = interleaved AB / BA paired rounds
  for (int r = 0; r <= n_rounds; r++) {
    Q4MinskyArmMetrics ma, mb;
    int ba_order = (r >= 2 && (r % 2 == 0));
    int rc1 = 0, rc2 = 0;
    if (!ba_order) {
      rc1 = q4_minsky_run_arm_flat(rt, prefix_ids, prefix_n, scratch_ids, scratch_n, summary_ids, summary_n, decode_n, &ma);
      rc2 = q4_minsky_run_arm_folded(rt, &st, prefix_ids, prefix_n, scratch_ids, scratch_n, summary_ids, summary_n, decode_n, turn_trace, &mb);
    } else {
      rc2 = q4_minsky_run_arm_folded(rt, &st, prefix_ids, prefix_n, scratch_ids, scratch_n, summary_ids, summary_n, decode_n, turn_trace, &mb);
      rc1 = q4_minsky_run_arm_flat(rt, prefix_ids, prefix_n, scratch_ids, scratch_n, summary_ids, summary_n, decode_n, &ma);
    }
    if (rc1 != 0 || rc2 != 0) {
      fprintf(stderr, "minsky-bench-d1: ERROR failed at round %d (rc1=%d rc2=%d)\n", r, rc1, rc2);
      q4_minsky_stack_free(&st);
      free(prefix_ids); free(turn_trace);
      for (int t = 0; t < 8; t++) { free(scratch_ids[t]); free(summary_ids[t]); }
      return 1;
    }

    if (r == 0) {
      fprintf(stderr, "minsky-bench-d1 [warmup]: flat wall=%.1fms late_tg=%.2f tok/s | folded wall=%.1fms late_tg=%.2f tok/s push=%.3fms pop=%.3fms\n",
              ma.wall_ms, ma.tg_late_tps, mb.wall_ms, mb.tg_late_tps, mb.push_ms_med, mb.pop_ms_med);
      fflush(stderr);
      continue;
    }

    int idx = r - 1;
    flat_wall[idx] = ma.wall_ms;
    fold_wall[idx] = mb.wall_ms;
    flat_late[idx] = ma.tg_late_tps;
    fold_late[idx] = mb.tg_late_tps;
    flat_tot[idx]  = ma.tg_total_tps;
    fold_tot[idx]  = mb.tg_total_tps;
    push_meds[idx] = mb.push_ms_med;
    pop_meds[idx]  = mb.pop_ms_med;
    peak_flat      = ma.peak_kv;
    peak_fold      = mb.peak_kv;
    final_fold     = mb.final_kv;
    spill_b        = mb.spill_bytes;
    if (!mb.reg_invariants_ok) all_inv_ok = 0;

    printf("MINSKY_D1_ROUND {\"round\":%d,\"order\":\"%s\",\"tier\":\"%s\",\"mode\":\"%s\","
           "\"flat\":{\"wall_ms\":%.3f,\"pp_ms\":%.3f,\"tg_total_ms\":%.3f,\"tg_late_ms\":%.3f,"
           "\"tg_total_tps\":%.3f,\"tg_late_tps\":%.3f,\"peak_kv\":%d,"
           "\"turn_tg_tps\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f],"
           "\"turn_pp_ms\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f]},"
           "\"folded\":{\"wall_ms\":%.3f,\"pp_ms\":%.3f,\"tg_total_ms\":%.3f,\"tg_late_ms\":%.3f,"
           "\"tg_total_tps\":%.3f,\"tg_late_tps\":%.3f,\"peak_kv\":%d,\"final_kv\":%d,"
           "\"push_ms_med\":%.4f,\"pop_ms_med\":%.4f,\"push_pop_total_ms\":%.4f,"
           "\"snapshot_bytes\":%zu,\"spill_bytes\":%zu,\"reg_invariants_ok\":%d,"
           "\"turn_tg_tps\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f],"
           "\"turn_pp_ms\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f]}}\n",
           r, ba_order ? "BA" : "AB",
           tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
           rt->opts.exact_mode ? "exact" : "fast",
           ma.wall_ms, ma.pp_ms, ma.tg_total_ms, ma.tg_late_ms, ma.tg_total_tps, ma.tg_late_tps, ma.peak_kv,
           ma.turn_tg_tps[0], ma.turn_tg_tps[1], ma.turn_tg_tps[2], ma.turn_tg_tps[3],
           ma.turn_tg_tps[4], ma.turn_tg_tps[5], ma.turn_tg_tps[6], ma.turn_tg_tps[7],
           ma.turn_pp_ms[0], ma.turn_pp_ms[1], ma.turn_pp_ms[2], ma.turn_pp_ms[3],
           ma.turn_pp_ms[4], ma.turn_pp_ms[5], ma.turn_pp_ms[6], ma.turn_pp_ms[7],
           mb.wall_ms, mb.pp_ms, mb.tg_total_ms, mb.tg_late_ms, mb.tg_total_tps, mb.tg_late_tps, mb.peak_kv, mb.final_kv,
           mb.push_ms_med, mb.pop_ms_med, mb.push_pop_total_ms, mb.snapshot_bytes, mb.spill_bytes, mb.reg_invariants_ok,
           mb.turn_tg_tps[0], mb.turn_tg_tps[1], mb.turn_tg_tps[2], mb.turn_tg_tps[3],
           mb.turn_tg_tps[4], mb.turn_tg_tps[5], mb.turn_tg_tps[6], mb.turn_tg_tps[7],
           mb.turn_pp_ms[0], mb.turn_pp_ms[1], mb.turn_pp_ms[2], mb.turn_pp_ms[3],
           mb.turn_pp_ms[4], mb.turn_pp_ms[5], mb.turn_pp_ms[6], mb.turn_pp_ms[7]);
    fflush(stdout);
  }

  double med_flat_wall = q4_minsky_median(flat_wall, n_rounds);
  double med_fold_wall = q4_minsky_median(fold_wall, n_rounds);
  double med_flat_late = q4_minsky_median(flat_late, n_rounds);
  double med_fold_late = q4_minsky_median(fold_late, n_rounds);
  double med_flat_tot  = q4_minsky_median(flat_tot,  n_rounds);
  double med_fold_tot  = q4_minsky_median(fold_tot,  n_rounds);
  double med_push      = q4_minsky_median(push_meds, n_rounds);
  double med_pop       = q4_minsky_median(pop_meds,  n_rounds);

  double wall_speedup_pct = (med_flat_wall > 0.0) ? ((med_flat_wall / med_fold_wall - 1.0) * 100.0) : 0.0;
  double late_gain_pct    = (med_flat_late > 0.0) ? ((med_fold_late / med_flat_late - 1.0) * 100.0) : 0.0;
  double tot_gain_pct     = (med_flat_tot  > 0.0) ? ((med_fold_tot  / med_flat_tot  - 1.0) * 100.0) : 0.0;
  double kv_reduction_x   = (peak_fold > 0) ? ((double)peak_flat / (double)peak_fold) : 0.0;

  printf("MINSKY_D1_SUMMARY {\"tier\":\"%s\",\"mode\":\"%s\",\"rounds\":%d,"
         "\"flat_wall_ms_med\":%.3f,\"folded_wall_ms_med\":%.3f,\"wall_speedup_pct\":%.3f,"
         "\"flat_late_tg_tps_med\":%.3f,\"folded_late_tg_tps_med\":%.3f,\"late_tg_gain_pct\":%.3f,"
         "\"flat_total_tg_tps_med\":%.3f,\"folded_total_tg_tps_med\":%.3f,\"total_tg_gain_pct\":%.3f,"
         "\"peak_kv_flat\":%d,\"peak_kv_folded\":%d,\"final_kv_folded\":%d,\"peak_kv_reduction_x\":%.4f,"
         "\"push_ms_med\":%.4f,\"pop_ms_med\":%.4f,\"push_pop_ms_med\":%.4f,"
         "\"snapshot_bytes_per_frame\":%zu,\"spill_bytes\":%zu,\"all_reg_invariants_ok\":%d}\n",
         tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
         rt->opts.exact_mode ? "exact" : "fast", n_rounds,
         med_flat_wall, med_fold_wall, wall_speedup_pct,
         med_flat_late, med_fold_late, late_gain_pct,
         med_flat_tot, med_fold_tot, tot_gain_pct,
         peak_flat, peak_fold, final_fold, kv_reduction_x,
         med_push, med_pop, med_push + med_pop,
         st.bytes_per_frame, spill_b, all_inv_ok);
  fflush(stdout);

  q4_minsky_stack_free(&st);
  free(prefix_ids); free(turn_trace);
  for (int t = 0; t < 8; t++) { free(scratch_ids[t]); free(summary_ids[t]); }
  return all_inv_ok ? 0 : 1;
}

#endif // LLB_QWEN4_H

#ifdef __cplusplus
}
#endif

#endif // LLB_MINSKY_REG_H
