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

#ifndef COWRIE_QUARANTINE_PROPAGATED
#define COWRIE_QUARANTINE_PROPAGATED              0u
#define COWRIE_QUARANTINE_LEVEL1_ATTENTION        1u
#define COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE 2u
#endif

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
  // Optional Cowrie v2 provenance (zero-initialized by llb_minsky_spill_store)
  uint8_t  cowrie_cid[34];
  uint8_t  cowrie_authority;
  uint64_t cwwal_seq;
  uint8_t  has_cowrie_meta;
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

  // Two-Level Physical Quarantine taint tracking (bit r => R[r] tainted)
  uint32_t R_taint_mask;
  uint32_t R_taint_stack[LLB_MINSKY_MAX_FRAMES];
  uint8_t  frame_tainted[LLB_MINSKY_MAX_FRAMES];
  uint8_t  root_tainted;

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
  vm->R_taint_mask         = 0u;
  memset(vm->R_taint_stack, 0, sizeof(vm->R_taint_stack));
  memset(vm->frame_tainted, 0, sizeof(vm->frame_tainted));
  vm->root_tainted         = 0u;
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

static inline int llb_minsky_active_frame_tainted(const LlbMinskyVM* vm) {
  if (!vm) return 0;
  if (vm->sp > 0 && vm->sp <= LLB_MINSKY_MAX_FRAMES) {
    return vm->frame_tainted[vm->sp - 1] != 0u;
  }
  return vm->root_tainted != 0u;
}

static inline int llb_minsky_set(LlbMinskyVM* vm, int reg, int64_t val) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg)) return LLB_MR_ERR_BAD_REG;
  vm->R[reg] = val;
  if (llb_minsky_active_frame_tainted(vm)) {
    vm->R_taint_mask |= (1u << (unsigned)reg);
  }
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
  if (llb_minsky_active_frame_tainted(vm)) {
    vm->R_taint_mask |= (1u << (unsigned)reg);
  }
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
    if (llb_minsky_active_frame_tainted(vm)) {
      vm->R_taint_mask |= (1u << (unsigned)reg);
    }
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
  if (((vm->R_taint_mask >> (unsigned)src) & 1u) != 0u || llb_minsky_active_frame_tainted(vm)) {
    vm->R_taint_mask |= (1u << (unsigned)dst);
  }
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
  if (llb_minsky_active_frame_tainted(vm)) {
    vm->R_taint_mask |= (1u << (unsigned)dst);
  }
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
  if (((vm->R_taint_mask >> (unsigned)src) & 1u) != 0u || llb_minsky_active_frame_tainted(vm)) {
    vm->R_taint_mask |= (1u << (unsigned)dst);
  }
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
  if (llb_minsky_active_frame_tainted(vm)) {
    vm->R_taint_mask |= (1u << (unsigned)dst);
  }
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
  memcpy(f->saved_regs, vm->R, sizeof(f->saved_regs));
  vm->R_taint_stack[vm->sp] = vm->R_taint_mask;
  vm->frame_tainted[vm->sp] = 0u;
  vm->sp++;
  vm->total_pushes++;
  vm->ops_executed++;
  return LLB_MR_OK;
}

// ---- Two-Level Physical Quarantine Helpers (Cowrie v2 Seam) -----------------
static inline int llb_minsky_vm_taint_reg(LlbMinskyVM* vm, int reg) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (!llb_minsky_reg_valid(reg)) return LLB_MR_ERR_BAD_REG;
  vm->R_taint_mask |= (1u << (unsigned)reg);
  return LLB_MR_OK;
}

static inline int llb_minsky_vm_mark_frame_tainted(LlbMinskyVM* vm) {
  if (!vm) return LLB_MR_ERR_ARG;
  if (vm->sp > 0 && vm->sp <= LLB_MINSKY_MAX_FRAMES) {
    vm->frame_tainted[vm->sp - 1] = 1u;
  } else {
    vm->root_tainted = 1u;
  }
  return LLB_MR_OK;
}

// Evaluate Two-Level Physical Quarantine for the active top frame (vm->sp - 1) BEFORE llb_minsky_meta_pop:
//   - Any newly tainted register outside callee_save_mask, or any already-tainted register outside
//     callee_save_mask whose value was mutated during the child frame, forces regs_clean = 0.
//   - If (cap_empty && regs_clean && world_clean): physically restores R[r] for callee_save_mask,
//     restores R_taint_mask from R_taint_stack[top], clears frame_tainted[top], and returns
//     COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE (2) iff (budget_isolated && handle_opaque),
//     else COWRIE_QUARANTINE_LEVEL1_ATTENTION (1).
//   - Otherwise propagates taint into parent frame (frame_tainted[top-1] or root_tainted),
//     preserves sticky R_taint_mask union, and returns COWRIE_QUARANTINE_PROPAGATED (0).
static inline int llb_minsky_vm_pop_quarantine_verdict(
    LlbMinskyVM* vm, uint32_t callee_save_mask,
    int cap_empty, int world_clean, int budget_isolated, int handle_opaque) {
  if (!vm || vm->sp <= 0 || vm->sp > LLB_MINSKY_MAX_FRAMES) {
    return (int)COWRIE_QUARANTINE_PROPAGATED;
  }
  int idx = vm->sp - 1;
  const LlbMinskyFrameMeta* f = &vm->frames[idx];
  uint32_t saved_taint  = vm->R_taint_stack[idx];
  uint32_t exposed_mask = ~callee_save_mask;
  uint32_t newly_tainted = vm->R_taint_mask & ~saved_taint;

  int regs_clean = 1;
  if ((newly_tainted & exposed_mask) != 0u) {
    regs_clean = 0;
  }
  for (int r = 0; r < LLB_MINSKY_NUM_REGS; r++) {
    if (((exposed_mask >> (unsigned)r) & 1u) == 0u) continue;
    if (vm->R[r] != f->saved_regs[r] &&
        ((((vm->R_taint_mask >> (unsigned)r) & 1u) != 0u) || vm->frame_tainted[idx] != 0u)) {
      regs_clean = 0;
      vm->R_taint_mask |= (1u << (unsigned)r);
    }
  }

  if (cap_empty && regs_clean && world_clean) {
    if (callee_save_mask != 0u) {
      for (int r = 0; r < LLB_MINSKY_NUM_REGS; r++) {
        if (((callee_save_mask >> (unsigned)r) & 1u) != 0u) {
          vm->R[r] = f->saved_regs[r];
        }
      }
    }
    vm->R_taint_mask       = saved_taint;
    vm->frame_tainted[idx] = 0u;
    return (budget_isolated && handle_opaque)
        ? (int)COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE
        : (int)COWRIE_QUARANTINE_LEVEL1_ATTENTION;
  }

  // Quarantine failed -> propagate taint monotonically into parent frame
  if (vm->frame_tainted[idx] != 0u || newly_tainted != 0u || !regs_clean) {
    if (idx > 0) vm->frame_tainted[idx - 1] = 1u;
    else         vm->root_tainted = 1u;
  }
  vm->R_taint_mask |= saved_taint;
  vm->frame_tainted[idx] = 0u;
  return (int)COWRIE_QUARANTINE_PROPAGATED;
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
  // Fail-closed: if caller popped without clearing frame_tainted via pop_quarantine_verdict,
  // propagate child taint monotonically into parent frame.
  if (vm->frame_tainted[vm->sp] != 0u) {
    if (vm->sp > 0) vm->frame_tainted[vm->sp - 1] = 1u;
    else            vm->root_tainted = 1u;
    vm->frame_tainted[vm->sp] = 0u;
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
  memset(e, 0, sizeof(*e));
  e->handle    = handle;
  e->saved_pos = saved_pos;
  e->offset    = off;
  e->length    = (uint32_t)n_tokens;
  e->tag       = tag;

  vm->total_spilled_tokens += (uint64_t)n_tokens;
  if (dst_reg >= 0) {
    vm->R[dst_reg] = handle;
    if (llb_minsky_active_frame_tainted(vm)) {
      vm->R_taint_mask |= (1u << (unsigned)dst_reg);
    }
  }
  if (out_handle) *out_handle = handle;
  vm->ops_executed++;
  return LLB_MR_OK;
}

static inline int llb_minsky_vm_spill_bind_cowrie(
    LlbMinskyVM* vm, int64_t handle, const uint8_t cid_34[34],
    uint8_t authority, uint64_t cwwal_seq) {
  if (!vm || !cid_34) return LLB_MR_ERR_ARG;
  if (handle <= 0) return LLB_MR_ERR_BAD_HANDLE;
  uint64_t idx = (uint64_t)(handle - 1);
  if (idx >= (uint64_t)vm->spill_entry_len) return LLB_MR_ERR_BAD_HANDLE;
  LlbMinskySpillEntry* e = &vm->spill_entries[idx];
  if (e->handle != handle) return LLB_MR_ERR_BAD_HANDLE;
  memcpy(e->cowrie_cid, cid_34, 34u);
  e->cowrie_authority = authority;
  e->cwwal_seq        = cwwal_seq;
  e->has_cowrie_meta  = 1u;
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

// ---- Compressed GDN Snapshot Formats & Pure-C11 Reference Math (Zero -lm) ---
typedef enum {
  Q4_MINSKY_SNAP_FP32 = 0,  // Bit-exact FP32 gdn_S + FP32 gdn_conv_hist (~64.25 MiB/frame)
  Q4_MINSKY_SNAP_FP16 = 1,  // FP16 gdn_S + FP16 gdn_conv_hist (~32.38 MiB/frame, 1.98x smaller)
  Q4_MINSKY_SNAP_Q8_0 = 2   // Split-plane Q8_0 gdn_S (34B/32) + FP16 gdn_conv_hist (~18.32 MiB/frame, 3.51x smaller)
} Q4MinskySnapFmt;

static inline int q4_minsky_snap_fmt_valid(Q4MinskySnapFmt fmt) {
  return fmt == Q4_MINSKY_SNAP_FP32 || fmt == Q4_MINSKY_SNAP_FP16 || fmt == Q4_MINSKY_SNAP_Q8_0;
}

static inline const char* q4_minsky_snap_fmt_name(Q4MinskySnapFmt fmt) {
  switch (fmt) {
    case Q4_MINSKY_SNAP_FP32: return "fp32";
    case Q4_MINSKY_SNAP_FP16: return "fp16";
    case Q4_MINSKY_SNAP_Q8_0: return "q8_0";
    default: return "unknown";
  }
}

static inline int q4_minsky_snap_fmt_parse(const char* s, Q4MinskySnapFmt* out_fmt) {
  if (!s || !out_fmt) return LLB_MR_ERR_ARG;
  if (strcmp(s, "fp32") == 0) { *out_fmt = Q4_MINSKY_SNAP_FP32; return LLB_MR_OK; }
  if (strcmp(s, "fp16") == 0) { *out_fmt = Q4_MINSKY_SNAP_FP16; return LLB_MR_OK; }
  if (strcmp(s, "q8_0") == 0) { *out_fmt = Q4_MINSKY_SNAP_Q8_0; return LLB_MR_OK; }
  return LLB_MR_ERR_ARG;
}

static inline int llb_minsky_align256_checked(size_t n, size_t* out) {
  if (!out) return LLB_MR_ERR_ARG;
  if (n > SIZE_MAX - 255u) return LLB_MR_ERR_OVERFLOW;
  *out = (n + 255u) & ~(size_t)255u;
  return LLB_MR_OK;
}

// Per-layer packed byte size for split-plane block-32 Q8_0 (34 bytes per 32 floats: 32*i8 + 1*u16 f16 scale).
static inline int llb_minsky_q8_0_layer_bytes(size_t n_elems, size_t* out_bytes) {
  if (!out_bytes) return LLB_MR_ERR_ARG;
  if (n_elems == 0u) { *out_bytes = 0u; return LLB_MR_OK; }
  if (n_elems > SIZE_MAX - 31u) return LLB_MR_ERR_OVERFLOW;
  size_t nblk = (n_elems + 31u) / 32u;
  if (nblk > SIZE_MAX / 34u) return LLB_MR_ERR_OVERFLOW;
  *out_bytes = nblk * 34u;
  return LLB_MR_OK;
}

// Pure-C11 IEEE-754 binary32 -> binary16 (round-to-nearest-even, finite clamp [-65504, 65504], NaN -> 0).
// Matches CUDA q4_snap_clamp_f16 + q4_f2h bit-for-bit across all finite/Inf/NaN inputs.
static inline uint16_t llb_minsky_f32_to_f16_bits(float f) {
  uint32_t u = 0u;
  memcpy(&u, &f, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t exp  = (u >> 23) & 0xffu;
  uint32_t mant = u & 0x007fffffu;
  if (exp == 0xffu) {
    if (mant != 0u) return 0u;
    return (uint16_t)(sign | 0x7bffu);
  }
  int32_t e = (int32_t)exp - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7bffu);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    uint32_t m        = mant | 0x00800000u;
    uint32_t shift    = (uint32_t)(14 - e);
    uint32_t low_mask = (1u << shift) - 1u;
    uint32_t half_bit = 1u << (shift - 1u);
    uint32_t frac     = m >> shift;
    uint32_t rem      = m & low_mask;
    if (rem > half_bit || (rem == half_bit && (frac & 1u) != 0u)) frac++;
    return (uint16_t)(sign | frac);
  }
  uint32_t frac = mant >> 13;
  uint32_t rem  = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u) != 0u)) {
    frac++;
    if (frac == 0x0400u) {
      frac = 0u;
      e++;
      if (e >= 31) return (uint16_t)(sign | 0x7bffu);
    }
  }
  return (uint16_t)(sign | ((uint32_t)e << 10) | frac);
}

static inline float llb_minsky_f16_bits_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
  uint32_t mant = (uint32_t)(h & 0x03ffu);
  uint32_t u = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        e--;
      }
      mant &= 0x03ffu;
      u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline float llb_minsky_sanitize_q8_f32(float v) {
  uint32_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u) {
    if ((bits & 0x007fffffu) != 0u) return 0.0f;
    return (bits & 0x80000000u) ? -8319008.0f : 8319008.0f;
  }
  return v;
}

static inline int llb_minsky_round_clamp_i8(float x) {
  if (!(x == x)) return 0;
  if (x >= 127.0f) return 127;
  if (x <= -127.0f) return -127;
  return (x >= 0.0f) ? (int)(x + 0.5f) : -(int)(-x + 0.5f);
}

static inline int llb_minsky_snap_pack_f16_cpu(const float* src, uint16_t* dst, size_t n_elems) {
  if (n_elems > 0u && (!src || !dst)) return LLB_MR_ERR_ARG;
  for (size_t i = 0u; i < n_elems; i++) {
    dst[i] = llb_minsky_f32_to_f16_bits(src[i]);
  }
  return LLB_MR_OK;
}

static inline int llb_minsky_snap_unpack_f16_cpu(const uint16_t* src, float* dst, size_t n_elems) {
  if (n_elems > 0u && (!src || !dst)) return LLB_MR_ERR_ARG;
  for (size_t i = 0u; i < n_elems; i++) {
    dst[i] = llb_minsky_f16_bits_to_f32(src[i]);
  }
  return LLB_MR_OK;
}

// CPU reference matching CUDA q4_gdn_snap_pack_q8_0 / q4_gdn_snap_unpack_q8_0 exactly.
// Layout: int8_t qs[nblk * 32] followed by uint16_t scales[nblk].
static inline int llb_minsky_snap_pack_q8_0_cpu(const float* src, uint8_t* dst,
                                                size_t n_elems, size_t dst_cap) {
  if (n_elems == 0u) return LLB_MR_OK;
  if (!src || !dst) return LLB_MR_ERR_ARG;
  size_t need = 0u;
  int rc = llb_minsky_q8_0_layer_bytes(n_elems, &need);
  if (rc != LLB_MR_OK) return rc;
  if (dst_cap < need) return LLB_MR_ERR_ARG;

  size_t nblk = (n_elems + 31u) / 32u;
  uint8_t* qs_base = dst;
  uint8_t* sc_base = dst + nblk * 32u;
  for (size_t b = 0u; b < nblk; b++) {
    float vals[32];
    float amax = 0.0f;
    for (size_t l = 0u; l < 32u; l++) {
      size_t idx = b * 32u + l;
      float v = (idx < n_elems) ? llb_minsky_sanitize_q8_f32(src[idx]) : 0.0f;
      vals[l] = v;
      float av = (v < 0.0f) ? -v : v;
      if (av > amax) amax = av;
    }
    float d_raw = amax * (1.0f / 127.0f);
    if (d_raw > 65504.0f) d_raw = 65504.0f;
    uint16_t d_h = llb_minsky_f32_to_f16_bits(d_raw);
    float d_eff  = llb_minsky_f16_bits_to_f32(d_h);
    for (size_t l = 0u; l < 32u; l++) {
      int q = (d_eff > 0.0f) ? llb_minsky_round_clamp_i8(vals[l] / d_eff) : 0;
      qs_base[b * 32u + l] = (uint8_t)(int8_t)q;
    }
    memcpy(sc_base + b * 2u, &d_h, sizeof(d_h));
  }
  return LLB_MR_OK;
}

static inline int llb_minsky_snap_unpack_q8_0_cpu(const uint8_t* src, float* dst,
                                                  size_t n_elems, size_t src_cap) {
  if (n_elems == 0u) return LLB_MR_OK;
  if (!src || !dst) return LLB_MR_ERR_ARG;
  size_t need = 0u;
  int rc = llb_minsky_q8_0_layer_bytes(n_elems, &need);
  if (rc != LLB_MR_OK) return rc;
  if (src_cap < need) return LLB_MR_ERR_ARG;

  size_t nblk = (n_elems + 31u) / 32u;
  const uint8_t* qs_base = src;
  const uint8_t* sc_base = src + nblk * 32u;
  for (size_t b = 0u; b < nblk; b++) {
    uint16_t d_h = 0u;
    memcpy(&d_h, sc_base + b * 2u, sizeof(d_h));
    float d = llb_minsky_f16_bits_to_f32(d_h);
    for (size_t l = 0u; l < 32u; l++) {
      size_t idx = b * 32u + l;
      if (idx < n_elems) {
        int8_t q = (int8_t)qs_base[b * 32u + l];
        dst[idx] = d * (float)q;
      }
    }
  }
  return LLB_MR_OK;
}

// ============================================================================
// Qwen4 Hybrid Stack-Frame Snapshot Engine (CUDA, compiled ONLY inside llb_qwen4.h)
// ============================================================================
#ifdef LLB_QWEN4_H

typedef enum {
  Q4_MINSKY_TIER_VRAM = 0,  // VRAM-resident snapshots (cuMemcpyDtoDAsync / CUDA pack-unpack)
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
  int             initialized;
  Q4MinskyTier    tier;
  Q4MinskySnapFmt snap_fmt;
  int             max_depth;
  int             depth;

  // Model-derived layer maps & exact state byte geometry
  int           n_gdn;
  int           gdn_layers[Q4_MAX_LAYERS];
  int           n_qsa;
  int           qsa_layers[Q4_MAX_LAYERS];
  int           ple_layer;
  int           kpool;

  size_t        gdn_S_elems;
  size_t        gdn_conv_elems;
  size_t        gdn_S_bytes;            // raw FP32 bytes per GDN layer
  size_t        gdn_conv_bytes;         // raw FP32 bytes per GDN layer
  size_t        gdn_S_packed_bytes;     // packed bytes per GDN layer (256B aligned)
  size_t        gdn_conv_packed_bytes;  // packed bytes per GDN layer (256B aligned)
  size_t        ple_conv_bytes;
  size_t        idx_pool_blk_bytes;

  size_t        off_gdn_S;
  size_t        off_gdn_conv;
  size_t        off_ple_conv;
  size_t        off_idx_pool;
  size_t        bytes_per_frame;

  // Batched GPU pointer tables & single-layer HOST staging buffer (allocated only when snap_fmt != FP32)
  CUdeviceptr   d_gdn_S_ptrs;
  CUdeviceptr   d_gdn_conv_ptrs;
  CUdeviceptr   d_stage;
  size_t        d_stage_bytes;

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

static inline size_t q4_minsky_frame_bytes_for(const Q4Runtime* rt, Q4MinskySnapFmt snap_fmt) {
  if (!rt || !q4_minsky_snap_fmt_valid(snap_fmt)) return 0u;
  const Q4HParams* hp = &rt->meta.hp;
  if (hp->ssm_dt_rank < 0 || hp->ssm_d_state < 0 || hp->ssm_n_group < 0 ||
      hp->ssm_d_inner < 0 || hp->hc_count < 0 || hp->n_embd < 0 || hp->idx_head_dim < 0) {
    return 0u;
  }
  int n_gdn = 0, n_qsa = 0, has_ple = 0;
  for (int il = 0; il < hp->n_layer && il < Q4_MAX_LAYERS; il++) {
    const Q4LayerDev* L = &rt->layers[il];
    if (L->is_recr && L->gdn_S && L->gdn_conv_hist) n_gdn++;
    else if (!L->is_recr && L->idx_pool_cache) n_qsa++;
    if (L->is_ple && L->ple_conv_hist) has_ple = 1;
  }
  size_t gdn_S_elems    = (size_t)hp->ssm_dt_rank * (size_t)hp->ssm_d_state * (size_t)hp->ssm_d_state;
  size_t conv_dim       = (size_t)hp->ssm_n_group * (size_t)hp->ssm_d_state * 2u + (size_t)hp->ssm_d_inner;
  size_t gdn_conv_elems = 4u * conv_dim;

  size_t gdn_S_pk = 0u, gdn_conv_pk = 0u;
  if (snap_fmt == Q4_MINSKY_SNAP_FP32) {
    gdn_S_pk    = gdn_S_elems * sizeof(float);
    gdn_conv_pk = gdn_conv_elems * sizeof(float);
  } else if (snap_fmt == Q4_MINSKY_SNAP_FP16) {
    gdn_S_pk    = q4_minsky_align256(gdn_S_elems * sizeof(uint16_t));
    gdn_conv_pk = q4_minsky_align256(gdn_conv_elems * sizeof(uint16_t));
  } else {
    size_t raw_q8 = 0u;
    if (llb_minsky_q8_0_layer_bytes(gdn_S_elems, &raw_q8) != LLB_MR_OK) return 0u;
    gdn_S_pk    = q4_minsky_align256(raw_q8);
    gdn_conv_pk = q4_minsky_align256(gdn_conv_elems * sizeof(uint16_t));
  }
  size_t ple_b = has_ple ? (16u * (size_t)hp->hc_count * (size_t)hp->n_embd * sizeof(float)) : 0u;
  size_t idx_b = (n_qsa > 0 && hp->idx_head_dim > 0) ? ((size_t)hp->idx_head_dim * sizeof(float)) : 0u;

  size_t off = 0u;
  off = q4_minsky_align256(off + (size_t)n_gdn * gdn_S_pk);
  off = q4_minsky_align256(off + (size_t)n_gdn * gdn_conv_pk);
  off = q4_minsky_align256(off + ple_b);
  off = q4_minsky_align256(off + (size_t)n_qsa * idx_b);
  return off;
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
  if (st->d_gdn_S_ptrs)    { cuMemFree(st->d_gdn_S_ptrs);    st->d_gdn_S_ptrs = 0; }
  if (st->d_gdn_conv_ptrs) { cuMemFree(st->d_gdn_conv_ptrs); st->d_gdn_conv_ptrs = 0; }
  if (st->d_stage)         { cuMemFree(st->d_stage);         st->d_stage = 0; }
  llb_minsky_vm_free(&st->vm);
  memset(st, 0, sizeof(*st));
}

static inline int q4_minsky_stack_init_ex(Q4MinskyStack* st, const Q4Runtime* rt,
                                          int max_depth, Q4MinskyTier tier,
                                          Q4MinskySnapFmt snap_fmt) {
  if (!st || !rt) return LLB_MR_ERR_ARG;
  if (rt->mtp_ready) return LLB_MR_ERR_ARG; // Fail closed: blk.40 MTP state not snapshotted
  if (max_depth <= 0 || max_depth > LLB_MINSKY_MAX_FRAMES) return LLB_MR_ERR_ARG;
  if (tier != Q4_MINSKY_TIER_VRAM && tier != Q4_MINSKY_TIER_HOST) return LLB_MR_ERR_ARG;
  if (!q4_minsky_snap_fmt_valid(snap_fmt)) return LLB_MR_ERR_ARG;

  if (snap_fmt == Q4_MINSKY_SNAP_FP16) {
    if (!rt->qc.fn_gdn_snap_pack_f16 || !rt->qc.fn_gdn_snap_unpack_f16) return LLB_MR_ERR_CUDA;
  } else if (snap_fmt == Q4_MINSKY_SNAP_Q8_0) {
    if (!rt->qc.fn_gdn_snap_pack_q8_0 || !rt->qc.fn_gdn_snap_unpack_q8_0 ||
        !rt->qc.fn_gdn_snap_pack_f16  || !rt->qc.fn_gdn_snap_unpack_f16) {
      return LLB_MR_ERR_CUDA;
    }
  }

  memset(st, 0, sizeof(*st));
  llb_minsky_vm_init(&st->vm);
  st->tier      = tier;
  st->snap_fmt  = snap_fmt;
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
  st->gdn_S_elems        = (size_t)hp->ssm_dt_rank * (size_t)hp->ssm_d_state * (size_t)hp->ssm_d_state;
  st->gdn_conv_elems     = 4u * conv_dim;
  st->gdn_S_bytes        = st->gdn_S_elems * sizeof(float);
  st->gdn_conv_bytes     = st->gdn_conv_elems * sizeof(float);
  st->ple_conv_bytes     = (st->ple_layer >= 0) ? (16u * (size_t)hp->hc_count * (size_t)hp->n_embd * sizeof(float)) : 0u;
  st->idx_pool_blk_bytes = (st->n_qsa > 0 && hp->idx_head_dim > 0) ? ((size_t)hp->idx_head_dim * sizeof(float)) : 0u;

  if (snap_fmt == Q4_MINSKY_SNAP_FP32) {
    st->gdn_S_packed_bytes    = st->gdn_S_bytes;
    st->gdn_conv_packed_bytes = st->gdn_conv_bytes;
  } else if (snap_fmt == Q4_MINSKY_SNAP_FP16) {
    st->gdn_S_packed_bytes    = q4_minsky_align256(st->gdn_S_elems * sizeof(uint16_t));
    st->gdn_conv_packed_bytes = q4_minsky_align256(st->gdn_conv_elems * sizeof(uint16_t));
  } else {
    size_t raw_q8 = 0u;
    if (llb_minsky_q8_0_layer_bytes(st->gdn_S_elems, &raw_q8) != LLB_MR_OK) {
      q4_minsky_stack_free(st);
      return LLB_MR_ERR_OVERFLOW;
    }
    st->gdn_S_packed_bytes    = q4_minsky_align256(raw_q8);
    st->gdn_conv_packed_bytes = q4_minsky_align256(st->gdn_conv_elems * sizeof(uint16_t));
  }

  if (snap_fmt != Q4_MINSKY_SNAP_FP32) {
    if (st->gdn_S_elems > (size_t)UINT32_MAX || st->gdn_conv_elems > (size_t)UINT32_MAX ||
        st->gdn_S_packed_bytes > (size_t)UINT32_MAX || st->gdn_conv_packed_bytes > (size_t)UINT32_MAX) {
      q4_minsky_stack_free(st);
      return LLB_MR_ERR_OVERFLOW;
    }
  }

  size_t off = 0u;
  st->off_gdn_S    = off; off = q4_minsky_align256(off + (size_t)st->n_gdn * st->gdn_S_packed_bytes);
  st->off_gdn_conv = off; off = q4_minsky_align256(off + (size_t)st->n_gdn * st->gdn_conv_packed_bytes);
  st->off_ple_conv = off; off = q4_minsky_align256(off + st->ple_conv_bytes);
  st->off_idx_pool = off; off = q4_minsky_align256(off + (size_t)st->n_qsa * st->idx_pool_blk_bytes);
  st->bytes_per_frame = off;

  if (st->bytes_per_frame == 0u) {
    q4_minsky_stack_free(st);
    return LLB_MR_ERR_ARG;
  }

  // Allocate batched device pointer tables (480 B) and single-layer HOST staging (<= 1 MiB) for compressed modes
  if (snap_fmt != Q4_MINSKY_SNAP_FP32 && st->n_gdn > 0) {
    uint64_t h_s_ptrs[Q4_MAX_LAYERS];
    uint64_t h_c_ptrs[Q4_MAX_LAYERS];
    for (int i = 0; i < st->n_gdn; i++) {
      const Q4LayerDev* L = &rt->layers[st->gdn_layers[i]];
      h_s_ptrs[i] = (uint64_t)L->gdn_S;
      h_c_ptrs[i] = (uint64_t)L->gdn_conv_hist;
    }
    size_t ptr_b = (size_t)st->n_gdn * sizeof(uint64_t);
    if (cuMemAlloc(&st->d_gdn_S_ptrs, ptr_b) != CUDA_SUCCESS ||
        cuMemAlloc(&st->d_gdn_conv_ptrs, ptr_b) != CUDA_SUCCESS ||
        cuMemcpyHtoD(st->d_gdn_S_ptrs, h_s_ptrs, ptr_b) != CUDA_SUCCESS ||
        cuMemcpyHtoD(st->d_gdn_conv_ptrs, h_c_ptrs, ptr_b) != CUDA_SUCCESS) {
      q4_minsky_stack_free(st);
      return LLB_MR_ERR_OOM;
    }
    if (tier == Q4_MINSKY_TIER_HOST) {
      size_t stg_b = (st->gdn_S_packed_bytes > st->gdn_conv_packed_bytes)
                     ? st->gdn_S_packed_bytes : st->gdn_conv_packed_bytes;
      if (cuMemAlloc(&st->d_stage, stg_b) != CUDA_SUCCESS || !st->d_stage) {
        q4_minsky_stack_free(st);
        return LLB_MR_ERR_OOM;
      }
      st->d_stage_bytes = stg_b;
    }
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

static inline int q4_minsky_stack_init(Q4MinskyStack* st, const Q4Runtime* rt,
                                       int max_depth, Q4MinskyTier tier) {
  return q4_minsky_stack_init_ex(st, rt, max_depth, tier, Q4_MINSKY_SNAP_FP32);
}

static inline CUresult q4_minsky_launch_pack_f16(const Q4Runtime* rt, CUdeviceptr d_src_ptrs,
                                                 CUdeviceptr d_dst_base, uint32_t n_elems,
                                                 uint32_t dst_stride_elems, uint32_t n_layers,
                                                 CUstream stream) {
  if (n_elems == 0u || n_layers == 0u) return CUDA_SUCCESS;
  unsigned gx = (unsigned)((n_elems + 1023u) / 1024u);
  void* args[] = { &d_src_ptrs, &d_dst_base, &n_elems, &dst_stride_elems, &n_layers };
  return cuLaunchKernel(rt->qc.fn_gdn_snap_pack_f16, gx, (unsigned)n_layers, 1u,
                        256u, 1u, 1u, 0u, stream, args, NULL);
}

static inline CUresult q4_minsky_launch_unpack_f16(const Q4Runtime* rt, CUdeviceptr d_src_base,
                                                   CUdeviceptr d_dst_ptrs, uint32_t n_elems,
                                                   uint32_t src_stride_elems, uint32_t n_layers,
                                                   CUstream stream) {
  if (n_elems == 0u || n_layers == 0u) return CUDA_SUCCESS;
  unsigned gx = (unsigned)((n_elems + 1023u) / 1024u);
  void* args[] = { &d_src_base, &d_dst_ptrs, &n_elems, &src_stride_elems, &n_layers };
  return cuLaunchKernel(rt->qc.fn_gdn_snap_unpack_f16, gx, (unsigned)n_layers, 1u,
                        256u, 1u, 1u, 0u, stream, args, NULL);
}

static inline CUresult q4_minsky_launch_pack_q8_0(const Q4Runtime* rt, CUdeviceptr d_src_ptrs,
                                                  CUdeviceptr d_dst_base, uint32_t n_elems,
                                                  uint32_t dst_stride_bytes, uint32_t n_layers,
                                                  CUstream stream) {
  if (n_elems == 0u || n_layers == 0u) return CUDA_SUCCESS;
  uint32_t nblk = (n_elems + 31u) >> 5;
  unsigned gx = (unsigned)((nblk + 7u) >> 3);
  void* args[] = { &d_src_ptrs, &d_dst_base, &n_elems, &dst_stride_bytes, &n_layers };
  return cuLaunchKernel(rt->qc.fn_gdn_snap_pack_q8_0, gx, (unsigned)n_layers, 1u,
                        256u, 1u, 1u, 0u, stream, args, NULL);
}

static inline CUresult q4_minsky_launch_unpack_q8_0(const Q4Runtime* rt, CUdeviceptr d_src_base,
                                                    CUdeviceptr d_dst_ptrs, uint32_t n_elems,
                                                    uint32_t src_stride_bytes, uint32_t n_layers,
                                                    CUstream stream) {
  if (n_elems == 0u || n_layers == 0u) return CUDA_SUCCESS;
  uint32_t nblk = (n_elems + 31u) >> 5;
  unsigned gx = (unsigned)((nblk + 7u) >> 3);
  void* args[] = { &d_src_base, &d_dst_ptrs, &n_elems, &src_stride_bytes, &n_layers };
  return cuLaunchKernel(rt->qc.fn_gdn_snap_unpack_q8_0, gx, (unsigned)n_layers, 1u,
                        256u, 1u, 1u, 0u, stream, args, NULL);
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
    if (st->snap_fmt == Q4_MINSKY_SNAP_FP32) {
      for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
        const Q4LayerDev* L = &rt->layers[st->gdn_layers[i]];
        cr = cuMemcpyDtoDAsync(slot->d_buf + st->off_gdn_S + (size_t)i * st->gdn_S_bytes,
                               L->gdn_S, st->gdn_S_bytes, stream);
        if (cr == CUDA_SUCCESS) {
          cr = cuMemcpyDtoDAsync(slot->d_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_bytes,
                                 L->gdn_conv_hist, st->gdn_conv_bytes, stream);
        }
      }
    } else if (st->n_gdn > 0) {
      uint32_t s_elems   = (uint32_t)st->gdn_S_elems;
      uint32_t c_elems   = (uint32_t)st->gdn_conv_elems;
      uint32_t c_stride  = (uint32_t)(st->gdn_conv_packed_bytes / sizeof(uint16_t));
      uint32_t n_ly      = (uint32_t)st->n_gdn;
      if (st->snap_fmt == Q4_MINSKY_SNAP_FP16) {
        uint32_t s_stride = (uint32_t)(st->gdn_S_packed_bytes / sizeof(uint16_t));
        cr = q4_minsky_launch_pack_f16(rt, st->d_gdn_S_ptrs, slot->d_buf + st->off_gdn_S,
                                       s_elems, s_stride, n_ly, stream);
      } else {
        uint32_t s_stride = (uint32_t)st->gdn_S_packed_bytes;
        cr = q4_minsky_launch_pack_q8_0(rt, st->d_gdn_S_ptrs, slot->d_buf + st->off_gdn_S,
                                        s_elems, s_stride, n_ly, stream);
      }
      if (cr == CUDA_SUCCESS) {
        cr = q4_minsky_launch_pack_f16(rt, st->d_gdn_conv_ptrs, slot->d_buf + st->off_gdn_conv,
                                       c_elems, c_stride, n_ly, stream);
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
    if (st->snap_fmt == Q4_MINSKY_SNAP_FP32) {
      for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
        const Q4LayerDev* L = &rt->layers[st->gdn_layers[i]];
        cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_gdn_S + (size_t)i * st->gdn_S_bytes,
                               L->gdn_S, st->gdn_S_bytes, stream);
        if (cr == CUDA_SUCCESS) {
          cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_bytes,
                                 L->gdn_conv_hist, st->gdn_conv_bytes, stream);
        }
      }
    } else if (st->n_gdn > 0) {
      uint32_t s_elems  = (uint32_t)st->gdn_S_elems;
      uint32_t c_elems  = (uint32_t)st->gdn_conv_elems;
      uint32_t c_stride = (uint32_t)(st->gdn_conv_packed_bytes / sizeof(uint16_t));
      for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
        CUdeviceptr p_s = st->d_gdn_S_ptrs + (size_t)i * sizeof(uint64_t);
        if (st->snap_fmt == Q4_MINSKY_SNAP_FP16) {
          uint32_t s_stride = (uint32_t)(st->gdn_S_packed_bytes / sizeof(uint16_t));
          cr = q4_minsky_launch_pack_f16(rt, p_s, st->d_stage, s_elems, s_stride, 1u, stream);
        } else {
          uint32_t s_stride = (uint32_t)st->gdn_S_packed_bytes;
          cr = q4_minsky_launch_pack_q8_0(rt, p_s, st->d_stage, s_elems, s_stride, 1u, stream);
        }
        if (cr == CUDA_SUCCESS) {
          cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_gdn_S + (size_t)i * st->gdn_S_packed_bytes,
                                 st->d_stage, st->gdn_S_packed_bytes, stream);
        }
      }
      for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
        CUdeviceptr p_c = st->d_gdn_conv_ptrs + (size_t)i * sizeof(uint64_t);
        cr = q4_minsky_launch_pack_f16(rt, p_c, st->d_stage, c_elems, c_stride, 1u, stream);
        if (cr == CUDA_SUCCESS) {
          cr = cuMemcpyDtoHAsync(slot->h_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_packed_bytes,
                                 st->d_stage, st->gdn_conv_packed_bytes, stream);
        }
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
    if (st->snap_fmt == Q4_MINSKY_SNAP_FP32) {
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
    } else if (st->n_gdn > 0) {
      uint32_t s_elems  = (uint32_t)st->gdn_S_elems;
      uint32_t c_elems  = (uint32_t)st->gdn_conv_elems;
      uint32_t c_stride = (uint32_t)(st->gdn_conv_packed_bytes / sizeof(uint16_t));
      uint32_t n_ly     = (uint32_t)st->n_gdn;
      if (st->snap_fmt == Q4_MINSKY_SNAP_FP16) {
        uint32_t s_stride = (uint32_t)(st->gdn_S_packed_bytes / sizeof(uint16_t));
        cr = q4_minsky_launch_unpack_f16(rt, slot->d_buf + st->off_gdn_S, st->d_gdn_S_ptrs,
                                         s_elems, s_stride, n_ly, stream);
      } else {
        uint32_t s_stride = (uint32_t)st->gdn_S_packed_bytes;
        cr = q4_minsky_launch_unpack_q8_0(rt, slot->d_buf + st->off_gdn_S, st->d_gdn_S_ptrs,
                                          s_elems, s_stride, n_ly, stream);
      }
      if (cr == CUDA_SUCCESS) {
        cr = q4_minsky_launch_unpack_f16(rt, slot->d_buf + st->off_gdn_conv, st->d_gdn_conv_ptrs,
                                         c_elems, c_stride, n_ly, stream);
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
    if (st->snap_fmt == Q4_MINSKY_SNAP_FP32) {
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
    } else if (st->n_gdn > 0) {
      uint32_t s_elems  = (uint32_t)st->gdn_S_elems;
      uint32_t c_elems  = (uint32_t)st->gdn_conv_elems;
      uint32_t c_stride = (uint32_t)(st->gdn_conv_packed_bytes / sizeof(uint16_t));
      for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
        CUdeviceptr p_s = st->d_gdn_S_ptrs + (size_t)i * sizeof(uint64_t);
        cr = cuMemcpyHtoDAsync(st->d_stage,
                               slot->h_buf + st->off_gdn_S + (size_t)i * st->gdn_S_packed_bytes,
                               st->gdn_S_packed_bytes, stream);
        if (cr == CUDA_SUCCESS) {
          if (st->snap_fmt == Q4_MINSKY_SNAP_FP16) {
            uint32_t s_stride = (uint32_t)(st->gdn_S_packed_bytes / sizeof(uint16_t));
            cr = q4_minsky_launch_unpack_f16(rt, st->d_stage, p_s, s_elems, s_stride, 1u, stream);
          } else {
            uint32_t s_stride = (uint32_t)st->gdn_S_packed_bytes;
            cr = q4_minsky_launch_unpack_q8_0(rt, st->d_stage, p_s, s_elems, s_stride, 1u, stream);
          }
        }
      }
      for (int i = 0; i < st->n_gdn && cr == CUDA_SUCCESS; i++) {
        CUdeviceptr p_c = st->d_gdn_conv_ptrs + (size_t)i * sizeof(uint64_t);
        cr = cuMemcpyHtoDAsync(st->d_stage,
                               slot->h_buf + st->off_gdn_conv + (size_t)i * st->gdn_conv_packed_bytes,
                               st->gdn_conv_packed_bytes, stream);
        if (cr == CUDA_SUCCESS) {
          cr = q4_minsky_launch_unpack_f16(rt, st->d_stage, p_c, c_elems, c_stride, 1u, stream);
        }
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

static inline int q4_minsky_run_bench_d1_ex(Q4Runtime* rt, Q4MinskyTier tier,
                                            Q4MinskySnapFmt snap_fmt, int n_rounds) {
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
  if (q4_minsky_stack_init_ex(&st, rt, 4, tier, snap_fmt) != LLB_MR_OK) {
    fprintf(stderr, "minsky-bench-d1: ERROR stack_init_ex failed (tier=%d fmt=%s)\n",
            (int)tier, q4_minsky_snap_fmt_name(snap_fmt));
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

static inline int q4_minsky_run_bench_d1(Q4Runtime* rt, Q4MinskyTier tier, int n_rounds) {
  return q4_minsky_run_bench_d1_ex(rt, tier, Q4_MINSKY_SNAP_FP32, n_rounds);
}

// ---- Leg 1: Compressed GDN Snapshot Parity, Drift & Concurrency Drivers -----
static inline void q4_minsky_compare_logits(const float* a, const float* b, int V,
                                            double* out_cos, double* out_kl, double* out_max_diff,
                                            int32_t* out_top_a, int32_t* out_top_b, double* out_margin_a) {
  double dot = 0.0, na = 0.0, nb = 0.0, max_d = 0.0;
  double mx_a = -1e300, mx2_a = -1e300, mx_b = -1e300;
  int32_t ta = 0, tb = 0;
  for (int i = 0; i < V; i++) {
    double va = (double)a[i], vb = (double)b[i];
    double d = fabs(va - vb);
    if (d > max_d) max_d = d;
    dot += va * vb;
    na  += va * va;
    nb  += vb * vb;
    if (va > mx_a) { mx2_a = mx_a; mx_a = va; ta = i; }
    else if (va > mx2_a) { mx2_a = va; }
    if (vb > mx_b) { mx_b = vb; tb = i; }
  }
  double sa = 0.0, sb = 0.0;
  for (int i = 0; i < V; i++) {
    sa += exp((double)a[i] - mx_a);
    sb += exp((double)b[i] - mx_b);
  }
  double lse_a = mx_a + log(sa > 1e-300 ? sa : 1e-300);
  double lse_b = mx_b + log(sb > 1e-300 ? sb : 1e-300);
  double kl = 0.0;
  for (int i = 0; i < V; i++) {
    double log_pa = (double)a[i] - lse_a;
    double log_pb = (double)b[i] - lse_b;
    double pa = exp(log_pa);
    if (pa > 1e-30) kl += pa * (log_pa - log_pb);
  }
  if (kl < 0.0) kl = 0.0;
  if (out_cos)      *out_cos      = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
  if (out_kl)       *out_kl       = kl;
  if (out_max_diff) *out_max_diff = max_d;
  if (out_top_a)    *out_top_a    = ta;
  if (out_top_b)    *out_top_b    = tb;
  if (out_margin_a) *out_margin_a = mx_a - mx2_a;
}

static inline int q4_minsky_compress_gate_ok(Q4MinskySnapFmt fmt, int gen_n,
                                             int ar_matched, int tf_matched,
                                             double step0_kl, double step0_cos, double step0_max_diff,
                                             double tf_max_kl, double tf_min_cos) {
  if (fmt == Q4_MINSKY_SNAP_FP32) {
    return (ar_matched == gen_n && tf_matched == gen_n && step0_max_diff <= 1e-5 &&
            step0_kl <= 1e-9 && step0_cos >= 0.999999) ? 1 : 0;
  }
  if (fmt == Q4_MINSKY_SNAP_FP16) {
    int min_match = (gen_n >= 32) ? 31 : gen_n;
    return (step0_kl < 1e-4 && tf_max_kl < 1e-4 && step0_cos >= 0.99999 &&
            tf_min_cos >= 0.99999 && tf_matched >= min_match) ? 1 : 0;
  }
  int min_match = (gen_n >= 32) ? 30 : (gen_n > 1 ? gen_n - 1 : gen_n);
  return (step0_kl < 5e-4 && tf_max_kl < 5e-4 && step0_cos >= 0.9999 &&
          tf_min_cos >= 0.9999 && tf_matched >= min_match) ? 1 : 0;
}

typedef struct {
  int    step;
  int32_t top_a;
  int32_t top_b;
  double margin_a;
  double kl;
} Q4MinskyFlipInfo;

static inline int q4_minsky_eval_tf_continuation(Q4Runtime* rt, int32_t first_tok,
                                                 const int32_t* oracle_toks, const float* oracle_tf_logits,
                                                 int gen_n, double* out_mean_kl, double* out_max_kl,
                                                 double* out_min_cos, double* out_max_diff,
                                                 int* out_tf_matched, Q4MinskyFlipInfo* flips,
                                                 int max_flips, int* out_n_flips) {
  int V = rt->meta.hp.n_vocab;
  float* cand_log = (float*)malloc((size_t)V * sizeof(float));
  if (!cand_log) return -1;
  double sum_kl = 0.0, max_kl = 0.0, min_cos = 1.0, max_diff = 0.0;
  int matched = 0, n_flips = 0;
  int32_t cur = first_tok;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur, 1, 0, 0, &nxt, cand_log) != 0) {
      free(cand_log);
      return -1;
    }
    double c_cos = 0.0, c_kl = 0.0, c_md = 0.0, c_ma = 0.0;
    int32_t ta = 0, tb = 0;
    q4_minsky_compare_logits(oracle_tf_logits + (size_t)g * (size_t)V, cand_log, V,
                             &c_cos, &c_kl, &c_md, &ta, &tb, &c_ma);
    sum_kl += c_kl;
    if (c_kl > max_kl)   max_kl   = c_kl;
    if (c_cos < min_cos) min_cos  = c_cos;
    if (c_md > max_diff) max_diff = c_md;
    if (ta == tb) {
      matched++;
    } else if (flips && n_flips < max_flips) {
      flips[n_flips].step     = g;
      flips[n_flips].top_a    = ta;
      flips[n_flips].top_b    = tb;
      flips[n_flips].margin_a = c_ma;
      flips[n_flips].kl       = c_kl;
      n_flips++;
    }
    cur = oracle_toks[g]; // teacher-force identical oracle token so step g+1 compares same position
  }
  free(cand_log);
  if (out_mean_kl)    *out_mean_kl    = (gen_n > 0) ? (sum_kl / (double)gen_n) : 0.0;
  if (out_max_kl)     *out_max_kl     = max_kl;
  if (out_min_cos)    *out_min_cos    = min_cos;
  if (out_max_diff)   *out_max_diff   = max_diff;
  if (out_tf_matched) *out_tf_matched = matched;
  if (out_n_flips)    *out_n_flips    = n_flips;
  return 0;
}

static inline void q4_minsky_print_flips_json(const Q4MinskyFlipInfo* flips, int n_flips) {
  printf("[");
  for (int i = 0; i < n_flips; i++) {
    if (i > 0) printf(",");
    printf("{\"step\":%d,\"top_a\":%d,\"top_b\":%d,\"margin_a\":%.6g,\"kl\":%.6g}",
           flips[i].step, flips[i].top_a, flips[i].top_b, flips[i].margin_a, flips[i].kl);
  }
  printf("]");
}

static inline int q4_minsky_test_compress_case(Q4Runtime* rt, int saved_pos, int scratch_total,
                                               int gen_n, Q4MinskyTier tier, Q4MinskySnapFmt fmt,
                                               const char* name) {
  if (saved_pos + scratch_total > rt->opts.ctx_cap || saved_pos + gen_n > rt->opts.ctx_cap) {
    fprintf(stderr, "minsky-test-compress [%s]: ERROR ctx_cap=%d too small\n", name, rt->opts.ctx_cap);
    return 1;
  }
  int scratch_decode  = (scratch_total >= 32) ? 16 : (scratch_total / 4);
  if (scratch_decode < 1) scratch_decode = 1;
  int scratch_prefill = scratch_total - scratch_decode;
  int V = rt->meta.hp.n_vocab;

  int32_t* parent_ids  = (int32_t*)malloc((size_t)saved_pos * sizeof(int32_t));
  int32_t* scratch_ids = (int32_t*)malloc((size_t)scratch_prefill * sizeof(int32_t));
  int32_t* spill_trace = (int32_t*)malloc((size_t)scratch_total * sizeof(int32_t));
  int32_t* oracle_ar   = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* oracle_tf   = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* popped_ar   = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  float*   oracle_log0 = (float*)malloc((size_t)V * sizeof(float));
  float*   popped_log0 = (float*)malloc((size_t)V * sizeof(float));
  float*   oracle_tf_l = (float*)malloc((size_t)gen_n * (size_t)V * sizeof(float));
  if (!parent_ids || !scratch_ids || !spill_trace || !oracle_ar || !oracle_tf ||
      !popped_ar || !oracle_log0 || !popped_log0 || !oracle_tf_l) {
    free(parent_ids); free(scratch_ids); free(spill_trace); free(oracle_ar); free(oracle_tf);
    free(popped_ar); free(oracle_log0); free(popped_log0); free(oracle_tf_l);
    return 1;
  }

  q4_minsky_fill_tokens(rt, parent_ids, saved_pos, (uint32_t)(100 + saved_pos), 0);
  q4_minsky_fill_tokens(rt, scratch_ids, scratch_prefill, (uint32_t)(9000 + saved_pos), 1);

  int rc_ret = 1;
  Q4MinskyStack st, shadow_fp32;
  memset(&st, 0, sizeof(st));
  memset(&shadow_fp32, 0, sizeof(shadow_fp32));

  if (q4_minsky_stack_init_ex(&shadow_fp32, rt, 1, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_SNAP_FP32) != LLB_MR_OK) goto done;

  // ---- Arm A: Clean Oracle (1 prefill + bit-exact FP32 shadow for AR & TF passes) ----
  q4_rt_reset(rt);
  int32_t cur_a = 0;
  if (q4_prefill_ids(rt, parent_ids, saved_pos, &cur_a, NULL) != 0 || rt->pos != saved_pos) goto done;
  int32_t pre_tok_a = cur_a;
  int32_t tf_first_tok = cur_a;
  if (q4_minsky_frame_push(&shadow_fp32, rt, 90u, 0u, NULL) != LLB_MR_OK) goto done;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_a, 1, 0, 0, &nxt, (g == 0) ? oracle_log0 : NULL) != 0) goto done;
    oracle_ar[g] = nxt;
    cur_a = nxt;
  }
  if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;
  int32_t cur_tf = tf_first_tok;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_tf, 1, 0, 0, &nxt, oracle_tf_l + (size_t)g * (size_t)V) != 0) goto done;
    oracle_tf[g] = nxt;
    cur_tf = nxt;
  }

  // ---- Arm B: PUSH(fmt) -> Scratchpad -> POP(fmt) -> AR + TF Audits ----
  if (q4_minsky_stack_init_ex(&st, rt, 4, tier, fmt) != LLB_MR_OK) {
    fprintf(stderr, "minsky-test-compress [%s]: stack_init_ex failed\n", name);
    goto done;
  }

  q4_rt_reset(rt);
  int32_t cur_b = 0;
  if (q4_prefill_ids(rt, parent_ids, saved_pos, &cur_b, NULL) != 0 || rt->pos != saved_pos) goto done;
  int pre_push_match = (cur_b == pre_tok_a) ? 1 : 0;

  double push_ms = 0.0, pop_ms = 0.0;
  llb_minsky_set(&st.vm, 0, scratch_decode);
  if (q4_minsky_frame_push(&st, rt, 1u, 0u, &push_ms) != LLB_MR_OK) goto done;

  memcpy(spill_trace, scratch_ids, (size_t)scratch_prefill * sizeof(int32_t));
  int32_t sc_tok = 0;
  if (q4_prefill_ids(rt, scratch_ids, scratch_prefill, &sc_tok, NULL) != 0) goto done;
  int sc_gen = 0;
  while (llb_minsky_decjz_branch(&st.vm, 0) == 0) {
    spill_trace[scratch_prefill + sc_gen] = sc_tok;
    int32_t sc_nxt = 0;
    if (q4_forward_chunk(rt, &sc_tok, 1, 0, 0, &sc_nxt, NULL) != 0) goto done;
    sc_tok = sc_nxt;
    sc_gen++;
  }
  int64_t spill_handle = 0;
  if (q4_minsky_frame_pop(&st, rt, spill_trace, (size_t)scratch_total, 1, &spill_handle, &pop_ms) != LLB_MR_OK ||
      rt->pos != saved_pos) {
    goto done;
  }
  const int32_t* loaded_toks = NULL;
  size_t loaded_len = 0;
  int spill_ok = (llb_minsky_spill_load_from_reg(&st.vm, 1, &loaded_toks, &loaded_len, NULL) == LLB_MR_OK &&
                  loaded_len == (size_t)scratch_total && loaded_toks != NULL &&
                  memcmp(loaded_toks, spill_trace, loaded_len * sizeof(int32_t)) == 0);

  // Preserve exact popped candidate state via shadow_fp32 to run both AR and TF audits without re-prefill
  if (q4_minsky_frame_push(&shadow_fp32, rt, 91u, 0u, NULL) != LLB_MR_OK) goto done;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_b, 1, 0, 0, &nxt, (g == 0) ? popped_log0 : NULL) != 0) goto done;
    popped_ar[g] = nxt;
    cur_b = nxt;
  }
  if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;

  double tf_mean_kl = 0.0, tf_max_kl = 0.0, tf_min_cos = 1.0, tf_max_diff = 0.0;
  int tf_matched = 0, n_flips = 0;
  Q4MinskyFlipInfo flips[32];
  if (q4_minsky_eval_tf_continuation(rt, tf_first_tok, oracle_tf, oracle_tf_l, gen_n,
                                     &tf_mean_kl, &tf_max_kl, &tf_min_cos, &tf_max_diff,
                                     &tf_matched, flips, 32, &n_flips) != 0) {
    goto done;
  }

  int ar_matched = 0, first_flip = -1;
  for (int g = 0; g < gen_n; g++) {
    if (oracle_ar[g] == popped_ar[g]) ar_matched++;
    else if (first_flip < 0) first_flip = g;
  }
  double s0_cos = 0.0, s0_kl = 0.0, s0_md = 0.0, s0_ma = 0.0;
  int32_t s0_ta = 0, s0_tb = 0;
  q4_minsky_compare_logits(oracle_log0, popped_log0, V, &s0_cos, &s0_kl, &s0_md, &s0_ta, &s0_tb, &s0_ma);

  int gate_ok = (spill_ok && pre_push_match &&
                 q4_minsky_compress_gate_ok(fmt, gen_n, ar_matched, tf_matched,
                                            s0_kl, s0_cos, s0_md, tf_max_kl, tf_min_cos));
  int ar_min = (fmt == Q4_MINSKY_SNAP_FP32) ? gen_n :
               (fmt == Q4_MINSKY_SNAP_FP16) ? (gen_n >= 32 ? 31 : gen_n) :
                                              (gen_n >= 32 ? 30 : (gen_n > 1 ? gen_n - 1 : gen_n));
  int ar_strict_ok = (ar_matched >= ar_min) ? 1 : 0;

  printf("MINSKY_COMPRESS_TEST {\"case\":\"%s\",\"mode\":\"%s\",\"tier\":\"%s\",\"snap_fmt\":\"%s\","
         "\"saved_pos\":%d,\"scratch_tokens\":%d,\"snapshot_bytes\":%zu,\"snapshot_mib\":%.4f,"
         "\"push_ms\":%.4f,\"pop_ms\":%.4f,\"push_pop_ms\":%.4f,"
         "\"ar_matched\":%d,\"total\":%d,\"ar_first_flip\":%d,\"ar_strict_ok\":%d,"
         "\"step0_kl\":%.9g,\"step0_cos\":%.12f,\"step0_max_abs_diff\":%.9g,\"step0_margin_a\":%.6g,"
         "\"tf_matched\":%d,\"tf_mean_kl\":%.9g,\"tf_max_kl\":%.9g,\"tf_min_cos\":%.12f,\"tf_max_abs_diff\":%.9g,"
         "\"tf_flips\":",
         name, rt->opts.exact_mode ? "exact" : "fast",
         tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
         q4_minsky_snap_fmt_name(fmt),
         saved_pos, scratch_total, st.bytes_per_frame, (double)st.bytes_per_frame / 1048576.0,
         push_ms, pop_ms, push_ms + pop_ms,
         ar_matched, gen_n, first_flip, ar_strict_ok,
         s0_kl, s0_cos, s0_md, s0_ma,
         tf_matched, tf_mean_kl, tf_max_kl, tf_min_cos, tf_max_diff);
  q4_minsky_print_flips_json(flips, n_flips);
  printf(",\"spill_ok\":%d,\"pass\":%d}\n", spill_ok, gate_ok);
  fflush(stdout);

  rc_ret = gate_ok ? 0 : 1;
done:
  q4_minsky_stack_free(&shadow_fp32);
  q4_minsky_stack_free(&st);
  free(parent_ids); free(scratch_ids); free(spill_trace); free(oracle_ar); free(oracle_tf);
  free(popped_ar); free(oracle_log0); free(popped_log0); free(oracle_tf_l);
  return rc_ret;
}

static inline int q4_minsky_test_compress_depth4(Q4Runtime* rt, Q4MinskyTier tier,
                                                 Q4MinskySnapFmt fmt, const char* name) {
  const int pos_lv[4] = { 127, 255, 383, 511 };
  const int leaf_n = 128;
  const int gen_n  = 32;
  const int total_in = pos_lv[3] + leaf_n;
  int V = rt->meta.hp.n_vocab;
  if (total_in + gen_n > rt->opts.ctx_cap) return 1;

  int32_t* tok_seq = (int32_t*)malloc((size_t)total_in * sizeof(int32_t));
  int32_t* or_ar   = (int32_t*)malloc((size_t)(4 * gen_n) * sizeof(int32_t));
  int32_t* or_tf   = (int32_t*)malloc((size_t)(4 * gen_n) * sizeof(int32_t));
  int32_t  or_first[4] = {0};
  float*   or_log0 = (float*)malloc((size_t)4 * (size_t)V * sizeof(float));
  float*   or_tf_l = (float*)malloc((size_t)4 * (size_t)gen_n * (size_t)V * sizeof(float));
  float*   pop_l0  = (float*)malloc((size_t)V * sizeof(float));
  if (!tok_seq || !or_ar || !or_tf || !or_log0 || !or_tf_l || !pop_l0) {
    free(tok_seq); free(or_ar); free(or_tf); free(or_log0); free(or_tf_l); free(pop_l0);
    return 1;
  }
  q4_minsky_fill_tokens(rt, tok_seq, pos_lv[3], 4040u, 0);
  q4_minsky_fill_tokens(rt, tok_seq + pos_lv[3], leaf_n, 8080u, 1);

  int all_ok = 1;
  Q4MinskyStack st, shadow_fp32;
  memset(&st, 0, sizeof(st));
  memset(&shadow_fp32, 0, sizeof(shadow_fp32));

  if (q4_minsky_stack_init_ex(&shadow_fp32, rt, 1, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_SNAP_FP32) != LLB_MR_OK) {
    all_ok = 0; goto done;
  }

  // Compute clean oracles at all 4 depths using IDENTICAL incremental prefill chunk boundaries (0..127, 127..255, ...)
  // so we isolate snapshot compression error without WY-chunk boundary splitting confounds!
  q4_rt_reset(rt);
  int32_t cur = 0;
  int prev = 0;
  for (int lv = 0; lv < 4; lv++) {
    if (q4_prefill_ids(rt, tok_seq + prev, pos_lv[lv] - prev, &cur, NULL) != 0) { all_ok = 0; goto done; }
    or_first[lv] = cur;
    if (q4_minsky_frame_push(&shadow_fp32, rt, (uint32_t)(50 + lv), 0u, NULL) != LLB_MR_OK) { all_ok = 0; goto done; }
    int32_t c_ar = cur;
    for (int g = 0; g < gen_n; g++) {
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &c_ar, 1, 0, 0, &nxt, (g == 0) ? (or_log0 + (size_t)lv * (size_t)V) : NULL) != 0) {
        all_ok = 0; goto done;
      }
      or_ar[lv * gen_n + g] = nxt;
      c_ar = nxt;
    }
    if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) { all_ok = 0; goto done; }
    if (q4_minsky_frame_push(&shadow_fp32, rt, (uint32_t)(60 + lv), 0u, NULL) != LLB_MR_OK) { all_ok = 0; goto done; }
    int32_t c_tf = cur;
    for (int g = 0; g < gen_n; g++) {
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &c_tf, 1, 0, 0, &nxt, or_tf_l + ((size_t)lv * (size_t)gen_n + (size_t)g) * (size_t)V) != 0) {
        all_ok = 0; goto done;
      }
      or_tf[lv * gen_n + g] = nxt;
      c_tf = nxt;
    }
    if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) { all_ok = 0; goto done; }
    prev = pos_lv[lv];
  }

  if (q4_minsky_stack_init_ex(&st, rt, 4, tier, fmt) != LLB_MR_OK) { all_ok = 0; goto done; }

  // Single nested push(1..4) -> leaf -> pop(4..1), testing BOTH AR and TF via shadow_fp32 at every level!
  q4_rt_reset(rt);
  cur = 0;
  double push_ms_lv[4] = {0}, pop_ms_lv[4] = {0};
  int32_t saved_tok[4] = {0};
  prev = 0;
  for (int lv = 0; lv < 4; lv++) {
    if (q4_prefill_ids(rt, tok_seq + prev, pos_lv[lv] - prev, &cur, NULL) != 0) { all_ok = 0; goto done; }
    saved_tok[lv] = cur;
    if (q4_minsky_frame_push(&st, rt, (uint32_t)(lv + 1), 0u, &push_ms_lv[lv]) != LLB_MR_OK) { all_ok = 0; goto done; }
    prev = pos_lv[lv];
  }
  if (q4_prefill_ids(rt, tok_seq + pos_lv[3], leaf_n, &cur, NULL) != 0) { all_ok = 0; goto done; }

  for (int lv = 3; lv >= 0; lv--) {
    if (q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, &pop_ms_lv[lv]) != LLB_MR_OK || rt->pos != pos_lv[lv]) {
      all_ok = 0; goto done;
    }
    if (q4_minsky_frame_push(&shadow_fp32, rt, (uint32_t)(70 + lv), 0u, NULL) != LLB_MR_OK) { all_ok = 0; goto done; }
    int32_t c_ar = saved_tok[lv];
    int ar_m = 0;
    for (int g = 0; g < gen_n; g++) {
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &c_ar, 1, 0, 0, &nxt, (g == 0) ? pop_l0 : NULL) != 0) { all_ok = 0; goto done; }
      if (nxt == or_ar[lv * gen_n + g]) ar_m++;
      c_ar = nxt;
    }
    double s0_cos = 0.0, s0_kl = 0.0, s0_md = 0.0;
    q4_minsky_compare_logits(or_log0 + (size_t)lv * (size_t)V, pop_l0, V, &s0_cos, &s0_kl, &s0_md, NULL, NULL, NULL);

    if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) { all_ok = 0; goto done; }
    double tf_mkl = 0.0, tf_xkl = 0.0, tf_mcos = 1.0, tf_md = 0.0;
    int tf_m = 0, nf = 0;
    Q4MinskyFlipInfo fl[32];
    if (q4_minsky_eval_tf_continuation(rt, or_first[lv], or_tf + lv * gen_n,
                                       or_tf_l + (size_t)lv * (size_t)gen_n * (size_t)V, gen_n,
                                       &tf_mkl, &tf_xkl, &tf_mcos, &tf_md, &tf_m, fl, 32, &nf) != 0) {
      all_ok = 0; goto done;
    }
    int ok_lv = q4_minsky_compress_gate_ok(fmt, gen_n, ar_m, tf_m, s0_kl, s0_cos, s0_md, tf_xkl, tf_mcos);
    if (!ok_lv) all_ok = 0;
    printf("MINSKY_COMPRESS_DEPTH4 {\"case\":\"%s\",\"mode\":\"%s\",\"tier\":\"%s\",\"snap_fmt\":\"%s\","
           "\"depth\":%d,\"saved_pos\":%d,\"push_ms\":%.4f,\"pop_ms\":%.4f,\"push_pop_ms\":%.4f,"
           "\"ar_matched\":%d,\"tf_matched\":%d,\"total\":%d,"
           "\"step0_kl\":%.9g,\"step0_cos\":%.12f,\"step0_max_abs_diff\":%.9g,"
           "\"tf_mean_kl\":%.9g,\"tf_max_kl\":%.9g,\"tf_min_cos\":%.12f,\"tf_flips\":",
           name, rt->opts.exact_mode ? "exact" : "fast",
           tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
           q4_minsky_snap_fmt_name(fmt), lv + 1, pos_lv[lv],
           push_ms_lv[lv], pop_ms_lv[lv], push_ms_lv[lv] + pop_ms_lv[lv],
           ar_m, tf_m, gen_n, s0_kl, s0_cos, s0_md, tf_mkl, tf_xkl, tf_mcos);
    q4_minsky_print_flips_json(fl, nf);
    printf(",\"pass\":%d}\n", ok_lv);
    fflush(stdout);
  }

done:
  q4_minsky_stack_free(&shadow_fp32);
  q4_minsky_stack_free(&st);
  free(tok_seq); free(or_ar); free(or_tf); free(or_log0); free(or_tf_l); free(pop_l0);
  return all_ok ? 0 : 1;
}

// Stationary 4-cycle re-push/re-pop idempotency check at sparse pos=2113
static inline int q4_minsky_test_compress_cycles4(Q4Runtime* rt, int saved_pos, Q4MinskyTier tier,
                                                  Q4MinskySnapFmt fmt, const char* name) {
  const int scratch_n = 128;
  const int gen_n     = 32;
  int V = rt->meta.hp.n_vocab;
  if (saved_pos + scratch_n + gen_n > rt->opts.ctx_cap) return 1;

  int32_t* parent_ids  = (int32_t*)malloc((size_t)saved_pos * sizeof(int32_t));
  int32_t* scratch_ids = (int32_t*)malloc((size_t)scratch_n * sizeof(int32_t));
  int32_t* or_ar       = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* or_tf       = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  float*   or_log0     = (float*)malloc((size_t)V * sizeof(float));
  float*   or_tf_l     = (float*)malloc((size_t)gen_n * (size_t)V * sizeof(float));
  float*   probe_log   = (float*)malloc((size_t)V * sizeof(float));
  if (!parent_ids || !scratch_ids || !or_ar || !or_tf || !or_log0 || !or_tf_l || !probe_log) {
    free(parent_ids); free(scratch_ids); free(or_ar); free(or_tf);
    free(or_log0); free(or_tf_l); free(probe_log);
    return 1;
  }
  q4_minsky_fill_tokens(rt, parent_ids, saved_pos, (uint32_t)(300 + saved_pos), 0);

  int rc_ret = 1;
  Q4MinskyStack st, shadow_fp32;
  memset(&st, 0, sizeof(st));
  memset(&shadow_fp32, 0, sizeof(shadow_fp32));

  if (q4_minsky_stack_init_ex(&st, rt, 2, tier, fmt) != LLB_MR_OK) goto done;
  if (q4_minsky_stack_init_ex(&shadow_fp32, rt, 1, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_SNAP_FP32) != LLB_MR_OK) goto done;

  // Oracles (single prefill + bit-exact FP32 shadow!)
  q4_rt_reset(rt);
  int32_t cur = 0;
  if (q4_prefill_ids(rt, parent_ids, saved_pos, &cur, NULL) != 0) goto done;
  int32_t first_tok = cur;
  if (q4_minsky_frame_push(&shadow_fp32, rt, 95u, 0u, NULL) != LLB_MR_OK) goto done;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur, 1, 0, 0, &nxt, (g == 0) ? or_log0 : NULL) != 0) goto done;
    or_ar[g] = nxt;
    cur = nxt;
  }
  if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;
  if (q4_minsky_frame_push(&shadow_fp32, rt, 96u, 0u, NULL) != LLB_MR_OK) goto done;
  cur = first_tok;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur, 1, 0, 0, &nxt, or_tf_l + (size_t)g * (size_t)V) != 0) goto done;
    or_tf[g] = nxt;
    cur = nxt;
  }
  if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;

  double cyc_kl[4] = {0}, cyc_cos[4] = {0}, cyc_md[4] = {0};
  for (int c = 0; c < 4; c++) {
    if (q4_minsky_frame_push(&st, rt, (uint32_t)(c + 1), 0u, NULL) != LLB_MR_OK) goto done;
    q4_minsky_fill_tokens(rt, scratch_ids, scratch_n, (uint32_t)(7000 + c * 113), 1);
    int32_t sc_t = 0;
    if (q4_prefill_ids(rt, scratch_ids, scratch_n, &sc_t, NULL) != 0) goto done;
    if (q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK || rt->pos != saved_pos) goto done;

    // Non-destructive FP32 shadow probe of step-0 logits after cycle c+1
    if (q4_minsky_frame_push(&shadow_fp32, rt, 99u, 0u, NULL) != LLB_MR_OK) goto done;
    int32_t probe_in = first_tok, probe_nxt = 0;
    if (q4_forward_chunk(rt, &probe_in, 1, 0, 0, &probe_nxt, probe_log) != 0) goto done;
    q4_minsky_compare_logits(or_log0, probe_log, V, &cyc_cos[c], &cyc_kl[c], &cyc_md[c], NULL, NULL, NULL);
    if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;
  }

  // Save final cycle-4 state cleanly in shadow_fp32 so we can run BOTH AR and TF continuation audits
  if (q4_minsky_frame_push(&shadow_fp32, rt, 100u, 0u, NULL) != LLB_MR_OK) goto done;
  int ar_matched = 0;
  int32_t c_ar = first_tok;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &c_ar, 1, 0, 0, &nxt, NULL) != 0) goto done;
    if (nxt == or_ar[g]) ar_matched++;
    c_ar = nxt;
  }
  if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;

  double tf_mkl = 0.0, tf_xkl = 0.0, tf_mcos = 1.0, tf_md = 0.0;
  int tf_m = 0, nf = 0;
  Q4MinskyFlipInfo fl[32];
  if (q4_minsky_eval_tf_continuation(rt, first_tok, or_tf, or_tf_l, gen_n,
                                     &tf_mkl, &tf_xkl, &tf_mcos, &tf_md, &tf_m, fl, 32, &nf) != 0) goto done;

  int pass = q4_minsky_compress_gate_ok(fmt, gen_n, ar_matched, tf_m,
                                        cyc_kl[3], cyc_cos[3], cyc_md[3], tf_xkl, tf_mcos);
  printf("MINSKY_COMPRESS_CYCLES4 {\"case\":\"%s\",\"mode\":\"%s\",\"tier\":\"%s\",\"snap_fmt\":\"%s\","
         "\"saved_pos\":%d,\"cycle_kl\":[%.9g,%.9g,%.9g,%.9g],\"cycle_cos\":[%.12f,%.12f,%.12f,%.12f],"
         "\"cycle_max_abs_diff\":[%.9g,%.9g,%.9g,%.9g],\"ar_matched\":%d,\"tf_matched\":%d,\"total\":%d,"
         "\"tf_mean_kl\":%.9g,\"tf_max_kl\":%.9g,\"tf_min_cos\":%.12f,\"tf_flips\":",
         name, rt->opts.exact_mode ? "exact" : "fast",
         tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host", q4_minsky_snap_fmt_name(fmt), saved_pos,
         cyc_kl[0], cyc_kl[1], cyc_kl[2], cyc_kl[3],
         cyc_cos[0], cyc_cos[1], cyc_cos[2], cyc_cos[3],
         cyc_md[0], cyc_md[1], cyc_md[2], cyc_md[3],
         ar_matched, tf_m, gen_n, tf_mkl, tf_xkl, tf_mcos);
  q4_minsky_print_flips_json(fl, nf);
  printf(",\"pass\":%d}\n", pass);
  fflush(stdout);
  rc_ret = pass ? 0 : 1;

done:
  q4_minsky_stack_free(&shadow_fp32);
  q4_minsky_stack_free(&st);
  free(parent_ids); free(scratch_ids); free(or_ar); free(or_tf);
  free(or_log0); free(or_tf_l); free(probe_log);
  return rc_ret;
}

// Q1.2 Devil's Advocate: 4-hop sequential pop-advance-push compounding drift crossing pos=2048
//   1920 -> (push/scratch/pop + advance 64) x 4 -> 2176 vs unperturbed clean oracle 0..2176!
static inline int q4_minsky_test_compress_seq4_hops(Q4Runtime* rt, Q4MinskyTier tier,
                                                    Q4MinskySnapFmt fmt, const char* name) {
  const int start_pos = 1920;
  const int hop_len   = 64;
  const int n_hops    = 4;
  const int end_pos   = start_pos + n_hops * hop_len; // 2176 (crosses dense->sparse 2048!)
  const int scratch_n = 128;
  const int gen_n     = 32;
  int V = rt->meta.hp.n_vocab;
  if (end_pos + scratch_n + gen_n > rt->opts.ctx_cap) return 1;

  int32_t* clean_seq   = (int32_t*)malloc((size_t)end_pos * sizeof(int32_t));
  int32_t* scratch_ids = (int32_t*)malloc((size_t)scratch_n * sizeof(int32_t));
  int32_t* or_ar       = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* or_tf       = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  float*   or_log0     = (float*)malloc((size_t)V * sizeof(float));
  float*   or_tf_l     = (float*)malloc((size_t)gen_n * (size_t)V * sizeof(float));
  float*   cand_log0   = (float*)malloc((size_t)V * sizeof(float));
  if (!clean_seq || !scratch_ids || !or_ar || !or_tf || !or_log0 || !or_tf_l || !cand_log0) {
    free(clean_seq); free(scratch_ids); free(or_ar); free(or_tf);
    free(or_log0); free(or_tf_l); free(cand_log0);
    return 1;
  }
  q4_minsky_fill_tokens(rt, clean_seq, end_pos, 5511u, 0);

  int rc_ret = 1;
  Q4MinskyStack st, shadow_fp32;
  memset(&st, 0, sizeof(st));
  memset(&shadow_fp32, 0, sizeof(shadow_fp32));

  if (q4_minsky_stack_init_ex(&st, rt, 2, tier, fmt) != LLB_MR_OK) goto done;
  if (q4_minsky_stack_init_ex(&shadow_fp32, rt, 1, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_SNAP_FP32) != LLB_MR_OK) goto done;

  // Unperturbed Clean Oracle (single prefill + bit-exact FP32 shadow!)
  q4_rt_reset(rt);
  int32_t cur = 0;
  if (q4_prefill_ids(rt, clean_seq, end_pos, &cur, NULL) != 0) goto done;
  int32_t first_tok = cur;
  if (q4_minsky_frame_push(&shadow_fp32, rt, 97u, 0u, NULL) != LLB_MR_OK) goto done;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur, 1, 0, 0, &nxt, (g == 0) ? or_log0 : NULL) != 0) goto done;
    or_ar[g] = nxt;
    cur = nxt;
  }
  if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;
  cur = first_tok;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur, 1, 0, 0, &nxt, or_tf_l + (size_t)g * (size_t)V) != 0) goto done;
    or_tf[g] = nxt;
    cur = nxt;
  }

  // Candidate: 4 sequential hops of (push -> scratchpad -> pop -> advance 64 clean tokens)
  q4_rt_reset(rt);
  cur = 0;
  if (q4_prefill_ids(rt, clean_seq, start_pos, &cur, NULL) != 0) goto done;
  for (int h = 0; h < n_hops; h++) {
    int hop_pos = start_pos + h * hop_len;
    if (q4_minsky_frame_push(&st, rt, (uint32_t)(h + 1), 0u, NULL) != LLB_MR_OK) goto done;
    q4_minsky_fill_tokens(rt, scratch_ids, scratch_n, (uint32_t)(8100 + h * 137), 1);
    int32_t sc_t = 0;
    if (q4_prefill_ids(rt, scratch_ids, scratch_n, &sc_t, NULL) != 0) goto done;
    if (q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK || rt->pos != hop_pos) goto done;
    if (q4_prefill_ids(rt, clean_seq + hop_pos, hop_len, &cur, NULL) != 0) goto done;
  }
  if (rt->pos != end_pos) goto done;

  // Snapshot final post-4-hop state in shadow_fp32 to measure BOTH AR and TF cleanly
  if (q4_minsky_frame_push(&shadow_fp32, rt, 101u, 0u, NULL) != LLB_MR_OK) goto done;
  int ar_matched = 0;
  int32_t c_ar = cur;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &c_ar, 1, 0, 0, &nxt, (g == 0) ? cand_log0 : NULL) != 0) goto done;
    if (nxt == or_ar[g]) ar_matched++;
    c_ar = nxt;
  }
  if (q4_minsky_frame_pop(&shadow_fp32, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) goto done;

  double s0_cos = 0.0, s0_kl = 0.0, s0_md = 0.0, s0_ma = 0.0;
  q4_minsky_compare_logits(or_log0, cand_log0, V, &s0_cos, &s0_kl, &s0_md, NULL, NULL, &s0_ma);

  double tf_mkl = 0.0, tf_xkl = 0.0, tf_mcos = 1.0, tf_md = 0.0;
  int tf_m = 0, nf = 0;
  Q4MinskyFlipInfo fl[32];
  if (q4_minsky_eval_tf_continuation(rt, first_tok, or_tf, or_tf_l, gen_n,
                                     &tf_mkl, &tf_xkl, &tf_mcos, &tf_md, &tf_m, fl, 32, &nf) != 0) goto done;

  int pass = q4_minsky_compress_gate_ok(fmt, gen_n, ar_matched, tf_m, s0_kl, s0_cos, s0_md, tf_xkl, tf_mcos);
  printf("MINSKY_COMPRESS_SEQ4HOPS {\"case\":\"%s\",\"mode\":\"%s\",\"tier\":\"%s\",\"snap_fmt\":\"%s\","
         "\"start_pos\":%d,\"end_pos\":%d,\"hops\":%d,\"ar_matched\":%d,\"tf_matched\":%d,\"total\":%d,"
         "\"step0_kl\":%.9g,\"step0_cos\":%.12f,\"step0_max_abs_diff\":%.9g,"
         "\"tf_mean_kl\":%.9g,\"tf_max_kl\":%.9g,\"tf_min_cos\":%.12f,\"tf_flips\":",
         name, rt->opts.exact_mode ? "exact" : "fast",
         tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host", q4_minsky_snap_fmt_name(fmt),
         start_pos, end_pos, n_hops, ar_matched, tf_m, gen_n,
         s0_kl, s0_cos, s0_md, tf_mkl, tf_xkl, tf_mcos);
  q4_minsky_print_flips_json(fl, nf);
  printf(",\"pass\":%d}\n", pass);
  fflush(stdout);
  rc_ret = pass ? 0 : 1;

done:
  q4_minsky_stack_free(&shadow_fp32);
  q4_minsky_stack_free(&st);
  free(clean_seq); free(scratch_ids); free(or_ar); free(or_tf);
  free(or_log0); free(or_tf_l); free(cand_log0);
  return rc_ret;
}

static inline int q4_minsky_run_test_compress(Q4Runtime* rt, int smoke_only) {
  int all_ok = 1;
  if (smoke_only) {
    // Fast memcheck-friendly smoke covering ALL 4 new CUDA kernels across VRAM & HOST tiers
    if (q4_minsky_test_compress_case(rt, 127, 32, 4, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_SNAP_FP16, "smoke_f16_vram")  != 0) all_ok = 0;
    if (q4_minsky_test_compress_case(rt, 127, 32, 4, Q4_MINSKY_TIER_HOST, Q4_MINSKY_SNAP_FP16, "smoke_f16_host")  != 0) all_ok = 0;
    if (q4_minsky_test_compress_case(rt, 127, 32, 4, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_SNAP_Q8_0, "smoke_q8_0_vram") != 0) all_ok = 0;
    if (q4_minsky_test_compress_case(rt, 127, 32, 4, Q4_MINSKY_TIER_HOST, Q4_MINSKY_SNAP_Q8_0, "smoke_q8_0_host") != 0) all_ok = 0;
  } else {
    const Q4MinskySnapFmt fmts[3] = { Q4_MINSKY_SNAP_FP32, Q4_MINSKY_SNAP_FP16, Q4_MINSKY_SNAP_Q8_0 };
    for (int fi = 0; fi < 3; fi++) {
      Q4MinskySnapFmt f = fmts[fi];
      const char* fn = q4_minsky_snap_fmt_name(f);
      char nm[96];
      snprintf(nm, sizeof nm, "dense_127_vram_%s", fn);
      if (q4_minsky_test_compress_case(rt, 127, 512, 32, Q4_MINSKY_TIER_VRAM, f, nm) != 0) all_ok = 0;
      snprintf(nm, sizeof nm, "sparse_2113_vram_%s", fn);
      if (q4_minsky_test_compress_case(rt, 2113, 512, 32, Q4_MINSKY_TIER_VRAM, f, nm) != 0) all_ok = 0;
      snprintf(nm, sizeof nm, "dense_127_host_%s", fn);
      if (q4_minsky_test_compress_case(rt, 127, 512, 32, Q4_MINSKY_TIER_HOST, f, nm) != 0) all_ok = 0;
      snprintf(nm, sizeof nm, "depth4_nested_vram_%s", fn);
      if (q4_minsky_test_compress_depth4(rt, Q4_MINSKY_TIER_VRAM, f, nm) != 0) all_ok = 0;
      snprintf(nm, sizeof nm, "cycles4_sparse_2113_vram_%s", fn);
      if (q4_minsky_test_compress_cycles4(rt, 2113, Q4_MINSKY_TIER_VRAM, f, nm) != 0) all_ok = 0;
      snprintf(nm, sizeof nm, "seq4_hop_cross2048_vram_%s", fn);
      if (q4_minsky_test_compress_seq4_hops(rt, Q4_MINSKY_TIER_VRAM, f, nm) != 0) all_ok = 0;
    }
  }
  printf("MINSKY_COMPRESS_SUMMARY {\"mode\":\"%s\",\"smoke\":%d,\"all_pass\":%d}\n",
         rt->opts.exact_mode ? "exact" : "fast", smoke_only ? 1 : 0, all_ok);
  fflush(stdout);
  return all_ok ? 0 : 1;
}

static inline void q4_minsky_probe_vram_capacity(const char* label, size_t unit_bytes,
                                                 size_t safety_bytes, int max_cap) {
  size_t fv0 = 0, tv0 = 0;
  cuMemGetInfo(&fv0, &tv0);
  if (max_cap > 2048) max_cap = 2048;
  CUdeviceptr* ptrs = (CUdeviceptr*)calloc((size_t)max_cap, sizeof(CUdeviceptr));
  int count = 0;
  if (ptrs && unit_bytes > 0u) {
    for (int i = 0; i < max_cap; i++) {
      size_t fv = 0, tv = 0;
      cuMemGetInfo(&fv, &tv);
      if (fv < unit_bytes + safety_bytes) break;
      CUdeviceptr p = 0;
      if (cuMemAlloc(&p, unit_bytes) != CUDA_SUCCESS || p == 0) break;
      ptrs[count++] = p;
    }
  }
  size_t fv1 = 0, tv1 = 0;
  cuMemGetInfo(&fv1, &tv1);
  for (int i = 0; i < count; i++) {
    if (ptrs[i]) cuMemFree(ptrs[i]);
  }
  free(ptrs);
  size_t fv2 = 0, tv2 = 0;
  cuMemGetInfo(&fv2, &tv2);
  double alloc_mib = (double)((size_t)count * unit_bytes) / 1048576.0;
  double delta_mib = (fv0 > fv1) ? ((double)(fv0 - fv1) / 1048576.0) : 0.0;
  printf("MINSKY_CONCURRENCY_CAP {\"kind\":\"%s\",\"unit_bytes\":%zu,\"unit_mib\":%.4f,"
         "\"real_max_frames\":%d,\"total_alloc_mib\":%.2f,\"measured_vram_delta_mib\":%.2f,"
         "\"vram_free_before_mib\":%.2f,\"vram_free_after_mib\":%.2f,\"vram_free_restored_mib\":%.2f,"
         "\"safety_headroom_mib\":%.2f}\n",
         label, unit_bytes, (double)unit_bytes / 1048576.0, count, alloc_mib, delta_mib,
         (double)fv0 / 1048576.0, (double)fv1 / 1048576.0, (double)fv2 / 1048576.0,
         (double)safety_bytes / 1048576.0);
  fflush(stdout);
}

static inline int q4_minsky_run_bench_concurrency(Q4Runtime* rt, int n_rounds) {
  if (n_rounds < 1) n_rounds = 5;
  if (n_rounds > 16) n_rounds = 16;

  const Q4HParams* hp = &rt->meta.hp;
  int n_res = 0, n_qsa = 0, n_gdn = 0;
  for (int il = 0; il < hp->n_layer && il < Q4_MAX_LAYERS; il++) {
    if (rt->layers[il].exps_resident) n_res++;
    if (rt->layers[il].is_recr) n_gdn++;
    else n_qsa++;
  }
  int n_ovf = hp->n_layer - n_res;
  int kpool = (hp->idx_kpool > 0) ? hp->idx_kpool : 4;
  size_t kv_row_b = (size_t)hp->n_head_kv * (size_t)q4_row_bytes((uint32_t)rt->kv_ty, (uint64_t)hp->head_dim);
  size_t kv_per_tok = (size_t)n_qsa * (2u * kv_row_b + (size_t)hp->idx_head_dim * 4u +
                                       ((size_t)hp->idx_head_dim * 4u) / (size_t)kpool);
  size_t flat_32k_kv  = 32768u * kv_per_tok;
  size_t flat_64k_kv  = 65536u * kv_per_tok;
  size_t fp32_frame_b = q4_minsky_frame_bytes_for(rt, Q4_MINSKY_SNAP_FP32);
  size_t fp16_frame_b = q4_minsky_frame_bytes_for(rt, Q4_MINSKY_SNAP_FP16);
  size_t q8_0_frame_b = q4_minsky_frame_bytes_for(rt, Q4_MINSKY_SNAP_Q8_0);

  // Baseline quick pp256 + tg64 throughput probe (honest viability check for both UD-IQ2_M and UD-IQ4_XS)
  double base_pp_tps = 0.0, base_tg_tps = 0.0;
  {
    const int pp_n = 256, tg_n = 64;
    int32_t* pids = (int32_t*)malloc((size_t)pp_n * sizeof(int32_t));
    if (pids) {
      q4_minsky_fill_tokens(rt, pids, pp_n, 2026u, 0);
      // Warmup
      q4_rt_reset(rt);
      int32_t tok = 0;
      if (q4_prefill_ids(rt, pids, 64, &tok, NULL) == 0) {
        for (int g = 0; g < 8; g++) {
          int32_t nxt = 0;
          if (q4_forward_chunk(rt, &tok, 1, 0, 0, &nxt, NULL) != 0) break;
          tok = nxt;
        }
      }
      // Measured
      q4_rt_reset(rt);
      double t0 = q4_now_ms();
      if (q4_prefill_ids(rt, pids, pp_n, &tok, NULL) == 0) {
        double dt_pp = q4_now_ms() - t0;
        base_pp_tps = (double)pp_n * 1000.0 / (dt_pp > 1e-6 ? dt_pp : 1e-6);
        double t1 = q4_now_ms();
        int gen = 0;
        for (int g = 0; g < tg_n; g++) {
          int32_t nxt = 0;
          if (q4_forward_chunk(rt, &tok, 1, 0, 0, &nxt, NULL) != 0) break;
          tok = nxt;
          gen++;
        }
        double dt_tg = q4_now_ms() - t1;
        base_tg_tps = (double)gen * 1000.0 / (dt_tg > 1e-6 ? dt_tg : 1e-6);
      }
      free(pids);
    }
  }

  size_t fv_init = 0, tv_init = 0;
  cuMemGetInfo(&fv_init, &tv_init);
  printf("MINSKY_CONCURRENCY_ENV {\"mode\":\"%s\",\"ctx_cap\":%d,\"kv_ty\":\"%s\","
         "\"n_layer\":%d,\"n_gdn\":%d,\"n_qsa\":%d,\"resident_layers\":%d,\"overflow_layers\":%d,"
         "\"gpu_lru_slots\":%d,\"vram_total_mib\":%.2f,\"vram_used_mib\":%.2f,\"vram_free_mib\":%.2f,"
         "\"kv_bytes_per_tok\":%zu,\"flat_32k_kv_mib\":%.2f,\"flat_64k_kv_mib\":%.2f,"
         "\"fp32_frame_mib\":%.4f,\"fp16_frame_mib\":%.4f,\"q8_0_frame_mib\":%.4f,"
         "\"base_pp256_tps\":%.2f,\"base_tg64_tps\":%.2f}\n",
         rt->opts.exact_mode ? "exact" : "fast", rt->opts.ctx_cap, rt->opts.kv_q8 ? "q8_0" : "f16",
         hp->n_layer, n_gdn, n_qsa, n_res, n_ovf, rt->exp_lru.n_slots,
         (double)tv_init / 1048576.0, (double)(tv_init - fv_init) / 1048576.0, (double)fv_init / 1048576.0,
         kv_per_tok, (double)flat_32k_kv / 1048576.0, (double)flat_64k_kv / 1048576.0,
         (double)fp32_frame_b / 1048576.0, (double)fp16_frame_b / 1048576.0, (double)q8_0_frame_b / 1048576.0,
         base_pp_tps, base_tg_tps);
  fflush(stdout);

  // 1. Real cuMemAlloc VRAM capacity probes (leaving >= 256 MiB free safety headroom)
  const size_t safety_b = 256ull << 20;
  q4_minsky_probe_vram_capacity("flat_32k_kv", flat_32k_kv,  safety_b, 256);
  q4_minsky_probe_vram_capacity("flat_64k_kv", flat_64k_kv,  safety_b, 256);
  q4_minsky_probe_vram_capacity("minsky_fp32", fp32_frame_b, safety_b, 1024);
  q4_minsky_probe_vram_capacity("minsky_fp16", fp16_frame_b, safety_b, 1024);
  q4_minsky_probe_vram_capacity("minsky_q8_0", q8_0_frame_b, safety_b, 1024);

  // Verify HOST-spill Q8_0 (64 real pinned host frames) consumes ~0 MiB VRAM per frame
  {
    size_t fv0 = 0, tv0 = 0, fv1 = 0, tv1 = 0;
    cuMemGetInfo(&fv0, &tv0);
    Q4MinskyStack hst;
    int hrc = q4_minsky_stack_init_ex(&hst, rt, 64, Q4_MINSKY_TIER_HOST, Q4_MINSKY_SNAP_Q8_0);
    cuMemGetInfo(&fv1, &tv1);
    double vram_delta = (fv0 > fv1) ? ((double)(fv0 - fv1) / 1048576.0) : 0.0;
    size_t stg_b = (hrc == LLB_MR_OK) ? hst.d_stage_bytes : 0u;
    if (hrc == LLB_MR_OK) q4_minsky_stack_free(&hst);
    printf("MINSKY_CONCURRENCY_CAP {\"kind\":\"minsky_host_q8_0\",\"unit_bytes\":%zu,\"unit_mib\":%.4f,"
           "\"real_max_frames\":64,\"pinned_host_mib\":%.2f,\"measured_vram_delta_mib\":%.2f,"
           "\"stage_vram_mib\":%.4f,\"ok\":%d}\n",
           q8_0_frame_b, (double)q8_0_frame_b / 1048576.0,
           (double)(64u * q8_0_frame_b) / 1048576.0, vram_delta, (double)stg_b / 1048576.0,
           hrc == LLB_MR_OK ? 1 : 0);
    fflush(stdout);
  }

  // Prepare deterministic root + branch tokens for live multi-branch switching benchmarks
  const int root_n   = 512;
  const int step_n   = 8;
  const int branch_n = 32;
  int32_t* root_ids   = (int32_t*)malloc((size_t)root_n * sizeof(int32_t));
  int32_t* step_ids   = (int32_t*)malloc((size_t)(64 * step_n) * sizeof(int32_t));
  int32_t* branch_ids = (int32_t*)malloc((size_t)(64 * branch_n) * sizeof(int32_t));
  if (!root_ids || !step_ids || !branch_ids) {
    free(root_ids); free(step_ids); free(branch_ids);
    return 1;
  }
  q4_minsky_fill_tokens(rt, root_ids, root_n, 111u, 0);
  q4_minsky_fill_tokens(rt, step_ids, 64 * step_n, 222u, 1);
  q4_minsky_fill_tokens(rt, branch_ids, 64 * branch_n, 333u, 1);

  // 2. Interleaved Paired 5-Round Latency Comparison at K=16 (or K=8 on tight VRAM) across FP32 / FP16 / Q8_0 / HOST-Q8_0
  {
    const Q4MinskyTier c_tier[4] = { Q4_MINSKY_TIER_VRAM, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_TIER_HOST };
    const Q4MinskySnapFmt c_fmt[4] = { Q4_MINSKY_SNAP_FP32, Q4_MINSKY_SNAP_FP16, Q4_MINSKY_SNAP_Q8_0, Q4_MINSKY_SNAP_Q8_0 };
    const char* c_lbl[4] = { "vram_fp32", "vram_fp16", "vram_q8_0", "host_q8_0" };

    size_t fv_cur = 0, tv_cur = 0;
    cuMemGetInfo(&fv_cur, &tv_cur);
    int k_paired = ((size_t)16u * fp32_frame_b + safety_b <= fv_cur) ? 16 :
                   ((size_t)8u  * fp32_frame_b + safety_b <= fv_cur) ? 8 : 4;
    if (root_n + k_paired * step_n + 64 <= rt->opts.ctx_cap) {
      double pp_ms[4][16], push_ms[4][16], pop_ms[4][16], sw_tps[4][16];
      int c_ok[4] = {1, 1, 1, 1};
      for (int r = 0; r <= n_rounds; r++) {
        int rev = (r >= 2 && (r % 2 == 0));
        for (int ord = 0; ord < 4; ord++) {
          int ci = rev ? (3 - ord) : ord;
          Q4MinskyStack st;
          if (q4_minsky_stack_init_ex(&st, rt, k_paired, c_tier[ci], c_fmt[ci]) != LLB_MR_OK) {
            c_ok[ci] = 0;
            continue;
          }
          q4_rt_reset(rt);
          int32_t tok = 0;
          if (q4_prefill_ids(rt, root_ids, root_n, &tok, NULL) != 0) {
            c_ok[ci] = 0; q4_minsky_stack_free(&st); continue;
          }
          double sum_push = 0.0, sum_pop = 0.0;
          for (int k = 0; k < k_paired; k++) {
            double pm = 0.0;
            if (q4_minsky_frame_push(&st, rt, (uint32_t)(k + 1), 0u, &pm) != LLB_MR_OK) { c_ok[ci] = 0; break; }
            sum_push += pm;
            if (q4_prefill_ids(rt, step_ids + k * step_n, step_n, &tok, NULL) != 0) { c_ok[ci] = 0; break; }
          }
          for (int k = k_paired - 1; k >= 0 && c_ok[ci]; k--) {
            double qm = 0.0;
            if (q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, &qm) != LLB_MR_OK) { c_ok[ci] = 0; break; }
            sum_pop += qm;
          }
          q4_minsky_stack_free(&st);
          if (r > 0 && c_ok[ci]) {
            int ri = r - 1;
            push_ms[ci][ri] = sum_push / (double)k_paired;
            pop_ms[ci][ri]  = sum_pop  / (double)k_paired;
            pp_ms[ci][ri]   = (sum_push + sum_pop) / (double)k_paired;
            sw_tps[ci][ri]  = (double)k_paired * 1000.0 / ((sum_push + sum_pop) > 1e-6 ? (sum_push + sum_pop) : 1e-6);
            printf("MINSKY_CONCURRENCY_PAIRED_ROUND {\"round\":%d,\"order\":\"%s\",\"k\":%d,\"cfg\":\"%s\","
                   "\"push_ms\":%.4f,\"pop_ms\":%.4f,\"push_pop_ms\":%.4f,\"switches_per_sec\":%.2f}\n",
                   r, rev ? "REV" : "FWD", k_paired, c_lbl[ci],
                   push_ms[ci][ri], pop_ms[ci][ri], pp_ms[ci][ri], sw_tps[ci][ri]);
            fflush(stdout);
          }
        }
      }
      for (int ci = 0; ci < 4; ci++) {
        if (!c_ok[ci]) continue;
        double mp  = q4_minsky_median(push_ms[ci], n_rounds);
        double mq  = q4_minsky_median(pop_ms[ci],  n_rounds);
        double mpp = q4_minsky_median(pp_ms[ci],   n_rounds);
        double msw = q4_minsky_median(sw_tps[ci],  n_rounds);
        size_t fb  = q4_minsky_frame_bytes_for(rt, c_fmt[ci]);
        printf("MINSKY_CONCURRENCY_PAIRED_SUMMARY {\"k\":%d,\"rounds\":%d,\"cfg\":\"%s\","
               "\"frame_mib\":%.4f,\"push_ms_med\":%.4f,\"pop_ms_med\":%.4f,"
               "\"push_pop_ms_med\":%.4f,\"switches_per_sec_med\":%.2f}\n",
               k_paired, n_rounds, c_lbl[ci], (double)fb / 1048576.0, mp, mq, mpp, msw);
        fflush(stdout);
      }
    }
  }

  // 3. Multi-Frame Scaling Sweep across K = {8, 16, 32, 64} simultaneous active frames in VRAM/HOST
  {
    const int ks[4] = { 8, 16, 32, 64 };
    const Q4MinskyTier s_tier[4] = { Q4_MINSKY_TIER_VRAM, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_TIER_VRAM, Q4_MINSKY_TIER_HOST };
    const Q4MinskySnapFmt s_fmt[4] = { Q4_MINSKY_SNAP_FP32, Q4_MINSKY_SNAP_FP16, Q4_MINSKY_SNAP_Q8_0, Q4_MINSKY_SNAP_Q8_0 };
    const char* s_lbl[4] = { "vram_fp32", "vram_fp16", "vram_q8_0", "host_q8_0" };

    for (int ki = 0; ki < 4; ki++) {
      int K = ks[ki];
      if (root_n + K * step_n + 64 > rt->opts.ctx_cap) continue;
      for (int ci = 0; ci < 4; ci++) {
        size_t fb = q4_minsky_frame_bytes_for(rt, s_fmt[ci]);
        size_t fv0 = 0, tv0 = 0;
        cuMemGetInfo(&fv0, &tv0);
        if (s_tier[ci] == Q4_MINSKY_TIER_VRAM && ((size_t)K * fb + safety_b > fv0)) {
          printf("MINSKY_CONCURRENCY_SCALE {\"k\":%d,\"cfg\":\"%s\",\"fits\":0,\"reason\":\"vram_headroom\","
                 "\"need_mib\":%.2f,\"vram_free_mib\":%.2f}\n",
                 K, s_lbl[ci], (double)((size_t)K * fb) / 1048576.0, (double)fv0 / 1048576.0);
          fflush(stdout);
          continue;
        }
        Q4MinskyStack st;
        if (q4_minsky_stack_init_ex(&st, rt, K, s_tier[ci], s_fmt[ci]) != LLB_MR_OK) {
          printf("MINSKY_CONCURRENCY_SCALE {\"k\":%d,\"cfg\":\"%s\",\"fits\":0,\"reason\":\"alloc_failed\"}\n",
                 K, s_lbl[ci]);
          fflush(stdout);
          continue;
        }
        size_t fv1 = 0, tv1 = 0;
        cuMemGetInfo(&fv1, &tv1);
        double stack_vram_mib = (fv0 > fv1) ? ((double)(fv0 - fv1) / 1048576.0) : 0.0;

        // Live K-simultaneous deep-stack push-all + pop-all (3 reps, median)
        double push_r[3] = {0}, pop_r[3] = {0}, pp_r[3] = {0};
        int ok = 1;
        for (int rep = 0; rep < 3 && ok; rep++) {
          q4_minsky_stack_reset(&st);
          q4_rt_reset(rt);
          int32_t tok = 0;
          if (q4_prefill_ids(rt, root_ids, root_n, &tok, NULL) != 0) { ok = 0; break; }
          double sp = 0.0, sq = 0.0;
          for (int k = 0; k < K; k++) {
            double pm = 0.0;
            if (q4_minsky_frame_push(&st, rt, (uint32_t)(k + 1), 0u, &pm) != LLB_MR_OK) { ok = 0; break; }
            sp += pm;
            if (q4_prefill_ids(rt, step_ids + k * step_n, step_n, &tok, NULL) != 0) { ok = 0; break; }
          }
          for (int k = K - 1; k >= 0 && ok; k--) {
            double qm = 0.0;
            if (q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, &qm) != LLB_MR_OK) { ok = 0; break; }
            sq += qm;
          }
          push_r[rep] = sp / (double)K;
          pop_r[rep]  = sq / (double)K;
          pp_r[rep]   = (sp + sq) / (double)K;
        }

        // Live K-branch sibling tree search from shared 512-tok root (0 root re-prefill!)
        double tree_wall_ms = 0.0, tree_sw_ms = 0.0;
        if (ok) {
          q4_minsky_stack_reset(&st);
          q4_rt_reset(rt);
          double tw0 = q4_now_ms();
          int32_t tok = 0;
          if (q4_prefill_ids(rt, root_ids, root_n, &tok, NULL) != 0) ok = 0;
          for (int b = 0; b < K && ok; b++) {
            double pm = 0.0, qm = 0.0;
            if (q4_minsky_frame_push(&st, rt, (uint32_t)(b + 1), 0u, &pm) != LLB_MR_OK) { ok = 0; break; }
            tree_sw_ms += pm;
            int32_t bt = 0;
            if (q4_prefill_ids(rt, branch_ids + b * branch_n, branch_n, &bt, NULL) != 0) { ok = 0; break; }
            for (int g = 0; g < 4; g++) {
              int32_t nxt = 0;
              if (q4_forward_chunk(rt, &bt, 1, 0, 0, &nxt, NULL) != 0) { ok = 0; break; }
              bt = nxt;
            }
            if (ok && q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, &qm) != LLB_MR_OK) { ok = 0; break; }
            tree_sw_ms += qm;
          }
          tree_wall_ms = q4_now_ms() - tw0;
        }
        q4_minsky_stack_free(&st);

        double mp  = q4_minsky_median(push_r, 3);
        double mq  = q4_minsky_median(pop_r,  3);
        double mpp = q4_minsky_median(pp_r,   3);
        double sw_s = (mpp > 1e-6) ? (1000.0 / mpp) : 0.0;
        double sw_pct = (tree_wall_ms > 1e-6) ? (tree_sw_ms * 100.0 / tree_wall_ms) : 0.0;
        printf("MINSKY_CONCURRENCY_SCALE {\"k\":%d,\"cfg\":\"%s\",\"fits\":1,\"ok\":%d,"
               "\"stack_vram_mib\":%.2f,\"push_ms_med\":%.4f,\"pop_ms_med\":%.4f,"
               "\"push_pop_ms_med\":%.4f,\"switches_per_sec\":%.2f,"
               "\"tree_wall_ms\":%.2f,\"tree_switch_ms\":%.3f,\"tree_switch_pct\":%.3f,"
               "\"root_reprefill_tokens_saved\":%d}\n",
               K, s_lbl[ci], ok, stack_vram_mib, mp, mq, mpp, sw_s,
               tree_wall_ms, tree_sw_ms, sw_pct, (K - 1) * root_n);
        fflush(stdout);
      }
    }
  }

  free(root_ids); free(step_ids); free(branch_ids);
  return 0;
}

#endif // LLB_QWEN4_H

#ifdef __cplusplus
}
#endif

#endif // LLB_MINSKY_REG_H
