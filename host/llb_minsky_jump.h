// host/llb_minsky_jump.h — Counter-Guarded Jump-Forward Decoding & Combined D1+D2 Drivers
//
// Standalone C11 header:
//   - Compiles with ZERO CUDA headers on CPU (LlbMinskyJump automaton built directly on LlbMinskyVM
//     from host/llb_minsky_reg.h: LITERAL, INC, DECJZ, EMIT_INT, SET_IMM, ADD, SUB, GEN_UNTIL, HALT,
//     coalescing CPU stepper llb_mj_collect_forced, JSON-string token guard, DECJZ budget enforcement).
//   - When included from host/llb_qwen4.h (#ifdef LLB_QWEN4_H), exposes Qwen4 serial vs coalesced
//     batched jump-forward drivers (q4_mj_run_serial / q4_mj_run_batched), D2 parity/benchmark harnesses,
//     Combined D1+D2 8-turn agent benchmark, Real Varied Agent Tasks (A/B/C), and 4K..128K KV Sweep.
#ifndef LLB_MINSKY_JUMP_H
#define LLB_MINSKY_JUMP_H

#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_minsky_reg.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Constants & Status Codes -----------------------------------------------
#define LLB_MJ_DEFAULT_MAX_CPU_STEPS 4096u
#define LLB_MJ_MAX_STOP_SUBSTR       16

typedef enum {
  LLB_MJ_OK             =  0,
  LLB_MJ_ERR_ARG        = -1,
  LLB_MJ_ERR_OOM        = -2,
  LLB_MJ_ERR_BAD_PC     = -3,
  LLB_MJ_ERR_LOOP_LIMIT = -4,
  LLB_MJ_ERR_REG        = -5,
  LLB_MJ_ERR_ENCODE     = -6,
  LLB_MJ_ERR_OVERFLOW   = -7,
  LLB_MJ_ERR_CTX        = -8,
  LLB_MJ_ERR_CUDA       = -9
} LlbMjStatus;

typedef enum {
  MJ_OP_LITERAL   = 0,  // Emit pre-tokenized deterministic span -> next
  MJ_OP_INC       = 1,  // R[reg] += 1 -> next
  MJ_OP_DECJZ     = 2,  // if R[reg] > 0: R[reg]--, goto next; else goto next_z
  MJ_OP_EMIT_INT  = 3,  // Format exact R[reg] via callback tokenizer -> next
  MJ_OP_GEN_UNTIL = 4,  // Free LLM decode until stop or DECJZ(budget_reg)==0 -> next / next_z
  MJ_OP_HALT      = 5,  // Terminate cleanly (0 GPU calls on trailing forced span)
  MJ_OP_SET_IMM   = 6,  // R[reg] = imm -> next
  MJ_OP_ADD       = 7,  // R[reg] += R[reg2] -> next
  MJ_OP_SUB       = 8   // R[reg] -= R[reg2] -> next
} LlbMjOp;

typedef enum {
  MJ_GEN_FILTER_NONE     = 0u,
  MJ_GEN_FILTER_JSON_STR = 1u  // Enforces valid JSON string body (no raw '"', '\\', ctrl, bad UTF-8)
} LlbMjGenFlags;

typedef enum {
  MJ_TOK_ACCEPT   = 0,
  MJ_TOK_STOP     = 1,
  MJ_TOK_SANITIZE = 2
} LlbMjTokAction;

// Tokenizer encode callback used by MJ_OP_EMIT_INT and literal-string helpers.
// Returns number of token IDs written (<= out_cap), or <= 0 on failure.
typedef int (*LlbMjEncodeFn)(void* ctx, const char* text, int32_t* out_ids, int out_cap);

typedef struct {
  LlbMjOp  op;
  int32_t  next;                                  // normal / DECJZ non-zero target
  int32_t  next_z;                                // DECJZ zero branch, or GEN_UNTIL budget wrap-up (-1 => next)
  int32_t  reg;                                   // primary register index
  int32_t  reg2;                                  // secondary register index (ADD/SUB)
  int64_t  imm;                                   // immediate value (SET_IMM)
  uint32_t tok_off;                               // offset into LlbMinskyJump::tok_pool (raw IDs)
  uint32_t tok_len;                               // length in LlbMinskyJump::tok_pool (raw IDs)
  uint32_t str_off;                               // offset into LlbMinskyJump::str_pool (UTF-8 text)
  uint32_t str_len;                               // length in LlbMinskyJump::str_pool (UTF-8 text)
  int      has_str;                               // 1 => coalesce UTF-8 text across LITERAL/EMIT_INT before BPE encode
  int32_t  stop_tok;                              // GEN_UNTIL exact stop token ID (-1 if unused)
  int32_t  budget_reg;                            // GEN_UNTIL DECJZ budget register (-1 if unused)
  int32_t  min_tokens;                            // GEN_UNTIL minimum tokens before natural stop allowed
  int32_t  max_tokens;                            // GEN_UNTIL fallback cap if budget_reg < 0 (<=0 => unlimited)
  uint32_t gen_flags;                             // LlbMjGenFlags bitmask
  char     stop_substr[LLB_MJ_MAX_STOP_SUBSTR];   // optional stop substring checked on decoded piece
} LlbMjNode;

typedef struct {
  LlbMjNode* nodes;
  size_t     n_nodes;
  size_t     cap_nodes;

  int32_t*   tok_pool;
  size_t     tok_len;
  size_t     tok_cap;

  char*      str_pool;
  size_t     str_len;
  size_t     str_cap;

  uint32_t   max_cpu_steps;
} LlbMinskyJump;

typedef struct {
  int32_t  pc;
  int      halted;
  int      in_gen;
  int32_t  gen_slot_tokens;
  uint64_t total_cpu_ops;
  uint64_t total_forced_tokens;
  uint64_t total_free_tokens;
  uint64_t total_jump_spans;
  uint64_t budget_wrapups;
  uint64_t natural_stops;
  uint64_t filtered_tokens;
} LlbMjExec;

// ---- Automaton Lifecycle & Builder API --------------------------------------
static inline void llb_mj_init(LlbMinskyJump* prog) {
  if (!prog) return;
  memset(prog, 0, sizeof(*prog));
  prog->max_cpu_steps = LLB_MJ_DEFAULT_MAX_CPU_STEPS;
}

static inline void llb_mj_free(LlbMinskyJump* prog) {
  if (!prog) return;
  free(prog->nodes);
  free(prog->tok_pool);
  free(prog->str_pool);
  memset(prog, 0, sizeof(*prog));
}

static inline void llb_mj_exec_init(LlbMjExec* ex, int32_t entry_pc) {
  if (!ex) return;
  memset(ex, 0, sizeof(*ex));
  ex->pc = entry_pc;
}

static inline int32_t llb_mj_push_node(LlbMinskyJump* prog, const LlbMjNode* nd) {
  if (!prog || !nd) return LLB_MJ_ERR_ARG;
  if (prog->n_nodes >= (size_t)INT32_MAX) return LLB_MJ_ERR_OVERFLOW;
  if (prog->n_nodes == prog->cap_nodes) {
    size_t new_cap = prog->cap_nodes ? prog->cap_nodes * 2u : 32u;
    if (new_cap < prog->cap_nodes || new_cap > SIZE_MAX / sizeof(LlbMjNode)) return LLB_MJ_ERR_OOM;
    LlbMjNode* nn = (LlbMjNode*)realloc(prog->nodes, new_cap * sizeof(LlbMjNode));
    if (!nn) return LLB_MJ_ERR_OOM;
    prog->nodes     = nn;
    prog->cap_nodes = new_cap;
  }
  int32_t id = (int32_t)prog->n_nodes;
  prog->nodes[prog->n_nodes++] = *nd;
  return id;
}

static inline int llb_mj_patch_next(LlbMinskyJump* prog, int32_t node_id, int32_t next_id) {
  if (!prog || node_id < 0 || (size_t)node_id >= prog->n_nodes) return LLB_MJ_ERR_BAD_PC;
  prog->nodes[node_id].next = next_id;
  return LLB_MJ_OK;
}

static inline int llb_mj_patch_next_z(LlbMinskyJump* prog, int32_t node_id, int32_t next_z_id) {
  if (!prog || node_id < 0 || (size_t)node_id >= prog->n_nodes) return LLB_MJ_ERR_BAD_PC;
  prog->nodes[node_id].next_z = next_z_id;
  return LLB_MJ_OK;
}

static inline int32_t llb_mj_add_literal_ids(LlbMinskyJump* prog, const int32_t* ids, size_t n_ids, int32_t next) {
  if (!prog) return LLB_MJ_ERR_ARG;
  if (n_ids > 0 && !ids) return LLB_MJ_ERR_ARG;
  if (n_ids > (size_t)UINT32_MAX || prog->tok_len > (size_t)UINT32_MAX - n_ids) return LLB_MJ_ERR_OVERFLOW;
  size_t need = prog->tok_len + n_ids;
  if (need > prog->tok_cap) {
    size_t new_cap = prog->tok_cap ? prog->tok_cap : 128u;
    while (new_cap < need) {
      if (new_cap > SIZE_MAX / (2u * sizeof(int32_t))) {
        new_cap = need;
        break;
      }
      new_cap *= 2u;
    }
    if (new_cap > SIZE_MAX / sizeof(int32_t)) return LLB_MJ_ERR_OOM;
    int32_t* np = (int32_t*)realloc(prog->tok_pool, new_cap * sizeof(int32_t));
    if (!np) return LLB_MJ_ERR_OOM;
    prog->tok_pool = np;
    prog->tok_cap  = new_cap;
  }
  uint32_t off = (uint32_t)prog->tok_len;
  if (n_ids > 0) {
    memcpy(prog->tok_pool + off, ids, n_ids * sizeof(int32_t));
    prog->tok_len += n_ids;
  }
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op         = MJ_OP_LITERAL;
  nd.next       = next;
  nd.next_z     = -1;
  nd.reg        = -1;
  nd.reg2       = -1;
  nd.stop_tok   = -1;
  nd.budget_reg = -1;
  nd.tok_off    = off;
  nd.tok_len    = (uint32_t)n_ids;
  return llb_mj_push_node(prog, &nd);
}

// Stores raw UTF-8 literal text so llb_mj_collect_forced coalesces consecutive LITERAL + EMIT_INT
// spans into ONE contiguous UTF-8 string before calling enc_fn (exact canonical BPE boundaries!).
static inline int32_t llb_mj_add_literal_str(LlbMinskyJump* prog, LlbMjEncodeFn enc_fn, void* enc_ctx,
                                             const char* text, int32_t next) {
  (void)enc_fn;
  (void)enc_ctx;
  if (!prog || !text) return LLB_MJ_ERR_ARG;
  size_t slen = strlen(text);
  if (slen == 0u) return llb_mj_add_literal_ids(prog, NULL, 0, next);
  if (slen > (size_t)UINT32_MAX || prog->str_len > (size_t)UINT32_MAX - slen) return LLB_MJ_ERR_OVERFLOW;
  size_t need = prog->str_len + slen + 1u;
  if (need > prog->str_cap) {
    size_t new_cap = prog->str_cap ? prog->str_cap : 256u;
    while (new_cap < need) {
      if (new_cap > SIZE_MAX / 2u) { new_cap = need; break; }
      new_cap *= 2u;
    }
    char* ns = (char*)realloc(prog->str_pool, new_cap);
    if (!ns) return LLB_MJ_ERR_OOM;
    prog->str_pool = ns;
    prog->str_cap  = new_cap;
  }
  uint32_t off = (uint32_t)prog->str_len;
  memcpy(prog->str_pool + off, text, slen);
  prog->str_len += slen;
  prog->str_pool[prog->str_len] = '\0';

  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op         = MJ_OP_LITERAL;
  nd.next       = next;
  nd.next_z     = -1;
  nd.reg        = -1;
  nd.reg2       = -1;
  nd.stop_tok   = -1;
  nd.budget_reg = -1;
  nd.str_off    = off;
  nd.str_len    = (uint32_t)slen;
  nd.has_str    = 1;
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_inc(LlbMinskyJump* prog, int32_t reg, int32_t next) {
  if (!prog || !llb_minsky_reg_valid(reg)) return LLB_MJ_ERR_REG;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_INC; nd.reg = reg; nd.reg2 = -1; nd.next = next; nd.next_z = -1;
  nd.stop_tok = -1; nd.budget_reg = -1;
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_decjz(LlbMinskyJump* prog, int32_t reg, int32_t next_nz, int32_t next_z) {
  if (!prog || !llb_minsky_reg_valid(reg)) return LLB_MJ_ERR_REG;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_DECJZ; nd.reg = reg; nd.reg2 = -1; nd.next = next_nz; nd.next_z = next_z;
  nd.stop_tok = -1; nd.budget_reg = -1;
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_emit_int(LlbMinskyJump* prog, int32_t reg, int32_t next) {
  if (!prog || !llb_minsky_reg_valid(reg)) return LLB_MJ_ERR_REG;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_EMIT_INT; nd.reg = reg; nd.reg2 = -1; nd.next = next; nd.next_z = -1;
  nd.stop_tok = -1; nd.budget_reg = -1;
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_set_imm(LlbMinskyJump* prog, int32_t reg, int64_t imm, int32_t next) {
  if (!prog || !llb_minsky_reg_valid(reg)) return LLB_MJ_ERR_REG;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_SET_IMM; nd.reg = reg; nd.reg2 = -1; nd.imm = imm; nd.next = next; nd.next_z = -1;
  nd.stop_tok = -1; nd.budget_reg = -1;
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_add(LlbMinskyJump* prog, int32_t dst_reg, int32_t src_reg, int32_t next) {
  if (!prog || !llb_minsky_reg_valid(dst_reg) || !llb_minsky_reg_valid(src_reg)) return LLB_MJ_ERR_REG;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_ADD; nd.reg = dst_reg; nd.reg2 = src_reg; nd.next = next; nd.next_z = -1;
  nd.stop_tok = -1; nd.budget_reg = -1;
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_sub(LlbMinskyJump* prog, int32_t dst_reg, int32_t src_reg, int32_t next) {
  if (!prog || !llb_minsky_reg_valid(dst_reg) || !llb_minsky_reg_valid(src_reg)) return LLB_MJ_ERR_REG;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_SUB; nd.reg = dst_reg; nd.reg2 = src_reg; nd.next = next; nd.next_z = -1;
  nd.stop_tok = -1; nd.budget_reg = -1;
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_gen_until(LlbMinskyJump* prog, int32_t stop_tok, const char* stop_substr,
                                           int32_t budget_reg, int32_t min_tokens, int32_t max_tokens,
                                           uint32_t gen_flags, int32_t next_stop, int32_t next_budget) {
  if (!prog) return LLB_MJ_ERR_ARG;
  if (budget_reg >= 0 && !llb_minsky_reg_valid(budget_reg)) return LLB_MJ_ERR_REG;
  if (min_tokens < 0) min_tokens = 0;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op         = MJ_OP_GEN_UNTIL;
  nd.next       = next_stop;
  nd.next_z     = next_budget;
  nd.reg        = -1;
  nd.reg2       = -1;
  nd.stop_tok   = stop_tok;
  nd.budget_reg = budget_reg;
  nd.min_tokens = min_tokens;
  nd.max_tokens = max_tokens;
  nd.gen_flags  = gen_flags;
  if (stop_substr && stop_substr[0] != '\0') {
    size_t sl = strlen(stop_substr);
    if (sl >= sizeof(nd.stop_substr)) sl = sizeof(nd.stop_substr) - 1u;
    memcpy(nd.stop_substr, stop_substr, sl);
    nd.stop_substr[sl] = '\0';
  }
  return llb_mj_push_node(prog, &nd);
}

static inline int32_t llb_mj_add_halt(LlbMinskyJump* prog) {
  if (!prog) return LLB_MJ_ERR_ARG;
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_HALT; nd.next = -1; nd.next_z = -1; nd.reg = -1; nd.reg2 = -1;
  nd.stop_tok = -1; nd.budget_reg = -1;
  return llb_mj_push_node(prog, &nd);
}

// Helper: flush accumulated coalesced UTF-8 string into out_jump_ids via a single enc_fn call.
static inline int llb_mj_flush_str(LlbMjEncodeFn enc_fn, void* enc_ctx,
                                   char* sbuf, size_t* io_slen,
                                   int32_t* out_jump_ids, int out_cap, int* io_n_emit) {
  if (*io_slen == 0u) return LLB_MJ_OK;
  if (!enc_fn) return LLB_MJ_ERR_ENCODE;
  sbuf[*io_slen] = '\0';
  int rem = out_cap - *io_n_emit;
  if (rem <= 0) return LLB_MJ_ERR_OVERFLOW;
  int got = enc_fn(enc_ctx, sbuf, out_jump_ids + *io_n_emit, rem);
  if (got <= 0) return LLB_MJ_ERR_ENCODE;
  if (got > rem) return LLB_MJ_ERR_OVERFLOW;
  *io_n_emit += got;
  *io_slen = 0u;
  return LLB_MJ_OK;
}

// ---- Coalescing CPU Stepper -------------------------------------------------
// Executes consecutive LITERAL/INC/DECJZ/EMIT_INT/SET_IMM/ADD/SUB transitions in nanoseconds,
// coalescing adjacent UTF-8 LITERAL + EMIT_INT spans into ONE contiguous string before BPE encoding
// (zero boundary fragmentation) and collecting all forced token IDs into out_jump_ids[0..*out_n-1].
static inline int llb_mj_collect_forced(const LlbMinskyJump* prog, LlbMinskyVM* vm, LlbMjExec* ex,
                                        LlbMjEncodeFn enc_fn, void* enc_ctx,
                                        int32_t* out_jump_ids, int out_cap, int* out_n) {
  if (!prog || !vm || !ex || !out_n) return LLB_MJ_ERR_ARG;
  if (out_cap < 0 || (out_cap > 0 && !out_jump_ids)) return LLB_MJ_ERR_ARG;
  *out_n = 0;
  if (ex->halted || ex->in_gen) return LLB_MJ_OK;

  uint32_t limit = prog->max_cpu_steps ? prog->max_cpu_steps : LLB_MJ_DEFAULT_MAX_CPU_STEPS;
  uint32_t steps = 0;
  int n_emit = 0;

  // Transactional snapshot: roll back vm->R[], vm->R_taint_mask, vm->ops_executed, and *ex on ANY error (e.g. OVERFLOW)
  int64_t   saved_R[LLB_MINSKY_NUM_REGS];
  memcpy(saved_R, vm->R, sizeof(saved_R));
  uint32_t  saved_taint  = vm->R_taint_mask;
  uint64_t  saved_vm_ops = vm->ops_executed;
  LlbMjExec saved_ex     = *ex;

  char stack_str[1024];
  char* sbuf = stack_str;
  size_t scap = sizeof(stack_str);
  size_t slen = 0u;
  int status = LLB_MJ_OK;

  for (;;) {
    if (ex->pc < 0 || (size_t)ex->pc >= prog->n_nodes) { status = LLB_MJ_ERR_BAD_PC; break; }
    const LlbMjNode* nd = &prog->nodes[ex->pc];

    if (nd->op == MJ_OP_HALT) {
      status = llb_mj_flush_str(enc_fn, enc_ctx, sbuf, &slen, out_jump_ids, out_cap, &n_emit);
      if (status == LLB_MJ_OK) { ex->halted = 1; ex->in_gen = 0; }
      break;
    }
    if (nd->op == MJ_OP_GEN_UNTIL) {
      status = llb_mj_flush_str(enc_fn, enc_ctx, sbuf, &slen, out_jump_ids, out_cap, &n_emit);
      if (status == LLB_MJ_OK) { ex->in_gen = 1; ex->gen_slot_tokens = 0; }
      break;
    }
    if (++steps > limit) { status = LLB_MJ_ERR_LOOP_LIMIT; break; }

    switch (nd->op) {
      case MJ_OP_LITERAL: {
        if (nd->has_str) {
          if ((size_t)nd->str_off > prog->str_len || (size_t)nd->str_len > prog->str_len - (size_t)nd->str_off) {
            status = LLB_MJ_ERR_OVERFLOW; break;
          }
          if (nd->str_len > 0u) {
            size_t need = slen + (size_t)nd->str_len + 1u;
            if (need > scap) {
              size_t ncap = scap * 2u;
              while (ncap < need) {
                if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
                ncap *= 2u;
              }
              char* nb = (sbuf == stack_str) ? (char*)malloc(ncap) : (char*)realloc(sbuf, ncap);
              if (!nb) { status = LLB_MJ_ERR_OOM; break; }
              if (sbuf == stack_str && slen > 0u) memcpy(nb, stack_str, slen);
              sbuf = nb; scap = ncap;
            }
            memcpy(sbuf + slen, prog->str_pool + nd->str_off, (size_t)nd->str_len);
            slen += (size_t)nd->str_len;
          }
        } else {
          status = llb_mj_flush_str(enc_fn, enc_ctx, sbuf, &slen, out_jump_ids, out_cap, &n_emit);
          if (status != LLB_MJ_OK) break;
          if ((size_t)nd->tok_off > prog->tok_len || (size_t)nd->tok_len > prog->tok_len - (size_t)nd->tok_off) {
            status = LLB_MJ_ERR_OVERFLOW; break;
          }
          if ((size_t)nd->tok_len > (size_t)(out_cap - n_emit)) {
            status = LLB_MJ_ERR_OVERFLOW; break;
          }
          if (nd->tok_len > 0u) {
            memcpy(out_jump_ids + n_emit, prog->tok_pool + nd->tok_off, (size_t)nd->tok_len * sizeof(int32_t));
            n_emit += (int)nd->tok_len;
          }
        }
        ex->pc = nd->next;
        break;
      }
      case MJ_OP_INC: {
        if (llb_minsky_inc(vm, nd->reg) != LLB_MR_OK) { status = LLB_MJ_ERR_REG; break; }
        ex->pc = nd->next;
        break;
      }
      case MJ_OP_DECJZ: {
        int is_z = 0;
        if (llb_minsky_decjz(vm, nd->reg, &is_z) != LLB_MR_OK) { status = LLB_MJ_ERR_REG; break; }
        ex->pc = is_z ? nd->next_z : nd->next;
        break;
      }
      case MJ_OP_SET_IMM: {
        if (llb_minsky_set(vm, nd->reg, nd->imm) != LLB_MR_OK) { status = LLB_MJ_ERR_REG; break; }
        ex->pc = nd->next;
        break;
      }
      case MJ_OP_ADD: {
        if (llb_minsky_add(vm, nd->reg, nd->reg2) != LLB_MR_OK) { status = LLB_MJ_ERR_REG; break; }
        ex->pc = nd->next;
        break;
      }
      case MJ_OP_SUB: {
        if (llb_minsky_sub(vm, nd->reg, nd->reg2) != LLB_MR_OK) { status = LLB_MJ_ERR_REG; break; }
        ex->pc = nd->next;
        break;
      }
      case MJ_OP_EMIT_INT: {
        int64_t val = 0;
        if (llb_minsky_get(vm, nd->reg, &val) != LLB_MR_OK) { status = LLB_MJ_ERR_REG; break; }
        if (!enc_fn) { status = LLB_MJ_ERR_ENCODE; break; }
        char ibuf[32];
        int ilen = snprintf(ibuf, sizeof(ibuf), "%" PRId64, val);
        if (ilen <= 0 || ilen >= (int)sizeof(ibuf)) { status = LLB_MJ_ERR_ENCODE; break; }
        size_t need = slen + (size_t)ilen + 1u;
        if (need > scap) {
          size_t ncap = scap * 2u;
          while (ncap < need) {
            if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
            ncap *= 2u;
          }
          char* nb = (sbuf == stack_str) ? (char*)malloc(ncap) : (char*)realloc(sbuf, ncap);
          if (!nb) { status = LLB_MJ_ERR_OOM; break; }
          if (sbuf == stack_str && slen > 0u) memcpy(nb, stack_str, slen);
          sbuf = nb; scap = ncap;
        }
        memcpy(sbuf + slen, ibuf, (size_t)ilen);
        slen += (size_t)ilen;
        ex->pc = nd->next;
        break;
      }
      default:
        status = LLB_MJ_ERR_BAD_PC;
        break;
    }
    if (status != LLB_MJ_OK) break;
    ex->total_cpu_ops++;
  }

  if (sbuf != stack_str) free(sbuf);
  if (status != LLB_MJ_OK) {
    memcpy(vm->R, saved_R, sizeof(saved_R));
    vm->R_taint_mask = saved_taint;
    vm->ops_executed = saved_vm_ops;
    *ex = saved_ex;
    return status;
  }

  *out_n = n_emit;
  if (n_emit > 0) {
    ex->total_forced_tokens += (uint64_t)n_emit;
    ex->total_jump_spans++;
  }
  return LLB_MJ_OK;
}

// ---- GEN_UNTIL Exact DECJZ Budget Guard & JSON-Safe Token Classifier --------
// Split into two exact primitives so natural stop (`"`) NEVER spuriously decrements R[budget_reg]:
//   1) llb_mj_gen_is_exhausted: takes DECJZ zero-branch ONLY when R[budget_reg] <= 0 (or max_tokens reached).
//   2) llb_mj_gen_consume_budget: calls DECJZ ONLY when actually emitting a genuine free token.
// Invariant: R[budget_reg] == initial_budget - emitted_free_tokens ALWAYS!
static inline int llb_mj_gen_is_exhausted(const LlbMinskyJump* prog, LlbMinskyVM* vm,
                                          LlbMjExec* ex, int* out_exhausted) {
  if (!prog || !vm || !ex || !out_exhausted) return LLB_MJ_ERR_ARG;
  *out_exhausted = 0;
  if (!ex->in_gen || ex->pc < 0 || (size_t)ex->pc >= prog->n_nodes) return LLB_MJ_ERR_BAD_PC;
  const LlbMjNode* nd = &prog->nodes[ex->pc];
  if (nd->op != MJ_OP_GEN_UNTIL) return LLB_MJ_ERR_BAD_PC;

  if (nd->budget_reg >= 0) {
    int64_t rem = 0;
    if (llb_minsky_get(vm, nd->budget_reg, &rem) != LLB_MR_OK) return LLB_MJ_ERR_REG;
    if (rem <= 0) {
      int is_z = 0;
      if (llb_minsky_decjz(vm, nd->budget_reg, &is_z) != LLB_MR_OK) return LLB_MJ_ERR_REG;
      ex->total_cpu_ops++;
      ex->pc = (nd->next_z >= 0) ? nd->next_z : nd->next;
      ex->in_gen = 0;
      ex->budget_wrapups++;
      *out_exhausted = 1;
      return LLB_MJ_OK;
    }
  } else if (nd->max_tokens > 0 && ex->gen_slot_tokens >= nd->max_tokens) {
    ex->pc = (nd->next_z >= 0) ? nd->next_z : nd->next;
    ex->in_gen = 0;
    ex->budget_wrapups++;
    *out_exhausted = 1;
    return LLB_MJ_OK;
  }
  return LLB_MJ_OK;
}

static inline int llb_mj_gen_consume_budget(const LlbMinskyJump* prog, LlbMinskyVM* vm, LlbMjExec* ex) {
  if (!prog || !vm || !ex) return LLB_MJ_ERR_ARG;
  if (!ex->in_gen || ex->pc < 0 || (size_t)ex->pc >= prog->n_nodes) return LLB_MJ_ERR_BAD_PC;
  const LlbMjNode* nd = &prog->nodes[ex->pc];
  if (nd->op != MJ_OP_GEN_UNTIL) return LLB_MJ_ERR_BAD_PC;
  if (nd->budget_reg >= 0) {
    int is_z = 0;
    if (llb_minsky_decjz(vm, nd->budget_reg, &is_z) != LLB_MR_OK) return LLB_MJ_ERR_REG;
    ex->total_cpu_ops++;
    if (is_z) return LLB_MJ_ERR_OVERFLOW;
  }
  return LLB_MJ_OK;
}

static inline int64_t llb_mj_gen_budget_rem(const LlbMinskyJump* prog, const LlbMinskyVM* vm, const LlbMjExec* ex) {
  if (!prog || !vm || !ex || !ex->in_gen || ex->pc < 0 || (size_t)ex->pc >= prog->n_nodes) return 0;
  const LlbMjNode* nd = &prog->nodes[ex->pc];
  if (nd->budget_reg >= 0) {
    int64_t v = 0;
    if (llb_minsky_get(vm, nd->budget_reg, &v) != LLB_MR_OK) return 0;
    return v > 0 ? v : 0;
  }
  if (nd->max_tokens > 0) {
    int64_t rem = (int64_t)nd->max_tokens - (int64_t)ex->gen_slot_tokens;
    return rem > 0 ? rem : 0;
  }
  return INT64_MAX;
}

static inline int llb_mj_utf8_complete(const char* s) {
  if (!s) return 0;
  const unsigned char* p = (const unsigned char*)s;
  while (*p) {
    unsigned char c = *p;
    if (c < 0x80u) {
      p++;
    } else if ((c & 0xE0u) == 0xC0u) {
      if ((p[1] & 0xC0u) != 0x80u || c < 0xC2u) return 0;
      p += 2;
    } else if ((c & 0xF0u) == 0xE0u) {
      if ((p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u) return 0;
      if (c == 0xE0u && p[1] < 0xA0u) return 0;
      if (c == 0xEDu && p[1] >= 0xA0u) return 0; // UTF-16 surrogates invalid
      p += 3;
    } else if ((c & 0xF8u) == 0xF0u) {
      if ((p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u || (p[3] & 0xC0u) != 0x80u) return 0;
      if (c == 0xF0u && p[1] < 0x90u) return 0;
      if (c > 0xF4u || (c == 0xF4u && p[1] >= 0x90u)) return 0;
      p += 4;
    } else {
      return 0;
    }
  }
  return 1;
}

static inline LlbMjTokAction llb_mj_gen_classify_tok(const LlbMjNode* nd, int32_t slot_tokens,
                                                     int32_t tok, int32_t eos_tok, int32_t pad_tok,
                                                     const char* piece) {
  if (!nd || nd->op != MJ_OP_GEN_UNTIL) return MJ_TOK_STOP;
  int is_stop_tok = (nd->stop_tok >= 0 && tok == nd->stop_tok);
  int is_eog      = (eos_tok >= 0 && tok == eos_tok) || (pad_tok >= 0 && tok == pad_tok);
  int has_sub     = (nd->stop_substr[0] != '\0' && piece != NULL && strstr(piece, nd->stop_substr) != NULL);

  if (nd->gen_flags & MJ_GEN_FILTER_JSON_STR) {
    int has_quote = 0, has_nl = 0, has_bad = 0;
    if (!piece || piece[0] == '\0') {
      has_bad = 1;
    } else {
      for (const unsigned char* p = (const unsigned char*)piece; *p; p++) {
        unsigned char c = *p;
        if (c == '"') has_quote = 1;
        else if (c == '\n' || c == '\r') has_nl = 1;
        else if (c == '\\' || c < 0x20u || c == 0x7Fu) has_bad = 1;
      }
      if (!has_bad && !llb_mj_utf8_complete(piece)) has_bad = 1;
    }
    if (is_stop_tok || is_eog || has_sub || has_quote || has_nl) {
      return (slot_tokens >= nd->min_tokens) ? MJ_TOK_STOP : MJ_TOK_SANITIZE;
    }
    if (has_bad) return MJ_TOK_SANITIZE;
    return MJ_TOK_ACCEPT;
  }

  if (is_stop_tok || is_eog || has_sub) {
    return (slot_tokens >= nd->min_tokens) ? MJ_TOK_STOP : MJ_TOK_SANITIZE;
  }
  return MJ_TOK_ACCEPT;
}

// Extracts a JSON-string-safe prefix before an embedded closing quote (e.g. `."`, `)"`, `ok",`).
// Returns prefix byte length (> 0) if piece has `"` at q_pos > 0 and piece[0..q_pos-1] is valid
// complete UTF-8 with zero backslashes, newlines, or control characters; else 0.
static inline size_t llb_mj_extract_safe_quote_prefix(const char* piece, char* out_pfx, size_t out_cap) {
  if (!piece || !out_pfx || out_cap < 2u) return 0u;
  const char* q = strchr(piece, '"');
  if (!q || q == piece) return 0u;
  size_t plen = (size_t)(q - piece);
  if (plen >= out_cap) return 0u;
  for (size_t i = 0; i < plen; i++) {
    unsigned char c = (unsigned char)piece[i];
    if (c == '\\' || c < 0x20u || c == 0x7Fu) return 0u;
  }
  memcpy(out_pfx, piece, plen);
  out_pfx[plen] = '\0';
  if (!llb_mj_utf8_complete(out_pfx)) return 0u;
  return plen;
}

// Faithfully JSON-escapes unsafe piece bytes (`\` -> `\\`, `\t` -> `\t`, strips non-printable ctrl
// and incomplete UTF-8 sequences, stops before raw `"` or newline). Never fabricates synthetic text!
static inline size_t llb_mj_json_escape_piece(const char* piece, char* out, size_t out_cap) {
  if (!piece || !out || out_cap < 2u) return 0u;
  size_t w = 0u;
  const unsigned char* p = (const unsigned char*)piece;
  while (*p) {
    unsigned char c = *p;
    if (c == '"' || c == '\n' || c == '\r') break;
    if (c == '\\') {
      if (w + 2u >= out_cap) break;
      out[w++] = '\\'; out[w++] = '\\';
      p++;
    } else if (c == '\t') {
      if (w + 2u >= out_cap) break;
      out[w++] = '\\'; out[w++] = 't';
      p++;
    } else if (c < 0x20u || c == 0x7Fu) {
      p++;
    } else if (c < 0x80u) {
      if (w + 1u >= out_cap) break;
      out[w++] = (char)c;
      p++;
    } else {
      // Only copy complete valid UTF-8 sequences; skip split/invalid bytes cleanly
      int cl = 0;
      if ((c & 0xE0u) == 0xC0u && c >= 0xC2u && (p[1] & 0xC0u) == 0x80u) cl = 2;
      else if ((c & 0xF0u) == 0xE0u && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u &&
               !(c == 0xE0u && p[1] < 0xA0u) && !(c == 0xEDu && p[1] >= 0xA0u)) cl = 3;
      else if ((c & 0xF8u) == 0xF0u && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u &&
               (p[3] & 0xC0u) == 0x80u && !(c == 0xF0u && p[1] < 0x90u) &&
               !(c > 0xF4u || (c == 0xF4u && p[1] >= 0x90u))) cl = 4;
      if (cl > 0 && w + (size_t)cl < out_cap) {
        for (int k = 0; k < cl; k++) out[w++] = (char)p[k];
        p += cl;
      } else {
        p++;
      }
    }
  }
  out[w] = '\0';
  return w;
}

// Atomic all-or-nothing budget check for multi-token escaped/prefix spans: never slice an
// escaped sequence like `\\` mid-token (which would emit a trailing lone `\` before `"` -> invalid JSON).
static inline int llb_mj_atomic_tok_span_fits(int n_toks, int max_toks, int64_t rem_b) {
  return (n_toks > 0 && n_toks <= max_toks && (int64_t)n_toks <= rem_b) ? 1 : 0;
}

static inline void llb_mj_gen_finish_stop(const LlbMinskyJump* prog, LlbMjExec* ex) {
  if (!prog || !ex || !ex->in_gen) return;
  if (ex->pc >= 0 && (size_t)ex->pc < prog->n_nodes) {
    ex->pc = prog->nodes[ex->pc].next;
  }
  ex->in_gen = 0;
  ex->natural_stops++;
}

static inline void llb_mj_gen_record_emit(LlbMjExec* ex, int was_sanitized) {
  if (!ex) return;
  ex->gen_slot_tokens++;
  ex->total_free_tokens++;
  if (was_sanitized) ex->filtered_tokens++;
}

// ============================================================================
// Qwen4 Batched GPU Jump-Forward Driver & Benchmarks (ONLY inside llb_qwen4.h)
// ============================================================================
#ifdef LLB_QWEN4_H

static inline int q4_mj_encode_cb(void* ctx, const char* text, int32_t* out_ids, int out_cap) {
  const Q4Tokenizer* tok = (const Q4Tokenizer*)ctx;
  if (!tok || !text) return -1;
  return q4_tok_encode(tok, text, 0, out_ids, out_cap);
}

// Space token ID used ONLY to sanitize stray EOS/PAD tokens inside raw corpus files (never injected into JSON).
static inline int32_t q4_mj_safe_fallback_tok(const Q4Runtime* rt) {
  int32_t ids[8];
  int got = q4_tok_encode(&rt->meta.tok, " ", 0, ids, 8);
  if (got >= 1 && ids[0] >= 0 && ids[0] < rt->meta.hp.n_vocab) return ids[0];
  return 220;
}

typedef struct {
  int32_t* out_tokens;
  int      n_tokens;
  int      cap_tokens;

  int      n_free_tokens;
  int      n_forced_tokens;
  int      gpu_calls;
  int      jump_spans;
  int      budget_wrapups;
  int      natural_stops;
  int      filtered_tokens;
  uint64_t cpu_ops;

  double   wall_ms;
  double   jump_sync_ms;
  double   free_decode_ms;

  // Optional per-jump post-jump logit capture (for exact serial vs batched parity checks)
  int      max_captured_jumps;
  int      n_captured_jumps;
  int      vocab_size;
  float*   captured_logits;     // [max_captured_jumps * vocab_size]
  int*     captured_jump_k;     // [max_captured_jumps]
  int32_t* captured_jump_pred;  // [max_captured_jumps]
  int*     captured_jump_pos;   // [max_captured_jumps]
} Q4MjRunResult;

static inline void q4_mj_result_init(Q4MjRunResult* res, int init_tok_cap, int max_cap_jumps, int vocab_size) {
  memset(res, 0, sizeof(*res));
  if (init_tok_cap < 64) init_tok_cap = 64;
  res->out_tokens = (int32_t*)malloc((size_t)init_tok_cap * sizeof(int32_t));
  res->cap_tokens = res->out_tokens ? init_tok_cap : 0;
  if (max_cap_jumps > 0 && vocab_size > 0) {
    res->max_captured_jumps = max_cap_jumps;
    res->vocab_size         = vocab_size;
    res->captured_logits    = (float*)malloc((size_t)max_cap_jumps * (size_t)vocab_size * sizeof(float));
    res->captured_jump_k    = (int*)calloc((size_t)max_cap_jumps, sizeof(int));
    res->captured_jump_pred = (int32_t*)calloc((size_t)max_cap_jumps, sizeof(int32_t));
    res->captured_jump_pos  = (int*)calloc((size_t)max_cap_jumps, sizeof(int));
    if (!res->captured_logits || !res->captured_jump_k || !res->captured_jump_pred || !res->captured_jump_pos) {
      free(res->captured_logits); free(res->captured_jump_k);
      free(res->captured_jump_pred); free(res->captured_jump_pos);
      res->captured_logits = NULL; res->captured_jump_k = NULL;
      res->captured_jump_pred = NULL; res->captured_jump_pos = NULL;
      res->max_captured_jumps = 0;
    }
  }
}

static inline void q4_mj_result_free(Q4MjRunResult* res) {
  if (!res) return;
  free(res->out_tokens);
  free(res->captured_logits);
  free(res->captured_jump_k);
  free(res->captured_jump_pred);
  free(res->captured_jump_pos);
  memset(res, 0, sizeof(*res));
}

static inline int q4_mj_append_out(Q4MjRunResult* res, const int32_t* toks, int n) {
  if (n <= 0) return LLB_MJ_OK;
  if (res->n_tokens + n > res->cap_tokens) {
    int nc = res->cap_tokens ? res->cap_tokens : 256;
    while (nc < res->n_tokens + n) {
      if (nc > INT_MAX / 2) return LLB_MJ_ERR_OOM;
      nc *= 2;
    }
    int32_t* np = (int32_t*)realloc(res->out_tokens, (size_t)nc * sizeof(int32_t));
    if (!np) return LLB_MJ_ERR_OOM;
    res->out_tokens = np;
    res->cap_tokens = nc;
  }
  memcpy(res->out_tokens + res->n_tokens, toks, (size_t)n * sizeof(int32_t));
  res->n_tokens += n;
  return LLB_MJ_OK;
}

static inline char* q4_mj_detok_alloc(const Q4Tokenizer* tok, const int32_t* ids, int n) {
  size_t cap = (size_t)(n > 0 ? n : 1) * 8u + 64u;
  char* buf = (char*)malloc(cap);
  if (!buf) return NULL;
  size_t len = 0;
  buf[0] = '\0';
  char piece[256];
  for (int i = 0; i < n; i++) {
    int pl = q4_tok_piece(tok, ids[i], piece, (int)sizeof(piece));
    if (pl <= 0) continue;
    if (len + (size_t)pl + 1u > cap) {
      while (len + (size_t)pl + 1u > cap) cap *= 2u;
      char* nb = (char*)realloc(buf, cap);
      if (!nb) { free(buf); return NULL; }
      buf = nb;
    }
    memcpy(buf + len, piece, (size_t)pl);
    len += (size_t)pl;
    buf[len] = '\0';
  }
  return buf;
}

// Core driver executing LlbMinskyJump against live Q4Runtime + LlbMinskyVM.
// batched == 0 (Arm A): feeds every forced token serially 1-by-1 via q4_forward_chunk(M=1).
// batched == 1 (Arm B): coalesces [last_free, jump_ids...] into ONE batched q4_forward_chunk(M=k),
//                       chunked by rt->m_max if k > rt->m_max.
// sync_on_halt == 0: skip syncing trailing HALT span (0 GPU calls — sound on terminal turn or before POP!).
// sync_on_halt == 1: sync trailing [pending..., HALT span] into KV/GDN (required for flat multi-turn!).
static inline int q4_mj_run_ex(Q4Runtime* rt, const LlbMinskyJump* prog, LlbMinskyVM* vm,
                               int batched, int sync_on_halt, int32_t initial_pred_tok, int has_initial_pred,
                               int capture_logits, Q4MjRunResult* res) {
  if (!rt || !prog || !vm || !res) return LLB_MJ_ERR_ARG;

  int jump_cap = 2048;
  int32_t* jump_buf = (int32_t*)malloc((size_t)jump_cap * sizeof(int32_t));
  int32_t* sync_buf = (int32_t*)malloc((size_t)(jump_cap + 32) * sizeof(int32_t));
  if (!jump_buf || !sync_buf) {
    free(jump_buf); free(sync_buf);
    return LLB_MJ_ERR_OOM;
  }

  LlbMjExec ex;
  llb_mj_exec_init(&ex, 0);
  int32_t pred_tok       = initial_pred_tok;
  int     has_pred       = has_initial_pred ? 1 : 0;
  int32_t pending_buf[32];
  int     pending_n      = 0;
  int32_t eos_tok        = rt->meta.hp.eos_token_id;
  int32_t pad_tok        = rt->meta.hp.pad_token_id;
  int     V              = rt->meta.hp.n_vocab;
  int     status         = LLB_MJ_OK;

  double t_all0 = q4_now_ms();
  while (!ex.halted) {
    int jump_n = 0;
    int rc = llb_mj_collect_forced(prog, vm, &ex, q4_mj_encode_cb, (void*)&rt->meta.tok,
                                   jump_buf, jump_cap, &jump_n);
    if (rc != LLB_MJ_OK) { status = rc; goto cleanup; }

    if (jump_n > 0) {
      if (q4_mj_append_out(res, jump_buf, jump_n) != LLB_MJ_OK) { status = LLB_MJ_ERR_OOM; goto cleanup; }
    }

    int sync_n = 0;
    if (pending_n > 0) {
      memcpy(sync_buf, pending_buf, (size_t)pending_n * sizeof(int32_t));
      sync_n += pending_n;
    }
    if (jump_n > 0) {
      memcpy(sync_buf + sync_n, jump_buf, (size_t)jump_n * sizeof(int32_t));
      sync_n += jump_n;
    }

    if (ex.halted) {
      if (sync_n > 0 && (!batched || sync_on_halt)) {
        if (rt->pos + sync_n > rt->opts.ctx_cap) { status = LLB_MJ_ERR_CTX; goto cleanup; }
        double ts0 = q4_now_ms();
        if (batched) {
          int off = 0;
          while (off < sync_n) {
            int ch = sync_n - off;
            if (ch > rt->m_max) ch = rt->m_max;
            int is_last = (off + ch == sync_n);
            if (q4_forward_chunk(rt, sync_buf + off, ch, 0, 0, is_last ? &pred_tok : NULL, NULL) != 0) {
              status = LLB_MJ_ERR_CUDA; goto cleanup;
            }
            res->gpu_calls++;
            off += ch;
          }
        } else {
          for (int i = 0; i < sync_n; i++) {
            int32_t nxt = 0;
            if (q4_forward_chunk(rt, &sync_buf[i], 1, 0, 0, &nxt, NULL) != 0) {
              status = LLB_MJ_ERR_CUDA; goto cleanup;
            }
            res->gpu_calls++;
          }
        }
        res->jump_sync_ms += q4_now_ms() - ts0;
      }
      pending_n = 0;
      break;
    }

    if (sync_n > 0) {
      if (rt->pos + sync_n > rt->opts.ctx_cap) { status = LLB_MJ_ERR_CTX; goto cleanup; }
      int want_cap = (capture_logits && res->captured_logits && res->n_captured_jumps < res->max_captured_jumps);
      float* lg_dst = want_cap ? (res->captured_logits + (size_t)res->n_captured_jumps * (size_t)V) : NULL;
      double ts0 = q4_now_ms();
      if (batched) {
        int off = 0;
        while (off < sync_n) {
          int ch = sync_n - off;
          if (ch > rt->m_max) ch = rt->m_max;
          int is_last = (off + ch == sync_n);
          if (q4_forward_chunk(rt, sync_buf + off, ch, 0, 0,
                               is_last ? &pred_tok : NULL,
                               is_last ? lg_dst : NULL) != 0) {
            status = LLB_MJ_ERR_CUDA; goto cleanup;
          }
          res->gpu_calls++;
          off += ch;
        }
      } else {
        for (int i = 0; i < sync_n; i++) {
          int is_last = (i == sync_n - 1);
          int32_t nxt = 0;
          if (q4_forward_chunk(rt, &sync_buf[i], 1, 0, 0, &nxt, is_last ? lg_dst : NULL) != 0) {
            status = LLB_MJ_ERR_CUDA; goto cleanup;
          }
          res->gpu_calls++;
          if (is_last) pred_tok = nxt;
        }
      }
      res->jump_sync_ms += q4_now_ms() - ts0;
      if (want_cap) {
        res->captured_jump_k[res->n_captured_jumps]    = sync_n;
        res->captured_jump_pred[res->n_captured_jumps] = pred_tok;
        res->captured_jump_pos[res->n_captured_jumps]  = rt->pos;
        res->n_captured_jumps++;
      }
      pending_n = 0;
      has_pred = 1;
    }

    const LlbMjNode* gnd = &prog->nodes[ex.pc];
    while (ex.in_gen) {
      int exhausted = 0;
      rc = llb_mj_gen_is_exhausted(prog, vm, &ex, &exhausted);
      if (rc != LLB_MJ_OK) { status = rc; goto cleanup; }
      if (exhausted) break;

      if (pending_n > 0) {
        if (rt->pos + pending_n > rt->opts.ctx_cap) { status = LLB_MJ_ERR_CTX; goto cleanup; }
        double tf0 = q4_now_ms();
        for (int pi = 0; pi < pending_n; pi++) {
          int32_t nxt = 0;
          if (q4_forward_chunk(rt, &pending_buf[pi], 1, 0, 0, &nxt, NULL) != 0) {
            status = LLB_MJ_ERR_CUDA; goto cleanup;
          }
          res->gpu_calls++;
          if (pi == pending_n - 1) pred_tok = nxt;
        }
        res->free_decode_ms += q4_now_ms() - tf0;
        pending_n = 0;
        has_pred = 1;
      }
      if (!has_pred) { status = LLB_MJ_ERR_ARG; goto cleanup; }

      char piece[256];
      piece[0] = '\0';
      int pl = q4_tok_piece(&rt->meta.tok, pred_tok, piece, (int)sizeof(piece));
      if (pl <= 0) piece[0] = '\0';
      LlbMjTokAction act = llb_mj_gen_classify_tok(gnd, ex.gen_slot_tokens, pred_tok, eos_tok, pad_tok, piece);
      if (act == MJ_TOK_STOP) {
        // BPE merged closing-quote recovery (e.g. `."`, `)"`, `verified"`): preserve clean prefix
        // before `"` (within exact DECJZ budget!) and coalesce [prefix..., closing_literal...] in next jump!
        if (gnd->gen_flags & MJ_GEN_FILTER_JSON_STR) {
          char pfx[256];
          size_t plen = llb_mj_extract_safe_quote_prefix(piece, pfx, sizeof(pfx));
          if (plen > 0u) {
            int32_t pids[16];
            int pn = q4_tok_encode(&rt->meta.tok, pfx, 0, pids, 16);
            int64_t rem_b = llb_mj_gen_budget_rem(prog, vm, &ex);
            if (llb_mj_atomic_tok_span_fits(pn, 16, rem_b)) {
              if (q4_mj_append_out(res, pids, pn) != LLB_MJ_OK) { status = LLB_MJ_ERR_OOM; goto cleanup; }
              for (int k = 0; k < pn; k++) {
                if (llb_mj_gen_consume_budget(prog, vm, &ex) != LLB_MJ_OK) { status = LLB_MJ_ERR_REG; goto cleanup; }
                llb_mj_gen_record_emit(&ex, 0);
                pending_buf[k] = pids[k];
              }
              pending_n = pn;
            }
          }
        }
        llb_mj_gen_finish_stop(prog, &ex);
        break;
      }
      if (act == MJ_TOK_SANITIZE) {
        // NEVER inject synthetic `" ok"` text! Faithfully JSON-escape genuine model text (e.g. `\` -> `\\`)
        // or extract safe prefix before `"` if present; if nothing safe remains, terminate field cleanly!
        int emitted_any = 0;
        if (gnd->gen_flags & MJ_GEN_FILTER_JSON_STR) {
          char esc[512];
          size_t elen = llb_mj_json_escape_piece(piece, esc, sizeof(esc));
          if (elen > 0u) {
            int32_t eids[16];
            int en = q4_tok_encode(&rt->meta.tok, esc, 0, eids, 16);
            int64_t rem_b = llb_mj_gen_budget_rem(prog, vm, &ex);
            if (llb_mj_atomic_tok_span_fits(en, 16, rem_b)) {
              if (q4_mj_append_out(res, eids, en) != LLB_MJ_OK) { status = LLB_MJ_ERR_OOM; goto cleanup; }
              for (int k = 0; k < en; k++) {
                if (llb_mj_gen_consume_budget(prog, vm, &ex) != LLB_MJ_OK) { status = LLB_MJ_ERR_REG; goto cleanup; }
                llb_mj_gen_record_emit(&ex, 1);
                pending_buf[k] = eids[k];
              }
              pending_n = en;
              emitted_any = 1;
            }
          }
        }
        if (!emitted_any || strchr(piece, '"') != NULL || strchr(piece, '\n') != NULL ||
            pred_tok == eos_tok || pred_tok == pad_tok) {
          llb_mj_gen_finish_stop(prog, &ex);
          break;
        }
        continue;
      }
      if (llb_mj_gen_consume_budget(prog, vm, &ex) != LLB_MJ_OK) { status = LLB_MJ_ERR_REG; goto cleanup; }
      if (q4_mj_append_out(res, &pred_tok, 1) != LLB_MJ_OK) { status = LLB_MJ_ERR_OOM; goto cleanup; }
      llb_mj_gen_record_emit(&ex, 0);
      pending_buf[0] = pred_tok;
      pending_n = 1;
    }
  }

cleanup:
  res->wall_ms         = q4_now_ms() - t_all0;
  res->n_free_tokens   = (int)ex.total_free_tokens;
  res->n_forced_tokens = (int)ex.total_forced_tokens;
  res->jump_spans      = (int)ex.total_jump_spans;
  res->budget_wrapups  = (int)ex.budget_wrapups;
  res->natural_stops   = (int)ex.natural_stops;
  res->filtered_tokens = (int)ex.filtered_tokens;
  res->cpu_ops         = ex.total_cpu_ops;
  free(jump_buf);
  free(sync_buf);
  return status;
}

static inline int q4_mj_run_serial(Q4Runtime* rt, const LlbMinskyJump* prog, LlbMinskyVM* vm,
                                   int32_t initial_pred_tok, int has_initial_pred,
                                   int capture_logits, Q4MjRunResult* res) {
  return q4_mj_run_ex(rt, prog, vm, 0, 1, initial_pred_tok, has_initial_pred, capture_logits, res);
}

static inline int q4_mj_run_batched(Q4Runtime* rt, const LlbMinskyJump* prog, LlbMinskyVM* vm,
                                    int sync_on_halt, int32_t initial_pred_tok, int has_initial_pred,
                                    int capture_logits, Q4MjRunResult* res) {
  return q4_mj_run_ex(rt, prog, vm, 1, sync_on_halt, initial_pred_tok, has_initial_pred, capture_logits, res);
}

// ---- Exact Logit Comparison Helper (Cosine Sim, KL(P||Q), Max Abs Diff) -----
static inline void q4_mj_compare_logits(const float* a, const float* b, int V,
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

// ---- Real Repository Corpus Loader (Zero Dummy Token Loops!) ----------------
static inline char* q4_mj_read_file_slice(const char* repo_root, const char* rel_path,
                                          size_t byte_off, size_t max_bytes, size_t* out_len) {
  if (out_len) *out_len = 0;
  char path[4096];
  if (repo_root && repo_root[0] != '\0') {
    snprintf(path, sizeof(path), "%s/%s", repo_root, rel_path);
  } else {
    snprintf(path, sizeof(path), "%s", rel_path);
  }
  FILE* fp = fopen(path, "rb");
  if (!fp) {
    // Fallback to relative path in current working directory
    fp = fopen(rel_path, "rb");
    if (!fp) return NULL;
  }
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
  long sz = ftell(fp);
  if (sz <= 0) { fclose(fp); return NULL; }
  size_t usz = (size_t)sz;
  if (byte_off >= usz) byte_off = 0;
  size_t want = usz - byte_off;
  if (max_bytes > 0 && want > max_bytes) want = max_bytes;
  if (fseek(fp, (long)byte_off, SEEK_SET) != 0) { fclose(fp); return NULL; }
  char* buf = (char*)malloc(want + 1u);
  if (!buf) { fclose(fp); return NULL; }
  size_t got = fread(buf, 1, want, fp);
  fclose(fp);
  buf[got] = '\0';
  if (out_len) *out_len = got;
  return buf;
}

// Tokenizes real source/doc files from the repository into dst[0..need_toks-1] (0 dummy tokens).
static inline int q4_mj_fill_real_tokens_from_file(const Q4Runtime* rt, const char* repo_root,
                                                   const char* rel_path, size_t byte_off,
                                                   int32_t* dst, int need_toks) {
  if (!rt || !dst || need_toks <= 0) return -1;
  // Read ~6 bytes/token so we comfortably exceed need_toks from real text
  size_t want_bytes = (size_t)need_toks * 6u + 4096u;
  size_t got_bytes = 0;
  char* txt = q4_mj_read_file_slice(repo_root, rel_path, byte_off, want_bytes, &got_bytes);
  if (!txt || got_bytes == 0) {
    free(txt);
    return -1;
  }
  int cap = need_toks * 2 + 1024;
  int32_t* tmp = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
  if (!tmp) { free(txt); return -1; }
  int got = q4_tok_encode(&rt->meta.tok, txt, 0, tmp, cap);
  free(txt);
  if (got <= 0) { free(tmp); return -1; }
  if (got > cap) got = cap;
  int32_t eos = rt->meta.hp.eos_token_id, pad = rt->meta.hp.pad_token_id;
  int32_t spc = q4_mj_safe_fallback_tok(rt);
  int filled = 0;
  while (filled < need_toks) {
    for (int i = 0; i < got && filled < need_toks; i++) {
      int32_t t = tmp[i];
      if (t == eos || t == pad || t < 0 || t >= rt->meta.hp.n_vocab) t = spc;
      dst[filled++] = t;
    }
  }
  free(tmp);
  return 0;
}

// Builds a large contiguous real-text token stream (up to 140K+ real tokens!) across real repo files.
static inline int q4_mj_build_real_corpus(const Q4Runtime* rt, const char* repo_root,
                                          int32_t* dst, int need_toks) {
  static const char* kCorpusFiles[] = {
    "receipts/CAMPAIGN_CHRONICLE.md",
    "host/llb_qwen4.h",
    "host/llb_qwen4_fmt.h",
    "host/llb_minsky_reg.h",
    "receipts/qwen4-35b-a3b/PREREG.md",
    "host/llb_banks_impl.h",
    "docs/ARCHITECTURE.md",
    "docs/backends.md",
    "host/llb_kv_impl.h",
    "host/llb_grammar.h",
    "tools/sys1dual/serve_structured.h",
    "docs/MINSKY_REGISTER_RUNTIME.md"
  };
  int n_files = (int)(sizeof(kCorpusFiles) / sizeof(kCorpusFiles[0]));
  int32_t eos = rt->meta.hp.eos_token_id, pad = rt->meta.hp.pad_token_id;
  int32_t spc = q4_mj_safe_fallback_tok(rt);
  int filled = 0;
  int pass = 0;
  while (filled < need_toks && pass < 8) {
    int progress = 0;
    for (int fi = 0; fi < n_files && filled < need_toks; fi++) {
      size_t flen = 0;
      char* txt = q4_mj_read_file_slice(repo_root, kCorpusFiles[fi], 0, 0, &flen);
      if (!txt || flen == 0) { free(txt); continue; }
      int est_cap = (int)(flen + 1024u);
      int32_t* tmp = (int32_t*)malloc((size_t)est_cap * sizeof(int32_t));
      if (!tmp) { free(txt); return -1; }
      int got = q4_tok_encode(&rt->meta.tok, txt, 0, tmp, est_cap);
      free(txt);
      if (got > 0) {
        if (got > est_cap) got = est_cap;
        for (int i = 0; i < got && filled < need_toks; i++) {
          int32_t t = tmp[i];
          if (t == eos || t == pad || t < 0 || t >= rt->meta.hp.n_vocab) t = spc;
          dst[filled++] = t;
          progress = 1;
        }
      }
      free(tmp);
    }
    if (!progress) break;
    pass++;
  }
  return (filled == need_toks) ? 0 : -1;
}

// ---- Automaton Builders for Structured JSON & Tool-Call Payloads ------------

// Builds preregistered N-item structured JSON extraction payload:
//   {"items":[{"id":1,"status":"ok","tool":"inspect","summary":"<free>"},...],"count":N,"status":"complete"}
// Registers used:
//   reg_rem    (R[0]): countdown initialized to N -> DECJZ drives exact N-item loop
//   reg_id     (R[1]): incremented 1..N -> EMIT_INT for "id"
//   reg_budget (R[2]): reset each item via SET_IMM(slot_budget) -> DECJZ inside GEN_UNTIL
//   reg_count  (R[3]): incremented 1..N -> EMIT_INT for final "count"
static inline int q4_mj_build_n_items_prog(LlbMinskyJump* prog, const Q4Tokenizer* tok,
                                           int reg_rem, int reg_id, int reg_budget, int reg_count,
                                           int slot_budget, int min_tokens) {
  llb_mj_init(prog);
  void* ec = (void*)tok;
  int32_t n_hdr    = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"items\":[", -1);
  int32_t n_dec    = llb_mj_add_decjz(prog, reg_rem, -1, -1);
  int32_t n_inc_id = llb_mj_add_inc(prog, reg_id, -1);
  int32_t n_inc_ct = llb_mj_add_inc(prog, reg_count, -1);
  int32_t n_set_b  = llb_mj_add_set_imm(prog, reg_budget, (int64_t)slot_budget, -1);
  int32_t n_it_pre = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"id\":", -1);
  int32_t n_em_id  = llb_mj_add_emit_int(prog, reg_id, -1);
  int32_t n_it_mid = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"status\":\"ok\",\"tool\":\"inspect\",\"summary\":\"", -1);
  int32_t n_gen    = llb_mj_add_gen_until(prog, -1, "\"", reg_budget, min_tokens, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n_it_end = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\"}", -1);
  int32_t n_more   = llb_mj_add_decjz(prog, reg_rem, -1, -1);
  int32_t n_comma  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",", -1);
  int32_t n_ftr1   = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "],\"count\":", -1);
  int32_t n_em_ct  = llb_mj_add_emit_int(prog, reg_count, -1);
  int32_t n_ftr2   = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"status\":\"complete\"}", -1);
  int32_t n_halt   = llb_mj_add_halt(prog);

  if (n_hdr < 0 || n_dec < 0 || n_inc_id < 0 || n_inc_ct < 0 || n_set_b < 0 ||
      n_it_pre < 0 || n_em_id < 0 || n_it_mid < 0 || n_gen < 0 || n_it_end < 0 ||
      n_more < 0 || n_comma < 0 || n_ftr1 < 0 || n_em_ct < 0 || n_ftr2 < 0 || n_halt < 0) {
    llb_mj_free(prog);
    return LLB_MJ_ERR_OOM;
  }

  llb_mj_patch_next(prog, n_hdr, n_dec);
  llb_mj_patch_next(prog, n_dec, n_inc_id);      // non-zero (at least 1 item)
  llb_mj_patch_next_z(prog, n_dec, n_ftr1);      // N == 0 -> empty items array
  llb_mj_patch_next(prog, n_inc_id, n_inc_ct);
  llb_mj_patch_next(prog, n_inc_ct, n_set_b);
  llb_mj_patch_next(prog, n_set_b, n_it_pre);
  llb_mj_patch_next(prog, n_it_pre, n_em_id);
  llb_mj_patch_next(prog, n_em_id, n_it_mid);
  llb_mj_patch_next(prog, n_it_mid, n_gen);
  llb_mj_patch_next(prog, n_gen, n_it_end);
  llb_mj_patch_next_z(prog, n_gen, n_it_end);
  llb_mj_patch_next(prog, n_it_end, n_more);
  llb_mj_patch_next(prog, n_more, n_comma);      // more items left -> emit ',' and loop
  llb_mj_patch_next_z(prog, n_more, n_ftr1);     // zero left -> close array + emit count
  llb_mj_patch_next(prog, n_comma, n_inc_id);
  llb_mj_patch_next(prog, n_ftr1, n_em_ct);
  llb_mj_patch_next(prog, n_em_ct, n_ftr2);
  llb_mj_patch_next(prog, n_ftr2, n_halt);
  return LLB_MJ_OK;
}

// Builds Combined D1+D2 per-turn structured return envelope reading LIVE D1 VM registers:
//   {"turn":<R_turn>,"remaining":<R_rem_turns>,"findings":[{"id":1,"status":"ok","summary":"<free>"},...],"count":<R_emitted>}
static inline int q4_mj_build_turn_return_prog(LlbMinskyJump* prog, const Q4Tokenizer* tok,
                                               int reg_turn, int reg_turns_rem,
                                               int reg_items_rem, int reg_item_id,
                                               int reg_budget, int reg_emitted,
                                               int slot_budget, int min_tokens) {
  llb_mj_init(prog);
  void* ec = (void*)tok;
  int32_t n_h1    = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"turn\":", -1);
  int32_t n_eturn = llb_mj_add_emit_int(prog, reg_turn, -1);
  int32_t n_h2    = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"remaining\":", -1);
  int32_t n_erem  = llb_mj_add_emit_int(prog, reg_turns_rem, -1);
  int32_t n_h3    = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"findings\":[", -1);
  int32_t n_dec   = llb_mj_add_decjz(prog, reg_items_rem, -1, -1);
  int32_t n_iid   = llb_mj_add_inc(prog, reg_item_id, -1);
  int32_t n_ict   = llb_mj_add_inc(prog, reg_emitted, -1);
  int32_t n_sb    = llb_mj_add_set_imm(prog, reg_budget, (int64_t)slot_budget, -1);
  int32_t n_f1    = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"id\":", -1);
  int32_t n_eid   = llb_mj_add_emit_int(prog, reg_item_id, -1);
  int32_t n_f2    = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"status\":\"ok\",\"summary\":\"", -1);
  int32_t n_gen   = llb_mj_add_gen_until(prog, -1, "\"", reg_budget, min_tokens, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n_f3    = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\"}", -1);
  int32_t n_more  = llb_mj_add_decjz(prog, reg_items_rem, -1, -1);
  int32_t n_com   = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",", -1);
  int32_t n_end1  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "],\"count\":", -1);
  int32_t n_ect   = llb_mj_add_emit_int(prog, reg_emitted, -1);
  int32_t n_end2  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "}", -1);
  int32_t n_halt  = llb_mj_add_halt(prog);

  if (n_h1 < 0 || n_eturn < 0 || n_h2 < 0 || n_erem < 0 || n_h3 < 0 || n_dec < 0 ||
      n_iid < 0 || n_ict < 0 || n_sb < 0 || n_f1 < 0 || n_eid < 0 || n_f2 < 0 ||
      n_gen < 0 || n_f3 < 0 || n_more < 0 || n_com < 0 || n_end1 < 0 || n_ect < 0 ||
      n_end2 < 0 || n_halt < 0) {
    llb_mj_free(prog);
    return LLB_MJ_ERR_OOM;
  }

  llb_mj_patch_next(prog, n_h1, n_eturn);
  llb_mj_patch_next(prog, n_eturn, n_h2);
  llb_mj_patch_next(prog, n_h2, n_erem);
  llb_mj_patch_next(prog, n_erem, n_h3);
  llb_mj_patch_next(prog, n_h3, n_dec);
  llb_mj_patch_next(prog, n_dec, n_iid);
  llb_mj_patch_next_z(prog, n_dec, n_end1);
  llb_mj_patch_next(prog, n_iid, n_ict);
  llb_mj_patch_next(prog, n_ict, n_sb);
  llb_mj_patch_next(prog, n_sb, n_f1);
  llb_mj_patch_next(prog, n_f1, n_eid);
  llb_mj_patch_next(prog, n_eid, n_f2);
  llb_mj_patch_next(prog, n_f2, n_gen);
  llb_mj_patch_next(prog, n_gen, n_f3);
  llb_mj_patch_next_z(prog, n_gen, n_f3);
  llb_mj_patch_next(prog, n_f3, n_more);
  llb_mj_patch_next(prog, n_more, n_com);
  llb_mj_patch_next_z(prog, n_more, n_end1);
  llb_mj_patch_next(prog, n_com, n_iid);
  llb_mj_patch_next(prog, n_end1, n_ect);
  llb_mj_patch_next(prog, n_ect, n_end2);
  llb_mj_patch_next(prog, n_end2, n_halt);
  return LLB_MJ_OK;
}

// Validates JSON payload via tools/clef3/json.h AND checks exact DECJZ count/array invariants.
static inline int q4_mj_validate_items_json(const char* text, const char* arr_key,
                                            const char* count_key, int expected_n,
                                            int check_turn, int expected_turn) {
  if (!text) return 0;
  const char* jerr = NULL;
  jv* root = json_parse(text, &jerr);
  if (!root || root->type != J_OBJ) { json_free(root); return 0; }
  int ok = 1;
  if (arr_key) {
    const jv* arr = json_get(root, arr_key);
    if (!arr || arr->type != J_ARR || (int)arr->n != expected_n) ok = 0;
    else {
      for (size_t i = 0; i < arr->n; i++) {
        const jv* it = arr->items[i];
        if (!it || it->type != J_OBJ) { ok = 0; break; }
        const jv* jid = json_get(it, "id");
        if (!jid || jid->type != J_NUM || (int)jid->num != (int)(i + 1)) { ok = 0; break; }
      }
    }
  }
  if (count_key) {
    const jv* jc = json_get(root, count_key);
    if (!jc || jc->type != J_NUM || (int)jc->num != expected_n) ok = 0;
  }
  if (check_turn) {
    const jv* jt = json_get(root, "turn");
    if (!jt || jt->type != J_NUM || (int)jt->num != expected_turn) ok = 0;
  }
  json_free(root);
  return ok;
}

// Builds a real Qwen4 chat prompt grounded in actual repository text (zero dummy tokens).
static inline int q4_mj_build_real_d2_prompt(const Q4Runtime* rt, const char* repo_root,
                                             int32_t** out_ids, int* out_n) {
  size_t doc_len = 0;
  char* doc = q4_mj_read_file_slice(repo_root, "docs/MINSKY_REGISTER_RUNTIME.md", 0, 2200, &doc_len);
  size_t hdr_len = 0;
  char* hdr = q4_mj_read_file_slice(repo_root, "host/llb_minsky_reg.h", 0, 1400, &hdr_len);
  const char* fallback = "Qwen4-35B-A3B uses 30 GDN recurrent layers, 10 sparse QSA layers with block-4 pooling, "
                         "and 1 layer-1 PLE Engram table. Minsky registers track exact int64 counters and LIFO frames.";
  size_t ucap = doc_len + hdr_len + 1024u;
  char* user_msg = (char*)malloc(ucap);
  if (!user_msg) { free(doc); free(hdr); return -1; }
  snprintf(user_msg, ucap,
           "Extract concise technical audit items from the Eureka Minsky Register Runtime specification and header below. "
           "Output strictly valid JSON matching the requested schema with brief factual summaries.\n\n"
           "--- docs/MINSKY_REGISTER_RUNTIME.md ---\n%s\n\n--- host/llb_minsky_reg.h ---\n%s\n",
           doc ? doc : fallback, hdr ? hdr : "");
  free(doc);
  free(hdr);

  int cap = (int)strlen(user_msg) + 512;
  int32_t* ids = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
  if (!ids) { free(user_msg); return -1; }
  int pn = q4_encode_chat_turn(&rt->meta.tok,
                               "You are a precise systems engineering auditor. Respond with compact factual JSON.",
                               user_msg, 0, "off", ids, cap);
  free(user_msg);
  if (pn <= 0 || pn > cap) { free(ids); return -1; }
  *out_ids = ids;
  *out_n   = pn;
  return 0;
}

// ---- Direction 2 Silicon Equivalence & Invariant Test (--minsky-test-d2 / --minsky-smoke-d2) ----
static inline int q4_minsky_run_d2_equiv_case(Q4Runtime* rt, const int32_t* prompt_ids, int prompt_n,
                                              int n_items, int slot_budget, int min_tokens,
                                              const char* case_name, int expect_budget_wrapups) {
  LlbMinskyJump prog;
  if (q4_mj_build_n_items_prog(&prog, &rt->meta.tok, 0, 1, 2, 3, slot_budget, min_tokens) != LLB_MJ_OK) {
    fprintf(stderr, "minsky-test-d2 [%s]: failed building automaton\n", case_name);
    return 1;
  }

  int V = rt->meta.hp.n_vocab;
  Q4MjRunResult res_a, res_b;
  q4_mj_result_init(&res_a, 1024, n_items + 2, V);
  q4_mj_result_init(&res_b, 1024, n_items + 2, V);

  // Arm A: Serial M=1 forced token feed
  LlbMinskyVM vm_a;
  llb_minsky_vm_init(&vm_a);
  llb_minsky_set(&vm_a, 0, n_items);
  q4_rt_reset(rt);
  int32_t ptok_a = 0;
  if (q4_prefill_ids(rt, prompt_ids, prompt_n, &ptok_a, NULL) != 0) {
    fprintf(stderr, "minsky-test-d2 [%s]: Arm A prefill failed\n", case_name);
    llb_minsky_vm_free(&vm_a); q4_mj_result_free(&res_a); q4_mj_result_free(&res_b); llb_mj_free(&prog);
    return 1;
  }
  int rc_a = q4_mj_run_serial(rt, &prog, &vm_a, ptok_a, 1, 1, &res_a);

  // Arm B: Coalesced Batched M=k jump-forward sync
  LlbMinskyVM vm_b;
  llb_minsky_vm_init(&vm_b);
  llb_minsky_set(&vm_b, 0, n_items);
  q4_rt_reset(rt);
  int32_t ptok_b = 0;
  if (q4_prefill_ids(rt, prompt_ids, prompt_n, &ptok_b, NULL) != 0) {
    fprintf(stderr, "minsky-test-d2 [%s]: Arm B prefill failed\n", case_name);
    llb_minsky_vm_free(&vm_a); llb_minsky_vm_free(&vm_b);
    q4_mj_result_free(&res_a); q4_mj_result_free(&res_b); llb_mj_free(&prog);
    return 1;
  }
  int rc_b = q4_mj_run_batched(rt, &prog, &vm_b, 0, ptok_b, 1, 1, &res_b);

  char* txt_a = q4_mj_detok_alloc(&rt->meta.tok, res_a.out_tokens, res_a.n_tokens);
  char* txt_b = q4_mj_detok_alloc(&rt->meta.tok, res_b.out_tokens, res_b.n_tokens);
  int json_ok_a = q4_mj_validate_items_json(txt_a, "items", "count", n_items, 0, 0);
  int json_ok_b = q4_mj_validate_items_json(txt_b, "items", "count", n_items, 0, 0);

  int exact_tok_match = (res_a.n_tokens == res_b.n_tokens &&
                         memcmp(res_a.out_tokens, res_b.out_tokens, (size_t)res_a.n_tokens * sizeof(int32_t)) == 0);
  int matched_toks = 0;
  int min_toks = (res_a.n_tokens < res_b.n_tokens) ? res_a.n_tokens : res_b.n_tokens;
  int first_diff_idx = min_toks;
  for (int i = 0; i < min_toks; i++) {
    if (res_a.out_tokens[i] == res_b.out_tokens[i]) matched_toks++;
    else if (first_diff_idx == min_toks) first_diff_idx = i;
  }

  // Only compare post-jump logits on spans whose ENTIRE preceding token history is identical!
  int n_cap = (res_a.n_captured_jumps < res_b.n_captured_jumps) ? res_a.n_captured_jumps : res_b.n_captured_jumps;
  int n_cmp = 0;
  double min_cos = 1.0, max_kl = 0.0, max_diff = 0.0;
  int jump_top1_match = 0;
  int sub_tie_flips = 0;
  for (int j = 0; j < n_cap; j++) {
    int out_pos_a = res_a.captured_jump_pos[j] - prompt_n;
    int out_pos_b = res_b.captured_jump_pos[j] - prompt_n;
    if (out_pos_a != out_pos_b || out_pos_a > first_diff_idx) break;
    n_cmp++;
    double cos_j = 0.0, kl_j = 0.0, md_j = 0.0, margin_a = 0.0;
    int32_t ta = 0, tb = 0;
    q4_mj_compare_logits(res_a.captured_logits + (size_t)j * (size_t)V,
                         res_b.captured_logits + (size_t)j * (size_t)V,
                         V, &cos_j, &kl_j, &md_j, &ta, &tb, &margin_a);
    if (cos_j < min_cos) min_cos = cos_j;
    if (kl_j > max_kl) max_kl = kl_j;
    if (md_j > max_diff) max_diff = md_j;
    if (ta == tb) jump_top1_match++;
    else if (margin_a < 1e-3) sub_tie_flips++;
    printf("MINSKY_D2_JUMP_SPAN {\"case\":\"%s\",\"mode\":\"%s\",\"span\":%d,\"k\":%d,\"pos\":%d,"
           "\"cos\":%.12f,\"kl\":%.9g,\"max_abs_diff\":%.9g,\"top1_a\":%d,\"top1_b\":%d,\"margin_a\":%.6g}\n",
           case_name, rt->opts.exact_mode ? "exact" : "fast", j,
           res_b.captured_jump_k[j], res_b.captured_jump_pos[j],
           cos_j, kl_j, md_j, ta, tb, margin_a);
  }

  int decjz_ok = (vm_a.R[0] == 0 && vm_a.R[1] == n_items && vm_a.R[3] == n_items &&
                  vm_b.R[0] == 0 && vm_b.R[1] == n_items && vm_b.R[3] == n_items);
  int wrap_ok = (!expect_budget_wrapups || (res_b.budget_wrapups >= expect_budget_wrapups));
  int parity_ok = 0;
  if (rt->opts.exact_mode) {
    parity_ok = (n_cmp > 0 && min_cos >= 0.99999 && max_kl < 1e-4 &&
                 (jump_top1_match == n_cmp || (jump_top1_match + sub_tie_flips == n_cmp)));
  } else {
    // --fast mode (DP4A/IMMA/HMMA/dedup-M7): PREREG §2.2 / TOLERANCE-DOCTRINE requires strict parity under --exact,
    // and valid JSON + exact DECJZ invariants + top-1 agreement & high cosine on prefix-identical spans under --fast.
    parity_ok = (n_cmp > 0 && min_cos >= 0.95 && (jump_top1_match == n_cmp));
  }
  int pass = (rc_a == LLB_MJ_OK && rc_b == LLB_MJ_OK && json_ok_a && json_ok_b &&
              decjz_ok && wrap_ok && parity_ok);
  double call_red_pct = (res_a.gpu_calls > 0)
                        ? ((double)(res_a.gpu_calls - res_b.gpu_calls) * 100.0 / (double)res_a.gpu_calls) : 0.0;

  printf("MINSKY_D2_TEST {\"case\":\"%s\",\"mode\":\"%s\",\"n_items\":%d,\"slot_budget\":%d,"
         "\"serial_tokens\":%d,\"batched_tokens\":%d,\"free_tokens_b\":%d,\"forced_tokens_b\":%d,"
         "\"forced_pct\":%.2f,\"matched_tokens\":%d,\"exact_token_match\":%d,"
         "\"jump_spans_compared\":%d,\"jump_top1_match\":%d,\"min_cosine_sim\":%.12f,"
         "\"max_kl_div\":%.9g,\"max_abs_logit_diff\":%.9g,"
         "\"serial_gpu_calls\":%d,\"batched_gpu_calls\":%d,\"gpu_call_reduction_pct\":%.2f,"
         "\"budget_wrapups_b\":%d,\"natural_stops_b\":%d,\"filtered_tokens_b\":%d,"
         "\"json_ok_a\":%d,\"json_ok_b\":%d,\"decjz_ok\":%d,\"pass\":%d,\"sample_output\":",
         case_name, rt->opts.exact_mode ? "exact" : "fast", n_items, slot_budget,
         res_a.n_tokens, res_b.n_tokens, res_b.n_free_tokens, res_b.n_forced_tokens,
         res_b.n_tokens ? (100.0 * res_b.n_forced_tokens / (double)res_b.n_tokens) : 0.0,
         matched_toks, exact_tok_match, n_cmp, jump_top1_match, min_cos, max_kl, max_diff,
         res_a.gpu_calls, res_b.gpu_calls, call_red_pct,
         res_b.budget_wrapups, res_b.natural_stops, res_b.filtered_tokens,
         json_ok_a, json_ok_b, decjz_ok, pass);
  q4_json_escape_print(stdout, txt_b ? txt_b : "");
  fputs("}\n", stdout);
  fflush(stdout);

  free(txt_a); free(txt_b);
  llb_minsky_vm_free(&vm_a); llb_minsky_vm_free(&vm_b);
  q4_mj_result_free(&res_a); q4_mj_result_free(&res_b);
  llb_mj_free(&prog);
  return pass ? 0 : 1;
}

static inline int q4_mj_encode_append(const Q4Tokenizer* tok, const char* text, int parse_special,
                                      int32_t* dst, int* io_n, int cap) {
  if (!tok || !text || !dst || !io_n || *io_n < 0 || *io_n >= cap) return 0;
  int rem = cap - *io_n;
  int got = q4_tok_encode(tok, text, parse_special, dst + *io_n, rem);
  if (got <= 0) return 0;
  if (got > rem) got = rem;
  *io_n += got;
  return got;
}

static inline int q4_minsky_run_d2_span_check(Q4Runtime* rt, const int32_t* prompt_ids, int prompt_n,
                                              const int32_t* jump_ids, int k, const char* case_name) {
  int V = rt->meta.hp.n_vocab;
  float* la = (float*)malloc((size_t)V * sizeof(float));
  float* lb = (float*)malloc((size_t)V * sizeof(float));
  if (!la || !lb) { free(la); free(lb); return 1; }

  int32_t ptok = 0, ta_out = 0, tb_out = 0;
  // Arm A: serial M=1
  q4_rt_reset(rt);
  if (q4_prefill_ids(rt, prompt_ids, prompt_n, &ptok, NULL) != 0) { free(la); free(lb); return 1; }
  for (int i = 0; i < k; i++) {
    if (q4_forward_chunk(rt, &jump_ids[i], 1, 0, 0, &ta_out, (i == k - 1) ? la : NULL) != 0) {
      free(la); free(lb); return 1;
    }
  }
  // Arm B: single batched M=k
  q4_rt_reset(rt);
  if (q4_prefill_ids(rt, prompt_ids, prompt_n, &ptok, NULL) != 0) { free(la); free(lb); return 1; }
  if (q4_forward_chunk(rt, jump_ids, k, 0, 0, &tb_out, lb) != 0) { free(la); free(lb); return 1; }

  double cos_v = 0.0, kl_v = 0.0, md_v = 0.0, margin_a = 0.0;
  int32_t ta = 0, tb = 0;
  q4_mj_compare_logits(la, lb, V, &cos_v, &kl_v, &md_v, &ta, &tb, &margin_a);
  int pass = rt->opts.exact_mode
             ? (cos_v >= 0.99999 && kl_v < 1e-4 && (ta == tb || margin_a < 1e-3))
             : (cos_v >= 0.95 && kl_v < 0.05 && (ta == tb || margin_a < 0.1));
  printf("MINSKY_D2_SPAN_CHECK {\"case\":\"%s\",\"mode\":\"%s\",\"k\":%d,\"pos\":%d,"
         "\"cos\":%.12f,\"kl\":%.9g,\"max_abs_diff\":%.9g,\"top1_a\":%d,\"top1_b\":%d,"
         "\"top1_match\":%d,\"margin_a\":%.6g,\"pass\":%d}\n",
         case_name, rt->opts.exact_mode ? "exact" : "fast", k, rt->pos,
         cos_v, kl_v, md_v, ta, tb, (ta == tb) ? 1 : 0, margin_a, pass);
  fflush(stdout);
  free(la); free(lb);
  return pass ? 0 : 1;
}

// Integrative Final Assessment: Depth-2 nested D1 PUSH/POP (callee_save_mask != 0) + inner D2
// jump-forward crossing pos = 2048..2051 (verifies ge_m1[2] captures sparse, NOT dense, and bit-exact
// 0.0 continuation after both inner and outer POPs!).
static inline int q4_minsky_run_integrative_nested_cross2048(Q4Runtime* rt, const char* repo_root) {
  const int root_pos  = 127;
  const int outer_pos = 2046; // deliberately 2 tokens before 2048 so M=1 steps cross 2048, 2049, 2050, 2051!
  const int gen_n     = 32;
  if (rt->opts.ctx_cap < 2400) return 0;

  int V = rt->meta.hp.n_vocab;
  int32_t* corpus = (int32_t*)malloc(2400u * sizeof(int32_t));
  int32_t* orc_root = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* orc_out  = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* act_out  = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  int32_t* act_root = (int32_t*)malloc((size_t)gen_n * sizeof(int32_t));
  float* l_oroot = (float*)malloc((size_t)V * sizeof(float));
  float* l_oout  = (float*)malloc((size_t)V * sizeof(float));
  float* l_aout  = (float*)malloc((size_t)V * sizeof(float));
  float* l_aroot = (float*)malloc((size_t)V * sizeof(float));
  if (!corpus || !orc_root || !orc_out || !act_out || !act_root || !l_oroot || !l_oout || !l_aout || !l_aroot ||
      q4_mj_build_real_corpus(rt, repo_root, corpus, 2400) != 0) {
    free(corpus); free(orc_root); free(orc_out); free(act_out); free(act_root);
    free(l_oroot); free(l_oout); free(l_aout); free(l_aroot);
    return 1;
  }

  // 1. Clean oracle at root_pos = 127
  int32_t tok = 0;
  q4_rt_reset(rt);
  if (q4_prefill_ids(rt, corpus, root_pos, &tok, NULL) != 0) goto fail;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &tok, 1, 0, 0, &nxt, (g == 0) ? l_oroot : NULL) != 0) goto fail;
    orc_root[g] = nxt; tok = nxt;
  }

  // 2. Clean oracle at outer_pos = 2046 using IDENTICAL prefill chunking (127 + 1919) as Nested at PUSH L2!
  //    (In --fast, FP16 HMMA C=32 GDN chunk boundaries depend on prefill split; matching the pre-PUSH prefix
  //     isolates D1 PUSH/POP + ge_m1[2] cross-2048 invariance cleanly to 0.0 bit-exact diff!)
  q4_rt_reset(rt);
  if (q4_prefill_ids(rt, corpus, root_pos, &tok, NULL) != 0) goto fail;
  if (q4_prefill_ids(rt, corpus + root_pos, outer_pos - root_pos, &tok, NULL) != 0) goto fail;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &tok, 1, 0, 0, &nxt, (g == 0) ? l_oout : NULL) != 0) goto fail;
    orc_out[g] = nxt; tok = nxt;
  }

  // 3. Nested Depth-2 PUSH/POP with callee_save_mask + Inner D2 Jump-Forward crossing 2048..2051!
  Q4MinskyStack st;
  if (q4_minsky_stack_init(&st, rt, 4, Q4_MINSKY_TIER_VRAM) != LLB_MR_OK) goto fail;
  q4_rt_reset(rt);
  int32_t tok_root = 0, tok_outer = 0;
  if (q4_prefill_ids(rt, corpus, root_pos, &tok_root, NULL) != 0) { q4_minsky_stack_free(&st); goto fail; }
  llb_minsky_set(&st.vm, 7, 1111);
  llb_minsky_set(&st.vm, 8, 2222);
  uint32_t cs_mask = (1u << 7) | (1u << 8);
  if (q4_minsky_frame_push(&st, rt, 10u, cs_mask, NULL) != LLB_MR_OK) { q4_minsky_stack_free(&st); goto fail; }

  // Advance to outer_pos = 2046 inside Level-1 frame
  if (q4_prefill_ids(rt, corpus + root_pos, outer_pos - root_pos, &tok_outer, NULL) != 0) { q4_minsky_stack_free(&st); goto fail; }
  llb_minsky_set(&st.vm, 7, 3333);
  llb_minsky_set(&st.vm, 8, 4444);
  if (q4_minsky_frame_push(&st, rt, 20u, cs_mask, NULL) != LLB_MR_OK) { q4_minsky_stack_free(&st); goto fail; }

  // Inside Level-2 frame (starting at pos=2046!): mutate callee-saved regs + run D2 jump-forward crossing 2048..2051!
  llb_minsky_set(&st.vm, 7, 9999);
  llb_minsky_set(&st.vm, 8, 8888);
  llb_minsky_set(&st.vm, 0, 2); // 2 items
  llb_minsky_set(&st.vm, 1, 0);
  llb_minsky_set(&st.vm, 2, 0);
  llb_minsky_set(&st.vm, 3, 0);
  LlbMinskyJump d2p;
  if (q4_mj_build_n_items_prog(&d2p, &rt->meta.tok, 0, 1, 2, 3, 12, 2) != LLB_MJ_OK) { q4_minsky_stack_free(&st); goto fail; }
  Q4MjRunResult rj; q4_mj_result_init(&rj, 256, 0, 0);
  int d2_rc = q4_mj_run_batched(rt, &d2p, &st.vm, 0, tok_outer, 1, 0, &rj);
  int d2_end_pos = rt->pos;
  char* d2_txt = q4_mj_detok_alloc(&rt->meta.tok, rj.out_tokens, rj.n_tokens);
  int d2_json_ok = (d2_rc == LLB_MJ_OK) && q4_mj_validate_items_json(d2_txt, "items", "count", 2, 0, 0);
  free(d2_txt); q4_mj_result_free(&rj); llb_mj_free(&d2p);

  // Pop Level-2 -> verify callee-saved regs (3333, 4444) restored & pos == 2046, verify 32/32 bit-exact crossing 2048..2051!
  if (q4_minsky_frame_pop(&st, rt, corpus + outer_pos, 32, 9, NULL, NULL) != LLB_MR_OK) { q4_minsky_stack_free(&st); goto fail; }
  int cs_l2_ok = (st.vm.R[7] == 3333 && st.vm.R[8] == 4444 && rt->pos == outer_pos);
  int32_t cur_o = tok_outer;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_o, 1, 0, 0, &nxt, (g == 0) ? l_aout : NULL) != 0) { q4_minsky_stack_free(&st); goto fail; }
    act_out[g] = nxt; cur_o = nxt;
  }

  // Pop Level-1 -> verify callee-saved regs (1111, 2222) restored & pos == 127, verify 32/32 bit-exact root continuation!
  if (q4_minsky_frame_pop(&st, rt, corpus + root_pos, 64, 10, NULL, NULL) != LLB_MR_OK) { q4_minsky_stack_free(&st); goto fail; }
  int cs_l1_ok = (st.vm.R[7] == 1111 && st.vm.R[8] == 2222 && rt->pos == root_pos && st.depth == 0);
  int32_t cur_r = tok_root;
  for (int g = 0; g < gen_n; g++) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_r, 1, 0, 0, &nxt, (g == 0) ? l_aroot : NULL) != 0) { q4_minsky_stack_free(&st); goto fail; }
    act_root[g] = nxt; cur_r = nxt;
  }
  q4_minsky_stack_free(&st);

  int m_out = 0, m_root = 0;
  for (int g = 0; g < gen_n; g++) {
    if (orc_out[g] == act_out[g]) m_out++;
    if (orc_root[g] == act_root[g]) m_root++;
  }
  double cos_o = 0.0, kl_o = 0.0, md_o = 0.0, cos_r = 0.0, kl_r = 0.0, md_r = 0.0;
  q4_mj_compare_logits(l_oout, l_aout, V, &cos_o, &kl_o, &md_o, NULL, NULL, NULL);
  q4_mj_compare_logits(l_oroot, l_aroot, V, &cos_r, &kl_r, &md_r, NULL, NULL, NULL);
  int pass = (d2_json_ok && d2_end_pos > 2051 && cs_l2_ok && cs_l1_ok &&
              m_out == gen_n && m_root == gen_n && md_o <= 1e-5 && md_r <= 1e-5);
  printf("MINSKY_INTEGRATIVE_NESTED_CROSS2048 {\"mode\":\"%s\",\"root_pos\":%d,\"outer_pos\":%d,"
         "\"inner_d2_end_pos\":%d,\"d2_json_ok\":%d,\"callee_save_l2_ok\":%d,\"callee_save_l1_ok\":%d,"
         "\"outer_match\":%d,\"outer_max_diff\":%.9g,\"root_match\":%d,\"root_max_diff\":%.9g,"
         "\"total\":%d,\"pass\":%d}\n",
         rt->opts.exact_mode ? "exact" : "fast", root_pos, outer_pos, d2_end_pos,
         d2_json_ok, cs_l2_ok, cs_l1_ok, m_out, md_o, m_root, md_r, gen_n, pass);
  fflush(stdout);
  free(corpus); free(orc_root); free(orc_out); free(act_out); free(act_root);
  free(l_oroot); free(l_oout); free(l_aout); free(l_aroot);
  return pass ? 0 : 1;

fail:
  free(corpus); free(orc_root); free(orc_out); free(act_out); free(act_root);
  free(l_oroot); free(l_oout); free(l_aout); free(l_aroot);
  return 1;
}

static inline int q4_minsky_run_test_d2(Q4Runtime* rt, int smoke_only, const char* repo_root) {
  int32_t* prompt_ids = NULL;
  int prompt_n = 0;
  if (q4_mj_build_real_d2_prompt(rt, repo_root, &prompt_ids, &prompt_n) != 0) {
    fprintf(stderr, "minsky-test-d2: failed building real prompt\n");
    return 1;
  }
  int all_ok = 1;
  if (smoke_only) {
    if (q4_minsky_run_d2_equiv_case(rt, prompt_ids, prompt_n, 2, 4, 2, "smoke_d2_n2_budget4", 0) != 0) all_ok = 0;
  } else {
    // 1. Controlled k=4, 8, 16, 32 batched vs serial exact post-jump logit parity checks:
    //    (a) Dense regime (pos < 2048), (b) Sparse regime (pos = 2113), (c) Crossing pos=2048!
    const char* sample_span =
        "{\"items\":[{\"id\":1,\"status\":\"ok\",\"tool\":\"inspect\",\"summary\":"
        "\"verified stack frame snapshot invariance across dense and sparse QSA boundaries with zero drift\"}],"
        "\"count\":1,\"status\":\"complete\"}";
    int32_t span_ids[96];
    int sn = q4_tok_encode(&rt->meta.tok, sample_span, 0, span_ids, 96);
    if (sn > 96) sn = 96;
    if (sn < 32) {
      fprintf(stderr, "minsky-test-d2: ERROR sample_span tokenized to %d < 32 tokens\n", sn);
      all_ok = 0;
    } else {
      int ks[4] = { 4, 8, 16, 32 };
      for (int ki = 0; ki < 4; ki++) {
        char cname[48];
        snprintf(cname, sizeof(cname), "dense_span_k%d", ks[ki]);
        if (q4_minsky_run_d2_span_check(rt, prompt_ids, prompt_n, span_ids, ks[ki], cname) != 0) all_ok = 0;
      }
      if (rt->opts.ctx_cap >= 2200) {
        int32_t* sp_prompt = (int32_t*)malloc(2113u * sizeof(int32_t));
        if (sp_prompt && q4_mj_build_real_corpus(rt, repo_root, sp_prompt, 2113) == 0) {
          for (int ki = 0; ki < 4; ki++) {
            char cname[48];
            snprintf(cname, sizeof(cname), "sparse2113_span_k%d", ks[ki]);
            if (q4_minsky_run_d2_span_check(rt, sp_prompt, 2113, span_ids, ks[ki], cname) != 0) all_ok = 0;
          }
          if (q4_minsky_run_d2_span_check(rt, sp_prompt, 2040, span_ids, 16, "cross2048_span_k16") != 0) all_ok = 0;
        } else {
          all_ok = 0;
        }
        free(sp_prompt);
      }
    }
    // 2. Full N=8 structured JSON payload equivalence + DECJZ + json_parse validation (~350-450 tokens, ~33-42% forced)
    if (q4_minsky_run_d2_equiv_case(rt, prompt_ids, prompt_n, 8, 38, 4, "d2_n8_structured", 0) != 0) all_ok = 0;
    // 3. Hard DECJZ budget wrap-up test (coalescing [last_free, jump_ids...])
    if (q4_minsky_run_d2_equiv_case(rt, prompt_ids, prompt_n, 2, 6, 4, "d2_n2_hard_budget_wrapup", 2) != 0) all_ok = 0;
    // 4. Integrative Final Assessment: Depth-2 nested D1 (callee_save_mask!=0) + D2 crossing pos=2048..2051!
    if (q4_minsky_run_integrative_nested_cross2048(rt, repo_root) != 0) all_ok = 0;
  }
  printf("MINSKY_D2_TEST_SUMMARY {\"mode\":\"%s\",\"smoke\":%d,\"prompt_tokens\":%d,\"all_pass\":%d}\n",
         rt->opts.exact_mode ? "exact" : "fast", smoke_only ? 1 : 0, prompt_n, all_ok);
  fflush(stdout);
  free(prompt_ids);
  return all_ok ? 0 : 1;
}

// ---- Direction 2 Silicon Benchmark (--minsky-bench-d2, 5 paired AB/BA rounds) ----
static inline int q4_minsky_run_bench_d2(Q4Runtime* rt, int n_rounds, const char* repo_root) {
  if (n_rounds < 1) n_rounds = 5;
  if (n_rounds > 32) n_rounds = 32;
  const int n_items     = 8;
  const int slot_budget = 38;
  const int min_tokens  = 4;

  int32_t* prompt_ids = NULL;
  int prompt_n = 0;
  if (q4_mj_build_real_d2_prompt(rt, repo_root, &prompt_ids, &prompt_n) != 0) {
    fprintf(stderr, "minsky-bench-d2: failed building real prompt\n");
    return 1;
  }
  LlbMinskyJump prog;
  if (q4_mj_build_n_items_prog(&prog, &rt->meta.tok, 0, 1, 2, 3, slot_budget, min_tokens) != LLB_MJ_OK) {
    free(prompt_ids);
    return 1;
  }

  double a_wall[32], b_wall[32], a_tps[32], b_tps[32], red_pct[32], spd_pct[32];
  int all_valid = 1;
  int last_toks_a = 0, last_toks_b = 0, last_calls_a = 0, last_calls_b = 0;
  int last_forced_b = 0, last_free_b = 0;
  char* saved_sample = NULL;

  for (int r = 0; r <= n_rounds; r++) {
    int ba_order = (r >= 2 && (r % 2 == 0));
    Q4MjRunResult ra, rb;
    q4_mj_result_init(&ra, 1024, 0, 0);
    q4_mj_result_init(&rb, 1024, 0, 0);
    LlbMinskyVM va, vb;
    llb_minsky_vm_init(&va); llb_minsky_vm_init(&vb);
    llb_minsky_set(&va, 0, n_items); llb_minsky_set(&vb, 0, n_items);

    int rc_a = 0, rc_b = 0;
    for (int step = 0; step < 2; step++) {
      int run_b = ba_order ? (step == 0) : (step == 1);
      q4_rt_reset(rt);
      int32_t ptok = 0;
      if (q4_prefill_ids(rt, prompt_ids, prompt_n, &ptok, NULL) != 0) {
        rc_a = rc_b = LLB_MJ_ERR_CUDA;
        break;
      }
      if (run_b) rc_b = q4_mj_run_batched(rt, &prog, &vb, 0, ptok, 1, 0, &rb);
      else       rc_a = q4_mj_run_serial(rt, &prog, &va, ptok, 1, 0, &ra);
    }

    char* ta = q4_mj_detok_alloc(&rt->meta.tok, ra.out_tokens, ra.n_tokens);
    char* tb = q4_mj_detok_alloc(&rt->meta.tok, rb.out_tokens, rb.n_tokens);
    int jok_a = (rc_a == LLB_MJ_OK) && q4_mj_validate_items_json(ta, "items", "count", n_items, 0, 0) &&
                (va.R[0] == 0 && va.R[1] == n_items && va.R[3] == n_items);
    int jok_b = (rc_b == LLB_MJ_OK) && q4_mj_validate_items_json(tb, "items", "count", n_items, 0, 0) &&
                (vb.R[0] == 0 && vb.R[1] == n_items && vb.R[3] == n_items);

    double tps_a = (ra.wall_ms > 1e-6) ? (ra.n_tokens * 1000.0 / ra.wall_ms) : 0.0;
    double tps_b = (rb.wall_ms > 1e-6) ? (rb.n_tokens * 1000.0 / rb.wall_ms) : 0.0;
    double cred  = (ra.gpu_calls > 0) ? ((double)(ra.gpu_calls - rb.gpu_calls) * 100.0 / (double)ra.gpu_calls) : 0.0;
    double tgain = (tps_a > 1e-6) ? ((tps_b / tps_a - 1.0) * 100.0) : 0.0;

    if (r == 0) {
      fprintf(stderr, "minsky-bench-d2 [warmup]: serial=%.1fms (%.2f tok/s, %d calls) | batched=%.1fms (%.2f tok/s, %d calls, -%.1f%% calls, +%.1f%% tps)\n",
              ra.wall_ms, tps_a, ra.gpu_calls, rb.wall_ms, tps_b, rb.gpu_calls, cred, tgain);
      fflush(stderr);
    } else {
      int idx = r - 1;
      a_wall[idx] = ra.wall_ms; b_wall[idx] = rb.wall_ms;
      a_tps[idx]  = tps_a;      b_tps[idx]  = tps_b;
      red_pct[idx] = cred;      spd_pct[idx] = tgain;
      last_toks_a = ra.n_tokens; last_toks_b = rb.n_tokens;
      last_calls_a = ra.gpu_calls; last_calls_b = rb.gpu_calls;
      last_forced_b = rb.n_forced_tokens; last_free_b = rb.n_free_tokens;
      if (!jok_a || !jok_b) all_valid = 0;
      if (!saved_sample && tb) { saved_sample = tb; tb = NULL; }

      printf("MINSKY_D2_ROUND {\"round\":%d,\"order\":\"%s\",\"mode\":\"%s\",\"prompt_tokens\":%d,"
             "\"serial\":{\"wall_ms\":%.3f,\"tokens\":%d,\"free_tokens\":%d,\"forced_tokens\":%d,"
             "\"gpu_calls\":%d,\"eff_tps\":%.3f,\"valid\":%d},"
             "\"batched\":{\"wall_ms\":%.3f,\"jump_sync_ms\":%.3f,\"free_decode_ms\":%.3f,"
             "\"tokens\":%d,\"free_tokens\":%d,\"forced_tokens\":%d,\"forced_pct\":%.2f,"
             "\"gpu_calls\":%d,\"jump_spans\":%d,\"budget_wrapups\":%d,\"natural_stops\":%d,"
             "\"eff_tps\":%.3f,\"gpu_call_reduction_pct\":%.3f,\"tps_speedup_pct\":%.3f,\"valid\":%d}}\n",
             r, ba_order ? "BA" : "AB", rt->opts.exact_mode ? "exact" : "fast", prompt_n,
             ra.wall_ms, ra.n_tokens, ra.n_free_tokens, ra.n_forced_tokens, ra.gpu_calls, tps_a, jok_a,
             rb.wall_ms, rb.jump_sync_ms, rb.free_decode_ms, rb.n_tokens, rb.n_free_tokens, rb.n_forced_tokens,
             rb.n_tokens ? (100.0 * rb.n_forced_tokens / (double)rb.n_tokens) : 0.0,
             rb.gpu_calls, rb.jump_spans, rb.budget_wrapups, rb.natural_stops,
             tps_b, cred, tgain, jok_b);
      fflush(stdout);
    }

    free(ta); free(tb);
    llb_minsky_vm_free(&va); llb_minsky_vm_free(&vb);
    q4_mj_result_free(&ra); q4_mj_result_free(&rb);
  }

  double med_a_wall = q4_minsky_median(a_wall, n_rounds);
  double med_b_wall = q4_minsky_median(b_wall, n_rounds);
  double med_a_tps  = q4_minsky_median(a_tps,  n_rounds);
  double med_b_tps  = q4_minsky_median(b_tps,  n_rounds);
  double med_red    = q4_minsky_median(red_pct, n_rounds);
  double med_spd    = q4_minsky_median(spd_pct, n_rounds);

  printf("MINSKY_D2_SUMMARY {\"mode\":\"%s\",\"rounds\":%d,\"prompt_tokens\":%d,"
         "\"serial_wall_ms_med\":%.3f,\"batched_wall_ms_med\":%.3f,"
         "\"serial_eff_tps_med\":%.3f,\"batched_eff_tps_med\":%.3f,"
         "\"paired_tps_speedup_pct_med\":%.3f,\"gpu_call_reduction_pct_med\":%.3f,"
         "\"serial_tokens\":%d,\"batched_tokens\":%d,\"forced_tokens\":%d,\"free_tokens\":%d,"
         "\"forced_pct\":%.2f,\"serial_gpu_calls\":%d,\"batched_gpu_calls\":%d,"
         "\"all_valid\":%d,\"sample_output\":",
         rt->opts.exact_mode ? "exact" : "fast", n_rounds, prompt_n,
         med_a_wall, med_b_wall, med_a_tps, med_b_tps, med_spd, med_red,
         last_toks_a, last_toks_b, last_forced_b, last_free_b,
         last_toks_b ? (100.0 * last_forced_b / (double)last_toks_b) : 0.0,
         last_calls_a, last_calls_b, all_valid);
  q4_json_escape_print(stdout, saved_sample ? saved_sample : "");
  fputs("}\n", stdout);
  fflush(stdout);

  free(saved_sample);
  llb_mj_free(&prog);
  free(prompt_ids);
  return all_valid ? 0 : 1;
}

// ---- Combined Direction 1 + Direction 2 8-Turn Structured Agent Benchmark ----
typedef struct {
  double wall_ms;
  double pp_ms;
  double decode_ms;
  double push_pop_total_ms;
  double push_ms_med;
  double pop_ms_med;
  double eff_output_tps;
  int    total_out_tokens;
  int    total_free_tokens;
  int    total_forced_tokens;
  int    total_gpu_calls;
  int    peak_kv;
  int    final_kv;
  size_t snapshot_bytes;
  size_t spill_bytes;
  int    valid_turns;
  int    reg_invariants_ok;
} Q4CombinedArmMetrics;

static inline int q4_minsky_run_combined_arm(Q4Runtime* rt, Q4MinskyStack* st, int folded_d1, int batched_d2,
                                             const LlbMinskyJump* turn_prog,
                                             const int32_t* prefix_ids, int prefix_n,
                                             int32_t* const scratch_ids[8], int scratch_n,
                                             int items_per_turn, Q4CombinedArmMetrics* m,
                                             char** out_sample_turn0) {
  memset(m, 0, sizeof(*m));
  if (folded_d1) {
    m->snapshot_bytes = st->bytes_per_frame;
    q4_minsky_stack_reset(st);
  }
  LlbMinskyVM flat_vm;
  llb_minsky_vm_init(&flat_vm);
  LlbMinskyVM* vm = folded_d1 ? &st->vm : &flat_vm;

  // Live D1+D2 shared register layout:
  //   R[0] = remaining turns (8 -> 0 via DECJZ)
  //   R[1] = current turn id (1..8 via INC)
  //   R[2] = total spilled scratchpad tokens
  //   R[3..10] = spill handles per turn
  //   R[12] = items_remaining (reset to items_per_turn each turn)
  //   R[13] = item_id (reset to 0 each turn)
  //   R[14] = per-item token budget
  //   R[15] = items_emitted (reset to 0 each turn)
  llb_minsky_set(vm, 0, 8);
  llb_minsky_set(vm, 1, 0);
  llb_minsky_set(vm, 2, 0);

  double push_ms_arr[8] = {0}, pop_ms_arr[8] = {0};
  size_t spill_cap = (size_t)scratch_n + 1024u;
  int32_t* spill_buf = (int32_t*)malloc(spill_cap * sizeof(int32_t));
  if (!spill_buf) { llb_minsky_vm_free(&flat_vm); return -1; }

  q4_rt_reset(rt);
  double t_all0 = q4_now_ms();
  int32_t cur_tok = 0;

  double tp0 = q4_now_ms();
  if (q4_prefill_ids(rt, prefix_ids, prefix_n, &cur_tok, NULL) != 0) {
    free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1;
  }
  m->pp_ms += q4_now_ms() - tp0;
  if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;

  int inv_ok = 1;
  for (int t = 0; t < 8; t++) {
    if (llb_minsky_decjz_branch(vm, 0) != 0) inv_ok = 0;
    if (llb_minsky_inc(vm, 1) != LLB_MR_OK) inv_ok = 0;
    llb_minsky_set(vm, 12, items_per_turn);
    llb_minsky_set(vm, 13, 0);
    llb_minsky_set(vm, 14, 0);
    llb_minsky_set(vm, 15, 0);

    if (folded_d1) {
      double pms = 0.0;
      if (q4_minsky_frame_push(st, rt, (uint32_t)(t + 1), 0u, &pms) != LLB_MR_OK) {
        free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1;
      }
      push_ms_arr[t] = pms;
      m->push_pop_total_ms += pms;
    }

    double t_pp0 = q4_now_ms();
    if (q4_prefill_ids(rt, scratch_ids[t], scratch_n, &cur_tok, NULL) != 0) {
      free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1;
    }
    m->pp_ms += q4_now_ms() - t_pp0;

    Q4MjRunResult rj;
    q4_mj_result_init(&rj, 256, 0, 0);
    // sync_on_halt = !folded_d1 (0 when immediately POPping D1 scratchpad; 1 if continuing flat!)
    int rc = batched_d2 ? q4_mj_run_batched(rt, turn_prog, vm, !folded_d1, cur_tok, 1, 0, &rj)
                        : q4_mj_run_serial(rt, turn_prog, vm, cur_tok, 1, 0, &rj);
    if (rc != LLB_MJ_OK) {
      q4_mj_result_free(&rj); free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1;
    }
    m->decode_ms           += rj.wall_ms;
    m->total_out_tokens    += rj.n_tokens;
    m->total_free_tokens   += rj.n_free_tokens;
    m->total_forced_tokens += rj.n_forced_tokens;
    m->total_gpu_calls     += rj.gpu_calls;
    if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;

    char* ret_txt = q4_mj_detok_alloc(&rt->meta.tok, rj.out_tokens, rj.n_tokens);
    int tok_valid = q4_mj_validate_items_json(ret_txt, "findings", "count", items_per_turn, 1, t + 1);
    if (tok_valid) m->valid_turns++;
    else inv_ok = 0;

    if (out_sample_turn0 && *out_sample_turn0 == NULL && t == 0 && ret_txt) {
      *out_sample_turn0 = strdup(ret_txt);
    }

    if (folded_d1) {
      // Spill complete raw scratchpad + full turn output (zero truncation!) into D1 host arena, then POP!
      size_t need_sp = (size_t)scratch_n + (size_t)rj.n_tokens;
      if (need_sp > spill_cap) {
        int32_t* ns = (int32_t*)realloc(spill_buf, need_sp * sizeof(int32_t));
        if (!ns) { free(ret_txt); q4_mj_result_free(&rj); free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1; }
        spill_buf = ns; spill_cap = need_sp;
      }
      memcpy(spill_buf, scratch_ids[t], (size_t)scratch_n * sizeof(int32_t));
      if (rj.n_tokens > 0) {
        memcpy(spill_buf + scratch_n, rj.out_tokens, (size_t)rj.n_tokens * sizeof(int32_t));
      }
      double pop_ms = 0.0;
      int64_t handle = 0;
      if (q4_minsky_frame_pop(st, rt, spill_buf, need_sp, 3 + t, &handle, &pop_ms) != LLB_MR_OK) {
        free(ret_txt); q4_mj_result_free(&rj); free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1;
      }
      pop_ms_arr[t] = pop_ms;
      m->push_pop_total_ms += pop_ms;
      if (llb_minsky_add_imm(vm, 2, (int64_t)need_sp) != LLB_MR_OK) inv_ok = 0;

      // Commit FULL verified structured return + register delta into parent frame (512-tok buffer, parse_special=0)
      char commit_hdr[128];
      snprintf(commit_hdr, sizeof(commit_hdr), "\n[commit turn=%d spill_handle=%" PRId64 "] ", t + 1, handle);
      int32_t cids[512];
      int cn = 0;
      q4_mj_encode_append(&rt->meta.tok, commit_hdr, 0, cids, &cn, 512);
      q4_mj_encode_append(&rt->meta.tok, ret_txt ? ret_txt : "{}", 0, cids, &cn, 512);
      q4_mj_encode_append(&rt->meta.tok, "\n", 0, cids, &cn, 512);
      if (cn > 0) {
        double tc0 = q4_now_ms();
        if (q4_prefill_ids(rt, cids, cn, &cur_tok, NULL) != 0) {
          free(ret_txt); q4_mj_result_free(&rj); free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1;
        }
        m->pp_ms += q4_now_ms() - tc0;
      }
    } else {
      // Flat baseline closes assistant turn cleanly to continue flatly
      int32_t sids[16];
      int sn = 0;
      q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, sids, &sn, 16);
      if (sn > 0) {
        double ts0 = q4_now_ms();
        if (q4_prefill_ids(rt, sids, sn, &cur_tok, NULL) != 0) {
          free(ret_txt); q4_mj_result_free(&rj); free(spill_buf); llb_minsky_vm_free(&flat_vm); return -1;
        }
        m->pp_ms += q4_now_ms() - ts0;
      }
    }
    if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;
    free(ret_txt);
    q4_mj_result_free(&rj);
  }

  if (llb_minsky_decjz_branch(vm, 0) != 1 || vm->R[1] != 8) inv_ok = 0;
  if (folded_d1) {
    for (int t = 0; t < 8; t++) {
      const int32_t* p = NULL; size_t len = 0;
      if (llb_minsky_spill_load_from_reg(vm, 3 + t, &p, &len, NULL) != LLB_MR_OK || len == 0 || !p) inv_ok = 0;
    }
    m->push_ms_med = q4_minsky_median(push_ms_arr, 8);
    m->pop_ms_med  = q4_minsky_median(pop_ms_arr, 8);
    m->spill_bytes = llb_minsky_spill_bytes(vm);
  }

  m->wall_ms           = q4_now_ms() - t_all0;
  m->final_kv          = rt->pos;
  m->eff_output_tps    = (m->decode_ms > 1e-6) ? (m->total_out_tokens * 1000.0 / m->decode_ms) : 0.0;
  m->reg_invariants_ok = inv_ok;

  free(spill_buf);
  llb_minsky_vm_free(&flat_vm);
  return 0;
}

static inline int q4_minsky_run_bench_combined(Q4Runtime* rt, Q4MinskyTier tier, int n_rounds,
                                               const char* repo_root) {
  if (n_rounds < 1) n_rounds = 5;
  if (n_rounds > 32) n_rounds = 32;
  const int prefix_n       = 1024;
  const int scratch_n      = 1536;
  const int items_per_turn = 2;
  const int slot_budget    = 36; // ~2*36 free + ~48 forced = ~120 tokens/turn (~40% forced)
  const int need_ctx       = 15360;
  if (rt->opts.ctx_cap < need_ctx) {
    fprintf(stderr, "minsky-bench-combined: ERROR --ctx %d < required %d\n", rt->opts.ctx_cap, need_ctx);
    return 1;
  }

  static const char* kTurnFiles[8] = {
    "host/llb_grammar.h",
    "host/llb_kv_impl.h",
    "host/llb_banks_impl.h",
    "host/llb_minsky_reg.h",
    "host/llb_qwen4_fmt.h",
    "tools/sys1dual/serve_structured.h",
    "docs/ARCHITECTURE.md",
    "docs/backends.md"
  };

  int32_t* prefix_ids = (int32_t*)malloc((size_t)prefix_n * sizeof(int32_t));
  int32_t* scratch_ids[8] = {0};
  int alloc_ok = (prefix_ids != NULL);
  for (int t = 0; t < 8; t++) {
    scratch_ids[t] = (int32_t*)malloc((size_t)scratch_n * sizeof(int32_t));
    if (!scratch_ids[t]) alloc_ok = 0;
  }
  if (!alloc_ok) {
    free(prefix_ids);
    for (int t = 0; t < 8; t++) free(scratch_ids[t]);
    return 1;
  }

  {
    int pn = 0;
    q4_mj_encode_append(&rt->meta.tok,
                        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n",
                        1, prefix_ids, &pn, prefix_n);
    q4_mj_encode_append(&rt->meta.tok,
                        "You are a senior C/CUDA systems auditor. After each code excerpt below, emit strict JSON "
                        "findings with concrete 14-24 word technical summaries naming real functions, buffers, or "
                        "invariants from the excerpt. Never emit placeholders like '...'.",
                        0, prefix_ids, &pn, prefix_n);
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>user\nReference architecture notes:\n",
                        1, prefix_ids, &pn, prefix_n);
    int32_t tail_ids[16]; int tail_n = 0;
    q4_mj_encode_append(&rt->meta.tok, "\n<|im_end|>\n", 1, tail_ids, &tail_n, 16);
    int body_need = prefix_n - pn - tail_n;
    if (body_need <= 0 ||
        q4_mj_fill_real_tokens_from_file(rt, repo_root, "docs/MINSKY_REGISTER_RUNTIME.md", 0,
                                         prefix_ids + pn, body_need) != 0) {
      fprintf(stderr, "minsky-bench-combined: failed loading real prefix tokens\n");
      free(prefix_ids);
      for (int t = 0; t < 8; t++) free(scratch_ids[t]);
      return 1;
    }
    memcpy(prefix_ids + pn + body_need, tail_ids, (size_t)tail_n * sizeof(int32_t));
  }
  for (int t = 0; t < 8; t++) {
    int32_t hdr_ids[64], ftr_ids[96];
    int hn = 0, fn = 0;
    char hdr_txt[160], ftr_txt[256];
    snprintf(hdr_txt, sizeof(hdr_txt), "Inspect file `%s` excerpt:\n", kTurnFiles[t]);
    snprintf(ftr_txt, sizeof(ftr_txt),
             "\nSummarize 2 concrete technical findings from `%s` (real symbols/invariants, 14-24 words each, no placeholders).",
             kTurnFiles[t]);
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\n", 1, hdr_ids, &hn, 64);
    q4_mj_encode_append(&rt->meta.tok, hdr_txt, 0, hdr_ids, &hn, 64);
    q4_mj_encode_append(&rt->meta.tok, ftr_txt, 0, ftr_ids, &fn, 96);
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>assistant\n<think></think>", 1, ftr_ids, &fn, 96);
    int body_need = scratch_n - hn - fn;
    if (body_need <= 0 ||
        q4_mj_fill_real_tokens_from_file(rt, repo_root, kTurnFiles[t], 0,
                                         scratch_ids[t] + hn, body_need) != 0) {
      fprintf(stderr, "minsky-bench-combined: failed loading real turn file %s\n", kTurnFiles[t]);
      free(prefix_ids);
      for (int t2 = 0; t2 < 8; t2++) free(scratch_ids[t2]);
      return 1;
    }
    memcpy(scratch_ids[t], hdr_ids, (size_t)hn * sizeof(int32_t));
    memcpy(scratch_ids[t] + hn + body_need, ftr_ids, (size_t)fn * sizeof(int32_t));
  }

  LlbMinskyJump turn_prog;
  if (q4_mj_build_turn_return_prog(&turn_prog, &rt->meta.tok, 1, 0, 12, 13, 14, 15, slot_budget, 4) != LLB_MJ_OK) {
    free(prefix_ids);
    for (int t = 0; t < 8; t++) free(scratch_ids[t]);
    return 1;
  }

  Q4MinskyStack st;
  if (q4_minsky_stack_init(&st, rt, 4, tier) != LLB_MR_OK) {
    fprintf(stderr, "minsky-bench-combined: ERROR stack_init failed\n");
    llb_mj_free(&turn_prog); free(prefix_ids);
    for (int t = 0; t < 8; t++) free(scratch_ids[t]);
    return 1;
  }

  double a_wall[32], b_wall[32], a_dec[32], b_dec[32], a_tps[32], b_tps[32];
  double wall_spd[32], call_red[32], tps_gain[32];
  int all_ok = 1;
  int peak_a = 0, peak_b = 0, final_b = 0, calls_a = 0, calls_b = 0;
  char* sample_turn0 = NULL;

  for (int r = 0; r <= n_rounds; r++) {
    int ba_order = (r >= 2 && (r % 2 == 0));
    Q4CombinedArmMetrics ma, mb;
    int rc1 = 0, rc2 = 0;
    if (!ba_order) {
      rc1 = q4_minsky_run_combined_arm(rt, &st, 0, 0, &turn_prog, prefix_ids, prefix_n, scratch_ids, scratch_n, items_per_turn, &ma, NULL);
      rc2 = q4_minsky_run_combined_arm(rt, &st, 1, 1, &turn_prog, prefix_ids, prefix_n, scratch_ids, scratch_n, items_per_turn, &mb, r == 1 ? &sample_turn0 : NULL);
    } else {
      rc2 = q4_minsky_run_combined_arm(rt, &st, 1, 1, &turn_prog, prefix_ids, prefix_n, scratch_ids, scratch_n, items_per_turn, &mb, r == 1 ? &sample_turn0 : NULL);
      rc1 = q4_minsky_run_combined_arm(rt, &st, 0, 0, &turn_prog, prefix_ids, prefix_n, scratch_ids, scratch_n, items_per_turn, &ma, NULL);
    }
    if (rc1 != 0 || rc2 != 0) {
      fprintf(stderr, "minsky-bench-combined: ERROR round %d failed (rc1=%d rc2=%d)\n", r, rc1, rc2);
      all_ok = 0;
      break;
    }

    double wspd = (mb.wall_ms > 1e-6) ? ((ma.wall_ms / mb.wall_ms - 1.0) * 100.0) : 0.0;
    double cred = (ma.total_gpu_calls > 0) ? ((double)(ma.total_gpu_calls - mb.total_gpu_calls) * 100.0 / (double)ma.total_gpu_calls) : 0.0;
    double tg   = (ma.eff_output_tps > 1e-6) ? ((mb.eff_output_tps / ma.eff_output_tps - 1.0) * 100.0) : 0.0;

    if (r == 0) {
      fprintf(stderr, "minsky-bench-combined [warmup]: flat_serial=%.1fms (peak_kv=%d calls=%d tps=%.1f) | combined=%.1fms (peak_kv=%d calls=%d tps=%.1f, +%.1f%% wall)\n",
              ma.wall_ms, ma.peak_kv, ma.total_gpu_calls, ma.eff_output_tps,
              mb.wall_ms, mb.peak_kv, mb.total_gpu_calls, mb.eff_output_tps, wspd);
      fflush(stderr);
      continue;
    }

    int idx = r - 1;
    a_wall[idx] = ma.wall_ms; b_wall[idx] = mb.wall_ms;
    a_dec[idx]  = ma.decode_ms; b_dec[idx] = mb.decode_ms;
    a_tps[idx]  = ma.eff_output_tps; b_tps[idx] = mb.eff_output_tps;
    wall_spd[idx] = wspd; call_red[idx] = cred; tps_gain[idx] = tg;
    peak_a = ma.peak_kv; peak_b = mb.peak_kv; final_b = mb.final_kv;
    calls_a = ma.total_gpu_calls; calls_b = mb.total_gpu_calls;
    if (!ma.reg_invariants_ok || !mb.reg_invariants_ok || ma.valid_turns != 8 || mb.valid_turns != 8) all_ok = 0;

    printf("MINSKY_COMBINED_ROUND {\"round\":%d,\"order\":\"%s\",\"tier\":\"%s\",\"mode\":\"%s\","
           "\"flat_serial\":{\"wall_ms\":%.3f,\"pp_ms\":%.3f,\"decode_ms\":%.3f,\"eff_tps\":%.3f,"
           "\"out_tokens\":%d,\"gpu_calls\":%d,\"peak_kv\":%d,\"valid_turns\":%d},"
           "\"combined\":{\"wall_ms\":%.3f,\"pp_ms\":%.3f,\"decode_ms\":%.3f,\"eff_tps\":%.3f,"
           "\"out_tokens\":%d,\"free_tokens\":%d,\"forced_tokens\":%d,\"gpu_calls\":%d,"
           "\"peak_kv\":%d,\"final_kv\":%d,\"push_ms_med\":%.4f,\"pop_ms_med\":%.4f,"
           "\"push_pop_total_ms\":%.4f,\"spill_bytes\":%zu,\"valid_turns\":%d,\"reg_ok\":%d},"
           "\"paired\":{\"wall_speedup_pct\":%.3f,\"eff_tps_gain_pct\":%.3f,\"gpu_call_reduction_pct\":%.3f,"
           "\"peak_kv_reduction_x\":%.4f}}\n",
           r, ba_order ? "BA" : "AB", tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
           rt->opts.exact_mode ? "exact" : "fast",
           ma.wall_ms, ma.pp_ms, ma.decode_ms, ma.eff_output_tps, ma.total_out_tokens,
           ma.total_gpu_calls, ma.peak_kv, ma.valid_turns,
           mb.wall_ms, mb.pp_ms, mb.decode_ms, mb.eff_output_tps, mb.total_out_tokens,
           mb.total_free_tokens, mb.total_forced_tokens, mb.total_gpu_calls,
           mb.peak_kv, mb.final_kv, mb.push_ms_med, mb.pop_ms_med, mb.push_pop_total_ms,
           mb.spill_bytes, mb.valid_turns, mb.reg_invariants_ok,
           wspd, tg, cred, mb.peak_kv ? ((double)ma.peak_kv / (double)mb.peak_kv) : 0.0);
    fflush(stdout);
  }

  printf("MINSKY_COMBINED_SUMMARY {\"tier\":\"%s\",\"mode\":\"%s\",\"rounds\":%d,"
         "\"flat_wall_ms_med\":%.3f,\"combined_wall_ms_med\":%.3f,\"wall_speedup_pct_med\":%.3f,"
         "\"flat_decode_ms_med\":%.3f,\"combined_decode_ms_med\":%.3f,"
         "\"flat_eff_tps_med\":%.3f,\"combined_eff_tps_med\":%.3f,\"eff_tps_gain_pct_med\":%.3f,"
         "\"flat_gpu_calls\":%d,\"combined_gpu_calls\":%d,\"gpu_call_reduction_pct_med\":%.3f,"
         "\"peak_kv_flat\":%d,\"peak_kv_combined\":%d,\"final_kv_combined\":%d,\"peak_kv_reduction_x\":%.4f,"
         "\"all_valid\":%d,\"sample_turn0\":",
         tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
         rt->opts.exact_mode ? "exact" : "fast", n_rounds,
         q4_minsky_median(a_wall, n_rounds), q4_minsky_median(b_wall, n_rounds), q4_minsky_median(wall_spd, n_rounds),
         q4_minsky_median(a_dec, n_rounds), q4_minsky_median(b_dec, n_rounds),
         q4_minsky_median(a_tps, n_rounds), q4_minsky_median(b_tps, n_rounds), q4_minsky_median(tps_gain, n_rounds),
         calls_a, calls_b, q4_minsky_median(call_red, n_rounds),
         peak_a, peak_b, final_b, peak_b ? ((double)peak_a / (double)peak_b) : 0.0,
         all_ok);
  q4_json_escape_print(stdout, sample_turn0 ? sample_turn0 : "");
  fputs("}\n", stdout);
  fflush(stdout);

  free(sample_turn0);
  q4_minsky_stack_free(&st);
  llb_mj_free(&turn_prog);
  free(prefix_ids);
  for (int t = 0; t < 8; t++) free(scratch_ids[t]);
  return all_ok ? 0 : 1;
}

// ---- Amendment 1 §4: Real Varied Agent Task Battery (--minsky-real-tasks) ---
// Runs Task A (Multi-File Code Audit), Task B (Long-Document Synthesis), and Task C
// (Multi-Tool Call + Exact-Count Extraction + Hard Budget Wrap-Up) with real repo files,
// real Qwen4 chat formatting, real greedy LLM generation, and json_parse verification!

static inline int q4_mj_build_code_audit_prog(LlbMinskyJump* prog, const Q4Tokenizer* tok,
                                              const char* filename, int reg_turn, int reg_prev_handle,
                                              int reg_b1, int reg_b2, int reg_b3) {
  llb_mj_init(prog);
  void* ec = (void*)tok;
  char mid1[256];
  snprintf(mid1, sizeof(mid1), ",\"file\":\"%s\",\"prev_spill_handle\":", filename);
  int32_t n0  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"turn\":", -1);
  int32_t n1  = llb_mj_add_emit_int(prog, reg_turn, -1);
  int32_t n2  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, mid1, -1);
  int32_t n3  = llb_mj_add_emit_int(prog, reg_prev_handle, -1);
  int32_t n4  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"finding\":{\"symbol\":\"", -1);
  int32_t n5  = llb_mj_add_set_imm(prog, reg_b1, 10, -1);
  int32_t n6  = llb_mj_add_gen_until(prog, -1, "\"", reg_b1, 1, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n7  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\",\"risk\":\"", -1);
  int32_t n8  = llb_mj_add_set_imm(prog, reg_b2, 18, -1);
  int32_t n9  = llb_mj_add_gen_until(prog, -1, "\"", reg_b2, 2, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n10 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\",\"action\":\"", -1);
  int32_t n11 = llb_mj_add_set_imm(prog, reg_b3, 18, -1);
  int32_t n12 = llb_mj_add_gen_until(prog, -1, "\"", reg_b3, 2, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n13 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\"},\"verified\":true}", -1);
  int32_t n14 = llb_mj_add_halt(prog);
  if (n0 < 0 || n1 < 0 || n2 < 0 || n3 < 0 || n4 < 0 || n5 < 0 || n6 < 0 || n7 < 0 ||
      n8 < 0 || n9 < 0 || n10 < 0 || n11 < 0 || n12 < 0 || n13 < 0 || n14 < 0) {
    llb_mj_free(prog); return LLB_MJ_ERR_OOM;
  }
  llb_mj_patch_next(prog, n0, n1); llb_mj_patch_next(prog, n1, n2);
  llb_mj_patch_next(prog, n2, n3); llb_mj_patch_next(prog, n3, n4);
  llb_mj_patch_next(prog, n4, n5); llb_mj_patch_next(prog, n5, n6);
  llb_mj_patch_next(prog, n6, n7); llb_mj_patch_next_z(prog, n6, n7);
  llb_mj_patch_next(prog, n7, n8); llb_mj_patch_next(prog, n8, n9);
  llb_mj_patch_next(prog, n9, n10); llb_mj_patch_next_z(prog, n9, n10);
  llb_mj_patch_next(prog, n10, n11); llb_mj_patch_next(prog, n11, n12);
  llb_mj_patch_next(prog, n12, n13); llb_mj_patch_next_z(prog, n12, n13);
  llb_mj_patch_next(prog, n13, n14);
  return LLB_MJ_OK;
}

static inline int q4_mj_build_doc_synth_prog(LlbMinskyJump* prog, const Q4Tokenizer* tok,
                                             const char* source_name, int reg_chunk,
                                             int reg_rem, int reg_id, int reg_b1, int reg_b2, int reg_ct) {
  llb_mj_init(prog);
  void* ec = (void*)tok;
  char mid[256];
  snprintf(mid, sizeof(mid), ",\"source\":\"%s\",\"claims\":[", source_name);
  int32_t n0  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"chunk\":", -1);
  int32_t n1  = llb_mj_add_emit_int(prog, reg_chunk, -1);
  int32_t n2  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, mid, -1);
  int32_t n3  = llb_mj_add_decjz(prog, reg_rem, -1, -1);
  int32_t n4  = llb_mj_add_inc(prog, reg_id, -1);
  int32_t n5  = llb_mj_add_inc(prog, reg_ct, -1);
  int32_t n6  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"id\":", -1);
  int32_t n7  = llb_mj_add_emit_int(prog, reg_id, -1);
  int32_t n8  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"topic\":\"", -1);
  int32_t n9  = llb_mj_add_set_imm(prog, reg_b1, 8, -1);
  int32_t n10 = llb_mj_add_gen_until(prog, -1, "\"", reg_b1, 1, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n11 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\",\"claim\":\"", -1);
  int32_t n12 = llb_mj_add_set_imm(prog, reg_b2, 22, -1);
  int32_t n13 = llb_mj_add_gen_until(prog, -1, "\"", reg_b2, 3, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n14 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\"}", -1);
  int32_t n15 = llb_mj_add_decjz(prog, reg_rem, -1, -1);
  int32_t n16 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",", -1);
  int32_t n17 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "],\"count\":", -1);
  int32_t n18 = llb_mj_add_emit_int(prog, reg_ct, -1);
  int32_t n19 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "}", -1);
  int32_t n20 = llb_mj_add_halt(prog);
  if (n0 < 0 || n1 < 0 || n2 < 0 || n3 < 0 || n4 < 0 || n5 < 0 || n6 < 0 || n7 < 0 ||
      n8 < 0 || n9 < 0 || n10 < 0 || n11 < 0 || n12 < 0 || n13 < 0 || n14 < 0 ||
      n15 < 0 || n16 < 0 || n17 < 0 || n18 < 0 || n19 < 0 || n20 < 0) {
    llb_mj_free(prog); return LLB_MJ_ERR_OOM;
  }
  llb_mj_patch_next(prog, n0, n1); llb_mj_patch_next(prog, n1, n2);
  llb_mj_patch_next(prog, n2, n3); llb_mj_patch_next(prog, n3, n4); llb_mj_patch_next_z(prog, n3, n17);
  llb_mj_patch_next(prog, n4, n5); llb_mj_patch_next(prog, n5, n6);
  llb_mj_patch_next(prog, n6, n7); llb_mj_patch_next(prog, n7, n8);
  llb_mj_patch_next(prog, n8, n9); llb_mj_patch_next(prog, n9, n10);
  llb_mj_patch_next(prog, n10, n11); llb_mj_patch_next_z(prog, n10, n11);
  llb_mj_patch_next(prog, n11, n12); llb_mj_patch_next(prog, n12, n13);
  llb_mj_patch_next(prog, n13, n14); llb_mj_patch_next_z(prog, n13, n14);
  llb_mj_patch_next(prog, n14, n15); llb_mj_patch_next(prog, n15, n16); llb_mj_patch_next_z(prog, n15, n17);
  llb_mj_patch_next(prog, n16, n4);
  llb_mj_patch_next(prog, n17, n18); llb_mj_patch_next(prog, n18, n19);
  llb_mj_patch_next(prog, n19, n20);
  return LLB_MJ_OK;
}

static inline int q4_mj_build_tool_call_prog(LlbMinskyJump* prog, const Q4Tokenizer* tok,
                                             int reg_rem, int reg_id, int reg_b1, int reg_b2, int reg_b3, int reg_ct) {
  llb_mj_init(prog);
  void* ec = (void*)tok;
  int32_t n0  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"tool_calls\":[", -1);
  int32_t n1  = llb_mj_add_decjz(prog, reg_rem, -1, -1);
  int32_t n2  = llb_mj_add_inc(prog, reg_id, -1);
  int32_t n3  = llb_mj_add_inc(prog, reg_ct, -1);
  int32_t n4  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "{\"id\":", -1);
  int32_t n5  = llb_mj_add_emit_int(prog, reg_id, -1);
  int32_t n6  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",\"name\":\"", -1);
  int32_t n7  = llb_mj_add_set_imm(prog, reg_b1, 8, -1);
  int32_t n8  = llb_mj_add_gen_until(prog, -1, "\"", reg_b1, 1, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n9  = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\",\"arguments\":{\"path\":\"", -1);
  int32_t n10 = llb_mj_add_set_imm(prog, reg_b2, 12, -1);
  int32_t n11 = llb_mj_add_gen_until(prog, -1, "\"", reg_b2, 1, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n12 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\",\"query\":\"", -1);
  int32_t n13 = llb_mj_add_set_imm(prog, reg_b3, 14, -1);
  int32_t n14 = llb_mj_add_gen_until(prog, -1, "\"", reg_b3, 2, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n15 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "\"}}", -1);
  int32_t n16 = llb_mj_add_decjz(prog, reg_rem, -1, -1);
  int32_t n17 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, ",", -1);
  int32_t n18 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "],\"total_calls\":", -1);
  int32_t n19 = llb_mj_add_emit_int(prog, reg_ct, -1);
  int32_t n20 = llb_mj_add_literal_str(prog, q4_mj_encode_cb, ec, "}", -1);
  int32_t n21 = llb_mj_add_halt(prog);
  if (n0 < 0 || n1 < 0 || n2 < 0 || n3 < 0 || n4 < 0 || n5 < 0 || n6 < 0 || n7 < 0 ||
      n8 < 0 || n9 < 0 || n10 < 0 || n11 < 0 || n12 < 0 || n13 < 0 || n14 < 0 ||
      n15 < 0 || n16 < 0 || n17 < 0 || n18 < 0 || n19 < 0 || n20 < 0 || n21 < 0) {
    llb_mj_free(prog); return LLB_MJ_ERR_OOM;
  }
  llb_mj_patch_next(prog, n0, n1); llb_mj_patch_next(prog, n1, n2); llb_mj_patch_next_z(prog, n1, n18);
  llb_mj_patch_next(prog, n2, n3); llb_mj_patch_next(prog, n3, n4);
  llb_mj_patch_next(prog, n4, n5); llb_mj_patch_next(prog, n5, n6);
  llb_mj_patch_next(prog, n6, n7); llb_mj_patch_next(prog, n7, n8);
  llb_mj_patch_next(prog, n8, n9); llb_mj_patch_next_z(prog, n8, n9);
  llb_mj_patch_next(prog, n9, n10); llb_mj_patch_next(prog, n10, n11);
  llb_mj_patch_next(prog, n11, n12); llb_mj_patch_next_z(prog, n11, n12);
  llb_mj_patch_next(prog, n12, n13); llb_mj_patch_next(prog, n13, n14);
  llb_mj_patch_next(prog, n14, n15); llb_mj_patch_next_z(prog, n14, n15);
  llb_mj_patch_next(prog, n15, n16); llb_mj_patch_next(prog, n16, n17); llb_mj_patch_next_z(prog, n16, n18);
  llb_mj_patch_next(prog, n17, n2);
  llb_mj_patch_next(prog, n18, n19); llb_mj_patch_next(prog, n19, n20);
  llb_mj_patch_next(prog, n20, n21);
  return LLB_MJ_OK;
}

static inline int q4_minsky_run_real_tasks(Q4Runtime* rt, Q4MinskyTier tier, const char* repo_root) {
  int all_ok = 1;
#define Q4_RT_FAIL(msg) do { fprintf(stderr, "minsky-real-tasks: FAIL %s (line %d, pos=%d/%d)\n", (msg), __LINE__, rt->pos, rt->opts.ctx_cap); all_ok = 0; } while (0)
  Q4MinskyStack st;
  if (q4_minsky_stack_init(&st, rt, 4, tier) != LLB_MR_OK) {
    fprintf(stderr, "minsky-real-tasks: stack_init failed\n");
    return 1;
  }

  // ---- TASK A: Multi-File Code Audit & Patch Triage Agent (6 real C/CUDA headers) ----
  {
    static const char* kAuditFiles[6] = {
      "host/llb_grammar.h",
      "host/llb_kv_impl.h",
      "host/llb_banks_impl.h",
      "host/llb_minsky_reg.h",
      "host/llb_qwen4_fmt.h",
      "tools/sys1dual/serve_structured.h"
    };
    const char* sys_prompt = "You are a senior C/CUDA systems auditor inspecting Eureka Engine headers. "
                             "Identify a concrete symbol, a specific edge-case risk, and a concise engineering action in JSON.";
    int32_t sys_ids[512];
    int sys_n = 0;
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n", 1, sys_ids, &sys_n, 512);
    q4_mj_encode_append(&rt->meta.tok, sys_prompt, 0, sys_ids, &sys_n, 512);
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, sys_ids, &sys_n, 512);

    // Pre-tokenize 6 real file-read turns (each ~1400-1800 tokens of real C source)
    int32_t* turn_toks[6] = {0};
    int turn_len[6] = {0};
    for (int t = 0; t < 6; t++) {
      size_t slen = 0;
      char* code = q4_mj_read_file_slice(repo_root, kAuditFiles[t], 0, 5200, &slen);
      char* msg = (char*)malloc(slen + 512u);
      if (!msg) { free(code); q4_minsky_stack_free(&st); return 1; }
      snprintf(msg, slen + 512u, "Audit file `%s` below. Identify one important function/struct symbol, one subtle risk/invariant, and one concrete action:\n```c\n%s\n```",
               kAuditFiles[t], code ? code : "");
      int cap = (int)strlen(msg) + 256;
      turn_toks[t] = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
      if (!turn_toks[t]) { free(code); free(msg); q4_minsky_stack_free(&st); return 1; }
      int n = 0;
      q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\n", 1, turn_toks[t], &n, cap);
      q4_mj_encode_append(&rt->meta.tok, msg, 0, turn_toks[t], &n, cap);
      q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>assistant\n<think></think>", 1, turn_toks[t], &n, cap);
      turn_len[t] = n;
      free(code); free(msg);
    }

    // Run Arm A (Flat Serial) vs Arm B (Combined D1+D2)
    double wall_a = 0.0, wall_b = 0.0, dec_a = 0.0, dec_b = 0.0;
    int peak_a = 0, peak_b = 0, final_b = 0, calls_a = 0, calls_b = 0, toks_a = 0, toks_b = 0, valid_a = 0, valid_b = 0;
    for (int arm = 0; arm < 2; arm++) {
      int comb = (arm == 1);
      q4_rt_reset(rt);
      if (comb) q4_minsky_stack_reset(&st);
      LlbMinskyVM fvm; llb_minsky_vm_init(&fvm);
      LlbMinskyVM* vm = comb ? &st.vm : &fvm;
      llb_minsky_set(vm, 0, 0); // turn
      llb_minsky_set(vm, 1, 0); // prev spill handle

      double t0 = q4_now_ms();
      int32_t cur = 0;
      if (q4_prefill_ids(rt, sys_ids, sys_n, &cur, NULL) != 0) Q4_RT_FAIL("A_sys");
      for (int t = 0; t < 6; t++) {
        llb_minsky_inc(vm, 0);
        if (comb && q4_minsky_frame_push(&st, rt, (uint32_t)(t + 1), 0u, NULL) != LLB_MR_OK) Q4_RT_FAIL("A_push");
        if (q4_prefill_ids(rt, turn_toks[t], turn_len[t], &cur, NULL) != 0) Q4_RT_FAIL("A_turn_pp");
        LlbMinskyJump jp;
        if (q4_mj_build_code_audit_prog(&jp, &rt->meta.tok, kAuditFiles[t], 0, 1, 10, 11, 12) != LLB_MJ_OK) { Q4_RT_FAIL("A_prog"); break; }
        Q4MjRunResult rj; q4_mj_result_init(&rj, 256, 0, 0);
        int mrc = comb ? q4_mj_run_batched(rt, &jp, vm, 0, cur, 1, 0, &rj)
                       : q4_mj_run_serial(rt, &jp, vm, cur, 1, 0, &rj);
        if (mrc != LLB_MJ_OK) Q4_RT_FAIL("A_mj");
        char* out_s = q4_mj_detok_alloc(&rt->meta.tok, rj.out_tokens, rj.n_tokens);
        const char* je = NULL; jv* jroot = json_parse(out_s ? out_s : "", &je);
        int ok = (mrc == LLB_MJ_OK && jroot && jroot->type == J_OBJ && json_get(jroot, "finding") != NULL &&
                  json_get(jroot, "turn") != NULL && (int)json_get(jroot, "turn")->num == t + 1);
        json_free(jroot);

        if (comb) {
          if (rt->pos > peak_b) peak_b = rt->pos;
          calls_b += rj.gpu_calls; toks_b += rj.n_tokens; dec_b += rj.wall_ms;
          if (ok) valid_b++; else Q4_RT_FAIL("A_ok_b");
          printf("MINSKY_REAL_TASK_A_OUTPUT {\"turn\":%d,\"file\":\"%s\",\"valid\":%d,\"tokens\":%d,\"gpu_calls\":%d,\"output\":",
                 t + 1, kAuditFiles[t], ok, rj.n_tokens, rj.gpu_calls);
          q4_json_escape_print(stdout, out_s ? out_s : "");
          fputs("}\n", stdout);
          fflush(stdout);

          int64_t handle = 0;
          if (q4_minsky_frame_pop(&st, rt, turn_toks[t], (size_t)turn_len[t], 1, &handle, NULL) != LLB_MR_OK) Q4_RT_FAIL("A_pop");
          int32_t cids[256];
          int cn = 0;
          q4_mj_encode_append(&rt->meta.tok, "<|im_start|>assistant\n", 1, cids, &cn, 256);
          q4_mj_encode_append(&rt->meta.tok, out_s ? out_s : "{}", 0, cids, &cn, 256);
          q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, cids, &cn, 256);
          if (cn > 0 && q4_prefill_ids(rt, cids, cn, &cur, NULL) != 0) Q4_RT_FAIL("A_commit");
          if (rt->pos > peak_b) peak_b = rt->pos;
        } else {
          if (rt->pos > peak_a) peak_a = rt->pos;
          calls_a += rj.gpu_calls; toks_a += rj.n_tokens; dec_a += rj.wall_ms;
          if (ok) valid_a++; else Q4_RT_FAIL("A_ok_a");
          int32_t eids[8];
          int en = 0;
          q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, eids, &en, 8);
          if (en > 0 && q4_prefill_ids(rt, eids, en, &cur, NULL) != 0) Q4_RT_FAIL("A_end");
          if (rt->pos > peak_a) peak_a = rt->pos;
        }
        free(out_s); q4_mj_result_free(&rj); llb_mj_free(&jp);
      }
      if (comb) { wall_b = q4_now_ms() - t0; final_b = rt->pos; }
      else      { wall_a = q4_now_ms() - t0; }
      llb_minsky_vm_free(&fvm);
    }
    printf("MINSKY_REAL_TASK_SUMMARY {\"task\":\"A_code_audit\",\"turns\":6,\"flat_wall_ms\":%.3f,\"combined_wall_ms\":%.3f,"
           "\"wall_speedup_pct\":%.3f,\"flat_decode_ms\":%.3f,\"combined_decode_ms\":%.3f,"
           "\"flat_peak_kv\":%d,\"combined_peak_kv\":%d,\"combined_final_kv\":%d,\"peak_kv_reduction_x\":%.4f,"
           "\"flat_gpu_calls\":%d,\"combined_gpu_calls\":%d,\"gpu_call_reduction_pct\":%.2f,"
           "\"flat_tokens\":%d,\"combined_tokens\":%d,\"valid_a\":%d,\"valid_b\":%d}\n",
           wall_a, wall_b, wall_b > 1e-6 ? ((wall_a / wall_b - 1.0) * 100.0) : 0.0, dec_a, dec_b,
           peak_a, peak_b, final_b, peak_b ? ((double)peak_a / (double)peak_b) : 0.0,
           calls_a, calls_b, calls_a ? ((double)(calls_a - calls_b) * 100.0 / (double)calls_a) : 0.0,
           toks_a, toks_b, valid_a, valid_b);
    fflush(stdout);
    for (int t = 0; t < 6; t++) free(turn_toks[t]);
  }

  // ---- TASK B: Long-Document Technical Synthesis & Audit Agent (6 real doc chunks) ----
  {
    struct { const char* file; size_t off; } kDocChunks[6] = {
      { "receipts/CAMPAIGN_CHRONICLE.md", 0 },
      { "receipts/CAMPAIGN_CHRONICLE.md", 10000 },
      { "receipts/CAMPAIGN_CHRONICLE.md", 20000 },
      { "docs/ARCHITECTURE.md", 0 },
      { "docs/backends.md", 0 },
      { "receipts/qwen4-35b-a3b/PREREG.md", 0 }
    };
    int32_t sys_ids[512];
    int sys_n = 0;
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n"
                        "You are a technical synthesis agent. Extract 2 concrete factual claims with topic labels in valid JSON.<|im_end|>\n", 1, sys_ids, &sys_n, 512);
    int32_t* turn_toks[6] = {0};
    int turn_len[6] = {0};
    for (int t = 0; t < 6; t++) {
      size_t slen = 0;
      char* doc = q4_mj_read_file_slice(repo_root, kDocChunks[t].file, kDocChunks[t].off, 5600, &slen);
      char* msg = (char*)malloc(slen + 512u);
      if (!msg) { free(doc); for (int k = 0; k < t; k++) free(turn_toks[k]); q4_minsky_stack_free(&st); return 1; }
      snprintf(msg, slen + 512u, "Synthesize 2 key technical facts from `%s` (offset %zu):\n%s\n",
               kDocChunks[t].file, kDocChunks[t].off, doc ? doc : "");
      int cap = (int)strlen(msg) + 256;
      turn_toks[t] = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
      if (!turn_toks[t]) { free(doc); free(msg); for (int k = 0; k < t; k++) free(turn_toks[k]); q4_minsky_stack_free(&st); return 1; }
      int n = 0;
      q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\n", 1, turn_toks[t], &n, cap);
      q4_mj_encode_append(&rt->meta.tok, msg, 0, turn_toks[t], &n, cap);
      q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>assistant\n<think></think>", 1, turn_toks[t], &n, cap);
      turn_len[t] = n;
      free(doc); free(msg);
    }

    double wall_a = 0.0, wall_b = 0.0, dec_a = 0.0, dec_b = 0.0;
    int peak_a = 0, peak_b = 0, final_b = 0, calls_a = 0, calls_b = 0, toks_a = 0, toks_b = 0, valid_a = 0, valid_b = 0;
    for (int arm = 0; arm < 2; arm++) {
      int comb = (arm == 1);
      q4_rt_reset(rt);
      if (comb) q4_minsky_stack_reset(&st);
      LlbMinskyVM fvm; llb_minsky_vm_init(&fvm);
      LlbMinskyVM* vm = comb ? &st.vm : &fvm;
      llb_minsky_set(vm, 0, 0); // chunk index

      double t0 = q4_now_ms();
      int32_t cur = 0;
      if (q4_prefill_ids(rt, sys_ids, sys_n, &cur, NULL) != 0) Q4_RT_FAIL("B_sys");
      for (int t = 0; t < 6; t++) {
        llb_minsky_inc(vm, 0);
        llb_minsky_set(vm, 2, 2); // 2 claims per chunk
        llb_minsky_set(vm, 3, 0); // claim id
        llb_minsky_set(vm, 6, 0); // count
        if (comb && q4_minsky_frame_push(&st, rt, (uint32_t)(t + 1), 0u, NULL) != LLB_MR_OK) Q4_RT_FAIL("B_push");
        if (q4_prefill_ids(rt, turn_toks[t], turn_len[t], &cur, NULL) != 0) Q4_RT_FAIL("B_turn_pp");
        LlbMinskyJump jp;
        if (q4_mj_build_doc_synth_prog(&jp, &rt->meta.tok, kDocChunks[t].file, 0, 2, 3, 4, 5, 6) != LLB_MJ_OK) { Q4_RT_FAIL("B_prog"); break; }
        Q4MjRunResult rj; q4_mj_result_init(&rj, 256, 0, 0);
        int mrc = comb ? q4_mj_run_batched(rt, &jp, vm, 0, cur, 1, 0, &rj)
                       : q4_mj_run_serial(rt, &jp, vm, cur, 1, 0, &rj);
        if (mrc != LLB_MJ_OK) Q4_RT_FAIL("B_mj");
        char* out_s = q4_mj_detok_alloc(&rt->meta.tok, rj.out_tokens, rj.n_tokens);
        int ok = (mrc == LLB_MJ_OK) && q4_mj_validate_items_json(out_s, "claims", "count", 2, 0, 0);
        if (comb) {
          if (rt->pos > peak_b) peak_b = rt->pos;
          calls_b += rj.gpu_calls; toks_b += rj.n_tokens; dec_b += rj.wall_ms;
          if (ok) valid_b++; else Q4_RT_FAIL("B_ok_b");
          printf("MINSKY_REAL_TASK_B_OUTPUT {\"chunk\":%d,\"source\":\"%s\",\"valid\":%d,\"tokens\":%d,\"gpu_calls\":%d,\"output\":",
                 t + 1, kDocChunks[t].file, ok, rj.n_tokens, rj.gpu_calls);
          q4_json_escape_print(stdout, out_s ? out_s : "");
          fputs("}\n", stdout);
          fflush(stdout);

          int64_t handle = 0;
          if (q4_minsky_frame_pop(&st, rt, turn_toks[t], (size_t)turn_len[t], 1, &handle, NULL) != LLB_MR_OK) Q4_RT_FAIL("B_pop");
          int32_t cids[256];
          int cn = 0;
          q4_mj_encode_append(&rt->meta.tok, "<|im_start|>assistant\n", 1, cids, &cn, 256);
          q4_mj_encode_append(&rt->meta.tok, out_s ? out_s : "{}", 0, cids, &cn, 256);
          q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, cids, &cn, 256);
          if (cn > 0 && q4_prefill_ids(rt, cids, cn, &cur, NULL) != 0) Q4_RT_FAIL("B_commit");
          if (rt->pos > peak_b) peak_b = rt->pos;
        } else {
          if (rt->pos > peak_a) peak_a = rt->pos;
          calls_a += rj.gpu_calls; toks_a += rj.n_tokens; dec_a += rj.wall_ms;
          if (ok) valid_a++; else Q4_RT_FAIL("B_ok_a");
          int32_t eids[8];
          int en = 0;
          q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, eids, &en, 8);
          if (en > 0 && q4_prefill_ids(rt, eids, en, &cur, NULL) != 0) Q4_RT_FAIL("B_end");
          if (rt->pos > peak_a) peak_a = rt->pos;
        }
        free(out_s); q4_mj_result_free(&rj); llb_mj_free(&jp);
      }
      if (comb) { wall_b = q4_now_ms() - t0; final_b = rt->pos; }
      else      { wall_a = q4_now_ms() - t0; }
      llb_minsky_vm_free(&fvm);
    }
    printf("MINSKY_REAL_TASK_SUMMARY {\"task\":\"B_long_doc_synthesis\",\"turns\":6,\"flat_wall_ms\":%.3f,\"combined_wall_ms\":%.3f,"
           "\"wall_speedup_pct\":%.3f,\"flat_decode_ms\":%.3f,\"combined_decode_ms\":%.3f,"
           "\"flat_peak_kv\":%d,\"combined_peak_kv\":%d,\"combined_final_kv\":%d,\"peak_kv_reduction_x\":%.4f,"
           "\"flat_gpu_calls\":%d,\"combined_gpu_calls\":%d,\"gpu_call_reduction_pct\":%.2f,"
           "\"flat_tokens\":%d,\"combined_tokens\":%d,\"valid_a\":%d,\"valid_b\":%d}\n",
           wall_a, wall_b, wall_b > 1e-6 ? ((wall_a / wall_b - 1.0) * 100.0) : 0.0, dec_a, dec_b,
           peak_a, peak_b, final_b, peak_b ? ((double)peak_a / (double)peak_b) : 0.0,
           calls_a, calls_b, calls_a ? ((double)(calls_a - calls_b) * 100.0 / (double)calls_a) : 0.0,
           toks_a, toks_b, valid_a, valid_b);
    fflush(stdout);
    for (int t = 0; t < 6; t++) free(turn_toks[t]);
  }

  // ---- TASK C: Multi-Tool Dispatch (C1), Exact-6 Extraction (C2), Hard Budget Wrap-Up (C3) ----
  {
    // C1: 3-tool diagnostic workflow
    int32_t p1[1024];
    int p1n = q4_encode_chat_turn(&rt->meta.tok,
                                  "You are a CUDA debugging agent. Emit 3 concrete tool calls (grep, read_file, run_test) in JSON.",
                                  "Diagnose why sparse QSA top-k block selection in host/llb_qwen4.cuh could have warp-order nondeterminism at pos >= 2048 and verify bit-exact parity.",
                                  0, "off", p1, 1024);
    if (p1n > 1024) p1n = 1024;
    LlbMinskyJump jp1;
    if (q4_mj_build_tool_call_prog(&jp1, &rt->meta.tok, 0, 1, 2, 3, 4, 5) != LLB_MJ_OK) { q4_minsky_stack_free(&st); return 1; }
    Q4MjRunResult ra, rb; q4_mj_result_init(&ra, 512, 0, 0); q4_mj_result_init(&rb, 512, 0, 0);
    LlbMinskyVM va, vb; llb_minsky_vm_init(&va); llb_minsky_vm_init(&vb);
    llb_minsky_set(&va, 0, 3); llb_minsky_set(&vb, 0, 3);
    int32_t pt = 0;
    int rc_c1a = 0, rc_c1b = 0;
    q4_rt_reset(rt); if (q4_prefill_ids(rt, p1, p1n, &pt, NULL) == 0) rc_c1a = q4_mj_run_serial(rt, &jp1, &va, pt, 1, 0, &ra); else rc_c1a = -1;
    q4_rt_reset(rt); if (q4_prefill_ids(rt, p1, p1n, &pt, NULL) == 0) rc_c1b = q4_mj_run_batched(rt, &jp1, &vb, 0, pt, 1, 0, &rb); else rc_c1b = -1;
    char* s1 = q4_mj_detok_alloc(&rt->meta.tok, rb.out_tokens, rb.n_tokens);
    int ok1 = (rc_c1a == LLB_MJ_OK && rc_c1b == LLB_MJ_OK) && q4_mj_validate_items_json(s1, "tool_calls", "total_calls", 3, 0, 0);
    if (!ok1) all_ok = 0;
    printf("MINSKY_REAL_TASK_C_OUTPUT {\"subtask\":\"C1_multi_tool_call\",\"valid\":%d,\"serial_wall_ms\":%.3f,"
           "\"batched_wall_ms\":%.3f,\"tps_speedup_pct\":%.2f,\"serial_calls\":%d,\"batched_calls\":%d,"
           "\"call_reduction_pct\":%.2f,\"tokens\":%d,\"filtered\":%d,\"output\":",
           ok1, ra.wall_ms, rb.wall_ms,
           (ra.wall_ms > 1e-6 && rb.wall_ms > 1e-6) ? (((rb.n_tokens / rb.wall_ms) / (ra.n_tokens / ra.wall_ms) - 1.0) * 100.0) : 0.0,
           ra.gpu_calls, rb.gpu_calls,
           ra.gpu_calls ? ((double)(ra.gpu_calls - rb.gpu_calls) * 100.0 / (double)ra.gpu_calls) : 0.0,
           rb.n_tokens, rb.filtered_tokens);
    q4_json_escape_print(stdout, s1 ? s1 : "");
    fputs("}\n", stdout);
    fflush(stdout);
    free(s1); q4_mj_result_free(&ra); q4_mj_result_free(&rb); llb_minsky_vm_free(&va); llb_minsky_vm_free(&vb); llb_mj_free(&jp1);

    // C2: Exact N=6 row JSON table extraction from docs/ARCHITECTURE.md
    size_t alen = 0;
    char* arch = q4_mj_read_file_slice(repo_root, "docs/ARCHITECTURE.md", 0, 3500, &alen);
    char* u2 = (char*)malloc(alen + 512u);
    if (!u2) { free(arch); q4_minsky_stack_free(&st); return 1; }
    snprintf(u2, alen + 512u,
             "Extract 6 distinct, non-repeating architectural facts from docs/ARCHITECTURE.md below. "
             "Each item summary (id 1 through 6) MUST describe a different component, stack, or rule (never repeat an earlier item):\n%s\n",
             arch ? arch : "");
    int p2_cap = (int)strlen(u2) + 512;
    int32_t* p2 = (int32_t*)malloc((size_t)p2_cap * sizeof(int32_t));
    if (!p2) { free(arch); free(u2); q4_minsky_stack_free(&st); return 1; }
    int p2n = q4_encode_chat_turn(&rt->meta.tok, "Extract exact JSON records from technical documentation.", u2, 0, "off", p2, p2_cap);
    if (p2n > p2_cap) p2n = p2_cap;
    free(arch); free(u2);
    LlbMinskyJump jp2;
    if (q4_mj_build_n_items_prog(&jp2, &rt->meta.tok, 0, 1, 2, 3, 22, 4) != LLB_MJ_OK) { free(p2); q4_minsky_stack_free(&st); return 1; }
    q4_mj_result_init(&ra, 512, 0, 0); q4_mj_result_init(&rb, 512, 0, 0);
    llb_minsky_vm_init(&va); llb_minsky_vm_init(&vb);
    llb_minsky_set(&va, 0, 6); llb_minsky_set(&vb, 0, 6);
    int rc_c2a = 0, rc_c2b = 0;
    q4_rt_reset(rt); if (q4_prefill_ids(rt, p2, p2n, &pt, NULL) == 0) rc_c2a = q4_mj_run_serial(rt, &jp2, &va, pt, 1, 0, &ra); else rc_c2a = -1;
    q4_rt_reset(rt); if (q4_prefill_ids(rt, p2, p2n, &pt, NULL) == 0) rc_c2b = q4_mj_run_batched(rt, &jp2, &vb, 0, pt, 1, 0, &rb); else rc_c2b = -1;
    char* s2 = q4_mj_detok_alloc(&rt->meta.tok, rb.out_tokens, rb.n_tokens);
    int ok2 = (rc_c2a == LLB_MJ_OK && rc_c2b == LLB_MJ_OK) && q4_mj_validate_items_json(s2, "items", "count", 6, 0, 0);
    if (!ok2) all_ok = 0;
    printf("MINSKY_REAL_TASK_C_OUTPUT {\"subtask\":\"C2_exact6_extraction\",\"valid\":%d,\"serial_wall_ms\":%.3f,"
           "\"batched_wall_ms\":%.3f,\"tps_speedup_pct\":%.2f,\"serial_calls\":%d,\"batched_calls\":%d,"
           "\"call_reduction_pct\":%.2f,\"tokens\":%d,\"filtered\":%d,\"output\":",
           ok2, ra.wall_ms, rb.wall_ms,
           (ra.wall_ms > 1e-6 && rb.wall_ms > 1e-6) ? (((rb.n_tokens / rb.wall_ms) / (ra.n_tokens / ra.wall_ms) - 1.0) * 100.0) : 0.0,
           ra.gpu_calls, rb.gpu_calls,
           ra.gpu_calls ? ((double)(ra.gpu_calls - rb.gpu_calls) * 100.0 / (double)ra.gpu_calls) : 0.0,
           rb.n_tokens, rb.filtered_tokens);
    q4_json_escape_print(stdout, s2 ? s2 : "");
    fputs("}\n", stdout);
    fflush(stdout);
    free(s2); free(p2); q4_mj_result_free(&ra); q4_mj_result_free(&rb); llb_minsky_vm_free(&va); llb_minsky_vm_free(&vb); llb_mj_free(&jp2);

    // C3: Hard Token-Budget DECJZ(R_budget) Wrap-Up Test (tight budget=8 on verbose open-ended prompt!)
    int32_t p3[1024];
    int p3n = q4_encode_chat_turn(&rt->meta.tok,
                                  "Provide an exhaustive, deeply detailed multi-paragraph explanation for every item.",
                                  "Explain in complete detail how Qwen4 hybrid GDN recurrence, sparse block-4 QSA attention, "
                                  "and layer-1 Engram PLE interact with LIFO stack-frame snapshots across 4 separate items.",
                                  0, "off", p3, 1024);
    if (p3n > 1024) p3n = 1024;
    LlbMinskyJump jp3;
    if (q4_mj_build_n_items_prog(&jp3, &rt->meta.tok, 0, 1, 2, 3, 8, 4) != LLB_MJ_OK) { q4_minsky_stack_free(&st); return 1; }
    q4_mj_result_init(&ra, 512, 0, 0); q4_mj_result_init(&rb, 512, 0, 0);
    llb_minsky_vm_init(&va); llb_minsky_vm_init(&vb);
    llb_minsky_set(&va, 0, 4); llb_minsky_set(&vb, 0, 4);
    int rc_c3a = 0, rc_c3b = 0;
    q4_rt_reset(rt); if (q4_prefill_ids(rt, p3, p3n, &pt, NULL) == 0) rc_c3a = q4_mj_run_serial(rt, &jp3, &va, pt, 1, 0, &ra); else rc_c3a = -1;
    q4_rt_reset(rt); if (q4_prefill_ids(rt, p3, p3n, &pt, NULL) == 0) rc_c3b = q4_mj_run_batched(rt, &jp3, &vb, 0, pt, 1, 0, &rb); else rc_c3b = -1;
    char* s3 = q4_mj_detok_alloc(&rt->meta.tok, rb.out_tokens, rb.n_tokens);
    int ok3 = (rc_c3a == LLB_MJ_OK && rc_c3b == LLB_MJ_OK) &&
              q4_mj_validate_items_json(s3, "items", "count", 4, 0, 0) && (rb.budget_wrapups == 4) && (vb.R[2] == 0);
    if (!ok3) all_ok = 0;
    printf("MINSKY_REAL_TASK_C_OUTPUT {\"subtask\":\"C3_hard_budget_wrapup\",\"valid\":%d,\"budget_per_slot\":8,"
           "\"budget_wrapups\":%d,\"final_budget_reg\":%" PRId64 ",\"serial_wall_ms\":%.3f,\"batched_wall_ms\":%.3f,"
           "\"serial_calls\":%d,\"batched_calls\":%d,\"call_reduction_pct\":%.2f,\"tokens\":%d,\"filtered\":%d,\"output\":",
           ok3, rb.budget_wrapups, vb.R[2], ra.wall_ms, rb.wall_ms, ra.gpu_calls, rb.gpu_calls,
           ra.gpu_calls ? ((double)(ra.gpu_calls - rb.gpu_calls) * 100.0 / (double)ra.gpu_calls) : 0.0,
           rb.n_tokens, rb.filtered_tokens);
    q4_json_escape_print(stdout, s3 ? s3 : "");
    fputs("}\n", stdout);
    fflush(stdout);
    free(s3); q4_mj_result_free(&ra); q4_mj_result_free(&rb); llb_minsky_vm_free(&va); llb_minsky_vm_free(&vb); llb_mj_free(&jp3);
  }

  // ---- TASK D: Spill-on-Pop Cache-Miss Recovery Test (Proves D1 is Lossless via LOAD(R[h])!) ----
  {
    const char* canary = "CANARY-EUREKA-7F4B-9471";
    int32_t p_sys[256], p_t1_raw[512], p_t1_wrap[640], p_sum[256], p_q_miss[512], p_q_hdr[128], p_q_ftr[256];
    int n_sys = 0, n_t1_raw = 0, n_t1_wrap = 0, n_sum = 0, n_q_miss = 0, n_q_hdr = 0, n_q_ftr = 0;
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n"
                        "You are a precise systems auditor. Answer strictly from the provided context. "
                        "If a code is not present in the context, reply UNKNOWN.<|im_end|>\n", 1, p_sys, &n_sys, 256);
    // Raw Turn 1 scratchpad log tokens (spilled verbatim into D1 host arena on POP!)
    q4_mj_encode_append(&rt->meta.tok,
                        "Diagnostic log dump (Turn 1):\n"
                        "  module=qsa_indexer_v2 status=VERIFIED\n"
                        "  audit_ticket_code=CANARY-EUREKA-7F4B-9471\n"
                        "  note=All 10 QSA layers bit-exact after warp-ballot compaction.\n",
                        0, p_t1_raw, &n_t1_raw, 512);
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\n", 1, p_t1_wrap, &n_t1_wrap, 640);
    if (n_t1_wrap + n_t1_raw < 640) {
      memcpy(p_t1_wrap + n_t1_wrap, p_t1_raw, (size_t)n_t1_raw * sizeof(int32_t));
      n_t1_wrap += n_t1_raw;
    }
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, p_t1_wrap, &n_t1_wrap, 640);
    // Compact parent summary intentionally OMITS the verbatim canary code!
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\nSummarize Turn 1 audit result.<|im_end|>\n"
                        "<|im_start|>assistant\n<think></think>", 1, p_sum, &n_sum, 256);
    q4_mj_encode_append(&rt->meta.tok, "Turn 1 summary: qsa_indexer_v2 verified bit-exact across 10 QSA layers (raw log spilled to host arena).",
                        0, p_sum, &n_sum, 256);
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, p_sum, &n_sum, 256);

    // Query WITHOUT restored spill tokens
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\n", 1, p_q_miss, &n_q_miss, 512);
    q4_mj_encode_append(&rt->meta.tok,
                        "What is the exact verbatim audit_ticket_code from the Turn 1 diagnostic log? "
                        "Output ONLY the code if present above, or UNKNOWN if not present.",
                        0, p_q_miss, &n_q_miss, 512);
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>assistant\n<think></think>", 1, p_q_miss, &n_q_miss, 512);

    // Query wrapper WITH restored spill tokens injected directly from LOAD(R[5])
    q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\nRestored Turn 1 diagnostic log (loaded from spill handle):\n",
                        1, p_q_hdr, &n_q_hdr, 128);
    q4_mj_encode_append(&rt->meta.tok,
                        "\nWhat is the exact verbatim audit_ticket_code from the restored Turn 1 diagnostic log above? "
                        "Output ONLY the code.",
                        0, p_q_ftr, &n_q_ftr, 256);
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>assistant\n<think></think>", 1, p_q_ftr, &n_q_ftr, 256);

    q4_rt_reset(rt);
    q4_minsky_stack_reset(&st);
    int32_t cur = 0;
    if (q4_prefill_ids(rt, p_sys, n_sys, &cur, NULL) != 0) Q4_RT_FAIL("D_sys");
    // Turn 1: PUSH -> read log with canary -> POP & spill raw tokens to R[5] -> commit summary omitting canary
    if (q4_minsky_frame_push(&st, rt, 101u, 0u, NULL) != LLB_MR_OK) Q4_RT_FAIL("D_push1");
    if (q4_prefill_ids(rt, p_t1_wrap, n_t1_wrap, &cur, NULL) != 0) Q4_RT_FAIL("D_t1");
    int64_t sp_handle = 0;
    if (q4_minsky_frame_pop(&st, rt, p_t1_raw, (size_t)n_t1_raw, 5, &sp_handle, NULL) != LLB_MR_OK) Q4_RT_FAIL("D_pop1");
    if (q4_prefill_ids(rt, p_sum, n_sum, &cur, NULL) != 0) Q4_RT_FAIL("D_sum");

    // Turn 2a: Query WITHOUT LOAD(R[5]) inside a temporary frame so parent stays clean
    if (q4_minsky_frame_push(&st, rt, 102u, 0u, NULL) != LLB_MR_OK) Q4_RT_FAIL("D_push2a");
    if (q4_prefill_ids(rt, p_q_miss, n_q_miss, &cur, NULL) != 0) Q4_RT_FAIL("D_qmiss");
    int32_t miss_ids[32]; int miss_n = 0;
    for (int g = 0; g < 24; g++) {
      if (cur == rt->meta.hp.eos_token_id || cur == rt->meta.hp.pad_token_id) break;
      miss_ids[miss_n++] = cur;
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &cur, 1, 0, 0, &nxt, NULL) != 0) break;
      cur = nxt;
    }
    char* miss_txt = q4_mj_detok_alloc(&rt->meta.tok, miss_ids, miss_n);
    if (q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) Q4_RT_FAIL("D_pop2a");

    // Turn 2b: Query WITH LOAD(R[5]) — push recovery frame, inject restored spilled tokens, query, pop!
    const int32_t* rec_toks = NULL; size_t rec_len = 0;
    int load_ok = (llb_minsky_spill_load_from_reg(&st.vm, 5, &rec_toks, &rec_len, NULL) == LLB_MR_OK &&
                   rec_toks != NULL && rec_len == (size_t)n_t1_raw);
    if (q4_minsky_frame_push(&st, rt, 103u, 0u, NULL) != LLB_MR_OK) Q4_RT_FAIL("D_push2b");
    if (q4_prefill_ids(rt, p_q_hdr, n_q_hdr, &cur, NULL) != 0) Q4_RT_FAIL("D_qhdr");
    if (load_ok && q4_prefill_ids(rt, rec_toks, (int)rec_len, &cur, NULL) != 0) Q4_RT_FAIL("D_rec");
    if (q4_prefill_ids(rt, p_q_ftr, n_q_ftr, &cur, NULL) != 0) Q4_RT_FAIL("D_qftr");
    int32_t hit_ids[32]; int hit_n = 0;
    for (int g = 0; g < 24; g++) {
      if (cur == rt->meta.hp.eos_token_id || cur == rt->meta.hp.pad_token_id) break;
      hit_ids[hit_n++] = cur;
      int32_t nxt = 0;
      if (q4_forward_chunk(rt, &cur, 1, 0, 0, &nxt, NULL) != 0) break;
      cur = nxt;
    }
    char* hit_txt = q4_mj_detok_alloc(&rt->meta.tok, hit_ids, hit_n);
    if (q4_minsky_frame_pop(&st, rt, NULL, 0, -1, NULL, NULL) != LLB_MR_OK) Q4_RT_FAIL("D_pop2b");

    int evicted_before_load = (miss_txt && strstr(miss_txt, canary) == NULL) ? 1 : 0;
    int recovered_after_load = (hit_txt && strstr(hit_txt, canary) != NULL) ? 1 : 0;
    int rec_pass = (load_ok && evicted_before_load && recovered_after_load) ? 1 : 0;
    if (!rec_pass) Q4_RT_FAIL("D_rec_pass");

    printf("MINSKY_REAL_TASK_SPILL_RECOVERY {\"canary\":\"%s\",\"spill_handle\":%" PRId64 ",\"spill_tokens\":%zu,"
           "\"load_ok\":%d,\"evicted_without_load\":%d,\"recovered_with_load\":%d,\"pass\":%d,\"without_load_output\":",
           canary, sp_handle, rec_len, load_ok, evicted_before_load, recovered_after_load, rec_pass);
    q4_json_escape_print(stdout, miss_txt ? miss_txt : "");
    fputs(",\"with_load_output\":", stdout);
    q4_json_escape_print(stdout, hit_txt ? hit_txt : "");
    fputs("}\n", stdout);
    fflush(stdout);
    free(miss_txt); free(hit_txt);
  }

  printf("MINSKY_REAL_TASKS_DONE {\"tier\":\"%s\",\"mode\":\"%s\",\"all_pass\":%d}\n",
         tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host", rt->opts.exact_mode ? "exact" : "fast", all_ok);
  fflush(stdout);
  q4_minsky_stack_free(&st);
#undef Q4_RT_FAIL
  return all_ok ? 0 : 1;
}

// ---- Amendment 1 §5: Long-KV Scaling Sweep (4K -> 16K -> 32K -> 64K -> 128K) ----
// Compares Flat Append-Only (Serial) vs D1 Stack-Frame Folded (Serial) vs Combined D1+D2
// using real tokenized repo corpus text at target_kv (4096, 16384, 32768, 65536, 131072).
static inline double q4_mj_kv_bytes_per_tok(const Q4Runtime* rt) {
  const Q4HParams* hp = &rt->meta.hp;
  int n_qsa = 0;
  for (int il = 0; il < hp->n_layer && il < Q4_MAX_LAYERS; il++) {
    if (!rt->layers[il].is_recr) n_qsa++;
  }
  size_t kv_row_b = (size_t)hp->n_head_kv * (size_t)q4_row_bytes((uint32_t)rt->kv_ty, (uint64_t)hp->head_dim);
  int kpool = hp->idx_kpool > 0 ? hp->idx_kpool : 4;
  double idx_b = (double)hp->idx_head_dim * 4.0 * (1.0 + 1.0 / (double)kpool);
  return (double)n_qsa * (2.0 * (double)kv_row_b + idx_b);
}

typedef struct {
  double wall_ms;
  double pp_ms;
  double decode_ms;
  double late_decode_ms;
  double eff_tps;
  double late_eff_tps;
  double push_pop_total_ms;
  int    out_tokens;
  int    free_tokens;
  int    forced_tokens;
  int    late_out_tokens;
  int    gpu_calls;
  int    peak_kv;
  int    final_kv;
  double peak_kv_vram_mib;
  int    valid_turns;
  int    total_turns;
  char   sample_finding[256];
} Q4KvSweepMetrics;

static inline int q4_minsky_run_kv_arm(Q4Runtime* rt, Q4MinskyStack* st, int folded_d1, int batched_d2,
                                       const LlbMinskyJump* turn_prog, const int32_t* corpus,
                                       int prefix_n, int n_turns, int scratch_n, int commit_cap,
                                       Q4KvSweepMetrics* m) {
  memset(m, 0, sizeof(*m));
  m->total_turns = n_turns;
  if (folded_d1) q4_minsky_stack_reset(st);
  LlbMinskyVM fvm; llb_minsky_vm_init(&fvm);
  LlbMinskyVM* vm = folded_d1 ? &st->vm : &fvm;
  llb_minsky_set(vm, 0, n_turns);
  llb_minsky_set(vm, 1, 0);

  int late_start = n_turns / 2;
  int corpus_pos = 0;

  // Build real Qwen4 chat system prefix (exact prefix_n tokens) + reusable turn wrapper
  int32_t* pref_buf = (int32_t*)malloc((size_t)prefix_n * sizeof(int32_t));
  int32_t* turn_buf = (int32_t*)malloc((size_t)scratch_n * sizeof(int32_t));
  if (!pref_buf || !turn_buf) { free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1; }
  {
    int pn = 0;
    q4_mj_encode_append(&rt->meta.tok,
                        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n",
                        1, pref_buf, &pn, prefix_n);
    q4_mj_encode_append(&rt->meta.tok,
                        "You are a systems analyst. After each repository excerpt below, output valid JSON "
                        "containing one concrete 18-30 word technical summary naming real symbols, metrics, or "
                        "invariants from the excerpt. Never output placeholders.",
                        0, pref_buf, &pn, prefix_n);
    q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>user\nBackground context:\n", 1, pref_buf, &pn, prefix_n);
    int32_t ptail[16]; int ptn = 0;
    q4_mj_encode_append(&rt->meta.tok, "\n<|im_end|>\n", 1, ptail, &ptn, 16);
    int pbody = prefix_n - pn - ptn;
    if (pbody > 0) {
      memcpy(pref_buf + pn, corpus + corpus_pos, (size_t)pbody * sizeof(int32_t));
      corpus_pos += pbody;
      memcpy(pref_buf + pn + pbody, ptail, (size_t)ptn * sizeof(int32_t));
    }
  }
  int32_t thdr[32], tftr[96], flat_end[16];
  int thn = 0, tfn = 0, fen = 0;
  q4_mj_encode_append(&rt->meta.tok, "<|im_start|>user\nExcerpt:\n", 1, thdr, &thn, 32);
  q4_mj_encode_append(&rt->meta.tok,
                      "\nSummarize one concrete technical fact or invariant from the excerpt above in 18-30 words (no placeholders).",
                      0, tftr, &tfn, 96);
  q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n<|im_start|>assistant\n<think></think>", 1, tftr, &tfn, 96);
  q4_mj_encode_append(&rt->meta.tok, "<|im_end|>\n", 1, flat_end, &fen, 16);
  int tbody = scratch_n - thn - tfn;
  if (tbody <= 0) { free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1; }

  q4_rt_reset(rt);
  double t_all0 = q4_now_ms();
  int32_t cur = 0;
  double tp0 = q4_now_ms();
  if (q4_prefill_ids(rt, pref_buf, prefix_n, &cur, NULL) != 0) {
    free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1;
  }
  m->pp_ms += q4_now_ms() - tp0;
  if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;

  for (int t = 0; t < n_turns; t++) {
    (void)llb_minsky_decjz_branch(vm, 0);
    (void)llb_minsky_inc(vm, 1);
    llb_minsky_set(vm, 12, 1); // 1 structured finding per turn
    llb_minsky_set(vm, 13, 0);
    llb_minsky_set(vm, 14, 0);
    llb_minsky_set(vm, 15, 0);

    if (folded_d1) {
      double pms = 0.0;
      if (q4_minsky_frame_push(st, rt, (uint32_t)(t + 1), 0u, &pms) != LLB_MR_OK) {
        free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1;
      }
      m->push_pop_total_ms += pms;
    }

    memcpy(turn_buf, thdr, (size_t)thn * sizeof(int32_t));
    memcpy(turn_buf + thn, corpus + corpus_pos, (size_t)tbody * sizeof(int32_t));
    memcpy(turn_buf + thn + tbody, tftr, (size_t)tfn * sizeof(int32_t));
    corpus_pos += tbody;

    double t_pp0 = q4_now_ms();
    if (q4_prefill_ids(rt, turn_buf, scratch_n, &cur, NULL) != 0) {
      free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1;
    }
    m->pp_ms += q4_now_ms() - t_pp0;

    Q4MjRunResult rj;
    q4_mj_result_init(&rj, 256, 0, 0);
    int rc = batched_d2 ? q4_mj_run_batched(rt, turn_prog, vm, !folded_d1, cur, 1, 0, &rj)
                        : q4_mj_run_serial(rt, turn_prog, vm, cur, 1, 0, &rj);
    if (rc != LLB_MJ_OK) {
      q4_mj_result_free(&rj); free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1;
    }
    m->decode_ms     += rj.wall_ms;
    m->out_tokens    += rj.n_tokens;
    m->free_tokens   += rj.n_free_tokens;
    m->forced_tokens += rj.n_forced_tokens;
    m->gpu_calls     += rj.gpu_calls;
    if (t >= late_start) {
      m->late_decode_ms  += rj.wall_ms;
      m->late_out_tokens += rj.n_tokens;
    }
    if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;

    char* ret_txt = q4_mj_detok_alloc(&rt->meta.tok, rj.out_tokens, rj.n_tokens);
    if (q4_mj_validate_items_json(ret_txt, "findings", "count", 1, 1, t + 1)) m->valid_turns++;
    if (t == 0 && ret_txt) snprintf(m->sample_finding, sizeof(m->sample_finding), "%s", ret_txt);

    if (folded_d1) {
      double pop_ms = 0.0;
      int64_t handle = 0;
      if (q4_minsky_frame_pop(st, rt, turn_buf, (size_t)scratch_n, 2, &handle, &pop_ms) != LLB_MR_OK) {
        free(ret_txt); q4_mj_result_free(&rj); free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1;
      }
      m->push_pop_total_ms += pop_ms;

      // Extract the ACTUAL generated finding summary from parsed JSON (never truncated JSON boilerplate!)
      const char* real_sum = "verified";
      const char* je = NULL;
      jv* jroot = json_parse(ret_txt ? ret_txt : "", &je);
      const jv* jarr = (jroot && jroot->type == J_OBJ) ? json_get(jroot, "findings") : NULL;
      if (jarr && jarr->type == J_ARR && jarr->n > 0 && jarr->items[0]->type == J_OBJ) {
        const jv* js = json_get(jarr->items[0], "summary");
        if (js && js->type == J_STR && js->str && js->str[0] != '\0') real_sum = js->str;
      }
      char cbuf[320];
      snprintf(cbuf, sizeof(cbuf), "\n[t=%d h=%" PRId64 "] %.180s", t + 1, handle, real_sum);
      json_free(jroot);
      int32_t cids[64];
      int cn = q4_tok_encode(&rt->meta.tok, cbuf, 0, cids, 64);
      if (cn > 64) cn = 64;
      if (cn > commit_cap) cn = commit_cap;
      if (cn > 0) {
        double tc0 = q4_now_ms();
        if (q4_prefill_ids(rt, cids, cn, &cur, NULL) != 0) {
          free(ret_txt); q4_mj_result_free(&rj); free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1;
        }
        m->pp_ms += q4_now_ms() - tc0;
      }
    } else if (fen > 0) {
      double te0 = q4_now_ms();
      if (q4_prefill_ids(rt, flat_end, fen, &cur, NULL) != 0) {
        free(ret_txt); q4_mj_result_free(&rj); free(pref_buf); free(turn_buf); llb_minsky_vm_free(&fvm); return -1;
      }
      m->pp_ms += q4_now_ms() - te0;
    }
    if (rt->pos > m->peak_kv) m->peak_kv = rt->pos;
    free(ret_txt);
    q4_mj_result_free(&rj);
  }

  m->wall_ms          = q4_now_ms() - t_all0;
  m->final_kv         = rt->pos;
  m->eff_tps          = (m->decode_ms > 1e-6) ? (m->out_tokens * 1000.0 / m->decode_ms) : 0.0;
  m->late_eff_tps     = (m->late_decode_ms > 1e-6) ? (m->late_out_tokens * 1000.0 / m->late_decode_ms) : 0.0;
  double kv_mib       = (double)m->peak_kv * q4_mj_kv_bytes_per_tok(rt) / 1048576.0;
  double snap_mib     = (folded_d1 && st->tier == Q4_MINSKY_TIER_VRAM)
                        ? ((double)st->max_depth * (double)st->bytes_per_frame / 1048576.0) : 0.0;
  m->peak_kv_vram_mib = kv_mib + snap_mib;
  free(pref_buf);
  free(turn_buf);
  llb_minsky_vm_free(&fvm);
  return 0;
}

static inline int q4_minsky_run_kv_sweep(Q4Runtime* rt, Q4MinskyTier tier, int n_rounds,
                                         int target_kv, const char* repo_root) {
  if (n_rounds < 1) n_rounds = 3;
  if (n_rounds > 16) n_rounds = 16;
  if (target_kv <= 0) target_kv = 16384;

  // Choose realistic turn count & per-turn scratchpad so Flat grows to ~target_kv while
  // D1/Combined stays cleanly bounded around ~2K..4.8K active KV!
  int prefix_n = 512, n_turns = 8, scratch_n = 1856, commit_cap = 32, slot_budget = 40;
  if (target_kv <= 4096) {
    n_turns = 4; scratch_n = 768; commit_cap = 32; slot_budget = 40;
  } else if (target_kv <= 16384) {
    n_turns = 8; scratch_n = 1856; commit_cap = 32; slot_budget = 40;
  } else if (target_kv <= 32768) {
    n_turns = 16; scratch_n = 1888; commit_cap = 32; slot_budget = 40;
  } else if (target_kv <= 65536) {
    n_turns = 32; scratch_n = 1920; commit_cap = 32; slot_budget = 40;
  } else {
    // 128K: 48 turns * 2560 scratchpad + ~78 return -> ~127,100 flat tokens vs ~4,300 folded (~29x KV reduction!)
    n_turns = 48; scratch_n = 2560; commit_cap = 24; slot_budget = 40;
  }

  int est_flat_kv = prefix_n + n_turns * (scratch_n + slot_budget + 56);
  if (rt->opts.ctx_cap < est_flat_kv) {
    fprintf(stderr, "minsky-kv-sweep: ERROR --ctx %d < est_flat_kv %d for target_kv=%d\n",
            rt->opts.ctx_cap, est_flat_kv, target_kv);
    return 1;
  }

  int corpus_need = prefix_n + n_turns * scratch_n + 256;
  int32_t* corpus = (int32_t*)malloc((size_t)corpus_need * sizeof(int32_t));
  if (!corpus || q4_mj_build_real_corpus(rt, repo_root, corpus, corpus_need) != 0) {
    fprintf(stderr, "minsky-kv-sweep: failed loading %d real corpus tokens\n", corpus_need);
    free(corpus);
    return 1;
  }

  LlbMinskyJump turn_prog;
  if (q4_mj_build_turn_return_prog(&turn_prog, &rt->meta.tok, 1, 0, 12, 13, 14, 15, slot_budget, 4) != LLB_MJ_OK) {
    free(corpus);
    return 1;
  }

  Q4MinskyStack st;
  // Depth-1 stack: exact 1 frame allocated (64.25 MiB VRAM or 0 MiB HOST)
  if (q4_minsky_stack_init(&st, rt, 1, tier) != LLB_MR_OK) {
    fprintf(stderr, "minsky-kv-sweep: stack_init failed\n");
    llb_mj_free(&turn_prog); free(corpus);
    return 1;
  }

  size_t fv_free = 0, fv_tot = 0;
  cuMemGetInfo(&fv_free, &fv_tot);

  double flat_wall[16], d1_wall[16], comb_wall[16];
  double flat_ltps[16], d1_ltps[16], comb_ltps[16];
  double d1_wspd[16], comb_wspd[16], comb_cred[16];
  Q4KvSweepMetrics last_f = {0}, last_d = {0}, last_c = {0};
  int all_valid = 1;

  for (int r = 0; r <= n_rounds; r++) {
    int rev = (r >= 2 && (r % 2 == 0));
    Q4KvSweepMetrics mf, md, mc;
    int rc = 0;
    if (!rev) {
      rc |= q4_minsky_run_kv_arm(rt, &st, 0, 0, &turn_prog, corpus, prefix_n, n_turns, scratch_n, commit_cap, &mf);
      rc |= q4_minsky_run_kv_arm(rt, &st, 1, 0, &turn_prog, corpus, prefix_n, n_turns, scratch_n, commit_cap, &md);
      rc |= q4_minsky_run_kv_arm(rt, &st, 1, 1, &turn_prog, corpus, prefix_n, n_turns, scratch_n, commit_cap, &mc);
    } else {
      rc |= q4_minsky_run_kv_arm(rt, &st, 1, 1, &turn_prog, corpus, prefix_n, n_turns, scratch_n, commit_cap, &mc);
      rc |= q4_minsky_run_kv_arm(rt, &st, 1, 0, &turn_prog, corpus, prefix_n, n_turns, scratch_n, commit_cap, &md);
      rc |= q4_minsky_run_kv_arm(rt, &st, 0, 0, &turn_prog, corpus, prefix_n, n_turns, scratch_n, commit_cap, &mf);
    }
    if (rc != 0) {
      fprintf(stderr, "minsky-kv-sweep: ERROR round %d failed\n", r);
      all_valid = 0;
      break;
    }

    double spd_d1   = (md.wall_ms > 1e-6) ? ((mf.wall_ms / md.wall_ms - 1.0) * 100.0) : 0.0;
    double spd_comb = (mc.wall_ms > 1e-6) ? ((mf.wall_ms / mc.wall_ms - 1.0) * 100.0) : 0.0;
    double cred     = (mf.gpu_calls > 0)  ? ((double)(mf.gpu_calls - mc.gpu_calls) * 100.0 / (double)mf.gpu_calls) : 0.0;

    if (r == 0) {
      fprintf(stderr, "minsky-kv-sweep [target=%d warmup]: flat=%.1fms (kv=%d late=%.1f tps) | d1=%.1fms (kv=%d late=%.1f tps) | comb=%.1fms (kv=%d late=%.1f tps, +%.1f%% wall)\n",
              target_kv, mf.wall_ms, mf.peak_kv, mf.late_eff_tps,
              md.wall_ms, md.peak_kv, md.late_eff_tps,
              mc.wall_ms, mc.peak_kv, mc.late_eff_tps, spd_comb);
      fflush(stderr);
      continue;
    }

    int idx = r - 1;
    flat_wall[idx] = mf.wall_ms; d1_wall[idx] = md.wall_ms; comb_wall[idx] = mc.wall_ms;
    flat_ltps[idx] = mf.late_eff_tps; d1_ltps[idx] = md.late_eff_tps; comb_ltps[idx] = mc.late_eff_tps;
    d1_wspd[idx] = spd_d1; comb_wspd[idx] = spd_comb; comb_cred[idx] = cred;
    last_f = mf; last_d = md; last_c = mc;
    if (mf.valid_turns != n_turns || md.valid_turns != n_turns || mc.valid_turns != n_turns) all_valid = 0;

    printf("MINSKY_KV_SWEEP_ROUND {\"target_kv\":%d,\"round\":%d,\"order\":\"%s\",\"kv_ty\":\"%s\",\"tier\":\"%s\","
           "\"flat\":{\"wall_ms\":%.3f,\"pp_ms\":%.3f,\"decode_ms\":%.3f,\"eff_tps\":%.3f,\"late_eff_tps\":%.3f,"
           "\"peak_kv\":%d,\"peak_kv_vram_mib\":%.2f,\"gpu_calls\":%d,\"valid_turns\":%d},"
           "\"d1_folded\":{\"wall_ms\":%.3f,\"pp_ms\":%.3f,\"decode_ms\":%.3f,\"eff_tps\":%.3f,\"late_eff_tps\":%.3f,"
           "\"peak_kv\":%d,\"peak_kv_vram_mib\":%.2f,\"push_pop_ms\":%.3f,\"gpu_calls\":%d,\"valid_turns\":%d},"
           "\"combined\":{\"wall_ms\":%.3f,\"pp_ms\":%.3f,\"decode_ms\":%.3f,\"eff_tps\":%.3f,\"late_eff_tps\":%.3f,"
           "\"peak_kv\":%d,\"peak_kv_vram_mib\":%.2f,\"push_pop_ms\":%.3f,\"gpu_calls\":%d,\"valid_turns\":%d},"
           "\"paired\":{\"d1_wall_speedup_pct\":%.3f,\"combined_wall_speedup_pct\":%.3f,"
           "\"gpu_call_reduction_pct\":%.3f,\"peak_kv_reduction_x\":%.4f}}\n",
           target_kv, r, rev ? "CBA" : "ABC", rt->opts.kv_q8 ? "q8_0" : "f16",
           tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
           mf.wall_ms, mf.pp_ms, mf.decode_ms, mf.eff_tps, mf.late_eff_tps, mf.peak_kv, mf.peak_kv_vram_mib, mf.gpu_calls, mf.valid_turns,
           md.wall_ms, md.pp_ms, md.decode_ms, md.eff_tps, md.late_eff_tps, md.peak_kv, md.peak_kv_vram_mib, md.push_pop_total_ms, md.gpu_calls, md.valid_turns,
           mc.wall_ms, mc.pp_ms, mc.decode_ms, mc.eff_tps, mc.late_eff_tps, mc.peak_kv, mc.peak_kv_vram_mib, mc.push_pop_total_ms, mc.gpu_calls, mc.valid_turns,
           spd_d1, spd_comb, cred, mc.peak_kv ? ((double)mf.peak_kv / (double)mc.peak_kv) : 0.0);
    fflush(stdout);
  }

  int kpool_v = rt->meta.hp.idx_kpool > 0 ? rt->meta.hp.idx_kpool : 4;
  double idx_scores_mib = (double)rt->m_max * (double)(rt->opts.ctx_cap / kpool_v + 1) * 4.0 / 1048576.0;
  double snap_mib = (tier == Q4_MINSKY_TIER_VRAM) ? ((double)st.bytes_per_frame / 1048576.0) : 0.0;
  double bpt = q4_mj_kv_bytes_per_tok(rt);
  printf("MINSKY_KV_SWEEP_SUMMARY {\"target_kv\":%d,\"ctx_cap\":%d,\"kv_ty\":\"%s\",\"tier\":\"%s\","
         "\"n_resident_layers\":%d,\"n_overflow_layers\":%d,\"m_max\":%d,"
         "\"n_turns\":%d,\"scratch_n\":%d,\"rounds\":%d,\"free_vram_mib\":%.1f,\"total_vram_mib\":%.1f,"
         "\"kv_bytes_per_tok\":%.1f,\"d_idx_scores_mib\":%.2f,\"snapshot_frame_mib\":%.2f,"
         "\"flat_peak_kv\":%d,\"d1_peak_kv\":%d,\"combined_peak_kv\":%d,\"peak_kv_reduction_x\":%.4f,"
         "\"flat_kv_vram_mib\":%.2f,\"d1_active_kv_mib\":%.2f,\"d1_kv_vram_mib\":%.2f,\"combined_kv_vram_mib\":%.2f,"
         "\"flat_wall_ms_med\":%.3f,\"d1_wall_ms_med\":%.3f,\"combined_wall_ms_med\":%.3f,"
         "\"d1_wall_speedup_pct_med\":%.3f,\"combined_wall_speedup_pct_med\":%.3f,"
         "\"flat_late_tps_med\":%.3f,\"d1_late_tps_med\":%.3f,\"combined_late_tps_med\":%.3f,"
          "\"flat_gpu_calls\":%d,\"combined_gpu_calls\":%d,\"gpu_call_reduction_pct_med\":%.3f,"
          "\"combined_out_tokens\":%d,\"combined_free_tokens\":%d,\"combined_forced_tokens\":%d,"
          "\"all_valid\":%d,\"sample_turn0\":",
          target_kv, rt->opts.ctx_cap, rt->opts.kv_q8 ? "q8_0" : "f16",
          tier == Q4_MINSKY_TIER_VRAM ? "vram" : "host",
          rt->n_resident_layers, rt->n_overflow_layers, rt->m_max,
          n_turns, scratch_n, n_rounds, fv_free / 1048576.0, fv_tot / 1048576.0,
          bpt, idx_scores_mib, snap_mib,
          last_f.peak_kv, last_d.peak_kv, last_c.peak_kv,
          last_c.peak_kv ? ((double)last_f.peak_kv / (double)last_c.peak_kv) : 0.0,
          last_f.peak_kv_vram_mib, (double)last_d.peak_kv * bpt / 1048576.0,
          last_d.peak_kv_vram_mib, last_c.peak_kv_vram_mib,
          q4_minsky_median(flat_wall, n_rounds), q4_minsky_median(d1_wall, n_rounds), q4_minsky_median(comb_wall, n_rounds),
          q4_minsky_median(d1_wspd, n_rounds), q4_minsky_median(comb_wspd, n_rounds),
          q4_minsky_median(flat_ltps, n_rounds), q4_minsky_median(d1_ltps, n_rounds), q4_minsky_median(comb_ltps, n_rounds),
          last_f.gpu_calls, last_c.gpu_calls, q4_minsky_median(comb_cred, n_rounds),
          last_c.out_tokens, last_c.free_tokens, last_c.forced_tokens, all_valid);
  q4_json_escape_print(stdout, last_c.sample_finding);
  fputs("}\n", stdout);
  fflush(stdout);

  q4_minsky_stack_free(&st);
  llb_mj_free(&turn_prog);
  free(corpus);
  return all_valid ? 0 : 1;
}

#endif // LLB_QWEN4_H

#ifdef __cplusplus
}
#endif

#endif // LLB_MINSKY_JUMP_H
