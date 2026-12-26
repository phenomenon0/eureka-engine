// tests/test_minsky_jump.c — Standalone CPU unit & sanitizer tests for host/llb_minsky_jump.h
// Must compile with ZERO CUDA headers under:
//   clang -O2 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//   gcc   -O2 -std=c11 -Wall -Wextra -Werror
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_minsky_jump.h"

// Strict RFC-8259 JSON validator for standalone single-file C11 unit testing
static void mj_skip_ws(const char** p) {
  while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++;
}
static int mj_parse_val(const char** p, int depth);
static int mj_parse_str(const char** p) {
  if (**p != '"') return 0;
  (*p)++;
  while (**p && **p != '"') {
    unsigned char c = (unsigned char)**p;
    if (c < 0x20u) return 0;
    if (c == '\\') {
      (*p)++;
      char e = **p;
      if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' && e != 'n' && e != 'r' && e != 't') return 0;
    }
    (*p)++;
  }
  if (**p != '"') return 0;
  (*p)++;
  return 1;
}
static int mj_parse_num(const char** p) {
  if (**p == '-') (*p)++;
  if (**p < '0' || **p > '9') return 0;
  while (**p >= '0' && **p <= '9') (*p)++;
  return 1;
}
static int mj_parse_val(const char** p, int depth) {
  if (depth > 32) return 0;
  mj_skip_ws(p);
  if (**p == '"') return mj_parse_str(p);
  if (**p == '-' || (**p >= '0' && **p <= '9')) return mj_parse_num(p);
  if (**p == '[') {
    (*p)++;
    mj_skip_ws(p);
    if (**p == ']') { (*p)++; return 1; }
    for (;;) {
      if (!mj_parse_val(p, depth + 1)) return 0;
      mj_skip_ws(p);
      if (**p == ']') { (*p)++; return 1; }
      if (**p != ',') return 0;
      (*p)++;
    }
  }
  if (**p == '{') {
    (*p)++;
    mj_skip_ws(p);
    if (**p == '}') { (*p)++; return 1; }
    for (;;) {
      mj_skip_ws(p);
      if (!mj_parse_str(p)) return 0;
      mj_skip_ws(p);
      if (**p != ':') return 0;
      (*p)++;
      if (!mj_parse_val(p, depth + 1)) return 0;
      mj_skip_ws(p);
      if (**p == '}') { (*p)++; return 1; }
      if (**p != ',') return 0;
      (*p)++;
    }
  }
  if (strncmp(*p, "true", 4) == 0)  { *p += 4; return 1; }
  if (strncmp(*p, "false", 5) == 0) { *p += 5; return 1; }
  if (strncmp(*p, "null", 4) == 0)  { *p += 4; return 1; }
  return 0;
}
static int mj_json_is_valid(const char* s) {
  if (!s) return 0;
  const char* p = s;
  if (!mj_parse_val(&p, 0)) return 0;
  mj_skip_ws(&p);
  return *p == '\0';
}

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
  g_checks++;                                                                   \
  if (!(cond)) {                                                                \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
    g_fails++;                                                                  \
  }                                                                             \
} while (0)

// Simple deterministic byte-level tokenizer (token ID = byte value 1..255) that also records call counts
// so tests can prove UTF-8 coalescing invokes enc_fn ONCE across adjacent LITERAL + EMIT_INT spans!
typedef struct {
  int  encode_calls;
  char last_text[1024];
} ByteTokCtx;

static int byte_encode(void* ctx, const char* text, int32_t* out_ids, int out_cap) {
  ByteTokCtx* bc = (ByteTokCtx*)ctx;
  if (!text) return -1;
  size_t n = strlen(text);
  if (bc) {
    bc->encode_calls++;
    size_t cpy = n < sizeof(bc->last_text) - 1u ? n : sizeof(bc->last_text) - 1u;
    memcpy(bc->last_text, text, cpy);
    bc->last_text[cpy] = '\0';
  }
  int copy_n = ((int)n < out_cap) ? (int)n : out_cap;
  for (int i = 0; i < copy_n; i++) out_ids[i] = (int32_t)(unsigned char)text[i];
  return (int)n;
}

static void byte_detok(const int32_t* ids, int n, char* out, size_t cap) {
  size_t w = 0;
  for (int i = 0; i < n && w + 1u < cap; i++) {
    if (ids[i] > 0 && ids[i] < 256) out[w++] = (char)ids[i];
  }
  out[w] = '\0';
}

static void test_lifecycle_and_null_guards(void) {
  LlbMinskyJump prog;
  llb_mj_init(&prog);
  CHECK(prog.n_nodes == 0);
  CHECK(prog.max_cpu_steps == LLB_MJ_DEFAULT_MAX_CPU_STEPS);

  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  LlbMjExec ex;
  llb_mj_exec_init(&ex, 0);
  int32_t buf[16];
  int n = -1;

  CHECK(llb_mj_collect_forced(NULL, &vm, &ex, byte_encode, NULL, buf, 16, &n) == LLB_MJ_ERR_ARG);
  CHECK(llb_mj_collect_forced(&prog, NULL, &ex, byte_encode, NULL, buf, 16, &n) == LLB_MJ_ERR_ARG);
  CHECK(llb_mj_collect_forced(&prog, &vm, NULL, byte_encode, NULL, buf, 16, &n) == LLB_MJ_ERR_ARG);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, buf, 16, NULL) == LLB_MJ_ERR_ARG);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, NULL, 16, &n) == LLB_MJ_ERR_ARG);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, buf, -1, &n) == LLB_MJ_ERR_ARG);
  // Empty program -> BAD_PC
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, buf, 16, &n) == LLB_MJ_ERR_BAD_PC);

  // Invalid registers & patch bounds
  CHECK(llb_mj_add_inc(&prog, -1, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_add_inc(&prog, 32, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_add_decjz(&prog, 32, 0, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_add_emit_int(&prog, -2, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_add_set_imm(&prog, 99, 5, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_add_add(&prog, 0, 32, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_add_sub(&prog, -1, 0, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_add_gen_until(&prog, -1, NULL, 32, 0, 0, 0, 0, 0) == LLB_MJ_ERR_REG);
  CHECK(llb_mj_patch_next(&prog, 0, 1) == LLB_MJ_ERR_BAD_PC);
  CHECK(llb_mj_patch_next_z(&prog, -1, 1) == LLB_MJ_ERR_BAD_PC);

  llb_mj_free(&prog);
  llb_mj_free(&prog); // double-free safe
  llb_minsky_vm_free(&vm);
}

static void test_coalesced_utf8_and_mixed_literals(void) {
  LlbMinskyJump prog;
  llb_mj_init(&prog);
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  llb_minsky_set(&vm, 0, 42);
  llb_minsky_set(&vm, 1, -7);

  // Adjacent UTF-8 LITERAL + EMIT_INT + LITERAL + EMIT_INT + LITERAL should coalesce into ONE enc_fn call!
  int32_t n0 = llb_mj_add_literal_str(&prog, byte_encode, NULL, "{\"a\":", -1);
  int32_t n1 = llb_mj_add_emit_int(&prog, 0, -1);
  int32_t n2 = llb_mj_add_literal_str(&prog, byte_encode, NULL, ",\"b\":", -1);
  int32_t n3 = llb_mj_add_emit_int(&prog, 1, -1);
  int32_t n4 = llb_mj_add_literal_str(&prog, byte_encode, NULL, "}", -1);
  int32_t n5 = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, n0, n1);
  llb_mj_patch_next(&prog, n1, n2);
  llb_mj_patch_next(&prog, n2, n3);
  llb_mj_patch_next(&prog, n3, n4);
  llb_mj_patch_next(&prog, n4, n5);

  ByteTokCtx bc;
  memset(&bc, 0, sizeof(bc));
  LlbMjExec ex;
  llb_mj_exec_init(&ex, 0);
  int32_t out_ids[128];
  int n_out = 0;
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, &bc, out_ids, 128, &n_out) == LLB_MJ_OK);
  CHECK(ex.halted == 1);
  CHECK(bc.encode_calls == 1); // Coalesced into ONE single encode call (zero boundary fragmentation!)
  CHECK(strcmp(bc.last_text, "{\"a\":42,\"b\":-7}") == 0);
  char txt[128];
  byte_detok(out_ids, n_out, txt, sizeof(txt));
  CHECK(strcmp(txt, "{\"a\":42,\"b\":-7}") == 0);

  // Mixed raw-ID literal + UTF-8 literal
  llb_mj_free(&prog);
  llb_mj_init(&prog);
  int32_t raw_toks[2] = { '[', ' ' };
  int32_t m0 = llb_mj_add_literal_str(&prog, byte_encode, NULL, "pre:", -1);
  int32_t m1 = llb_mj_add_literal_ids(&prog, raw_toks, 2, -1);
  int32_t m2 = llb_mj_add_literal_str(&prog, byte_encode, NULL, "post]", -1);
  int32_t m3 = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, m0, m1);
  llb_mj_patch_next(&prog, m1, m2);
  llb_mj_patch_next(&prog, m2, m3);

  llb_mj_exec_init(&ex, 0);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, &bc, out_ids, 128, &n_out) == LLB_MJ_OK);
  byte_detok(out_ids, n_out, txt, sizeof(txt));
  CHECK(strcmp(txt, "pre:[ post]") == 0);

  llb_mj_free(&prog);
  llb_minsky_vm_free(&vm);
}

static void run_n_item_json_test(int N) {
  LlbMinskyJump prog;
  llb_mj_init(&prog);
  // {"items":[{"id":1,"status":"ok","summary":"<free>"},...],"count":N}
  int32_t n_hdr = llb_mj_add_literal_str(&prog, byte_encode, NULL, "{\"items\":[", -1);
  int32_t n_dec = llb_mj_add_decjz(&prog, 0, -1, -1);
  int32_t n_iid = llb_mj_add_inc(&prog, 1, -1);
  int32_t n_ict = llb_mj_add_inc(&prog, 3, -1);
  int32_t n_sb  = llb_mj_add_set_imm(&prog, 2, 16, -1);
  int32_t n_p1  = llb_mj_add_literal_str(&prog, byte_encode, NULL, "{\"id\":", -1);
  int32_t n_eid = llb_mj_add_emit_int(&prog, 1, -1);
  int32_t n_p2  = llb_mj_add_literal_str(&prog, byte_encode, NULL, ",\"status\":\"ok\",\"summary\":\"", -1);
  int32_t n_gen = llb_mj_add_gen_until(&prog, (int32_t)'"', "\"", 2, 1, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n_p3  = llb_mj_add_literal_str(&prog, byte_encode, NULL, "\"}", -1);
  int32_t n_mor = llb_mj_add_decjz(&prog, 0, -1, -1);
  int32_t n_com = llb_mj_add_literal_str(&prog, byte_encode, NULL, ",", -1);
  int32_t n_f1  = llb_mj_add_literal_str(&prog, byte_encode, NULL, "],\"count\":", -1);
  int32_t n_ect = llb_mj_add_emit_int(&prog, 3, -1);
  int32_t n_f2  = llb_mj_add_literal_str(&prog, byte_encode, NULL, "}", -1);
  int32_t n_hlt = llb_mj_add_halt(&prog);

  llb_mj_patch_next(&prog, n_hdr, n_dec);
  llb_mj_patch_next(&prog, n_dec, n_iid);
  llb_mj_patch_next_z(&prog, n_dec, n_f1);
  llb_mj_patch_next(&prog, n_iid, n_ict);
  llb_mj_patch_next(&prog, n_ict, n_sb);
  llb_mj_patch_next(&prog, n_sb, n_p1);
  llb_mj_patch_next(&prog, n_p1, n_eid);
  llb_mj_patch_next(&prog, n_eid, n_p2);
  llb_mj_patch_next(&prog, n_p2, n_gen);
  llb_mj_patch_next(&prog, n_gen, n_p3);
  llb_mj_patch_next_z(&prog, n_gen, n_p3);
  llb_mj_patch_next(&prog, n_p3, n_mor);
  llb_mj_patch_next(&prog, n_mor, n_com);
  llb_mj_patch_next_z(&prog, n_mor, n_f1);
  llb_mj_patch_next(&prog, n_com, n_iid);
  llb_mj_patch_next(&prog, n_f1, n_ect);
  llb_mj_patch_next(&prog, n_ect, n_f2);
  llb_mj_patch_next(&prog, n_f2, n_hlt);

  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  llb_minsky_set(&vm, 0, N);
  LlbMjExec ex;
  llb_mj_exec_init(&ex, 0);

  int32_t all_ids[8192];
  int total_n = 0;
  int32_t jbuf[512];
  int jn = 0;

  while (!ex.halted) {
    CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, jbuf, 512, &jn) == LLB_MJ_OK);
    CHECK(total_n + jn < 8192);
    memcpy(all_ids + total_n, jbuf, (size_t)jn * sizeof(int32_t));
    total_n += jn;
    if (ex.halted) break;

    // Simulate LLM emitting "item_ok" then natural stop '"'
    const char* sim = "item_ok\"";
    const LlbMjNode* nd = &prog.nodes[ex.pc];
    for (size_t k = 0; sim[k] && ex.in_gen; k++) {
      int exh = 0;
      CHECK(llb_mj_gen_is_exhausted(&prog, &vm, &ex, &exh) == LLB_MJ_OK);
      if (exh) break;
      char piece[2] = { sim[k], '\0' };
      LlbMjTokAction act = llb_mj_gen_classify_tok(nd, ex.gen_slot_tokens, (int32_t)(unsigned char)sim[k], -1, -1, piece);
      if (act == MJ_TOK_STOP) {
        llb_mj_gen_finish_stop(&prog, &ex);
        break;
      }
      CHECK(act == MJ_TOK_ACCEPT);
      CHECK(llb_mj_gen_consume_budget(&prog, &vm, &ex) == LLB_MJ_OK);
      all_ids[total_n++] = (int32_t)(unsigned char)sim[k];
      llb_mj_gen_record_emit(&ex, 0);
    }
    // Exact DECJZ budget accounting check: 16 - 7 emitted chars = 9 remaining!
    CHECK(vm.R[2] == 9);
  }

  CHECK(vm.R[0] == 0);
  CHECK(vm.R[1] == N);
  CHECK(vm.R[3] == N);
  CHECK(ex.natural_stops == (uint64_t)N);
  CHECK(ex.budget_wrapups == 0u);

  char json_str[8192];
  byte_detok(all_ids, total_n, json_str, sizeof(json_str));
  CHECK(mj_json_is_valid(json_str));
  char expect_tail[64];
  snprintf(expect_tail, sizeof(expect_tail), "],\"count\":%d}", N);
  CHECK(strstr(json_str, expect_tail) != NULL);
  for (int i = 1; i <= N; i++) {
    char needle[64];
    snprintf(needle, sizeof(needle), "{\"id\":%d,\"status\":\"ok\",\"summary\":\"item_ok\"}", i);
    CHECK(strstr(json_str, needle) != NULL);
  }
  if (N == 0) CHECK(strcmp(json_str, "{\"items\":[],\"count\":0}") == 0);
  llb_mj_free(&prog);
  llb_minsky_vm_free(&vm);
}

static void test_nested_depth_tracking(void) {
  // Build balanced nested JSON arrays `[[[[0]]]]` driven strictly by INC/DECJZ on R[0], R[1]!
  const int depths[4] = { 0, 1, 4, 8 };
  for (int di = 0; di < 4; di++) {
    int D = depths[di];
    LlbMinskyJump prog;
    llb_mj_init(&prog);
    // R[0]=open_rem, R[1]=close_depth
    int32_t n_d1  = llb_mj_add_decjz(&prog, 0, -1, -1);
    int32_t n_op  = llb_mj_add_literal_str(&prog, byte_encode, NULL, "[", -1);
    int32_t n_ic  = llb_mj_add_inc(&prog, 1, -1);
    int32_t n_val = llb_mj_add_emit_int(&prog, 1, -1); // emits depth D at core!
    int32_t n_d2  = llb_mj_add_decjz(&prog, 1, -1, -1);
    int32_t n_cl  = llb_mj_add_literal_str(&prog, byte_encode, NULL, "]", -1);
    int32_t n_hlt = llb_mj_add_halt(&prog);

    llb_mj_patch_next(&prog, n_d1, n_op);
    llb_mj_patch_next_z(&prog, n_d1, n_val);
    llb_mj_patch_next(&prog, n_op, n_ic);
    llb_mj_patch_next(&prog, n_ic, n_d1);
    llb_mj_patch_next(&prog, n_val, n_d2);
    llb_mj_patch_next(&prog, n_d2, n_cl);
    llb_mj_patch_next_z(&prog, n_d2, n_hlt);
    llb_mj_patch_next(&prog, n_cl, n_d2);

    LlbMinskyVM vm;
    llb_minsky_vm_init(&vm);
    llb_minsky_set(&vm, 0, D);
    llb_minsky_set(&vm, 1, 0);
    LlbMjExec ex;
    llb_mj_exec_init(&ex, 0);
    int32_t ids[128]; int n = 0;
    CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, ids, 128, &n) == LLB_MJ_OK);
    CHECK(ex.halted == 1 && vm.R[0] == 0 && vm.R[1] == 0);
    char txt[128];
    byte_detok(ids, n, txt, sizeof(txt));
    CHECK(mj_json_is_valid(txt));
    char expect[128];
    size_t w = 0;
    for (int d = 0; d < D; d++) expect[w++] = '[';
    w += (size_t)snprintf(expect + w, sizeof(expect) - w, "%d", D);
    for (int d = 0; d < D; d++) expect[w++] = ']';
    expect[w] = '\0';
    CHECK(strcmp(txt, expect) == 0);
    llb_mj_free(&prog);
    llb_minsky_vm_free(&vm);
  }
}

static void test_exact_decjz_budget_and_wrapup(void) {
  LlbMinskyJump prog;
  llb_mj_init(&prog);
  // Node 0: GEN_UNTIL(stop='"', budget_reg=0, min=0, next_stop=1, next_budget=2)
  int32_t n_gen  = llb_mj_add_gen_until(&prog, (int32_t)'"', "\"", 0, 0, 0, MJ_GEN_FILTER_JSON_STR, -1, -1);
  int32_t n_stop = llb_mj_add_literal_str(&prog, byte_encode, NULL, "\"", -1);
  int32_t n_wrap = llb_mj_add_literal_str(&prog, byte_encode, NULL, "...\"", -1);
  int32_t n_hlt  = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, n_gen, n_stop);
  llb_mj_patch_next_z(&prog, n_gen, n_wrap);
  llb_mj_patch_next(&prog, n_stop, n_hlt);
  llb_mj_patch_next(&prog, n_wrap, n_hlt);

  // Case A (Q1.1): R[0] = 1, min_tokens = 0, first candidate token is '"' -> 0 emitted, R[0] stays 1!
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  llb_minsky_set(&vm, 0, 1);
  LlbMjExec ex;
  llb_mj_exec_init(&ex, 0);
  int32_t jbuf[64]; int jn = 0;
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, jbuf, 64, &jn) == LLB_MJ_OK);
  CHECK(ex.in_gen == 1);
  int exh = 0;
  CHECK(llb_mj_gen_is_exhausted(&prog, &vm, &ex, &exh) == LLB_MJ_OK && exh == 0);
  CHECK(llb_mj_gen_classify_tok(&prog.nodes[ex.pc], ex.gen_slot_tokens, (int32_t)'"', -1, -1, "\"") == MJ_TOK_STOP);
  llb_mj_gen_finish_stop(&prog, &ex);
  CHECK(vm.R[0] == 1); // ZERO spurious decrement on immediate natural stop!
  CHECK(ex.total_free_tokens == 0 && ex.natural_stops == 1 && ex.pc == n_stop);

  // Case B: R[0] = 4, model emits 10 'x' chars -> hard DECJZ wrap-up at exact 4 tokens, jumps to n_wrap ("...\"")!
  llb_minsky_set(&vm, 0, 4);
  llb_mj_exec_init(&ex, 0);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, jbuf, 64, &jn) == LLB_MJ_OK);
  int emitted = 0;
  for (int i = 0; i < 10 && ex.in_gen; i++) {
    CHECK(llb_mj_gen_is_exhausted(&prog, &vm, &ex, &exh) == LLB_MJ_OK);
    if (exh) break;
    CHECK(llb_mj_gen_consume_budget(&prog, &vm, &ex) == LLB_MJ_OK);
    llb_mj_gen_record_emit(&ex, 0);
    emitted++;
  }
  CHECK(emitted == 4 && vm.R[0] == 0 && ex.budget_wrapups == 1 && ex.pc == n_wrap);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, jbuf, 64, &jn) == LLB_MJ_OK);
  CHECK(ex.halted == 1);
  char tail[32];
  byte_detok(jbuf, jn, tail, sizeof(tail));
  CHECK(strcmp(tail, "...\"") == 0);

  llb_mj_free(&prog);
  llb_minsky_vm_free(&vm);
}

static void test_transactional_overflow_and_loop_limit(void) {
  // Q1.2: Overflow in collect_forced MUST roll back vm->R[], ops_executed, and ex completely!
  LlbMinskyJump prog;
  llb_mj_init(&prog);
  int32_t n0 = llb_mj_add_inc(&prog, 0, -1);
  int32_t n1 = llb_mj_add_decjz(&prog, 1, -1, -1);
  int32_t n2 = llb_mj_add_literal_str(&prog, byte_encode, NULL, "abcdefghij", -1);
  int32_t n3 = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, n0, n1);
  llb_mj_patch_next(&prog, n1, n2);
  llb_mj_patch_next_z(&prog, n1, n3);
  llb_mj_patch_next(&prog, n2, n3);

  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  llb_minsky_set(&vm, 0, 10);
  llb_minsky_set(&vm, 1, 5);
  uint64_t ops0 = vm.ops_executed;
  LlbMjExec ex;
  llb_mj_exec_init(&ex, 0);

  int32_t tiny[3]; int n = 0;
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, tiny, 3, &n) == LLB_MJ_ERR_OVERFLOW);
  // Exact rollback verification:
  CHECK(vm.R[0] == 10 && vm.R[1] == 5 && vm.ops_executed == ops0 && ex.pc == 0 && ex.halted == 0);

  // Retry with larger buffer succeeds cleanly!
  int32_t big[32];
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, big, 32, &n) == LLB_MJ_OK);
  CHECK(vm.R[0] == 11 && vm.R[1] == 4 && ex.halted == 1 && n == 10);

  // Infinite loop protection + rollback!
  llb_mj_free(&prog);
  llb_mj_init(&prog);
  prog.max_cpu_steps = 32;
  int32_t l0 = llb_mj_add_inc(&prog, 0, 0); // self-loop!
  CHECK(l0 == 0);
  llb_minsky_set(&vm, 0, 7);
  ops0 = vm.ops_executed;
  llb_mj_exec_init(&ex, 0);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, big, 32, &n) == LLB_MJ_ERR_LOOP_LIMIT);
  CHECK(vm.R[0] == 7 && vm.ops_executed == ops0 && ex.pc == 0);

  // Arithmetic ADD/SUB + signed overflow rejection + rollback
  llb_mj_free(&prog);
  llb_mj_init(&prog);
  int32_t a0 = llb_mj_add_add(&prog, 0, 1, -1);
  int32_t a1 = llb_mj_add_sub(&prog, 0, 2, -1);
  int32_t a2 = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, a0, a1);
  llb_mj_patch_next(&prog, a1, a2);
  llb_minsky_set(&vm, 0, INT64_MAX);
  llb_minsky_set(&vm, 1, 1);
  llb_mj_exec_init(&ex, 0);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, big, 32, &n) == LLB_MJ_ERR_REG);
  CHECK(vm.R[0] == INT64_MAX && ex.pc == 0);

  llb_minsky_set(&vm, 0, 50);
  llb_minsky_set(&vm, 1, 25);
  llb_minsky_set(&vm, 2, 15);
  llb_mj_exec_init(&ex, 0);
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, big, 32, &n) == LLB_MJ_OK);
  CHECK(vm.R[0] == 60 && ex.halted == 1);

  llb_mj_free(&prog);
  llb_minsky_vm_free(&vm);
}

static void test_bpe_json_filter_and_escaping(void) {
  LlbMjNode nd;
  memset(&nd, 0, sizeof(nd));
  nd.op = MJ_OP_GEN_UNTIL;
  nd.stop_tok = -1;
  nd.min_tokens = 1;
  nd.gen_flags = MJ_GEN_FILTER_JSON_STR;
  strcpy(nd.stop_substr, "\"");

  // Clean ASCII & complete UTF-8 accept
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 10, 999, 998, "latency_us=1842") == MJ_TOK_ACCEPT);
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 11, 999, 998, "caf\xC3\xA9") == MJ_TOK_ACCEPT);       // 2-byte UTF-8
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 12, 999, 998, "\xE2\x80\x94") == MJ_TOK_ACCEPT);       // 3-byte em-dash
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 13, 999, 998, "\xF0\x9F\x9A\x80") == MJ_TOK_ACCEPT);   // 4-byte rocket

  // Incomplete/invalid UTF-8 -> SANITIZE
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 14, 999, 998, "\xE2\x80") == MJ_TOK_SANITIZE);
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 15, 999, 998, "\xED\xA0\x80") == MJ_TOK_SANITIZE); // surrogate

  // BPE merged closing quotes & delimiters -> STOP when >= min_tokens, safe prefix extracted!
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 16, 999, 998, "\",") == MJ_TOK_STOP);
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 17, 999, 998, "\"}") == MJ_TOK_STOP);
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 18, 999, 998, ".\"") == MJ_TOK_STOP);
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 19, 999, 998, "verified\",") == MJ_TOK_STOP);
  CHECK(llb_mj_gen_classify_tok(&nd, 1, 999, 999, 998, "") == MJ_TOK_STOP); // EOS

  char pfx[64];
  CHECK(llb_mj_extract_safe_quote_prefix("verified\",", pfx, sizeof(pfx)) == 8u && strcmp(pfx, "verified") == 0);
  CHECK(llb_mj_extract_safe_quote_prefix(".\"", pfx, sizeof(pfx)) == 1u && strcmp(pfx, ".") == 0);
  CHECK(llb_mj_extract_safe_quote_prefix("\",", pfx, sizeof(pfx)) == 0u);
  CHECK(llb_mj_extract_safe_quote_prefix("bad\\\"", pfx, sizeof(pfx)) == 0u);

  // JSON escaping preserves real text faithfully (zero synthetic " ok")
  char esc[64];
  CHECK(llb_mj_json_escape_piece("a\\b\tc\"rest", esc, sizeof(esc)) == 7u && strcmp(esc, "a\\\\b\\tc") == 0);
  CHECK(llb_mj_json_escape_piece("ok\xE2\x80", esc, sizeof(esc)) == 2u && strcmp(esc, "ok") == 0);
  CHECK(llb_mj_json_escape_piece("\x01\x02", esc, sizeof(esc)) == 0u && esc[0] == '\0');
  // Atomic escape-span budget guard: "foo\\" escapes to "foo\\\\"; if BPE splits across 3 tokens
  // when rem_b == 2, partial slicing is rejected so a lone trailing `\` can never precede closing `"`.
  CHECK(llb_mj_json_escape_piece("foo\\", esc, sizeof(esc)) == 5u && strcmp(esc, "foo\\\\") == 0);
  CHECK(llb_mj_atomic_tok_span_fits(3, 16, 2) == 0);
  CHECK(llb_mj_atomic_tok_span_fits(3, 16, 3) == 1);
  CHECK(llb_mj_atomic_tok_span_fits(17, 16, 32) == 0);
  CHECK(llb_mj_atomic_tok_span_fits(0, 16, 5) == 0);
  CHECK(llb_mj_atomic_tok_span_fits(1, 16, 0) == 0);
}

static void test_transactional_taint_rollback(void) {
  // Astra Round 0 §1.3 regression: tainted register writes inside llb_mj_collect_forced()
  // followed by forced-span overflow / loop-limit / arithmetic error MUST restore ALL
  // visible LlbMinskyVM state bit-for-bit (including vm->R_taint_mask)!

  // Case A: Active frame is tainted; SET_IMM, INC, DECJZ mutate previously clean registers,
  // then LITERAL triggers LLB_MJ_ERR_OVERFLOW.
  LlbMinskyJump prog;
  llb_mj_init(&prog);
  int32_t n0 = llb_mj_add_set_imm(&prog, 2, 99, -1);
  int32_t n1 = llb_mj_add_inc(&prog, 3, -1);
  int32_t n2 = llb_mj_add_decjz(&prog, 4, -1, -1);
  int32_t n3 = llb_mj_add_literal_str(&prog, byte_encode, NULL, "overflow_payload", -1);
  int32_t n4 = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, n0, n1);
  llb_mj_patch_next(&prog, n1, n2);
  llb_mj_patch_next(&prog, n2, n3);
  llb_mj_patch_next_z(&prog, n2, n4);
  llb_mj_patch_next(&prog, n3, n4);

  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  CHECK(llb_minsky_set(&vm, 0, 123) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 4, 5) == LLB_MR_OK);
  CHECK(llb_minsky_vm_taint_reg(&vm, 0) == LLB_MR_OK);
  CHECK(llb_minsky_meta_push(&vm, 64, 0, 7u, (1u << 2) | (1u << 3) | (1u << 4)) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(vm.R_taint_mask == (1u << 0));

  LlbMjExec ex;
  llb_mj_exec_init(&ex, 0);

  LlbMinskyVM vm_snap;
  LlbMjExec   ex_snap;
  memcpy(&vm_snap, &vm, sizeof(vm_snap));
  memcpy(&ex_snap, &ex, sizeof(ex_snap));

  int32_t tiny[4];
  int n_out = -1;
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, tiny, 4, &n_out) == LLB_MJ_ERR_OVERFLOW);
  CHECK(n_out == 0);
  CHECK(vm.R_taint_mask == (1u << 0));
  CHECK(memcmp(&vm, &vm_snap, sizeof(vm)) == 0);
  CHECK(memcmp(&ex, &ex_snap, sizeof(ex)) == 0);

  // Case B: Untainted frame, but R[0] is tainted; ADD propagates taint into R[5],
  // SUB propagates taint into R[6], then LITERAL overflows -> R_taint_mask MUST roll back!
  llb_mj_free(&prog);
  llb_mj_init(&prog);
  int32_t b0 = llb_mj_add_add(&prog, 5, 0, -1);
  int32_t b1 = llb_mj_add_sub(&prog, 6, 5, -1);
  int32_t b2 = llb_mj_add_literal_str(&prog, byte_encode, NULL, "0123456789", -1);
  int32_t b3 = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, b0, b1);
  llb_mj_patch_next(&prog, b1, b2);
  llb_mj_patch_next(&prog, b2, b3);

  llb_minsky_vm_reset(&vm);
  CHECK(llb_minsky_set(&vm, 0, 42) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 5, 10) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 6, 100) == LLB_MR_OK);
  CHECK(llb_minsky_vm_taint_reg(&vm, 0) == LLB_MR_OK);
  CHECK(vm.R_taint_mask == (1u << 0));

  llb_mj_exec_init(&ex, 0);
  memcpy(&vm_snap, &vm, sizeof(vm_snap));
  memcpy(&ex_snap, &ex, sizeof(ex_snap));

  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, tiny, 4, &n_out) == LLB_MJ_ERR_OVERFLOW);
  CHECK(vm.R_taint_mask == (1u << 0));
  CHECK(memcmp(&vm, &vm_snap, sizeof(vm)) == 0);
  CHECK(memcmp(&ex, &ex_snap, sizeof(ex)) == 0);

  // Retry with adequate buffer -> succeeds and legitimately taints R[5] and R[6]!
  int32_t big[32];
  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, big, 32, &n_out) == LLB_MJ_OK);
  CHECK(n_out == 10 && ex.halted == 1);
  CHECK(vm.R[5] == 52 && vm.R[6] == 48);
  CHECK(vm.R_taint_mask == ((1u << 0) | (1u << 5) | (1u << 6)));

  // Case C (Astra Round 1A §1.2): Tainted register write followed by arithmetic INT64_MAX overflow
  // (LLB_MJ_ERR_REG) -> MUST restore R_taint_mask and all VM state bit-for-bit!
  llb_mj_free(&prog);
  llb_mj_init(&prog);
  int32_t c0 = llb_mj_add_set_imm(&prog, 7, 1234, -1); // taints R[7] in tainted frame
  int32_t c1 = llb_mj_add_add(&prog, 8, 9, -1);        // overflows INT64_MAX + 1 -> LLB_MJ_ERR_REG
  int32_t c2 = llb_mj_add_halt(&prog);
  llb_mj_patch_next(&prog, c0, c1);
  llb_mj_patch_next(&prog, c1, c2);

  llb_minsky_vm_reset(&vm);
  CHECK(llb_minsky_set(&vm, 8, INT64_MAX) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 9, 1) == LLB_MR_OK);
  CHECK(llb_minsky_meta_push(&vm, 32, 0, 9u, 0xFFFFFFFFu) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  llb_mj_exec_init(&ex, 0);
  memcpy(&vm_snap, &vm, sizeof(vm_snap));
  memcpy(&ex_snap, &ex, sizeof(ex_snap));

  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, big, 32, &n_out) == LLB_MJ_ERR_REG);
  CHECK(vm.R_taint_mask == 0u);
  CHECK(memcmp(&vm, &vm_snap, sizeof(vm)) == 0);
  CHECK(memcmp(&ex, &ex_snap, sizeof(ex)) == 0);

  // Case D (Astra Round 1A §1.2): Tainted register self-loop hitting LLB_MJ_ERR_LOOP_LIMIT ->
  // MUST restore R_taint_mask and all VM state bit-for-bit!
  llb_mj_free(&prog);
  llb_mj_init(&prog);
  prog.max_cpu_steps = 16u;
  int32_t d0 = llb_mj_add_inc(&prog, 10, 0); // self-loop tainting & incrementing R[10]
  CHECK(d0 == 0);
  llb_mj_exec_init(&ex, 0);
  memcpy(&vm_snap, &vm, sizeof(vm_snap));
  memcpy(&ex_snap, &ex, sizeof(ex_snap));

  CHECK(llb_mj_collect_forced(&prog, &vm, &ex, byte_encode, NULL, big, 32, &n_out) == LLB_MJ_ERR_LOOP_LIMIT);
  CHECK(vm.R_taint_mask == 0u);
  CHECK(memcmp(&vm, &vm_snap, sizeof(vm)) == 0);
  CHECK(memcmp(&ex, &ex_snap, sizeof(ex)) == 0);

  llb_mj_free(&prog);
  llb_minsky_vm_free(&vm);
}

int main(void) {
  test_lifecycle_and_null_guards();
  test_coalesced_utf8_and_mixed_literals();
  run_n_item_json_test(0);
  run_n_item_json_test(1);
  run_n_item_json_test(8);
  run_n_item_json_test(32);
  test_nested_depth_tracking();
  test_exact_decjz_budget_and_wrapup();
  test_transactional_overflow_and_loop_limit();
  test_transactional_taint_rollback();
  test_bpe_json_filter_and_escaping();

  printf("test_minsky_jump: %d checks, %d failures\n", g_checks, g_fails);
  return (g_fails == 0) ? 0 : 1;
}
