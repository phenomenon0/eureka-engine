// tests/test_minsky_reg.c — Standalone CPU unit & sanitizer tests for host/llb_minsky_reg.h
// Must compile with zero CUDA headers under:
//   clang -O2 -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_minsky_reg.h"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
  g_checks++;                                                                   \
  if (!(cond)) {                                                                \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
    g_fails++;                                                                  \
  }                                                                             \
} while (0)

static void test_lifecycle_and_null_guards(void) {
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  CHECK(vm.sp == 0);
  CHECK(vm.next_handle == 1);
  CHECK(vm.next_frame_id == 1u);
  CHECK(llb_minsky_spill_bytes(&vm) == 0);
  CHECK(llb_minsky_meta_top(&vm) == NULL);

  int64_t val = 123;
  int cmp = 99, is_z = 99;
  CHECK(llb_minsky_set(NULL, 0, 1) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_get(NULL, 0, &val) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_get(&vm, 0, NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_inc(NULL, 0) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_decjz(NULL, 0, &is_z) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_decjz(&vm, 0, NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_add(NULL, 0, 1) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_sub(NULL, 0, 1) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_cmp(NULL, 0, 1, &cmp) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_cmp(&vm, 0, 1, NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_meta_push(NULL, 0, 0, 0, 0) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_meta_pop(NULL, NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_spill_store(NULL, NULL, 0, 0, 0, -1, NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_spill_load(NULL, 1, NULL, NULL, NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_spill_bytes(NULL) == 0);

  // Double free must be a safe no-op
  llb_minsky_vm_free(&vm);
  llb_minsky_vm_free(&vm);
}

static void test_basic_regs_and_decjz(void) {
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);

  // Register bounds checks
  int64_t v = 0;
  int is_z = 0;
  CHECK(llb_minsky_set(&vm, -1, 5) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_set(&vm, LLB_MINSKY_NUM_REGS, 5) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_get(&vm, -1, &v) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_get(&vm, 32, &v) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_inc(&vm, 32) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_decjz(&vm, -5, &is_z) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_decjz_branch(&vm, 99) == LLB_MR_ERR_BAD_REG);

  // SET / GET / INC across all 32 registers
  for (int r = 0; r < LLB_MINSKY_NUM_REGS; r++) {
    CHECK(llb_minsky_set(&vm, r, (int64_t)r * 10) == LLB_MR_OK);
    CHECK(llb_minsky_inc(&vm, r) == LLB_MR_OK);
    CHECK(llb_minsky_get(&vm, r, &v) == LLB_MR_OK);
    CHECK(v == (int64_t)r * 10 + 1);
  }

  // DECJZ exact countdown: 3 -> 2 -> 1 -> 0 -> zero-branch (stays 0)
  CHECK(llb_minsky_set(&vm, 0, 3) == LLB_MR_OK);
  CHECK(llb_minsky_decjz_branch(&vm, 0) == 0 && vm.R[0] == 2);
  CHECK(llb_minsky_decjz_branch(&vm, 0) == 0 && vm.R[0] == 1);
  CHECK(llb_minsky_decjz_branch(&vm, 0) == 0 && vm.R[0] == 0);
  CHECK(llb_minsky_decjz_branch(&vm, 0) == 1 && vm.R[0] == 0);
  CHECK(llb_minsky_decjz_branch(&vm, 0) == 1 && vm.R[0] == 0);

  // DECJZ on negative register takes zero-branch without mutating (no INT64_MIN underflow)
  CHECK(llb_minsky_set(&vm, 1, INT64_MIN) == LLB_MR_OK);
  CHECK(llb_minsky_decjz(&vm, 1, &is_z) == LLB_MR_OK);
  CHECK(is_z == 1 && vm.R[1] == INT64_MIN);

  llb_minsky_vm_free(&vm);
}

static void test_arithmetic_and_overflow_safety(void) {
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);

  CHECK(llb_minsky_set(&vm, 0, 100) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 1, 250) == LLB_MR_OK);
  CHECK(llb_minsky_add(&vm, 0, 1) == LLB_MR_OK);
  CHECK(vm.R[0] == 350);
  CHECK(llb_minsky_add_imm(&vm, 0, -50) == LLB_MR_OK);
  CHECK(vm.R[0] == 300);
  CHECK(llb_minsky_sub(&vm, 0, 1) == LLB_MR_OK);
  CHECK(vm.R[0] == 50);
  CHECK(llb_minsky_sub_imm(&vm, 0, 75) == LLB_MR_OK);
  CHECK(vm.R[0] == -25);

  // Overflow checks (zero C11 signed overflow UB!)
  CHECK(llb_minsky_set(&vm, 2, INT64_MAX) == LLB_MR_OK);
  CHECK(llb_minsky_inc(&vm, 2) == LLB_MR_ERR_OVERFLOW);
  CHECK(vm.R[2] == INT64_MAX);
  CHECK(llb_minsky_add_imm(&vm, 2, 1) == LLB_MR_ERR_OVERFLOW);
  CHECK(llb_minsky_set(&vm, 3, 10) == LLB_MR_OK);
  CHECK(llb_minsky_add(&vm, 2, 3) == LLB_MR_ERR_OVERFLOW);
  CHECK(vm.R[2] == INT64_MAX);

  CHECK(llb_minsky_set(&vm, 4, INT64_MIN) == LLB_MR_OK);
  CHECK(llb_minsky_sub_imm(&vm, 4, 1) == LLB_MR_ERR_OVERFLOW);
  CHECK(llb_minsky_add_imm(&vm, 4, -1) == LLB_MR_ERR_OVERFLOW);
  CHECK(llb_minsky_sub(&vm, 4, 3) == LLB_MR_ERR_OVERFLOW);
  CHECK(vm.R[4] == INT64_MIN);
  CHECK(llb_minsky_sub(&vm, 2, 4) == LLB_MR_ERR_OVERFLOW); // INT64_MAX - INT64_MIN

  // CMP across full INT64_MIN..INT64_MAX without subtraction overflow
  int cmp = 0;
  CHECK(llb_minsky_cmp(&vm, 4, 2, &cmp) == LLB_MR_OK && cmp == -1);
  CHECK(llb_minsky_cmp(&vm, 2, 4, &cmp) == LLB_MR_OK && cmp == 1);
  CHECK(llb_minsky_cmp(&vm, 2, 2, &cmp) == LLB_MR_OK && cmp == 0);
  CHECK(llb_minsky_cmp_imm(&vm, 4, INT64_MIN, &cmp) == LLB_MR_OK && cmp == 0);
  CHECK(llb_minsky_cmp_imm(&vm, 4, 0, &cmp) == LLB_MR_OK && cmp == -1);

  llb_minsky_vm_free(&vm);
}

static void test_minsky_universal_mul_program(void) {
  // Compute R[2] = R[0] * R[1] using pure Minsky INC/DECJZ instructions
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);
  CHECK(llb_minsky_set(&vm, 0, 17) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 1, 23) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 2, 0) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 3, 0) == LLB_MR_OK); // scratch copy of R[1]

  while (llb_minsky_decjz_branch(&vm, 0) == 0) {
    while (llb_minsky_decjz_branch(&vm, 1) == 0) {
      CHECK(llb_minsky_inc(&vm, 2) == LLB_MR_OK);
      CHECK(llb_minsky_inc(&vm, 3) == LLB_MR_OK);
    }
    while (llb_minsky_decjz_branch(&vm, 3) == 0) {
      CHECK(llb_minsky_inc(&vm, 1) == LLB_MR_OK);
    }
  }
  CHECK(vm.R[0] == 0);
  CHECK(vm.R[1] == 23);
  CHECK(vm.R[2] == 17 * 23);

  llb_minsky_vm_free(&vm);
}

static void test_nested_stack_frames_and_bounds(void) {
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);

  // Underflow check on empty stack
  LlbMinskyFrameMeta out = {0};
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_ERR_STACK_EMPTY);

  // Nested push/pop with callee-save mask (save R[4] and R[7], leave R[5] as return value)
  CHECK(llb_minsky_set(&vm, 4, 444) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 5, 555) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 7, 777) == LLB_MR_OK);
  uint32_t save_mask = (1u << 4) | (1u << 7);

  CHECK(llb_minsky_meta_push(&vm, 127, 0, 100u, save_mask) == LLB_MR_OK);
  CHECK(vm.sp == 1);
  CHECK(llb_minsky_set(&vm, 4, 9999) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 5, 8888) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 7, -1) == LLB_MR_OK);

  // Nested second frame with no callee-save mask
  CHECK(llb_minsky_meta_push(&vm, 639, 10, 200u, 0u) == LLB_MR_OK);
  CHECK(vm.sp == 2);
  const LlbMinskyFrameMeta* top = llb_minsky_meta_top(&vm);
  CHECK(top != NULL && top->saved_pos == 639 && top->tag == 200u);

  CHECK(llb_minsky_set(&vm, 5, 12345) == LLB_MR_OK);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);
  CHECK(vm.sp == 1 && out.saved_pos == 639 && out.saved_mtp_pos == 10 && out.tag == 200u);
  CHECK(vm.R[4] == 9999 && vm.R[5] == 12345 && vm.R[7] == -1);

  // Pop outer frame: R[4] and R[7] restored, R[5] kept!
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);
  CHECK(vm.sp == 0 && out.saved_pos == 127 && out.tag == 100u);
  CHECK(vm.R[4] == 444 && vm.R[5] == 12345 && vm.R[7] == 777);

  // Fill stack to exact LLB_MINSKY_MAX_FRAMES and verify overflow guard
  for (int i = 0; i < LLB_MINSKY_MAX_FRAMES; i++) {
    CHECK(llb_minsky_meta_push(&vm, i * 17, 0, (uint32_t)i, 0u) == LLB_MR_OK);
  }
  CHECK(vm.sp == LLB_MINSKY_MAX_FRAMES);
  CHECK(llb_minsky_meta_push(&vm, 9999, 0, 999u, 0u) == LLB_MR_ERR_STACK_FULL);
  CHECK(vm.sp == LLB_MINSKY_MAX_FRAMES);

  for (int i = LLB_MINSKY_MAX_FRAMES - 1; i >= 0; i--) {
    CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);
    CHECK(out.saved_pos == i * 17 && out.tag == (uint32_t)i);
  }
  CHECK(vm.sp == 0);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_ERR_STACK_EMPTY);

  llb_minsky_vm_free(&vm);
}

static void test_spill_arena_store_load_and_growth(void) {
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);

  // Invalid loads on empty arena
  const int32_t* ptr = NULL;
  size_t len = 0;
  LlbMinskySpillEntry ent = {0};
  CHECK(llb_minsky_spill_load(&vm, 0, &ptr, &len, &ent) == LLB_MR_ERR_BAD_HANDLE);
  CHECK(llb_minsky_spill_load(&vm, -42, &ptr, &len, &ent) == LLB_MR_ERR_BAD_HANDLE);
  CHECK(llb_minsky_spill_load(&vm, 1, &ptr, &len, &ent) == LLB_MR_ERR_BAD_HANDLE);

  // Invalid store arguments must NOT mutate arena
  int32_t sample[4] = {10, 20, 30, 40};
  CHECK(llb_minsky_spill_store(&vm, NULL, 4, 127, 1u, 0, NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_spill_store(&vm, sample, 4, 127, 1u, 32, NULL) == LLB_MR_ERR_BAD_REG);
  CHECK(vm.spill_entry_len == 0 && vm.spill_tok_len == 0 && vm.next_handle == 1);

  // Empty 0-token spill slice works cleanly
  int64_t h0 = 0;
  CHECK(llb_minsky_spill_store(&vm, NULL, 0, 50, 7u, 0, &h0) == LLB_MR_OK);
  CHECK(h0 == 1 && vm.R[0] == 1);
  CHECK(llb_minsky_spill_load_from_reg(&vm, 0, &ptr, &len, &ent) == LLB_MR_OK);
  CHECK(ptr == NULL && len == 0 && ent.saved_pos == 50 && ent.tag == 7u);

  // Stress growth across 150 variable-sized spills (triggers multiple entry + token reallocs)
  int64_t handles[150];
  size_t expected_total_tokens = 0;
  for (int i = 0; i < 150; i++) {
    size_t n = (size_t)(17 + (i * 31) % 513);
    int32_t* buf = (int32_t*)malloc(n * sizeof(int32_t));
    CHECK(buf != NULL);
    for (size_t k = 0; k < n; k++) {
      buf[k] = (int32_t)(i * 100000 + (int)k);
    }
    int reg = i % LLB_MINSKY_NUM_REGS;
    CHECK(llb_minsky_spill_store(&vm, buf, n, 1000 + i, (uint32_t)(i + 1), reg, &handles[i]) == LLB_MR_OK);
    CHECK(vm.R[reg] == handles[i]);
    expected_total_tokens += n;
    free(buf);
  }
  CHECK(llb_minsky_spill_bytes(&vm) == expected_total_tokens * sizeof(int32_t));

  // Verify every single spilled slice is 100% intact after reallocations
  for (int i = 0; i < 150; i++) {
    size_t n_exp = (size_t)(17 + (i * 31) % 513);
    CHECK(llb_minsky_spill_load(&vm, handles[i], &ptr, &len, &ent) == LLB_MR_OK);
    CHECK(len == n_exp && ptr != NULL);
    CHECK(ent.saved_pos == 1000 + i && ent.tag == (uint32_t)(i + 1));
    for (size_t k = 0; k < n_exp; k++) {
      if (ptr[k] != (int32_t)(i * 100000 + (int)k)) {
        CHECK(0);
        break;
      }
    }
  }
  CHECK(llb_minsky_spill_load(&vm, handles[149] + 1, &ptr, &len, &ent) == LLB_MR_ERR_BAD_HANDLE);

  // Reset reuses capacity cleanly without leaks
  llb_minsky_vm_reset(&vm);
  CHECK(vm.spill_entry_len == 0 && vm.spill_tok_len == 0 && vm.next_handle == 1);
  CHECK(llb_minsky_spill_load(&vm, 1, &ptr, &len, &ent) == LLB_MR_ERR_BAD_HANDLE);
  CHECK(llb_minsky_spill_store(&vm, sample, 4, 99, 3u, 2, &h0) == LLB_MR_OK);
  CHECK(h0 == 1 && vm.R[2] == 1);
  CHECK(llb_minsky_spill_load_from_reg(&vm, 2, &ptr, &len, &ent) == LLB_MR_OK);
  CHECK(len == 4 && memcmp(ptr, sample, sizeof(sample)) == 0);

  llb_minsky_vm_free(&vm);
}

static void test_agent_trajectory_invariants(void) {
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);

  // Mirror D1 8-turn folded trajectory register discipline:
  //   R[0] = remaining turn budget (8 -> 0 via DECJZ)
  //   R[1] = completed turns (0 -> 8 via INC)
  //   R[2] = cumulative spilled tokens (0 -> 8 * 1664 via ADD_IMM)
  //   R[3..10] = per-turn spill handles
  CHECK(llb_minsky_set(&vm, 0, 8) == LLB_MR_OK);
  int32_t pos = 1024;
  int32_t fake_trace[1664];

  for (int t = 0; t < 8; t++) {
    CHECK(llb_minsky_decjz_branch(&vm, 0) == 0);
    CHECK(llb_minsky_meta_push(&vm, pos, 0, (uint32_t)(t + 1), 0u) == LLB_MR_OK);
    for (int k = 0; k < 1664; k++) fake_trace[k] = t * 4096 + k;
    pos += 1664; // scratchpad + decode

    LlbMinskyFrameMeta m = {0};
    CHECK(llb_minsky_meta_pop(&vm, &m) == LLB_MR_OK);
    pos = m.saved_pos;
    CHECK(llb_minsky_spill_store(&vm, fake_trace, 1664, pos, m.tag, 3 + t, NULL) == LLB_MR_OK);
    CHECK(llb_minsky_inc(&vm, 1) == LLB_MR_OK);
    CHECK(llb_minsky_add_imm(&vm, 2, 1664) == LLB_MR_OK);
    pos += 64; // committed summary + register delta
  }

  CHECK(llb_minsky_decjz_branch(&vm, 0) == 1); // exact budget exhausted
  CHECK(vm.R[1] == 8);
  CHECK(vm.R[2] == 8 * 1664);
  CHECK(pos == 1024 + 8 * 64);

  for (int t = 0; t < 8; t++) {
    const int32_t* p = NULL;
    size_t n = 0;
    CHECK(llb_minsky_spill_load_from_reg(&vm, 3 + t, &p, &n, NULL) == LLB_MR_OK);
    CHECK(n == 1664 && p[0] == t * 4096 && p[1663] == t * 4096 + 1663);
  }

  llb_minsky_vm_free(&vm);
}

static float bits_to_f32(uint32_t u) {
  float f = 0.0f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static float abs_f32(float x) {
  return (x < 0.0f) ? -x : x;
}

static void test_snap_fmt_parse_and_layout(void) {
  CHECK(q4_minsky_snap_fmt_valid(Q4_MINSKY_SNAP_FP32));
  CHECK(q4_minsky_snap_fmt_valid(Q4_MINSKY_SNAP_FP16));
  CHECK(q4_minsky_snap_fmt_valid(Q4_MINSKY_SNAP_Q8_0));
  CHECK(!q4_minsky_snap_fmt_valid((Q4MinskySnapFmt)-1));
  CHECK(!q4_minsky_snap_fmt_valid((Q4MinskySnapFmt)3));

  CHECK(strcmp(q4_minsky_snap_fmt_name(Q4_MINSKY_SNAP_FP32), "fp32") == 0);
  CHECK(strcmp(q4_minsky_snap_fmt_name(Q4_MINSKY_SNAP_FP16), "fp16") == 0);
  CHECK(strcmp(q4_minsky_snap_fmt_name(Q4_MINSKY_SNAP_Q8_0), "q8_0") == 0);
  CHECK(strcmp(q4_minsky_snap_fmt_name((Q4MinskySnapFmt)99), "unknown") == 0);

  Q4MinskySnapFmt fmt = Q4_MINSKY_SNAP_FP32;
  CHECK(q4_minsky_snap_fmt_parse("fp32", &fmt) == LLB_MR_OK && fmt == Q4_MINSKY_SNAP_FP32);
  CHECK(q4_minsky_snap_fmt_parse("fp16", &fmt) == LLB_MR_OK && fmt == Q4_MINSKY_SNAP_FP16);
  CHECK(q4_minsky_snap_fmt_parse("q8_0", &fmt) == LLB_MR_OK && fmt == Q4_MINSKY_SNAP_Q8_0);
  CHECK(q4_minsky_snap_fmt_parse("", &fmt) == LLB_MR_ERR_ARG);
  CHECK(q4_minsky_snap_fmt_parse("FP16", &fmt) == LLB_MR_ERR_ARG);
  CHECK(q4_minsky_snap_fmt_parse("q4_0", &fmt) == LLB_MR_ERR_ARG);
  CHECK(q4_minsky_snap_fmt_parse("bogus", &fmt) == LLB_MR_ERR_ARG);
  CHECK(q4_minsky_snap_fmt_parse(NULL, &fmt) == LLB_MR_ERR_ARG);
  CHECK(q4_minsky_snap_fmt_parse("q8_0", NULL) == LLB_MR_ERR_ARG);

  size_t al = 0u;
  CHECK(llb_minsky_align256_checked(0u, &al) == LLB_MR_OK && al == 0u);
  CHECK(llb_minsky_align256_checked(1u, &al) == LLB_MR_OK && al == 256u);
  CHECK(llb_minsky_align256_checked(256u, &al) == LLB_MR_OK && al == 256u);
  CHECK(llb_minsky_align256_checked(257u, &al) == LLB_MR_OK && al == 512u);
  CHECK(llb_minsky_align256_checked(SIZE_MAX, &al) == LLB_MR_ERR_OVERFLOW);
  CHECK(llb_minsky_align256_checked(SIZE_MAX - 254u, &al) == LLB_MR_ERR_OVERFLOW);
  CHECK(llb_minsky_align256_checked(0u, NULL) == LLB_MR_ERR_ARG);

  size_t qb = 0u;
  CHECK(llb_minsky_q8_0_layer_bytes(0u, &qb) == LLB_MR_OK && qb == 0u);
  CHECK(llb_minsky_q8_0_layer_bytes(1u, &qb) == LLB_MR_OK && qb == 34u);
  CHECK(llb_minsky_q8_0_layer_bytes(31u, &qb) == LLB_MR_OK && qb == 34u);
  CHECK(llb_minsky_q8_0_layer_bytes(32u, &qb) == LLB_MR_OK && qb == 34u);
  CHECK(llb_minsky_q8_0_layer_bytes(33u, &qb) == LLB_MR_OK && qb == 68u);
  // Exact Qwen4-35B-A3B gdn_S layer: 32 * 128 * 128 = 524,288 floats -> 557,056 bytes (exact multiple of 256!)
  CHECK(llb_minsky_q8_0_layer_bytes(524288u, &qb) == LLB_MR_OK && qb == 557056u && (qb % 256u) == 0u);
  CHECK(llb_minsky_q8_0_layer_bytes(SIZE_MAX, &qb) == LLB_MR_ERR_OVERFLOW);
  CHECK(llb_minsky_q8_0_layer_bytes(SIZE_MAX - 1024u, &qb) == LLB_MR_ERR_OVERFLOW);
  CHECK(llb_minsky_q8_0_layer_bytes(SIZE_MAX / 2u, &qb) == LLB_MR_OK);
  CHECK(llb_minsky_q8_0_layer_bytes(32u, NULL) == LLB_MR_ERR_ARG);
}

static void test_f16_conversion_edge_cases(void) {
  CHECK(llb_minsky_f32_to_f16_bits(0.0f) == 0x0000u);
  CHECK(llb_minsky_f32_to_f16_bits(-0.0f) == 0x8000u);
  CHECK(llb_minsky_f32_to_f16_bits(1.0f) == 0x3c00u);
  CHECK(llb_minsky_f32_to_f16_bits(-2.5f) == 0xc100u);
  CHECK(llb_minsky_f32_to_f16_bits(65504.0f) == 0x7bffu);
  CHECK(llb_minsky_f32_to_f16_bits(-65504.0f) == 0xfbffu);

  // Finite overflow, +/-Inf, and NaN must NEVER produce FP16 Inf/NaN
  CHECK(llb_minsky_f32_to_f16_bits(65520.0f) == 0x7bffu);
  CHECK(llb_minsky_f32_to_f16_bits(1e38f) == 0x7bffu);
  CHECK(llb_minsky_f32_to_f16_bits(-1e38f) == 0xfbffu);
  CHECK(llb_minsky_f32_to_f16_bits(bits_to_f32(0x7f800000u)) == 0x7bffu); // +Inf
  CHECK(llb_minsky_f32_to_f16_bits(bits_to_f32(0xff800000u)) == 0xfbffu); // -Inf
  CHECK(llb_minsky_f32_to_f16_bits(bits_to_f32(0x7fc00001u)) == 0x0000u); // qNaN

  // Subnormals & smallest normal exact round-trips
  float min_sub = bits_to_f32(0x33800000u); // 2^-24
  uint16_t h_sub = llb_minsky_f32_to_f16_bits(min_sub);
  CHECK(h_sub == 0x0001u);
  CHECK(llb_minsky_f16_bits_to_f32(h_sub) == min_sub);

  float min_norm = bits_to_f32(0x38800000u); // 2^-14
  uint16_t h_norm = llb_minsky_f32_to_f16_bits(min_norm);
  CHECK(h_norm == 0x0400u);
  CHECK(llb_minsky_f16_bits_to_f32(h_norm) == min_norm);

  CHECK(llb_minsky_f32_to_f16_bits(1e-12f) == 0x0000u);
  CHECK(llb_minsky_f16_bits_to_f32(0x7bffu) == 65504.0f);
  CHECK(llb_minsky_f16_bits_to_f32(0xfbffu) == -65504.0f);

  // CPU FP16 pack/unpack across non-4-aligned lengths
  const size_t lens[] = { 1u, 3u, 5u, 31u, 65u };
  for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); li++) {
    size_t n = lens[li];
    float*    src = (float*)malloc(n * sizeof(float));
    uint16_t* pk  = (uint16_t*)malloc(n * sizeof(uint16_t));
    float*    dst = (float*)malloc(n * sizeof(float));
    CHECK(src != NULL && pk != NULL && dst != NULL);
    for (size_t k = 0u; k < n; k++) {
      src[k] = ((float)((int)k - (int)(n / 2u))) * 0.125f;
    }
    CHECK(llb_minsky_snap_pack_f16_cpu(src, pk, n) == LLB_MR_OK);
    CHECK(llb_minsky_snap_unpack_f16_cpu(pk, dst, n) == LLB_MR_OK);
    for (size_t k = 0u; k < n; k++) {
      CHECK(abs_f32(dst[k] - src[k]) <= 1e-3f);
    }
    free(src); free(pk); free(dst);
  }
}

static void test_q8_0_pack_unpack_and_edge_cases(void) {
  // Argument & capacity guards
  float dummy_f[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
  uint8_t dummy_b[34] = {0};
  CHECK(llb_minsky_snap_pack_q8_0_cpu(NULL, dummy_b, 4u, 34u) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_snap_pack_q8_0_cpu(dummy_f, NULL, 4u, 34u) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_snap_pack_q8_0_cpu(dummy_f, dummy_b, 4u, 33u) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_snap_unpack_q8_0_cpu(dummy_b, dummy_f, 4u, 33u) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_snap_pack_q8_0_cpu(NULL, NULL, 0u, 0u) == LLB_MR_OK);
  CHECK(llb_minsky_snap_unpack_q8_0_cpu(NULL, NULL, 0u, 0u) == LLB_MR_OK);

  // Edge Case 1: All-zero block -> zero scale, zero output, zero 0/0 NaN
  float z_in[32] = {0};
  float z_out[32];
  uint8_t pk1[34];
  CHECK(llb_minsky_snap_pack_q8_0_cpu(z_in, pk1, 32u, sizeof(pk1)) == LLB_MR_OK);
  CHECK(pk1[32] == 0u && pk1[33] == 0u);
  CHECK(llb_minsky_snap_unpack_q8_0_cpu(pk1, z_out, 32u, sizeof(pk1)) == LLB_MR_OK);
  for (int i = 0; i < 32; i++) CHECK(z_out[i] == 0.0f);

  // Edge Case 2 (Q1.1): Subnormal underflow trap (amax = 1e-6f => d_raw = 7.87e-9f < 2^-24 => d_h=0, q=0, NO NaN!)
  float u_in[32] = {0}, u_out[32] = {0};
  u_in[0] = 1e-6f; u_in[1] = -1e-6f; u_in[15] = 5e-7f;
  CHECK(llb_minsky_snap_pack_q8_0_cpu(u_in, pk1, 32u, sizeof(pk1)) == LLB_MR_OK);
  CHECK(llb_minsky_snap_unpack_q8_0_cpu(pk1, u_out, 32u, sizeof(pk1)) == LLB_MR_OK);
  for (int i = 0; i < 32; i++) CHECK(u_out[i] == 0.0f);

  // Edge Case 3 (Q1.1): Subnormal round-down trap (amax = 1e-5f => d_raw = 7.87e-8f rounds to 5.96e-8f => |v/d| = 167.8 => clamp ±127, NO i8 wrap!)
  float s_in[32] = {0}, s_out[32] = {0};
  s_in[0] = 1e-5f; s_in[1] = -1e-5f; s_in[2] = 5e-6f;
  CHECK(llb_minsky_snap_pack_q8_0_cpu(s_in, pk1, 32u, sizeof(pk1)) == LLB_MR_OK);
  CHECK((int8_t)pk1[0] == 127 && (int8_t)pk1[1] == -127);
  CHECK(llb_minsky_snap_unpack_q8_0_cpu(pk1, s_out, 32u, sizeof(pk1)) == LLB_MR_OK);
  CHECK(s_out[0] > 0.0f && s_out[1] < 0.0f && abs_f32(s_out[0] + s_out[1]) == 0.0f);

  // Edge Case 4 (Q1.1): Giant finite (1e38f), +/-Inf, NaN -> zero UBSan float-cast overflow, zero NaN, sign preserved
  float g_in[32] = {0}, g_out[32] = {0};
  g_in[0] = 1e38f;
  g_in[1] = -1e38f;
  g_in[2] = bits_to_f32(0x7f800000u); // +Inf
  g_in[3] = bits_to_f32(0xff800000u); // -Inf
  g_in[4] = bits_to_f32(0x7fc00001u); // NaN
  CHECK(llb_minsky_snap_pack_q8_0_cpu(g_in, pk1, 32u, sizeof(pk1)) == LLB_MR_OK);
  CHECK((int8_t)pk1[0] == 127 && (int8_t)pk1[1] == -127 && (int8_t)pk1[2] == 127 &&
        (int8_t)pk1[3] == -127 && (int8_t)pk1[4] == 0);
  CHECK(llb_minsky_snap_unpack_q8_0_cpu(pk1, g_out, 32u, sizeof(pk1)) == LLB_MR_OK);
  CHECK(g_out[0] > 0.0f && g_out[1] < 0.0f && g_out[4] == 0.0f);
  for (int i = 0; i < 32; i++) CHECK(g_out[i] == g_out[i]); // zero NaNs

  // Multi-block normal GDN-like signal + 4-cycle re-quantization idempotency check
  const size_t N = 1024u;
  size_t need_n = 0u;
  CHECK(llb_minsky_q8_0_layer_bytes(N, &need_n) == LLB_MR_OK && need_n == 32u * 34u);
  float*   orig = (float*)malloc(N * sizeof(float));
  float*   cur  = (float*)malloc(N * sizeof(float));
  float*   c1   = (float*)malloc(N * sizeof(float));
  uint8_t* buf  = (uint8_t*)malloc(need_n);
  CHECK(orig != NULL && cur != NULL && c1 != NULL && buf != NULL);

  uint64_t rng = 0x12345678ull;
  for (size_t i = 0u; i < N; i++) {
    rng = (rng * 1664525ull + 1013904223ull) & 0xffffffffull;
    float u = ((float)(int32_t)(rng >> 8) / 8388608.0f) - 1.0f; // [-1, 1]
    float blk_scale = (i < 256u) ? 0.01f : ((i < 512u) ? 0.5f : ((i < 768u) ? 3.5f : 12.0f));
    orig[i] = u * blk_scale;
  }
  CHECK(llb_minsky_snap_pack_q8_0_cpu(orig, buf, N, need_n) == LLB_MR_OK);
  CHECK(llb_minsky_snap_unpack_q8_0_cpu(buf, c1, N, need_n) == LLB_MR_OK);

  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0u; i < N; i++) {
    double a = (double)orig[i], b = (double)c1[i];
    dot += a * b; na += a * a; nb += b * b;
  }
  // Cosine squared >= 0.9999 (cos >= 0.99995, zero -lm sqrt needed!)
  CHECK((dot * dot) >= 0.9999 * na * nb);

  // Verify cycles 2..4 are bit-exact idempotent vs cycle 1
  memcpy(cur, c1, N * sizeof(float));
  for (int cyc = 2; cyc <= 4; cyc++) {
    CHECK(llb_minsky_snap_pack_q8_0_cpu(cur, buf, N, need_n) == LLB_MR_OK);
    CHECK(llb_minsky_snap_unpack_q8_0_cpu(buf, cur, N, need_n) == LLB_MR_OK);
    CHECK(memcmp(cur, c1, N * sizeof(float)) == 0);
  }
  free(orig); free(cur); free(c1); free(buf);

  // Non-32-aligned tail lengths with exact-sized heap allocations (strict ASan bounds verification!)
  const size_t tails[] = { 1u, 7u, 31u, 33u, 63u, 65u, 97u };
  for (size_t ti = 0u; ti < sizeof(tails) / sizeof(tails[0]); ti++) {
    size_t tn = tails[ti];
    size_t tneed = 0u;
    CHECK(llb_minsky_q8_0_layer_bytes(tn, &tneed) == LLB_MR_OK);
    float*   tin  = (float*)malloc(tn * sizeof(float));
    float*   tout = (float*)malloc(tn * sizeof(float));
    uint8_t* tpk  = (uint8_t*)malloc(tneed);
    CHECK(tin != NULL && tout != NULL && tpk != NULL);
    for (size_t k = 0u; k < tn; k++) {
      tin[k] = ((float)((int)k - (int)(tn / 2u))) * 0.25f;
    }
    CHECK(llb_minsky_snap_pack_q8_0_cpu(tin, tpk, tn, tneed) == LLB_MR_OK);
    CHECK(llb_minsky_snap_unpack_q8_0_cpu(tpk, tout, tn, tneed) == LLB_MR_OK);
    for (size_t k = 0u; k < tn; k++) {
      float tol = 0.02f * ((float)tn * 0.25f) + 1e-3f;
      CHECK(abs_f32(tout[k] - tin[k]) <= tol);
    }
    free(tin); free(tout); free(tpk);
  }
}

static void test_two_level_quarantine_and_spill_cowrie_meta(void) {
  LlbMinskyVM vm;
  llb_minsky_vm_init(&vm);

  // Null / bounds guards
  CHECK(llb_minsky_vm_taint_reg(NULL, 0) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_vm_taint_reg(&vm, -1) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_vm_taint_reg(&vm, LLB_MINSKY_NUM_REGS) == LLB_MR_ERR_BAD_REG);
  CHECK(llb_minsky_vm_mark_frame_tainted(NULL) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_vm_pop_quarantine_verdict(NULL, 0u, 1, 1, 1, 1) == (int)COWRIE_QUARANTINE_PROPAGATED);
  CHECK(llb_minsky_vm_pop_quarantine_verdict(&vm, 0xFFFFFFFFu, 1, 1, 1, 1) == (int)COWRIE_QUARANTINE_PROPAGATED);

  // Case 1: Level 2 Non-Interference quarantine (all mutated/tainted regs inside callee_save_mask)
  uint32_t save_mask = (1u << 4) | (1u << 5);
  CHECK(llb_minsky_set(&vm, 4, 111) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 5, 222) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 6, 333) == LLB_MR_OK);
  CHECK(llb_minsky_meta_push(&vm, 128, 0, 10u, save_mask) == LLB_MR_OK);
  CHECK(vm.R_taint_stack[0] == 0u && vm.frame_tainted[0] == 0u);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(vm.frame_tainted[0] == 1u);
  CHECK(llb_minsky_set(&vm, 4, 9999) == LLB_MR_OK);
  CHECK(llb_minsky_vm_taint_reg(&vm, 4) == LLB_MR_OK);
  CHECK(llb_minsky_vm_taint_reg(&vm, 5) == LLB_MR_OK);
  CHECK(vm.R_taint_mask == save_mask);

  int v = llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 1, 1, 1, 1);
  CHECK(v == (int)COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE);
  CHECK(vm.R_taint_mask == 0u);
  CHECK(vm.frame_tainted[0] == 0u);
  CHECK(vm.root_tainted == 0u);
  CHECK(vm.R[4] == 111 && vm.R[5] == 222 && vm.R[6] == 333);
  LlbMinskyFrameMeta out = {0};
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);
  CHECK(vm.sp == 0 && vm.R[4] == 111 && vm.root_tainted == 0u);

  // Case 2: Level 1 Attention quarantine (clean regs/cap/world, but budget_isolated == 0 or handle_opaque == 0)
  CHECK(llb_minsky_meta_push(&vm, 256, 0, 11u, save_mask) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(llb_minsky_vm_taint_reg(&vm, 4) == LLB_MR_OK);
  v = llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 1, 1, 0, 1);
  CHECK(v == (int)COWRIE_QUARANTINE_LEVEL1_ATTENTION);
  CHECK(vm.R_taint_mask == 0u && vm.frame_tainted[0] == 0u && vm.root_tainted == 0u);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  CHECK(llb_minsky_meta_push(&vm, 300, 0, 12u, save_mask) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  v = llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 1, 1, 1, 0);
  CHECK(v == (int)COWRIE_QUARANTINE_LEVEL1_ATTENTION);
  CHECK(vm.R_taint_mask == 0u && vm.root_tainted == 0u);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  // Case 3: Leaky register outside callee_save_mask -> PROPAGATED (0) + taint propagated into parent frame
  CHECK(llb_minsky_meta_push(&vm, 400, 0, 13u, save_mask) == LLB_MR_OK); // parent frame 0
  CHECK(llb_minsky_meta_push(&vm, 500, 0, 14u, save_mask) == LLB_MR_OK); // child frame 1
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 4, 777) == LLB_MR_OK);
  CHECK(llb_minsky_vm_taint_reg(&vm, 4) == LLB_MR_OK);
  // Dataflow propagation: adding tainted R[4] into non-callee-saved R[6] taints R[6]!
  CHECK(llb_minsky_add(&vm, 6, 4) == LLB_MR_OK);
  CHECK(((vm.R_taint_mask >> 6) & 1u) == 1u);
  v = llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 1, 1, 1, 1);
  CHECK(v == (int)COWRIE_QUARANTINE_PROPAGATED);
  CHECK(vm.frame_tainted[0] == 1u); // propagated into parent frame!
  CHECK(((vm.R_taint_mask >> 6) & 1u) == 1u);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  // Case 4: Parent already has R[6] tainted; nested child does NOT touch R[6] -> clean Level 2 restores parent taint!
  CHECK(llb_minsky_meta_push(&vm, 600, 0, 15u, save_mask) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(llb_minsky_vm_taint_reg(&vm, 5) == LLB_MR_OK);
  v = llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 1, 1, 1, 1);
  CHECK(v == (int)COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE);
  CHECK(((vm.R_taint_mask >> 6) & 1u) == 1u); // pre-existing parent taint preserved
  CHECK(((vm.R_taint_mask >> 5) & 1u) == 0u); // child-only taint scrubbed
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  // Case 5: Child mutates pre-existing tainted register R[6] outside callee_save_mask -> PROPAGATED!
  CHECK(llb_minsky_meta_push(&vm, 650, 0, 16u, save_mask) == LLB_MR_OK);
  CHECK(llb_minsky_inc(&vm, 6) == LLB_MR_OK);
  v = llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 1, 1, 1, 1);
  CHECK(v == (int)COWRIE_QUARANTINE_PROPAGATED);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  // Case 6: cap_empty == 0 or world_clean == 0 -> PROPAGATED!
  CHECK(llb_minsky_meta_push(&vm, 700, 0, 17u, save_mask) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 0, 1, 1, 1) == (int)COWRIE_QUARANTINE_PROPAGATED);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  CHECK(llb_minsky_meta_push(&vm, 750, 0, 18u, save_mask) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(llb_minsky_vm_pop_quarantine_verdict(&vm, save_mask, 1, 0, 1, 1) == (int)COWRIE_QUARANTINE_PROPAGATED);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  // Pop parent frame 0 without calling verdict -> fail-closed propagation into root_tainted
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);
  CHECK(vm.sp == 0 && vm.root_tainted == 1u);

  // Reset clears R_taint_mask, R_taint_stack, frame_tainted, and root_tainted
  llb_minsky_vm_reset(&vm);
  CHECK(vm.R_taint_mask == 0u && vm.root_tainted == 0u);
  for (int i = 0; i < LLB_MINSKY_MAX_FRAMES; i++) {
    CHECK(vm.R_taint_stack[i] == 0u && vm.frame_tainted[i] == 0u);
  }

  // Case 7: Spill Arena Cowrie CID provenance binding (backward-compatible zero-init + bind)
  int32_t toks[4] = { 101, 202, 303, 404 };
  int64_t h1 = 0;
  CHECK(llb_minsky_spill_store(&vm, toks, 4, 512, 99u, 0, &h1) == LLB_MR_OK);
  LlbMinskySpillEntry ent = {0};
  CHECK(llb_minsky_spill_load(&vm, h1, NULL, NULL, &ent) == LLB_MR_OK);
  CHECK(ent.has_cowrie_meta == 0u && ent.cowrie_authority == 0u && ent.cwwal_seq == 0ull);
  for (int i = 0; i < 34; i++) CHECK(ent.cowrie_cid[i] == 0u);

  uint8_t cid[34];
  cid[0] = 0x12u; cid[1] = 0x20u;
  for (int i = 2; i < 34; i++) cid[i] = (uint8_t)(0xA0u + i);
  CHECK(llb_minsky_vm_spill_bind_cowrie(NULL, h1, cid, 0x84u, 77ull) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_vm_spill_bind_cowrie(&vm, h1, NULL, 0x84u, 77ull) == LLB_MR_ERR_ARG);
  CHECK(llb_minsky_vm_spill_bind_cowrie(&vm, 0, cid, 0x84u, 77ull) == LLB_MR_ERR_BAD_HANDLE);
  CHECK(llb_minsky_vm_spill_bind_cowrie(&vm, h1 + 1, cid, 0x84u, 77ull) == LLB_MR_ERR_BAD_HANDLE);
  CHECK(llb_minsky_vm_spill_bind_cowrie(&vm, h1, cid, 0x84u, 77ull) == LLB_MR_OK);

  CHECK(llb_minsky_spill_load(&vm, h1, NULL, NULL, &ent) == LLB_MR_OK);
  CHECK(ent.has_cowrie_meta == 1u && ent.cowrie_authority == 0x84u && ent.cwwal_seq == 77ull);
  CHECK(memcmp(ent.cowrie_cid, cid, 34u) == 0);

  // Case 8 (Socratic Pass 3 regression): Register-channel quarantine bypass defense!
  // Any write to an exposed register inside a tainted frame (SET/INC/DECJZ/ADD_IMM/SUB_IMM/SPILL_STORE
  // or direct struct mutation) MUST taint that register and force PROPAGATED (0), NEVER Level 2!
  llb_minsky_vm_reset(&vm);
  CHECK(llb_minsky_meta_push(&vm, 100, 0, 20u, 0x0001u) == LLB_MR_OK); // only R[0] saved; R[1..31] exposed
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(llb_minsky_set(&vm, 1, 0xDEADBEEFLL) == LLB_MR_OK); // no explicit taint_reg call!
  CHECK(((vm.R_taint_mask >> 1) & 1u) == 1u);
  CHECK(llb_minsky_vm_pop_quarantine_verdict(&vm, 0x0001u, 1, 1, 1, 1) == (int)COWRIE_QUARANTINE_PROPAGATED);
  CHECK(vm.root_tainted == 1u && ((vm.R_taint_mask >> 1) & 1u) == 1u);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  // Direct vm.R[2] mutation bypassing llb_minsky_set inside tainted frame -> STILL caught & tainted!
  llb_minsky_vm_reset(&vm);
  CHECK(llb_minsky_meta_push(&vm, 110, 0, 21u, 0x0001u) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  vm.R[2] = 0xCAFEBABELL;
  CHECK(llb_minsky_vm_pop_quarantine_verdict(&vm, 0x0001u, 1, 1, 1, 1) == (int)COWRIE_QUARANTINE_PROPAGATED);
  CHECK(vm.root_tainted == 1u && ((vm.R_taint_mask >> 2) & 1u) == 1u);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  // All other register-writing ops inside a tainted frame propagate taint into R_taint_mask
  llb_minsky_vm_reset(&vm);
  CHECK(llb_minsky_set(&vm, 11, 5) == LLB_MR_OK);
  CHECK(llb_minsky_meta_push(&vm, 120, 0, 22u, 0xFFFFFFFFu) == LLB_MR_OK);
  CHECK(llb_minsky_vm_mark_frame_tainted(&vm) == LLB_MR_OK);
  CHECK(llb_minsky_inc(&vm, 10) == LLB_MR_OK && (((vm.R_taint_mask >> 10) & 1u) == 1u));
  CHECK(llb_minsky_decjz_branch(&vm, 11) == 0 && (((vm.R_taint_mask >> 11) & 1u) == 1u));
  CHECK(llb_minsky_add_imm(&vm, 12, 3) == LLB_MR_OK && (((vm.R_taint_mask >> 12) & 1u) == 1u));
  CHECK(llb_minsky_sub_imm(&vm, 13, 3) == LLB_MR_OK && (((vm.R_taint_mask >> 13) & 1u) == 1u));
  CHECK(llb_minsky_spill_store(&vm, toks, 2, 120, 22u, 14, NULL) == LLB_MR_OK && (((vm.R_taint_mask >> 14) & 1u) == 1u));
  // Because all 32 regs are callee-saved (0xFFFFFFFFu), clean Level 2 still scrubs all child taint & restores values!
  CHECK(llb_minsky_vm_pop_quarantine_verdict(&vm, 0xFFFFFFFFu, 1, 1, 1, 1) == (int)COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE);
  CHECK(vm.R_taint_mask == 0u && vm.R[11] == 5 && vm.R[10] == 0 && vm.root_tainted == 0u);
  CHECK(llb_minsky_meta_pop(&vm, &out) == LLB_MR_OK);

  llb_minsky_vm_free(&vm);
}

int main(void) {
  test_lifecycle_and_null_guards();
  test_basic_regs_and_decjz();
  test_arithmetic_and_overflow_safety();
  test_minsky_universal_mul_program();
  test_nested_stack_frames_and_bounds();
  test_spill_arena_store_load_and_growth();
  test_agent_trajectory_invariants();
  test_snap_fmt_parse_and_layout();
  test_f16_conversion_edge_cases();
  test_q8_0_pack_unpack_and_edge_cases();
  test_two_level_quarantine_and_spill_cowrie_meta();

  if (g_fails == 0) {
    printf("PASS test_minsky_reg (%d checks, 0 failures)\n", g_checks);
    return 0;
  }
  fprintf(stderr, "FAIL test_minsky_reg (%d/%d failures)\n", g_fails, g_checks);
  return 1;
}
