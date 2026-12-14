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

int main(void) {
  test_lifecycle_and_null_guards();
  test_basic_regs_and_decjz();
  test_arithmetic_and_overflow_safety();
  test_minsky_universal_mul_program();
  test_nested_stack_frames_and_bounds();
  test_spill_arena_store_load_and_growth();
  test_agent_trajectory_invariants();

  if (g_fails == 0) {
    printf("PASS test_minsky_reg (%d checks, 0 failures)\n", g_checks);
    return 0;
  }
  fprintf(stderr, "FAIL test_minsky_reg (%d/%d failures)\n", g_fails, g_checks);
  return 1;
}
